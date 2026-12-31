"""
온실 3D 입체 프레임 구조해석 교차 검증기 (PyNiteFEA 3D)
=======================================================
greenhouse_feed_app에서 내보낸 struct_analysis JSON (anastruct_pynite_v1 스키마)을
입력받아 Python 오픈소스 3D FEA 라이브러리(PyniteFEA)로 온실 3D 입체 프레임
(기둥, 래프터, 장변 타이빔/거터, 지붕 퍼린, 양 끝단 측벽·지붕 X-가새)을 해석하고
JS 1D DSM 결과와의 교차 검증표, 3D 변형도/반력도 PNG, 역연동 번들 JSON을 출력합니다.

[requirements.txt]
streamlit>=1.35.0
PyniteFEA>=1.0.0
numpy>=1.26.0
pandas>=2.0.0
matplotlib>=3.8.0
plotly>=5.20.0
anastruct>=1.7.1
pillow>=10.0.0
ezdxf>=1.3.0

실행 방법:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import importlib
import io
import json
import math
import os
import re
import sys
import traceback
import zipfile
from datetime import date, datetime, timedelta, timezone
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # 구버전 Matplotlib projection="3d" 등록 보장
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as st_components

try:
    from PIL import Image, ImageDraw, ImageFont

    PIL_AVAILABLE = True
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None
    PIL_AVAILABLE = False

PLOTLY_IMPORT_ERROR: str | None = None
try:
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ImportError as exc:
    go = None
    PLOTLY_AVAILABLE = False
    PLOTLY_IMPORT_ERROR = str(exc)

EZDXF_IMPORT_ERROR: str | None = None
try:
    import ezdxf

    EZDXF_AVAILABLE = True
except ImportError as exc:
    ezdxf = None
    EZDXF_AVAILABLE = False
    EZDXF_IMPORT_ERROR = str(exc)

ANASTRUCT_IMPORT_ERROR: str | None = None
try:
    from anastruct import SystemElements as AnastructSystemElements

    ANASTRUCT_AVAILABLE = True
except ImportError as exc:
    AnastructSystemElements = None
    ANASTRUCT_AVAILABLE = False
    ANASTRUCT_IMPORT_ERROR = str(exc)

SOLAR_SHADOW_IMPORT_ERROR: str | None = None
try:
    import solar_shadow as _solar_mod

    SOLAR_SHADOW_AVAILABLE = True
except Exception as exc:
    _solar_mod = None
    SOLAR_SHADOW_AVAILABLE = False
    SOLAR_SHADOW_IMPORT_ERROR = str(exc)

# ---------------------------------------------------------------------------
# PyNite / Pynite 버전 호환 임포트 처리
# ---------------------------------------------------------------------------
FEModel3D: Any = None
PYNITE_IMPORT_NAME = ""
PYNITE_IMPORT_ERROR: str | None = None

try:
    from Pynite import FEModel3D as _FEModel3D  # PyniteFEA >= 1.0

    FEModel3D = _FEModel3D
    PYNITE_IMPORT_NAME = "Pynite (v1.x)"
except ImportError:
    try:
        from PyNite import FEModel3D as _FEModel3D  # Legacy PyNiteFEA < 1.0

        FEModel3D = _FEModel3D
        PYNITE_IMPORT_NAME = "PyNite (legacy)"
    except ImportError as exc:
        PYNITE_IMPORT_ERROR = str(exc)


# ---------------------------------------------------------------------------
# 상수 및 하중 조합 정의 (KDS 41 12 00)
# ---------------------------------------------------------------------------
REQUIRED_TOP_KEYS = ["geometry", "material", "loads_kpa", "nodes", "elements", "supports"]
REQUIRED_GEOM_KEYS = ["span_m", "section_bay_m", "roof_h_m"]
REQUIRED_MAT_KEYS = ["E_mpa"]
REQUIRED_LOAD_KEYS = ["DL", "LL_crop", "LL_maint", "Snow", "Wind_qz"]

# (조합 ID, 조합식, PyNite 하중계수 딕셔너리, CSV/1D 교차검증 포함 여부)
LOAD_COMBOS_3D: list[tuple[str, str, dict[str, float], bool]] = [
    ("LC1", "1.4D", {"DL": 1.4}, True),
    ("LC2", "1.2D + 1.6(Lc+Lm) + 0.5S", {"DL": 1.2, "Lc": 1.6, "Lm": 1.6, "S": 0.5}, True),
    ("LC3", "1.2D + 1.6S + 1.0Lc", {"DL": 1.2, "S": 1.6, "Lc": 1.0}, True),
    ("LC4", "1.2D + 1.3Wx + 1.0Lc + 0.5S", {"DL": 1.2, "Wx": 1.3, "Lc": 1.0, "S": 0.5}, True),
    ("LC5", "0.9D + 1.3Wx (양압·인발)", {"DL": 0.9, "Wx": 1.3}, True),
    ("LC6", "1.2D + 1.0Ex + 1.0Lc + 0.2S (지진 X)", {"DL": 1.2, "Ex": 1.0, "Lc": 1.0, "S": 0.2}, True),
    ("SLS", "1.0D + 1.0Lc + 1.0S + 0.6Wx (처짐·횡변위)", {"DL": 1.0, "Lc": 1.0, "S": 1.0, "Wx": 0.6}, True),
    ("LC4z", "1.2D + 1.3Wz + 1.0Lc + 0.5S (장변 풍하중)", {"DL": 1.2, "Wz": 1.3, "Lc": 1.0, "S": 0.5}, True),
    ("LC6z", "1.2D + 1.0Ez + 1.0Lc + 0.2S (장변 지진)", {"DL": 1.2, "Ez": 1.0, "Lc": 1.0, "S": 0.2}, True),
]

COMBO_FORMULA_MAP = {cid: formula for cid, formula, _, _ in LOAD_COMBOS_3D}
COMBO_ASCII_MAP = {
    "LC1": "1.4D",
    "LC2": "1.2D + 1.6(Lc+Lm) + 0.5S",
    "LC3": "1.2D + 1.6S + 1.0Lc",
    "LC4": "1.2D + 1.3Wx + 1.0Lc + 0.5S",
    "LC5": "0.9D + 1.3Wx (Uplift)",
    "LC6": "1.2D + 1.0Ex + 1.0Lc + 0.2S (Seismic X)",
    "SLS": "1.0D + 1.0Lc + 1.0S + 0.6Wx (Serviceability)",
    "LC4z": "1.2D + 1.3Wz + 1.0Lc + 0.5S (Wind Z)",
    "LC6z": "1.2D + 1.0Ez + 1.0Lc + 0.2S (Seismic Z)",
}
DEFAULT_ERROR_THRESHOLD_PCT = 5.0
ENGINE_NOTE = (
    "이 해석은 PyNite(3D)를 기반으로 합니다. 건축 인허가(구조안전확인)가 필요한 경우 "
    "MIDAS Gen(또는 SAP2000 등) 기반으로 한 건축구조기술사 날인이 필요합니다."
)


# ---------------------------------------------------------------------------
# UI 테마 및 스타일
# ---------------------------------------------------------------------------
def inject_workbench_theme() -> None:
    """화이트·슬레이트 엔지니어링 워크벤치 UI 스타일을 적용합니다."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+KR:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: "IBM Plex Sans KR", -apple-system, BlinkMacSystemFont, sans-serif;
            color: #0f172a;
        }
        .stApp {
            background-color: #f8fafc;
        }
        .block-container {
            max-width: 1340px;
            padding-top: 1.4rem;
            padding-bottom: 3rem;
        }
        .top-bar {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.85rem 1.25rem;
            margin-bottom: 1.15rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }
        .top-bar-brand {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0f172a;
            letter-spacing: -0.02em;
        }
        .top-bar-meta {
            font-size: 0.78rem;
            color: #64748b;
            font-family: "IBM Plex Mono", "IBM Plex Sans KR", monospace;
        }
        .wb-title {
            font-size: 1.22rem;
            font-weight: 700;
            color: #0f172a;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
        }
        .wb-meta {
            font-size: 0.78rem;
            color: #64748b;
            margin: 0 0 0.85rem 0;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.95rem 1.15rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.74rem;
            color: #64748b;
            font-weight: 500;
            margin-bottom: 0.4rem;
        }
        .kpi-value {
            font-family: "IBM Plex Mono", "IBM Plex Sans KR", monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.96rem;
            font-weight: 600;
            color: #0f172a;
            line-height: 1.35;
            word-break: break-word;
        }
        .kpi-unit {
            font-family: "IBM Plex Sans KR", sans-serif;
            font-size: 0.76rem;
            font-weight: 400;
            color: #64748b;
            margin-left: 0.3rem;
        }
        .section-heading {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0.25rem 0 0.2rem 0;
        }
        .section-sub {
            font-size: 0.78rem;
            color: #64748b;
            margin: 0 0 0.7rem 0;
        }
        .disclaimer-box {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 4px solid #334155;
            border-radius: 6px;
            padding: 0.9rem 1.1rem;
            font-size: 0.8rem;
            line-height: 1.55;
            color: #334155;
            margin-top: 1.5rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
        }
        div[data-testid="stDataFrame"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            overflow: hidden;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 500;
            border: 1px solid #cbd5e1;
            background-color: #ffffff;
            color: #334155;
            padding: 0.45rem 0.9rem;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: #f8fafc;
            border-color: #94a3b8;
            color: #0f172a;
        }
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"],
        .stDownloadButton > button[data-testid="stBaseButton-primary"] {
            background-color: #0f172a;
            color: #ffffff;
            border-color: #0f172a;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover,
        .stDownloadButton > button[data-testid="stBaseButton-primary"]:hover {
            background-color: #1e293b;
            border-color: #1e293b;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, unit: str = "") -> None:
    """잘림 없는 카드형 KPI를 렌더링합니다."""
    unit_html = f'<span class="kpi-unit">{html.escape(unit)}</span>' if unit else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}{unit_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# JSON 검증 및 파라미터 추출
# ---------------------------------------------------------------------------
def validate_struct_json(data: Any) -> list[str]:
    """struct_analysis JSON (anastruct_pynite_v1) 필수 키를 검증합니다."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["JSON 최상위 구조는 객체(dict) 형태여야 합니다."]

    missing_top = [k for k in REQUIRED_TOP_KEYS if k not in data]
    if missing_top:
        errors.append(f"필수 최상위 키가 누락되었습니다: {', '.join(missing_top)}")
        return errors

    if not isinstance(data["geometry"], dict):
        errors.append("`geometry` 항목이 올바른 객체 형식이 아닙니다.")
    else:
        missing_geom = [k for k in REQUIRED_GEOM_KEYS if k not in data["geometry"]]
        if missing_geom:
            errors.append(f"`geometry` 필수 키 누락: {', '.join(missing_geom)}")

    if not isinstance(data["material"], dict):
        errors.append("`material` 항목이 올바른 객체 형식이 아닙니다.")
    else:
        missing_mat = [k for k in REQUIRED_MAT_KEYS if k not in data["material"]]
        if missing_mat:
            errors.append(f"`material` 필수 키 누락: {', '.join(missing_mat)}")

    if not isinstance(data["loads_kpa"], dict):
        errors.append("`loads_kpa` 항목이 올바른 객체 형식이 아닙니다.")
    else:
        missing_loads = [k for k in REQUIRED_LOAD_KEYS if k not in data["loads_kpa"]]
        if missing_loads:
            errors.append(f"`loads_kpa` 필수 키 누락: {', '.join(missing_loads)}")

    for list_key in ("nodes", "elements", "supports"):
        if not isinstance(data[list_key], list) or len(data[list_key]) == 0:
            errors.append(f"`{list_key}` 항목은 비어 있지 않은 리스트여야 합니다.")

    return errors


PREFEED_UPLOAD_REJECT_MSG = (
    "Pre-FEED 원본 JSON입니다. FEED 계산기에서 '① FEED → 3D FEA (JSON) DN'으로 변환한 파일을 업로드해 주세요."
)
A000_UPLOAD_GUIDE_MSG = (
    "FEED 계산기에서 '④ FEED 결과 (JSON) DN'으로 저장한 결과 JSON 파일을 업로드해 주세요."
)


def extract_valid_3d_fea_struct_json(raw: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """
    `① FEED → 3D FEA (JSON) UP`으로 업로드된 JSON에서 `anastruct_pynite_v1` 스키마
    필수 키(부재 단면 물성, 지점 조건, 하중 조합, 베이/트러스 분할 정보 등)를 엄격히 검증합니다.
    Pre-FEED 원본 JSON이거나 필수 구조해석 스키마가 누락된 경우 `(None, errors)`를 반환합니다.
    """
    if not isinstance(raw, dict):
        return None, ["JSON 최상위 구조는 객체(dict) 형태여야 합니다."]

    cand: dict[str, Any] = raw
    if not all(k in raw for k in REQUIRED_TOP_KEYS):
        if isinstance(raw.get("struct_analysis"), dict):
            cand = raw["struct_analysis"]
        else:
            return None, ["`anastruct_pynite_v1` 구조해석 필수 키가 누락되었습니다."]

    errors = validate_struct_json(cand)
    if errors:
        return None, errors

    # 스키마 식별자 검증 (존재 시 anastruct_pynite_v1 필수)
    schema_tag = str(cand.get("python_solver_schema") or "").strip()
    if schema_tag and schema_tag != "anastruct_pynite_v1":
        errors.append(f"지원하지 않는 스키마입니다: {schema_tag}")

    # 1) 부재 단면 물성 검증 (material.E_mpa + elements A_m2/I_m4 또는 sections)
    mat = cand.get("material") if isinstance(cand.get("material"), dict) else {}
    try:
        e_mpa = float(mat.get("E_mpa", 0.0))
        if not (math.isfinite(e_mpa) and e_mpa > 0.0):
            errors.append("`material.E_mpa` 탄성계수 값이 유효하지 않습니다.")
    except (TypeError, ValueError):
        errors.append("`material.E_mpa` 탄성계수 값이 유효하지 않습니다.")

    elements = cand.get("elements") if isinstance(cand.get("elements"), list) else []
    sections_obj = cand.get("sections") if isinstance(cand.get("sections"), dict) else {}
    has_elem_props = any(
        isinstance(el, dict)
        and el.get("i") is not None
        and el.get("j") is not None
        and el.get("A_m2") is not None
        and el.get("I_m4") is not None
        for el in elements
    )
    has_sec_props = isinstance(sections_obj.get("column"), dict) and isinstance(sections_obj.get("rafter"), dict)
    if not (has_elem_props or has_sec_props):
        errors.append("부재 단면 물성(`elements[].A_m2/I_m4` 또는 `sections`)이 누락되었습니다.")

    # 2) 지점 조건 검증 (supports[].node + rx/ry/rz 또는 base_support)
    supports = cand.get("supports") if isinstance(cand.get("supports"), list) else []
    geom = cand.get("geometry") if isinstance(cand.get("geometry"), dict) else {}
    has_valid_supports = any(
        isinstance(s, dict)
        and s.get("node") is not None
        and any(k in s for k in ("rx", "ry", "rz"))
        for s in supports
    )
    if not has_valid_supports:
        errors.append("지점 조건(`supports[].node`, `rx`/`ry`/`rz`)이 누락되었습니다.")

    # 3) 하중 및 하중 조합 검증 (loads_kpa + anastruct_pynite_v1 또는 results_by_combo)
    loads = cand.get("loads_kpa") if isinstance(cand.get("loads_kpa"), dict) else {}
    for lk in REQUIRED_LOAD_KEYS:
        try:
            lv = float(loads[lk])
            if not math.isfinite(lv):
                errors.append(f"`loads_kpa.{lk}` 값이 유효하지 않습니다.")
        except (KeyError, TypeError, ValueError):
            errors.append(f"`loads_kpa.{lk}` 값이 누락되었거나 숫자가 아닙니다.")
    if schema_tag != "anastruct_pynite_v1" and not isinstance(cand.get("results_by_combo"), list):
        errors.append("`python_solver_schema` (`anastruct_pynite_v1`) 또는 하중 조합 결과(`results_by_combo`)가 누락되었습니다.")

    # 4) 베이/트러스 분할 및 프레임 형상 검증
    for gk in REQUIRED_GEOM_KEYS:
        try:
            gv = float(geom[gk])
            if not (math.isfinite(gv) and gv > 0.0):
                errors.append(f"`geometry.{gk}` 값이 0 이하입니다.")
        except (KeyError, TypeError, ValueError):
            errors.append(f"`geometry.{gk}` 값이 누락되었거나 숫자가 아닙니다.")

    nodes = cand.get("nodes") if isinstance(cand.get("nodes"), list) else []
    has_valid_nodes = any(isinstance(n, dict) and n.get("x_m") is not None and n.get("y_m") is not None for n in nodes)
    if not has_valid_nodes:
        errors.append("절점 좌표(`nodes[].x_m`, `y_m`)가 누락되었습니다.")

    if errors:
        return None, errors

    # struct_analysis 서브 객체에서 추출된 경우, 3D FEA 전용 데이터만 격리해 반환
    if cand is not raw:
        isolated = dict(cand)
        if "project_meta" not in isolated and isinstance(raw.get("project_meta"), dict):
            isolated["project_meta"] = raw["project_meta"]
        return isolated, []
    return cand, []


def is_valid_feed_result_json_for_a000(raw: Any) -> bool:
    """
    `④ FEED 결과 (JSON) UP`으로 업로드된 파일이 A-000 도면 생성용 FEED 결과 JSON인지 판별합니다.
    `①`(`anastruct_pynite_v1` 구조해석 전용) 파일은 거부하고 False를 반환합니다.
    """
    if not isinstance(raw, dict) or not raw:
        return False

    # ① 구조해석 전용 JSON(최상위 anastruct_pynite_v1)은 명시적으로 차단
    if str(raw.get("python_solver_schema") or "").strip() == "anastruct_pynite_v1":
        return False
    has_top_struct_core = len(validate_struct_json(raw)) == 0
    inputs_obj = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
    outputs_obj = raw.get("outputs") if isinstance(raw.get("outputs"), dict) else {}
    modules_obj = outputs_obj.get("modules") if isinstance(outputs_obj.get("modules"), dict) else {}
    if has_top_struct_core and not inputs_obj and not outputs_obj:
        return False

    if is_prefeed_json(raw):
        return True
    if modules_obj or (isinstance(outputs_obj.get("summary"), dict) and len(outputs_obj["summary"]) > 0):
        return True
    if inputs_obj and any(
        k in inputs_obj
        for k in (
            "arch_span_m",
            "W_site",
            "L_site",
            "arch_eave_h_m",
            "arch_section_m",
            "site_name",
            "mgmt_bldg_width_m",
            "mgmt_bldg_side",
        )
    ):
        return True
    if any(
        isinstance(raw.get(k), dict) and len(raw[k]) > 0
        for k in ("management", "layout", "site")
    ) and not has_top_struct_core:
        return True
    return False


DEFAULT_TRUSS_WEB_SPEC = "SHS 25x25x2.3t"
DEFAULT_TIE_BEAM_SPEC = "SHS 60x60x2.3t"
DEFAULT_PURLIN_SPEC = "SHS 50x50x2.3t"
DEFAULT_SIDE_GIRT_SPEC = "RHS 60x30x2.3t"


def parse_truss_web_section(
    spec_raw: Any,
    default_spec: str = DEFAULT_TRUSS_WEB_SPEC,
) -> tuple[float, float, str]:
    """
    입력 JSON의 부재 규격 문자열(예: 'SHS 25x25x2.3t', 'SHS 60x60x2.3t',
    'RHS 60x30x2.3t', 'CHS 25.4x2.0t', 'AL-Profile')에서
    등가 단면적 A(m²), 단면2차모멘트 I(m⁴), 표시 라벨을 계산합니다.
    파싱 불가·누락 또는 'AL-Profile' 지정 시 default_spec 기준 등가 단면 fallback을 적용합니다.
    """
    def _shs_props(b_mm: float, h_mm: float, t_mm: float) -> tuple[float, float]:
        bi = max(b_mm - 2.0 * t_mm, 0.0)
        hi = max(h_mm - 2.0 * t_mm, 0.0)
        a_m2 = max((b_mm * h_mm - bi * hi) * 1e-6, 0.25e-4)
        i_m4 = max(((b_mm * (h_mm**3) - bi * (hi**3)) / 12.0) * 1e-12, 1.0e-8)
        return a_m2, i_m4

    def _chs_props(d_mm: float, t_mm: float) -> tuple[float, float]:
        di = max(d_mm - 2.0 * t_mm, 0.0)
        a_m2 = max((math.pi / 4.0) * (d_mm**2 - di**2) * 1e-6, 0.25e-4)
        i_m4 = max((math.pi / 64.0) * (d_mm**4 - di**4) * 1e-12, 1.0e-8)
        return a_m2, i_m4

    def _parse_spec_dims(text: str) -> tuple[float, float] | None:
        upper_s = text.upper()
        if any(tok in upper_s for tok in ("AL-PROFILE", "AL_PROFILE", "AL PROFILE")):
            return None
        nums_s = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
        if len(nums_s) >= 3:
            h_mm, b_mm, t_mm = nums_s[0], nums_s[1], nums_s[2]
            if h_mm > 0 and b_mm > 0 and t_mm > 0:
                return _shs_props(b_mm, h_mm, t_mm)
        elif len(nums_s) == 2:
            d_or_b, t_mm = nums_s[0], nums_s[1]
            if d_or_b > 0 and t_mm > 0:
                if any(tok in upper_s for tok in ("SHS", "RHS", "BOX", "□")):
                    return _shs_props(d_or_b, d_or_b, t_mm)
                return _chs_props(d_or_b, t_mm)
        return None

    def_props = _parse_spec_dims(default_spec)
    def_a, def_i = def_props if def_props is not None else _shs_props(25.0, 25.0, 2.3)

    if isinstance(spec_raw, dict):
        label = str(spec_raw.get("spec") or spec_raw.get("name") or default_spec).strip() or default_spec
        if spec_raw.get("A_m2") is not None:
            try:
                a_v = float(spec_raw["A_m2"])
                i_v = float(spec_raw.get("I_m4") or def_i)
                if math.isfinite(a_v) and a_v > 0:
                    return max(a_v, 0.25e-4), max(i_v, 1.0e-8), label
            except (TypeError, ValueError):
                pass
        if spec_raw.get("A_cm2") is not None:
            try:
                a_v = float(spec_raw["A_cm2"]) * 1e-4
                if math.isfinite(a_v) and a_v > 0:
                    return max(a_v, 0.25e-4), def_i, label
            except (TypeError, ValueError):
                pass
        spec_raw = label

    if isinstance(spec_raw, (int, float)) and not isinstance(spec_raw, bool):
        val = float(spec_raw)
        if math.isfinite(val) and val > 0:
            # 0.05 초과면 cm², 이하면 m²로 해석
            a_m2 = val * 1e-4 if val > 0.05 else val
            return max(a_m2, 0.25e-4), def_i, f"A={a_m2*1e4:.2f}cm²"
        return def_a, def_i, default_spec

    spec_str = str(spec_raw or "").strip()
    if not spec_str:
        return def_a, def_i, default_spec

    # AL-Profile 등 알루미늄 프로파일 지정 시 default_spec 등가 단면 fallback 적용
    upper = spec_str.upper()
    if any(tok in upper for tok in ("AL-PROFILE", "AL_PROFILE", "AL PROFILE")):
        return def_a, def_i, spec_str

    parsed = _parse_spec_dims(spec_str)
    if parsed is not None:
        return parsed[0], parsed[1], spec_str

    return def_a, def_i, spec_str


def extract_model_parameters(data: dict[str, Any]) -> dict[str, Any]:
    """업로드된 struct_analysis JSON에서 치수·단면·하중·지점 정보를 정규화해 추출합니다."""
    geom = data["geometry"]
    mat = data["material"]
    loads = data["loads_kpa"]
    nodes = data["nodes"]
    elements = data["elements"]
    supports = data["supports"]

    span_m = float(geom["span_m"])
    bay_m = float(geom["section_bay_m"])
    roof_h_m = float(geom["roof_h_m"])

    # eave_h_m: 명시 값 우선, 없으면 기둥 노드 최대 y 또는 노드 분포로 추정
    if geom.get("eave_h_m") is not None:
        eave_h_m = float(geom["eave_h_m"])
    else:
        ys = sorted({float(n["y_m"]) for n in nodes if float(n["y_m"]) > 1e-6})
        eave_h_m = ys[0] if ys else 4.0

    truss_height_m = float(geom.get("truss_height_m") or 0.0)

    if geom.get("frame_spans") is not None:
        frame_spans = max(1, int(geom["frame_spans"]))
    else:
        rafter_left_cnt = sum(1 for el in elements if el.get("role") == "rafter_left")
        frame_spans = max(1, rafter_left_cnt or (len(supports) - 1))

    base_support_raw = str(geom.get("base_support") or "").strip().lower()
    if base_support_raw in ("fixed", "pinned"):
        base_support = base_support_raw
    else:
        base_support = "fixed" if any(bool(s.get("rz")) for s in supports) else "pinned"

    # 기둥 / 래프터 단면 A(m²), I(m⁴) 추출
    col_a, col_i = 12.16e-4, 187.0e-8
    raf_a, raf_i = 5.21e-4, 41.2e-8

    sections_obj = data.get("sections") if isinstance(data.get("sections"), dict) else {}
    truss_obj = data.get("truss") if isinstance(data.get("truss"), dict) else {}
    if isinstance(sections_obj.get("column"), dict):
        col_a = float(sections_obj["column"].get("A_m2", col_a))
        col_i = float(sections_obj["column"].get("I_m4", col_i))
    if isinstance(sections_obj.get("rafter"), dict):
        raf_a = float(sections_obj["rafter"].get("A_m2", raf_a))
        raf_i = float(sections_obj["rafter"].get("I_m4", raf_i))

    for el in elements:
        role = str(el.get("role", ""))
        if role.startswith("col_") and el.get("A_m2") and el.get("I_m4"):
            col_a = float(el["A_m2"])
            col_i = float(el["I_m4"])
            break
    for el in elements:
        role = str(el.get("role", ""))
        if role.startswith("rafter_") and el.get("A_m2") and el.get("I_m4"):
            raf_a = float(el["A_m2"])
            raf_i = float(el["I_m4"])
            break

    def _pick_spec(*candidates: Any) -> Any:
        for cand_spec in candidates:
            if cand_spec is None:
                continue
            if isinstance(cand_spec, dict):
                if any(
                    cand_spec.get(k) is not None and str(cand_spec.get(k)).strip() != ""
                    for k in ("spec", "name", "profile", "label", "A_m2", "A_cm2")
                ):
                    return cand_spec
            elif str(cand_spec).strip() != "":
                return cand_spec
        return None

    # 트러스 사재 단면 (arch_truss_web_spec 우선, 없으면 기본 SHS 25x25x2.3t)
    raw_web_spec = _pick_spec(
        data.get("arch_truss_web_spec"),
        geom.get("arch_truss_web_spec"),
        sections_obj.get("arch_truss_web_spec"),
        sections_obj.get("truss_web"),
        truss_obj.get("arch_truss_web_spec"),
        truss_obj.get("web_spec"),
    )
    truss_web_a, truss_web_i, truss_web_spec_label = parse_truss_web_section(
        raw_web_spec, default_spec=DEFAULT_TRUSS_WEB_SPEC
    )

    # 장변 연결 부재 3종 단면 (최상위 키 -> geometry -> sections 순서 탐색, 미지정 시 기본값)
    raw_tie_beam_spec = _pick_spec(
        data.get("arch_tie_beam_spec"),
        geom.get("arch_tie_beam_spec"),
        sections_obj.get("arch_tie_beam_spec"),
        sections_obj.get("tie_beam"),
    )
    tie_beam_a, tie_beam_i, tie_beam_spec_label = parse_truss_web_section(
        raw_tie_beam_spec, default_spec=DEFAULT_TIE_BEAM_SPEC
    )

    raw_purlin_spec = _pick_spec(
        data.get("arch_purlin_spec"),
        geom.get("arch_purlin_spec"),
        sections_obj.get("arch_purlin_spec"),
        sections_obj.get("purlin"),
    )
    purlin_a, purlin_i, purlin_spec_label = parse_truss_web_section(
        raw_purlin_spec, default_spec=DEFAULT_PURLIN_SPEC
    )

    raw_side_girt_spec = _pick_spec(
        data.get("arch_side_girt_spec"),
        geom.get("arch_side_girt_spec"),
        sections_obj.get("arch_side_girt_spec"),
        sections_obj.get("side_girt"),
    )
    side_girt_a, side_girt_i, side_girt_spec_label = parse_truss_web_section(
        raw_side_girt_spec, default_spec=DEFAULT_SIDE_GIRT_SPEC
    )

    seismic_meta = data.get("seismic") if isinstance(data.get("seismic"), dict) else {}
    json_seismic_cs = 0.08
    has_json_seismic_cs = False
    for cand in (
        loads.get("seismic_cs"),
        seismic_meta.get("cs"),
        seismic_meta.get("seismic_cs"),
    ):
        if cand is not None:
            try:
                v = float(cand)
                if math.isfinite(v):
                    json_seismic_cs = max(0.0, min(0.40, v))
                    has_json_seismic_cs = True
                    break
            except (TypeError, ValueError):
                pass

    return {
        "span_m": span_m,
        "section_bay_m": bay_m,
        "eave_h_m": eave_h_m,
        "roof_h_m": roof_h_m,
        "truss_height_m": truss_height_m,
        "frame_spans": frame_spans,
        "base_support": base_support,
        "E_mpa": float(mat["E_mpa"]),
        "Fy_mpa": float(mat.get("Fy_mpa") or 275.0),
        "col_A_m2": col_a,
        "col_I_m4": col_i,
        "raf_A_m2": raf_a,
        "raf_I_m4": raf_i,
        "truss_web_A_m2": truss_web_a,
        "truss_web_I_m4": truss_web_i,
        "arch_truss_web_spec": truss_web_spec_label,
        "tie_beam_A_m2": tie_beam_a,
        "tie_beam_I_m4": tie_beam_i,
        "arch_tie_beam_spec": tie_beam_spec_label,
        "purlin_A_m2": purlin_a,
        "purlin_I_m4": purlin_i,
        "arch_purlin_spec": purlin_spec_label,
        "side_girt_A_m2": side_girt_a,
        "side_girt_I_m4": side_girt_i,
        "arch_side_girt_spec": side_girt_spec_label,
        "DL": float(loads["DL"]),
        "LL_crop": float(loads["LL_crop"]),
        "LL_maint": float(loads["LL_maint"]),
        "Snow": float(loads["Snow"]),
        "Wind_qz": float(loads["Wind_qz"]),
        "seismic_cs": json_seismic_cs,
        "has_json_seismic_cs": has_json_seismic_cs,
    }


def safe_rel_error_pct(py_val: float, js_val: Any) -> float | None:
    """JS 1D DSM 결과 대비 PyNite 3D 상대 오차(%)를 계산합니다."""
    if js_val is None:
        return None
    try:
        js_num = float(js_val)
    except (TypeError, ValueError):
        return None
    if abs(js_num) < 1e-9:
        return 0.0 if abs(py_val) < 1e-6 else None
    return round(abs(py_val - js_num) / abs(js_num) * 100.0, 2)


# ---------------------------------------------------------------------------
# PyNite 버전 호환 어댑터 (Pynite v1.x / legacy PyNite v0.0.x 공용)
# ---------------------------------------------------------------------------
def _pn_nodes(model: Any) -> dict[str, Any]:
    nodes = getattr(model, "nodes", None)
    if nodes is not None:
        return nodes
    return getattr(model, "Nodes", {})


def _pn_members(model: Any) -> dict[str, Any]:
    members = getattr(model, "members", None)
    if members is not None:
        return members
    return getattr(model, "Members", {})


def _pn_add_section_if_supported(
    model: Any,
    sec_name: str,
    A: float,
    Iy: float,
    Iz: float,
    J: float,
    sec_registry: dict[str, tuple[float, float, float, float]],
) -> None:
    sec_registry[sec_name] = (A, Iy, Iz, J)
    if hasattr(model, "add_section"):
        model.add_section(sec_name, A=A, Iy=Iy, Iz=Iz, J=J)


def _pn_add_member(
    model: Any,
    name: str,
    i_node: str,
    j_node: str,
    mat_name: str,
    sec_name: str,
    sec_registry: dict[str, tuple[float, float, float, float]],
) -> None:
    if hasattr(model, "add_section"):
        model.add_member(name, i_node, j_node, mat_name, sec_name)
    else:
        A, Iy, Iz, J = sec_registry[sec_name]
        model.add_member(name, i_node, j_node, mat_name, Iy, Iz, J, A)


def _pn_member_max_abs_moment(member: Any, combo: str) -> float:
    """부재의 Mz, My 양방향 절대 최대 휨모멘트(kN·m)를 버전 호환 방식으로 추출합니다."""
    best = 0.0
    for direction in ("Mz", "My"):
        for fn_name in ("max_moment", "min_moment"):
            fn = getattr(member, fn_name, None)
            if fn is None:
                continue
            try:
                val = fn(direction, combo_name=combo)
            except TypeError:
                try:
                    val = fn(direction, combo)
                except Exception:
                    continue
            except Exception:
                continue
            if isinstance(val, (tuple, list)):
                val = val[0]
            if val is not None and not math.isnan(float(val)):
                best = max(best, abs(float(val)))
    return best


def _pn_member_max_abs_shear(member: Any, combo: str) -> float:
    """부재의 Fy, Fz 양방향 절대 최대 전단력(kN)을 버전 호환 방식으로 추출합니다."""
    best = 0.0
    for direction in ("Fy", "Fz"):
        for fn_name in ("max_shear", "min_shear"):
            fn = getattr(member, fn_name, None)
            if fn is None:
                continue
            try:
                val = fn(direction, combo_name=combo)
            except TypeError:
                try:
                    val = fn(direction, combo)
                except Exception:
                    continue
            except Exception:
                continue
            if isinstance(val, (tuple, list)):
                val = val[0]
            if val is not None and not math.isnan(float(val)):
                best = max(best, abs(float(val)))
    return best


def _pn_member_max_abs_axial(member: Any, combo: str) -> float:
    """부재의 절대 최대 축력(kN)을 버전 호환 방식으로 추출합니다."""
    best = 0.0
    for fn_name in ("max_axial", "min_axial"):
        fn = getattr(member, fn_name, None)
        if fn is None:
            continue
        try:
            val = fn(combo_name=combo)
        except TypeError:
            try:
                val = fn(combo)
            except Exception:
                continue
        except Exception:
            continue
        if isinstance(val, (tuple, list)):
            val = val[0]
        if val is not None and not math.isnan(float(val)):
            best = max(best, abs(float(val)))
    return best


def _pn_member_signed_axial(member: Any, combo: str) -> float:
    """가새 축력의 부호(+압축/-인장 또는 PyNite 규약) 포함 절대 최대값을 반환합니다."""
    mx_v = 0.0
    mn_v = 0.0
    for attr, target in (("max_axial", "mx"), ("min_axial", "mn")):
        fn = getattr(member, attr, None)
        if fn is None:
            continue
        try:
            val = fn(combo_name=combo)
        except TypeError:
            try:
                val = fn(combo)
            except Exception:
                continue
        except Exception:
            continue
        if isinstance(val, (tuple, list)):
            val = val[0]
        if val is not None and not math.isnan(float(val)):
            if target == "mx":
                mx_v = float(val)
            else:
                mn_v = float(val)
    return mx_v if abs(mx_v) >= abs(mn_v) else mn_v


def _pn_analyze(model: Any) -> None:
    """Pynite v1.x / legacy PyNite 해석 메서드를 호환 호출합니다."""
    if hasattr(model, "analyze_linear"):
        try:
            model.analyze_linear(log=False, check_statics=False, sparse=True)
            return
        except TypeError:
            try:
                model.analyze_linear(log=False, check_statics=False)
                return
            except TypeError:
                model.analyze_linear()
                return
    try:
        model.analyze(log=False, check_statics=False, sparse=True)
    except TypeError:
        try:
            model.analyze(log=False, check_statics=False)
        except TypeError:
            model.analyze()


# ---------------------------------------------------------------------------
# 3D FEA 모델 구축 및 해석 (PyNite FEModel3D)
# ---------------------------------------------------------------------------
def build_and_solve_pynite_3d(
    params: dict[str, Any],
    n_bays_z: int,
    bracing_enabled: bool,
    bracing_area_cm2: float,
    valley_snow_factor: float,
    seismic_cs: float,
    include_eave_chord: bool = True,
    build_truss_girder: bool = True,
    truss_pattern: str = "warren",
    truss_panels: int = 6,
) -> dict[str, Any]:
    """
    온실 3D 입체 프레임 모델을 PyNite FEModel3D로 생성하고
    KDS 41 12 00 하중 조합을 일괄 선형 정적 해석합니다. (단위계: kN, m)
    """
    if FEModel3D is None:
        raise RuntimeError(
            f"PyniteFEA 패키지를 불러올 수 없습니다: {PYNITE_IMPORT_ERROR}\n"
            "`pip install PyniteFEA`로 설치해 주세요."
        )

    span_w = float(params["span_m"])
    bay_s = float(params["section_bay_m"])
    eave_h = float(params["eave_h_m"])
    roof_h = float(params["roof_h_m"])
    raw_truss_h = float(params["truss_height_m"])
    n_spans = int(params["frame_spans"])
    is_fixed = params["base_support"] == "fixed"

    # 처마 트러스 거더 활성 조건 및 유효 트러스고 산정 (현실적인 유리온실 비례 반영)
    if include_eave_chord and build_truss_girder and eave_h > 0.8:
        eff_truss_h = raw_truss_h if raw_truss_h > 0.05 else 0.45
        eff_truss_h = min(eff_truss_h, max(eave_h - 0.5, 0.20))
        truss_girder_active = eff_truss_h > 0.05
    else:
        eff_truss_h = raw_truss_h if raw_truss_h > 0.05 else 0.0
        truss_girder_active = False

    n_truss_panels = max(2, min(int(truss_panels), 12))
    truss_pat = str(truss_pattern or "warren").strip().lower()
    if truss_pat not in ("warren", "pratt"):
        truss_pat = "warren"

    roof_slope_len = math.hypot(span_w / 2.0, roof_h)
    if roof_slope_len <= 1e-9:
        raise ValueError("지붕 경사 길이가 0입니다. `span_m`과 `roof_h_m`을 확인해 주세요.")
    cos_alpha = (span_w / 2.0) / roof_slope_len
    sin_alpha = roof_h / roof_slope_len

    e_kpa = float(params["E_mpa"]) * 1000.0  # MPa -> kN/m²
    nu = 0.30
    g_kpa = e_kpa / (2.0 * (1.0 + nu))

    col_a = float(params["col_A_m2"])
    col_i = float(params["col_I_m4"])
    raf_a = float(params["raf_A_m2"])
    raf_i = float(params["raf_I_m4"])
    brace_a = max(float(bracing_area_cm2), 0.1) * 1e-4  # cm² -> m²
    web_a = max(float(params.get("truss_web_A_m2", 2.0884e-4)), 5.0e-5)
    web_i = max(float(params.get("truss_web_I_m4", 1.81e-8)), 1.0e-9)
    tie_beam_a = max(float(params.get("tie_beam_A_m2", 5.3084e-4)), 5.0e-5)
    tie_beam_i = max(float(params.get("tie_beam_I_m4", 29.43e-8)), 1.0e-8)
    purlin_a = max(float(params.get("purlin_A_m2", 4.3884e-4)), 5.0e-5)
    purlin_i = max(float(params.get("purlin_I_m4", 16.65e-8)), 1.0e-8)
    side_girt_a = max(float(params.get("side_girt_A_m2", 3.9284e-4)), 5.0e-5)
    side_girt_i = max(float(params.get("side_girt_I_m4", 18.01e-8)), 1.0e-8)

    dl = float(params["DL"])
    lc = float(params["LL_crop"])
    lm = float(params["LL_maint"])
    snow = float(params["Snow"])
    qz = float(params["Wind_qz"])

    model = FEModel3D()
    # 자중은 JSON DL에 이미 포함되어 있으므로 rho=0.0으로 중복 계상 방지
    model.add_material("Steel", E=e_kpa, G=g_kpa, nu=nu, rho=0.0)

    sec_registry: dict[str, tuple[float, float, float, float]] = {}
    # 기둥: 정방형 각관 기준 양축 동일 단면2차모멘트(Iz=Iy=col_I), 폐단면 비틀림상수 J=1.5*I
    _pn_add_section_if_supported(
        model, "ColSec", A=col_a, Iy=col_i, Iz=col_i, J=1.5 * col_i, sec_registry=sec_registry
    )
    # 래프터: 면내 휨 Iz=raf_I, 면외 휨 Iy=0.6*raf_I, 비틀림 J=0.8*raf_I
    _pn_add_section_if_supported(
        model, "RafSec", A=raf_a, Iy=0.6 * raf_i, Iz=raf_i, J=0.8 * raf_i, sec_registry=sec_registry
    )
    # 장변 하현재 연결보 (TieBeamSec)
    _pn_add_section_if_supported(
        model,
        "TieBeamSec",
        A=tie_beam_a,
        Iy=tie_beam_i,
        Iz=tie_beam_i,
        J=1.3 * tie_beam_i,
        sec_registry=sec_registry,
    )
    # 장변 처마 타이(거터) 및 마루 중도리 (PurlinSec)
    _pn_add_section_if_supported(
        model,
        "PurlinSec",
        A=purlin_a,
        Iy=purlin_i,
        Iz=purlin_i,
        J=1.2 * purlin_i,
        sec_registry=sec_registry,
    )
    # 장변 측벽 가로바 (SideGirtSec: 직사각관 기준 약축 Iy=0.45*I, 강축 Iz=I)
    _pn_add_section_if_supported(
        model,
        "SideGirtSec",
        A=side_girt_a,
        Iy=0.45 * side_girt_i,
        Iz=side_girt_i,
        J=0.8 * side_girt_i,
        sec_registry=sec_registry,
    )
    # 트러스 거더 상현재 / 하현재 (연속 부재로 면외 안정성 확보)
    _pn_add_section_if_supported(
        model,
        "TrussTopSec",
        A=max(raf_a * 0.70, 2.5e-4),
        Iy=max(raf_i * 0.45, 5.0e-8),
        Iz=max(raf_i * 0.45, 5.0e-8),
        J=max(raf_i * 0.55, 5.0e-8),
        sec_registry=sec_registry,
    )
    _pn_add_section_if_supported(
        model,
        "TrussBotSec",
        A=max(raf_a * 0.65, 2.2e-4),
        Iy=max(raf_i * 0.40, 4.0e-8),
        Iz=max(raf_i * 0.40, 4.0e-8),
        J=max(raf_i * 0.50, 4.0e-8),
        sec_registry=sec_registry,
    )
    # 트러스 대각/수직 사재 (arch_truss_web_spec 등가 단면적 적용, 양단 힌지 축력 부재)
    _pn_add_section_if_supported(
        model,
        "TrussWebSec",
        A=web_a,
        Iy=web_i,
        Iz=web_i,
        J=web_i * 1.4,
        sec_registry=sec_registry,
    )
    # 단순 처마 수평 타이 (build_truss_girder=False일 때 사용)
    _pn_add_section_if_supported(
        model,
        "ChordSec",
        A=max(raf_a * 0.65, 2.0e-4),
        Iy=raf_i * 0.35,
        Iz=raf_i * 0.35,
        J=raf_i * 0.5,
        sec_registry=sec_registry,
    )
    # X-가새 (양단 힌지 트러스 부재)
    _pn_add_section_if_supported(
        model, "BraceSec", A=brace_a, Iy=1.0e-8, Iz=1.0e-8, J=1.0e-8, sec_registry=sec_registry
    )

    # 메타데이터 추적 컨테이너
    node_coords: dict[str, tuple[float, float, float]] = {}
    support_nodes: list[str] = []
    eave_nodes: list[str] = []
    ridge_nodes: list[str] = []
    member_meta: dict[str, dict[str, Any]] = {}

    def _add_node(name: str, x: float, y: float, z: float) -> None:
        model.add_node(name, x, y, z)
        node_coords[name] = (x, y, z)

    # 1) 3D 격자 절점 생성: X(스팬), Y(높이), Z(장변 베이)
    n_frames_z = n_bays_z + 1
    y_truss_bot = eave_h - eff_truss_h
    y_girt = (y_truss_bot * 0.5) if truss_girder_active else (eave_h * 0.5)
    for z_idx in range(n_frames_z):
        z_m = z_idx * bay_s
        for s_idx in range(n_spans + 1):
            x_m = s_idx * span_w
            b_name = f"B_{s_idx}_{z_idx}"
            e_name = f"E_{s_idx}_{z_idx}"
            _add_node(b_name, x_m, 0.0, z_m)
            # 외주부 기둥(s_idx=0, n_spans) 중간 높이에 측벽 가로바 연결 절점 추가
            if s_idx == 0 or s_idx == n_spans:
                _add_node(f"GM_{s_idx}_{z_idx}", x_m, y_girt, z_m)
            if truss_girder_active:
                _add_node(f"TB_{s_idx}_{z_idx}", x_m, y_truss_bot, z_m)
            _add_node(e_name, x_m, eave_h, z_m)
            support_nodes.append(b_name)
            eave_nodes.append(e_name)

            # 지점 조건 (고정 / 핀)
            model.def_support(
                b_name,
                support_DX=True,
                support_DY=True,
                support_DZ=True,
                support_RX=is_fixed,
                support_RY=is_fixed,
                support_RZ=is_fixed,
            )

        for s_idx in range(n_spans):
            x_r = s_idx * span_w + span_w / 2.0
            r_name = f"R_{s_idx}_{z_idx}"
            _add_node(r_name, x_r, eave_h + roof_h, z_m)
            ridge_nodes.append(r_name)

    def _register_member(
        m_name: str,
        i_node: str,
        j_node: str,
        sec_name: str,
        category: str,
        z_idx: int,
        span_idx: int = -1,
        role: str = "",
        release_truss: bool = False,
    ) -> None:
        _pn_add_member(model, m_name, i_node, j_node, "Steel", sec_name, sec_registry)
        if release_truss:
            # 3D 트러스 부재 양단 모멘트 힌지 (Rxi/Rxj 비틀림 특이성 방지 위해 Ryi,Rzi,Ryj,Rzj만 해제)
            model.def_releases(
                m_name,
                False,
                False,
                False,
                False,
                True,
                True,
                False,
                False,
                False,
                False,
                True,
                True,
            )
        member_meta[m_name] = {
            "i": i_node,
            "j": j_node,
            "category": category,
            "z_idx": z_idx,
            "span_idx": span_idx,
            "role": role,
            "is_interior_frame": (0 < z_idx < n_bays_z) if n_bays_z >= 2 else True,
        }

    # 2) 주골조 (기둥 + 좌/우 래프터 + 단변 트러스 거더 또는 처마 수평 타이)
    col_members_by_pos: dict[tuple[int, int], list[str]] = {}
    for z_idx in range(n_frames_z):
        z_m = z_idx * bay_s

        # 기둥 (외주부 기둥은 측벽 가로바 절점 GM에서 분할, 트러스 거더 활성 시 하현재 절점 TB에서 추가 분할)
        for s_idx in range(n_spans + 1):
            role = (
                "col_windward"
                if s_idx == 0
                else ("col_leeward" if s_idx == n_spans else "col_interior")
            )
            is_ext_col = s_idx == 0 or s_idx == n_spans
            col_segs: list[tuple[str, str, str]] = []
            if is_ext_col and truss_girder_active:
                col_segs = [
                    (f"COL_{s_idx}_{z_idx}", f"B_{s_idx}_{z_idx}", f"GM_{s_idx}_{z_idx}"),
                    (f"COL_M_{s_idx}_{z_idx}", f"GM_{s_idx}_{z_idx}", f"TB_{s_idx}_{z_idx}"),
                    (f"COL_U_{s_idx}_{z_idx}", f"TB_{s_idx}_{z_idx}", f"E_{s_idx}_{z_idx}"),
                ]
            elif is_ext_col:
                col_segs = [
                    (f"COL_{s_idx}_{z_idx}", f"B_{s_idx}_{z_idx}", f"GM_{s_idx}_{z_idx}"),
                    (f"COL_M_{s_idx}_{z_idx}", f"GM_{s_idx}_{z_idx}", f"E_{s_idx}_{z_idx}"),
                ]
            elif truss_girder_active:
                col_segs = [
                    (f"COL_{s_idx}_{z_idx}", f"B_{s_idx}_{z_idx}", f"TB_{s_idx}_{z_idx}"),
                    (f"COL_U_{s_idx}_{z_idx}", f"TB_{s_idx}_{z_idx}", f"E_{s_idx}_{z_idx}"),
                ]
            else:
                col_segs = [
                    (f"COL_{s_idx}_{z_idx}", f"B_{s_idx}_{z_idx}", f"E_{s_idx}_{z_idx}"),
                ]

            col_members_by_pos[(s_idx, z_idx)] = [seg[0] for seg in col_segs]
            for m_col, n_i, n_j in col_segs:
                _register_member(
                    m_col,
                    n_i,
                    n_j,
                    "ColSec",
                    category="column",
                    z_idx=z_idx,
                    span_idx=s_idx,
                    role=role,
                )

        # 래프터 및 단변(X) 처마 트러스 거더
        for s_idx in range(n_spans):
            m_left = f"RAF_L_{s_idx}_{z_idx}"
            m_right = f"RAF_R_{s_idx}_{z_idx}"
            _register_member(
                m_left,
                f"E_{s_idx}_{z_idx}",
                f"R_{s_idx}_{z_idx}",
                "RafSec",
                category="rafter",
                z_idx=z_idx,
                span_idx=s_idx,
                role="rafter_left",
            )
            _register_member(
                m_right,
                f"R_{s_idx}_{z_idx}",
                f"E_{s_idx + 1}_{z_idx}",
                "RafSec",
                category="rafter",
                z_idx=z_idx,
                span_idx=s_idx,
                role="rafter_right",
            )

            if truss_girder_active:
                x0 = s_idx * span_w
                dx_p = span_w / n_truss_panels

                # 상현재 절점 (E_s -> TT_1 .. TT_{n-1} -> E_{s+1})
                top_nodes = [f"E_{s_idx}_{z_idx}"]
                for k in range(1, n_truss_panels):
                    t_name = f"TT_{s_idx}_{k}_{z_idx}"
                    _add_node(t_name, x0 + k * dx_p, eave_h, z_m)
                    top_nodes.append(t_name)
                top_nodes.append(f"E_{s_idx + 1}_{z_idx}")

                # 상현재 연속 부재
                for k in range(n_truss_panels):
                    _register_member(
                        f"TC_T_{s_idx}_{k}_{z_idx}",
                        top_nodes[k],
                        top_nodes[k + 1],
                        "TrussTopSec",
                        category="truss_chord",
                        z_idx=z_idx,
                        span_idx=s_idx,
                        role="truss_top_chord",
                        release_truss=False,
                    )

                if truss_pat == "pratt":
                    # 프랫(Pratt) 패턴: 하현재 절점 + 수직재 + 대칭 사재
                    bot_nodes = [f"TB_{s_idx}_{z_idx}"]
                    for k in range(1, n_truss_panels):
                        b_mid = f"TM_{s_idx}_{k}_{z_idx}"
                        _add_node(b_mid, x0 + k * dx_p, y_truss_bot, z_m)
                        bot_nodes.append(b_mid)
                    bot_nodes.append(f"TB_{s_idx + 1}_{z_idx}")

                    for k in range(n_truss_panels):
                        _register_member(
                            f"TC_B_{s_idx}_{k}_{z_idx}",
                            bot_nodes[k],
                            bot_nodes[k + 1],
                            "TrussBotSec",
                            category="truss_chord",
                            z_idx=z_idx,
                            span_idx=s_idx,
                            role="truss_bottom_chord",
                            release_truss=False,
                        )
                    for k in range(1, n_truss_panels):
                        _register_member(
                            f"TW_V_{s_idx}_{k}_{z_idx}",
                            bot_nodes[k],
                            top_nodes[k],
                            "TrussWebSec",
                            category="truss_web",
                            z_idx=z_idx,
                            span_idx=s_idx,
                            role="truss_web_vert",
                            release_truss=True,
                        )
                    for k in range(n_truss_panels):
                        if k < n_truss_panels / 2.0:
                            ni_w, nj_w = top_nodes[k], bot_nodes[k + 1]
                        else:
                            ni_w, nj_w = bot_nodes[k], top_nodes[k + 1]
                        _register_member(
                            f"TW_D_{s_idx}_{k}_{z_idx}",
                            ni_w,
                            nj_w,
                            "TrussWebSec",
                            category="truss_web",
                            z_idx=z_idx,
                            span_idx=s_idx,
                            role="truss_web_diag",
                            release_truss=True,
                        )
                else:
                    # 워렌(Warren) 래티스 패턴: 반패널 엇갈림 하현재 절점 + 지그재그 대각 사재
                    bot_nodes = [f"TB_{s_idx}_{z_idx}"]
                    for k in range(n_truss_panels):
                        b_mid = f"TM_{s_idx}_{k}_{z_idx}"
                        _add_node(b_mid, x0 + (k + 0.5) * dx_p, y_truss_bot, z_m)
                        bot_nodes.append(b_mid)
                    bot_nodes.append(f"TB_{s_idx + 1}_{z_idx}")

                    for k in range(len(bot_nodes) - 1):
                        _register_member(
                            f"TC_B_{s_idx}_{k}_{z_idx}",
                            bot_nodes[k],
                            bot_nodes[k + 1],
                            "TrussBotSec",
                            category="truss_chord",
                            z_idx=z_idx,
                            span_idx=s_idx,
                            role="truss_bottom_chord",
                            release_truss=False,
                        )
                    for k in range(n_truss_panels):
                        mid_b = bot_nodes[k + 1]
                        _register_member(
                            f"TW_DL_{s_idx}_{k}_{z_idx}",
                            top_nodes[k],
                            mid_b,
                            "TrussWebSec",
                            category="truss_web",
                            z_idx=z_idx,
                            span_idx=s_idx,
                            role="truss_web_diag",
                            release_truss=True,
                        )
                        _register_member(
                            f"TW_DR_{s_idx}_{k}_{z_idx}",
                            mid_b,
                            top_nodes[k + 1],
                            "TrussWebSec",
                            category="truss_web",
                            z_idx=z_idx,
                            span_idx=s_idx,
                            role="truss_web_diag",
                            release_truss=True,
                        )
            elif include_eave_chord and eff_truss_h > 0.0:
                # 단순 처마 수평 타이 (build_truss_girder=False 선택 시)
                m_chord = f"CHORD_{s_idx}_{z_idx}"
                _register_member(
                    m_chord,
                    f"E_{s_idx}_{z_idx}",
                    f"E_{s_idx + 1}_{z_idx}",
                    "ChordSec",
                    category="truss_chord",
                    z_idx=z_idx,
                    span_idx=s_idx,
                    role="truss_chord",
                    release_truss=True,
                )

    # 3) 장변 연결 부재 3종: 처마 타이/마루 중도리(PurlinSec), 하현재 연결보(TieBeamSec), 측벽 가로바(SideGirtSec)
    for b_idx in range(n_bays_z):
        # 3-1) 처마 타이(거터) 및 마루 중도리 -> PurlinSec
        for s_idx in range(n_spans + 1):
            m_tie = f"TIE_E_{s_idx}_{b_idx}"
            _register_member(
                m_tie,
                f"E_{s_idx}_{b_idx}",
                f"E_{s_idx}_{b_idx + 1}",
                "PurlinSec",
                category="purlin",
                z_idx=b_idx,
                span_idx=s_idx,
                role="eave_tie",
            )
        for s_idx in range(n_spans):
            m_purlin = f"PUR_R_{s_idx}_{b_idx}"
            _register_member(
                m_purlin,
                f"R_{s_idx}_{b_idx}",
                f"R_{s_idx}_{b_idx + 1}",
                "PurlinSec",
                category="purlin",
                z_idx=b_idx,
                span_idx=s_idx,
                role="ridge_purlin",
            )
        # 3-2) 하현재 연결보 (트러스 거더 활성 시 양쪽 프레임 TB 절점 연결) -> TieBeamSec
        if truss_girder_active:
            for s_idx in range(n_spans + 1):
                m_tb_tie = f"TIE_TB_{s_idx}_{b_idx}"
                _register_member(
                    m_tb_tie,
                    f"TB_{s_idx}_{b_idx}",
                    f"TB_{s_idx}_{b_idx + 1}",
                    "TieBeamSec",
                    category="tie_beam",
                    z_idx=b_idx,
                    span_idx=s_idx,
                    role="truss_bottom_tie",
                )
        # 3-3) 외주부 측벽 가로바 (s_idx=0, n_spans 중간 높이 GM 절점 연결) -> SideGirtSec
        for s_idx in (0, n_spans):
            m_girt = f"GIRT_{s_idx}_{b_idx}"
            _register_member(
                m_girt,
                f"GM_{s_idx}_{b_idx}",
                f"GM_{s_idx}_{b_idx + 1}",
                "SideGirtSec",
                category="side_girt",
                z_idx=b_idx,
                span_idx=s_idx,
                role="side_girt",
            )

    # 4) 양 끝단 베이 측벽 및 지붕 X-가새 (양단 힌지 트러스 부재)
    if bracing_enabled and n_bays_z >= 1:
        end_bays = [0] if n_bays_z == 1 else [0, n_bays_z - 1]
        wall_top_prefix = "TB" if truss_girder_active else "E"
        for b_idx in end_bays:
            # 좌/우 측벽 X-가새 (트러스 거더 활성 시 하현재 접합점 TB에 정착)
            for side_label, s_idx in (("L", 0), ("R", n_spans)):
                _register_member(
                    f"BR_W{side_label}_A_{b_idx}",
                    f"B_{s_idx}_{b_idx}",
                    f"{wall_top_prefix}_{s_idx}_{b_idx + 1}",
                    "BraceSec",
                    category="brace_wall",
                    z_idx=b_idx,
                    span_idx=s_idx,
                    role="brace_wall",
                    release_truss=True,
                )
                _register_member(
                    f"BR_W{side_label}_B_{b_idx}",
                    f"{wall_top_prefix}_{s_idx}_{b_idx}",
                    f"B_{s_idx}_{b_idx + 1}",
                    "BraceSec",
                    category="brace_wall",
                    z_idx=b_idx,
                    span_idx=s_idx,
                    role="brace_wall",
                    release_truss=True,
                )

            # 지붕 좌/우 경사면 X-가새
            for s_idx in range(n_spans):
                # 좌경사면 (E_s -> R_s)
                _register_member(
                    f"BR_RL_A_{s_idx}_{b_idx}",
                    f"E_{s_idx}_{b_idx}",
                    f"R_{s_idx}_{b_idx + 1}",
                    "BraceSec",
                    category="brace_roof",
                    z_idx=b_idx,
                    span_idx=s_idx,
                    role="brace_roof",
                    release_truss=True,
                )
                _register_member(
                    f"BR_RL_B_{s_idx}_{b_idx}",
                    f"R_{s_idx}_{b_idx}",
                    f"E_{s_idx}_{b_idx + 1}",
                    "BraceSec",
                    category="brace_roof",
                    z_idx=b_idx,
                    span_idx=s_idx,
                    role="brace_roof",
                    release_truss=True,
                )
                # 우경사면 (R_s -> E_{s+1})
                _register_member(
                    f"BR_RR_A_{s_idx}_{b_idx}",
                    f"R_{s_idx}_{b_idx}",
                    f"E_{s_idx + 1}_{b_idx + 1}",
                    "BraceSec",
                    category="brace_roof",
                    z_idx=b_idx,
                    span_idx=s_idx,
                    role="brace_roof",
                    release_truss=True,
                )
                _register_member(
                    f"BR_RR_B_{s_idx}_{b_idx}",
                    f"E_{s_idx + 1}_{b_idx}",
                    f"R_{s_idx}_{b_idx + 1}",
                    "BraceSec",
                    category="brace_roof",
                    z_idx=b_idx,
                    span_idx=s_idx,
                    role="brace_roof",
                    release_truss=True,
                )

    # 5) 하중 케이스 정의 (DL, Lc, Lm, S, Wx, Wz, Ex, Ez)
    for z_idx in range(n_frames_z):
        # 양 끝단 박공 프레임은 절반 분담폭(0.5*bay_s), 내부 프레임은 전체 분담폭(bay_s)
        trib_z = 0.5 * bay_s if (z_idx == 0 or z_idx == n_bays_z) else bay_s

        # 5-1) 기둥 X방향 풍하중 (Wx) — 분할된 외주부 기둥 모든 세그먼트에 적용해 총 풍하중 보존
        if qz > 0.0:
            qx_w = qz * 0.8 * trib_z
            qx_l = qz * 0.5 * trib_z
            for m_col in col_members_by_pos[(0, z_idx)]:
                model.add_member_dist_load(m_col, "FX", qx_w, qx_w, case="Wx")
            for m_col in col_members_by_pos[(n_spans, z_idx)]:
                model.add_member_dist_load(m_col, "FX", qx_l, qx_l, case="Wx")

        # 5-2) 래프터 중력하중(DL, Lc, Lm, S) 및 지붕 풍하중(Wx)
        for s_idx in range(n_spans):
            m_left = f"RAF_L_{s_idx}_{z_idx}"
            m_right = f"RAF_R_{s_idx}_{z_idx}"

            # PyNite 전역 'FY'는 부재 실길이 기준 분포하중이므로 수평투영하중 × cos(alpha) 적용
            for case_name, q_kpa in (("DL", dl), ("Lc", lc), ("Lm", lm)):
                if abs(q_kpa) > 1e-9:
                    wy = -q_kpa * trib_z * cos_alpha
                    model.add_member_dist_load(m_left, "FY", wy, wy, case=case_name)
                    model.add_member_dist_load(m_right, "FY", wy, wy, case=case_name)

            # 적설하중(S): 연동부 골짜기 편심 적설 계수(valley_snow_factor) 반영
            if abs(snow) > 1e-9:
                base_snow_y = -snow * trib_z * cos_alpha
                if n_spans >= 2:
                    w1_l = base_snow_y * (valley_snow_factor if s_idx > 0 else 1.0)
                    w2_l = base_snow_y
                    w1_r = base_snow_y
                    w2_r = base_snow_y * (valley_snow_factor if s_idx < n_spans - 1 else 1.0)
                else:
                    w1_l = base_snow_y
                    w2_l = base_snow_y
                    w1_r = base_snow_y * valley_snow_factor
                    w2_r = base_snow_y * valley_snow_factor

                model.add_member_dist_load(m_left, "FY", w1_l, w2_l, case="S")
                model.add_member_dist_load(m_right, "FY", w1_r, w2_r, case="S")

            # 지붕 X방향 풍하중 (양압 + 수평 성분)
            if qz > 0.0:
                p_norm_l = qz * 0.65 * trib_z
                p_norm_r = qz * 0.45 * trib_z
                model.add_member_dist_load(
                    m_left, "FX", -p_norm_l * sin_alpha, -p_norm_l * sin_alpha, case="Wx"
                )
                model.add_member_dist_load(
                    m_left, "FY", +p_norm_l * cos_alpha, +p_norm_l * cos_alpha, case="Wx"
                )
                model.add_member_dist_load(
                    m_right, "FX", +p_norm_r * sin_alpha, +p_norm_r * sin_alpha, case="Wx"
                )
                model.add_member_dist_load(
                    m_right, "FY", +p_norm_r * cos_alpha, +p_norm_r * cos_alpha, case="Wx"
                )

        # 5-3) 등가정적 지진하중 Ex / Ez = Cs * (DL + 0.25 * Lc) 처마 절점 수평력
        w_seis_kpa = dl + 0.25 * lc
        if seismic_cs > 0.0 and w_seis_kpa > 0.0:
            for s_idx in range(n_spans + 1):
                trib_x = 0.5 * span_w if (s_idx == 0 or s_idx == n_spans) else span_w
                v_node = seismic_cs * w_seis_kpa * trib_x * trib_z
                e_node = f"E_{s_idx}_{z_idx}"
                model.add_node_load(e_node, "FX", v_node, case="Ex")
                model.add_node_load(e_node, "FZ", v_node, case="Ez")

    # 5-4) 장변 방향 풍하중 (Wz): z=0 풍상측 박공벽(Cp=+0.8), z=n_bays_z 풍하측 박공벽(Cp=+0.5)
    if qz > 0.0:
        for z_idx, cp_gable in ((0, 0.8), (n_bays_z, 0.5)):
            for s_idx in range(n_spans + 1):
                trib_x = 0.5 * span_w if (s_idx == 0 or s_idx == n_spans) else span_w
                qz_col = qz * cp_gable * trib_x
                for m_col in col_members_by_pos[(s_idx, z_idx)]:
                    model.add_member_dist_load(m_col, "FZ", qz_col, qz_col, case="Wz")
            # 박공 지붕 삼각형 면적 풍하중 -> 마루 절점 집중하중
            f_gable_roof = qz * cp_gable * (0.5 * span_w * roof_h)
            for s_idx in range(n_spans):
                model.add_node_load(f"R_{s_idx}_{z_idx}", "FZ", f_gable_roof, case="Wz")

    # 6) KDS 41 12 00 하중 조합 등록
    for cid, _, factors, _ in LOAD_COMBOS_3D:
        model.add_load_combo(cid, factors)

    # 7) 3D 선형 정적 해석 수행
    _pn_analyze(model)

    # 8) 조합별 결과 추출
    pn_nodes = _pn_nodes(model)
    pn_members = _pn_members(model)

    def _signed_axial_from_disp(
        meta_item: dict[str, Any],
        disp_map_local: dict[str, tuple[float, float, float]],
        mag: float,
    ) -> float:
        """절점 변위 신장량으로 PyNite 버전과 무관하게 인장(+)/압축(-) 부호를 확정합니다."""
        pi = node_coords[meta_item["i"]]
        pj = node_coords[meta_item["j"]]
        ui = disp_map_local[meta_item["i"]]
        uj = disp_map_local[meta_item["j"]]
        lx, ly, lz = pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]
        mem_len = math.sqrt(lx * lx + ly * ly + lz * lz)
        delta_l = (
            ((uj[0] - ui[0]) * lx + (uj[1] - ui[1]) * ly + (uj[2] - ui[2]) * lz) / mem_len
            if mem_len > 1e-9
            else 0.0
        )
        return +mag if delta_l >= 0.0 else -mag

    combo_results: dict[str, dict[str, Any]] = {}
    for cid, formula, _, _ in LOAD_COMBOS_3D:
        ry_all: list[float] = []
        rx_abs_all: list[float] = []
        rz_abs_all: list[float] = []
        rxn_by_node: dict[str, tuple[float, float, float]] = {}

        for n_name in support_nodes:
            nd = pn_nodes[n_name]
            fx = float(nd.RxnFX.get(cid, 0.0))
            fy = float(nd.RxnFY.get(cid, 0.0))
            fz = float(nd.RxnFZ.get(cid, 0.0))
            rxn_by_node[n_name] = (fx, fy, fz)
            ry_all.append(fy)
            rx_abs_all.append(abs(fx))
            rz_abs_all.append(abs(fz))

        max_ry_down = max(ry_all) if ry_all else 0.0
        min_ry_uplift = min(ry_all) if ry_all else 0.0
        max_rx = max(rx_abs_all) if rx_abs_all else 0.0
        max_rz = max(rz_abs_all) if rz_abs_all else 0.0

        disp_by_node: dict[str, tuple[float, float, float]] = {}
        for n_name in node_coords:
            nd = pn_nodes[n_name]
            disp_by_node[n_name] = (
                float(nd.DX.get(cid, 0.0)),
                float(nd.DY.get(cid, 0.0)),
                float(nd.DZ.get(cid, 0.0)),
            )

        # 부재력 (주골조 Mmax/Vmax + X-가새 인장/압축 + 트러스 사재 인장/압축 + 전 부재 컨투어용 맵 산정)
        max_m = 0.0
        max_v = 0.0
        max_brace_tension = 0.0
        max_brace_compression = 0.0
        brace_axial_map: dict[str, float] = {}
        max_truss_web_tension = 0.0
        max_truss_web_compression = 0.0
        truss_web_axial_map: dict[str, float] = {}
        member_axial_map: dict[str, float] = {}
        member_moment_map: dict[str, float] = {}

        for m_name, meta in member_meta.items():
            mem = pn_members[m_name]
            cat = meta["category"]
            if cat in ("column", "rafter"):
                m_val = _pn_member_max_abs_moment(mem, cid)
                max_m = max(max_m, m_val)
                max_v = max(max_v, _pn_member_max_abs_shear(mem, cid))
                a_mag = _pn_member_max_abs_axial(mem, cid)
                member_axial_map[m_name] = round(_signed_axial_from_disp(meta, disp_by_node, a_mag), 3)
                member_moment_map[m_name] = round(m_val, 3)
            elif cat in ("brace_wall", "brace_roof"):
                mag = _pn_member_max_abs_axial(mem, cid)
                signed_val = _signed_axial_from_disp(meta, disp_by_node, mag)
                brace_axial_map[m_name] = signed_val
                member_axial_map[m_name] = round(signed_val, 3)
                member_moment_map[m_name] = 0.0
                if signed_val >= 0.0:
                    max_brace_tension = max(max_brace_tension, mag)
                else:
                    max_brace_compression = max(max_brace_compression, mag)
            elif cat == "truss_web":
                mag = _pn_member_max_abs_axial(mem, cid)
                signed_val = _signed_axial_from_disp(meta, disp_by_node, mag)
                truss_web_axial_map[m_name] = signed_val
                member_axial_map[m_name] = round(signed_val, 3)
                member_moment_map[m_name] = 0.0
                if signed_val >= 0.0:
                    max_truss_web_tension = max(max_truss_web_tension, mag)
                else:
                    max_truss_web_compression = max(max_truss_web_compression, mag)
            else:
                a_mag = _pn_member_max_abs_axial(mem, cid)
                member_axial_map[m_name] = round(_signed_axial_from_disp(meta, disp_by_node, a_mag), 3)
                member_moment_map[m_name] = round(_pn_member_max_abs_moment(mem, cid), 3)

        roof_dv_mm = max(
            (abs(disp_by_node[n][1]) * 1000.0 for n in (ridge_nodes + eave_nodes)),
            default=0.0,
        )
        eave_dx_mm = max(
            (abs(disp_by_node[n][0]) * 1000.0 for n in eave_nodes),
            default=0.0,
        )
        eave_dz_mm = max(
            (abs(disp_by_node[n][2]) * 1000.0 for n in eave_nodes),
            default=0.0,
        )

        combo_results[cid] = {
            "combo_id": cid,
            "formula": formula,
            "ry_max_kn": round(max_ry_down, 2),
            "ry_min_kn": round(min_ry_uplift, 2),
            "rx_max_kn": round(max_rx, 2),
            "rz_max_kn": round(max_rz, 2),
            "m_max_knm": round(max_m, 2),
            "v_max_kn": round(max_v, 2),
            "roof_dv_mm": round(roof_dv_mm, 2),
            "eave_dx_mm": round(eave_dx_mm, 2),
            "eave_dz_mm": round(eave_dz_mm, 2),
            "brace_tension_max_kn": round(max_brace_tension, 2),
            "brace_compression_max_kn": round(max_brace_compression, 2),
            "brace_axial_max_kn": round(max(max_brace_tension, max_brace_compression), 2),
            "truss_web_tension_max_kn": round(max_truss_web_tension, 2),
            "truss_web_compression_max_kn": round(max_truss_web_compression, 2),
            "truss_web_axial_max_kn": round(
                max(max_truss_web_tension, max_truss_web_compression), 2
            ),
            "rxn_by_node": rxn_by_node,
            "disp_by_node": disp_by_node,
            "brace_axial_map": brace_axial_map,
            "truss_web_axial_map": truss_web_axial_map,
            "member_axial_map": member_axial_map,
            "member_moment_map": member_moment_map,
        }

    return {
        "node_coords": node_coords,
        "support_nodes": support_nodes,
        "eave_nodes": eave_nodes,
        "ridge_nodes": ridge_nodes,
        "member_meta": member_meta,
        "combo_results": combo_results,
        "n_nodes": len(node_coords),
        "n_members": len(member_meta),
        "n_braces": sum(1 for m in member_meta.values() if m["category"].startswith("brace_")),
        "n_truss_chords": sum(1 for m in member_meta.values() if m["category"] == "truss_chord"),
        "n_truss_webs": sum(1 for m in member_meta.values() if m["category"] == "truss_web"),
        "truss_girder_active": truss_girder_active,
        "effective_truss_h_m": round(eff_truss_h, 3),
        "truss_pattern": truss_pat,
        "truss_panels": n_truss_panels,
    }


@st.cache_resource(show_spinner="PyNiteFEA 3D 입체 프레임 해석을 수행하는 중입니다...")
def run_cached_3d_analysis(
    file_hash: str,
    params_key: tuple[Any, ...],
    _params: dict[str, Any],
    n_bays_z: int,
    bracing_enabled: bool,
    bracing_area_cm2: float,
    valley_snow_factor: float,
    seismic_cs: float,
    include_eave_chord: bool,
    build_truss_girder: bool = True,
    truss_pattern: str = "warren",
    truss_panels: int = 6,
) -> dict[str, Any]:
    """동일 입력·파라미터에 대한 PyNite 3D 해석 결과를 캐시합니다."""
    _ = (file_hash, params_key)
    return build_and_solve_pynite_3d(
        params=_params,
        n_bays_z=n_bays_z,
        bracing_enabled=bracing_enabled,
        bracing_area_cm2=bracing_area_cm2,
        valley_snow_factor=valley_snow_factor,
        seismic_cs=seismic_cs,
        include_eave_chord=include_eave_chord,
        build_truss_girder=build_truss_girder,
        truss_pattern=truss_pattern,
        truss_panels=truss_panels,
    )


# ---------------------------------------------------------------------------
# 기본 내장 샘플 JSON (업로드 전 즉시 실행 가능)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_sample_struct_json() -> dict[str, Any]:
    """3연동 온실(8.0m × 3연동, He 4.0m, Hr 1.8m, 고정 지점) 샘플 struct_analysis JSON."""
    span_m = 8.0
    frame_spans = 3
    eave_h = 4.0
    roof_h = 1.8
    bay_m = 4.0
    truss_h = 0.50

    nodes: list[dict[str, Any]] = []
    for i in range(frame_spans + 1):
        nodes.append({"id": i, "x_m": i * span_m, "y_m": 0.0})
    for i in range(frame_spans + 1):
        nodes.append({"id": frame_spans + 1 + i, "x_m": i * span_m, "y_m": eave_h})
    for i in range(frame_spans):
        nodes.append(
            {
                "id": (frame_spans + 1) * 2 + i,
                "x_m": i * span_m + span_m / 2.0,
                "y_m": eave_h + roof_h,
            }
        )

    col_a, col_i = 12.16e-4, 187.0e-8
    raf_a, raf_i = 5.21e-4, 41.2e-8

    elements: list[dict[str, Any]] = []
    for i in range(frame_spans + 1):
        role = "col_windward" if i == 0 else ("col_leeward" if i == frame_spans else "col_interior")
        elements.append(
            {
                "id": len(elements) + 1,
                "i": i,
                "j": frame_spans + 1 + i,
                "A_m2": col_a,
                "I_m4": col_i,
                "role": role,
            }
        )
    for i in range(frame_spans):
        left_eave = frame_spans + 1 + i
        right_eave = frame_spans + 1 + i + 1
        ridge = (frame_spans + 1) * 2 + i
        elements.append(
            {"id": len(elements) + 1, "i": left_eave, "j": ridge, "A_m2": raf_a, "I_m4": raf_i, "role": "rafter_left"}
        )
        elements.append(
            {"id": len(elements) + 1, "i": ridge, "j": right_eave, "A_m2": raf_a, "I_m4": raf_i, "role": "rafter_right"}
        )

    supports = [{"node": i, "rx": True, "ry": True, "rz": True} for i in range(frame_spans + 1)]

    sample: dict[str, Any] = {
        "python_solver_schema": "anastruct_pynite_v1",
        "engine_version": "7.0.0",
        "geometry": {
            "span_m": span_m,
            "frame_spans": frame_spans,
            "eave_h_m": eave_h,
            "roof_h_m": roof_h,
            "truss_height_m": truss_h,
            "section_bay_m": bay_m,
            "base_support": "fixed",
            "arch_truss_web_spec": DEFAULT_TRUSS_WEB_SPEC,
        },
        "sections": {"arch_truss_web_spec": DEFAULT_TRUSS_WEB_SPEC},
        "material": {"E_mpa": 205000, "Fy_mpa": 275},
        "loads_kpa": {
            "DL": 0.25,
            "LL_crop": 0.15,
            "LL_maint": 0.20,
            "Snow": 0.50,
            "Wind_qz": 0.55,
            "seismic_cs": 0.08,
        },
        "seismic": {"cs": 0.08},
        "nodes": nodes,
        "elements": elements,
        "supports": supports,
        "governing": {"uls_combo_id": "LC3"},
        "results_by_combo": [
            {"id": "LC1", "maxRyDown_kN": 11.12, "maxRx_kN": 0.21, "maxM_kNm": 8.42, "maxV_kN": 5.31},
            {"id": "LC2", "maxRyDown_kN": 35.15, "maxRx_kN": 0.68, "maxM_kNm": 26.62, "maxV_kN": 16.78},
            {"id": "LC3", "maxRyDown_kN": 39.72, "maxRx_kN": 0.77, "maxM_kNm": 30.08, "maxV_kN": 18.96},
            {"id": "LC4", "maxRyDown_kN": 9.85, "maxRx_kN": 7.62, "maxM_kNm": 12.14, "maxV_kN": 7.62},
            {"id": "LC5", "maxRyDown_kN": 0.00, "maxRx_kN": 7.68, "maxM_kNm": 13.05, "maxV_kN": 7.68},
            {"id": "LC6", "maxRyDown_kN": 17.56, "maxRx_kN": 6.18, "maxM_kNm": 14.32, "maxV_kN": 6.18},
            {"id": "SLS", "maxRyDown_kN": 22.40, "maxRx_kN": 3.45, "maxM_kNm": 16.95, "maxV_kN": 10.68},
        ],
    }
    return sample


# ---------------------------------------------------------------------------
# 데이터프레임 구성 및 스타일링
# ---------------------------------------------------------------------------
def build_tables(
    data: dict[str, Any],
    result_main: dict[str, Any],
    result_braced: dict[str, Any] | None,
    result_unbraced: dict[str, Any] | None,
    bracing_enabled: bool,
    truss_girder_active: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    1) 3D 상세 결과표(full_3d_df: 반력, 양압, 처짐, 트러스 사재 및 X-가새 최대 인장/압축 축력)
    2) JS 1D DSM vs PyNite 3D 교차 검증표(cross_df: CSV 호환 컬럼 + 브레이싱 ON/OFF 비교)
    를 생성합니다.
    """
    js_map = {
        str(r["id"]): r
        for r in data.get("results_by_combo", [])
        if isinstance(r, dict) and "id" in r
    }
    governing_uls = str(data.get("governing", {}).get("uls_combo_id", "LC3"))

    rows_3d: list[dict[str, Any]] = []
    rows_cross: list[dict[str, Any]] = []

    for cid, formula, _, include_in_csv in LOAD_COMBOS_3D:
        res = result_main["combo_results"][cid]
        res_on = result_braced["combo_results"][cid] if result_braced is not None else None
        res_off = result_unbraced["combo_results"][cid] if result_unbraced is not None else None

        # 브레이싱 ON vs OFF 처마 횡변위 감소율(%) = (OFF - ON) / OFF * 100
        drift_red_x: float | None = None
        drift_red_z: float | None = None
        on_dx: float | None = res_on["eave_dx_mm"] if res_on is not None else None
        off_dx: float | None = res_off["eave_dx_mm"] if res_off is not None else None
        if res_on is not None and res_off is not None:
            if res_off["eave_dx_mm"] > 1e-6:
                drift_red_x = round(
                    (res_off["eave_dx_mm"] - res_on["eave_dx_mm"]) / res_off["eave_dx_mm"] * 100.0,
                    1,
                )
            if res_off["eave_dz_mm"] > 1e-6:
                drift_red_z = round(
                    (res_off["eave_dz_mm"] - res_on["eave_dz_mm"]) / res_off["eave_dz_mm"] * 100.0,
                    1,
                )

        combo_label = f"{cid} (ULS)" if cid == governing_uls else cid

        rows_3d.append(
            {
                "조합": combo_label,
                "조합식": formula,
                "Ry(kN)": res["ry_max_kn"],
                "Ry_min(kN)": res["ry_min_kn"],
                "Rx(kN)": res["rx_max_kn"],
                "Rz(kN)": res["rz_max_kn"],
                "Mmax(kN·m)": res["m_max_knm"],
                "Vmax(kN)": res["v_max_kn"],
                "지붕 δv(mm)": res["roof_dv_mm"],
                "처마 δx(mm)": res["eave_dx_mm"],
                "처마 δz(mm)": res["eave_dz_mm"],
                "트러스 사재 인장(kN)": (
                    res["truss_web_tension_max_kn"] if truss_girder_active else None
                ),
                "트러스 사재 압축(kN)": (
                    res["truss_web_compression_max_kn"] if truss_girder_active else None
                ),
                "가새 인장(kN)": res["brace_tension_max_kn"] if bracing_enabled else None,
                "가새 압축(kN)": res["brace_compression_max_kn"] if bracing_enabled else None,
            }
        )

        if include_in_csv:
            # 3D 장변 전용 조합(LC4z, LC6z)은 1D JS 대응값이 없으므로 JS 및 오차 컬럼을 빈칸(None)으로 유지
            is_3d_z_only = cid in ("LC4z", "LC6z")
            js = {} if is_3d_z_only else js_map.get(cid, {})
            js_ry = None if is_3d_z_only else js.get("maxRyDown_kN")
            js_rx = None if is_3d_z_only else js.get("maxRx_kN")
            js_m = None if is_3d_z_only else js.get("maxM_kNm")
            js_v = None if is_3d_z_only else js.get("maxV_kN")

            rows_cross.append(
                {
                    "조합": combo_label,
                    "조합식": formula,
                    "JS Ry(kN)": round(float(js_ry), 2) if js_ry is not None else None,
                    "Py Ry(kN)": res["ry_max_kn"],
                    "JS Rx(kN)": round(float(js_rx), 2) if js_rx is not None else None,
                    "Py Rx(kN)": res["rx_max_kn"],
                    "JS Mmax(kN·m)": round(float(js_m), 2) if js_m is not None else None,
                    "Py Mmax(kN·m)": res["m_max_knm"],
                    "M 오차(%)": safe_rel_error_pct(res["m_max_knm"], js_m),
                    "JS Vmax(kN)": round(float(js_v), 2) if js_v is not None else None,
                    "Py Vmax(kN)": res["v_max_kn"],
                    "V 오차(%)": safe_rel_error_pct(res["v_max_kn"], js_v),
                    "Py Rz(kN)": res["rz_max_kn"],
                    "처마 δx(mm)": res["eave_dx_mm"],
                    "ON δx(mm)": on_dx,
                    "OFF δx(mm)": off_dx,
                    "횡변위 감소율(%)": drift_red_x,
                    "장변변위 감소율(%)": drift_red_z,
                }
            )

    return pd.DataFrame(rows_3d), pd.DataFrame(rows_cross)


COMBO_PLAIN_LABEL_MAP: dict[str, str] = {
    "LC1": "고정하중",
    "LC2": "작물·작업하중",
    "LC3": "지붕 무게·적설",
    "LC4": "단변 강풍",
    "LC5": "바람 들림",
    "LC6": "단변 지진",
    "SLS": "평상시 사용성",
    "LC4z": "장변 강풍",
    "LC6z": "장변 지진",
}


def select_recommended_combos(
    result_3d: dict[str, Any],
    combo_ids_order: list[str] | None = None,
    target_count: int = 4,
) -> tuple[list[str], dict[str, str]]:
    """
    3D 해석 결과(9개 조합)에서 보강·주의가 필요한 핵심 조합과 비전공자용 추천 사유를 자동 추출합니다.
    우선순위:
      1) 양압(인발) 감지 조합 (Ry_min < 0)
      2) 지배 휨모멘트/압축 조합 (Mmax 최대)
      3) 최대 횡변위 조합 (δx 최대 또는 δz 최대)
      4) 중복 제거 후 target_count 미만 시 LC6 / SLS 등으로 보완
    """
    combo_results: dict[str, dict[str, Any]] = result_3d.get("combo_results", {})
    all_ids = [
        cid
        for cid in (combo_ids_order if combo_ids_order is not None else [c[0] for c in LOAD_COMBOS_3D])
        if cid in combo_results
    ]
    if not all_ids:
        return [], {}

    selected_order: list[str] = []
    reasons_by_cid: dict[str, list[str]] = {}

    def _add_pick(cid: str, tag: str) -> None:
        if cid not in combo_results:
            return
        if cid not in selected_order:
            selected_order.append(cid)
        reasons_by_cid.setdefault(cid, [])
        if tag and tag not in reasons_by_cid[cid]:
            reasons_by_cid[cid].append(tag)

    # 1) 양압(인발) 감지 조합 (Ry_min < 0) 우선 포함 — 인발력이 큰 순서대로
    uplift_cids = sorted(
        (cid for cid in all_ids if float(combo_results[cid].get("ry_min_kn", 0.0)) < -1e-4),
        key=lambda cid: float(combo_results[cid].get("ry_min_kn", 0.0)),
    )
    for cid in uplift_cids:
        ry_min = float(combo_results[cid].get("ry_min_kn", 0.0))
        ctx = COMBO_PLAIN_LABEL_MAP.get(cid, cid)
        if cid == "LC5":
            _add_pick(cid, f"{ctx}·양압 {ry_min:.2f} kN")
        else:
            _add_pick(cid, f"{ctx} 양압 {ry_min:.2f} kN")

    # 2) 지배 휨모멘트/압축 조합 (Mmax 최대, 동률 시 Ry 최대)
    max_m_cid = max(
        all_ids,
        key=lambda cid: (
            float(combo_results[cid].get("m_max_knm", 0.0)),
            float(combo_results[cid].get("ry_max_kn", 0.0)),
        ),
    )
    m_ctx = COMBO_PLAIN_LABEL_MAP.get(max_m_cid, max_m_cid)
    m_val = float(combo_results[max_m_cid].get("m_max_knm", 0.0))
    _add_pick(max_m_cid, f"{m_ctx} 지배 · 최대 휨 {m_val:.1f} kN·m")

    # 3) 최대 횡변위 조합 (δx 최대 및 δz 최대)
    max_dx_cid = max(all_ids, key=lambda cid: float(combo_results[cid].get("eave_dx_mm", 0.0)))
    max_dx_val = float(combo_results[max_dx_cid].get("eave_dx_mm", 0.0))
    if max_dx_val > 1e-4:
        dx_ctx = COMBO_PLAIN_LABEL_MAP.get(max_dx_cid, max_dx_cid)
        _add_pick(max_dx_cid, f"{dx_ctx} 횡변위 최대 {max_dx_val:.1f} mm")

    max_dz_cid = max(all_ids, key=lambda cid: float(combo_results[cid].get("eave_dz_mm", 0.0)))
    max_dz_val = float(combo_results[max_dz_cid].get("eave_dz_mm", 0.0))
    if max_dz_val > 1e-4 and (len(selected_order) < target_count or max_dz_cid in selected_order):
        dz_ctx = COMBO_PLAIN_LABEL_MAP.get(max_dz_cid, max_dz_cid)
        if max_dz_cid in selected_order and reasons_by_cid.get(max_dz_cid):
            _add_pick(max_dz_cid, f"장변변위 최대 {max_dz_val:.1f} mm")
        else:
            _add_pick(max_dz_cid, f"{dz_ctx} 장변변위 최대 {max_dz_val:.1f} mm")

    # 4) 4개 미만일 경우 LC6 -> SLS -> 기타 주요 조합 순으로 채움
    fallback_reasons = {
        "LC6": "단변 지진 횡력 검토",
        "SLS": "평상시 처짐·횡변위 검토",
        "LC4": "단변 강풍 검토",
        "LC5": "바람 양압·들림 검토",
        "LC3": "지붕 적설·무게 검토",
        "LC4z": "장변 강풍 검토",
        "LC6z": "장변 지진 검토",
        "LC2": "작물·작업하중 검토",
        "LC1": "고정하중 검토",
    }
    for fb_cid in ("LC6", "SLS", "LC4", "LC5", "LC3", "LC4z", "LC6z", "LC2", "LC1"):
        if len(selected_order) >= target_count:
            break
        if fb_cid in all_ids and fb_cid not in selected_order:
            _add_pick(fb_cid, fallback_reasons.get(fb_cid, "핵심 검토 조합"))

    # 표준 조합 순서(LC1~LC6, SLS, LC4z, LC6z)로 깔끔하게 정렬해 반환
    order_index = {cid: i for i, cid in enumerate(all_ids)}
    ordered_selected = sorted(selected_order, key=lambda cid: order_index.get(cid, 999))
    summary_reasons = {
        cid: " / ".join(reasons_by_cid.get(cid, [])) for cid in ordered_selected
    }
    return ordered_selected, summary_reasons


def style_3d_dataframe(df: pd.DataFrame) -> Any:
    """전치된 3D 상세 결과표(행=해석 항목, 열=조합)에서 양압 인발(Ry_min < 0) 셀을 강조합니다."""

    def highlight_uplift(val: Any) -> str:
        if pd.isna(val):
            return ""
        try:
            if float(val) < -0.05:
                return "background-color: #fff7ed; color: #c2410c; font-weight: 600;"
        except (TypeError, ValueError):
            pass
        return ""

    if "Ry_min(kN)" in df.index:
        styler = df.style.format(lambda v: "-" if pd.isna(v) else f"{float(v):.2f}")
        subset_target = pd.IndexSlice[["Ry_min(kN)"], :]
    else:
        num_cols = [c for c in df.columns if c not in ("조합", "조합식")]
        fmt = {c: (lambda v: "-" if pd.isna(v) else f"{float(v):.2f}") for c in num_cols}
        styler = df.style.format(fmt)
        subset_target = ["Ry_min(kN)"] if "Ry_min(kN)" in df.columns else None

    if subset_target is None:
        return styler
    if hasattr(styler, "map"):
        return styler.map(highlight_uplift, subset=subset_target)
    return styler.applymap(highlight_uplift, subset=subset_target)


def build_stage_comparison_dataframe(
    stage_results: list[tuple[str, str, str, dict[str, Any]]],
    combo_id: str,
    js_combo_map: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, float | None, float | None]:
    """
    비전공자용 4단계 보강 효과 비교표 DataFrame과 선택 조합의 1D JS 기준(Mmax, Ry)을 생성합니다.
    """
    is_3d_z_only = combo_id in ("LC4z", "LC6z")
    js_rec = {} if is_3d_z_only else js_combo_map.get(combo_id, {})
    js_m_raw = None if is_3d_z_only else js_rec.get("maxM_kNm")
    js_ry_raw = None if is_3d_z_only else js_rec.get("maxRyDown_kN")
    js_m: float | None = float(js_m_raw) if js_m_raw is not None else None
    js_ry: float | None = float(js_ry_raw) if js_ry_raw is not None else None

    rows: list[dict[str, Any]] = []
    for stage_label, model_desc, role_summary, res_3d in stage_results:
        c_res = res_3d["combo_results"][combo_id]
        m_val = float(c_res["m_max_knm"])
        ry_val = float(c_res["ry_max_kn"])
        dx_val = float(c_res["eave_dx_mm"])
        dz_val = float(c_res["eave_dz_mm"])

        if is_3d_z_only:
            delta_str = "3D 전용 (1D 없음)"
        elif js_m is not None and abs(js_m) > 1e-9:
            diff_pct = (m_val - js_m) / abs(js_m) * 100.0
            if diff_pct <= -0.05:
                delta_str = f"{diff_pct:+.1f}% 감소"
            elif diff_pct >= 0.05:
                delta_str = f"{diff_pct:+.1f}% 증가"
            else:
                delta_str = "0.0% (유사)"
        else:
            delta_str = "-"

        rows.append(
            {
                "단계": stage_label,
                "모델 구성 (쉬운 설명)": model_desc,
                "지붕 휨모멘트 Mmax (kN·m)": round(m_val, 2),
                "1D 대비 변화": delta_str,
                "기둥 수직반력 Ry (kN)": round(ry_val, 2),
                "단변 흔들림 δx (mm)": round(dx_val, 2),
                "장변 흔들림 δz (mm)": round(dz_val, 2),
                "핵심 역할 (요약)": role_summary,
            }
        )

    return pd.DataFrame(rows), js_m, js_ry


def style_stage_comparison_dataframe(df: pd.DataFrame) -> Any:
    """4단계 구조 보강 효과 비교표에 가독성 높은 서식과 저감 효과 강조를 적용합니다."""

    def highlight_delta(val: Any) -> str:
        s = str(val or "")
        if "감소" in s:
            return "background-color: #ecfdf5; color: #047857; font-weight: 600;"
        if "증가" in s:
            return "background-color: #fff7ed; color: #c2410c; font-weight: 600;"
        return "color: #475569;"

    def highlight_final_stage(row: pd.Series) -> list[str]:
        if "4단계" in str(row.get("단계", "")):
            return ["background-color: #f0f9ff; font-weight: 600;" for _ in row]
        return ["" for _ in row]

    num_cols = [
        "지붕 휨모멘트 Mmax (kN·m)",
        "기둥 수직반력 Ry (kN)",
        "단변 흔들림 δx (mm)",
        "장변 흔들림 δz (mm)",
    ]
    fmt = {
        c: (lambda v: "-" if pd.isna(v) else f"{float(v):.2f}")
        for c in num_cols
        if c in df.columns
    }
    styler = df.style.format(fmt).apply(highlight_final_stage, axis=1)
    if "1D 대비 변화" in df.columns:
        if hasattr(styler, "map"):
            styler = styler.map(highlight_delta, subset=["1D 대비 변화"])
        else:
            styler = styler.applymap(highlight_delta, subset=["1D 대비 변화"])
    return styler


def transpose_cross_dataframe_for_display(
    df: pd.DataFrame,
    index_name: str = "검증 항목",
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """
    화면 출력 전용으로 하중 조합별 표(cross_df / full_3d_df)를 전치합니다.
    - 열(Column): 조합(LC1, LC2, ..., LC6z)
    - 행 인덱스(`index_name`): 반력·모멘트·전단력·처짐·축력·오차 등 각 해석/검증 항목
    - 조합식은 글자 잘림 방지를 위해 하단 각주용 리스트로 분리해 반환합니다.
    """
    formulas: list[tuple[str, str]] = []
    if "조합" in df.columns and "조합식" in df.columns:
        formulas = [
            (str(cid), str(formula))
            for cid, formula in zip(df["조합"].tolist(), df["조합식"].tolist())
        ]

    metric_cols = [c for c in df.columns if c not in ("조합", "조합식")]
    work = df.set_index("조합")[metric_cols].copy()
    for col in work.columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    transposed = work.T
    transposed.index.name = index_name
    transposed.columns.name = None
    return transposed, formulas


def style_cross_dataframe(df: pd.DataFrame, threshold_pct: float) -> Any:
    """전치된 교차 검증표(행=검증 항목, 열=조합)에서 오차 초과 및 감소율 행을 강조합니다."""

    def highlight_err(val: Any) -> str:
        if pd.isna(val):
            return ""
        try:
            if float(val) > threshold_pct:
                return "background-color: #fff1f2; color: #be123c; font-weight: 600;"
        except (TypeError, ValueError):
            pass
        return ""

    def highlight_reduction(val: Any) -> str:
        if pd.isna(val):
            return ""
        try:
            if float(val) > 5.0:
                return "background-color: #ecfdf5; color: #047857; font-weight: 600;"
        except (TypeError, ValueError):
            pass
        return ""

    err_rows = [r for r in ("M 오차(%)", "V 오차(%)") if r in df.index]
    red_rows = [
        r for r in ("횡변위 감소율(%)", "장변변위 감소율(%)") if r in df.index
    ]

    styler = df.style.format(lambda v: "-" if pd.isna(v) else f"{float(v):.2f}")
    if red_rows:
        styler = styler.format(
            lambda v: "-" if pd.isna(v) else f"{float(v):.1f}%",
            subset=pd.IndexSlice[red_rows, :],
        )

    if hasattr(styler, "map"):
        if err_rows:
            styler = styler.map(highlight_err, subset=pd.IndexSlice[err_rows, :])
        if red_rows:
            styler = styler.map(highlight_reduction, subset=pd.IndexSlice[red_rows, :])
    else:
        if err_rows:
            styler = styler.applymap(highlight_err, subset=pd.IndexSlice[err_rows, :])
        if red_rows:
            styler = styler.applymap(highlight_reduction, subset=pd.IndexSlice[red_rows, :])
    return styler


# ---------------------------------------------------------------------------
# Matplotlib 3D 시각화 (원형 프레임 vs 변형 형상 + 반력 화살표) & Plotly 3D 뷰어
# ---------------------------------------------------------------------------
def _compute_3d_scale_factor(
    node_coords: dict[str, tuple[float, float, float]],
    disp_map: dict[str, tuple[float, float, float]],
    manual_scale: float | None = None,
) -> float:
    """3D 변형도 자동 확대 배율을 산정합니다."""
    pts_x = np.array([c[0] for c in node_coords.values()], dtype=float)
    pts_y = np.array([c[2] for c in node_coords.values()], dtype=float)
    pts_z = np.array([c[1] for c in node_coords.values()], dtype=float)
    char_dim = max(float(np.ptp(pts_x)), float(np.ptp(pts_y)), float(np.ptp(pts_z)), 1.0)

    max_disp_m = max(
        (math.sqrt(dx * dx + dy * dy + dz * dz) for dx, dy, dz in disp_map.values()),
        default=0.0,
    )
    if manual_scale is not None and manual_scale > 0:
        return float(manual_scale)
    if max_disp_m > 1e-7:
        raw_scale = (0.09 * char_dim) / max_disp_m
        return float(np.clip(raw_scale, 5.0, 400.0))
    return 1.0


def _set_equal_3d_bounds(ax: Any, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> None:
    """Matplotlib 3D 축 범위를 설정하고 set_box_aspect()를 구/신버전 안전하게 적용합니다."""
    x_mid, y_mid = float(np.mean(xs)), float(np.mean(ys))
    x_span = max(float(np.ptp(xs)), 1.0)
    y_span = max(float(np.ptp(ys)), 1.0)
    z_span = max(float(np.ptp(zs)), 1.0)
    max_xy = max(x_span, y_span)
    pad_xy = max_xy * 0.58
    ax.set_xlim(x_mid - pad_xy, x_mid + pad_xy)
    ax.set_ylim(y_mid - pad_xy, y_mid + pad_xy)
    ax.set_zlim(-max(z_span * 0.35, 1.5), max(float(np.max(zs)) * 1.35, 4.0))
    if hasattr(ax, "set_box_aspect"):
        try:
            ax.set_box_aspect((max_xy, max_xy, max(z_span * 1.45, max_xy * 0.42)))
        except Exception:
            pass


def _add_3d_segments(
    ax: Any,
    segs: list[list[tuple[float, float, float]]],
    color: str,
    linewidth: float,
    linestyle: str = "-",
    alpha: float = 0.9,
) -> None:
    """Line3DCollection으로 3D 선분을 추가하고, Matplotlib 버전 오류 시 ax.plot으로 안전 대체합니다."""
    if not segs:
        return
    try:
        coll = Line3DCollection(
            segs,
            colors=color,
            linewidths=linewidth,
            linestyles=linestyle,
            alpha=alpha,
        )
        ax.add_collection3d(coll)
    except Exception:
        for p0, p1 in segs:
            ax.plot(
                [p0[0], p1[0]],
                [p0[1], p1[1]],
                [p0[2], p1[2]],
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                alpha=alpha,
            )


def _draw_3d_arrow(
    ax: Any,
    x: float,
    y: float,
    z: float,
    u: float,
    v: float,
    w: float,
    color: str,
    linewidth: float,
    arrow_length_ratio: float = 0.25,
) -> None:
    """ax.quiver()로 3D 화살표를 그리고 실패 시 단순 3D 선분(ax.plot) + 마커로 대체합니다."""
    try:
        ax.quiver(
            x,
            y,
            z,
            u,
            v,
            w,
            color=color,
            linewidth=linewidth,
            arrow_length_ratio=arrow_length_ratio,
        )
    except Exception:
        ax.plot(
            [x, x + u],
            [y, y + v],
            [z, z + w],
            color=color,
            linewidth=linewidth,
        )
        try:
            ax.scatter([x + u], [y + v], [z + w], color=color, marker="o", s=14)
        except Exception:
            pass


def build_3d_diagram_png_bytes(
    result_3d: dict[str, Any],
    combo_id: str,
    elev: float = 24.0,
    azim: float = -58.0,
    manual_scale: float | None = None,
    dpi: int = 150,
) -> tuple[bytes | None, float, str | None]:
    """
    선택된 하중 조합에 대해:
      - 좌측: 원형 3D 프레임(회색 점선) vs 변형된 3D 형상(실선, 확대 배율 자동) + 가새 축력 표시
      - 우측: 지점 반력 3D 화살표 (압축/인발 색상 구분) 및 주요 수치 요약
    를 2-패널 PNG 바이트로 렌더링합니다.
    실패 시 예외를 숨기지 않고 (None, scale_factor, traceback_str)을 반환합니다.
    """
    node_coords: dict[str, tuple[float, float, float]] = result_3d["node_coords"]
    member_meta: dict[str, dict[str, Any]] = result_3d["member_meta"]
    support_nodes: list[str] = result_3d["support_nodes"]
    res = result_3d["combo_results"][combo_id]
    disp_map: dict[str, tuple[float, float, float]] = res["disp_by_node"]
    rxn_map: dict[str, tuple[float, float, float]] = res["rxn_by_node"]
    brace_ax_map: dict[str, float] = res["brace_axial_map"]

    # 좌표 매핑: PyNite (X=스팬, Y=높이, Z=장변) -> Matplotlib 3D (x=X, y=Z, z=Y)
    pts_x = np.array([c[0] for c in node_coords.values()], dtype=float)
    pts_y = np.array([c[2] for c in node_coords.values()], dtype=float)
    pts_z = np.array([c[1] for c in node_coords.values()], dtype=float)
    scale_factor = _compute_3d_scale_factor(node_coords, disp_map, manual_scale)

    def _orig_pt(n_name: str) -> tuple[float, float, float]:
        x, y, z = node_coords[n_name]
        return (x, z, y)

    def _def_pt(n_name: str) -> tuple[float, float, float]:
        x, y, z = node_coords[n_name]
        dx, dy, dz = disp_map.get(n_name, (0.0, 0.0, 0.0))
        return (x + dx * scale_factor, z + dz * scale_factor, y + dy * scale_factor)

    fig = None
    try:
        fig = plt.figure(figsize=(15.2, 7.1), dpi=dpi, facecolor="white")
        ax1 = fig.add_subplot(1, 2, 1, projection="3d", facecolor="white")
        ax2 = fig.add_subplot(1, 2, 2, projection="3d", facecolor="white")

        formula_ascii = COMBO_ASCII_MAP.get(combo_id, combo_id)
        fig.suptitle(
            f"PyNite 3D Frame Analysis - {combo_id}: {formula_ascii}  (Scale x{scale_factor:.1f})",
            fontsize=12.6,
            fontweight="bold",
            color="#1e3a8a",
            y=0.975,
        )
        summary_parts = [
            f"Mmax {res['m_max_knm']:.2f} kNm",
            f"Vmax {res['v_max_kn']:.2f} kN",
            f"Ry_min {res['ry_min_kn']:.2f} kN",
            f"dv {res['roof_dv_mm']:.2f} mm",
            f"dx {res['eave_dx_mm']:.2f} mm",
            f"Brace T/C {res['brace_tension_max_kn']:.2f}/{res['brace_compression_max_kn']:.2f} kN",
        ]
        if result_3d.get("truss_girder_active"):
            summary_parts.append(
                f"TrussWeb T/C {res['truss_web_tension_max_kn']:.2f}/{res['truss_web_compression_max_kn']:.2f} kN"
            )
        fig.text(
            0.5,
            0.926,
            "  |  ".join(summary_parts),
            ha="center",
            va="center",
            fontsize=8.6,
            color="#1e3a8a",
            bbox=dict(
                boxstyle="round,pad=0.32",
                facecolor="#f8fbff",
                edgecolor="#bfdbfe",
                linewidth=0.9,
            ),
        )

        # ----- Panel 1: Undeflected (gray dashed) vs Deformed (solid, realistic member thickness) -----
        orig_frame_segs: list[list[tuple[float, float, float]]] = []
        orig_truss_segs: list[list[tuple[float, float, float]]] = []
        orig_brace_segs: list[list[tuple[float, float, float]]] = []
        def_col_segs: list[list[tuple[float, float, float]]] = []
        def_raf_segs: list[list[tuple[float, float, float]]] = []
        def_tie_segs: list[list[tuple[float, float, float]]] = []
        def_truss_chord_segs: list[list[tuple[float, float, float]]] = []
        def_truss_web_segs: list[list[tuple[float, float, float]]] = []
        def_brace_tens_segs: list[list[tuple[float, float, float]]] = []
        def_brace_comp_segs: list[list[tuple[float, float, float]]] = []

        for m_name, meta in member_meta.items():
            ni, nj = meta["i"], meta["j"]
            p0, p1 = _orig_pt(ni), _orig_pt(nj)
            q0, q1 = _def_pt(ni), _def_pt(nj)
            cat = meta["category"]

            if cat.startswith("brace_"):
                orig_brace_segs.append([p0, p1])
                ax_val = brace_ax_map.get(m_name, 0.0)
                if ax_val >= 0.0:
                    def_brace_tens_segs.append([q0, q1])
                else:
                    def_brace_comp_segs.append([q0, q1])
            elif cat in ("truss_chord", "chord"):
                orig_truss_segs.append([p0, p1])
                def_truss_chord_segs.append([q0, q1])
            elif cat == "truss_web":
                orig_truss_segs.append([p0, p1])
                def_truss_web_segs.append([q0, q1])
            else:
                orig_frame_segs.append([p0, p1])
                if cat == "column":
                    def_col_segs.append([q0, q1])
                elif cat == "rafter":
                    def_raf_segs.append([q0, q1])
                else:
                    def_tie_segs.append([q0, q1])

        # 현실적인 유리온실 부재 두께 비례: 주 기둥 > 래프터 > 트러스 상·하현재 > 퍼린 > X-가새 > 트러스 사재
        _add_3d_segments(ax1, orig_frame_segs, "#94a3b8", 0.65, "--", 0.50)
        _add_3d_segments(ax1, orig_truss_segs, "#cbd5e1", 0.42, ":", 0.35)
        _add_3d_segments(ax1, orig_brace_segs, "#cbd5e1", 0.45, ":", 0.38)
        _add_3d_segments(ax1, def_tie_segs, "#64748b", 1.15, "-", 0.88)
        _add_3d_segments(ax1, def_truss_web_segs, "#06b6d4", 0.85, "-", 0.92)
        _add_3d_segments(ax1, def_truss_chord_segs, "#0d9488", 1.45, "-", 0.95)
        _add_3d_segments(ax1, def_brace_tens_segs, "#16a34a", 1.05, "-", 0.90)
        _add_3d_segments(ax1, def_brace_comp_segs, "#ea580c", 1.05, "-", 0.90)
        _add_3d_segments(ax1, def_raf_segs, "#2563eb", 1.85, "-", 0.96)
        _add_3d_segments(ax1, def_col_segs, "#0f172a", 2.50, "-", 0.98)

        # 지점 마커
        sup_pts = np.array([_orig_pt(n) for n in support_nodes], dtype=float)
        if len(sup_pts) > 0:
            ax1.scatter(sup_pts[:, 0], sup_pts[:, 1], sup_pts[:, 2], c="#dc2626", marker="^", s=34, zorder=5)

        # 빈 3D plot([], [], []) 대신 안전한 2D Line2D 프록시 핸들로 범례 구성
        legend_handles_1 = [
            Line2D([0], [0], color="#94a3b8", linestyle="--", linewidth=0.9, label="Undeflected"),
            Line2D([0], [0], color="#0f172a", linewidth=2.4, label="Main Column"),
            Line2D([0], [0], color="#2563eb", linewidth=1.8, label="Roof Rafter"),
        ]
        if def_truss_chord_segs:
            legend_handles_1.append(
                Line2D([0], [0], color="#0d9488", linewidth=1.45, label="Truss Girder Chords")
            )
        if def_truss_web_segs:
            legend_handles_1.append(
                Line2D([0], [0], color="#06b6d4", linewidth=0.95, label="Truss Lattice Webs")
            )
        if orig_brace_segs:
            legend_handles_1.append(
                Line2D([0], [0], color="#16a34a", linewidth=1.15, label="X-Bracing Tension (+)")
            )
            legend_handles_1.append(
                Line2D([0], [0], color="#ea580c", linewidth=1.15, label="X-Bracing Comp. (-)")
            )
        ax1.legend(
            handles=legend_handles_1,
            loc="upper left",
            fontsize=7.2,
            frameon=True,
            facecolor="white",
            edgecolor="#e2e8f0",
        )

        ax1.set_title(
            f"Deformed 3D Shape (x{scale_factor:.1f}) | dv={res['roof_dv_mm']:.1f}mm, dx={res['eave_dx_mm']:.1f}mm, dz={res['eave_dz_mm']:.1f}mm",
            fontsize=9.6,
            fontweight="semibold",
            color="#1e293b",
            pad=8,
        )
        ax1.set_xlabel("Span X (m)", fontsize=8.5, labelpad=6)
        ax1.set_ylabel("Bay Z (m)", fontsize=8.5, labelpad=6)
        ax1.set_zlabel("Height Y (m)", fontsize=8.5, labelpad=4)
        ax1.view_init(elev=elev, azim=azim)
        _set_equal_3d_bounds(ax1, pts_x, pts_y, pts_z)

        # ----- Panel 2: Support Reaction Arrows (3D) -----
        _add_3d_segments(ax2, orig_frame_segs, "#cbd5e1", 1.05, "-", 0.85)
        _add_3d_segments(ax2, orig_truss_segs, "#99f6e4", 0.70, "-", 0.72)
        _add_3d_segments(ax2, orig_brace_segs, "#bbf7d0", 0.65, ":", 0.72)
        if len(sup_pts) > 0:
            ax2.scatter(sup_pts[:, 0], sup_pts[:, 1], sup_pts[:, 2], c="#0f172a", marker="s", s=26, zorder=5)

        max_rxn_mag = max(
            (math.sqrt(fx * fx + fy * fy + fz * fz) for fx, fy, fz in rxn_map.values()),
            default=1.0,
        )
        arrow_unit = max(float(np.ptp(pts_z)) * 0.42, 1.4) / max(max_rxn_mag, 1e-6)

        for n_name in support_nodes:
            px, py_plot, pz_plot = _orig_pt(n_name)
            fx, fy, fz = rxn_map[n_name]
            # 수직 반력 화살표 (Ry > 0: 상향 지지반력 파란색 / Ry < 0: 하향 인발 저항 빨간색)
            if abs(fy) > 0.05:
                v_len = fy * arrow_unit
                v_color = "#dc2626" if fy < 0 else "#0284c7"
                _draw_3d_arrow(
                    ax2,
                    px,
                    py_plot,
                    pz_plot - v_len,
                    0.0,
                    0.0,
                    v_len,
                    color=v_color,
                    linewidth=1.7,
                    arrow_length_ratio=0.25,
                )
            # 수평 반력 화살표 (Rx, Rz)
            if math.hypot(fx, fz) > 0.05:
                _draw_3d_arrow(
                    ax2,
                    px,
                    py_plot,
                    pz_plot,
                    fx * arrow_unit,
                    fz * arrow_unit,
                    0.0,
                    color="#7c3aed",
                    linewidth=1.4,
                    arrow_length_ratio=0.28,
                )
            if abs(fy) >= max_rxn_mag * 0.35 or fy < -0.5:
                try:
                    ax2.text(
                        px,
                        py_plot,
                        pz_plot - max(0.45, abs(fy) * arrow_unit * 0.45),
                        f"{fy:.1f}",
                        fontsize=7.2,
                        color="#b91c1c" if fy < 0 else "#0369a1",
                        ha="center",
                    )
                except Exception:
                    pass

        legend_handles_2 = [
            Line2D([0], [0], color="#0284c7", linewidth=1.8, label="Ry Compression (+)"),
            Line2D([0], [0], color="#dc2626", linewidth=1.8, label="Ry Uplift (-)"),
            Line2D([0], [0], color="#7c3aed", linewidth=1.5, label="Horizontal Rx / Rz"),
        ]
        ax2.legend(
            handles=legend_handles_2,
            loc="upper left",
            fontsize=8,
            frameon=True,
            facecolor="white",
            edgecolor="#e2e8f0",
        )

        ax2.set_title(
            f"Support Reactions (kN) | Ry={res['ry_max_kn']:.2f}, Ry_min={res['ry_min_kn']:.2f}, Rx={res['rx_max_kn']:.2f}, Rz={res['rz_max_kn']:.2f}",
            fontsize=9.6,
            fontweight="semibold",
            color="#1e293b",
            pad=8,
        )
        ax2.set_xlabel("Span X (m)", fontsize=8.5, labelpad=6)
        ax2.set_ylabel("Bay Z (m)", fontsize=8.5, labelpad=6)
        ax2.set_zlabel("Height Y (m)", fontsize=8.5, labelpad=4)
        ax2.view_init(elev=elev, azim=azim)
        _set_equal_3d_bounds(ax2, pts_x, pts_y, pts_z)

        for ax in (ax1, ax2):
            ax.tick_params(labelsize=7.5, colors="#475569")
            for axis_name, rgba in (
                ("xaxis", (0.98, 0.99, 1.0, 0.6)),
                ("yaxis", (0.98, 0.99, 1.0, 0.6)),
                ("zaxis", (0.95, 0.97, 0.99, 0.7)),
            ):
                try:
                    getattr(ax, axis_name).pane.set_facecolor(rgba)
                except Exception:
                    pass

        fig.subplots_adjust(left=0.02, right=0.98, top=0.855, bottom=0.04, wspace=0.06)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        return buf.getvalue(), scale_factor, None
    except Exception:
        return None, scale_factor, traceback.format_exc()
    finally:
        if fig is not None:
            plt.close(fig)


PLOTLY_ENG_COLORSCALE: list[list[Any]] = [
    [0.00, "#2563eb"],  # 파랑 (최소)
    [0.25, "#06b6d4"],  # 청록
    [0.50, "#22c55e"],  # 초록
    [0.75, "#eab308"],  # 노랑
    [1.00, "#dc2626"],  # 빨강 (최대)
]

PLOTLY_DIVERGING_AXIAL_COLORSCALE: list[list[Any]] = [
    [0.00, "#1d4ed8"],  # 진한 파랑 (최대 압축 -)
    [0.32, "#38bdf8"],  # 연파랑
    [0.50, "#94a3b8"],  # 중립 (0 kN)
    [0.68, "#f97316"],  # 주황
    [1.00, "#dc2626"],  # 빨강 (최대 인장 +)
]

PLOTLY_REACTION_COLORSCALE: list[list[Any]] = [
    [0.00, "#dc2626"],  # 빨강 (양압 인발 -)
    [0.45, "#f97316"],  # 주황
    [0.50, "#94a3b8"],  # 0 kN
    [0.75, "#38bdf8"],  # 하늘
    [1.00, "#0284c7"],  # 파랑 (압축 지지 +)
]

MEMBER_CATEGORY_KR: dict[str, str] = {
    "column": "주 기둥",
    "rafter": "지붕 래프터",
    "tie_beam": "하현재 연결보",
    "purlin": "처마 타이/마루 중도리",
    "side_girt": "측벽 가로바",
    "truss_chord": "트러스 상·하현재",
    "chord": "처마 수평 타이",
    "truss_web": "트러스 사재",
    "brace_wall": "측벽 X-브레이싱",
    "brace_roof": "지붕 X-브레이싱",
}


def build_plotly_3d_figure(
    result_3d: dict[str, Any],
    combo_id: str,
    scale_factor: float,
    view_mode: str = "displacement",
    force_metric: str = "moment",
) -> Any:
    """
    마우스 회전·확대 가능한 Plotly 3D 인터랙티브 컬러 컨투어 뷰어를 생성합니다.
    - view_mode == "displacement": 절점·부재 변형량(mm) 컬러맵 (파랑→초록→노랑→빨강)
    - view_mode == "force": 부재력 컬러맵 (force_metric="moment": |M| kN·m / "axial": 축력 N kN)
    - view_mode == "reactions": 수직 압축(+), 양압 인발(- 빨간색 강조), 수평반력 3D 화살표
    """
    if not PLOTLY_AVAILABLE or go is None:
        return None

    node_coords: dict[str, tuple[float, float, float]] = result_3d["node_coords"]
    member_meta: dict[str, dict[str, Any]] = result_3d["member_meta"]
    support_nodes: list[str] = result_3d["support_nodes"]
    res = result_3d["combo_results"][combo_id]
    disp_map: dict[str, tuple[float, float, float]] = res["disp_by_node"]
    rxn_map: dict[str, tuple[float, float, float]] = res["rxn_by_node"]
    brace_ax_map: dict[str, float] = res.get("brace_axial_map", {})
    truss_web_ax_map: dict[str, float] = res.get("truss_web_axial_map", {})
    member_axial_map: dict[str, float] = res.get("member_axial_map", {})
    member_moment_map: dict[str, float] = res.get("member_moment_map", {})

    def _orig_pt(n_name: str) -> tuple[float, float, float]:
        x, y, z = node_coords[n_name]
        return (x, z, y)

    def _def_pt(n_name: str) -> tuple[float, float, float]:
        x, y, z = node_coords[n_name]
        dx, dy, dz = disp_map.get(n_name, (0.0, 0.0, 0.0))
        return (x + dx * scale_factor, z + dz * scale_factor, y + dy * scale_factor)

    def _node_disp_mm(n_name: str) -> float:
        dx, dy, dz = disp_map.get(n_name, (0.0, 0.0, 0.0))
        return math.sqrt(dx * dx + dy * dy + dz * dz) * 1000.0

    def _member_axial(m_name: str) -> float:
        if m_name in member_axial_map:
            return float(member_axial_map[m_name])
        if m_name in brace_ax_map:
            return float(brace_ax_map[m_name])
        if m_name in truss_web_ax_map:
            return float(truss_web_ax_map[m_name])
        return 0.0

    def _member_moment(m_name: str) -> float:
        return float(member_moment_map.get(m_name, 0.0))

    def _flatten_segs(
        segs: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    ) -> tuple[list[float | None], list[float | None], list[float | None]]:
        xs: list[float | None] = []
        ys: list[float | None] = []
        zs: list[float | None] = []
        for p0, p1 in segs:
            xs.extend([p0[0], p1[0], None])
            ys.extend([p0[1], p1[1], None])
            zs.extend([p0[2], p1[2], None])
        return xs, ys, zs

    fig = go.Figure()

    def _add_flat_trace(
        segs: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
        name: str,
        color: str,
        width: float,
        dash: str = "solid",
        opacity: float = 0.95,
    ) -> None:
        if not segs:
            return
        xs, ys, zs = _flatten_segs(segs)
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                name=name,
                line=dict(color=color, width=width, dash=dash),
                opacity=opacity,
                hoverinfo="skip",
            )
        )

    def _add_contour_lines(
        items: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]],
        name: str,
        width: float,
        colorscale: list[list[Any]],
        cmin: float,
        cmax: float,
        opacity: float = 0.96,
    ) -> None:
        """변형 부재 선분을 연속 컬러맵으로 렌더링합니다."""
        if not items:
            return
        xs: list[float | None] = []
        ys: list[float | None] = []
        zs: list[float | None] = []
        cs: list[float] = []
        for q0, q1, v0, v1 in items:
            xs.extend([q0[0], q1[0], None])
            ys.extend([q0[1], q1[1], None])
            zs.extend([q0[2], q1[2], None])
            cs.extend([v0, v1, v1])
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                name=name,
                line=dict(
                    color=cs,
                    colorscale=colorscale,
                    cmin=cmin,
                    cmax=cmax,
                    width=width,
                    showscale=False,
                ),
                opacity=opacity,
                hoverinfo="skip",
            )
        )

    def _add_colorbar_anchor(
        title_text: str,
        colorscale: list[list[Any]],
        cmin: float,
        cmax: float,
        tickformat: str = ".2f",
    ) -> None:
        """우측 고정 컬러바를 렌더링하는 경량 앵커 트레이스(범례 토글에 영향받지 않음)."""
        ref_pt = next(iter(node_coords.values()), (0.0, 0.0, 0.0))
        fig.add_trace(
            go.Scatter3d(
                x=[ref_pt[0], ref_pt[0]],
                y=[ref_pt[2], ref_pt[2]],
                z=[ref_pt[1], ref_pt[1]],
                mode="markers",
                showlegend=False,
                hoverinfo="skip",
                marker=dict(
                    size=0.001,
                    opacity=0.0,
                    color=[cmin, cmax],
                    colorscale=colorscale,
                    cmin=cmin,
                    cmax=cmax,
                    showscale=True,
                    colorbar=dict(
                        title=dict(text=title_text, side="right", font=dict(size=12, color="#0f172a")),
                        x=1.02,
                        y=0.5,
                        len=0.78,
                        thickness=16,
                        outlinewidth=1,
                        outlinecolor="#cbd5e1",
                        bgcolor="rgba(255,255,255,0.92)",
                        tickfont=dict(size=10.5, color="#334155"),
                        tickformat=tickformat,
                    ),
                ),
            )
        )

    # 1) 공통 원형 골조 (회색 점선)
    orig_frame: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for meta in member_meta.values():
        cat = meta["category"]
        if cat in ("column", "rafter", "tie_beam", "purlin", "side_girt", "truss_chord", "chord"):
            orig_frame.append((_orig_pt(meta["i"]), _orig_pt(meta["j"])))
    _add_flat_trace(
        orig_frame,
        "원형 골조 (Undeflected)",
        "#94a3b8",
        1.5,
        dash="dash",
        opacity=0.45,
    )

    # 2) 공통 부재 중앙 툴팁 데이터 준비 (부재 ID, 변위 mm, 축력 kN, 모멘트 kN·m)
    mid_x: list[float] = []
    mid_y: list[float] = []
    mid_z: list[float] = []
    mid_text: list[str] = []
    mid_val_disp: list[float] = []
    mid_val_force: list[float] = []

    node_disp_mm_map = {n_name: _node_disp_mm(n_name) for n_name in node_coords}
    max_disp_mm = max(node_disp_mm_map.values(), default=0.0)
    disp_cmax = max(max_disp_mm, 0.1)

    all_m_vals = [_member_moment(m) for m in member_meta]
    all_a_vals = [_member_axial(m) for m in member_meta]
    max_moment_knm = max(all_m_vals, default=0.0)
    max_axial_abs_kn = max((abs(v) for v in all_a_vals), default=0.0)

    for m_name, meta in member_meta.items():
        ni, nj = meta["i"], meta["j"]
        q0, q1 = _def_pt(ni), _def_pt(nj)
        d0_mm = node_disp_mm_map[ni]
        d1_mm = node_disp_mm_map[nj]
        d_avg_mm = 0.5 * (d0_mm + d1_mm)
        d_max_mm = max(d0_mm, d1_mm)
        ax_kn = _member_axial(m_name)
        m_knm = _member_moment(m_name)
        ax_tag = "인장 +" if ax_kn > 1e-4 else ("압축 -" if ax_kn < -1e-4 else "0")
        cat_label = MEMBER_CATEGORY_KR.get(meta["category"], meta["category"])

        mid_x.append(0.5 * (q0[0] + q1[0]))
        mid_y.append(0.5 * (q0[1] + q1[1]))
        mid_z.append(0.5 * (q0[2] + q1[2]))
        mid_val_disp.append(d_avg_mm)
        mid_val_force.append(ax_kn if force_metric == "axial" else m_knm)
        mid_text.append(
            f"<b>부재 {m_name}</b> ({cat_label})<br>"
            f"절점: {ni} → {nj}<br>"
            f"변위: 평균 {d_avg_mm:.2f} mm (최대 {d_max_mm:.2f} mm)<br>"
            f"축력 N: {ax_kn:+.2f} kN ({ax_tag})<br>"
            f"휨모멘트 |M|: {m_knm:.2f} kN·m"
        )

    # 3) 표시 모드별 3D 컨투어 / 반력 벡터 구성
    mode_title = ""
    if view_mode == "displacement":
        mode_title = f"변위 컨투어 ({combo_id}, ×{scale_factor:.1f} · 최대 {max_disp_mm:.2f} mm)"
        tier_col: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = []
        tier_main: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = []
        tier_sec: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = []

        for m_name, meta in member_meta.items():
            ni, nj = meta["i"], meta["j"]
            item = (_def_pt(ni), _def_pt(nj), node_disp_mm_map[ni], node_disp_mm_map[nj])
            cat = meta["category"]
            if cat == "column":
                tier_col.append(item)
            elif cat in ("rafter", "truss_chord", "chord"):
                tier_main.append(item)
            else:
                tier_sec.append(item)

        _add_contour_lines(tier_sec, "퍼린·트러스 사재·X-가새 (변위)", 2.8, PLOTLY_ENG_COLORSCALE, 0.0, disp_cmax)
        _add_contour_lines(tier_main, "래프터·트러스 현재 (변위)", 4.6, PLOTLY_ENG_COLORSCALE, 0.0, disp_cmax)
        _add_contour_lines(tier_col, "주 기둥 (변위)", 6.4, PLOTLY_ENG_COLORSCALE, 0.0, disp_cmax)
        _add_colorbar_anchor("변위 |δ| (mm)", PLOTLY_ENG_COLORSCALE, 0.0, disp_cmax, ".2f")

        # 부재 중앙 인터랙티브 호버 포인트
        fig.add_trace(
            go.Scatter3d(
                x=mid_x,
                y=mid_y,
                z=mid_z,
                mode="markers",
                name="부재 정보 (마우스 호버)",
                marker=dict(
                    size=2.2,
                    color=mid_val_disp,
                    colorscale=PLOTLY_ENG_COLORSCALE,
                    cmin=0.0,
                    cmax=disp_cmax,
                    opacity=0.45,
                ),
                text=mid_text,
                hovertemplate="%{text}<extra></extra>",
            )
        )

        # 주요 절점 변위 마커
        node_x, node_y, node_z, node_c, node_txt = [], [], [], [], []
        for n_name in result_3d["eave_nodes"] + result_3d["ridge_nodes"]:
            qx, qy, qz = _def_pt(n_name)
            dx, dy, dz = disp_map.get(n_name, (0.0, 0.0, 0.0))
            d_mag = node_disp_mm_map.get(n_name, 0.0)
            node_x.append(qx)
            node_y.append(qy)
            node_z.append(qz)
            node_c.append(d_mag)
            node_txt.append(
                f"<b>절점 {n_name}</b><br>"
                f"합변위 |δ| = {d_mag:.2f} mm<br>"
                f"dx = {dx*1000:+.2f} mm · dy = {dy*1000:+.2f} mm · dz = {dz*1000:+.2f} mm"
            )
        fig.add_trace(
            go.Scatter3d(
                x=node_x,
                y=node_y,
                z=node_z,
                mode="markers",
                name="처마·마루 절점 변위",
                marker=dict(
                    size=3.6,
                    color=node_c,
                    colorscale=PLOTLY_ENG_COLORSCALE,
                    cmin=0.0,
                    cmax=disp_cmax,
                    line=dict(color="#0f172a", width=0.6),
                ),
                text=node_txt,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    elif view_mode == "force":
        is_axial = force_metric == "axial"
        if is_axial:
            c_lim = max(max_axial_abs_kn, 0.1)
            cmin_f, cmax_f = -c_lim, +c_lim
            cscale_f = PLOTLY_DIVERGING_AXIAL_COLORSCALE
            cbar_title = "축력 N (kN · +인장 / -압축)"
            mode_title = f"부재력 컨투어 · 축력 N ({combo_id}, ×{scale_factor:.1f} · 최대 |N| {max_axial_abs_kn:.2f} kN)"
        else:
            cmin_f, cmax_f = 0.0, max(max_moment_knm, 0.1)
            cscale_f = PLOTLY_ENG_COLORSCALE
            cbar_title = "휨모멘트 |M| (kN·m)"
            mode_title = f"부재력 컨투어 · 휨모멘트 |M| ({combo_id}, ×{scale_factor:.1f} · 최대 {max_moment_knm:.2f} kN·m)"

        tier_col_f: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = []
        tier_main_f: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = []
        tier_sec_f: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = []

        for m_name, meta in member_meta.items():
            ni, nj = meta["i"], meta["j"]
            val = _member_axial(m_name) if is_axial else _member_moment(m_name)
            item = (_def_pt(ni), _def_pt(nj), val, val)
            cat = meta["category"]
            if cat == "column":
                tier_col_f.append(item)
            elif cat in ("rafter", "truss_chord", "chord"):
                tier_main_f.append(item)
            else:
                tier_sec_f.append(item)

        _add_contour_lines(tier_sec_f, "퍼린·트러스 사재·X-가새", 3.0, cscale_f, cmin_f, cmax_f)
        _add_contour_lines(tier_main_f, "래프터·트러스 현재", 4.8, cscale_f, cmin_f, cmax_f)
        _add_contour_lines(tier_col_f, "주 기둥", 6.5, cscale_f, cmin_f, cmax_f)
        _add_colorbar_anchor(cbar_title, cscale_f, cmin_f, cmax_f, "+.2f" if is_axial else ".2f")

        fig.add_trace(
            go.Scatter3d(
                x=mid_x,
                y=mid_y,
                z=mid_z,
                mode="markers",
                name="부재력 정보 (마우스 호버)",
                marker=dict(
                    size=2.7,
                    color=mid_val_force,
                    colorscale=cscale_f,
                    cmin=cmin_f,
                    cmax=cmax_f,
                    opacity=0.55,
                ),
                text=mid_text,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    else:
        # 반력 벡터 (Support Reactions) 모드
        mode_title = (
            f"반력 벡터 ({combo_id} · Ry {res['ry_max_kn']:.2f} / "
            f"Ry_min {res['ry_min_kn']:.2f} / Rx {res['rx_max_kn']:.2f} kN)"
        )
        def_col: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        def_raf: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        def_tie: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        def_truss_chord: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        def_truss_web: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        def_bt: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        def_bc: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []

        for m_name, meta in member_meta.items():
            q0, q1 = _def_pt(meta["i"]), _def_pt(meta["j"])
            cat = meta["category"]
            if cat.startswith("brace_"):
                if brace_ax_map.get(m_name, 0.0) >= 0.0:
                    def_bt.append((q0, q1))
                else:
                    def_bc.append((q0, q1))
            elif cat in ("truss_chord", "chord"):
                def_truss_chord.append((q0, q1))
            elif cat == "truss_web":
                def_truss_web.append((q0, q1))
            elif cat == "column":
                def_col.append((q0, q1))
            elif cat == "rafter":
                def_raf.append((q0, q1))
            else:
                def_tie.append((q0, q1))

        _add_flat_trace(def_tie, "장변 타이빔 / 퍼린", "#64748b", 2.2, opacity=0.75)
        _add_flat_trace(def_truss_web, "트러스 사재", "#06b6d4", 1.7, opacity=0.78)
        _add_flat_trace(def_truss_chord, "트러스 거더 상·하현재", "#0d9488", 2.8, opacity=0.82)
        _add_flat_trace(def_bt, "X-브레이싱 인장 (+)", "#16a34a", 2.1, opacity=0.80)
        _add_flat_trace(def_bc, "X-브레이싱 압축 (-)", "#ea580c", 2.1, opacity=0.80)
        _add_flat_trace(def_raf, "지붕 래프터", "#2563eb", 3.5, opacity=0.85)
        _add_flat_trace(def_col, "주 기둥", "#0f172a", 5.0, opacity=0.88)

        fig.add_trace(
            go.Scatter3d(
                x=mid_x,
                y=mid_y,
                z=mid_z,
                mode="markers",
                name="부재 정보 (마우스 호버)",
                marker=dict(size=2.5, color="#475569", opacity=0.35),
                text=mid_text,
                hovertemplate="%{text}<extra></extra>",
            )
        )

        # 지점 반력 3D 화살표 + 원뿔 화살촉 (압축 파랑 / 양압 인발 빨강 강조 / 수평 보라)
        rxn_comp_segs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        rxn_uplift_segs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        rxn_horiz_segs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        cone_comp: list[tuple[float, float, float, float, float, float]] = []
        cone_uplift: list[tuple[float, float, float, float, float, float]] = []
        cone_horiz: list[tuple[float, float, float, float, float, float]] = []
        uplift_lbl_x, uplift_lbl_y, uplift_lbl_z, uplift_lbl_txt = [], [], [], []

        pts_z_all = [c[1] for c in node_coords.values()]
        z_height = max((max(pts_z_all) - min(pts_z_all)) if pts_z_all else 4.0, 1.0)
        max_rxn_mag = max(
            (math.sqrt(fx * fx + fy * fy + fz * fz) for fx, fy, fz in rxn_map.values()),
            default=1.0,
        )
        arrow_unit = max(z_height * 0.44, 1.4) / max(max_rxn_mag, 1e-6)
        cone_size = max(z_height * 0.085, 0.28)

        for n_name in support_nodes:
            px, py_p, pz_p = _orig_pt(n_name)
            fx, fy, fz = rxn_map.get(n_name, (0.0, 0.0, 0.0))
            if abs(fy) > 0.05:
                v_len = fy * arrow_unit
                seg = ((px, py_p, pz_p - v_len), (px, py_p, pz_p))
                if fy < 0:
                    rxn_uplift_segs.append(seg)
                    cone_uplift.append((px, py_p, pz_p, 0.0, 0.0, -1.0))
                    uplift_lbl_x.append(px)
                    uplift_lbl_y.append(py_p)
                    uplift_lbl_z.append(pz_p - v_len + 0.32)
                    uplift_lbl_txt.append(f"양압 {fy:.2f} kN")
                else:
                    rxn_comp_segs.append(seg)
                    cone_comp.append((px, py_p, pz_p, 0.0, 0.0, +1.0))
            h_mag = math.hypot(fx, fz)
            if h_mag > 0.05:
                ex, ey = px + fx * arrow_unit, py_p + fz * arrow_unit
                rxn_horiz_segs.append(((px, py_p, pz_p), (ex, ey, pz_p)))
                cone_horiz.append((ex, ey, pz_p, fx / h_mag, fz / h_mag, 0.0))

        _add_flat_trace(rxn_comp_segs, "수직 압축 반력 Ry (+)", "#0284c7", 6.0)
        _add_flat_trace(rxn_uplift_segs, "양압 인발 반력 Ry (-)", "#dc2626", 7.0)
        _add_flat_trace(rxn_horiz_segs, "수평 반력 Rx / Rz", "#7c3aed", 4.5)

        for cone_pts, color_hex, label_txt in (
            (cone_comp, "#0284c7", "Ry (+) 화살촉"),
            (cone_uplift, "#dc2626", "Ry (-) 양압 화살촉"),
            (cone_horiz, "#7c3aed", "Rx/Rz 화살촉"),
        ):
            if cone_pts:
                try:
                    fig.add_trace(
                        go.Cone(
                            x=[p[0] for p in cone_pts],
                            y=[p[1] for p in cone_pts],
                            z=[p[2] for p in cone_pts],
                            u=[p[3] for p in cone_pts],
                            v=[p[4] for p in cone_pts],
                            w=[p[5] for p in cone_pts],
                            sizemode="absolute",
                            sizeref=cone_size,
                            anchor="tip",
                            showscale=False,
                            colorscale=[[0.0, color_hex], [1.0, color_hex]],
                            name=label_txt,
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                except Exception:
                    pass

        if uplift_lbl_x:
            fig.add_trace(
                go.Scatter3d(
                    x=uplift_lbl_x,
                    y=uplift_lbl_y,
                    z=uplift_lbl_z,
                    mode="text",
                    name="양압 인발 경고 라벨",
                    text=uplift_lbl_txt,
                    textfont=dict(size=10.5, color="#b91c1c"),
                    hoverinfo="skip",
                )
            )

        ry_abs_max = max((abs(rxn_map.get(n, (0.0, 0.0, 0.0))[1]) for n in support_nodes), default=1.0)
        ry_lim = max(ry_abs_max, 0.5)
        _add_colorbar_anchor("수직 반력 Ry (kN · +압축 / -양압)", PLOTLY_REACTION_COLORSCALE, -ry_lim, +ry_lim, "+.1f")

    # 4) 공통 지점 마커 + 반력 상세 툴팁
    sup_x, sup_y, sup_z, sup_ry_vals, sup_text = [], [], [], [], []
    for n_name in support_nodes:
        px, py_p, pz_p = _orig_pt(n_name)
        fx, fy, fz = rxn_map.get(n_name, (0.0, 0.0, 0.0))
        sup_x.append(px)
        sup_y.append(py_p)
        sup_z.append(pz_p)
        sup_ry_vals.append(fy)
        uplift_flag = " ⚠️ 양압(인발)" if fy < -0.05 else ""
        sup_text.append(
            f"<b>지점 {n_name}</b>{uplift_flag}<br>"
            f"Ry = {fy:+.2f} kN<br>Rx = {fx:+.2f} kN<br>Rz = {fz:+.2f} kN"
        )

    if view_mode == "reactions":
        ry_abs_max = max((abs(v) for v in sup_ry_vals), default=1.0)
        ry_lim = max(ry_abs_max, 0.5)
        sup_marker = dict(
            size=5.5,
            color=sup_ry_vals,
            colorscale=PLOTLY_REACTION_COLORSCALE,
            cmin=-ry_lim,
            cmax=+ry_lim,
            symbol="diamond",
            line=dict(color="#0f172a", width=1.0),
        )
    else:
        sup_marker = dict(size=4.0, color="#0f172a", symbol="diamond")

    fig.add_trace(
        go.Scatter3d(
            x=sup_x,
            y=sup_y,
            z=sup_z,
            mode="markers",
            name="지점 반력 (Supports)",
            marker=sup_marker,
            text=sup_text,
            hovertemplate="%{text}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"3D 인터랙티브 뷰어 · {mode_title}",
            font=dict(size=14, color="#0f172a"),
            x=0.01,
            xanchor="left",
        ),
        height=610,
        margin=dict(l=0, r=92, t=44, b=10),
        paper_bgcolor="white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.05,
            xanchor="center",
            x=0.46,
            font=dict(size=11),
            bgcolor="rgba(255,255,255,0.85)",
        ),
        scene=dict(
            xaxis=dict(title="Span X (m)", backgroundcolor="#f8fafc", gridcolor="#e2e8f0"),
            yaxis=dict(title="Bay Z (m)", backgroundcolor="#f8fafc", gridcolor="#e2e8f0"),
            zaxis=dict(title="Height Y (m)", backgroundcolor="#f1f5f9", gridcolor="#cbd5e1"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=-1.55, z=0.85)),
        ),
    )
    return fig



def _load_pil_font(size: int, bold: bool = False) -> Any:
    """Matplotlib 내장 DejaVuSans 폰트를 우선 로드해 Linux 환경에서도 선명한 라벨을 렌더링합니다."""
    if not PIL_AVAILABLE or ImageFont is None:
        return None
    font_name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [
        os.path.join(matplotlib.get_data_path(), "fonts", "ttf", font_name),
        font_name,
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def build_combined_3d_png_bytes(
    combo_png_items: list[tuple[str, bytes, float]],
    result_3d: dict[str, Any],
    cols: int = 2,
) -> tuple[bytes | None, str | None]:
    """
    선택된 여러 하중 조합의 3D 변형도/반력도 PNG 바이트를 PIL.Image로
    1열 또는 2열 N행 단일 격자 이미지(pynite_3d_diagrams_multi.png)로 합성합니다.
    """
    if not combo_png_items:
        return None, None
    if len(combo_png_items) == 1:
        return combo_png_items[0][1], None
    if not PIL_AVAILABLE or Image is None or ImageDraw is None:
        return None, "Pillow(PIL) 패키지를 불러올 수 없어 통합 PNG를 생성할 수 없습니다."

    n_items = len(combo_png_items)
    grid_cols = 1 if cols <= 1 else min(2, n_items)
    grid_rows = math.ceil(n_items / grid_cols)

    opened_cells: list[tuple[str, float, Any]] = []
    canvas = None
    try:
        resample_filter = getattr(Image, "Resampling", Image).LANCZOS
        for cid, png_bytes, scale_val in combo_png_items:
            with io.BytesIO(png_bytes) as buf:
                im = Image.open(buf).convert("RGB")
                opened_cells.append((cid, scale_val, im))

        target_w = min(max(im.width for _, _, im in opened_cells), 1600)
        scaled_cells: list[tuple[str, float, Any]] = []
        max_h = 0
        for cid, scale_val, im in opened_cells:
            if im.width != target_w:
                new_h = max(1, int(round(im.height * (target_w / im.width))))
                resized = im.resize((target_w, new_h), resample_filter)
                im.close()
                im = resized
            max_h = max(max_h, im.height)
            scaled_cells.append((cid, scale_val, im))
        opened_cells = scaled_cells

        outer_pad = 36
        gap_x = 28
        gap_y = 28
        top_banner_h = 66
        cell_header_h = 62
        cell_inner_pad = 12

        box_w = target_w + cell_inner_pad * 2
        box_h = cell_header_h + max_h + cell_inner_pad * 2
        canvas_w = outer_pad * 2 + grid_cols * box_w + (grid_cols - 1) * gap_x
        canvas_h = top_banner_h + outer_pad * 2 + grid_rows * box_h + (grid_rows - 1) * gap_y

        canvas = Image.new("RGB", (canvas_w, canvas_h), "#FFFFFF")
        draw = ImageDraw.Draw(canvas)

        banner_font = _load_pil_font(26, bold=True)
        cell_title_font = _load_pil_font(20, bold=True)
        cell_sub_font = _load_pil_font(15, bold=False)

        combo_list_str = ", ".join(cid for cid, _, _ in opened_cells)
        draw.text(
            (outer_pad, 24),
            f"PyNite 3D Multi-Combo Diagrams ({combo_list_str})",
            fill="#1E3A8A",
            font=banner_font,
        )

        for idx, (cid, scale_val, im) in enumerate(opened_cells):
            r = idx // grid_cols
            c = idx % grid_cols
            x0 = outer_pad + c * (box_w + gap_x)
            y0 = top_banner_h + outer_pad + r * (box_h + gap_y)
            x1 = x0 + box_w
            y1 = y0 + box_h

            draw.rectangle([x0, y0, x1, y1], fill="#FFFFFF", outline="#BFDBFE", width=2)
            draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y0 + cell_header_h], fill="#F8FBFF")
            draw.line([x0 + 1, y0 + cell_header_h, x1 - 1, y0 + cell_header_h], fill="#E2E8F0", width=2)

            res = result_3d["combo_results"][cid]
            formula_ascii = COMBO_ASCII_MAP.get(cid, cid)
            draw.text(
                (x0 + 16, y0 + 8),
                f"{cid}  |  {formula_ascii}  (x{scale_val:.1f})",
                fill="#0F172A",
                font=cell_title_font,
            )
            truss_txt = (
                f" | TrussWeb T/C {res['truss_web_tension_max_kn']:.1f}/{res['truss_web_compression_max_kn']:.1f} kN"
                if result_3d.get("truss_girder_active")
                else ""
            )
            stats_line = (
                f"Mmax {res['m_max_knm']:.2f} kNm | Vmax {res['v_max_kn']:.2f} kN | "
                f"Ry_min {res['ry_min_kn']:.2f} kN | dv {res['roof_dv_mm']:.1f} mm | "
                f"dx {res['eave_dx_mm']:.1f} mm | Brace T/C {res['brace_tension_max_kn']:.1f}/{res['brace_compression_max_kn']:.1f} kN"
                f"{truss_txt}"
            )
            draw.text((x0 + 16, y0 + 36), stats_line, fill="#475569", font=cell_sub_font)

            paste_x = x0 + cell_inner_pad + (target_w - im.width) // 2
            paste_y = y0 + cell_header_h + cell_inner_pad + (max_h - im.height) // 2
            canvas.paste(im, (paste_x, paste_y))

        out_buf = io.BytesIO()
        canvas.save(out_buf, format="PNG", optimize=True)
        return out_buf.getvalue(), None
    except Exception:
        return None, traceback.format_exc()
    finally:
        for _, _, im in opened_cells:
            try:
                im.close()
            except Exception:
                pass
        if canvas is not None:
            try:
                canvas.close()
            except Exception:
                pass


def sanitize_filename_prefix(raw_prefix: str) -> str:
    """파일명 접두어에서 경로·특수문자를 안전한 언더스코어 문자로 정제합니다."""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(raw_prefix or "").strip())
    return cleaned.strip("._")


def extract_project_prefix(data: dict[str, Any]) -> str:
    """입력 JSON에 프로젝트명 메타데이터가 있으면 파일명 접두어로 추출합니다."""
    proj_obj = data.get("project") if isinstance(data.get("project"), dict) else {}
    proj_meta = data.get("project_meta") if isinstance(data.get("project_meta"), dict) else {}
    meta_obj = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    inputs_obj = data.get("inputs") if isinstance(data.get("inputs"), dict) else {}
    for cand in (
        data.get("project_prefix"),
        data.get("project_name"),
        proj_meta.get("site_name"),
        proj_meta.get("project_name"),
        inputs_obj.get("site_name"),
        proj_obj.get("prefix"),
        proj_obj.get("name"),
        meta_obj.get("project_name"),
        meta_obj.get("project"),
    ):
        if cand is not None and str(cand).strip():
            return sanitize_filename_prefix(str(cand))
    return ""


def extract_default_report_title(data: dict[str, Any], source_label: str) -> str:
    """리포트 헤더 기본 제목을 JSON 메타 또는 정제된 파일명에서 추출합니다."""
    proj_obj = data.get("project") if isinstance(data.get("project"), dict) else {}
    proj_meta = data.get("project_meta") if isinstance(data.get("project_meta"), dict) else {}
    meta_obj = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    inputs_obj = data.get("inputs") if isinstance(data.get("inputs"), dict) else {}
    for cand in (
        data.get("project_name"),
        proj_meta.get("project_name"),
        proj_meta.get("site_name"),
        inputs_obj.get("site_name"),
        proj_obj.get("name"),
        meta_obj.get("project_name"),
        meta_obj.get("project"),
        data.get("project_prefix"),
    ):
        if cand is not None and str(cand).strip():
            return re.sub(r"\s+", " ", str(cand).strip())

    raw_name = str(source_label or "").strip()
    if raw_name:
        cleaned = re.sub(r"\.json$", "", raw_name, flags=re.IGNORECASE)
        cleaned = re.sub(r"^\[?FEED[_\s-]*to[_\s-]*3D\]?[_\s-]*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"[_\s-]+struct[_\s-]*analysis(?:[_\s-]*v\d+(?:\.\d+)*)?(?:[_\s-]*\d{4}-\d{2}-\d{2})?$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"[_\s-]+\d{4}-\d{2}-\d{2}$", "", cleaned)
        cleaned = re.sub(r"_+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_")
        if cleaned:
            return cleaned
        return raw_name
    return "3D 구조해석 교차 검증 리포트"


def build_individual_3d_png_zip_bytes(
    combo_png_items: list[tuple[str, bytes, float]],
) -> tuple[bytes | None, str | None]:
    """
    선택된 조합별 개별 3D PNG 바이트를 순번·조합 ID 파일명 규칙
    ({idx:02d}_pynite_3d_{combo_id}.png)으로 하나의 ZIP 아카이브에 묶어 반환합니다.
    """
    if not combo_png_items:
        return None, None
    try:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, (cid, png_bytes, _scale_val) in enumerate(combo_png_items, start=1):
                safe_cid = re.sub(r"[^A-Za-z0-9_-]+", "", str(cid)) or f"C{idx}"
                entry_name = f"{idx:02d}_pynite_3d_{safe_cid}.png"
                zf.writestr(entry_name, png_bytes)
        return zip_buf.getvalue(), None
    except Exception:
        return None, traceback.format_exc()


# ---------------------------------------------------------------------------
# greenhouse_feed_app 역연동 출력 생성 (CSV / 번들 JSON)
# ---------------------------------------------------------------------------
CSV_EXPORT_COLUMNS = [
    "조합",
    "조합식",
    "JS Ry(kN)",
    "Py Ry(kN)",
    "JS Rx(kN)",
    "Py Rx(kN)",
    "JS Mmax(kN·m)",
    "Py Mmax(kN·m)",
    "M 오차(%)",
    "JS Vmax(kN)",
    "Py Vmax(kN)",
    "V 오차(%)",
    "Py Rz(kN)",
]


def build_csv_bytes(cross_df: pd.DataFrame) -> bytes:
    """기존 greenhouse_feed_app 컬럼 규격의 UTF-8 BOM CSV를 생성합니다."""
    export_df = cross_df[CSV_EXPORT_COLUMNS].copy()
    export_df["조합"] = export_df["조합"].str.replace(" (ULS)", "", regex=False)
    return export_df.to_csv(index=False).encode("utf-8-sig")


def build_bundle_json_bytes(
    cross_df: pd.DataFrame,
    full_3d_df: pd.DataFrame,
    combo_id: str,
    selected_combos: list[str],
    tolerance_pct: float,
    diagram_png_bytes: bytes | None,
    combined_diagram_png_bytes: bytes | None,
    pynite_3d_meta: dict[str, Any],
) -> bytes:
    """greenhouse_feed_app의 '③ 3D FEA → FEED (PNG) UP' 호환 번들 JSON을 생성합니다."""
    export_df = cross_df[CSV_EXPORT_COLUMNS].copy()
    export_df["조합"] = export_df["조합"].str.replace(" (ULS)", "", regex=False)
    clean_rows = [
        {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        for rec in export_df.to_dict(orient="records")
    ]

    export_3d = full_3d_df.copy()
    export_3d["조합"] = export_3d["조합"].str.replace(" (ULS)", "", regex=False)
    clean_rows_3d = [
        {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        for rec in export_3d.to_dict(orient="records")
    ]

    b64_png = (
        base64.b64encode(diagram_png_bytes).decode("ascii")
        if diagram_png_bytes is not None
        else None
    )
    b64_multi_png = (
        base64.b64encode(combined_diagram_png_bytes).decode("ascii")
        if combined_diagram_png_bytes is not None
        else None
    )

    bundle = {
        "schema": "struct_verification_bundle_v1",
        "solver": f"PyNiteFEA 3D ({PYNITE_IMPORT_NAME})",
        "combo_id": combo_id,
        "selected_combos": list(selected_combos),
        "tolerance_pct": float(tolerance_pct),
        "pynite_3d_meta": pynite_3d_meta,
        "engine_note": ENGINE_NOTE,
        "rows": clean_rows,
        "rows_3d": clean_rows_3d,
        # greenhouse_feed_app 호환 키 (diagram_image & diagram_png_base64 동시 제공)
        "diagram_image": b64_png,
        "diagram_png_base64": b64_png,
        "combined_diagram_png_base64": b64_multi_png,
    }
    return json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def _html_is_missing(val: Any) -> bool:
    """None, NaN, 공백 여부를 안전하게 판정합니다."""
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except Exception:
        pass
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def _render_stage_summary_table_html(stage_df: pd.DataFrame) -> str:
    """
    1-1 단계별 구조 보강 효과 비교표를 A4 인쇄/PDF에 최적화된 전치형(열=1~4단계, 행=비교 항목)
    HTML 테이블로 렌더링합니다.
    """
    num_rows = {
        "지붕 휨모멘트 Mmax (kN·m)",
        "기둥 수직반력 Ry (kN)",
        "단변 흔들림 δx (mm)",
        "장변 흔들림 δz (mm)",
    }
    cols = list(stage_df.columns)
    rows_list = [row for _, row in stage_df.iterrows()]
    if not rows_list or "단계" not in cols:
        return '<p class="muted-note">단계별 비교 데이터가 없습니다.</p>'

    metric_fields = [str(c) for c in cols if str(c) != "단계"]
    stage_headers: list[tuple[str, bool]] = []
    for row in rows_list:
        s_txt = "-" if _html_is_missing(row["단계"]) else str(row["단계"])
        stage_headers.append((s_txt, "4단계" in s_txt))

    thead_cells = ['<th class="metric-col">비교 항목</th>']
    for s_txt, is_final in stage_headers:
        th_cls = "stage-col stage-final-head" if is_final else "stage-col"
        thead_cells.append(f'<th class="{th_cls}">{html.escape(s_txt)}</th>')

    body_rows: list[str] = []
    for metric in metric_fields:
        cells = [f'<th scope="row" class="metric-name">{html.escape(metric)}</th>']
        for idx, row in enumerate(rows_list):
            raw = row[metric]
            is_final = stage_headers[idx][1]
            final_cls = " stage-final-col" if is_final else ""
            if metric in num_rows:
                txt = "-" if _html_is_missing(raw) else f"{float(raw):.2f}"
                cells.append(f'<td class="num{final_cls}">{html.escape(txt)}</td>')
            elif metric == "1D 대비 변화":
                txt = "-" if _html_is_missing(raw) else str(raw)
                cls = "delta-neutral"
                if "감소" in txt:
                    cls = "delta-down"
                elif "증가" in txt:
                    cls = "delta-up"
                cells.append(f'<td class="{cls}{final_cls}">{html.escape(txt)}</td>')
            else:
                txt = "-" if _html_is_missing(raw) else str(raw)
                cells.append(f'<td class="stage-text{final_cls}">{html.escape(txt)}</td>')
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        '<div class="table-wrap">'
        '<table class="report-table stage-table">'
        f'<thead><tr>{"".join(thead_cells)}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        "</table>"
        "</div>"
    )


def _render_transposed_cross_table_html(
    transposed_df: pd.DataFrame,
    threshold_pct: float,
    formula_notes: list[tuple[str, str]],
) -> str:
    """전치된 상세 교차 검증표(행=검증 항목, 열=LC1~LC6z)를 색상 강조와 함께 HTML로 렌더링합니다."""
    err_rows = {"M 오차(%)", "V 오차(%)"}
    red_rows = {"횡변위 감소율(%)", "장변변위 감소율(%)"}
    idx_header = str(transposed_df.index.name or "검증 항목")
    cols = list(transposed_df.columns)

    thead = (
        f'<thead><tr><th class="metric-col">{html.escape(idx_header)}</th>'
        + "".join(f'<th class="combo-col">{html.escape(str(c))}</th>' for c in cols)
        + "</tr></thead>"
    )

    body_rows: list[str] = []
    for row_label, row in transposed_df.iterrows():
        metric_name = str(row_label)
        cells = [f'<th scope="row" class="metric-name">{html.escape(metric_name)}</th>']
        for col in cols:
            val = row[col]
            if _html_is_missing(val):
                cells.append('<td class="num muted">-</td>')
                continue
            try:
                num = float(val)
                if metric_name in red_rows:
                    txt = f"{num:.1f}%"
                    cls = "num hl-good" if num > 5.0 else "num"
                elif metric_name in err_rows:
                    txt = f"{num:.2f}"
                    cls = "num hl-warn" if num > threshold_pct else "num"
                else:
                    txt = f"{num:.2f}"
                    cls = "num"
                cells.append(f'<td class="{cls}">{html.escape(txt)}</td>')
            except (TypeError, ValueError):
                cells.append(f'<td class="num">{html.escape(str(val))}</td>')
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    footnote_html = ""
    if formula_notes:
        items_str = " &nbsp;·&nbsp; ".join(
            f"<strong>{html.escape(cid)}</strong>: {html.escape(fm)}"
            for cid, fm in formula_notes
        )
        footnote_html = (
            '<div class="formula-note">'
            f"<strong>조합식 안내</strong><br/>{items_str}"
            "</div>"
        )

    return (
        '<div class="table-wrap">'
        '<table class="report-table cross-table">'
        f"{thead}"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
        f"{footnote_html}"
    )


def _compute_auto_scale_for_html(
    node_coords: dict[str, tuple[float, float, float]],
    disp_map: dict[str, tuple[float, float, float]],
) -> float:
    """NumPy 의존 없이 3D 변형 자동 확대 배율을 산정합니다."""
    if not node_coords:
        return 1.0
    xs = [float(c[0]) for c in node_coords.values()]
    ys = [float(c[2]) for c in node_coords.values()]
    zs = [float(c[1]) for c in node_coords.values()]
    char_dim = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1.0)
    max_disp_m = max(
        (
            math.sqrt(float(dx) ** 2 + float(dy) ** 2 + float(dz) ** 2)
            for dx, dy, dz in disp_map.values()
        ),
        default=0.0,
    )
    if max_disp_m > 1e-7:
        raw = (0.09 * char_dim) / max_disp_m
        return float(min(max(raw, 5.0), 400.0))
    return 1.0


def _serialize_3d_viewer_payload(
    *,
    viewer_models: list[tuple[str, str, dict[str, Any]]],
    default_model_id: str,
    default_combo_id: str,
    default_mode_key: str,
    governing_uls: str,
    selected_combos: list[str],
) -> dict[str, Any]:
    """HTML 리포트의 인터랙티브 3D 뷰어에서 다중 모델·조합·표시 모드를 전환할 수 있도록 경량 JSON 페이로드를 생성합니다."""
    combo_order = [cid for cid, _, _, _ in LOAD_COMBOS_3D]
    models_payload: list[dict[str, Any]] = []

    for m_id, m_label, res_3d in viewer_models:
        node_coords: dict[str, tuple[float, float, float]] = res_3d.get("node_coords", {})
        member_meta: dict[str, dict[str, Any]] = res_3d.get("member_meta", {})
        support_nodes: list[str] = list(res_3d.get("support_nodes", []))
        key_nodes: list[str] = list(res_3d.get("eave_nodes", [])) + list(res_3d.get("ridge_nodes", []))
        combo_results: dict[str, dict[str, Any]] = res_3d.get("combo_results", {})

        member_names = list(member_meta.keys())
        members_compact = [
            [
                m_name,
                str(member_meta[m_name]["i"]),
                str(member_meta[m_name]["j"]),
                str(member_meta[m_name]["category"]),
            ]
            for m_name in member_names
        ]
        nodes_compact = {
            str(n_name): [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
            for n_name, c in node_coords.items()
        }

        combos_compact: dict[str, Any] = {}
        avail_cids = [c for c in combo_order if c in combo_results] + [
            c for c in combo_results if c not in combo_order
        ]
        for cid in avail_cids:
            c_res = combo_results[cid]
            disp_map: dict[str, tuple[float, float, float]] = c_res.get("disp_by_node", {})
            rxn_map: dict[str, tuple[float, float, float]] = c_res.get("rxn_by_node", {})
            member_axial_map: dict[str, float] = c_res.get("member_axial_map", {})
            brace_ax_map: dict[str, float] = c_res.get("brace_axial_map", {})
            truss_web_ax_map: dict[str, float] = c_res.get("truss_web_axial_map", {})
            member_moment_map: dict[str, float] = c_res.get("member_moment_map", {})

            def _get_ax(mn: str) -> float:
                if mn in member_axial_map:
                    return float(member_axial_map[mn])
                if mn in brace_ax_map:
                    return float(brace_ax_map[mn])
                if mn in truss_web_ax_map:
                    return float(truss_web_ax_map[mn])
                return 0.0

            scale_val = _compute_auto_scale_for_html(node_coords, disp_map)
            combos_compact[cid] = {
                "scale": round(scale_val, 1),
                "disp": {
                    str(n): [round(float(d[0]), 6), round(float(d[1]), 6), round(float(d[2]), 6)]
                    for n, d in disp_map.items()
                },
                "rxn": {
                    str(n): [round(float(r[0]), 3), round(float(r[1]), 3), round(float(r[2]), 3)]
                    for n, r in rxn_map.items()
                },
                "m": [round(float(member_moment_map.get(mn, 0.0)), 3) for mn in member_names],
                "ax": [round(_get_ax(mn), 3) for mn in member_names],
                "kpi": {
                    "m_max": round(float(c_res.get("m_max_knm", 0.0)), 2),
                    "v_max": round(float(c_res.get("v_max_kn", 0.0)), 2),
                    "ry_max": round(float(c_res.get("ry_max_kn", 0.0)), 2),
                    "ry_min": round(float(c_res.get("ry_min_kn", 0.0)), 2),
                    "rx_max": round(float(c_res.get("rx_max_kn", 0.0)), 2),
                    "dv": round(float(c_res.get("roof_dv_mm", 0.0)), 2),
                    "dx": round(float(c_res.get("eave_dx_mm", 0.0)), 2),
                    "dz": round(float(c_res.get("eave_dz_mm", 0.0)), 2),
                    "bt": round(float(c_res.get("brace_tension_max_kn", 0.0)), 2),
                    "bc": round(float(c_res.get("brace_compression_max_kn", 0.0)), 2),
                    "twt": round(float(c_res.get("truss_web_tension_max_kn", 0.0)), 2),
                    "twc": round(float(c_res.get("truss_web_compression_max_kn", 0.0)), 2),
                },
            }

        models_payload.append(
            {
                "id": m_id,
                "label": m_label,
                "truss_active": bool(res_3d.get("truss_girder_active", False)),
                "nodes": nodes_compact,
                "members": members_compact,
                "supports": support_nodes,
                "key_nodes": key_nodes,
                "combos": combos_compact,
            }
        )

    combo_meta = [
        {
            "id": cid,
            "formula": COMBO_FORMULA_MAP.get(cid, ""),
            "plain": COMBO_PLAIN_LABEL_MAP.get(cid, cid),
            "is_uls": cid == governing_uls,
            "is_selected": cid in selected_combos,
        }
        for cid in combo_order
        if any(cid in m["combos"] for m in models_payload)
    ]

    return {
        "default_model": default_model_id,
        "default_combo": default_combo_id,
        "default_mode": default_mode_key,
        "cat_kr": dict(MEMBER_CATEGORY_KR),
        "colorscales": {
            "eng": PLOTLY_ENG_COLORSCALE,
            "axial": PLOTLY_DIVERGING_AXIAL_COLORSCALE,
            "reaction": PLOTLY_REACTION_COLORSCALE,
        },
        "combo_meta": combo_meta,
        "models": models_payload,
    }


def _build_3d_evaluation_summary(
    *,
    result_main: dict[str, Any],
    stage_results_list: list[tuple[str, str, str, dict[str, Any]]] | None,
    params: dict[str, Any],
    stage_combo_id: str,
    stage_js_m: float | None,
) -> dict[str, Any]:
    """
    현재 3D 해석 결과(result_main, 1~4단계 비교, params)를 기반으로 비전공자도 바로 이해할 수 있는
    종합 판정, 잘된 점(보강 효과), 주의할 점(취약 요소), 구체적 개선 제안을 자동 생성합니다.
    """
    final_combos: dict[str, dict[str, Any]] = result_main.get("combo_results", {})
    s1_res = (
        stage_results_list[0][3]
        if stage_results_list and len(stage_results_list) >= 1
        else result_main
    )
    s1_combos: dict[str, dict[str, Any]] = s1_res.get("combo_results", {})

    def _get(cmap: dict[str, dict[str, Any]], cid: str, key: str, default: float = 0.0) -> float:
        return float(cmap.get(cid, {}).get(key, default))

    eave_h_m = float(params.get("eave_h_m", 4.5) or 4.5)
    drift_limit_mm = max((eave_h_m * 1000.0) / 150.0, 1.0)

    # 1) 고하중 지배 조합 (LC2 vs LC3)
    grav_candidates = [c for c in ("LC2", "LC3") if c in final_combos]
    if not grav_candidates:
        grav_candidates = [stage_combo_id] if stage_combo_id in final_combos else list(final_combos.keys())[:1]
    gov_grav_cid = max(grav_candidates, key=lambda c: _get(final_combos, c, "m_max_knm")) if grav_candidates else "LC3"
    gov_grav_m_s1 = _get(s1_combos, gov_grav_cid, "m_max_knm")
    gov_grav_m_final = _get(final_combos, gov_grav_cid, "m_max_knm")
    gov_grav_ry_final = _get(final_combos, gov_grav_cid, "ry_max_kn")
    gov_grav_plain = COMBO_PLAIN_LABEL_MAP.get(gov_grav_cid, gov_grav_cid)

    m_red_pct = (
        (gov_grav_m_s1 - gov_grav_m_final) / gov_grav_m_s1 * 100.0
        if gov_grav_m_s1 > 1e-6
        else 0.0
    )

    # 1D 기준 대비 저감률 (stage_combo_id 기준)
    stage_m_final = _get(final_combos, stage_combo_id, "m_max_knm")
    m_red_vs_1d = (
        (float(stage_js_m) - stage_m_final) / float(stage_js_m) * 100.0
        if stage_js_m is not None and float(stage_js_m) > 1e-6
        else None
    )

    # 2) 단변 강풍 횡변위 (LC4, SLS) 및 장변 강풍 흔들림 (LC4z)
    dx_lc4_s1 = _get(s1_combos, "LC4", "eave_dx_mm")
    dx_lc4_final = _get(final_combos, "LC4", "eave_dx_mm")
    dx_sls_final = _get(final_combos, "SLS", "eave_dx_mm")
    dx_red_pct = (
        (dx_lc4_s1 - dx_lc4_final) / dx_lc4_s1 * 100.0
        if dx_lc4_s1 > 1e-6
        else 0.0
    )
    dx_lc4_exceed = dx_lc4_final > drift_limit_mm
    dx_sls_exceed = dx_sls_final > drift_limit_mm
    drift_exceed_any = dx_lc4_exceed or dx_sls_exceed

    dz_lc4z_s1 = _get(s1_combos, "LC4z", "eave_dz_mm")
    dz_lc4z_final = _get(final_combos, "LC4z", "eave_dz_mm")
    dz_red_pct = (
        (dz_lc4z_s1 - dz_lc4z_final) / dz_lc4z_s1 * 100.0
        if dz_lc4z_s1 > 1e-6
        else 0.0
    )
    dz_lc4z_exceed = dz_lc4z_final > drift_limit_mm

    # 3) 바람 들림(양압, Ry_min < -0.05 kN) 전 조합 스캔
    uplift_list: list[tuple[str, float]] = []
    min_ry_all = float("inf")
    for cid, cres in final_combos.items():
        ry_min = float(cres.get("ry_min_kn", 0.0))
        if ry_min < min_ry_all:
            min_ry_all = ry_min
        if ry_min < -0.05:
            uplift_list.append((cid, ry_min))
    uplift_list.sort(key=lambda item: item[1])
    if min_ry_all == float("inf"):
        min_ry_all = 0.0
    has_uplift = len(uplift_list) > 0
    worst_uplift_cid, worst_uplift_kn = uplift_list[0] if has_uplift else ("", 0.0)
    uplift_cids_str = ", ".join(cid for cid, _ in uplift_list[:3])

    # 4) 한눈에 보는 종합 판정 (배지 + 1줄 요약)
    if drift_exceed_any and has_uplift:
        badge_label = "추가 보강 검토 필요"
        badge_tone = "danger"
    elif drift_exceed_any or has_uplift or dz_lc4z_exceed:
        badge_label = "부분 보강 검토 권장"
        badge_tone = "warn"
    else:
        badge_label = "전반적 구조 양호"
        badge_tone = "good"

    pos_phrase_parts: list[str] = []
    if m_red_pct >= 10.0:
        pos_phrase_parts.append(f"지붕이 휘는 힘(Mmax)은 1단계 대비 {m_red_pct:.1f}% 줄고")
    elif m_red_vs_1d is not None and m_red_vs_1d >= 10.0:
        pos_phrase_parts.append(f"지붕이 휘는 힘(Mmax)은 1D 대비 {m_red_vs_1d:.1f}% 줄고")
    else:
        pos_phrase_parts.append(f"지붕이 휘는 힘(Mmax = {gov_grav_m_final:.2f} kN·m)이 안정적으로 분산되며")

    if dz_red_pct >= 15.0:
        pos_phrase_parts.append(f"장변 앞뒤 흔들림(δz)도 {dz_red_pct:.1f}% 저감되어 안정적")
    else:
        pos_phrase_parts.append(f"장변 앞뒤 흔들림(δz = {dz_lc4z_final:.2f} mm)이 관리 범위 내")

    pos_clause = " ".join(pos_phrase_parts)
    if drift_exceed_any and has_uplift:
        worst_dx_cid = "LC4" if dx_lc4_final >= dx_sls_final else "SLS"
        headline = (
            f"보강 부재(트러스 거더·X-가새) 덕분에 {pos_clause}이지만, "
            f"단변 강풍({worst_dx_cid}) 시 옆 흔들림(δx)과 바람 들림 힘(양압 Ry_min)은 추가 보강 검토가 필요합니다."
        )
    elif drift_exceed_any:
        worst_dx_cid = "LC4" if dx_lc4_final >= dx_sls_final else "SLS"
        headline = (
            f"보강 부재 덕분에 {pos_clause}이고 바람 들림(양압) 위험도 낮지만, "
            f"단변 강풍({worst_dx_cid}) 시 단변 옆 흔들림(δx)을 줄이는 추가 보강 검토가 필요합니다."
        )
    elif has_uplift:
        headline = (
            f"보강 부재 덕분에 {pos_clause}이고 단변 옆 흔들림(δx)도 허용 참고치 이내이지만, "
            f"{uplift_cids_str} 조합의 바람 들림 힘(양압 Ry_min = {worst_uplift_kn:.2f} kN)에 대한 기초 보강 검토가 필요합니다."
        )
    elif dz_lc4z_exceed:
        headline = (
            f"보강 부재 덕분에 지붕이 휘는 힘(Mmax)과 단변 옆 흔들림(δx)은 안정적이지만, "
            f"장변 강풍(LC4z) 시 앞뒤 흔들림(δz = {dz_lc4z_final:.1f} mm)은 추가 가새 보강을 권장합니다."
        )
    else:
        headline = (
            f"보강 부재(트러스 거더·X-가새) 덕분에 {pos_clause}이며, "
            f"단변 옆 흔들림(δx)과 바람 들림 힘(양압 Ry_min) 모두 주요 기준 내에서 전반적으로 양호합니다."
        )

    # 5) 잘된 점 (보강 효과 · 긍정 평가)
    positives: list[str] = []
    if m_red_pct >= 1.0:
        positives.append(
            f"<strong>지붕이 휘는 힘(Mmax) 대폭 저감</strong>: {gov_grav_cid} 기준 1단계({gov_grav_m_s1:.2f}) → 4단계({gov_grav_m_final:.2f} kN·m)로 "
            f"<strong>{m_red_pct:.1f}% 감소</strong>해 지붕 부재 부담이 크게 줄었습니다."
        )
    else:
        positives.append(
            f"<strong>지붕이 휘는 힘(Mmax) 확인</strong>: {gov_grav_cid} 기준 최종 지붕이 휘는 힘(Mmax)은 "
            f"<strong>{gov_grav_m_final:.2f} kN·m</strong>로 산정되었습니다."
        )

    if dz_red_pct >= 1.0:
        positives.append(
            f"<strong>장변 앞뒤 흔들림(δz) 억제</strong>: 장변 강풍(LC4z) 시 1단계({dz_lc4z_s1:.2f}) → 4단계({dz_lc4z_final:.2f} mm)로 "
            f"<strong>{dz_red_pct:.1f}% 감소</strong>해 온실 길이 방향 흔들림을 안정적으로 잡아줍니다."
        )
    else:
        positives.append(
            f"<strong>장변 앞뒤 흔들림(δz) 현황</strong>: 장변 강풍(LC4z) 시 처마 앞뒤 흔들림(δz)은 "
            f"<strong>{dz_lc4z_final:.2f} mm</strong>입니다."
        )

    if dx_red_pct >= 1.0:
        dx_status_tail = (
            f" (허용 참고치 {drift_limit_mm:.1f} mm 이내 양호)"
            if not dx_lc4_exceed
            else ""
        )
        positives.append(
            f"<strong>단변 옆 흔들림(δx) 저감</strong>: 단변 강풍(LC4) 시 1단계({dx_lc4_s1:.2f}) → 4단계({dx_lc4_final:.2f} mm)로 "
            f"<strong>{dx_red_pct:.1f}% 줄었습니다</strong>{dx_status_tail}."
        )
    else:
        positives.append(
            f"<strong>단변 옆 흔들림(δx) 현황</strong>: 단변 강풍(LC4) 시 처마 옆 흔들림(δx)은 "
            f"<strong>{dx_lc4_final:.2f} mm</strong>입니다."
        )

    # 6) 주의할 점 (취약 요소 · 쉬운 설명)
    cautions: list[str] = []
    if dx_lc4_exceed or dx_sls_exceed:
        if dx_lc4_exceed and dx_sls_exceed:
            cautions.append(
                f"<strong>단변 옆 흔들림(δx) 참고치 초과</strong>: 강풍(LC4) 시 <strong>{dx_lc4_final:.1f} mm</strong>, "
                f"사용성(SLS) 시 <strong>{dx_sls_final:.1f} mm</strong> 흔들려 측고 기준 허용 참고치(He/150 = {drift_limit_mm:.1f} mm)를 초과합니다."
            )
        elif dx_lc4_exceed:
            cautions.append(
                f"<strong>단변 강풍 시 옆 흔들림(δx) 초과</strong>: 강풍(LC4) 시 처마가 옆으로 <strong>{dx_lc4_final:.1f} mm</strong> 흔들려 "
                f"측고 기준 허용 참고치(He/150 = {drift_limit_mm:.1f} mm)를 초과합니다."
            )
        else:
            cautions.append(
                f"<strong>사용성 단변 옆 흔들림(δx) 초과</strong>: 사용성(SLS) 시 처마가 옆으로 <strong>{dx_sls_final:.1f} mm</strong> 흔들려 "
                f"측고 기준 허용 참고치(He/150 = {drift_limit_mm:.1f} mm)를 초과합니다."
            )
    else:
        cautions.append(
            f"<strong>단변 옆 흔들림(δx) 관리</strong>: 강풍(LC4) {dx_lc4_final:.2f} mm · 사용성(SLS) {dx_sls_final:.2f} mm로 "
            f"허용 참고치(He/150 = {drift_limit_mm:.1f} mm) 이내이나, 시공 시 접합부 유격 관리가 중요합니다."
        )

    if has_uplift:
        cautions.append(
            f"<strong>바람 들림 힘(양압 Ry_min) 발생</strong>: <strong>{html.escape(uplift_cids_str)}</strong> 조합에서 바람이 지붕을 위로 들어 올리는 힘(양압)이 "
            f"최대 <strong>{worst_uplift_kn:.2f} kN</strong> 발생해 기초 인발 대책이 필요합니다."
        )
    else:
        cautions.append(
            f"<strong>바람 들림 힘(양압 Ry_min) 점검</strong>: 전 조합에서 기초가 들리는 양압은 발생하지 않았습니다 "
            f"(최소 수직반력 Ry_min = <strong>{min_ry_all:.2f} kN</strong>)."
        )

    cautions.append(
        f"<strong>고하중 지배 조합 확인</strong>: 지붕 하중이 가장 큰 조합은 <strong>{html.escape(gov_grav_plain)}({gov_grav_cid})</strong>으로, "
        f"지붕이 휘는 힘(Mmax) <strong>{gov_grav_m_final:.2f} kN·m</strong>, 기둥이 누르는 최대 힘(Ry) <strong>{gov_grav_ry_final:.2f} kN</strong>이 작용합니다."
    )

    # 7) 구체적인 개선 제안 (실무 조치 3~4개 체크리스트)
    actions: list[tuple[str, str]] = []
    if drift_exceed_any or dz_lc4z_exceed:
        actions.append(
            (
                "단변 옆 흔들림(δx) 저감 보강",
                "기둥 단면 상향(또는 각관 두께 증가), 단변 프레임 모멘트 접합 강화, 내부 프레임 추가 X-가새 배치를 검토하세요.",
            )
        )
    if has_uplift:
        actions.append(
            (
                f"바람 들림(양압 {abs(worst_uplift_kn):.2f} kN) 기초 보강",
                "독립기초 크기(콘크리트 자중)를 충분히 확보하거나 인발 저항용 앵커볼트·지중보 보강을 적용하세요.",
            )
        )
    if not drift_exceed_any and not has_uplift:
        actions.append(
            (
                f"지배 하중({gov_grav_cid}) 기초·기둥 시공 확인",
                f"최대 기둥 하중(Ry = {gov_grav_ry_final:.2f} kN)을 안전하게 지지할 기초 지내력과 기둥 수직도·앵커 체결을 현장에서 확인하세요.",
            )
        )
    actions.append(
        (
            "트러스·가새 접합부 국부 응력 검토",
            "보강 부재 접합부(거셋플레이트·볼트)에 힘이 집중되므로 <code>generate_truss_joint_fem.py</code>로 국부 응력을 추가 확인하세요.",
        )
    )
    actions.append(
        (
            "지반조사 및 건축구조기술사 최종 날인",
            "실제 지반조사 결과 반영 및 건축 인허가 제출 시에는 건축구조기술사의 최종 검토와 날인을 권장합니다.",
        )
    )

    return {
        "badge_label": badge_label,
        "badge_tone": badge_tone,
        "headline": headline,
        "positives": positives,
        "cautions": cautions,
        "actions": actions[:4],
        "baseline_note": "※ 1D 대비 오차(%) 참고: 1D는 보강 부재를 빼고 계산한 보수적 기준선이므로, 3D 수치가 더 작게 나오는 것은 정상입니다.",
    }


def _render_evaluation_summary_html(eval_data: dict[str, Any]) -> str:
    """1-1. 종합 평가 및 개선 제안 카드를 HTML로 렌더링합니다."""
    tone = str(eval_data.get("badge_tone", "warn"))
    badge_label = html.escape(str(eval_data.get("badge_label", "")))
    headline = html.escape(str(eval_data.get("headline", "")))
    pos_items = "".join(f"<li>{item}</li>" for item in eval_data.get("positives", []))
    caution_items = "".join(f"<li>{item}</li>" for item in eval_data.get("cautions", []))
    action_items = "".join(
        '<div class="eval-action-item">'
        '<span class="eval-check">✓</span>'
        f'<div><strong>{html.escape(title)}</strong>: {detail}</div>'
        "</div>"
        for title, detail in eval_data.get("actions", [])
    )
    baseline_note = html.escape(str(eval_data.get("baseline_note", "")))

    return (
        '<section class="card eval-card avoid-break">'
        '<div class="eval-head-row">'
        '<h2 class="sec-heading">1-1. 종합 평가 및 개선 제안</h2>'
        f'<span class="eval-badge eval-badge-{tone}">{badge_label}</span>'
        "</div>"
        f'<div class="eval-headline eval-headline-{tone}">{headline}</div>'
        '<div class="eval-two-col">'
        '<div class="eval-box eval-box-pos">'
        '<div class="eval-box-title">잘된 점 (보강 효과 · 긍정 평가)</div>'
        f"<ul>{pos_items}</ul>"
        "</div>"
        '<div class="eval-box eval-box-warn">'
        '<div class="eval-box-title">주의할 점 (취약 요소 · 쉬운 설명)</div>'
        f"<ul>{caution_items}</ul>"
        "</div>"
        "</div>"
        '<div class="eval-actions-wrap">'
        '<div class="eval-actions-title">구체적인 개선 제안 (실무 조치 체크리스트)</div>'
        f'<div class="eval-actions-grid">{action_items}</div>'
        "</div>"
        f'<div class="eval-baseline-note">{baseline_note}</div>'
        "</section>"
    )


def build_3d_html_report_bytes(
    *,
    project_name: str,
    source_label: str,
    params: dict[str, Any],
    pynite_3d_meta: dict[str, Any],
    result_main: dict[str, Any],
    governing_uls: str,
    error_threshold: float,
    stage_combo_id: str,
    stage_df: pd.DataFrame,
    stage_js_m: float | None,
    stage_js_ry: float | None,
    stage_detail_entries: list[tuple[str, str, pd.DataFrame, list[tuple[str, str]]]],
    combo_png_items: list[tuple[str, bytes, float]],
    recommended_reasons: dict[str, str],
    plotly_fig: Any,
    plotly_cid: str,
    plotly_mode_label: str,
    viewer_models: list[tuple[str, str, dict[str, Any]]] | None = None,
    default_model_id: str | None = None,
    plotly_view_mode: str = "displacement",
    plotly_force_metric: str = "moment",
    selected_combos: list[str] | None = None,
    stage_results_list: list[tuple[str, str, str, dict[str, Any]]] | None = None,
    a000_png_bytes: bytes | None = None,
    a000_meta: dict[str, Any] | None = None,
) -> bytes:
    """
    단독 실행 가능한 3D 구조해석 교차 검증 리포트 HTML(인쇄/PDF 대응)을 생성합니다.
    - 표지/헤더, 1-1 요약표, 1-1 종합 평가 및 개선 제안, 1-2~1-5 단계별 상세표,
      2. 다중 조합 3D 정적 PNG 그리드(Base64), 3. 모델·하중조합·표시모드 선택형 인터랙티브 3D 뷰어,
      4. 부지 배치 평면도 및 남측 입면도(A-000 PNG, 제공 시),
      하단 인허가 안내 문구(ENGINE_NOTE)를 모두 포함합니다.
    """
    del plotly_fig  # 3번 뷰어는 다중 모델 JSON으로 실시간 렌더링
    kst = timezone(timedelta(hours=9))
    generated_at = datetime.now(kst).strftime("%Y-%m-%d %H:%M:%S (KST)")

    span_m = float(params.get("span_m", 0.0))
    frame_spans = int(params.get("frame_spans", 1))
    n_bays_z = int(pynite_3d_meta.get("n_bays_z", 1))
    bay_m = float(params.get("section_bay_m", 0.0))
    eave_h_m = float(params.get("eave_h_m", 0.0))
    roof_h_m = float(params.get("roof_h_m", 0.0))
    truss_h_m = float(pynite_3d_meta.get("truss_height_m", params.get("truss_height_m", 0.0)))
    total_width_m = span_m * frame_spans
    total_length_m = bay_m * n_bays_z

    base_support_raw = str(params.get("base_support", "pinned"))
    base_support_kr = "고정단 (Fixed)" if base_support_raw.lower() == "fixed" else "힌지/핀 지점 (Pinned)"
    bracing_enabled = bool(pynite_3d_meta.get("bracing_enabled", True))
    bracing_area_cm2 = float(pynite_3d_meta.get("bracing_area_cm2", 0.0))
    truss_girder_active = bool(pynite_3d_meta.get("truss_girder_active", False))
    truss_pattern = str(pynite_3d_meta.get("truss_pattern", "warren"))
    truss_panels = int(pynite_3d_meta.get("truss_panels", 8))
    valley_snow_factor = float(pynite_3d_meta.get("valley_snow_factor", 1.0))
    seismic_cs = float(pynite_3d_meta.get("seismic_cs", 0.0))

    n_nodes = int(pynite_3d_meta.get("n_nodes", result_main.get("n_nodes", 0)))
    n_members = int(pynite_3d_meta.get("n_members", result_main.get("n_members", 0)))
    n_braces = int(pynite_3d_meta.get("n_braces", result_main.get("n_braces", 0)))
    n_truss_webs = int(pynite_3d_meta.get("n_truss_webs", result_main.get("n_truss_webs", 0)))

    stage_ref_html = ""
    if stage_js_m is not None:
        ry_part = f" · 1D 기둥 반력 Ry = <strong>{stage_js_ry:.2f} kN</strong>" if stage_js_ry is not None else ""
        stage_ref_html = (
            '<div class="ref-banner">'
            f"<strong>{html.escape(stage_combo_id)} 1D DSM 기준값</strong>: "
            f"지붕 휨모멘트 Mmax = <strong>{stage_js_m:.2f} kN·m</strong>{ry_part}"
            "</div>"
        )
    else:
        stage_ref_html = (
            '<div class="ref-banner">'
            f"<strong>{html.escape(stage_combo_id)}</strong>: 3D 전용 장변 조합으로 1D DSM 대응값 없음 (1~4단계 3D 변화 비교)"
            "</div>"
        )

    stage_summary_html = _render_stage_summary_table_html(stage_df)

    # 1-1. 종합 평가 및 개선 제안 (첫 페이지 하단 배치용 · 해석 수치 기반 자동 생성)
    eff_stage_list = stage_results_list
    if not eff_stage_list and viewer_models:
        stage_lookup = {m_id: (m_lbl, m_res) for m_id, m_lbl, m_res in viewer_models}
        if "stage1" in stage_lookup:
            eff_stage_list = [
                (stage_lookup[k][0], "", "", stage_lookup[k][1])
                for k in ("stage1", "stage2", "stage3", "stage4")
                if k in stage_lookup
            ]
    eval_summary_data = _build_3d_evaluation_summary(
        result_main=result_main,
        stage_results_list=eff_stage_list,
        params=params,
        stage_combo_id=stage_combo_id,
        stage_js_m=stage_js_m,
    )
    eval_summary_html = _render_evaluation_summary_html(eval_summary_data)

    # 1-2 ~ 1-5 단계별 상세표 HTML 생성
    stage_details_blocks: list[str] = []
    for d_idx, (title_txt, one_liner, st_transposed_df, st_formulas) in enumerate(stage_detail_entries):
        tbl_html = _render_transposed_cross_table_html(
            st_transposed_df,
            threshold_pct=error_threshold,
            formula_notes=st_formulas,
        )
        pb_cls = " page-break-before-print" if d_idx == 0 else ""
        stage_details_blocks.append(
            f'<section class="card avoid-break{pb_cls}">'
            f'<h3 class="sub-heading">{html.escape(title_txt)}</h3>'
            f'<p class="stage-desc">{html.escape(one_liner)}</p>'
            f"{tbl_html}"
            "</section>"
        )
    stage_details_html = "\n".join(stage_details_blocks)

    # 2. 다중 조합 3D 비교 그리드 (Base64 PNG 전체 임베드)
    combo_cards_html_list: list[str] = []
    combo_results = result_main.get("combo_results", {})
    for cid, png_bytes, scale_val in combo_png_items:
        b64_img = base64.b64encode(png_bytes).decode("ascii")
        c_res = combo_results.get(cid, {})
        formula_str = COMBO_FORMULA_MAP.get(cid, "")
        uls_badge = '<span class="badge badge-uls">지배 ULS</span>' if cid == governing_uls else ""
        ry_min = float(c_res.get("ry_min_kn", 0.0))
        uplift_cls = "metric-pill metric-uplift" if ry_min < -0.01 else "metric-pill"
        uplift_tag = " (양압)" if ry_min < -0.01 else ""

        reason_txt = recommended_reasons.get(cid, "")
        plain_txt = COMBO_PLAIN_LABEL_MAP.get(cid, cid)
        if reason_txt:
            desc_line = f"{plain_txt} — {reason_txt}"
        else:
            desc_line = f"{plain_txt} 조합의 3D 변형 형상 및 지점 반력 분포입니다."

        truss_metric_html = ""
        if truss_girder_active:
            truss_metric_html = (
                '<div class="metric-pill">'
                '<span class="m-k">트러스 사재 (인장/압축)</span>'
                f'<span class="m-v">{float(c_res.get("truss_web_tension_max_kn", 0.0)):.2f} / '
                f'{float(c_res.get("truss_web_compression_max_kn", 0.0)):.2f} kN</span>'
                "</div>"
            )

        combo_cards_html_list.append(
            '<article class="combo-card avoid-break">'
            '<div class="combo-card-head">'
            f'<div><strong>{html.escape(cid)}</strong> · {html.escape(formula_str)} {uls_badge}</div>'
            f'<div class="scale-tag">변형 확대 ×{scale_val:.1f}</div>'
            "</div>"
            f'<div class="combo-img-box"><img src="data:image/png;base64,{b64_img}" alt="{html.escape(cid)} 3D 변형도 및 지점 반력" /></div>'
            '<div class="metric-grid">'
            f'<div class="metric-pill"><span class="m-k">최대 휨모멘트 Mmax</span><span class="m-v">{float(c_res.get("m_max_knm", 0.0)):.2f} kN·m</span></div>'
            f'<div class="metric-pill"><span class="m-k">최대 전단력 Vmax</span><span class="m-v">{float(c_res.get("v_max_kn", 0.0)):.2f} kN</span></div>'
            f'<div class="{uplift_cls}"><span class="m-k">최소 수직반력 Ry_min</span><span class="m-v">{ry_min:.2f} kN{uplift_tag}</span></div>'
            f'<div class="metric-pill"><span class="m-k">처짐 δv / δx / δz</span><span class="m-v">{float(c_res.get("roof_dv_mm", 0.0)):.2f} / {float(c_res.get("eave_dx_mm", 0.0)):.2f} / {float(c_res.get("eave_dz_mm", 0.0)):.2f} mm</span></div>'
            f'<div class="metric-pill"><span class="m-k">X-가새 (인장/압축)</span><span class="m-v">{float(c_res.get("brace_tension_max_kn", 0.0)):.2f} / {float(c_res.get("brace_compression_max_kn", 0.0)):.2f} kN</span></div>'
            f"{truss_metric_html}"
            "</div>"
            f'<p class="combo-explain">{html.escape(desc_line)}</p>'
            "</article>"
        )

    if combo_cards_html_list:
        grid_cls = "combo-grid combo-grid-1" if len(combo_cards_html_list) == 1 else "combo-grid"
        combo_grid_html = f'<div class="{grid_cls}">{"".join(combo_cards_html_list)}</div>'
    else:
        combo_grid_html = '<p class="muted-note">선택된 하중 조합의 3D 정적 비교 이미지가 없습니다.</p>'

    # 3. 인터랙티브 3D 컬러 컨투어 뷰어 (다중 모델 · 하중 조합 · 표시 모드 선택)
    eff_models = viewer_models if viewer_models else [("main", "현재 해석 모델", result_main)]
    eff_default_model = (
        default_model_id
        if default_model_id and any(m[0] == default_model_id for m in eff_models)
        else eff_models[-1][0]
    )
    if plotly_view_mode == "force":
        default_mode_key = "axial" if plotly_force_metric == "axial" else "moment"
    elif plotly_view_mode == "reactions":
        default_mode_key = "reactions"
    else:
        default_mode_key = "displacement"

    viewer_payload = _serialize_3d_viewer_payload(
        viewer_models=eff_models,
        default_model_id=eff_default_model,
        default_combo_id=plotly_cid,
        default_mode_key=default_mode_key,
        governing_uls=governing_uls,
        selected_combos=list(selected_combos or [c for c, _, _ in combo_png_items]),
    )
    n_viewer_models = len(viewer_payload["models"])
    n_viewer_combos = len(viewer_payload["combo_meta"])
    n_viewer_modes = 4
    n_viewer_total = n_viewer_models * n_viewer_combos * n_viewer_modes
    viewer_payload_json = json.dumps(viewer_payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    truss_status_str = (
        f"ON ({truss_pattern}, {truss_panels}패널, h={truss_h_m:.2f}m)"
        if truss_girder_active
        else "OFF (하현재 타이/기본)"
    )
    brace_status_str = f"ON (A={bracing_area_cm2:.2f} cm²)" if bracing_enabled else "OFF"

    viewer_script_js = """
(function() {
  var dataEl = document.getElementById("report-3d-data");
  var canvasEl = document.getElementById("report-plotly-canvas");
  var modelSel = document.getElementById("viewer-model-select");
  var comboSel = document.getElementById("viewer-combo-select");
  var modeSel = document.getElementById("viewer-mode-select");
  var metricsEl = document.getElementById("viewer-metrics-bar");
  var statusEl = document.getElementById("viewer-status-msg");
  if (!dataEl || !canvasEl || !modelSel || !comboSel || !modeSel) return;

  var payload = JSON.parse(dataEl.textContent || "{}");
  var modelsById = {};
  (payload.models || []).forEach(function(m) {
    modelsById[m.id] = m;
    var opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.label;
    modelSel.appendChild(opt);
  });

  (payload.combo_meta || []).forEach(function(cm) {
    var opt = document.createElement("option");
    opt.value = cm.id;
    var tag = cm.is_uls ? " [지배 ULS]" : (cm.is_selected ? " [비교선택]" : "");
    opt.textContent = cm.id + " · " + cm.formula + tag;
    comboSel.appendChild(opt);
  });

  if (payload.default_model && modelsById[payload.default_model]) {
    modelSel.value = payload.default_model;
  }
  if (payload.default_combo) {
    comboSel.value = payload.default_combo;
  }
  if (payload.default_mode) {
    modeSel.value = payload.default_mode;
  }

  function origPt(nodes, n) {
    var c = nodes[n] || [0, 0, 0];
    return [c[0], c[2], c[1]];
  }
  function defPt(nodes, disp, n, scale) {
    var c = nodes[n] || [0, 0, 0];
    var d = disp[n] || [0, 0, 0];
    return [c[0] + d[0] * scale, c[2] + d[2] * scale, c[1] + d[1] * scale];
  }
  function pushFlatTrace(traces, segs, name, color, width, dash, opacity) {
    if (!segs.length) return;
    var xs = [], ys = [], zs = [];
    for (var i = 0; i < segs.length; i++) {
      var p0 = segs[i][0], p1 = segs[i][1];
      xs.push(p0[0], p1[0], null);
      ys.push(p0[1], p1[1], null);
      zs.push(p0[2], p1[2], null);
    }
    traces.push({
      type: "scatter3d",
      mode: "lines",
      x: xs, y: ys, z: zs,
      name: name,
      line: { color: color, width: width, dash: dash || "solid" },
      opacity: opacity != null ? opacity : 0.95,
      hoverinfo: "skip"
    });
  }
  function pushContourTrace(traces, items, name, width, colorscale, cmin, cmax) {
    if (!items.length) return;
    var xs = [], ys = [], zs = [], cs = [];
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      xs.push(it[0][0], it[1][0], null);
      ys.push(it[0][1], it[1][1], null);
      zs.push(it[0][2], it[1][2], null);
      cs.push(it[2], it[3], it[3]);
    }
    traces.push({
      type: "scatter3d",
      mode: "lines",
      x: xs, y: ys, z: zs,
      name: name,
      line: {
        color: cs,
        colorscale: colorscale,
        cmin: cmin,
        cmax: cmax,
        width: width,
        showscale: false
      },
      opacity: 0.96,
      hoverinfo: "skip"
    });
  }
  function pushColorbarAnchor(traces, refPt, titleText, colorscale, cmin, cmax, tickformat) {
    traces.push({
      type: "scatter3d",
      mode: "markers",
      x: [refPt[0], refPt[0]],
      y: [refPt[1], refPt[1]],
      z: [refPt[2], refPt[2]],
      showlegend: false,
      hoverinfo: "skip",
      marker: {
        size: 0.001,
        opacity: 0.0,
        color: [cmin, cmax],
        colorscale: colorscale,
        cmin: cmin,
        cmax: cmax,
        showscale: true,
        colorbar: {
          title: { text: titleText, side: "right", font: { size: 12, color: "#0f172a" } },
          x: 1.02, y: 0.5, len: 0.78, thickness: 16,
          outlinewidth: 1, outlinecolor: "#cbd5e1",
          bgcolor: "rgba(255,255,255,0.92)",
          tickfont: { size: 10.5, color: "#334155" },
          tickformat: tickformat || ".2f"
        }
      }
    });
  }

  function renderViewer(preserveCamera) {
    if (typeof Plotly === "undefined") {
      if (statusEl) {
        statusEl.style.display = "block";
        statusEl.textContent = "오프라인 상태이거나 Plotly 스크립트를 불러오지 못했습니다. 인터넷에 연결된 브라우저에서 열면 인터랙티브 3D 뷰어가 활성화됩니다.";
      }
      return;
    }
    if (statusEl) statusEl.style.display = "none";

    var model = modelsById[modelSel.value] || (payload.models || [])[0];
    if (!model) return;
    var cid = comboSel.value;
    var cData = model.combos[cid];
    if (!cData) {
      var keys = Object.keys(model.combos || {});
      if (!keys.length) return;
      cid = keys[0];
      comboSel.value = cid;
      cData = model.combos[cid];
    }
    var modeKey = modeSel.value || "displacement";
    var nodes = model.nodes || {};
    var members = model.members || [];
    var supports = model.supports || [];
    var keyNodes = model.key_nodes || [];
    var disp = cData.disp || {};
    var rxn = cData.rxn || {};
    var mArr = cData.m || [];
    var axArr = cData.ax || [];
    var kpi = cData.kpi || {};
    var scale = cData.scale || 1.0;
    var catKr = payload.cat_kr || {};
    var csEng = payload.colorscales.eng;
    var csAxial = payload.colorscales.axial;
    var csRxn = payload.colorscales.reaction;

    // 실시간 KPI 요약 바 갱신
    if (metricsEl) {
      var upliftStyle = (kpi.ry_min < -0.01) ? ' style="color:#be123c;font-weight:700;"' : "";
      var upliftTag = (kpi.ry_min < -0.01) ? " (양압)" : "";
      var trussPart = model.truss_active
        ? " &nbsp;·&nbsp; 트러스 사재 인장 <strong>" + kpi.twt.toFixed(2) + "</strong> / 압축 <strong>" + kpi.twc.toFixed(2) + " kN</strong>"
        : "";
      metricsEl.innerHTML =
        "<strong>" + model.label + "</strong> &nbsp;|&nbsp; 조합 <strong>" + cid + "</strong> (확대 ×" + scale.toFixed(1) + ")" +
        " &nbsp;·&nbsp; Mmax <strong>" + kpi.m_max.toFixed(2) + " kN·m</strong>" +
        " &nbsp;·&nbsp; Vmax <strong>" + kpi.v_max.toFixed(2) + " kN</strong>" +
        " &nbsp;·&nbsp; Ry_min <span" + upliftStyle + ">" + kpi.ry_min.toFixed(2) + " kN" + upliftTag + "</span>" +
        " &nbsp;·&nbsp; δv <strong>" + kpi.dv.toFixed(2) + "</strong> / δx <strong>" + kpi.dx.toFixed(2) + "</strong> / δz <strong>" + kpi.dz.toFixed(2) + " mm</strong>" +
        " &nbsp;·&nbsp; X-가새 인장 <strong>" + kpi.bt.toFixed(2) + "</strong> / 압축 <strong>" + kpi.bc.toFixed(2) + " kN</strong>" +
        trussPart;
    }

    var traces = [];
    var nodeKeys = Object.keys(nodes);
    var refPt = nodeKeys.length ? origPt(nodes, nodeKeys[0]) : [0, 0, 0];

    // 1) 원형 골조 (회색 점선)
    var origFrame = [];
    var frameCats = { column: 1, rafter: 1, tie_beam: 1, purlin: 1, side_girt: 1, truss_chord: 1, chord: 1 };
    for (var i = 0; i < members.length; i++) {
      if (frameCats[members[i][3]]) {
        origFrame.push([origPt(nodes, members[i][1]), origPt(nodes, members[i][2])]);
      }
    }
    pushFlatTrace(traces, origFrame, "원형 골조 (Undeflected)", "#94a3b8", 1.5, "dash", 0.45);

    // 2) 절점 변위 및 부재 중앙 호버 데이터
    var nodeDispMm = {};
    var maxDispMm = 0.0;
    for (var k = 0; k < nodeKeys.length; k++) {
      var nn = nodeKeys[k];
      var d = disp[nn] || [0, 0, 0];
      var dm = Math.sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]) * 1000.0;
      nodeDispMm[nn] = dm;
      if (dm > maxDispMm) maxDispMm = dm;
    }
    var dispCmax = Math.max(maxDispMm, 0.1);

    var maxMoment = 0.0, maxAxialAbs = 0.0;
    var midX = [], midY = [], midZ = [], midText = [], midDisp = [], midForce = [];
    for (var j = 0; j < members.length; j++) {
      var mn = members[j][0], ni = members[j][1], nj = members[j][2], cat = members[j][3];
      var q0 = defPt(nodes, disp, ni, scale), q1 = defPt(nodes, disp, nj, scale);
      var d0 = nodeDispMm[ni] || 0, d1 = nodeDispMm[nj] || 0;
      var dAvg = 0.5 * (d0 + d1), dMax = Math.max(d0, d1);
      var mVal = mArr[j] || 0.0, axVal = axArr[j] || 0.0;
      if (mVal > maxMoment) maxMoment = mVal;
      if (Math.abs(axVal) > maxAxialAbs) maxAxialAbs = Math.abs(axVal);
      var axTag = axVal > 1e-4 ? "인장 +" : (axVal < -1e-4 ? "압축 -" : "0");
      var catLbl = catKr[cat] || cat;
      midX.push(0.5 * (q0[0] + q1[0]));
      midY.push(0.5 * (q0[1] + q1[1]));
      midZ.push(0.5 * (q0[2] + q1[2]));
      midDisp.push(dAvg);
      midForce.push(modeKey === "axial" ? axVal : mVal);
      midText.push(
        "<b>부재 " + mn + "</b> (" + catLbl + ")<br>" +
        "절점: " + ni + " → " + nj + "<br>" +
        "변위: 평균 " + dAvg.toFixed(2) + " mm (최대 " + dMax.toFixed(2) + " mm)<br>" +
        "축력 N: " + (axVal >= 0 ? "+" : "") + axVal.toFixed(2) + " kN (" + axTag + ")<br>" +
        "휨모멘트 |M|: " + mVal.toFixed(2) + " kN·m"
      );
    }

    var modeTitle = "";
    if (modeKey === "displacement") {
      modeTitle = "변위 컨투어 (" + cid + ", ×" + scale.toFixed(1) + " · 최대 " + maxDispMm.toFixed(2) + " mm)";
      var tCol = [], tMain = [], tSec = [];
      for (var i2 = 0; i2 < members.length; i2++) {
        var ni2 = members[i2][1], nj2 = members[i2][2], cat2 = members[i2][3];
        var item = [defPt(nodes, disp, ni2, scale), defPt(nodes, disp, nj2, scale), nodeDispMm[ni2] || 0, nodeDispMm[nj2] || 0];
        if (cat2 === "column") tCol.push(item);
        else if (cat2 === "rafter" || cat2 === "truss_chord" || cat2 === "chord") tMain.push(item);
        else tSec.push(item);
      }
      pushContourTrace(traces, tSec, "퍼린·트러스 사재·X-가새 (변위)", 2.8, csEng, 0.0, dispCmax);
      pushContourTrace(traces, tMain, "래프터·트러스 현재 (변위)", 4.6, csEng, 0.0, dispCmax);
      pushContourTrace(traces, tCol, "주 기둥 (변위)", 6.4, csEng, 0.0, dispCmax);
      pushColorbarAnchor(traces, refPt, "변위 |δ| (mm)", csEng, 0.0, dispCmax, ".2f");
      traces.push({
        type: "scatter3d", mode: "markers",
        x: midX, y: midY, z: midZ,
        name: "부재 정보 (마우스 호버)",
        marker: { size: 2.2, color: midDisp, colorscale: csEng, cmin: 0.0, cmax: dispCmax, opacity: 0.45 },
        text: midText, hovertemplate: "%{text}<extra></extra>"
      });
      var nx = [], ny = [], nz = [], nc = [], ntxt = [];
      for (var kn = 0; kn < keyNodes.length; kn++) {
        var nName = keyNodes[kn];
        var qp = defPt(nodes, disp, nName, scale);
        var dv = disp[nName] || [0, 0, 0];
        var dm2 = nodeDispMm[nName] || 0;
        nx.push(qp[0]); ny.push(qp[1]); nz.push(qp[2]); nc.push(dm2);
        ntxt.push(
          "<b>절점 " + nName + "</b><br>합변위 |δ| = " + dm2.toFixed(2) + " mm<br>" +
          "dx = " + (dv[0]*1000 >= 0 ? "+" : "") + (dv[0]*1000).toFixed(2) +
          " mm · dy = " + (dv[1]*1000 >= 0 ? "+" : "") + (dv[1]*1000).toFixed(2) +
          " mm · dz = " + (dv[2]*1000 >= 0 ? "+" : "") + (dv[2]*1000).toFixed(2) + " mm"
        );
      }
      traces.push({
        type: "scatter3d", mode: "markers",
        x: nx, y: ny, z: nz,
        name: "처마·마루 절점 변위",
        marker: { size: 3.6, color: nc, colorscale: csEng, cmin: 0.0, cmax: dispCmax, line: { color: "#0f172a", width: 0.6 } },
        text: ntxt, hovertemplate: "%{text}<extra></extra>"
      });
    } else if (modeKey === "moment" || modeKey === "axial") {
      var isAxial = modeKey === "axial";
      var cminF = isAxial ? -Math.max(maxAxialAbs, 0.1) : 0.0;
      var cmaxF = isAxial ? Math.max(maxAxialAbs, 0.1) : Math.max(maxMoment, 0.1);
      var cscaleF = isAxial ? csAxial : csEng;
      var cbarTitle = isAxial ? "축력 N (kN · +인장 / -압축)" : "휨모멘트 |M| (kN·m)";
      modeTitle = isAxial
        ? "부재력 컨투어 · 축력 N (" + cid + ", ×" + scale.toFixed(1) + " · 최대 |N| " + maxAxialAbs.toFixed(2) + " kN)"
        : "부재력 컨투어 · 휨모멘트 |M| (" + cid + ", ×" + scale.toFixed(1) + " · 최대 " + maxMoment.toFixed(2) + " kN·m)";
      var fCol = [], fMain = [], fSec = [];
      for (var i3 = 0; i3 < members.length; i3++) {
        var ni3 = members[i3][1], nj3 = members[i3][2], cat3 = members[i3][3];
        var v3 = isAxial ? (axArr[i3] || 0.0) : (mArr[i3] || 0.0);
        var item3 = [defPt(nodes, disp, ni3, scale), defPt(nodes, disp, nj3, scale), v3, v3];
        if (cat3 === "column") fCol.push(item3);
        else if (cat3 === "rafter" || cat3 === "truss_chord" || cat3 === "chord") fMain.push(item3);
        else fSec.push(item3);
      }
      pushContourTrace(traces, fSec, "퍼린·트러스 사재·X-가새", 3.0, cscaleF, cminF, cmaxF);
      pushContourTrace(traces, fMain, "래프터·트러스 현재", 4.8, cscaleF, cminF, cmaxF);
      pushContourTrace(traces, fCol, "주 기둥", 6.5, cscaleF, cminF, cmaxF);
      pushColorbarAnchor(traces, refPt, cbarTitle, cscaleF, cminF, cmaxF, isAxial ? "+.2f" : ".2f");
      traces.push({
        type: "scatter3d", mode: "markers",
        x: midX, y: midY, z: midZ,
        name: "부재력 정보 (마우스 호버)",
        marker: { size: 2.7, color: midForce, colorscale: cscaleF, cmin: cminF, cmax: cmaxF, opacity: 0.55 },
        text: midText, hovertemplate: "%{text}<extra></extra>"
      });
    } else {
      modeTitle = "반력 벡터 (" + cid + " · Ry " + kpi.ry_max.toFixed(2) + " / Ry_min " + kpi.ry_min.toFixed(2) + " / Rx " + kpi.rx_max.toFixed(2) + " kN)";
      var dCol = [], dRaf = [], dTie = [], dTC = [], dTW = [], dBT = [], dBC = [];
      for (var i4 = 0; i4 < members.length; i4++) {
        var seg4 = [defPt(nodes, disp, members[i4][1], scale), defPt(nodes, disp, members[i4][2], scale)];
        var cat4 = members[i4][3];
        if (cat4.indexOf("brace_") === 0) {
          if ((axArr[i4] || 0) >= 0) dBT.push(seg4); else dBC.push(seg4);
        } else if (cat4 === "truss_chord" || cat4 === "chord") dTC.push(seg4);
        else if (cat4 === "truss_web") dTW.push(seg4);
        else if (cat4 === "column") dCol.push(seg4);
        else if (cat4 === "rafter") dRaf.push(seg4);
        else dTie.push(seg4);
      }
      pushFlatTrace(traces, dTie, "장변 타이빔 / 퍼린", "#64748b", 2.2, "solid", 0.75);
      pushFlatTrace(traces, dTW, "트러스 사재", "#06b6d4", 1.7, "solid", 0.78);
      pushFlatTrace(traces, dTC, "트러스 거더 상·하현재", "#0d9488", 2.8, "solid", 0.82);
      pushFlatTrace(traces, dBT, "X-브레이싱 인장 (+)", "#16a34a", 2.1, "solid", 0.80);
      pushFlatTrace(traces, dBC, "X-브레이싱 압축 (-)", "#ea580c", 2.1, "solid", 0.80);
      pushFlatTrace(traces, dRaf, "지붕 래프터", "#2563eb", 3.5, "solid", 0.85);
      pushFlatTrace(traces, dCol, "주 기둥", "#0f172a", 5.0, "solid", 0.88);
      traces.push({
        type: "scatter3d", mode: "markers",
        x: midX, y: midY, z: midZ,
        name: "부재 정보 (마우스 호버)",
        marker: { size: 2.5, color: "#475569", opacity: 0.35 },
        text: midText, hovertemplate: "%{text}<extra></extra>"
      });

      var zMin = Infinity, zMax = -Infinity;
      for (var zIdx = 0; zIdx < nodeKeys.length; zIdx++) {
        var hVal = nodes[nodeKeys[zIdx]][1];
        if (hVal < zMin) zMin = hVal;
        if (hVal > zMax) zMax = hVal;
      }
      var zHeight = Math.max((zMax > zMin ? zMax - zMin : 4.0), 1.0);
      var maxRxnMag = 1.0, ryAbsMax = 1.0;
      for (var s0 = 0; s0 < supports.length; s0++) {
        var rv0 = rxn[supports[s0]] || [0, 0, 0];
        var mag0 = Math.sqrt(rv0[0]*rv0[0] + rv0[1]*rv0[1] + rv0[2]*rv0[2]);
        if (mag0 > maxRxnMag) maxRxnMag = mag0;
        if (Math.abs(rv0[1]) > ryAbsMax) ryAbsMax = Math.abs(rv0[1]);
      }
      var arrowUnit = Math.max(zHeight * 0.44, 1.4) / Math.max(maxRxnMag, 1e-6);
      var coneSize = Math.max(zHeight * 0.085, 0.28);
      var segComp = [], segUp = [], segHor = [];
      var cComp = [], cUp = [], cHor = [];
      var ulX = [], ulY = [], ulZ = [], ulT = [];
      for (var s1 = 0; s1 < supports.length; s1++) {
        var sn = supports[s1];
        var pt = origPt(nodes, sn);
        var rv = rxn[sn] || [0, 0, 0];
        var fx = rv[0], fy = rv[1], fz = rv[2];
        if (Math.abs(fy) > 0.05) {
          var vLen = fy * arrowUnit;
          var segV = [[pt[0], pt[1], pt[2] - vLen], [pt[0], pt[1], pt[2]]];
          if (fy < 0) {
            segUp.push(segV);
            cUp.push([pt[0], pt[1], pt[2], 0, 0, -1]);
            ulX.push(pt[0]); ulY.push(pt[1]); ulZ.push(pt[2] - vLen + 0.32);
            ulT.push("양압 " + fy.toFixed(2) + " kN");
          } else {
            segComp.push(segV);
            cComp.push([pt[0], pt[1], pt[2], 0, 0, 1]);
          }
        }
        var hMag = Math.hypot(fx, fz);
        if (hMag > 0.05) {
          var ex = pt[0] + fx * arrowUnit, ey = pt[1] + fz * arrowUnit;
          segHor.push([[pt[0], pt[1], pt[2]], [ex, ey, pt[2]]]);
          cHor.push([ex, ey, pt[2], fx / hMag, fz / hMag, 0]);
        }
      }
      pushFlatTrace(traces, segComp, "수직 압축 반력 Ry (+)", "#0284c7", 6.0, "solid", 0.95);
      pushFlatTrace(traces, segUp, "양압 인발 반력 Ry (-)", "#dc2626", 7.0, "solid", 0.95);
      pushFlatTrace(traces, segHor, "수평 반력 Rx / Rz", "#7c3aed", 4.5, "solid", 0.95);
      [
        [cComp, "#0284c7", "Ry (+) 화살촉"],
        [cUp, "#dc2626", "Ry (-) 양압 화살촉"],
        [cHor, "#7c3aed", "Rx/Rz 화살촉"]
      ].forEach(function(cfg) {
        if (!cfg[0].length) return;
        traces.push({
          type: "cone",
          x: cfg[0].map(function(p) { return p[0]; }),
          y: cfg[0].map(function(p) { return p[1]; }),
          z: cfg[0].map(function(p) { return p[2]; }),
          u: cfg[0].map(function(p) { return p[3]; }),
          v: cfg[0].map(function(p) { return p[4]; }),
          w: cfg[0].map(function(p) { return p[5]; }),
          sizemode: "absolute", sizeref: coneSize, anchor: "tip",
          showscale: false,
          colorscale: [[0, cfg[1]], [1, cfg[1]]],
          name: cfg[2], showlegend: false, hoverinfo: "skip"
        });
      });
      if (ulX.length) {
        traces.push({
          type: "scatter3d", mode: "text",
          x: ulX, y: ulY, z: ulZ, text: ulT,
          name: "양압 인발 경고 라벨",
          textfont: { size: 10.5, color: "#b91c1c" },
          hoverinfo: "skip"
        });
      }
      var ryLim = Math.max(ryAbsMax, 0.5);
      pushColorbarAnchor(traces, refPt, "수직 반력 Ry (kN · +압축 / -양압)", csRxn, -ryLim, ryLim, "+.1f");
    }

    // 4) 공통 지점 마커
    var supX = [], supY = [], supZ = [], supRy = [], supTxt = [];
    var supRyMax = 0.5;
    for (var s2 = 0; s2 < supports.length; s2++) {
      var sn2 = supports[s2];
      var pt2 = origPt(nodes, sn2);
      var rv2 = rxn[sn2] || [0, 0, 0];
      supX.push(pt2[0]); supY.push(pt2[1]); supZ.push(pt2[2]); supRy.push(rv2[1]);
      if (Math.abs(rv2[1]) > supRyMax) supRyMax = Math.abs(rv2[1]);
      var uFlag = rv2[1] < -0.05 ? " ⚠ 양압(인발)" : "";
      supTxt.push(
        "<b>지점 " + sn2 + "</b>" + uFlag + "<br>" +
        "Ry = " + (rv2[1] >= 0 ? "+" : "") + rv2[1].toFixed(2) + " kN<br>" +
        "Rx = " + (rv2[0] >= 0 ? "+" : "") + rv2[0].toFixed(2) + " kN<br>" +
        "Rz = " + (rv2[2] >= 0 ? "+" : "") + rv2[2].toFixed(2) + " kN"
      );
    }
    var supMarker = (modeKey === "reactions")
      ? { size: 5.5, color: supRy, colorscale: csRxn, cmin: -supRyMax, cmax: supRyMax, symbol: "diamond", line: { color: "#0f172a", width: 1.0 } }
      : { size: 4.0, color: "#0f172a", symbol: "diamond" };
    traces.push({
      type: "scatter3d", mode: "markers",
      x: supX, y: supY, z: supZ,
      name: "지점 반력 (Supports)",
      marker: supMarker,
      text: supTxt,
      hovertemplate: "%{text}<extra></extra>"
    });

    var prevCam = { eye: { x: 1.45, y: -1.55, z: 0.85 } };
    if (preserveCamera && canvasEl._fullLayout && canvasEl._fullLayout.scene && canvasEl._fullLayout.scene.camera) {
      prevCam = canvasEl._fullLayout.scene.camera;
    }

    var layout = {
      title: {
        text: "3D 인터랙티브 뷰어 · " + modeTitle,
        font: { size: 14, color: "#0f172a" },
        x: 0.01, xanchor: "left"
      },
      height: 610,
      margin: { l: 0, r: 92, t: 44, b: 10 },
      paper_bgcolor: "white",
      legend: {
        orientation: "h", yanchor: "bottom", y: -0.05, xanchor: "center", x: 0.46,
        font: { size: 11 }, bgcolor: "rgba(255,255,255,0.85)"
      },
      scene: {
        xaxis: { title: "Span X (m)", backgroundcolor: "#f8fafc", gridcolor: "#e2e8f0" },
        yaxis: { title: "Bay Z (m)", backgroundcolor: "#f8fafc", gridcolor: "#e2e8f0" },
        zaxis: { title: "Height Y (m)", backgroundcolor: "#f1f5f9", gridcolor: "#cbd5e1" },
        aspectmode: "data",
        camera: prevCam
      }
    };

    Plotly.react(canvasEl, traces, layout, { responsive: true, displaylogo: false });
  }

  modelSel.addEventListener("change", function() { renderViewer(true); });
  comboSel.addEventListener("change", function() { renderViewer(true); });
  modeSel.addEventListener("change", function() { renderViewer(true); });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function() { renderViewer(false); });
  } else {
    renderViewer(false);
  }
})();
"""

    # 4. 부지 배치 평면도 및 남측 입면도 (A-000)
    a000_section_html = ""
    if isinstance(a000_png_bytes, (bytes, bytearray)) and len(a000_png_bytes) > 0:
        a000_b64 = base64.b64encode(bytes(a000_png_bytes)).decode("ascii")
        meta_a000 = a000_meta if isinstance(a000_meta, dict) else {}
        a000_proj = str(
            meta_a000.get("project_name") or project_name or source_label or "GREENHOUSE PROJECT"
        ).strip()
        a000_span_m = float(meta_a000.get("span_m", span_m))
        a000_frame_spans = int(meta_a000.get("frame_spans", frame_spans))
        a000_gh_w_m = a000_span_m * a000_frame_spans
        a000_len_m = float(meta_a000.get("length_m", total_length_m))
        a000_mgmt_w_m = float(meta_a000.get("mgmt_width_m", 0.0))
        a000_mgmt_side_code = _normalize_mgmt_side(meta_a000.get("mgmt_side", "east"))
        a000_mgmt_side_kr = MGMT_SIDE_LABELS_KR.get(a000_mgmt_side_code, "동측(East)")
        a000_corridor_w_m = float(meta_a000.get("corridor_w_m", 0.0))
        a000_tank_cfg = _normalize_buffer_tank_config(meta_a000.get("buffer_tank_config", "split"))
        a000_crop_area = float(meta_a000.get("crop_area_m2", a000_gh_w_m * a000_len_m))
        a000_tank_loc = _normalize_tank_location(meta_a000.get("tank_location", "auto"), a000_crop_area)
        a000_yard_side = _normalize_tank_yard_side(meta_a000.get("tank_yard_side", "adjacent"))
        a000_yard_w_m = float(meta_a000.get("yard_width_m", 20.0 if a000_tank_loc == "outdoor" else 0.0))

        a000_scale_str = (
            f"{a000_span_m:.1f}m × {a000_frame_spans}연동 = {a000_gh_w_m:.1f}m "
            f"(길이 L={a000_len_m:.1f}m)"
        )
        mgmt_detail_str = (
            f"{a000_mgmt_side_kr} ({a000_mgmt_side_code} · 폭 {a000_mgmt_w_m:.1f}m)"
            if a000_mgmt_w_m > 0.0
            else f"{a000_mgmt_side_kr} ({a000_mgmt_side_code})"
        )
        corridor_part = f" · 중앙 복도 {a000_corridor_w_m:.1f}m" if a000_corridor_w_m > 0.0 else ""
        tank_cfg_kr = "겸용(단일)" if a000_tank_cfg == "combined" else "분리(냉·온수)"
        if a000_tank_loc == "outdoor" and a000_yard_w_m > 0.0:
            yard_dir_kr = "북측 배면" if a000_yard_side == "north" else "관리동 인접"
            tank_summary_str = f"축열조 {tank_cfg_kr} · 옥외 야드({yard_dir_kr} {a000_yard_w_m:.0f}m)"
        else:
            tank_summary_str = f"축열조 {tank_cfg_kr} · 관리동 내부"

        a000_section_html = (
            '<section class="card avoid-break page-break-before-print a000-drawing-section">'
            '<h2 class="sec-heading">'
            '<span>4. 부지 배치 평면도 및 남측 입면도 (A-000)</span>'
            '<span class="sec-count-tag">SITE PLAN &amp; ELEVATION · UNIT: mm</span>'
            "</h2>"
            '<p class="sec-sub">'
            f"프로젝트: <strong>{html.escape(a000_proj)}</strong> · "
            "도면번호: <strong>A-000</strong> · "
            f"재배동 규모: <strong>{html.escape(a000_scale_str)}</strong> · "
            f"관리동 위치: <strong>{html.escape(mgmt_detail_str)}</strong>{html.escape(corridor_part)} · "
            f"설비 탱크: <strong>{html.escape(tank_summary_str)}</strong> · "
            "단위: <strong>UNIT: mm</strong>"
            "</p>"
            '<figure class="a000-drawing-figure">'
            '<div class="a000-drawing-box">'
            f'<img src="data:image/png;base64,{a000_b64}" '
            f'alt="{html.escape(a000_proj)} A-000 부지 배치 평면도 및 남측 입면도" />'
            "</div>"
            '<figcaption class="a000-caption">'
            f"<strong>[A-000] {html.escape(a000_proj)}</strong> | "
            f"재배동 {html.escape(a000_scale_str)} · 관리동 {html.escape(mgmt_detail_str)} · "
            f"{html.escape(tank_summary_str)} · UNIT: mm<br/>"
            "※ 본 A-000 도면은 Pre-FEED 및 3D 구조해석 입력 치수를 바탕으로 자동 생성된 "
            "<strong>기본 배치 검토 참고용 도면</strong>입니다. "
            "건축 인허가·실시설계 및 시공 단계에서는 건축사사무소의 최종 검토 및 상세 도면(관리동 내부 구획·기초 상세 등)을 기준으로 확정하시기 바랍니다."
            "</figcaption>"
            "</figure>"
            "</section>"
        )

    report_title_text = str(project_name or "").strip() or "3D 구조해석 교차 검증 리포트"

    doc_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(report_title_text)} — 3D 구조해석 교차 검증 리포트</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
  <style>
    @page {{
      size: A4 portrait;
      margin: 11mm 10mm 12mm 10mm;
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      margin: 0;
      padding: 0;
      background: #eef2f7;
      color: #0f172a;
      font-family: "Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 13px;
      line-height: 1.55;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }}
    .page-shell {{
      max-width: 1120px;
      margin: 22px auto 40px auto;
      padding: 26px 28px 30px 28px;
      background: #ffffff;
      border: 1px solid #dbe4f0;
      border-radius: 10px;
      box-shadow: 0 4px 18px rgba(30, 58, 138, 0.06);
    }}
    .cover-header {{
      background: #ffffff;
      color: #0f172a;
      border-top: 3.5px solid #1e3a8a;
      border-bottom: 1.5px solid #1e3a8a;
      padding: 16px 2px 16px 2px;
      margin-bottom: 18px;
    }}
    .cover-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      flex-wrap: wrap;
    }}
    .cover-title-block {{
      flex: 1 1 460px;
      min-width: 280px;
    }}
    .cover-eyebrow {{
      font-size: 11.5px;
      font-weight: 700;
      letter-spacing: 0.02em;
      color: #1d4ed8;
      margin-bottom: 6px;
    }}
    .cover-title {{
      margin: 0;
      font-size: 23px;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: #0f172a;
      border-left: 4px solid #1e3a8a;
      padding-left: 11px;
      line-height: 1.25;
    }}
    .cover-title[contenteditable="true"] {{
      cursor: text;
      border-radius: 3px;
      transition: background 0.15s ease, box-shadow 0.15s ease;
    }}
    .cover-title[contenteditable="true"]:hover {{
      background: #f8fbff;
    }}
    .cover-title[contenteditable="true"]:focus {{
      outline: none;
      background: #eff6ff;
      box-shadow: 0 0 0 2px #93c5fd;
    }}
    .cover-sub {{
      margin: 8px 0 0 0;
      font-size: 12px;
      color: #475569;
    }}
    .cover-right-col {{
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 8px;
    }}
    .cover-meta-box {{
      background: #f8fbff;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 8px 13px;
      font-size: 11.2px;
      line-height: 1.6;
      color: #334155;
      text-align: right;
      min-width: 230px;
    }}
    .cover-meta-box strong {{
      color: #1e3a8a;
      font-weight: 700;
    }}
    .print-btn {{
      appearance: none;
      border: 1px solid #1e3a8a;
      background: #1e3a8a;
      color: #ffffff;
      font-size: 12px;
      font-weight: 700;
      padding: 7px 14px;
      border-radius: 6px;
      cursor: pointer;
      white-space: nowrap;
    }}
    .print-btn:hover {{
      background: #1d4ed8;
      border-color: #1d4ed8;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0;
      margin-top: 15px;
      background: #f8fbff;
      border: 1px solid #cbd5e1;
      border-top: 2px solid #1e3a8a;
      border-radius: 6px;
      overflow: hidden;
    }}
    .kpi-box {{
      padding: 11px 14px;
      border-right: 1px solid #e2e8f0;
    }}
    .kpi-box:last-child {{
      border-right: none;
    }}
    .kpi-label {{
      font-size: 11px;
      color: #64748b;
      font-weight: 600;
      margin-bottom: 4px;
    }}
    .kpi-val {{
      font-size: 14px;
      font-weight: 800;
      color: #1e3a8a;
      line-height: 1.35;
    }}
    .kpi-sub {{
      font-size: 11px;
      color: #475569;
      margin-top: 4px;
      line-height: 1.38;
    }}
    .card {{
      background: #ffffff;
      border: 1px solid #dbe4f0;
      border-radius: 8px;
      padding: 16px 18px;
      margin-bottom: 16px;
    }}
    .avoid-break {{
      page-break-inside: avoid;
      break-inside: avoid;
    }}
    .sec-heading {{
      margin: 0 0 10px 0;
      font-size: 14.5px;
      font-weight: 700;
      color: #ffffff;
      background: #1e3a8a;
      border: none;
      border-radius: 4px;
      padding: 7px 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      letter-spacing: -0.01em;
    }}
    .sub-heading {{
      margin: 0 0 6px 0;
      font-size: 13.8px;
      font-weight: 700;
      color: #1e3a8a;
      border-left: 3.5px solid #1e3a8a;
      padding-left: 9px;
    }}
    .sec-sub, .stage-desc {{
      margin: 0 0 10px 0;
      font-size: 12px;
      color: #475569;
    }}
    .notice-box {{
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-left: 3.5px solid #1e3a8a;
      color: #1e3a8a;
      border-radius: 6px;
      padding: 8px 12px;
      font-size: 12px;
      font-weight: 500;
      margin: 8px 0 11px 0;
    }}
    .ref-banner {{
      background: #f8fbff;
      border: 1px solid #dbeafe;
      border-radius: 6px;
      padding: 8px 12px;
      font-size: 12px;
      color: #1e3a8a;
      margin-bottom: 10px;
    }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
    }}
    .report-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 11.8px;
    }}
    .report-table th, .report-table td {{
      border: 1px solid #e2e8f0;
      padding: 6.5px 8px;
      text-align: left;
      vertical-align: middle;
    }}
    .report-table thead th {{
      background: #f8fbff;
      color: #1e3a8a;
      font-weight: 700;
      white-space: nowrap;
      border-top: 1.5px solid #1e3a8a;
      border-bottom: 1.5px solid #1e3a8a;
    }}
    .report-table td.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    .report-table td.muted {{
      color: #94a3b8;
    }}
    .stage-table {{
      table-layout: fixed;
      width: 100%;
    }}
    .stage-table th.metric-col, .stage-table th.metric-name {{
      width: 21%;
      background: #f8fbff;
      color: #1e3a8a;
      font-weight: 700;
      white-space: normal;
      word-break: keep-all;
    }}
    .stage-table th.stage-col {{
      text-align: center;
      white-space: normal;
      word-break: keep-all;
      line-height: 1.35;
    }}
    .stage-table th.stage-final-head {{
      background: #dbeafe !important;
      color: #1e3a8a !important;
    }}
    .stage-table td.stage-final-col {{
      background: #eff6ff;
      color: #1e3a8a;
      font-weight: 700;
    }}
    .stage-table td.stage-text {{
      white-space: normal;
      word-break: keep-all;
      line-height: 1.45;
      color: #334155;
    }}
    .stage-table td.num {{
      text-align: center;
    }}
    .stage-table td.delta-down {{
      background: #ecfdf5 !important;
      color: #047857 !important;
      font-weight: 700;
      text-align: center;
      white-space: normal;
      word-break: keep-all;
    }}
    .stage-table td.delta-up {{
      background: #fffbeb !important;
      color: #b45309 !important;
      font-weight: 700;
      text-align: center;
      white-space: normal;
      word-break: keep-all;
    }}
    .stage-table td.delta-neutral {{
      color: #475569;
      text-align: center;
      white-space: normal;
      word-break: keep-all;
    }}
    .cross-table th.metric-col, .cross-table th.metric-name {{
      background: #f8fbff;
      color: #1e3a8a;
      font-weight: 600;
      white-space: nowrap;
    }}
    .cross-table th.combo-col {{
      text-align: center;
    }}
    .cross-table td.hl-warn {{
      background: #fff1f2;
      color: #be123c;
      font-weight: 700;
    }}
    .cross-table td.hl-good {{
      background: #ecfdf5;
      color: #047857;
      font-weight: 700;
    }}
    .formula-note {{
      margin-top: 8px;
      background: #f8fbff;
      border: 1px solid #dbeafe;
      border-radius: 6px;
      padding: 7px 10px;
      font-size: 11px;
      color: #475569;
      line-height: 1.6;
    }}
    .combo-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    .combo-grid-1 {{
      grid-template-columns: 1fr;
    }}
    .combo-card {{
      border: 1px solid #cbd5e1;
      border-top: 2.5px solid #1e3a8a;
      border-radius: 8px;
      padding: 12px;
      background: #ffffff;
    }}
    .combo-card-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-size: 12.2px;
      color: #0f172a;
      margin-bottom: 8px;
      flex-wrap: wrap;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 10.5px;
      font-weight: 700;
      margin-left: 4px;
    }}
    .badge-uls {{
      background: #fef3c7;
      color: #b45309;
      border: 1px solid #fcd34d;
    }}
    .scale-tag {{
      font-size: 11px;
      font-weight: 600;
      color: #1e3a8a;
      background: #eff6ff;
      border: 1px solid #dbeafe;
      padding: 2px 7px;
      border-radius: 4px;
    }}
    .combo-img-box {{
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      overflow: hidden;
      background: #ffffff;
      margin-bottom: 8px;
    }}
    .combo-img-box img {{
      display: block;
      width: 100%;
      height: auto;
    }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
      margin-bottom: 8px;
    }}
    .metric-pill {{
      background: #f8fbff;
      border: 1px solid #dbeafe;
      border-radius: 5px;
      padding: 5px 8px;
      display: flex;
      flex-direction: column;
      gap: 1px;
    }}
    .metric-uplift {{
      background: #fff1f2;
      border-color: #fecdd3;
    }}
    .metric-uplift .m-v {{
      color: #be123c;
    }}
    .m-k {{
      font-size: 10.2px;
      color: #64748b;
    }}
    .m-v {{
      font-size: 11.6px;
      font-weight: 700;
      color: #1e3a8a;
      font-variant-numeric: tabular-nums;
    }}
    .combo-explain {{
      margin: 0;
      font-size: 11.5px;
      color: #334155;
      background: #f8fbff;
      border-radius: 5px;
      padding: 6px 9px;
      border-left: 3px solid #1e3a8a;
    }}
    .viewer-toolbar {{
      display: grid;
      grid-template-columns: 1.25fr 1.35fr 1.15fr;
      gap: 10px;
      background: #f8fbff;
      border: 1px solid #dbeafe;
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 10px;
    }}
    .viewer-ctrl {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .viewer-ctrl label {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 11px;
      font-weight: 700;
      color: #1e3a8a;
    }}
    .sec-count-tag {{
      display: inline-block;
      margin-left: auto;
      padding: 2px 8px;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.14);
      color: #dbeafe;
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: 0.04em;
      white-space: nowrap;
    }}
    .ctrl-count {{
      display: inline-block;
      padding: 1px 6px;
      border-radius: 4px;
      background: #dbeafe;
      color: #1e3a8a;
      font-size: 10.5px;
      font-weight: 700;
    }}
    .viewer-ctrl select {{
      appearance: auto;
      width: 100%;
      padding: 7px 9px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      background: #ffffff;
      color: #0f172a;
      font-size: 12px;
      font-weight: 600;
      font-family: inherit;
    }}
    .viewer-metrics-bar {{
      background: #f8fbff;
      border: 1px solid #dbeafe;
      border-radius: 6px;
      padding: 8px 11px;
      font-size: 11.5px;
      color: #334155;
      margin-bottom: 10px;
      line-height: 1.55;
    }}
    .plotly-interactive-wrap {{
      border: 1px solid #dbeafe;
      border-radius: 8px;
      padding: 6px;
      background: #ffffff;
    }}
    .print-only-note {{
      display: none;
      background: #f8fbff;
      border: 1px dashed #93c5fd;
      border-radius: 6px;
      padding: 12px 14px;
      font-size: 11.5px;
      color: #1e3a8a;
    }}
    .muted-note {{
      color: #64748b;
      font-size: 12px;
      margin: 6px 0;
    }}
    .a000-drawing-figure {{
      margin: 0;
    }}
    .a000-drawing-box {{
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 8px;
      text-align: center;
      overflow: hidden;
    }}
    .a000-drawing-box img {{
      display: block;
      width: 100%;
      height: auto;
      margin: 0 auto;
    }}
    .a000-caption {{
      margin-top: 8px;
      padding: 8px 10px;
      background: #f8fbff;
      border: 1px solid #dbeafe;
      border-radius: 6px;
      font-size: 11.2px;
      line-height: 1.55;
      color: #334155;
    }}
    .disclaimer-footer {{
      background: #fffbeb;
      border: 1px solid #f59e0b;
      border-left: 4px solid #d97706;
      border-radius: 6px;
      padding: 12px 15px;
      font-size: 11.5px;
      color: #78350f;
      line-height: 1.65;
      margin-top: 12px;
    }}
    .disclaimer-footer strong {{
      color: #b45309;
    }}
    @media (max-width: 820px) {{
      .page-shell {{
        padding: 16px 14px;
        margin: 0;
        border-radius: 0;
      }}
      .kpi-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .kpi-box {{
        border-bottom: 1px solid #e2e8f0;
      }}
      .combo-grid {{
        grid-template-columns: 1fr;
      }}
      .viewer-toolbar {{
        grid-template-columns: 1fr;
      }}
      .eval-two-col, .eval-actions-grid {{
        grid-template-columns: 1fr;
      }}
    }}
    .eval-card {{
      border: 1px solid #bfdbfe;
      border-top: 2.5px solid #1e3a8a;
      background: #ffffff;
    }}
    .eval-head-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 10px;
      padding-bottom: 8px;
      border-bottom: 1px solid #e2e8f0;
    }}
    .eval-head-row .sec-heading {{
      margin: 0;
      background: transparent;
      color: #1e3a8a;
      padding: 0 0 0 9px;
      border-left: 3.5px solid #1e3a8a;
      border-radius: 0;
      font-size: 14px;
    }}
    .eval-badge {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 5px;
      font-size: 11.2px;
      font-weight: 800;
      letter-spacing: -0.01em;
    }}
    .eval-badge-good {{
      background: #ecfdf5;
      color: #047857;
      border: 1px solid #a7f3d0;
    }}
    .eval-badge-warn {{
      background: #fffbeb;
      color: #b45309;
      border: 1px solid #f59e0b;
    }}
    .eval-badge-danger {{
      background: #fff1f2;
      color: #be123c;
      border: 1px solid #fecdd3;
    }}
    .eval-headline {{
      border-radius: 6px;
      padding: 9px 12px;
      font-size: 12.2px;
      font-weight: 600;
      line-height: 1.5;
      margin-bottom: 10px;
    }}
    .eval-headline-good {{
      background: #f0fdf4;
      border: 1px solid #bbf7d0;
      color: #14532d;
    }}
    .eval-headline-warn {{
      background: #fffbeb;
      border: 1px solid #f59e0b;
      color: #78350f;
    }}
    .eval-headline-danger {{
      background: #fff1f2;
      border: 1px solid #fecdd3;
      color: #881337;
    }}
    .eval-two-col {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 10px;
    }}
    .eval-box {{
      border-radius: 7px;
      padding: 10px 12px;
    }}
    .eval-box-pos {{
      background: #f0fdf4;
      border: 1px solid #bbf7d0;
      border-top: 3px solid #059669;
    }}
    .eval-box-warn {{
      background: #fffbeb;
      border: 1px solid #fde68a;
      border-top: 3px solid #d97706;
    }}
    .eval-box-title {{
      font-size: 12px;
      font-weight: 800;
      margin-bottom: 5px;
    }}
    .eval-box-pos .eval-box-title {{
      color: #047857;
    }}
    .eval-box-warn .eval-box-title {{
      color: #b45309;
    }}
    .eval-box ul {{
      margin: 0;
      padding-left: 16px;
      font-size: 11.5px;
      line-height: 1.5;
      color: #1e293b;
    }}
    .eval-box li {{
      margin-bottom: 4px;
    }}
    .eval-box li:last-child {{
      margin-bottom: 0;
    }}
    .eval-actions-wrap {{
      background: #f8fbff;
      border: 1px solid #bfdbfe;
      border-radius: 7px;
      padding: 10px 12px;
    }}
    .eval-actions-title {{
      font-size: 12px;
      font-weight: 800;
      color: #1e3a8a;
      margin-bottom: 6px;
    }}
    .eval-actions-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px 12px;
    }}
    .eval-action-item {{
      display: flex;
      align-items: flex-start;
      gap: 6px;
      font-size: 11.3px;
      line-height: 1.45;
      color: #334155;
    }}
    .eval-action-item code {{
      font-size: 10.5px;
      background: #dbeafe;
      padding: 1px 4px;
      border-radius: 4px;
      color: #1e3a8a;
    }}
    .eval-check {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 16px;
      height: 16px;
      min-width: 16px;
      border-radius: 4px;
      background: #1e3a8a;
      color: #ffffff;
      font-size: 10px;
      font-weight: 800;
      margin-top: 2px;
    }}
    .eval-baseline-note {{
      margin-top: 8px;
      padding-top: 6px;
      border-top: 1px dashed #bfdbfe;
      font-size: 11px;
      color: #475569;
    }}
    @media print {{
      @page {{
        size: A4 portrait;
        margin: 9mm 9.5mm 9.5mm 9.5mm;
      }}
      body {{
        background: #ffffff;
        font-size: 10px;
        line-height: 1.4;
      }}
      .page-shell {{
        max-width: none;
        margin: 0;
        padding: 0;
        border: none;
        box-shadow: none;
        border-radius: 0;
      }}
      .no-print {{
        display: none !important;
      }}
      .page-break-before-print {{
        page-break-before: always;
        break-before: page;
      }}
      .cover-header {{
        padding: 8px 0 9px 0;
        margin-bottom: 9px;
      }}
      .cover-eyebrow {{
        font-size: 9px;
        margin-bottom: 3px;
      }}
      .cover-title {{
        font-size: 16px;
        padding-left: 8px;
      }}
      .cover-sub {{
        font-size: 9.2px;
        margin-top: 4px;
      }}
      .cover-meta-box {{
        padding: 5px 9px;
        font-size: 8.6px;
        min-width: 175px;
      }}
      .kpi-grid {{
        grid-template-columns: repeat(4, minmax(0, 1fr));
        margin-top: 8px;
      }}
      .kpi-box {{
        padding: 6px 8px;
      }}
      .kpi-label {{
        font-size: 8.5px;
        margin-bottom: 2px;
      }}
      .kpi-val {{
        font-size: 10.8px;
        line-height: 1.28;
      }}
      .kpi-sub {{
        font-size: 8.4px;
        margin-top: 2px;
        line-height: 1.28;
      }}
      .card {{
        box-shadow: none;
        padding: 9px 11px;
        margin-bottom: 8px;
        border-radius: 6px;
      }}
      .sec-heading {{
        font-size: 11.2px;
        margin-bottom: 6px;
        padding: 5px 10px;
      }}
      .sec-count-tag {{
        font-size: 8.2px;
        padding: 1px 6px;
      }}
      .sub-heading {{
        font-size: 10.8px;
      }}
      .sec-sub, .stage-desc {{
        font-size: 9.2px;
        margin-bottom: 6px;
      }}
      .notice-box {{
        padding: 5px 8px;
        font-size: 9px;
        margin: 4px 0 6px 0;
      }}
      .ref-banner {{
        padding: 4.5px 8px;
        font-size: 9px;
        margin-bottom: 6px;
      }}
      .table-wrap {{
        overflow: visible !important;
      }}
      .report-table {{
        width: 100%;
        table-layout: fixed;
        font-size: 8.5px;
      }}
      .report-table th, .report-table td {{
        padding: 2.8px 4px;
        word-break: keep-all;
        overflow-wrap: anywhere;
        line-height: 1.3;
      }}
      .cross-table th.metric-col, .cross-table th.metric-name {{
        width: 23%;
        white-space: normal;
      }}
      .cross-table td.num {{
        font-size: 8.2px;
        padding: 2.8px 3px;
      }}
      .stage-table th.metric-col, .stage-table th.metric-name {{
        width: 22%;
      }}
      .eval-head-row {{
        margin-bottom: 5px;
        padding-bottom: 5px;
      }}
      .eval-head-row .sec-heading {{
        font-size: 11px;
      }}
      .eval-badge {{
        padding: 2px 7px;
        font-size: 8.8px;
      }}
      .eval-headline {{
        padding: 6px 8px;
        font-size: 9.3px;
        line-height: 1.38;
        margin-bottom: 6px;
      }}
      .eval-two-col {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 6px;
        margin-bottom: 6px;
      }}
      .eval-box {{
        padding: 6px 8px;
        border-radius: 5px;
      }}
      .eval-box-title {{
        font-size: 9.2px;
        margin-bottom: 3px;
      }}
      .eval-box ul {{
        padding-left: 13px;
        font-size: 8.6px;
        line-height: 1.36;
      }}
      .eval-box li {{
        margin-bottom: 2.5px;
      }}
      .eval-actions-wrap {{
        padding: 6px 8px;
        border-radius: 5px;
      }}
      .eval-actions-title {{
        font-size: 9.2px;
        margin-bottom: 4px;
      }}
      .eval-actions-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 4px 8px;
      }}
      .eval-action-item {{
        font-size: 8.5px;
        line-height: 1.34;
        gap: 4px;
      }}
      .eval-action-item code {{
        font-size: 8px;
      }}
      .eval-check {{
        width: 13px;
        height: 13px;
        min-width: 13px;
        font-size: 8.5px;
        margin-top: 1px;
      }}
      .eval-baseline-note {{
        margin-top: 5px;
        padding-top: 4px;
        font-size: 8.3px;
      }}
      .formula-note {{
        font-size: 9px;
        padding: 5px 7px;
      }}
      .combo-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
      }}
      .combo-card {{
        padding: 8px;
      }}
      .metric-pill {{
        padding: 3px 5px;
      }}
      .m-k {{
        font-size: 8.5px;
      }}
      .m-v {{
        font-size: 9.5px;
      }}
      .plotly-interactive-wrap {{
        display: none !important;
      }}
      .print-only-note {{
        display: block !important;
      }}
      .a000-drawing-box {{
        padding: 4px;
      }}
      .a000-drawing-box img {{
        max-height: 205mm;
        width: auto;
        max-width: 100%;
        object-fit: contain;
      }}
      .a000-caption {{
        margin-top: 5px;
        padding: 5px 8px;
        font-size: 8.6px;
        line-height: 1.4;
      }}
      .cover-title[contenteditable="true"] {{
        background: transparent !important;
        box-shadow: none !important;
      }}
      .disclaimer-footer {{
        padding: 7px 10px;
        font-size: 8.8px;
      }}
    }}
  </style>
</head>
<body>
  <div class="page-shell">
    <header class="cover-header avoid-break">
      <div class="cover-top">
        <div class="cover-title-block">
          <div class="cover-eyebrow">스마트팜 온실 3D 구조해석 교차 검증 리포트 · PyNiteFEA 3D</div>
          <h1 class="cover-title" id="report-main-title" contenteditable="true" spellcheck="false" title="클릭하여 리포트 제목을 직접 수정할 수 있습니다">{html.escape(report_title_text)}</h1>
          <p class="cover-sub">
            적용 설계기준: KDS 41 12 00 &nbsp;·&nbsp;
            원본 모델: {html.escape(source_label)} &nbsp;·&nbsp;
            해석 단위: kN, m
          </p>
        </div>
        <div class="cover-right-col">
          <div class="cover-meta-box">
            <div>검토 구분: <strong>3D 입체 프레임 교차 검증</strong></div>
            <div>지배 ULS 조합: <strong>{html.escape(governing_uls)}</strong></div>
            <div>문서 생성: {html.escape(generated_at)}</div>
          </div>
          <button type="button" class="print-btn no-print" onclick="window.print()">인쇄 / PDF 저장 (Ctrl+P)</button>
        </div>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">프레임 제원</div>
          <div class="kpi-val">{span_m:.2f}m × {frame_spans}연동 × {n_bays_z}베이</div>
          <div class="kpi-sub">총 폭 {total_width_m:.1f}m · 총 길이 {total_length_m:.1f}m (베이 {bay_m:.2f}m)<br/>측고 {eave_h_m:.2f}m · 지붕고 {roof_h_m:.2f}m</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">지점 및 보강 조건</div>
          <div class="kpi-val">{html.escape(base_support_kr)}</div>
          <div class="kpi-sub">트러스 거더: {html.escape(truss_status_str)}<br/>X-가새(브레이싱): {html.escape(brace_status_str)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">3D 모델 규모 · 연결 부재</div>
          <div class="kpi-val">절점 {n_nodes}개 · 부재 {n_members}개</div>
          <div class="kpi-sub">가새 {n_braces}개 · 트러스 사재 {n_truss_webs}개<br/>{html.escape(str(params.get("arch_tie_beam_spec", "")))} / {html.escape(str(params.get("arch_purlin_spec", "")))}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">하중 · 교차 검증 기준</div>
          <div class="kpi-val">지배 ULS: {html.escape(governing_uls)}</div>
          <div class="kpi-sub">골짜기 적설 ×{valley_snow_factor:.2f} · 지진계수 Cs={seismic_cs:.3f}<br/>오차 경고 기준: &gt; {error_threshold:.1f}%</div>
        </div>
      </div>
    </header>

    <section class="card avoid-break">
      <h2 class="sec-heading">
        <span>1-1. 단계별 구조 보강 효과 비교 (쉬운 요약 · 기준 조합 {html.escape(stage_combo_id)})</span>
        <span class="sec-count-tag">STAGE REINFORCEMENT SUMMARY</span>
      </h2>
      <div class="notice-box">
        ※ 1D와 3D의 큰 차이는 계산 오류가 아니라, 아래 2~4단계의 보강 부재(하현재·트러스·X-가새)가 힘을 나누어 받기 때문에 발생하는 정상적인 저감 효과입니다.
      </div>
      {stage_ref_html}
      {stage_summary_html}
    </section>

    {eval_summary_html}

    {stage_details_html}

    <section class="card">
      <h2 class="sec-heading">
        <span>2. 다중 조합 3D 비교 그리드 ({len(combo_png_items)}개 전체 · 변형 형상 및 지점 반력)</span>
        <span class="sec-count-tag">MULTI-COMBO 3D GRID</span>
      </h2>
      <p class="sec-sub">선택된 모든 하중 조합의 3D 변형 형상, 주요 단면력, 양압(인발) 여부 및 보강 부재 축력을 한눈에 비교합니다.</p>
      {combo_grid_html}
    </section>

    <section class="card avoid-break">
      <h2 class="sec-heading">
        <span>3. 인터랙티브 3D 컬러 컨투어 뷰어</span>
        <span class="sec-count-tag">총 {n_viewer_total}개 · INTERACTIVE 3D</span>
      </h2>
      <p class="sec-sub">아래에서 보강 단계별 구조 모델({n_viewer_models}개) × 하중 조합({n_viewer_combos}개) × 표시 모드({n_viewer_modes}개) = 총 {n_viewer_total}개 조합의 3D 거동을 자유롭게 확인할 수 있습니다.</p>
      <div class="notice-box">
        ※ HTML 파일에서는 마우스 회전·확대가 가능하며, PDF 인쇄 시에는 위 2번의 정적 3D 비교 이미지가 인쇄됩니다.
      </div>
      <div class="viewer-toolbar no-print">
        <div class="viewer-ctrl">
          <label for="viewer-model-select">구조 모델 선택 (보강 단계) <span class="ctrl-count">{n_viewer_models}개</span></label>
          <select id="viewer-model-select"></select>
        </div>
        <div class="viewer-ctrl">
          <label for="viewer-combo-select">하중 조합 선택 (LC1~LC6z) <span class="ctrl-count">{n_viewer_combos}개</span></label>
          <select id="viewer-combo-select"></select>
        </div>
        <div class="viewer-ctrl">
          <label for="viewer-mode-select">3D 표시 모드 <span class="ctrl-count">{n_viewer_modes}개</span></label>
          <select id="viewer-mode-select">
            <option value="displacement">변위 컨투어 (Displacement)</option>
            <option value="moment">부재력 컨투어 · 휨모멘트 |M|</option>
            <option value="axial">부재력 컨투어 · 축력 N</option>
            <option value="reactions">반력 벡터 (Support Reactions)</option>
          </select>
        </div>
      </div>
      <div id="viewer-metrics-bar" class="viewer-metrics-bar no-print"></div>
      <div class="plotly-interactive-wrap">
        <div id="viewer-status-msg" class="muted-note" style="display:none;padding:12px;"></div>
        <div id="report-plotly-canvas" style="width:100%;height:610px;"></div>
      </div>
      <div class="print-only-note">
        [PDF 인쇄 안내] 인터랙티브 3D 컬러 컨투어 뷰어는 웹 브라우저에서 HTML 파일을 열면 구조 모델·하중 조합·표시 모드를 자유롭게 선택해 마우스 회전·확대·호버 확인이 가능합니다. 인쇄본에서는 위 2번 섹션의 정적 3D 비교 이미지를 확인해 주세요.
      </div>
    </section>

    {a000_section_html}

    <footer class="disclaimer-footer avoid-break">
      <strong>[해석 엔진 및 건축 인허가 안내]</strong><br/>
      {html.escape(ENGINE_NOTE)}
    </footer>
  </div>
  <script type="application/json" id="report-3d-data">{viewer_payload_json}</script>
  <script>
    (function() {{
      var titleEl = document.getElementById("report-main-title");
      if (!titleEl) return;
      titleEl.addEventListener("keydown", function(ev) {{
        if (ev.key === "Enter") {{
          ev.preventDefault();
          titleEl.blur();
        }}
      }});
      titleEl.addEventListener("input", function() {{
        var t = (titleEl.textContent || "").trim();
        document.title = (t || "3D 구조해석 교차 검증 리포트") + " — 3D 구조해석 교차 검증 리포트";
      }});
    }})();
  </script>
  <script>{viewer_script_js}</script>
</body>
</html>
"""
    return doc_html.encode("utf-8")


def _extract_section_spec_str(
    sections_obj: dict[str, Any],
    keys: tuple[str, ...],
    default_spec: str,
) -> str:
    """sections 딕셔너리에서 규격 문자열(예: 'RHS 125x75x3.2t', 'C-75x45x3.2t')을 추출합니다."""
    if not isinstance(sections_obj, dict):
        return default_spec
    for k in keys:
        val = sections_obj.get(k)
        if isinstance(val, dict):
            for sub_k in ("spec", "name", "profile", "label"):
                sv = val.get(sub_k)
                if sv is not None and str(sv).strip():
                    return str(sv).strip()
        elif isinstance(val, str) and val.strip():
            return val.strip()
    return default_spec


def build_freecad_script_bytes(
    data: dict[str, Any],
    params: dict[str, Any],
    pynite_3d_meta: dict[str, Any],
) -> bytes:
    """
    현재 3D 온실 모델 설정(스팬·측고·지붕고·n_bays_z·단면 규격·절점·부재)을 반영한
    독립 실행형 FreeCAD 3D CAD/BIM 생성 스크립트(generate_freecad_model.py)를 동적으로 생성합니다.
    """
    sections_obj = data.get("sections") if isinstance(data.get("sections"), dict) else {}

    col_spec = _extract_section_spec_str(
        sections_obj, ("column", "col", "main_column"), "RHS 125x75x3.2t"
    )
    raf_spec = _extract_section_spec_str(
        sections_obj, ("rafter_truss_eq", "rafter", "roof_rafter"), "C-75x45x3.2t"
    )
    chord_spec = _extract_section_spec_str(
        sections_obj, ("truss_chord", "eave_chord", "chord", "rafter_truss_eq"), "RHS 60x40x2.3t"
    )
    web_spec = str(params.get("arch_truss_web_spec") or DEFAULT_TRUSS_WEB_SPEC).strip()
    tie_beam_spec = str(params.get("arch_tie_beam_spec") or DEFAULT_TIE_BEAM_SPEC).strip()
    purlin_spec = str(params.get("arch_purlin_spec") or DEFAULT_PURLIN_SPEC).strip()
    side_girt_spec = str(params.get("arch_side_girt_spec") or DEFAULT_SIDE_GIRT_SPEC).strip()

    bracing_area_cm2 = float(pynite_3d_meta.get("bracing_area_cm2", 2.0))
    eq_rod_d_mm = max(8.0, round(2.0 * math.sqrt((max(bracing_area_cm2, 0.25) * 100.0) / math.pi), 1))
    brace_spec = _extract_section_spec_str(
        sections_obj, ("brace", "bracing", "x_brace"), f"ROD D{eq_rod_d_mm:.1f}"
    )

    embedded_payload = {
        "schema": "greenhouse_freecad_model_v1",
        "geometry": {
            "span_m": float(params["span_m"]),
            "frame_spans": int(params["frame_spans"]),
            "eave_h_m": float(params["eave_h_m"]),
            "roof_h_m": float(params["roof_h_m"]),
            "truss_height_m": float(pynite_3d_meta.get("truss_height_m", params.get("truss_height_m", 0.0))),
            "section_bay_m": float(params["section_bay_m"]),
            "n_bays_z": int(pynite_3d_meta.get("n_bays_z", 3)),
            "base_support": str(params.get("base_support", "fixed")),
        },
        "options": {
            "include_eave_chord": bool(pynite_3d_meta.get("include_eave_chord", True)),
            "build_truss_girder": bool(pynite_3d_meta.get("build_truss_girder", True)),
            "truss_girder_active": bool(pynite_3d_meta.get("truss_girder_active", True)),
            "truss_pattern": str(pynite_3d_meta.get("truss_pattern", "warren")),
            "truss_panels": int(pynite_3d_meta.get("truss_panels", 6)),
            "bracing_enabled": bool(pynite_3d_meta.get("bracing_enabled", True)),
            "bracing_area_cm2": bracing_area_cm2,
        },
        "sections": {
            "column": {"spec": col_spec, "A_m2": float(params["col_A_m2"]), "I_m4": float(params["col_I_m4"])},
            "rafter_truss_eq": {"spec": raf_spec, "A_m2": float(params["raf_A_m2"]), "I_m4": float(params["raf_I_m4"])},
            "truss_chord": {"spec": chord_spec},
            "truss_web": {"spec": web_spec, "A_m2": float(params["truss_web_A_m2"])},
            "tie_beam": {
                "spec": tie_beam_spec,
                "A_m2": float(params.get("tie_beam_A_m2", 5.3084e-4)),
                "I_m4": float(params.get("tie_beam_I_m4", 29.43e-8)),
            },
            "purlin": {
                "spec": purlin_spec,
                "A_m2": float(params.get("purlin_A_m2", 4.3884e-4)),
                "I_m4": float(params.get("purlin_I_m4", 16.65e-8)),
            },
            "side_girt": {
                "spec": side_girt_spec,
                "A_m2": float(params.get("side_girt_A_m2", 3.9284e-4)),
                "I_m4": float(params.get("side_girt_I_m4", 18.01e-8)),
            },
            "brace": {"spec": brace_spec, "A_cm2": bracing_area_cm2},
        },
        "nodes": data.get("nodes", []) if isinstance(data.get("nodes"), list) else [],
        "elements": data.get("elements", []) if isinstance(data.get("elements"), list) else [],
    }
    embedded_json_str = json.dumps(embedded_payload, ensure_ascii=False, indent=2)
    # raw triple-quoted string 안전 이스케이프
    safe_embedded_json = embedded_json_str.replace("'''", "\\'\\'\\'")

    script_template = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
온실 3D 입체 프레임 FreeCAD CAD/BIM 자동 생성 스크립트 (generate_freecad_model.py)
================================================================================
- 같은 폴더에 `struct_model.json`이 있으면 자동으로 불러와 병합하고,
  없으면 아래 `EMBEDDED_MODEL`(현재 앱 설정값)을 사용해 즉시 3D 솔리드를 생성합니다.
- 각 부재 규격 문자열(예: RHS 125x75x3.2t, C-75x45x3.2t, SHS 25x25x2.3t)을 파싱해
  실제 단면 폭·높이·두께가 반영된 3D 중공 사각관/원형강관 솔리드를 생성합니다.
- 기둥, 래프터, 단변(X) 처마 트러스 거더(상·하현재+사재), 장변(Z) 타이/퍼린 및 X-브레이싱을
  `n_bays_z`만큼 Z축 방향으로 반복 배치합니다.
- 완성된 3D 골조를 `greenhouse_frame.step` 및 `greenhouse_frame.dxf`로 자동 내보냅니다.

실행 방법 (PC FreeCAD 설치 환경):
  freecadcmd generate_freecad_model.py
  freecadcmd generate_freecad_model.py --input struct_model.json --out-dir ./output
  freecadcmd generate_freecad_model.py --export-ifc
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any

# ---------------------------------------------------------------------------
# 1. 현재 웹 앱에서 내보낸 기본 3D 온실 모델 파라미터 (독립 실행용 내장 데이터)
# ---------------------------------------------------------------------------
EMBEDDED_MODEL: dict[str, Any] = json.loads(r\'\'\'__EMBEDDED_JSON__\'\'\')


# ---------------------------------------------------------------------------
# 2. struct_model.json 외부 파일 로드 및 병합
# ---------------------------------------------------------------------------
def _extract_spec_from_obj(sections: dict[str, Any], keys: tuple[str, ...], fallback: str) -> str:
    if not isinstance(sections, dict):
        return fallback
    for k in keys:
        v = sections.get(k)
        if isinstance(v, dict):
            for sk in ("spec", "name", "profile", "label"):
                sv = v.get(sk)
                if sv is not None and str(sv).strip():
                    return str(sv).strip()
        elif isinstance(v, str) and v.strip():
            return v.strip()
    return fallback


def load_model_config(json_path: str | None = None) -> dict[str, Any]:
    """같은 폴더의 struct_model.json(또는 지정 경로)을 읽어 내장 파라미터에 병합합니다."""
    cfg = json.loads(json.dumps(EMBEDDED_MODEL))
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    candidate = json_path or os.path.join(script_dir, "struct_model.json")

    if candidate and os.path.isfile(candidate):
        print(f"[INFO] 외부 모델 파일 로드: {candidate}")
        with open(candidate, "r", encoding="utf-8") as fp:
            ext = json.load(fp)
        if isinstance(ext, dict):
            ext_geom = ext.get("geometry") if isinstance(ext.get("geometry"), dict) else {}
            for k in (
                "span_m",
                "frame_spans",
                "eave_h_m",
                "roof_h_m",
                "truss_height_m",
                "section_bay_m",
                "n_bays_z",
                "base_support",
            ):
                if ext_geom.get(k) is not None:
                    cfg["geometry"][k] = ext_geom[k]
                elif ext.get(k) is not None:
                    cfg["geometry"][k] = ext[k]

            ext_opt = ext.get("options") if isinstance(ext.get("options"), dict) else {}
            for k in (
                "include_eave_chord",
                "build_truss_girder",
                "truss_girder_active",
                "truss_pattern",
                "truss_panels",
                "bracing_enabled",
                "bracing_area_cm2",
            ):
                if ext_opt.get(k) is not None:
                    cfg["options"][k] = ext_opt[k]
                elif ext.get(k) is not None:
                    cfg["options"][k] = ext[k]

            ext_sec = ext.get("sections") if isinstance(ext.get("sections"), dict) else {}
            if ext_sec:
                cfg["sections"]["column"]["spec"] = _extract_spec_from_obj(
                    ext_sec, ("column", "col"), cfg["sections"]["column"]["spec"]
                )
                cfg["sections"]["rafter_truss_eq"]["spec"] = _extract_spec_from_obj(
                    ext_sec, ("rafter_truss_eq", "rafter"), cfg["sections"]["rafter_truss_eq"]["spec"]
                )
                cfg["sections"]["truss_chord"]["spec"] = _extract_spec_from_obj(
                    ext_sec, ("truss_chord", "chord", "rafter_truss_eq"), cfg["sections"]["truss_chord"]["spec"]
                )
                cfg["sections"]["truss_web"]["spec"] = _extract_spec_from_obj(
                    ext_sec, ("arch_truss_web_spec", "truss_web"), cfg["sections"]["truss_web"]["spec"]
                )
                cfg["sections"]["tie_beam"]["spec"] = _extract_spec_from_obj(
                    ext_sec, ("arch_tie_beam_spec", "tie_beam"), cfg["sections"]["tie_beam"]["spec"]
                )
                cfg["sections"]["purlin"]["spec"] = _extract_spec_from_obj(
                    ext_sec, ("arch_purlin_spec", "purlin", "gutter", "eave_tie"), cfg["sections"]["purlin"]["spec"]
                )
                cfg["sections"]["side_girt"]["spec"] = _extract_spec_from_obj(
                    ext_sec, ("arch_side_girt_spec", "side_girt", "girt"), cfg["sections"]["side_girt"]["spec"]
                )
                cfg["sections"]["brace"]["spec"] = _extract_spec_from_obj(
                    ext_sec, ("brace", "bracing"), cfg["sections"]["brace"]["spec"]
                )
            for top_key, sec_key in (
                ("arch_truss_web_spec", "truss_web"),
                ("arch_tie_beam_spec", "tie_beam"),
                ("arch_purlin_spec", "purlin"),
                ("arch_side_girt_spec", "side_girt"),
            ):
                if ext.get(top_key):
                    cfg["sections"][sec_key]["spec"] = str(ext[top_key]).strip()
                elif ext_geom.get(top_key):
                    cfg["sections"][sec_key]["spec"] = str(ext_geom[top_key]).strip()

            if isinstance(ext.get("nodes"), list) and ext["nodes"]:
                cfg["nodes"] = ext["nodes"]
            if isinstance(ext.get("elements"), list) and ext["elements"]:
                cfg["elements"] = ext["elements"]
    else:
        print("[INFO] struct_model.json 미발견 -> 스크립트 내장 파라미터(EMBEDDED_MODEL) 사용")

    return cfg


# ---------------------------------------------------------------------------
# 3. 단면 규격 문자열 파서 (RHS / SHS / C-형강 / CHS / ROD)
# ---------------------------------------------------------------------------
def parse_section_spec(
    spec_raw: Any,
    default_h: float = 75.0,
    default_b: float = 45.0,
    default_t: float = 2.3,
) -> dict[str, Any]:
    """
    규격 문자열(예: 'RHS 125x75x3.2t', 'C-75x45x3.2t', 'SHS 25x25x2.3t', 'CHS 48.6x2.3t', 'ROD D16')을
    파싱해 실제 단면 치수(mm)를 반환합니다.
    """
    if isinstance(spec_raw, dict):
        spec_str = str(spec_raw.get("spec") or spec_raw.get("name") or "").strip()
    else:
        spec_str = str(spec_raw or "").strip()

    upper = spec_str.upper()
    # AL-Profile 등 알루미늄 프로파일 지정 시 등가 단면(SHS 50x50x2.3t) fallback 적용
    if any(tok in upper for tok in ("AL-PROFILE", "AL_PROFILE", "AL PROFILE")):
        return {
            "shape": "rect",
            "h_mm": 50.0,
            "b_mm": 50.0,
            "t_mm": 2.3,
            "spec": spec_str,
        }

    nums = [float(x) for x in re.findall(r"\\d+(?:\\.\\d+)?", spec_str)]

    # 원형 강봉 / 강관 (ROD, D16, CHS, PIPE)
    if any(tok in upper for tok in ("ROD", "BAR", "ROUND")) or re.match(r"^D\\d", upper):
        d_mm = nums[0] if nums else 16.0
        return {"shape": "circle", "d_mm": max(d_mm, 6.0), "t_mm": 0.0, "spec": spec_str or f"ROD D{d_mm:.1f}"}

    if any(tok in upper for tok in ("CHS", "PIPE", "Ø")):
        if len(nums) >= 2:
            d_mm, t_mm = nums[0], nums[1]
        elif len(nums) == 1:
            d_mm, t_mm = nums[0], default_t
        else:
            d_mm, t_mm = 31.8, 2.0
        return {"shape": "circle", "d_mm": max(d_mm, 10.0), "t_mm": max(t_mm, 0.0), "spec": spec_str}

    # 사각관 / 각파이프 / C-형강 (실제 폭·높이·두께를 가진 3D 사각관 솔리드)
    if len(nums) >= 4 and upper.startswith(("C-", "C ", "LC", "H-", "H ")):
        # 예: C-100x50x20x3.2t (높이 x 폭 x 립 x 두께) 또는 H-150x75x5x7
        h_mm, b_mm, t_mm = nums[0], nums[1], nums[-1]
    elif len(nums) >= 3:
        # 예: RHS 125x75x3.2t, C-75x45x3.2t, SHS 25x25x2.3t
        h_mm, b_mm, t_mm = nums[0], nums[1], nums[2]
    elif len(nums) == 2:
        if any(tok in upper for tok in ("SHS", "SQ", "□")):
            h_mm, b_mm, t_mm = nums[0], nums[0], nums[1]
        else:
            h_mm, b_mm, t_mm = nums[0], nums[1], default_t
    elif len(nums) == 1:
        h_mm, b_mm, t_mm = nums[0], nums[0], default_t
    else:
        h_mm, b_mm, t_mm = default_h, default_b, default_t

    h_mm = max(h_mm, 10.0)
    b_mm = max(b_mm, 10.0)
    t_mm = max(min(t_mm, min(h_mm, b_mm) * 0.45), 0.5)
    return {
        "shape": "rect",
        "h_mm": h_mm,
        "b_mm": b_mm,
        "t_mm": t_mm,
        "spec": spec_str or f"RHS {h_mm:g}x{b_mm:g}x{t_mm:g}t",
    }


# ---------------------------------------------------------------------------
# 4. 3D 온실 골조 부재 리스트 생성 (X=단변 스팬, Y=높이, Z=장변 베이 n_bays_z)
# ---------------------------------------------------------------------------
def build_3d_member_list(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """
    기둥, 래프터, 처마 트러스 거더(상·하현재+사재), 장변 타이/퍼린, 장변 X-브레이싱을
    n_bays_z만큼 Z축 방향으로 반복 배치한 3D 부재 좌표(m) 리스트를 생성합니다.
    """
    geom = cfg["geometry"]
    opt = cfg["options"]
    sec = cfg["sections"]

    span_w = float(geom["span_m"])
    n_spans = max(1, int(geom["frame_spans"]))
    eave_h = float(geom["eave_h_m"])
    roof_h = float(geom["roof_h_m"])
    bay_s = float(geom["section_bay_m"])
    n_bays_z = max(1, int(geom.get("n_bays_z", 3)))
    n_frames_z = n_bays_z + 1

    include_eave_chord = bool(opt.get("include_eave_chord", True))
    build_truss_girder = bool(opt.get("build_truss_girder", True))
    truss_h = float(geom.get("truss_height_m", 0.0) or 0.0)
    eff_truss_h = truss_h if truss_h > 1e-6 else (0.50 if (include_eave_chord and build_truss_girder) else 0.0)
    truss_active = bool(include_eave_chord and build_truss_girder and eff_truss_h > 1e-6)
    truss_pattern = str(opt.get("truss_pattern", "warren")).lower()
    truss_panels = max(4, int(opt.get("truss_panels", 6)))
    bracing_enabled = bool(opt.get("bracing_enabled", True))

    col_spec = sec["column"]["spec"]
    raf_spec = sec["rafter_truss_eq"]["spec"]
    chord_spec = sec["truss_chord"]["spec"]
    web_spec = sec["truss_web"]["spec"]
    tie_beam_spec = sec.get("tie_beam", {}).get("spec", "SHS 60x60x2.3t")
    purlin_spec = sec.get("purlin", {}).get("spec", "SHS 50x50x2.3t")
    side_girt_spec = sec.get("side_girt", {}).get("spec", "RHS 60x30x2.3t")
    brace_spec = sec["brace"]["spec"]

    y_truss_bot = eave_h - eff_truss_h
    y_girt = (y_truss_bot * 0.5) if truss_active else (eave_h * 0.5)
    members: list[dict[str, Any]] = []

    def _add(name: str, category: str, p1: tuple[float, float, float], p2: tuple[float, float, float], spec: str) -> None:
        members.append({"name": name, "category": category, "p1_m": p1, "p2_m": p2, "spec": spec})

    # 2D JSON nodes/elements가 주어지면 기둥·래프터 좌표 기준으로 우선 활용
    raw_nodes = cfg.get("nodes") if isinstance(cfg.get("nodes"), list) else []
    raw_elems = cfg.get("elements") if isinstance(cfg.get("elements"), list) else []
    node_2d_map: dict[Any, tuple[float, float]] = {}
    for nd in raw_nodes:
        if isinstance(nd, dict) and "id" in nd and "x_m" in nd and "y_m" in nd:
            node_2d_map[nd["id"]] = (float(nd["x_m"]), float(nd["y_m"]))

    has_valid_2d = bool(node_2d_map and raw_elems)

    # A) 횡방향 주골조 (Z축 방향으로 n_bays_z + 1개 프레임 반복 배치)
    for z_idx in range(n_frames_z):
        z_m = z_idx * bay_s

        if has_valid_2d:
            for e_idx, el in enumerate(raw_elems):
                if el.get("i") not in node_2d_map or el.get("j") not in node_2d_map:
                    continue
                x1, y1 = node_2d_map[el["i"]]
                x2, y2 = node_2d_map[el["j"]]
                role = str(el.get("role", "")).lower()
                if role.startswith("col"):
                    _add(f"COL_{e_idx}_{z_idx}", "Columns", (x1, y1, z_m), (x2, y2, z_m), col_spec)
                elif role.startswith("rafter"):
                    _add(f"RAF_{e_idx}_{z_idx}", "Rafters", (x1, y1, z_m), (x2, y2, z_m), raf_spec)
                else:
                    _add(f"MEM_{e_idx}_{z_idx}", "Rafters", (x1, y1, z_m), (x2, y2, z_m), raf_spec)
        else:
            for s_idx in range(n_spans + 1):
                x_m = s_idx * span_w
                _add(f"COL_{s_idx}_{z_idx}", "Columns", (x_m, 0.0, z_m), (x_m, eave_h, z_m), col_spec)
            for s_idx in range(n_spans):
                x0 = s_idx * span_w
                xr = x0 + span_w / 2.0
                x1 = (s_idx + 1) * span_w
                _add(f"RAF_L_{s_idx}_{z_idx}", "Rafters", (x0, eave_h, z_m), (xr, eave_h + roof_h, z_m), raf_spec)
                _add(f"RAF_R_{s_idx}_{z_idx}", "Rafters", (xr, eave_h + roof_h, z_m), (x1, eave_h, z_m), raf_spec)

        # 단변(X) 처마 트러스 거더 (상현재 + 하현재 + 대각/수직 사재)
        for s_idx in range(n_spans):
            x0 = s_idx * span_w
            x1 = (s_idx + 1) * span_w
            if truss_active:
                dx_p = span_w / truss_panels
                # 연속 상현재 & 하현재
                _add(f"TC_TOP_{s_idx}_{z_idx}", "Truss_Chords", (x0, eave_h, z_m), (x1, eave_h, z_m), chord_spec)
                _add(f"TC_BOT_{s_idx}_{z_idx}", "Truss_Chords", (x0, y_truss_bot, z_m), (x1, y_truss_bot, z_m), chord_spec)

                top_pts = [(x0 + k * dx_p, eave_h, z_m) for k in range(truss_panels + 1)]
                if truss_pattern == "pratt":
                    bot_pts = [(x0 + k * dx_p, y_truss_bot, z_m) for k in range(truss_panels + 1)]
                    for k in range(1, truss_panels):
                        _add(f"TW_V_{s_idx}_{k}_{z_idx}", "Truss_Webs", bot_pts[k], top_pts[k], web_spec)
                    for k in range(truss_panels):
                        if k < truss_panels / 2.0:
                            _add(f"TW_D_{s_idx}_{k}_{z_idx}", "Truss_Webs", top_pts[k], bot_pts[k + 1], web_spec)
                        else:
                            _add(f"TW_D_{s_idx}_{k}_{z_idx}", "Truss_Webs", bot_pts[k], top_pts[k + 1], web_spec)
                else:
                    # Warren 래티스 패턴
                    for k in range(truss_panels):
                        mid_b = (x0 + (k + 0.5) * dx_p, y_truss_bot, z_m)
                        _add(f"TW_DL_{s_idx}_{k}_{z_idx}", "Truss_Webs", top_pts[k], mid_b, web_spec)
                        _add(f"TW_DR_{s_idx}_{k}_{z_idx}", "Truss_Webs", mid_b, top_pts[k + 1], web_spec)
            elif include_eave_chord and eff_truss_h > 1e-6:
                _add(f"CHORD_{s_idx}_{z_idx}", "Truss_Chords", (x0, eave_h, z_m), (x1, eave_h, z_m), chord_spec)

    # B) 장변(Z) 연결 부재 3종: 처마 타이/마루 중도리(Purlins), 하현재 연결보(Tie_Beams), 측벽 가로바(Side_Girts)
    for b_idx in range(n_bays_z):
        z0 = b_idx * bay_s
        z1 = (b_idx + 1) * bay_s
        # 1) 처마 타이(거터) 및 마루 중도리 (Purlins)
        for s_idx in range(n_spans + 1):
            x_m = s_idx * span_w
            _add(f"TIE_E_{s_idx}_{b_idx}", "Purlins", (x_m, eave_h, z0), (x_m, eave_h, z1), purlin_spec)
        for s_idx in range(n_spans):
            xr = s_idx * span_w + span_w / 2.0
            _add(f"PUR_R_{s_idx}_{b_idx}", "Purlins", (xr, eave_h + roof_h, z0), (xr, eave_h + roof_h, z1), purlin_spec)
        # 2) 하현재 연결보 (Tie_Beams, 트러스 거더 활성 시)
        if truss_active:
            for s_idx in range(n_spans + 1):
                x_m = s_idx * span_w
                _add(f"TIE_TB_{s_idx}_{b_idx}", "Tie_Beams", (x_m, y_truss_bot, z0), (x_m, y_truss_bot, z1), tie_beam_spec)
        # 3) 외주부 측벽 가로바 (Side_Girts, 외주 기둥 중간 높이)
        for s_idx in (0, n_spans):
            x_m = s_idx * span_w
            _add(f"GIRT_{s_idx}_{b_idx}", "Side_Girts", (x_m, y_girt, z0), (x_m, y_girt, z1), side_girt_spec)

    # C) 장변(Z) 양 끝단 베이 측벽 & 지붕 X-브레이싱
    if bracing_enabled and n_bays_z >= 1:
        end_bays = [0] if n_bays_z == 1 else [0, n_bays_z - 1]
        y_wall_top = y_truss_bot if truss_active else eave_h
        for b_idx in end_bays:
            z0 = b_idx * bay_s
            z1 = (b_idx + 1) * bay_s
            # 좌/우 측벽 X-가새
            for side_lbl, s_idx in (("L", 0), ("R", n_spans)):
                x_m = s_idx * span_w
                _add(f"BR_W{side_lbl}_A_{b_idx}", "X_Bracing", (x_m, 0.0, z0), (x_m, y_wall_top, z1), brace_spec)
                _add(f"BR_W{side_lbl}_B_{b_idx}", "X_Bracing", (x_m, y_wall_top, z0), (x_m, 0.0, z1), brace_spec)
            # 지붕 좌/우 경사면 X-가새
            for s_idx in range(n_spans):
                x0 = s_idx * span_w
                xr = x0 + span_w / 2.0
                x1 = (s_idx + 1) * span_w
                _add(f"BR_RL_A_{s_idx}_{b_idx}", "X_Bracing", (x0, eave_h, z0), (xr, eave_h + roof_h, z1), brace_spec)
                _add(f"BR_RL_B_{s_idx}_{b_idx}", "X_Bracing", (xr, eave_h + roof_h, z0), (x0, eave_h, z1), brace_spec)
                _add(f"BR_RR_A_{s_idx}_{b_idx}", "X_Bracing", (xr, eave_h + roof_h, z0), (x1, eave_h, z1), brace_spec)
                _add(f"BR_RR_B_{s_idx}_{b_idx}", "X_Bracing", (x1, eave_h, z0), (xr, eave_h + roof_h, z1), brace_spec)

    return members


# ---------------------------------------------------------------------------
# 5. FreeCAD 3D 중공 사각관 / 원형강봉 솔리드 생성 및 STEP / DXF / (IFC) 내보내기
# ---------------------------------------------------------------------------
CATEGORY_COLORS: dict[str, tuple[float, float, float]] = {
    "Columns": (0.12, 0.25, 0.45),
    "Rafters": (0.18, 0.45, 0.78),
    "Truss_Chords": (0.05, 0.58, 0.53),
    "Truss_Webs": (0.02, 0.71, 0.83),
    "Tie_Beams": (0.30, 0.44, 0.58),
    "Purlins": (0.42, 0.47, 0.55),
    "Side_Girts": (0.52, 0.58, 0.46),
    "X_Bracing": (0.85, 0.35, 0.12),
}


def _to_mm_vec(FreeCAD: Any, pt_m: tuple[float, float, float], z_up: bool = False) -> Any:
    x, y, z = pt_m
    if z_up:
        # BIM/IFC Z-up 좌표계 옵션 (X=스팬, Y=장변 베이, Z=높이)
        return FreeCAD.Vector(x * 1000.0, z * 1000.0, y * 1000.0)
    # 기본 PyNite 좌표계 (X=스팬, Y=높이, Z=장변 베이 n_bays_z 반복)
    return FreeCAD.Vector(x * 1000.0, y * 1000.0, z * 1000.0)


def make_member_solid(FreeCAD: Any, Part: Any, p1: Any, p2: Any, sec_info: dict[str, Any], z_up: bool = False) -> Any:
    """두 3D 절점(mm) 사이에 실제 단면 폭·높이·두께를 가진 3D 솔리드(중공 사각관 또는 원형관/강봉)를 생성합니다."""
    axis = p2.sub(p1)
    length = axis.Length
    if length < 1e-3:
        return None
    u = FreeCAD.Vector(axis.x / length, axis.y / length, axis.z / length)

    if sec_info["shape"] == "circle":
        r_out = sec_info["d_mm"] / 2.0
        t_mm = sec_info.get("t_mm", 0.0)
        outer_cyl = Part.makeCylinder(r_out, length, p1, u)
        if t_mm > 0.2 and (r_out - t_mm) > 1.0:
            inner_cyl = Part.makeCylinder(r_out - t_mm, length, p1, u)
            return outer_cyl.cut(inner_cyl)
        return outer_cyl

    # 중공 사각관 (RHS / SHS / C-형강 등가 단면)
    h_mm = float(sec_info["h_mm"])
    b_mm = float(sec_info["b_mm"])
    t_mm = float(sec_info["t_mm"])

    # 부재 방향에 따른 안정적 로컬 단면 축(v=높이 h 방향, w=폭 b 방향) 계산
    bay_axis = FreeCAD.Vector(0.0, 1.0, 0.0) if z_up else FreeCAD.Vector(0.0, 0.0, 1.0)
    up_axis = FreeCAD.Vector(0.0, 0.0, 1.0) if z_up else FreeCAD.Vector(0.0, 1.0, 0.0)
    span_axis = FreeCAD.Vector(1.0, 0.0, 0.0)

    if abs(u.dot(bay_axis)) < 0.96:
        # 횡방향 프레임 부재(기둥·래프터·트러스): 단면 높이 h를 프레임 평면 내에 정렬
        v = bay_axis.cross(u)
        if v.Length < 1e-6:
            v = up_axis.cross(u)
        if v.Length < 1e-6:
            v = span_axis.cross(u)
        if v.Length < 1e-6:
            v = FreeCAD.Vector(1.0, 0.0, 0.0)
        else:
            v.normalize()
        w = u.cross(v)
        if w.Length < 1e-6:
            w = FreeCAD.Vector(0.0, 1.0, 0.0)
        else:
            w.normalize()
    else:
        # 장변 타이빔/퍼린(Z축 방향): 단면 높이 h를 수직 방향으로 정렬
        # (주의: FreeCAD Vector.multiply()는 in-place 변경이므로 새 Vector로 투영 계산)
        dot_up = u.dot(up_axis)
        proj_up = FreeCAD.Vector(u.x * dot_up, u.y * dot_up, u.z * dot_up)
        v = up_axis.sub(proj_up)
        if v.Length < 1e-6:
            v = span_axis.cross(u)
        if v.Length < 1e-6:
            v = FreeCAD.Vector(0.0, 1.0, 0.0)
        else:
            v.normalize()
        w = u.cross(v)
        if w.Length < 1e-6:
            w = FreeCAD.Vector(1.0, 0.0, 0.0)
        else:
            w.normalize()

    def _rect_face(hh: float, bb: float) -> Any:
        dh = FreeCAD.Vector(v.x * (hh / 2.0), v.y * (hh / 2.0), v.z * (hh / 2.0))
        db = FreeCAD.Vector(w.x * (bb / 2.0), w.y * (bb / 2.0), w.z * (bb / 2.0))
        c1 = p1.add(dh).add(db)
        c2 = p1.add(dh).sub(db)
        c3 = p1.sub(dh).sub(db)
        c4 = p1.sub(dh).add(db)
        wire = Part.makePolygon([c1, c2, c3, c4, c1])
        return Part.Face(wire)

    outer_face = _rect_face(h_mm, b_mm)
    inner_h = h_mm - 2.0 * t_mm
    inner_b = b_mm - 2.0 * t_mm
    if inner_h > 1.0 and inner_b > 1.0:
        inner_face = _rect_face(inner_h, inner_b)
        profile_face = outer_face.cut(inner_face)
    else:
        profile_face = outer_face

    return profile_face.extrude(axis)


def generate_freecad_model(
    cfg: dict[str, Any],
    out_dir: str = r"C:\\temp_freecad",
    export_ifc: bool = False,
    z_up: bool = False,
) -> None:
    """FreeCAD 문서에 3D 온실 골조 솔리드를 생성하고 STEP 및 DXF(선택 시 IFC)로 내보냅니다."""
    try:
        import FreeCAD  # type: ignore
        import Part  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "FreeCAD Python 모듈을 찾을 수 없습니다. "
            "PC에 설치된 FreeCAD 명령줄에서 `freecadcmd generate_freecad_model.py`로 실행해 주세요."
        ) from exc

    os.makedirs(out_dir, exist_ok=True)
    doc = FreeCAD.newDocument("Greenhouse_3D_Frame")

    members = build_3d_member_list(cfg)
    groups: dict[str, Any] = {}
    created_objs: list[Any] = []
    created_shapes: list[Any] = []
    centerline_edges: list[Any] = []

    print(
        f"[INFO] 3D 온실 골조 생성 시작: "
        f"{cfg['geometry']['frame_spans']}연동 × {cfg['geometry']['span_m']}m, "
        f"측고 {cfg['geometry']['eave_h_m']}m, 지붕고 {cfg['geometry']['roof_h_m']}m, "
        f"Z축 {cfg['geometry']['n_bays_z']}개 베이 (총 {len(members)}개 부재)"
    )

    for item in members:
        cat = item["category"]
        if cat not in groups:
            groups[cat] = doc.addObject("App::DocumentObjectGroup", cat)

        p1 = _to_mm_vec(FreeCAD, item["p1_m"], z_up=z_up)
        p2 = _to_mm_vec(FreeCAD, item["p2_m"], z_up=z_up)
        sec_info = parse_section_spec(item["spec"])
        solid = make_member_solid(FreeCAD, Part, p1, p2, sec_info, z_up=z_up)
        if solid is None:
            continue

        obj = doc.addObject("Part::Feature", item["name"])
        obj.Label = f"{item['name']} ({sec_info['spec']})"
        obj.Shape = solid
        if getattr(FreeCAD, "GuiUp", False) and hasattr(obj, "ViewObject") and obj.ViewObject is not None:
            obj.ViewObject.ShapeColor = CATEGORY_COLORS.get(cat, (0.35, 0.45, 0.55))

        groups[cat].addObject(obj)
        created_objs.append(obj)
        created_shapes.append(solid)
        centerline_edges.append(Part.makeLine(p1, p2))

    doc.recompute()

    # 1) STEP 파일 내보내기 (greenhouse_frame.step)
    step_path = os.path.join(out_dir, "greenhouse_frame.step")
    try:
        import Import  # type: ignore

        Import.export(created_objs, step_path)
    except Exception:
        compound = Part.makeCompound(created_shapes)
        compound.exportStep(step_path)
    print(f"[OK] STEP 내보내기 완료: {step_path}")

    # 2) DXF 파일 내보내기 (greenhouse_frame.dxf)
    dxf_path = os.path.join(out_dir, "greenhouse_frame.dxf")
    try:
        import importDXF  # type: ignore

        importDXF.export(created_objs, dxf_path)
        print(f"[OK] DXF 내보내기 완료: {dxf_path}")
    except Exception as dxf_err:
        # 헤드리스 환경에서 3D 솔리드 DXF 변환 제한 시 3D 중심선 와이어프레임으로 안전 폴백
        try:
            import importDXF  # type: ignore

            wf_obj = doc.addObject("Part::Feature", "Greenhouse_Wireframe")
            wf_obj.Shape = Part.makeCompound(centerline_edges)
            doc.recompute()
            importDXF.export([wf_obj], dxf_path)
            print(f"[OK] DXF(3D 와이어프레임) 내보내기 완료: {dxf_path}")
        except Exception as wf_err:
            print(f"[WARN] DXF 내보내기 건너뜀: {dxf_err} / {wf_err}")

    # 3) FreeCAD 원본 프로젝트 저장 (greenhouse_frame.FCStd)
    fcstd_path = os.path.join(out_dir, "greenhouse_frame.FCStd")
    try:
        doc.saveAs(fcstd_path)
        print(f"[OK] FreeCAD 프로젝트 저장 완료: {fcstd_path}")
    except Exception as save_err:
        print(f"[WARN] FCStd 저장 건너뜀: {save_err}")

    # 4) BIM IFC 내보내기 (옵션: --export-ifc 지정 시 실행, 또는 아래 주석 해제)
    if export_ifc:
        ifc_path = os.path.join(out_dir, "greenhouse_frame.ifc")
        try:
            import importIFC  # type: ignore

            importIFC.export(created_objs, ifc_path)
            print(f"[OK] IFC 내보내기 완료: {ifc_path}")
        except Exception as ifc_err:
            print(f"[WARN] IFC 내보내기 실패(IfcOpenShell 필요): {ifc_err}")
    # --- [참고] IFC 직접 내보내기 예시 (주석 해제 시 항상 실행) ---
    # import importIFC
    # importIFC.export(created_objs, os.path.join(out_dir, "greenhouse_frame.ifc"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="FreeCAD 온실 3D 골조(사각관 솔리드) 자동 생성 및 STEP/DXF 내보내기"
    )
    parser.add_argument(
        "--input",
        dest="input_json",
        default=None,
        help="외부 struct_model.json 경로 (미지정 시 같은 폴더의 struct_model.json 또는 내장 파라미터 사용)",
    )
    parser.add_argument(
        "--out-dir",
        dest="out_dir",
        default=r"C:\\temp_freecad",
        help=r"greenhouse_frame.step / greenhouse_frame.dxf 저장 폴더 (기본값: C:\\temp_freecad)",
    )
    parser.add_argument(
        "--export-ifc",
        action="store_true",
        help="greenhouse_frame.ifc BIM 파일도 함께 내보내기 (IfcOpenShell 필요)",
    )
    parser.add_argument(
        "--z-up",
        action="store_true",
        help="BIM Z-up 좌표계(X=스팬, Y=베이, Z=높이)로 변환해 내보내기",
    )
    args, _unknown = parser.parse_known_args(argv)
    cfg = load_model_config(args.input_json)
    generate_freecad_model(cfg, out_dir=args.out_dir, export_ifc=args.export_ifc, z_up=args.z_up)


if __name__ == "__main__":
    main(sys.argv[1:])
'''
    final_script = script_template.replace("__EMBEDDED_JSON__", safe_embedded_json)
    return final_script.encode("utf-8")


def _extract_joint_fem_loads(
    result_main: dict[str, Any],
    combo_id: str,
    eff_truss_h_m: float,
) -> dict[str, Any]:
    """
    PyNite 3D 해석 결과에서 기둥-트러스 접합부 국부 FEM 해석용 설계 하중을 추출합니다.
    - 기둥 축력 P_col_kN (max_Ry_kN 기준) 및 전단력 V_col_kN
    - 트러스 상·하현재 최대 축력 (max_top_chord_kN, max_bot_chord_kN) 및 사재 최대 축력
    """
    combo_results = result_main.get("combo_results", {})
    res = combo_results.get(combo_id) or (next(iter(combo_results.values())) if combo_results else {})
    member_meta = result_main.get("member_meta", {})
    axial_map = res.get("member_axial_map", {})

    ry_max = abs(float(res.get("ry_max_kn", 0.0)))
    rx_max = abs(float(res.get("rx_max_kn", 0.0)))
    v_max = abs(float(res.get("v_max_kn", 0.0)))
    m_max = abs(float(res.get("m_max_knm", 0.0)))

    col_ax_vals = [
        abs(float(axial_map[m_name]))
        for m_name, meta in member_meta.items()
        if meta.get("category") == "column" and m_name in axial_map
    ]
    top_chord_vals = [
        abs(float(axial_map[m_name]))
        for m_name, meta in member_meta.items()
        if meta.get("role") == "truss_top_chord" and m_name in axial_map
    ]
    bot_chord_vals = [
        abs(float(axial_map[m_name]))
        for m_name, meta in member_meta.items()
        if meta.get("role") == "truss_bottom_chord" and m_name in axial_map
    ]
    any_chord_vals = [
        abs(float(axial_map[m_name]))
        for m_name, meta in member_meta.items()
        if meta.get("category") == "truss_chord" and m_name in axial_map
    ]

    p_col_kn = ry_max if ry_max > 0.01 else (max(col_ax_vals) if col_ax_vals else 25.0)
    v_col_kn = rx_max if rx_max > 0.01 else v_max

    fallback_chord_kn = round(m_max / max(eff_truss_h_m, 0.35), 2) if m_max > 0.01 else 15.0
    max_top_chord_kn = max(top_chord_vals) if top_chord_vals else (max(any_chord_vals) if any_chord_vals else fallback_chord_kn)
    max_bot_chord_kn = max(bot_chord_vals) if bot_chord_vals else (max(any_chord_vals) if any_chord_vals else fallback_chord_kn)
    max_web_kn = abs(float(res.get("truss_web_axial_max_kn", 0.0)))

    return {
        "combo_id": str(combo_id),
        "formula": str(res.get("formula", "")),
        "P_col_kN": round(p_col_kn, 2),
        "V_col_kN": round(v_col_kn, 2),
        "V_max_kN": round(v_max, 2),
        "M_max_kNm": round(m_max, 2),
        "max_top_chord_kN": round(max(max_top_chord_kn, 0.5), 2),
        "max_bot_chord_kN": round(max(max_bot_chord_kn, 0.5), 2),
        "max_web_kN": round(max_web_kn, 2),
    }


def build_truss_joint_fem_script_bytes(
    data: dict[str, Any],
    params: dict[str, Any],
    pynite_3d_meta: dict[str, Any],
    result_main: dict[str, Any],
    combo_id: str,
) -> bytes:
    """
    현재 선택된 지배 조합의 PyNite 3D 하중 및 단면 규격을 자동 연동한
    FreeCAD FEM / CalculiX 기둥-트러스 접합부 국부 응력 해석 스크립트(generate_truss_joint_fem.py)를 생성합니다.
    """
    sections_obj = data.get("sections") if isinstance(data.get("sections"), dict) else {}

    col_spec = _extract_section_spec_str(
        sections_obj, ("column", "col", "main_column"), "RHS 125x75x3.2t"
    )
    raf_spec = _extract_section_spec_str(
        sections_obj, ("rafter_truss_eq", "rafter", "roof_rafter"), "C-75x45x3.2t"
    )
    chord_spec = _extract_section_spec_str(
        sections_obj, ("truss_chord", "eave_chord", "chord", "rafter_truss_eq"), "RHS 60x40x2.3t"
    )
    web_spec = str(params.get("arch_truss_web_spec") or DEFAULT_TRUSS_WEB_SPEC).strip()

    eff_truss_h_m = float(pynite_3d_meta.get("truss_height_m", params.get("truss_height_m", 0.50)) or 0.50)
    if eff_truss_h_m <= 1e-6:
        eff_truss_h_m = 0.50
    truss_panels = max(4, int(pynite_3d_meta.get("truss_panels", 6)))
    span_m = float(params.get("span_m", 8.0))
    panel_dx_mm = round((span_m / truss_panels) * 1000.0, 1)

    joint_loads = _extract_joint_fem_loads(result_main, combo_id, eff_truss_h_m)

    e_mpa = float(params.get("E_mpa", 205000.0))
    fy_mpa = float(params.get("Fy_mpa", 275.0))

    replacements = {
        "__COMBO_ID__": json.dumps(joint_loads["combo_id"], ensure_ascii=False),
        "__COMBO_FORMULA__": json.dumps(joint_loads["formula"], ensure_ascii=False),
        "__P_COL_KN__": f"{joint_loads['P_col_kN']:.2f}",
        "__V_COL_KN__": f"{joint_loads['V_col_kN']:.2f}",
        "__V_MAX_KN__": f"{joint_loads['V_max_kN']:.2f}",
        "__M_MAX_KNM__": f"{joint_loads['M_max_kNm']:.2f}",
        "__MAX_TOP_CHORD_KN__": f"{joint_loads['max_top_chord_kN']:.2f}",
        "__MAX_BOT_CHORD_KN__": f"{joint_loads['max_bot_chord_kN']:.2f}",
        "__MAX_WEB_KN__": f"{joint_loads['max_web_kN']:.2f}",
        "__COL_SPEC__": json.dumps(col_spec, ensure_ascii=False),
        "__RAFTER_SPEC__": json.dumps(raf_spec, ensure_ascii=False),
        "__CHORD_SPEC__": json.dumps(chord_spec, ensure_ascii=False),
        "__WEB_SPEC__": json.dumps(web_spec, ensure_ascii=False),
        "__TRUSS_HEIGHT_MM__": f"{round(eff_truss_h_m * 1000.0, 1):.1f}",
        "__PANEL_DX_MM__": f"{panel_dx_mm:.1f}",
        "__E_MPA__": f"{e_mpa:.1f}",
        "__FY_MPA__": f"{fy_mpa:.1f}",
    }

    script_template = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
기둥-트러스 접합부 국부 응력(FEM) 해석용 FreeCAD + CalculiX 자동 생성 스크립트
(generate_truss_joint_fem.py)
================================================================================
- PyNite 3D 해석 결과(지배 조합의 기둥 축력·전단력, 트러스 상·하현재 최대 축력)와
  단면 규격(기둥, 트러스 현재/래프터, 사재, 트러스 높이)이 상단 파라미터에 자동 연동됩니다.
- 기둥 상단(1,200mm) + 처마 거터 브래킷(옵션) + 엔드플레이트(12t) + 볼트 체결 홀(4~6개)
  + 트러스 상·하현재 단부(1,500mm) + 사재(Web) + 거셋플레이트(Gusset Plate)를
  겹침 없는 단일 해석 솔리드(Fuse + removeSplitter)로 생성합니다.
- SS275 강재 물성, 구속조건(ConstraintFixed), 하중조건(ConstraintForce),
  FEM Analysis 컨테이너, CalculiX 솔버, Gmsh 메쉬 객체를 자동 구성합니다.

실행 방법:
  1) FreeCAD GUI: Macro → Execute Macro (또는 Python Console에서 exec)
  2) FreeCAD CLI: freecadcmd generate_truss_joint_fem.py
     (저장된 truss_joint_fem.FCStd를 FreeCAD에서 열어 FEM 워크벤치 → 메쉬 생성 → CalculiX 실행)
  3) 자동 메쉬/해석 옵션: freecadcmd generate_truss_joint_fem.py --run-mesh --run-fem
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from typing import Any

# ===========================================================================
# 1. PyNite 3D 해석 자동 연동 파라미터 (필요 시 숫자만 수정해 재실행 가능)
# ===========================================================================
GOVERNING_COMBO_ID: str = __COMBO_ID__
GOVERNING_COMBO_FORMULA: str = __COMBO_FORMULA__

# 하중 조건 (PyNite 3D 지배 조합 자동 추출, 단위: kN / kN·m)
P_COL_KN: float = __P_COL_KN__              # 기둥 최대 축력 (max_Ry_kN 기준, 압축 하향)
V_COL_KN: float = __V_COL_KN__              # 기둥/지점 최대 수평 전단력 (max_Rx_kN)
V_MAX_FRAME_KN: float = __V_MAX_KN__        # 프레임 최대 전단력 (참고용)
M_MAX_FRAME_KNM: float = __M_MAX_KNM__      # 프레임 최대 휨모멘트 (참고용)
MAX_TOP_CHORD_KN: float = __MAX_TOP_CHORD_KN__  # 트러스 상현재 단부 최대 축력 (압축)
MAX_BOT_CHORD_KN: float = __MAX_BOT_CHORD_KN__  # 트러스 하현재 단부 최대 축력 (인장)
MAX_WEB_KN: float = __MAX_WEB_KN__              # 트러스 사재 최대 축력 (참고용)
DIAG_FORCE_KN: float = __MAX_WEB_KN__           # 대각선 사재 절단면 축력 (kN, 0.0이면 미적용)

# 단면 규격 및 트러스 기하 (mm)
COL_SPEC: str = __COL_SPEC__
RAFTER_SPEC: str = __RAFTER_SPEC__
CHORD_SPEC: str = __CHORD_SPEC__
WEB_SPEC: str = __WEB_SPEC__
TRUSS_HEIGHT_MM: float = __TRUSS_HEIGHT_MM__
TRUSS_PANEL_DX_MM: float = __PANEL_DX_MM__

# 서브모델 상세 치수 (mm) — 설계 검토 시 자유롭게 수정 가능
COL_LENGTH_MM: float = 1200.0       # 기둥 상단 서브모델 길이
CHORD_LENGTH_MM: float = 1500.0     # 트러스 상·하현재 단부 길이
TOP_CAP_T_MM: float = 10.0          # 기둥 상부 캡플레이트 두께
END_PLATE_T_MM: float = 12.0        # 접합부 엔드플레이트 두께 (예: 12t)
GUSSET_T_MM: float = 8.0            # 거셋플레이트 두께 (예: 8t)
BOLT_COUNT: int = 6                 # 볼트 체결 홀 개수 (4 또는 6)
BOLT_HOLE_DIA_MM: float = 18.0      # M16 볼트용 표준 구멍 직경 (18mm)
INCLUDE_GUTTER_BRACKET: bool = True # 기둥 상단 처마 거터 브래킷 포함 여부
FIX_BOLT_HOLES: bool = True         # 볼트 홀 내면 구속조건(ConstraintFixed) 추가 여부
APPLY_COL_SHEAR: bool = True        # 기둥 수평 전단력(V_COL_KN) 동시 재하 여부
APPLY_DIAG_FORCE: bool = True       # 대각선 사재 절단면 축력(DIAG_FORCE_KN) 재하 여부

# 강재 물성 (SS275 기준)
MATERIAL_NAME: str = "SS275 Structural Steel"
MATERIAL_E_MPA: float = __E_MPA__       # 탄성계수 205,000 MPa
MATERIAL_POISSON: float = 0.30          # 포아송비 0.30
MATERIAL_FY_MPA: float = __FY_MPA__     # 항복강도 275 MPa
ALLOWABLE_STRESS_MPA: float = 120.0     # 참고 허용응력 120 MPa (국부 집중응력 비교 기준)
MATERIAL_DENSITY_KG_M3: float = 7850.0

# 기본 FEM 메쉬 설정 (Gmsh)
MESH_MAX_SIZE_MM: float = 24.0
MESH_MIN_SIZE_MM: float = 4.0
MESH_ELEMENT_ORDER: str = "2nd"         # 2차 사면체 요소(C3D10) 권장

# 기본 작업 디렉터리 (권한 오류 및 CalculiX spooles 임시 파일 오류 방지)
DEFAULT_WORK_DIR: str = r"C:\\temp_freecad"


# ===========================================================================
# 2. 단면 규격 파서 (RHS / SHS / C-형강 / CHS)
# ===========================================================================
def parse_rect_section(
    spec_str: str,
    default_h: float = 100.0,
    default_b: float = 50.0,
    default_t: float = 3.2,
) -> tuple[float, float, float]:
    """규격 문자열(예: 'RHS 125x75x3.2t', 'C-75x45x3.2t', 'SHS 25x25x2.3t') -> (h_mm, b_mm, t_mm)."""
    text = str(spec_str or "").strip()
    upper = text.upper()
    nums = [float(x) for x in re.findall(r"\\d+(?:\\.\\d+)?", text)]

    if len(nums) >= 4 and upper.startswith(("C-", "C ", "LC", "H-", "H ")):
        h_mm, b_mm, t_mm = nums[0], nums[1], nums[-1]
    elif len(nums) >= 3:
        h_mm, b_mm, t_mm = nums[0], nums[1], nums[2]
    elif len(nums) == 2:
        if any(tok in upper for tok in ("SHS", "SQ", "□")):
            h_mm, b_mm, t_mm = nums[0], nums[0], nums[1]
        else:
            h_mm, b_mm, t_mm = nums[0], nums[1], default_t
    elif len(nums) == 1:
        h_mm, b_mm, t_mm = nums[0], nums[0], default_t
    else:
        h_mm, b_mm, t_mm = default_h, default_b, default_t

    h_mm = max(h_mm, 15.0)
    b_mm = max(b_mm, 15.0)
    t_mm = max(min(t_mm, min(h_mm, b_mm) * 0.42), 1.5)
    return h_mm, b_mm, t_mm


# ===========================================================================
# 3. 3D 접합부 서브모델 기하 계산 및 솔리드 생성 (Z-up, mm)
# ===========================================================================
def compute_submodel_layout() -> dict[str, Any]:
    """기둥, 엔드플레이트, 볼트 홀, 상·하현재, 사재, 거셋플레이트 좌표를 일관되게 산출합니다."""
    col_h, col_b, col_t = parse_rect_section(COL_SPEC, 125.0, 75.0, 3.2)
    ch_h, ch_b, ch_t = parse_rect_section(CHORD_SPEC, 60.0, 40.0, 2.3)
    web_h, web_b, web_t = parse_rect_section(WEB_SPEC, 25.0, 25.0, 2.3)

    truss_h = max(float(TRUSS_HEIGHT_MM), ch_h + 180.0)
    col_len = max(float(COL_LENGTH_MM), truss_h + ch_h + 320.0)

    z_top = col_len - max(ch_h * 0.5 + 45.0, 85.0)
    z_bot = z_top - truss_h

    x_col_face = col_h / 2.0
    x_ep_outer = x_col_face + END_PLATE_T_MM
    x_chord_end = x_ep_outer + CHORD_LENGTH_MM

    # 엔드플레이트 치수 (기둥/현재보다 좌우 여유 폭을 두어 볼트 홀을 깔끔히 배치)
    ep_w = max(col_b + 96.0, ch_b + 110.0)
    ep_z_min = max(40.0, z_bot - ch_h / 2.0 - 65.0)
    ep_z_max = min(col_len - 5.0, z_top + ch_h / 2.0 + 65.0)

    # 볼트 홀 중심 좌표 (엔드플레이트 좌우 날개에 대칭 4개 또는 6개 배치)
    bolt_y_off = max(col_b / 2.0, ch_b / 2.0) + max(BOLT_HOLE_DIA_MM * 1.15, 22.0)
    if bolt_y_off + BOLT_HOLE_DIA_MM * 0.85 > ep_w / 2.0:
        ep_w = 2.0 * (bolt_y_off + BOLT_HOLE_DIA_MM * 1.15)

    n_bolts = 4 if int(BOLT_COUNT) <= 4 else 6
    if n_bolts == 4:
        bolt_z_levels = [z_bot, z_top]
    else:
        bolt_z_levels = [z_bot, 0.5 * (z_bot + z_top), z_top]

    bolt_centers = []
    for zb in bolt_z_levels:
        bolt_centers.append((x_col_face, -bolt_y_off, zb))
        bolt_centers.append((x_col_face, +bolt_y_off, zb))

    # 트러스 사재 패널 피치 및 대각선 사재 노드 배치 (기둥 측 거셋플레이트에서 시작)
    z_clear_bot = z_bot + ch_h / 2.0
    z_clear_top = z_top - ch_h / 2.0
    half_panel = min(max(TRUSS_PANEL_DX_MM * 0.5, truss_h * 0.85), CHORD_LENGTH_MM * 0.38)

    diag_segments: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    x_cur = x_ep_outer + 55.0
    z_cur = z_top
    diag_cut_info: dict[str, Any] | None = None

    while x_cur + half_panel <= x_chord_end - 80.0:
        x_nxt = x_cur + half_panel
        z_nxt = z_bot if abs(z_cur - z_top) < 1.0 else z_top
        diag_segments.append(((x_cur, 0.0, z_cur), (x_nxt, 0.0, z_nxt)))
        x_cur, z_cur = x_nxt, z_nxt

    # 서브모델 절단면(X = x_chord_end)을 통과하는 연속 사재 단부 추가 (DiagForce 하중면 제공)
    x_rem = x_chord_end - x_cur
    if x_rem > 120.0:
        x_target = x_cur + half_panel
        z_target = z_bot if abs(z_cur - z_top) < 1.0 else z_top
        t_cut = x_rem / max(half_panel, 1.0)
        z_at_cut = z_cur + t_cut * (z_target - z_cur)
        margin_z = web_h + 25.0
        if (z_clear_bot + margin_z) <= z_at_cut <= (z_clear_top - margin_z):
            diag_segments.append(((x_cur, 0.0, z_cur), (x_target, 0.0, z_target)))
            diag_cut_info = {
                "p_from": (x_cur, 0.0, z_cur),
                "p_to": (x_target, 0.0, z_target),
                "z_at_cut": z_at_cut,
            }

    return {
        "col_h": col_h,
        "col_b": col_b,
        "col_t": col_t,
        "ch_h": ch_h,
        "ch_b": ch_b,
        "ch_t": ch_t,
        "web_h": web_h,
        "web_b": web_b,
        "web_t": web_t,
        "truss_h": truss_h,
        "col_len": col_len,
        "z_top": z_top,
        "z_bot": z_bot,
        "z_clear_bot": z_clear_bot,
        "z_clear_top": z_clear_top,
        "x_col_face": x_col_face,
        "x_ep_outer": x_ep_outer,
        "x_chord_end": x_chord_end,
        "ep_w": ep_w,
        "ep_z_min": ep_z_min,
        "ep_z_max": ep_z_max,
        "bolt_centers": bolt_centers,
        "half_panel": half_panel,
        "diag_segments": diag_segments,
        "diag_cut_info": diag_cut_info,
    }


def _make_hollow_box_x(Part: Any, FreeCAD: Any, x0: float, length: float, cy: float, cz: float, h: float, b: float, t: float) -> Any:
    """X축 방향 중공 사각관 솔리드 생성."""
    outer = Part.makeBox(length, b, h, FreeCAD.Vector(x0, cy - b / 2.0, cz - h / 2.0))
    if h - 2.0 * t > 2.0 and b - 2.0 * t > 2.0:
        inner = Part.makeBox(
            length + 2.0,
            b - 2.0 * t,
            h - 2.0 * t,
            FreeCAD.Vector(x0 - 1.0, cy - (b - 2.0 * t) / 2.0, cz - (h - 2.0 * t) / 2.0),
        )
        return outer.cut(inner)
    return outer


def _make_hollow_box_z(Part: Any, FreeCAD: Any, cx: float, cy: float, z0: float, length: float, h_x: float, b_y: float, t: float) -> Any:
    """Z축 방향 중공 사각관(기둥) 솔리드 생성."""
    outer = Part.makeBox(h_x, b_y, length, FreeCAD.Vector(cx - h_x / 2.0, cy - b_y / 2.0, z0))
    if h_x - 2.0 * t > 2.0 and b_y - 2.0 * t > 2.0:
        inner = Part.makeBox(
            h_x - 2.0 * t,
            b_y - 2.0 * t,
            length + 2.0,
            FreeCAD.Vector(cx - (h_x - 2.0 * t) / 2.0, cy - (b_y - 2.0 * t) / 2.0, z0 - 1.0),
        )
        return outer.cut(inner)
    return outer


def _make_inclined_web_tube(
    Part: Any,
    FreeCAD: Any,
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    h: float,
    b: float,
    t: float,
    clip_box: Any,
) -> Any:
    """
    XZ 평면 내 대각선 트러스 사재(Diagonal Web Bar) 중공 사각관 솔리드를
    Part.makeBox + Placement 회전으로 안정 생성하고, clip_box로 상·하현재 및 절단면에 밀착 트리밍합니다.
    """
    dx = p2[0] - p1[0]
    dz = p2[2] - p1[2]
    length = math.hypot(dx, dz)
    if length < 10.0:
        return None

    # 양단을 충분히 연장한 뒤 3D 솔리드 차집합 -> 회전 배치 -> clip_box 교집합으로 돌출·겹침 방지
    ext = max(h * 2.0, 80.0)
    full_len = length + 2.0 * ext
    mid = FreeCAD.Vector(
        0.5 * (p1[0] + p2[0]),
        0.5 * (p1[1] + p2[1]),
        0.5 * (p1[2] + p2[2]),
    )
    angle_deg = -math.degrees(math.atan2(dz, dx))
    rot = FreeCAD.Rotation(FreeCAD.Vector(0.0, 1.0, 0.0), angle_deg)

    outer = Part.makeBox(full_len, b, h, FreeCAD.Vector(-full_len / 2.0, -b / 2.0, -h / 2.0))
    if h - 2.0 * t > 2.0 and b - 2.0 * t > 2.0:
        inner = Part.makeBox(
            full_len + 4.0,
            b - 2.0 * t,
            h - 2.0 * t,
            FreeCAD.Vector(-(full_len + 4.0) / 2.0, -(b - 2.0 * t) / 2.0, -(h - 2.0 * t) / 2.0),
        )
        tube = outer.cut(inner)
    else:
        tube = outer

    tube.Placement = FreeCAD.Placement(mid, rot)
    return tube.common(clip_box)


def build_joint_solid(FreeCAD: Any, Part: Any, lay: dict[str, Any]) -> Any:
    """겹침 없는 단일 3D 접합부 FEM 솔리드를 생성합니다."""
    overlap = 0.5  # boolean Fuse 시 면 접합 특이성 방지용 미세 겹침 (0.5mm)
    parts: list[Any] = []

    # 1) 기둥 상단 구간 (Z = 0 ~ col_len)
    col_tube = _make_hollow_box_z(
        Part, FreeCAD, 0.0, 0.0, 0.0, lay["col_len"], lay["col_h"], lay["col_b"], lay["col_t"]
    )
    parts.append(col_tube)

    # 2) 기둥 상부 캡플레이트 (축력 P_col 균등 재하면)
    cap_w_x = lay["col_h"] + 16.0
    cap_w_y = lay["col_b"] + 16.0
    top_cap = Part.makeBox(
        cap_w_x,
        cap_w_y,
        TOP_CAP_T_MM + overlap,
        FreeCAD.Vector(-cap_w_x / 2.0, -cap_w_y / 2.0, lay["col_len"] - overlap),
    )
    parts.append(top_cap)

    # 3) 처마 거터 브래킷 (옵션: 기둥 상부 양측 시트 플랜지)
    if INCLUDE_GUTTER_BRACKET:
        br_t = 6.0
        br_h = 55.0
        br_len_y = cap_w_y
        z_cap_top = lay["col_len"] + TOP_CAP_T_MM
        for x_side in (-cap_w_x / 2.0, cap_w_x / 2.0 - br_t):
            flange = Part.makeBox(
                br_t,
                br_len_y,
                br_h + overlap,
                FreeCAD.Vector(x_side, -br_len_y / 2.0, z_cap_top - overlap),
            )
            parts.append(flange)

    # 4) 접합부 엔드플레이트 (기둥 +X 면에 밀착, 두께 END_PLATE_T_MM)
    end_plate = Part.makeBox(
        END_PLATE_T_MM + overlap,
        lay["ep_w"],
        lay["ep_z_max"] - lay["ep_z_min"],
        FreeCAD.Vector(lay["x_col_face"] - overlap, -lay["ep_w"] / 2.0, lay["ep_z_min"]),
    )
    parts.append(end_plate)

    # 5) 트러스 상현재 및 하현재 단부 (X = x_ep_outer ~ x_chord_end)
    top_chord = _make_hollow_box_x(
        Part,
        FreeCAD,
        lay["x_ep_outer"] - overlap,
        CHORD_LENGTH_MM + overlap,
        0.0,
        lay["z_top"],
        lay["ch_h"],
        lay["ch_b"],
        lay["ch_t"],
    )
    bot_chord = _make_hollow_box_x(
        Part,
        FreeCAD,
        lay["x_ep_outer"] - overlap,
        CHORD_LENGTH_MM + overlap,
        0.0,
        lay["z_bot"],
        lay["ch_h"],
        lay["ch_b"],
        lay["ch_t"],
    )
    parts.extend([top_chord, bot_chord])

    # 6) 거셋플레이트 (상·하현재 내측과 엔드플레이트 사이 중앙 Y=0 평면 보강판)
    z_clear_bot = lay["z_bot"] + lay["ch_h"] / 2.0
    z_clear_top = lay["z_top"] - lay["ch_h"] / 2.0
    gusset_len_x = min(260.0, lay["half_panel"] * 0.55)
    gusset_h_z = min(130.0, (z_clear_top - z_clear_bot) * 0.36)

    if gusset_h_z > 20.0:
        # 상부 코너 거셋플레이트
        g_top = Part.makeBox(
            gusset_len_x + overlap,
            GUSSET_T_MM,
            gusset_h_z + overlap,
            FreeCAD.Vector(lay["x_ep_outer"] - overlap, -GUSSET_T_MM / 2.0, z_clear_top - gusset_h_z),
        )
        # 하부 코너 거셋플레이트
        g_bot = Part.makeBox(
            gusset_len_x + overlap,
            GUSSET_T_MM,
            gusset_h_z + overlap,
            FreeCAD.Vector(lay["x_ep_outer"] - overlap, -GUSSET_T_MM / 2.0, z_clear_bot - overlap),
        )
        parts.extend([g_top, g_bot])

    # 7) 대각선 트러스 사재(Diagonal Web Bar) — 기둥 측 거셋플레이트에서 상·하현재 연결 + 절단면 연속 사재
    #    현재 벽두께 절반 이내(embed_z)만 살짝 삽입해 중공 내부 침투 없이 깔끔하게 fuse 일체화
    embed_z = min(1.2, lay["ch_t"] * 0.45)
    clip_box = Part.makeBox(
        CHORD_LENGTH_MM - 0.5,
        max(lay["web_b"], lay["ch_b"]) + 40.0,
        (z_clear_top - z_clear_bot) + 2.0 * embed_z,
        FreeCAD.Vector(
            lay["x_ep_outer"] + 0.5,
            -(max(lay["web_b"], lay["ch_b"]) + 40.0) / 2.0,
            z_clear_bot - embed_z,
        ),
    )

    for p1_w, p2_w in lay["diag_segments"]:
        web_solid = _make_inclined_web_tube(
            Part, FreeCAD, p1_w, p2_w, lay["web_h"], lay["web_b"], lay["web_t"], clip_box
        )
        if web_solid is not None:
            parts.append(web_solid)

    # 8) 단일 FEM 솔리드 병합 (fuse + removeSplitter -> 안정적인 사면체 메쉬)
    try:
        fused = parts[0].fuse(parts[1:])
        try:
            fused = fused.removeSplitter()
        except Exception:
            pass
    except Exception:
        # 예외 시 Compound로 폴백
        fused = Part.makeCompound(parts)

    # 9) 엔드플레이트 볼트 체결 홀 (4~6개) 관통 절삭
    bolt_cyls = []
    bolt_r = BOLT_HOLE_DIA_MM / 2.0
    for bx, by, bz in lay["bolt_centers"]:
        cyl = Part.makeCylinder(
            bolt_r,
            END_PLATE_T_MM + 12.0,
            FreeCAD.Vector(bx - 6.0, by, bz),
            FreeCAD.Vector(1.0, 0.0, 0.0),
        )
        bolt_cyls.append(cyl)

    if bolt_cyls:
        try:
            joint_solid = fused.cut(Part.makeCompound(bolt_cyls))
        except Exception:
            joint_solid = fused
    else:
        joint_solid = fused

    return joint_solid


# ===========================================================================
# 4. 경계조건·하중면 자동 탐색 및 FreeCAD FEM / CalculiX 구성
# ===========================================================================
def _find_planar_faces(
    shape: Any,
    axis: str,
    target_coord: float,
    tol: float = 2.0,
    z_range: tuple[float, float] | None = None,
) -> list[str]:
    """특정 평면 좌표(X 또는 Z) 위에 놓인 Face 이름 리스트(['Face1', ...])를 반환합니다."""
    matched: list[str] = []
    idx_map = {"x": 0, "y": 1, "z": 2}
    ax_i = idx_map[axis.lower()]
    for i, face in enumerate(shape.Faces, start=1):
        try:
            bb = face.BoundBox
            com = face.CenterOfMass
            lo = (bb.XMin, bb.YMin, bb.ZMin)[ax_i]
            hi = (bb.XMax, bb.YMax, bb.ZMax)[ax_i]
            if abs(lo - target_coord) <= tol and abs(hi - target_coord) <= tol:
                if z_range is not None and not (z_range[0] <= com.z <= z_range[1]):
                    continue
                matched.append(f"Face{i}")
        except Exception:
            continue
    return matched


def _find_bolt_hole_faces(shape: Any, bolt_centers: list[tuple[float, float, float]], tol: float = 6.0) -> list[str]:
    """엔드플레이트 볼트 홀 원통 내면(Face)을 자동 탐색합니다."""
    matched: list[str] = []
    for i, face in enumerate(shape.Faces, start=1):
        try:
            surf = getattr(face, "Surface", None)
            surf_type = type(surf).__name__.lower() if surf is not None else ""
            if "cylinder" not in surf_type:
                continue
            com = face.CenterOfMass
            for bx, by, bz in bolt_centers:
                if abs(com.y - by) <= tol and abs(com.z - bz) <= tol and abs(com.x - (bx + END_PLATE_T_MM / 2.0)) <= END_PLATE_T_MM + 4.0:
                    matched.append(f"Face{i}")
                    break
        except Exception:
            continue
    return matched


def _make_dir_edge(doc: Any, Part: Any, FreeCAD: Any, name: str, p1: tuple[float, float, float], p2: tuple[float, float, float]) -> Any:
    """ConstraintForce 방향 지정용 보조 선분 객체를 생성합니다."""
    edge_obj = doc.addObject("Part::Feature", name)
    edge_obj.Shape = Part.makeLine(FreeCAD.Vector(*p1), FreeCAD.Vector(*p2))
    if getattr(FreeCAD, "GuiUp", False) and hasattr(edge_obj, "ViewObject") and edge_obj.ViewObject is not None:
        edge_obj.ViewObject.Visibility = False
    return edge_obj


def _set_force_value(force_obj: Any, force_n: float) -> None:
    """
    FreeCAD 26.3 / 1.0+(App::PropertyForce: 내부 단위 mN=kg·mm/s²) 및
    구버전 0.20/0.21(PropertyFloat: N) 모두에서 정확히 N(뉴턴) 단위로 하중을 설정합니다.
    (PropertyForce에 순수 float을 대입하면 mN으로 해석되어 1,000배 작게 적용되므로
    반드시 'N' 단위가 명시된 문자열을 우선 대입합니다.)
    """
    val_n = float(force_n)
    try:
        force_obj.Force = f"{val_n:.2f} N"
    except Exception:
        force_obj.Force = val_n


def generate_truss_joint_fem(
    out_dir: str = DEFAULT_WORK_DIR,
    run_mesh: bool = False,
    run_fem: bool = False,
) -> None:
    """FreeCAD FEM 해석 문서(truss_joint_fem.FCStd)와 STEP 서브모델을 생성합니다."""
    try:
        import FreeCAD  # type: ignore
        import Part  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "FreeCAD Python 모듈을 찾을 수 없습니다. "
            "PC에 설치된 FreeCAD GUI 또는 `freecadcmd generate_truss_joint_fem.py`로 실행해 주세요."
        ) from exc

    work_dir = out_dir or DEFAULT_WORK_DIR
    os.makedirs(work_dir, exist_ok=True)
    doc = FreeCAD.newDocument("TrussJoint_FEM_Analysis")
    lay = compute_submodel_layout()

    print(
        f"[INFO] 기둥-트러스 접합부 FEM 서브모델 생성 시작 "
        f"(조합 {GOVERNING_COMBO_ID}: P_col={P_COL_KN:.2f} kN, V_col={V_COL_KN:.2f} kN, "
        f"상현재={MAX_TOP_CHORD_KN:.2f} kN, 하현재={MAX_BOT_CHORD_KN:.2f} kN)"
    )
    print(f"[INFO] 작업 디렉터리: {work_dir}")

    # 1) 3D 서브모델 솔리드 생성 및 등록
    joint_solid = build_joint_solid(FreeCAD, Part, lay)
    joint_obj = doc.addObject("Part::Feature", "TrussJoint_FEM_Body")
    joint_obj.Label = f"TrussJoint_FEM_Body ({COL_SPEC} + {CHORD_SPEC})"
    joint_obj.Shape = joint_solid
    if getattr(FreeCAD, "GuiUp", False) and hasattr(joint_obj, "ViewObject") and joint_obj.ViewObject is not None:
        joint_obj.ViewObject.ShapeColor = (0.30, 0.45, 0.62)

    # 참고용 STEP 형상 파일도 함께 저장
    step_path = os.path.join(work_dir, "truss_joint_submodel.step")
    try:
        joint_solid.exportStep(step_path)
        print(f"[OK] 접합부 서브모델 STEP 저장: {step_path}")
    except Exception as step_err:
        print(f"[WARN] STEP 저장 건너뜀: {step_err}")

    # 2) FreeCAD FEM Analysis 컨테이너 + CalculiX 솔버 + SS275 물성 + 경계/하중조건 세팅
    try:
        import ObjectsFem  # type: ignore
    except ImportError as fem_err:
        print(f"[WARN] ObjectsFem 모듈을 불러오지 못했습니다({fem_err}). 형상 문서만 저장합니다.")
        doc.recompute()
        doc.saveAs(os.path.join(work_dir, "truss_joint_fem.FCStd"))
        return

    analysis = ObjectsFem.makeAnalysis(doc, "FEM_Analysis_TrussJoint")

    # CalculiX 솔버 객체 (WorkingDir을 작업 디렉터리로 고정해 spooles 임시 파일 오류 방지)
    try:
        solver = ObjectsFem.makeSolverCalculiX(doc, "SolverCalculiX")
    except Exception:
        solver = ObjectsFem.makeSolverCalculixCcxTools(doc, "SolverCalculiX")
    if hasattr(solver, "AnalysisType"):
        solver.AnalysisType = "static"
    if hasattr(solver, "WorkingDir"):
        solver.WorkingDir = work_dir
    elif hasattr(solver, "WorkingDirectory"):
        solver.WorkingDirectory = work_dir
    analysis.addObject(solver)
    print(f"[OK] CalculiX 솔버 작업 경로 설정: {work_dir}")

    # SS275 강재 물성 (E = 205,000 MPa, nu = 0.30, Fy = 275 MPa, 허용응력 참고 120 MPa)
    mat_obj = ObjectsFem.makeMaterialSolid(doc, "Material_SS275")
    mat_obj.Material = {
        "Name": MATERIAL_NAME,
        "YoungsModulus": f"{MATERIAL_E_MPA:.1f} MPa",
        "PoissonRatio": f"{MATERIAL_POISSON:.2f}",
        "Density": f"{MATERIAL_DENSITY_KG_M3:.1f} kg/m^3",
        "YieldStrength": f"{MATERIAL_FY_MPA:.1f} MPa",
        "AllowableStressNote": f"{ALLOWABLE_STRESS_MPA:.1f} MPa",
    }
    analysis.addObject(mat_obj)

    # 하중 방향 지정용 기준 에지 생성
    dir_neg_z = _make_dir_edge(doc, Part, FreeCAD, "Dir_NegZ_ColComp", (0.0, 0.0, 200.0), (0.0, 0.0, 0.0))
    dir_pos_x = _make_dir_edge(doc, Part, FreeCAD, "Dir_PosX_Tension", (0.0, 0.0, 0.0), (200.0, 0.0, 0.0))
    dir_neg_x = _make_dir_edge(doc, Part, FreeCAD, "Dir_NegX_Compress", (200.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    # 구속조건 1: 기둥 하단 절단면 (Z = 0) 완전 고정
    col_base_faces = _find_planar_faces(joint_solid, "z", 0.0, tol=2.0)
    if col_base_faces:
        fix_base = ObjectsFem.makeConstraintFixed(doc, "ConstraintFixed_ColBase")
        fix_base.References = [(joint_obj, col_base_faces)]
        analysis.addObject(fix_base)
        print(f"[OK] 구속조건(기둥 하단 고정): {col_base_faces}")

    # 구속조건 2: 엔드플레이트 볼트 홀 내면 고정 (옵션: FIX_BOLT_HOLES)
    if FIX_BOLT_HOLES:
        bolt_faces = _find_bolt_hole_faces(joint_solid, lay["bolt_centers"])
        if bolt_faces:
            fix_bolts = ObjectsFem.makeConstraintFixed(doc, "ConstraintFixed_BoltHoles")
            fix_bolts.References = [(joint_obj, bolt_faces)]
            analysis.addObject(fix_bolts)
            print(f"[OK] 구속조건(볼트 홀 {len(bolt_faces)}면 고정): {bolt_faces}")

    # 하중조건 1: 기둥 상단 압축 축력 P_col (kN -> N, -Z 방향)
    z_cap_top = lay["col_len"] + TOP_CAP_T_MM
    col_top_faces = _find_planar_faces(joint_solid, "z", z_cap_top, tol=2.0)
    if col_top_faces and P_COL_KN > 0.01:
        f_col = ObjectsFem.makeConstraintForce(doc, "ConstraintForce_ColAxial")
        f_col.References = [(joint_obj, col_top_faces)]
        _set_force_value(f_col, P_COL_KN * 1000.0)
        f_col.Direction = (dir_neg_z, ["Edge1"])
        f_col.Reversed = False
        analysis.addObject(f_col)
        print(f"[OK] 하중조건(기둥 압축 P_col={P_COL_KN:.2f} kN): {col_top_faces}")

    # 하중조건 1b: 기둥 상단 수평 전단력 V_col (옵션)
    if APPLY_COL_SHEAR and col_top_faces and V_COL_KN > 0.05:
        f_shear = ObjectsFem.makeConstraintForce(doc, "ConstraintForce_ColShear")
        f_shear.References = [(joint_obj, col_top_faces)]
        _set_force_value(f_shear, V_COL_KN * 1000.0)
        f_shear.Direction = (dir_pos_x, ["Edge1"])
        f_shear.Reversed = False
        analysis.addObject(f_shear)
        print(f"[OK] 하중조건(기둥 수평전단 V_col={V_COL_KN:.2f} kN): {col_top_faces}")

    # 하중조건 2: 트러스 상현재 단부 압축력 (-X 방향)
    top_end_faces = _find_planar_faces(
        joint_solid,
        "x",
        lay["x_chord_end"],
        tol=2.0,
        z_range=(lay["z_top"] - lay["ch_h"], lay["z_top"] + lay["ch_h"]),
    )
    if top_end_faces and MAX_TOP_CHORD_KN > 0.01:
        f_top = ObjectsFem.makeConstraintForce(doc, "ConstraintForce_TopChordComp")
        f_top.References = [(joint_obj, top_end_faces)]
        _set_force_value(f_top, MAX_TOP_CHORD_KN * 1000.0)
        f_top.Direction = (dir_neg_x, ["Edge1"])
        f_top.Reversed = False
        analysis.addObject(f_top)
        print(f"[OK] 하중조건(상현재 압축 {MAX_TOP_CHORD_KN:.2f} kN): {top_end_faces}")

    # 하중조건 3: 트러스 하현재 단부 인장력 (+X 방향)
    bot_end_faces = _find_planar_faces(
        joint_solid,
        "x",
        lay["x_chord_end"],
        tol=2.0,
        z_range=(lay["z_bot"] - lay["ch_h"], lay["z_bot"] + lay["ch_h"]),
    )
    if bot_end_faces and MAX_BOT_CHORD_KN > 0.01:
        f_bot = ObjectsFem.makeConstraintForce(doc, "ConstraintForce_BotChordTens")
        f_bot.References = [(joint_obj, bot_end_faces)]
        _set_force_value(f_bot, MAX_BOT_CHORD_KN * 1000.0)
        f_bot.Direction = (dir_pos_x, ["Edge1"])
        f_bot.Reversed = False
        analysis.addObject(f_bot)
        print(f"[OK] 하중조건(하현재 인장 {MAX_BOT_CHORD_KN:.2f} kN): {bot_end_faces}")

    # 하중조건 4: 대각선 트러스 사재 절단면 축력 (선택 사항: APPLY_DIAG_FORCE & DIAG_FORCE_KN > 0)
    diag_cut = lay.get("diag_cut_info")
    if APPLY_DIAG_FORCE and diag_cut is not None and abs(DIAG_FORCE_KN) > 0.01:
        diag_end_faces = _find_planar_faces(
            joint_solid,
            "x",
            lay["x_chord_end"],
            tol=2.0,
            z_range=(lay["z_clear_bot"] + 15.0, lay["z_clear_top"] - 15.0),
        )
        if diag_end_faces:
            p_from = diag_cut["p_from"]
            p_to = diag_cut["p_to"]
            dir_diag = _make_dir_edge(doc, Part, FreeCAD, "Dir_DiagWeb", p_from, p_to)
            f_diag = ObjectsFem.makeConstraintForce(doc, "ConstraintForce_DiagWeb")
            f_diag.References = [(joint_obj, diag_end_faces)]
            _set_force_value(f_diag, abs(DIAG_FORCE_KN) * 1000.0)
            f_diag.Direction = (dir_diag, ["Edge1"])
            f_diag.Reversed = bool(DIAG_FORCE_KN < 0.0)
            analysis.addObject(f_diag)
            print(f"[OK] 하중조건(트러스 사재 축력 DiagForce={DIAG_FORCE_KN:.2f} kN): {diag_end_faces}")

    # 3) Gmsh FEM 메쉬 객체 사전 등록 (GUI에서 더블클릭 후 Apply로 즉시 생성 가능)
    mesh_obj = None
    try:
        mesh_obj = ObjectsFem.makeMeshGmsh(doc, "FEMMeshGmsh")
        if hasattr(mesh_obj, "Part"):
            mesh_obj.Part = joint_obj
        elif hasattr(mesh_obj, "Shape"):
            mesh_obj.Shape = joint_obj
        if hasattr(mesh_obj, "CharacteristicLengthMax"):
            mesh_obj.CharacteristicLengthMax = f"{MESH_MAX_SIZE_MM:.1f} mm"
        if hasattr(mesh_obj, "CharacteristicLengthMin"):
            mesh_obj.CharacteristicLengthMin = f"{MESH_MIN_SIZE_MM:.1f} mm"
        if hasattr(mesh_obj, "ElementOrder"):
            mesh_obj.ElementOrder = MESH_ELEMENT_ORDER
        analysis.addObject(mesh_obj)
        print(f"[OK] Gmsh 메쉬 설정 등록 완료 (Max={MESH_MAX_SIZE_MM}mm, Min={MESH_MIN_SIZE_MM}mm, Order={MESH_ELEMENT_ORDER})")
    except Exception as mesh_init_err:
        print(f"[WARN] Gmsh 메쉬 객체 초기화 건너뜀: {mesh_init_err}")

    doc.recompute()

    # 4) [옵션] 자동 Gmsh 메쉬 생성 (--run-mesh 지정 시 실행, 또는 아래 주석 해제)
    if run_mesh and mesh_obj is not None:
        try:
            from femmesh.gmshtools import GmshTools  # type: ignore

            gmsh_err = GmshTools(mesh_obj).create_mesh()
            print(f"[OK] Gmsh 자동 메쉬 생성 완료: {gmsh_err or 'OK'}")
            doc.recompute()
        except Exception as gmsh_exc:
            print(f"[WARN] Gmsh 자동 메쉬 실행 실패(FreeCAD GUI에서 FEMMeshGmsh 더블클릭 후 생성): {gmsh_exc}")
    # --- [참고] Gmsh 자동 메쉬 직접 실행 코드 ---
    # from femmesh.gmshtools import GmshTools
    # GmshTools(mesh_obj).create_mesh()

    # 5) [옵션] CalculiX 해석 자동 실행 (--run-fem 지정 시 실행, 또는 아래 주석 해제)
    if run_fem:
        try:
            from femtools import ccxtools  # type: ignore

            fea = ccxtools.FemToolsCcx(analysis, solver)
            if hasattr(fea, "working_dir"):
                fea.working_dir = work_dir
            fea.purge_results()
            fea.run()
            print("[OK] CalculiX FEM 해석 완료 — 결과 객체(CCX_Results)에서 von Mises 응력(MPa)을 확인하세요.")
        except Exception as ccx_exc:
            print(f"[WARN] CalculiX 자동 실행 실패(FreeCAD FEM 워크벤치에서 SolverCalculiX 실행): {ccx_exc}")
    # --- [참고] CalculiX 자동 실행 코드 ---
    # from femtools import ccxtools
    # fea = ccxtools.FemToolsCcx(analysis, solver)
    # fea.run()

    # 6) FreeCAD FEM 프로젝트 파일 저장 (truss_joint_fem.FCStd)
    fcstd_path = os.path.join(work_dir, "truss_joint_fem.FCStd")
    try:
        doc.saveAs(fcstd_path)
        print(f"[OK] FreeCAD FEM 해석 파일 저장 완료: {fcstd_path}")
        print(
            f"[GUIDE] FreeCAD에서 {fcstd_path} 를 열고 FEM 워크벤치에서 "
            f"1) FEMMeshGmsh 메쉬 생성 → 2) SolverCalculiX 실행 후 "
            f"von Mises 응력(기준: 항복 {MATERIAL_FY_MPA:.0f} MPa / 허용 참고 {ALLOWABLE_STRESS_MPA:.0f} MPa)을 확인하세요."
        )
    except Exception as save_err:
        print(f"[WARN] FCStd 저장 건너뜀: {save_err}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="FreeCAD FEM / CalculiX 기둥-트러스 접합부 국부 응력 해석 자동 생성 스크립트"
    )
    parser.add_argument(
        "--out-dir",
        dest="out_dir",
        default=DEFAULT_WORK_DIR,
        help=f"truss_joint_fem.FCStd / truss_joint_submodel.step 및 CalculiX 작업 폴더 (기본값: {DEFAULT_WORK_DIR})",
    )
    parser.add_argument(
        "--run-mesh",
        action="store_true",
        help="Gmsh 3D 사면체 메쉬까지 자동 생성 (PC에 gmsh 설치 필요)",
    )
    parser.add_argument(
        "--run-fem",
        action="store_true",
        help="CalculiX 정적 FEM 해석까지 자동 실행 (--run-mesh와 함께 사용 권장)",
    )
    args, _unknown = parser.parse_known_args(argv)
    generate_truss_joint_fem(
        out_dir=args.out_dir,
        run_mesh=bool(args.run_mesh or args.run_fem),
        run_fem=bool(args.run_fem),
    )


if __name__ == "__main__":
    main(sys.argv[1:])
'''
    final_script = script_template
    for token, value in replacements.items():
        final_script = final_script.replace(token, value)
    return final_script.encode("utf-8")


# ===========================================================================
# A-000 기초 평면도 · 남측 입면도 DXF 자동 생성 및 PNG 미리보기 (ezdxf)
# ===========================================================================
A000_DRAWING_NOTE = (
    "본 도면은 Pre-FEED 산출 데이터 기반으로 자동 생성된 개념설계 참고용 도면이며, "
    "건축 인허가 및 실시도면으로 사용하려면 관리동 내부 구획·피난 동선·설비 배관 등에 대해 "
    "건축사사무소 및 관계전문기술자의 추가 편집과 설계 검토·날인이 필요합니다."
)


def _a000_to_float(val: Any, default: float, min_val: float | None = None) -> float:
    """임의 JSON 값을 안전하게 양수/실수로 변환합니다."""
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(num):
        return float(default)
    if min_val is not None and num < min_val:
        return float(default)
    return num


def _a000_to_int(val: Any, default: int, min_val: int = 1) -> int:
    """임의 JSON 값을 안전하게 정수로 변환합니다."""
    if val is None or isinstance(val, bool):
        return int(default)
    try:
        num = int(round(float(val)))
    except (TypeError, ValueError):
        return int(default)
    if num < min_val:
        return int(default)
    return num


def _a000_lookup(containers: list[Any], keys: tuple[str, ...]) -> Any:
    """여러 중첩 딕셔너리 후보에서 지정된 키를 순서대로 탐색합니다."""
    for container in containers:
        if not isinstance(container, dict):
            continue
        for key in keys:
            if key in container and container[key] is not None and container[key] != "":
                return container[key]
    return None


MGMT_SIDE_LABELS_KR: dict[str, str] = {
    "east": "동측(East)",
    "west": "서측(West)",
    "north": "북측(North)",
    "south": "남측(South)",
}
MGMT_SIDE_SHORT_KR: dict[str, str] = {
    "east": "동측",
    "west": "서측",
    "north": "북측",
    "south": "남측",
}


def _normalize_mgmt_side(raw_val: Any) -> str:
    """
    관리동 배치 방향 문자열을 4방위(`east` / `west` / `north` / `south`)로 정규화합니다.
    인식 불가 또는 미지정 시 기본값 `"east"`를 반환합니다.
    """
    side_str = str(raw_val).strip().lower() if raw_val is not None else ""
    if not side_str:
        return "east"
    if side_str in ("east", "west", "north", "south"):
        return side_str
    if any(tok in side_str for tok in ("north", "top", "북", "상")):
        return "north"
    if any(tok in side_str for tok in ("south", "bottom", "남", "하")):
        return "south"
    if any(tok in side_str for tok in ("west", "left", "서", "좌")):
        return "west"
    return "east"


def _normalize_buffer_tank_config(raw_val: Any) -> str:
    """축열/축냉 버퍼탱크 구성을 `split`(기본) 또는 `combined`로 정규화합니다."""
    s = str(raw_val or "").strip().lower()
    if s in ("combined", "single", "merged", "겸용", "단일"):
        return "combined"
    return "split"


def _normalize_tank_location(raw_val: Any, crop_area_m2: float) -> str:
    """설비 탱크 배치 위치를 `outdoor` 또는 `indoor`로 정규화합니다 (`auto`: 20,000 m² 미만 옥외)."""
    s = str(raw_val or "").strip().lower()
    if s in ("indoor", "inside", "mgmt", "내부", "관리동"):
        return "indoor"
    if s in ("outdoor", "outside", "yard", "옥외", "외부"):
        return "outdoor"
    # auto: 2.0 ha (20,000 m²) 미만은 옥외 유틸리티 야드 기본값
    return "outdoor" if float(crop_area_m2) < 20000.0 else "indoor"


def _normalize_tank_yard_side(raw_val: Any) -> str:
    """옥외 유틸리티 야드 배치 방향을 `adjacent`(기본) 또는 `north`로 정규화합니다."""
    s = str(raw_val or "").strip().lower()
    if s in ("north", "rear", "북측", "배면"):
        return "north"
    return "adjacent"


def is_prefeed_json(data: Any) -> bool:
    """
    업로드된 JSON이 `anastruct_pynite_v1` 구조해석 스키마(`nodes`, `elements`, `supports`)가
    아닌 Pre-FEED 계산기(V91 등) 내보내기 JSON인지 판별합니다.
    """
    if not isinstance(data, dict):
        return False
    has_struct_core = all(
        isinstance(data.get(k), list) and len(data[k]) > 0
        for k in ("nodes", "elements", "supports")
    ) and isinstance(data.get("geometry"), dict) and isinstance(data.get("loads_kpa"), dict)
    if has_struct_core:
        return False

    inputs_obj = data.get("inputs") if isinstance(data.get("inputs"), dict) else {}
    outputs_obj = data.get("outputs") if isinstance(data.get("outputs"), dict) else {}
    modules_obj = outputs_obj.get("modules") if isinstance(outputs_obj.get("modules"), dict) else {}

    if isinstance(data.get("inputs"), dict) and any(
        k in inputs_obj
        for k in ("arch_span_m", "W_site", "L_site", "arch_eave_h_m", "arch_section_m", "site_name")
    ):
        return True
    if "module_1_structure" in modules_obj or "module_5_energy_buffer" in modules_obj:
        return True
    if any(k in data for k in ("arch_span_m", "W_site", "L_site")):
        return True
    return False


ANASTRUCT_1D_LOAD_COMBOS: list[tuple[str, tuple[float, float, float, float, float, float]]] = [
    ("LC1", (1.4, 0.0, 0.0, 0.0, 0.0, 0.0)),
    ("LC2", (1.2, 1.6, 1.6, 0.5, 0.0, 0.0)),
    ("LC3", (1.2, 1.0, 0.0, 1.6, 0.0, 0.0)),
    ("LC4", (1.2, 1.0, 0.0, 0.5, 1.3, 0.0)),
    ("LC5", (0.9, 0.0, 0.0, 0.0, 1.3, 0.0)),
    ("LC6", (1.2, 1.0, 0.0, 0.2, 0.0, 1.0)),
    ("SLS", (1.0, 1.0, 0.0, 1.0, 0.6, 0.0)),
]


def _extract_anastruct_1d_support_reactions(
    ss: Any,
    support_node_ids: list[int],
) -> tuple[float, float]:
    """anastruct 1D 해석 결과에서 지점 절점의 최대 수직(Ry)·수평(Rx) 반력 절대값(kN)을 추출합니다."""
    fy_vals: list[float] = []
    fx_vals: list[float] = []

    for nid in support_node_ids:
        res = ss.get_node_results_system(node_id=nid)
        if isinstance(res, dict):
            if res.get("Fy") is not None:
                fy_vals.append(abs(float(res["Fy"])))
            if res.get("Fx") is not None:
                fx_vals.append(abs(float(res["Fx"])))

    if not fy_vals and not fx_vals:
        all_nodes = ss.get_node_results_system()
        for row in all_nodes:
            if isinstance(row, dict):
                if row.get("Fy") is not None:
                    fy_vals.append(abs(float(row["Fy"])))
                if row.get("Fx") is not None:
                    fx_vals.append(abs(float(row["Fx"])))
            elif isinstance(row, (tuple, list)) and len(row) >= 3:
                if row[1] is not None:
                    fx_vals.append(abs(float(row[1])))
                if row[2] is not None:
                    fy_vals.append(abs(float(row[2])))

    max_ry = max(fy_vals) if fy_vals else 0.0
    max_rx = max(fx_vals) if fx_vals else 0.0
    return max_ry, max_rx


def _extract_anastruct_1d_member_forces(ss: Any) -> tuple[float, float]:
    """anastruct 1D 해석 결과에서 전체 부재의 최대 휨모멘트(kN·m)·최대 전단력(kN) 절대값을 추출합니다."""
    el_results = ss.get_element_results()
    max_m = 0.0
    max_v = 0.0

    for res in el_results:
        m_max = abs(float(res.get("Mmax") or 0.0))
        m_min = abs(float(res.get("Mmin") or 0.0))
        q_max = abs(float(res.get("Qmax") or 0.0))
        q_min = abs(float(res.get("Qmin") or 0.0))
        max_m = max(max_m, m_max, m_min)
        max_v = max(max_v, q_max, q_min)

    return max_m, max_v


def solve_1d_anastruct_combos(
    nodes: list[dict[str, Any]],
    elements: list[dict[str, Any]],
    supports: list[dict[str, Any]],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    `app_1d_backup.py`의 `solve_combo_anastruct()`와 동일한 방식으로
    2D 대표 골조(`nodes`, `elements`, `supports`, `params`)에 대해 `anastruct` 1D 해석을 수행하고
    `LC1 ~ LC6`, `SLS` 조합의 기준 결과(`maxRyDown_kN`, `maxRx_kN`, `maxM_kNm`, `maxV_kN`)를 반환합니다.
    """
    if AnastructSystemElements is None:
        raise RuntimeError(
            f"anastruct 패키지를 불러올 수 없습니다: {ANASTRUCT_IMPORT_ERROR or 'not installed'}"
        )

    p = params if isinstance(params, dict) else {}
    geom = p.get("geometry") if isinstance(p.get("geometry"), dict) else {}
    mat = p.get("material") if isinstance(p.get("material"), dict) else {}
    loads_sub = p.get("loads_kpa") if isinstance(p.get("loads_kpa"), dict) else {}
    seismic_sub = p.get("seismic") if isinstance(p.get("seismic"), dict) else {}

    span_w = float(p.get("span_m", geom.get("span_m", 8.0)))
    bay_s = float(p.get("section_bay_m", geom.get("section_bay_m", 4.5)))
    roof_h = float(p.get("roof_h_m", geom.get("roof_h_m", 1.0)))
    eave_h_opt = p.get("eave_h_m", geom.get("eave_h_m"))
    e_kpa = float(p.get("E_mpa", mat.get("E_mpa", 205000.0))) * 1000.0  # MPa -> kN/m^2

    roof_slope_len = math.hypot(span_w / 2.0, roof_h)
    if roof_slope_len <= 1e-9:
        raise ValueError("지붕 경사 길이가 0입니다. `span_m`과 `roof_h_m` 값을 확인해 주세요.")
    cos_alpha = (span_w / 2.0) / roof_slope_len
    sin_alpha = roof_h / roof_slope_len

    dl = float(p.get("DL", loads_sub.get("DL", 0.0)))
    lc = float(p.get("LL_crop", loads_sub.get("LL_crop", 0.0)))
    lm = float(p.get("LL_maint", loads_sub.get("LL_maint", 0.0)))
    snow = float(p.get("Snow", loads_sub.get("Snow", 0.0)))
    qz = float(p.get("Wind_qz", loads_sub.get("Wind_qz", 0.0)))
    cs_val = float(
        p.get(
            "seismic_cs",
            loads_sub.get("seismic_cs", seismic_sub.get("cs", 0.08)),
        )
    )

    node_map = {n["id"]: (float(n["x_m"]), float(n["y_m"])) for n in nodes}
    results_by_combo: list[dict[str, Any]] = []

    for cid, (f_d, f_lc, f_lm, f_s, f_w, f_e) in ANASTRUCT_1D_LOAD_COMBOS:
        grav_kpa = f_d * dl + f_lc * lc + f_lm * lm + f_s * snow

        ss = AnastructSystemElements()
        elem_id_map: dict[int, int] = {}

        for idx, el in enumerate(elements):
            p1 = node_map[el["i"]]
            p2 = node_map[el["j"]]
            ea = e_kpa * float(el["A_m2"])
            ei = e_kpa * float(el["I_m4"])
            eid = ss.add_element(location=[p1, p2], EA=ea, EI=ei)
            elem_id_map[idx] = eid

        support_node_ids: list[int] = []
        for sup in supports:
            px, py = node_map[sup["node"]]
            nid = ss.find_node_id(vertex=[px, py])
            if nid is None:
                raise ValueError(
                    f"지점 절점({sup['node']}) 좌표를 anastruct 모델에서 찾을 수 없습니다."
                )
            support_node_ids.append(nid)
            if sup.get("rz"):
                ss.add_support_fixed(node_id=nid)
            elif sup.get("rx", True) and sup.get("ry", True):
                ss.add_support_hinged(node_id=nid)
            elif sup.get("ry"):
                ss.add_support_roll(node_id=nid, direction=2)
            else:
                ss.add_support_hinged(node_id=nid)

        for idx, el in enumerate(elements):
            eid = elem_id_map[idx]
            role = el.get("role", "")
            qx, qy = 0.0, 0.0

            if role == "col_windward":
                qx = f_w * qz * 0.8 * bay_s
            elif role == "col_leeward":
                qx = f_w * qz * 0.5 * bay_s
            elif role == "col_interior":
                qx, qy = 0.0, 0.0
            elif role in ("rafter_left", "rafter_right"):
                qy = -grav_kpa * bay_s * cos_alpha
                if f_w != 0.0:
                    cp = 0.65 if role == "rafter_left" else 0.45
                    p_norm = f_w * qz * cp * bay_s
                    if role == "rafter_left":
                        qx += -p_norm * sin_alpha
                        qy += +p_norm * cos_alpha
                    else:
                        qx += +p_norm * sin_alpha
                        qy += +p_norm * cos_alpha

            if abs(qx) > 1e-6:
                ss.q_load(q=qx, element_id=eid, direction="x")
            if abs(qy) > 1e-6:
                ss.q_load(q=qy, element_id=eid, direction="y")

        # 등가정적 수평 지진하중 (LC6: E = Cs * (DL + 0.25*Lc)) 처마 기둥 상단 절점 재하
        if abs(f_e) > 1e-9 and cs_val > 0.0:
            w_eff_kpa = dl + 0.25 * lc
            if w_eff_kpa > 0.0:
                if eave_h_opt is not None:
                    eave_h = float(eave_h_opt)
                else:
                    col_top_ys = [
                        max(node_map[el["i"]][1], node_map[el["j"]][1])
                        for el in elements
                        if str(el.get("role", "")).startswith("col_")
                    ]
                    if col_top_ys:
                        eave_h = max(col_top_ys)
                    else:
                        ys = sorted({pt[1] for pt in node_map.values() if pt[1] > 1e-6})
                        eave_h = ys[0] if ys else 4.0

                eave_entries: dict[Any, tuple[float, float, str]] = {}
                for el in elements:
                    role = str(el.get("role", ""))
                    if role.startswith("col_"):
                        ni_id, nj_id = el["i"], el["j"]
                        pi, pj = node_map[ni_id], node_map[nj_id]
                        top_id, top_pt = (nj_id, pj) if pj[1] >= pi[1] else (ni_id, pi)
                        if abs(top_pt[1] - eave_h) <= 1e-2:
                            eave_entries[top_id] = (top_pt[0], top_pt[1], role)

                if not eave_entries:
                    for n in nodes:
                        px, py = float(n["x_m"]), float(n["y_m"])
                        if abs(py - eave_h) <= 1e-2:
                            eave_entries[n["id"]] = (px, py, "")

                if eave_entries:
                    xs = [pt[0] for pt in eave_entries.values()]
                    min_x, max_x = min(xs), max(xs)
                    applied_nids: set[int] = set()
                    for px, py, role in eave_entries.values():
                        nid = ss.find_node_id(vertex=[px, py])
                        if nid is None or nid in applied_nids:
                            continue
                        applied_nids.add(nid)
                        is_outer = (
                            role in ("col_windward", "col_leeward")
                            or abs(px - min_x) <= 1e-3
                            or abs(px - max_x) <= 1e-3
                        )
                        trib_w = 0.5 * span_w if is_outer else span_w
                        fx_seis = f_e * cs_val * w_eff_kpa * bay_s * trib_w
                        if abs(fx_seis) > 1e-6:
                            ss.point_load(node_id=nid, Fx=fx_seis)

        ss.solve()
        max_ry, max_rx = _extract_anastruct_1d_support_reactions(ss, support_node_ids)
        max_m, max_v = _extract_anastruct_1d_member_forces(ss)

        results_by_combo.append(
            {
                "id": cid,
                "maxRyDown_kN": round(max_ry, 4),
                "maxRx_kN": round(max_rx, 4),
                "maxM_kNm": round(max_m, 4),
                "maxV_kN": round(max_v, 4),
            }
        )

    return results_by_combo


def convert_prefeed_json_to_struct_json(prefeed_data: dict[str, Any]) -> dict[str, Any]:
    """
    Pre-FEED 계산기(`greenhouse_prefeed_calculator91.html`) 내보내기 JSON을
    `anastruct_pynite_v1` 호환 `struct_analysis` JSON으로 자동 변환합니다.

    - 3D FEA 해석용 대표 2D 골조(`nodes`, `elements`, `supports`, `geometry`, `material`, `loads_kpa`)를
      `inputs` 및 `outputs.modules.module_1_structure`에서 자동 생성합니다.
    - 원본 Pre-FEED 메타데이터(`project_meta`, `envelope`, `inputs`, `outputs`, `management`, `tanks`)를
      그대로 보존해 `extract_plan_drawing_meta()`가 전체 부지 치수(예: 26연동×8m=208m, L=94.5m,
      관리동 동측 32m, 설비 탱크 제원, 북측 100mm 우레탄 판넬)로 `A-000` 도면을 작도할 수 있게 합니다.
    """
    raw = prefeed_data if isinstance(prefeed_data, dict) else {}
    inputs = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
    outputs = raw.get("outputs") if isinstance(raw.get("outputs"), dict) else {}
    modules = outputs.get("modules") if isinstance(outputs.get("modules"), dict) else {}
    m1 = modules.get("module_1_structure") if isinstance(modules.get("module_1_structure"), dict) else {}
    m2 = modules.get("module_2_water") if isinstance(modules.get("module_2_water"), dict) else {}
    m5 = modules.get("module_5_energy_buffer") if isinstance(modules.get("module_5_energy_buffer"), dict) else {}
    m6 = modules.get("module_6_semi_closed") if isinstance(modules.get("module_6_semi_closed"), dict) else {}
    m7 = modules.get("module_7_water_balance") if isinstance(modules.get("module_7_water_balance"), dict) else {}
    proj_meta = raw.get("project_meta") if isinstance(raw.get("project_meta"), dict) else {}
    struct_sub = raw.get("struct_analysis") if isinstance(raw.get("struct_analysis"), dict) else {}
    env = (
        raw.get("envelope")
        if isinstance(raw.get("envelope"), dict)
        else (struct_sub.get("envelope") if isinstance(struct_sub.get("envelope"), dict) else {})
    )

    # 기본 구조 제원 추출
    span_m = _a000_to_float(_a000_lookup([inputs, m6, raw], ("arch_span_m", "span_m")), default=8.0, min_val=2.0)
    bay_m = _a000_to_float(_a000_lookup([inputs, raw], ("arch_section_m", "section_bay_m", "bay_m")), default=4.5, min_val=1.5)
    eave_h_m = _a000_to_float(_a000_lookup([inputs, m6, raw], ("arch_eave_h_m", "eave_h_m")), default=6.0, min_val=2.0)
    roof_h_m = _a000_to_float(_a000_lookup([inputs, raw], ("arch_roof_h_m", "roof_h_m")), default=1.0, min_val=0.3)
    truss_h_m = _a000_to_float(_a000_lookup([inputs, m1, raw], ("arch_truss_height_m", "truss_height_m")), default=0.5, min_val=0.0)

    # 전체 부지 치수 (A-000 도면용 보존)
    w_site_m = _a000_to_float(_a000_lookup([inputs, m6, raw], ("W_site", "w_site")), default=span_m * 2.0, min_val=span_m)
    l_site_m = _a000_to_float(_a000_lookup([inputs, m6, raw], ("L_site", "l_site", "length_m")), default=bay_m * 3.0, min_val=bay_m)
    site_span_count = _a000_to_int(
        _a000_lookup([m1, inputs, raw], ("arch_span_count", "total_spans", "site_spans")),
        default=max(1, int(round(w_site_m / max(span_m, 1e-6)))),
        min_val=1,
    )
    site_section_count = _a000_to_int(
        _a000_lookup([m1, inputs, raw], ("arch_section_count", "total_sections")),
        default=max(1, int(round(l_site_m / max(bay_m, 1e-6)))),
        min_val=1,
    )

    # 3D PyNite FEA용 대표 단위 골조 연동 수 (26연동 전체를 3D FEA로 풀지 않고 대표 2연동 모델 생성)
    frame_spans = 2 if site_span_count >= 2 else 1

    # 부재 단면 규격 추출 및 등가 A, I 계산
    col_spec = str(_a000_lookup([inputs, m1, raw], ("arch_col_spec",)) or "SHS 100x100x3.2t")
    truss_spec = str(_a000_lookup([inputs, m1, raw], ("arch_truss_spec",)) or "SHS 100x100x4.0t")
    truss_web_spec = str(_a000_lookup([inputs, m1, raw], ("arch_truss_web_spec",)) or DEFAULT_TRUSS_WEB_SPEC)
    tie_beam_spec = str(_a000_lookup([raw, inputs, m1], ("arch_tie_beam_spec",)) or DEFAULT_TIE_BEAM_SPEC)
    purlin_spec = str(_a000_lookup([raw, inputs, m1], ("arch_purlin_spec",)) or DEFAULT_PURLIN_SPEC)
    side_girt_spec = str(_a000_lookup([raw, inputs, m1], ("arch_side_girt_spec",)) or DEFAULT_SIDE_GIRT_SPEC)

    col_a, col_i, col_label = parse_truss_web_section(col_spec, default_spec="SHS 100x100x3.2t")
    raf_a, raf_i, raf_label = parse_truss_web_section(truss_spec, default_spec="SHS 100x100x4.0t")

    # 하중 (kPa) 추출
    dl_kpa = _a000_to_float(
        _a000_lookup([m1, inputs, raw], ("q_dead_total_kpa", "ref_dl_struct_kpa", "DL")),
        default=0.45,
        min_val=0.05,
    )
    ll_crop_kpa = _a000_to_float(
        _a000_lookup([m1, inputs, raw], ("ref_ll_crop_kpa", "ref_ll_crop_auto_kpa", "LL_crop")),
        default=0.15,
        min_val=0.0,
    )
    ll_maint_kpa = _a000_to_float(
        _a000_lookup([inputs, m1, raw], ("ref_ll_maint_kpa", "LL_maint")),
        default=0.20,
        min_val=0.0,
    )
    snow_kpa = _a000_to_float(
        _a000_lookup([m1, inputs, raw], ("geo_snow_eff_kpa", "geo_snow_load_kpa", "Snow")),
        default=0.50,
        min_val=0.0,
    )
    wind_v_ms = _a000_to_float(_a000_lookup([inputs, raw], ("geo_wind_speed_ms",)), default=30.0, min_val=5.0)
    fallback_qz = round(0.5 * 1.25 * (wind_v_ms ** 2) / 1000.0, 4)
    wind_qz_kpa = _a000_to_float(
        _a000_lookup([m1, inputs, raw], ("geo_wind_press_kpa", "q_env_kpa", "ref_q_env_kpa", "Wind_qz")),
        default=fallback_qz,
        min_val=0.05,
    )
    seismic_cs = _a000_to_float(_a000_lookup([inputs, m1, raw], ("seismic_cs",)), default=0.08, min_val=0.0)

    # 2D 대표 골조 절점 / 부재 / 고정 지점 생성
    nodes: list[dict[str, Any]] = []
    for i in range(frame_spans + 1):
        nodes.append({"id": i, "x_m": round(i * span_m, 4), "y_m": 0.0})
    for i in range(frame_spans + 1):
        nodes.append({"id": frame_spans + 1 + i, "x_m": round(i * span_m, 4), "y_m": round(eave_h_m, 4)})
    for i in range(frame_spans):
        nodes.append(
            {
                "id": (frame_spans + 1) * 2 + i,
                "x_m": round(i * span_m + span_m * 0.5, 4),
                "y_m": round(eave_h_m + roof_h_m, 4),
            }
        )

    elements: list[dict[str, Any]] = []
    for i in range(frame_spans + 1):
        role = "col_windward" if i == 0 else ("col_leeward" if i == frame_spans else "col_interior")
        elements.append(
            {
                "id": len(elements) + 1,
                "i": i,
                "j": frame_spans + 1 + i,
                "A_m2": col_a,
                "I_m4": col_i,
                "role": role,
                "spec": col_label,
            }
        )
    for i in range(frame_spans):
        left_eave = frame_spans + 1 + i
        right_eave = frame_spans + 1 + i + 1
        ridge = (frame_spans + 1) * 2 + i
        elements.append(
            {
                "id": len(elements) + 1,
                "i": left_eave,
                "j": ridge,
                "A_m2": raf_a,
                "I_m4": raf_i,
                "role": "rafter_left",
                "spec": raf_label,
            }
        )
        elements.append(
            {
                "id": len(elements) + 1,
                "i": ridge,
                "j": right_eave,
                "A_m2": raf_a,
                "I_m4": raf_i,
                "role": "rafter_right",
                "spec": raf_label,
            }
        )

    supports = [{"node": i, "rx": True, "ry": True, "rz": True} for i in range(frame_spans + 1)]

    # 관리동·복도·탱크 정규화 메타 (원본 키도 그대로 병합 보존 · 4방위 east/west/north/south 지원)
    mgmt_side_raw = _a000_lookup([env, inputs, raw], ("mgmt_bldg_side", "mgmt_side", "side")) or "east"
    mgmt_side = _normalize_mgmt_side(mgmt_side_raw)
    mgmt_width_m = _a000_to_float(
        _a000_lookup([env, inputs, raw], ("mgmt_bldg_width_m", "mgmt_width_m", "width_m")),
        default=32.0,
        min_val=4.0,
    )
    corridor_w_m = _a000_to_float(
        _a000_lookup([inputs, m6, raw], ("sc_central_corridor_w_m", "central_corridor_w_m", "corridor_w_m")),
        default=bay_m,
        min_val=1.5,
    )
    crop_area_m2 = _a000_to_float(
        _a000_lookup([raw, inputs, m6, m1], ("crop_area_m2", "arch_area_total_m2")),
        default=span_m * site_span_count * l_site_m,
        min_val=100.0,
    )
    buffer_tank_config = _normalize_buffer_tank_config(
        _a000_lookup([raw, inputs, m5], ("buffer_tank_config", "tank_config"))
    )
    tank_location = _normalize_tank_location(
        _a000_lookup([raw, inputs, m5], ("tank_location",)),
        crop_area_m2=crop_area_m2,
    )
    tank_yard_side = _normalize_tank_yard_side(
        _a000_lookup([raw, inputs, m5], ("tank_yard_side",))
    )
    hot_dia_m = _a000_to_float(
        _a000_lookup([m5, raw], ("heat_buffer_diam_m", "hot_buffer_dia_m")),
        default=7.7,
        min_val=1.0,
    )
    cold_dia_m = _a000_to_float(
        _a000_lookup([m5, raw], ("cold_buffer_diam_m", "cold_buffer_dia_m")),
        default=10.6,
        min_val=1.0,
    )
    combined_dia_m = max(hot_dia_m, cold_dia_m)
    raw_tank_m3 = _a000_to_float(
        _a000_lookup([m2, m7, raw], ("mep_raw_tank_total_m3", "raw_tank_total_m3", "raw_tank_m3")),
        default=92.0,
        min_val=1.0,
    )
    raw_tank_count = _a000_to_int(
        _a000_lookup([m2, raw], ("mep_raw_tank_count", "raw_tank_count")),
        default=2,
        min_val=1,
    )

    site_name = str(
        _a000_lookup([proj_meta, inputs, raw], ("site_name", "geo_site_name", "project_name"))
        or "Pre-FEED 온실 프로젝트"
    ).strip()

    existing_results = raw.get("results_by_combo")
    results_by_combo: list[dict[str, Any]] = (
        existing_results
        if isinstance(existing_results, list) and len(existing_results) > 0
        else []
    )
    prefeed_1d_auto_solved = False
    prefeed_1d_error: str | None = None
    if not results_by_combo:
        params_1d = {
            "span_m": round(span_m, 4),
            "section_bay_m": round(bay_m, 4),
            "eave_h_m": round(eave_h_m, 4),
            "roof_h_m": round(roof_h_m, 4),
            "E_mpa": 205000.0,
            "DL": round(dl_kpa, 4),
            "LL_crop": round(ll_crop_kpa, 4),
            "LL_maint": round(ll_maint_kpa, 4),
            "Snow": round(snow_kpa, 4),
            "Wind_qz": round(wind_qz_kpa, 4),
            "seismic_cs": round(seismic_cs, 4),
        }
        try:
            results_by_combo = solve_1d_anastruct_combos(nodes, elements, supports, params_1d)
            prefeed_1d_auto_solved = len(results_by_combo) > 0
        except Exception as exc:
            prefeed_1d_error = str(exc)
            results_by_combo = []

    governing_uls_id = "LC2"
    uls_rows_1d = [
        r
        for r in results_by_combo
        if isinstance(r, dict)
        and str(r.get("id", "")) in ("LC1", "LC2", "LC3", "LC4", "LC5", "LC6")
    ]
    if uls_rows_1d:
        top_uls = max(
            uls_rows_1d,
            key=lambda r: (
                float(r.get("maxM_kNm") or 0.0),
                float(r.get("maxRyDown_kN") or 0.0),
            ),
        )
        governing_uls_id = str(top_uls.get("id") or "LC2")

    converted: dict[str, Any] = {
        "python_solver_schema": "anastruct_pynite_v1",
        "engine_version": str(proj_meta.get("engine_version") or "prefeed-v93"),
        "project_name": site_name,
        "project_meta": proj_meta,
        "envelope": env,
        "crop_area_m2": round(crop_area_m2, 2),
        "buffer_tank_config": buffer_tank_config,
        "tank_location": tank_location,
        "tank_yard_side": tank_yard_side,
        "management": {
            "side": mgmt_side,
            "width_m": round(mgmt_width_m, 3),
        },
        "tanks": {
            "hot_buffer_dia_m": round(hot_dia_m, 2),
            "cold_buffer_dia_m": round(cold_dia_m, 2),
            "combined_buffer_dia_m": round(combined_dia_m, 2),
            "raw_tank_m3": round(raw_tank_m3, 1),
            "raw_tank_count": int(raw_tank_count),
        },
        "inputs": inputs,
        "outputs": outputs,
        "arch_truss_web_spec": truss_web_spec,
        "arch_tie_beam_spec": tie_beam_spec,
        "arch_purlin_spec": purlin_spec,
        "arch_side_girt_spec": side_girt_spec,
        "geometry": {
            "span_m": round(span_m, 4),
            "frame_spans": int(frame_spans),
            "site_spans": int(site_span_count),
            "site_sections": int(site_section_count),
            "W_site": round(w_site_m, 3),
            "L_site": round(l_site_m, 3),
            "length_m": round(l_site_m, 3),
            "corridor_w_m": round(corridor_w_m, 3),
            "eave_h_m": round(eave_h_m, 4),
            "roof_h_m": round(roof_h_m, 4),
            "truss_height_m": round(truss_h_m, 4),
            "section_bay_m": round(bay_m, 4),
            "base_support": "fixed",
            "arch_truss_web_spec": truss_web_spec,
            "arch_tie_beam_spec": tie_beam_spec,
            "arch_purlin_spec": purlin_spec,
            "arch_side_girt_spec": side_girt_spec,
        },
        "sections": {
            "column": {"spec": col_label, "A_m2": col_a, "I_m4": col_i},
            "rafter": {"spec": raf_label, "A_m2": raf_a, "I_m4": raf_i},
            "arch_truss_web_spec": truss_web_spec,
            "arch_tie_beam_spec": tie_beam_spec,
            "arch_purlin_spec": purlin_spec,
            "arch_side_girt_spec": side_girt_spec,
        },
        "material": {"E_mpa": 205000.0, "Fy_mpa": 275.0},
        "loads_kpa": {
            "DL": round(dl_kpa, 4),
            "LL_crop": round(ll_crop_kpa, 4),
            "LL_maint": round(ll_maint_kpa, 4),
            "Snow": round(snow_kpa, 4),
            "Wind_qz": round(wind_qz_kpa, 4),
            "seismic_cs": round(seismic_cs, 4),
        },
        "seismic": {"cs": round(seismic_cs, 4)},
        "nodes": nodes,
        "elements": elements,
        "supports": supports,
        "governing": {"uls_combo_id": governing_uls_id},
        "results_by_combo": results_by_combo,
        "_prefeed_converted": True,
        "_prefeed_1d_auto_solved": prefeed_1d_auto_solved,
        "_prefeed_1d_error": prefeed_1d_error,
        "_prefeed_summary": {
            "site_name": site_name,
            "w_site_m": round(w_site_m, 2),
            "l_site_m": round(l_site_m, 2),
            "site_spans": int(site_span_count),
            "span_m": round(span_m, 2),
            "frame_spans_fea": int(frame_spans),
            "mgmt_side": mgmt_side,
            "mgmt_width_m": round(mgmt_width_m, 2),
            "corridor_w_m": round(corridor_w_m, 2),
            "buffer_tank_config": buffer_tank_config,
            "tank_location": tank_location,
            "tank_yard_side": tank_yard_side,
            "combos_1d_count": len(results_by_combo),
            "governing_uls_1d": governing_uls_id,
        },
    }
    return converted


def extract_plan_drawing_meta(
    data: dict[str, Any] | None,
    params: dict[str, Any] | None,
    pynite_3d_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    업로드된 JSON(`data`, Pre-FEED v91/v93 또는 struct_analysis)과 현재 3D 해석 `params` / `pynite_3d_meta`에서
    A-000 기초 평면도 · 남측 입면도 생성에 필요한 제원을 안전하게 추출합니다.
    Pre-FEED 원본 부지 치수(`arch_span_count`, `W_site`, `L_site`, `crop_area_m2`, `module_2_water`,
    `module_5_energy_buffer`, `buffer_tank_config`, `tank_location`, `tank_yard_side`, `envelope.north_wall` 등)가
    있으면 전체 부지 치수로 최우선 반영하며, 누락 키는 기본값으로 Fallback 합니다.
    """
    raw = data if isinstance(data, dict) else {}
    p = params if isinstance(params, dict) else {}
    meta3d = pynite_3d_meta if isinstance(pynite_3d_meta, dict) else {}

    geom = raw.get("geometry") if isinstance(raw.get("geometry"), dict) else {}
    inputs = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
    outputs = raw.get("outputs") if isinstance(raw.get("outputs"), dict) else {}
    modules = outputs.get("modules") if isinstance(outputs.get("modules"), dict) else {}
    m1 = modules.get("module_1_structure") if isinstance(modules.get("module_1_structure"), dict) else {}
    m2 = modules.get("module_2_water") if isinstance(modules.get("module_2_water"), dict) else {}
    m4 = modules.get("module_4_heating_emergency") if isinstance(modules.get("module_4_heating_emergency"), dict) else {}
    m5 = modules.get("module_5_energy_buffer") if isinstance(modules.get("module_5_energy_buffer"), dict) else {}
    m6 = modules.get("module_6_semi_closed") if isinstance(modules.get("module_6_semi_closed"), dict) else {}
    m7 = modules.get("module_7_water_balance") if isinstance(modules.get("module_7_water_balance"), dict) else {}
    mgmt = raw.get("management") if isinstance(raw.get("management"), dict) else {}
    struct_sub = raw.get("struct_analysis") if isinstance(raw.get("struct_analysis"), dict) else {}
    env = (
        raw.get("envelope")
        if isinstance(raw.get("envelope"), dict)
        else (struct_sub.get("envelope") if isinstance(struct_sub.get("envelope"), dict) else {})
    )
    layout = raw.get("layout") if isinstance(raw.get("layout"), dict) else {}
    site = raw.get("site") if isinstance(raw.get("site"), dict) else {}
    proj_meta = raw.get("project_meta") if isinstance(raw.get("project_meta"), dict) else {}

    span_m = _a000_to_float(
        _a000_lookup([inputs, m6, p, geom, raw], ("arch_span_m", "span_m")),
        default=8.0,
        min_val=2.0,
    )
    section_bay_m = _a000_to_float(
        _a000_lookup([inputs, p, geom, raw], ("arch_section_m", "section_bay_m", "bay_m", "bay_spacing_m")),
        default=4.5,
        min_val=1.5,
    )
    eave_h_m = _a000_to_float(
        _a000_lookup([inputs, m6, p, geom, raw], ("arch_eave_h_m", "eave_h_m", "eave_height_m", "column_height_m")),
        default=6.0,
        min_val=2.0,
    )
    roof_h_m = _a000_to_float(
        _a000_lookup([inputs, p, geom, raw], ("arch_roof_h_m", "roof_h_m", "roof_height_m", "ridge_rise_m")),
        default=1.0,
        min_val=0.3,
    )

    # 전체 부지 연동 수 (Pre-FEED module_1_structure.arch_span_count / W_site 우선, 없으면 3D 모델 frame_spans)
    site_spans_raw = _a000_lookup(
        [m1, geom, inputs, raw],
        ("arch_span_count", "site_spans", "total_spans"),
    )
    w_site_raw = _a000_lookup([inputs, m6, geom, site, raw], ("W_site", "w_site"))
    if site_spans_raw is not None:
        frame_spans = _a000_to_int(site_spans_raw, default=2, min_val=1)
    elif w_site_raw is not None:
        w_site_val = _a000_to_float(w_site_raw, default=span_m * 2.0, min_val=span_m)
        frame_spans = max(1, int(round(w_site_val / max(span_m, 1e-6))))
    else:
        frame_spans = _a000_to_int(
            p.get("frame_spans")
            if p.get("frame_spans") is not None
            else (
                meta3d.get("frame_spans")
                if meta3d.get("frame_spans") is not None
                else _a000_lookup([geom, raw], ("frame_spans", "spans", "n_spans", "num_spans"))
            ),
            default=2,
            min_val=1,
        )

    site_sections_raw = _a000_lookup([m1, geom], ("arch_section_count", "site_sections"))
    n_bays_z = _a000_to_int(
        site_sections_raw
        if site_sections_raw is not None
        else (
            meta3d.get("n_bays_z")
            if meta3d.get("n_bays_z") is not None
            else _a000_lookup([p, geom, raw], ("n_bays_z", "bays_z", "num_bays"))
        ),
        default=3,
        min_val=1,
    )

    corridor_raw = _a000_lookup(
        [inputs, m6, geom, layout, mgmt, env, raw],
        ("sc_central_corridor_w_m", "central_corridor_w_m", "corridor_w_m", "corridor_width_m", "center_corridor_m"),
    )
    corridor_w_m = _a000_to_float(
        corridor_raw,
        default=section_bay_m if section_bay_m > 0 else 4.5,
        min_val=1.5,
    )

    # 재배동 장변 길이: Pre-FEED L_site / 명시 길이 우선, 없으면 베이 간격 × 장변 베이 수
    explicit_len_raw = _a000_lookup(
        [inputs, m6, geom, layout, site, raw],
        ("L_site", "l_site", "length_m", "total_length_m", "greenhouse_length_m", "house_length_m"),
    )
    default_len_m = max(section_bay_m * max(n_bays_z, 3), 13.5)
    length_m = _a000_to_float(explicit_len_raw, default=default_len_m, min_val=6.0)

    crop_area_m2 = _a000_to_float(
        _a000_lookup([raw, inputs, m6, m1], ("crop_area_m2", "arch_area_total_m2")),
        default=span_m * frame_spans * length_m,
        min_val=100.0,
    )

    # 관리동 방향 (4방위: east / west / north / south · 기본 east)
    mgmt_side_raw = _a000_lookup(
        [mgmt, env, inputs, m4, layout, geom, raw],
        ("side", "mgmt_bldg_side", "mgmt_side", "management_side", "position"),
    )
    mgmt_side = _normalize_mgmt_side(mgmt_side_raw)

    # 관리동 폭 (기본 32.0m)
    mgmt_width_raw = _a000_lookup(
        [mgmt, env, inputs, m4, layout, geom, raw],
        ("width_m", "mgmt_bldg_width_m", "mgmt_width_m", "management_width_m"),
    )
    mgmt_width_m = _a000_to_float(mgmt_width_raw, default=32.0, min_val=4.0)

    # 북측 100mm 우레탄 판넬 단열벽 여부 (dict / str / bool 모두 지원)
    def _is_urethane_indicator(val: Any) -> bool:
        if val is None:
            return False
        if isinstance(val, bool):
            return val
        if isinstance(val, dict):
            joined = " ".join(
                str(val.get(k) or "") for k in ("spec", "label_ko", "label_en", "type", "material")
            ).lower()
            return any(tok in joined for tok in ("urethane", "우레탄", "100mm", "100t", "sandwich", "샌드위치", "단열"))
        s = str(val).strip().lower()
        if s in ("true", "1", "yes", "y", "on"):
            return True
        return any(tok in s for tok in ("urethane", "우레탄", "100mm", "100t", "sandwich", "샌드위치", "판넬", "panel", "단열"))

    north_is_urethane = False
    for cand_val in (
        _a000_lookup([env, inputs, m4, geom, raw], ("north_is_urethane", "north_urethane", "north_urethane_100mm", "north_insulated_wall")),
        env.get("north_wall"),
        inputs.get("env_north_wall_spec"),
        m4.get("env_north_wall_spec"),
        m4.get("env_north_label_ko"),
        _a000_lookup([env, geom, raw], ("north_wall_type", "north_wall_material", "north_cladding", "north_panel")),
    ):
        if _is_urethane_indicator(cand_val):
            north_is_urethane = True
            break

    # 탱크 구성 · 위치 · 야드 방향 정규화
    raw_tanks_dict = raw.get("tanks") if isinstance(raw.get("tanks"), dict) else {}
    buffer_tank_config = _normalize_buffer_tank_config(
        _a000_lookup([raw, inputs, m5, raw_tanks_dict], ("buffer_tank_config", "tank_config"))
    )
    tank_location = _normalize_tank_location(
        _a000_lookup([raw, inputs, m5, raw_tanks_dict], ("tank_location",)),
        crop_area_m2=crop_area_m2,
    )
    tank_yard_side = _normalize_tank_yard_side(
        _a000_lookup([raw, inputs, m5, raw_tanks_dict], ("tank_yard_side",))
    )
    yard_width_m = (
        _a000_to_float(
            _a000_lookup([raw, inputs, m5, layout], ("yard_width_m", "tank_yard_width_m")),
            default=20.0,
            min_val=6.0,
        )
        if tank_location == "outdoor"
        else 0.0
    )

    # 설비 탱크 제원 (Pre-FEED module_5_energy_buffer / module_2_water / module_7_water_balance 우선)
    tank_containers: list[Any] = [m5, m2, m7]
    for key in ("tanks", "utilities", "equipment", "hvac", "water", "thermal", "summary", "module_summary"):
        node = raw.get(key)
        if isinstance(node, dict):
            tank_containers.append(node)
            sub_tanks = node.get("tanks")
            if isinstance(sub_tanks, dict):
                tank_containers.append(sub_tanks)
    if isinstance(outputs.get("summary"), dict):
        tank_containers.append(outputs["summary"])
    tank_containers.extend([mgmt, inputs, raw])

    hot_buffer_dia_m = _a000_to_float(
        _a000_lookup(
            tank_containers,
            ("heat_buffer_diam_m", "hot_buffer_dia_m", "hot_tank_dia_m", "thermal_buffer_dia_m", "hot_water_dia_m"),
        ),
        default=7.7,
        min_val=1.0,
    )
    cold_buffer_dia_m = _a000_to_float(
        _a000_lookup(
            tank_containers,
            ("cold_buffer_diam_m", "cold_buffer_dia_m", "cold_tank_dia_m", "chilled_buffer_dia_m", "cold_water_dia_m"),
        ),
        default=10.6,
        min_val=1.0,
    )
    combined_buffer_dia_m = max(hot_buffer_dia_m, cold_buffer_dia_m)

    raw_tank_m3 = _a000_to_float(
        _a000_lookup(
            tank_containers,
            ("mep_raw_tank_total_m3", "raw_tank_total_m3", "raw_tank_m3", "raw_water_tank_m3", "raw_tank_volume_m3"),
        ),
        default=92.0,
        min_val=1.0,
    )
    raw_tank_count = _a000_to_int(
        _a000_lookup(
            tank_containers,
            ("mep_raw_tank_count", "raw_tank_count", "raw_water_tank_count", "raw_tanks"),
        ),
        default=2,
        min_val=1,
    )
    # 1기당 체적 기준 등가 직경 (높이 5.0m 가정)
    unit_raw_m3 = raw_tank_m3 / float(max(raw_tank_count, 1))
    raw_tank_dia_m = _a000_to_float(
        _a000_lookup(tank_containers, ("raw_tank_dia_m", "raw_water_tank_dia_m")),
        default=math.sqrt(4.0 * unit_raw_m3 / (math.pi * 5.0)),
        min_val=1.0,
    )

    site_title_raw = _a000_lookup([proj_meta, inputs, raw], ("site_name", "geo_site_name", "project_name"))
    if site_title_raw is not None and str(site_title_raw).strip():
        project_name = str(site_title_raw).strip()
    else:
        prefix = extract_project_prefix(raw)
        project_name = prefix if prefix else "그린하우스 A-000"

    attached_edge_m = length_m if mgmt_side in ("east", "west") else (span_m * frame_spans)
    mgmt_length_raw = _a000_lookup(
        [mgmt, env, inputs, m4, layout, geom, raw],
        ("mgmt_bldg_length_m", "mgmt_length_m", "management_length_m"),
    )
    mgmt_length_m = (
        min(attached_edge_m, _a000_to_float(mgmt_length_raw, default=attached_edge_m, min_val=4.0))
        if mgmt_length_raw is not None
        else attached_edge_m
    )
    mgmt_align_raw = str(
        _a000_lookup(
            [mgmt, env, inputs, m4, layout, geom, raw],
            ("mgmt_bldg_align", "mgmt_align", "align", "management_align"),
        )
        or "center"
    ).strip().lower()
    if mgmt_align_raw in ("start", "south", "west", "left", "bottom", "min", "남", "남측", "서", "서측", "좌", "하단", "시작"):
        mgmt_align = "start"
    elif mgmt_align_raw in ("end", "north", "east", "right", "top", "max", "북", "북측", "동", "동측", "우", "상단", "끝"):
        mgmt_align = "end"
    else:
        mgmt_align = "center"

    return {
        "project_name": project_name,
        "W_site": round(span_m * frame_spans, 3),
        "L_site": round(length_m, 3),
        "span_m": round(span_m, 3),
        "frame_spans": int(frame_spans),
        "section_bay_m": round(section_bay_m, 3),
        "n_bays_z": int(n_bays_z),
        "length_m": round(length_m, 3),
        "crop_area_m2": round(crop_area_m2, 2),
        "eave_h_m": round(eave_h_m, 3),
        "roof_h_m": round(roof_h_m, 3),
        "corridor_w_m": round(corridor_w_m, 3),
        "mgmt_side": mgmt_side,
        "mgmt_width_m": round(mgmt_width_m, 3),
        "mgmt_length_m": round(mgmt_length_m, 3),
        "mgmt_align": mgmt_align,
        "north_is_urethane": bool(north_is_urethane),
        "buffer_tank_config": buffer_tank_config,
        "tank_location": tank_location,
        "tank_yard_side": tank_yard_side,
        "yard_width_m": round(yard_width_m, 3),
        "tanks": {
            "hot_buffer_dia_m": round(hot_buffer_dia_m, 2),
            "cold_buffer_dia_m": round(cold_buffer_dia_m, 2),
            "combined_buffer_dia_m": round(combined_buffer_dia_m, 2),
            "raw_tank_m3": round(raw_tank_m3, 1),
            "raw_tank_count": int(raw_tank_count),
            "raw_tank_dia_m": round(raw_tank_dia_m, 2),
        },
        "roof_type": str(p.get("roof_type") or "Venlo"),
    }


@st.cache_data(show_spinner=False, max_entries=16)
def build_plan_a000_dxf_bytes(plan_meta: dict[str, Any]) -> bytes:
    """
    `ezdxf`를 이용해 건축 표준 mm 단위의 `A-000` 기초 평면도 · 남측 입면도 DXF(R2010)를
    메모리에서 생성해 UTF-8 바이트로 반환합니다.

    고정 6개 레이어:
      - `A-GRID`: X/Y 중심선, 그리드 버블(X1~Xn, Y1~Ym)
      - `A-DIM`: 상단 3단 치수선, 좌측 치수선, 입면 높이 치수선
      - `A-WALL`: 재배동·관리동 외곽선, 중앙 복도(Corridor), 북측 단열벽(100mm 우레탄)
      - `S-BRAC`: 스팬 내부 행잉거터(개념 점선), 좌/우 외곽 베이 X-가새(점선)
      - `M-TANK`: 관리동 내 설비 탱크(온수/냉수/원수) 원형 배치 및 참고 실 구획
      - `G-TEXT`: 우측 표제란(Title Block), 방위표(N↑), 좌측 하단 NOTE, 도면 제목
    """
    if not EZDXF_AVAILABLE or ezdxf is None:
        raise RuntimeError(
            f"ezdxf 라이브러리가 설치되어 있지 않아 A-000 DXF를 생성할 수 없습니다: {EZDXF_IMPORT_ERROR}"
        )

    scale = 1000.0  # m -> mm (건축 표준 단위)
    span_m = float(plan_meta.get("span_m", 8.0))
    frame_spans = max(1, int(plan_meta.get("frame_spans", 2)))
    section_bay_m = float(plan_meta.get("section_bay_m", 4.5))
    n_bays_z = max(1, int(plan_meta.get("n_bays_z", 3)))
    eave_h_m = float(plan_meta.get("eave_h_m", 6.0))
    roof_h_m = float(plan_meta.get("roof_h_m", 1.0))
    corridor_w_m = float(plan_meta.get("corridor_w_m", section_bay_m))
    length_m = float(plan_meta.get("length_m", max(section_bay_m * max(n_bays_z, 3), corridor_w_m * 3.0)))
    mgmt_side = _normalize_mgmt_side(plan_meta.get("mgmt_side", "east"))
    is_vertical_layout = mgmt_side in ("north", "south")
    mgmt_width_m = float(plan_meta.get("mgmt_width_m", 32.0))
    north_is_urethane = bool(plan_meta.get("north_is_urethane", False))
    project_name = str(plan_meta.get("project_name") or "그린하우스 A-000")
    tanks = plan_meta.get("tanks") if isinstance(plan_meta.get("tanks"), dict) else {}

    hot_dia_m = float(tanks.get("hot_buffer_dia_m", 7.7))
    cold_dia_m = float(tanks.get("cold_buffer_dia_m", 10.6))
    combined_dia_m = float(tanks.get("combined_buffer_dia_m", max(hot_dia_m, cold_dia_m)))
    raw_m3 = float(tanks.get("raw_tank_m3", 92.0))
    raw_cnt = max(1, int(tanks.get("raw_tank_count", 2)))
    raw_dia_m = float(tanks.get("raw_tank_dia_m", math.sqrt(4.0 * (raw_m3 / float(raw_cnt)) / (math.pi * 5.0))))

    crop_area_m2 = float(plan_meta.get("crop_area_m2", span_m * frame_spans * length_m))
    buffer_tank_config = _normalize_buffer_tank_config(plan_meta.get("buffer_tank_config", "split"))
    tank_location = _normalize_tank_location(plan_meta.get("tank_location", "auto"), crop_area_m2=crop_area_m2)
    tank_yard_side = _normalize_tank_yard_side(plan_meta.get("tank_yard_side", "adjacent"))
    yard_width_m = float(
        plan_meta.get("yard_width_m", 20.0 if tank_location == "outdoor" else 0.0)
    )
    has_outdoor_yard = tank_location == "outdoor" and yard_width_m > 0.0

    # mm 환산 좌표 (east/west 좌우 배치 vs north/south 상하 배치 + 옥외 유틸리티 야드 분기)
    span_mm = span_m * scale
    gh_w = span_mm * frame_spans
    gh_len = max(length_m * scale, corridor_w_m * scale * 2.2)
    mgmt_w = mgmt_width_m * scale
    mgmt_d = mgmt_w  # north/south 배치 시 관리동 깊이(폭)로 사용
    yard_w = yard_width_m * scale if has_outdoor_yard else 0.0
    eave_h = eave_h_m * scale
    roof_h = roof_h_m * scale
    total_h = eave_h + roof_h

    yard_box: tuple[float, float, float, float] | None = None
    yard_extends_x = False
    yard_extends_y = False

    if is_vertical_layout:
        total_w = gh_w
        gh_x0, gh_x1 = 0.0, gh_w
        mgmt_x0, mgmt_x1 = 0.0, gh_w
        if has_outdoor_yard:
            yard_extends_y = True
            total_len = gh_len + mgmt_d + yard_w
            if mgmt_side == "north":
                # 남→북: 재배동 / 관리동 / 옥외 야드 (adjacent 및 north 동일)
                gh_y0, gh_y1 = 0.0, gh_len
                mgmt_y0, mgmt_y1 = gh_len, gh_len + mgmt_d
                yard_box = (0.0, gh_len + mgmt_d, gh_w, total_len)
            elif tank_yard_side == "north":
                # 남→북: 관리동 / 재배동 / 북측 배면 옥외 야드
                mgmt_y0, mgmt_y1 = 0.0, mgmt_d
                gh_y0, gh_y1 = mgmt_d, mgmt_d + gh_len
                yard_box = (0.0, mgmt_d + gh_len, gh_w, total_len)
            else:
                # 남→북: 관리동 인접 옥외 야드(남측 전면) / 관리동 / 재배동
                yard_box = (0.0, 0.0, gh_w, yard_w)
                mgmt_y0, mgmt_y1 = yard_w, yard_w + mgmt_d
                gh_y0, gh_y1 = yard_w + mgmt_d, total_len
        else:
            total_len = gh_len + mgmt_d
            if mgmt_side == "north":
                gh_y0, gh_y1 = 0.0, gh_len
                mgmt_y0, mgmt_y1 = gh_len, total_len
            else:  # south
                mgmt_y0, mgmt_y1 = 0.0, mgmt_d
                gh_y0, gh_y1 = mgmt_d, total_len
    else:
        if has_outdoor_yard and tank_yard_side == "north":
            # 좌우 재배동+관리동 상단(북측 배면)에 옥외 야드 배치
            yard_extends_y = True
            total_w = gh_w + mgmt_w
            total_len = gh_len + yard_w
            gh_y0, gh_y1 = 0.0, gh_len
            mgmt_y0, mgmt_y1 = 0.0, gh_len
            if mgmt_side == "east":
                gh_x0, gh_x1 = 0.0, gh_w
                mgmt_x0, mgmt_x1 = gh_w, total_w
            else:  # west
                mgmt_x0, mgmt_x1 = 0.0, mgmt_w
                gh_x0, gh_x1 = mgmt_w, total_w
            yard_box = (0.0, gh_len, total_w, total_len)
        elif has_outdoor_yard:
            # 관리동 인접 외측에 옥외 야드 배치 (east: 동측 외곽 / west: 서측 외곽)
            yard_extends_x = True
            total_w = gh_w + mgmt_w + yard_w
            total_len = gh_len
            gh_y0, gh_y1 = 0.0, gh_len
            mgmt_y0, mgmt_y1 = 0.0, gh_len
            if mgmt_side == "east":
                gh_x0, gh_x1 = 0.0, gh_w
                mgmt_x0, mgmt_x1 = gh_w, gh_w + mgmt_w
                yard_box = (gh_w + mgmt_w, 0.0, total_w, gh_len)
            else:  # west
                yard_box = (0.0, 0.0, yard_w, gh_len)
                mgmt_x0, mgmt_x1 = yard_w, yard_w + mgmt_w
                gh_x0, gh_x1 = yard_w + mgmt_w, total_w
        else:
            total_w = gh_w + mgmt_w
            total_len = gh_len
            gh_y0, gh_y1 = 0.0, gh_len
            mgmt_y0, mgmt_y1 = 0.0, gh_len
            if mgmt_side == "east":
                gh_x0, gh_x1 = 0.0, gh_w
                mgmt_x0, mgmt_x1 = gh_w, total_w
            else:  # west
                mgmt_x0, mgmt_x1 = 0.0, mgmt_w
                gh_x0, gh_x1 = mgmt_w, total_w

    # 중앙 복도 폭이 재배동 길이의 36%를 넘지 않도록 도면 기하 안전장치 (재배동 gh_y0~gh_y1 기준)
    corr_w = min(corridor_w_m * scale, gh_len * 0.36)
    zone_h = (gh_len - corr_w) / 2.0
    corr_y0 = gh_y0 + zone_h
    corr_y1 = corr_y0 + corr_w

    # X/Y 그리드 좌표를 먼저 계산해 다연동(예: 26연동×8m=208m)에서도 겹침 없는 스케일 산정
    x_grid_raw: list[float] = [0.0, total_w, mgmt_x0, mgmt_x1]
    for i in range(frame_spans + 1):
        x_grid_raw.append(gh_x0 + i * span_mm)
    if yard_box is not None and yard_extends_x:
        x_grid_raw.extend([yard_box[0], yard_box[2]])
    x_grid_coords = sorted({round(v, 3) for v in x_grid_raw})

    y_grid_raw: list[float] = [0.0, total_len, gh_y0, corr_y0, corr_y1, gh_y1, mgmt_y0, mgmt_y1]
    if yard_box is not None and yard_extends_y:
        y_grid_raw.extend([yard_box[1], yard_box[3]])
    y_grid_coords = sorted({round(v, 3) for v in y_grid_raw})
    gh_y_grid_coords = [gh_y0, corr_y0, corr_y1, gh_y1]

    def _find_nearest_idx(coords: list[float], target: float) -> int:
        return min(range(len(coords)), key=lambda idx: abs(coords[idx] - target))

    corr_y_pair_idx = (
        _find_nearest_idx(y_grid_coords, corr_y0),
        _find_nearest_idx(y_grid_coords, corr_y1),
    )

    min_x_gap = (
        min(x_grid_coords[i + 1] - x_grid_coords[i] for i in range(len(x_grid_coords) - 1))
        if len(x_grid_coords) >= 2
        else span_mm
    )

    # 도면 크기 비례 텍스트/기호 기준 스케일 (다연동 시 버블·치수 겹침 방지 클램프 포함)
    ref_dim = max(total_w, total_len, 24000.0)
    txt_sm = max(320.0, min(ref_dim * 0.011, 2400.0))
    txt_md = max(460.0, min(ref_dim * 0.015, 3200.0))
    txt_lg = max(680.0, min(ref_dim * 0.022, 4600.0))
    bubble_r = min(max(650.0, ref_dim * 0.016), max(400.0, min_x_gap * 0.36))
    bubble_txt_h = min(txt_sm * 0.90, bubble_r * 0.72)
    dim_step = max(1450.0, ref_dim * 0.042)
    grid_ext = max(1100.0, ref_dim * 0.032)

    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 4  # Millimeters
    doc.header["$MEASUREMENT"] = 1  # Metric
    msp = doc.modelspace()

    # Standard 텍스트 스타일 안전 설정 (CAD/Matplotlib 호환)
    try:
        if "Standard" in doc.styles:
            std_style = doc.styles.get("Standard")
            std_style.dxf.font = "Arial.ttf"
    except Exception:
        pass

    # 사용 가능한 선종 확인
    center_lt = "CENTER" if "CENTER" in doc.linetypes else "DASHED"
    dashed_lt = "DASHED" if "DASHED" in doc.linetypes else "CONTINUOUS"

    # 고정 6개 레이어 정의 (ACI 색상 & 선종 · 건축 도면 세선화 기준 lineweight 1/100 mm)
    layer_specs = [
        ("A-GRID", 8, center_lt, 5),
        ("A-DIM", 1, "CONTINUOUS", 9),
        ("A-WALL", 7, "CONTINUOUS", 20),
        ("S-BRAC", 5, dashed_lt, 9),
        ("M-TANK", 3, "CONTINUOUS", 13),
        ("G-TEXT", 7, "CONTINUOUS", 13),
    ]
    for lname, color_aci, ltype, lw in layer_specs:
        if lname in doc.layers:
            layer_obj = doc.layers.get(lname)
            layer_obj.dxf.color = color_aci
            layer_obj.dxf.linetype = ltype
            try:
                layer_obj.dxf.lineweight = lw
            except Exception:
                pass
        else:
            layer_obj = doc.layers.add(lname, color=color_aci, linetype=ltype)
            try:
                layer_obj.dxf.lineweight = lw
            except Exception:
                pass

    # 내부 도면 헬퍼
    def _add_rect(x0: float, y0: float, x1: float, y1: float, layer: str, close: bool = True) -> None:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        msp.add_lwpolyline(pts, close=close, dxfattribs={"layer": layer})

    def _add_text_centered(text: str, cx: float, cy: float, height: float, layer: str, rotation: float = 0.0) -> None:
        ent = msp.add_text(
            text,
            dxfattribs={
                "layer": layer,
                "height": height,
                "rotation": rotation,
            },
        )
        ent.dxf.insert = (cx, cy)
        ent.dxf.align_point = (cx, cy)
        ent.dxf.halign = 1  # CENTER
        ent.dxf.valign = 2  # MIDDLE

    def _add_text_left(text: str, x: float, y: float, height: float, layer: str) -> None:
        ent = msp.add_text(
            text,
            dxfattribs={
                "layer": layer,
                "height": height,
            },
        )
        ent.dxf.insert = (x, y)

    def _add_h_dim(
        x0: float,
        x1: float,
        y_ref: float,
        y_dim: float,
        label: str,
        text_h: float | None = None,
    ) -> None:
        th_val = float(text_h) if text_h is not None else txt_sm
        tick = max(180.0, th_val * 0.45)
        ext_dir = -1.0 if y_dim < y_ref else 1.0
        msp.add_line((x0, y_ref), (x0, y_dim + ext_dir * tick * 0.6), dxfattribs={"layer": "A-DIM"})
        msp.add_line((x1, y_ref), (x1, y_dim + ext_dir * tick * 0.6), dxfattribs={"layer": "A-DIM"})
        msp.add_line((x0 - tick * 0.5, y_dim), (x1 + tick * 0.5, y_dim), dxfattribs={"layer": "A-DIM"})
        # 건축 사선 틱 마크
        msp.add_line((x0 - tick * 0.6, y_dim - tick * 0.6), (x0 + tick * 0.6, y_dim + tick * 0.6), dxfattribs={"layer": "A-DIM"})
        msp.add_line((x1 - tick * 0.6, y_dim - tick * 0.6), (x1 + tick * 0.6, y_dim + tick * 0.6), dxfattribs={"layer": "A-DIM"})
        txt_y = (y_dim - th_val * 0.85) if y_dim < y_ref else (y_dim + th_val * 0.72)
        _add_text_centered(label, (x0 + x1) * 0.5, txt_y, th_val, "A-DIM")

    def _add_v_dim(
        y0: float,
        y1: float,
        x_ref: float,
        x_dim: float,
        label: str,
        text_side: str = "left",
        text_h: float | None = None,
        offset_mult: float = 1.15,
    ) -> None:
        th_val = float(text_h) if text_h is not None else txt_sm
        tick = max(180.0, th_val * 0.45)
        ext_dir = -1.0 if x_dim < x_ref else 1.0
        msp.add_line((x_ref, y0), (x_dim + ext_dir * tick * 0.6, y0), dxfattribs={"layer": "A-DIM"})
        msp.add_line((x_ref, y1), (x_dim + ext_dir * tick * 0.6, y1), dxfattribs={"layer": "A-DIM"})
        msp.add_line((x_dim, y0 - tick * 0.5), (x_dim, y1 + tick * 0.5), dxfattribs={"layer": "A-DIM"})
        msp.add_line((x_dim - tick * 0.6, y0 - tick * 0.6), (x_dim + tick * 0.6, y0 + tick * 0.6), dxfattribs={"layer": "A-DIM"})
        msp.add_line((x_dim - tick * 0.6, y1 - tick * 0.6), (x_dim + tick * 0.6, y1 + tick * 0.6), dxfattribs={"layer": "A-DIM"})
        offset = -th_val * offset_mult if text_side == "left" else th_val * offset_mult
        _add_text_centered(label, x_dim + offset, (y0 + y1) * 0.5, th_val, "A-DIM", rotation=90.0)

    def _clamp_box_text_h(text: str, box_w: float, base_h: float) -> float:
        max_h = (max(box_w, 200.0) * 0.75) / max(len(text.strip()) * 1.15, 2.0)
        return max(min(120.0, max_h), min(base_h, max_h))

    def _fmt_m_short(val_m: float) -> str:
        return f"{val_m:.0f}m" if abs(val_m - round(val_m)) < 0.05 else f"{val_m:.1f}m"

    # -----------------------------------------------------------------------
    # 1. A-GRID: X/Y 그리드선 및 그리드 버블 (X1~Xn, Y1~Ym)
    # -----------------------------------------------------------------------
    has_3_left_dims = is_vertical_layout or yard_extends_y
    top_bubble_y = (
        total_len + dim_step * 2.75 + bubble_r
        if is_vertical_layout
        else total_len + dim_step * 3.65 + bubble_r
    )
    left_bubble_x = (
        -dim_step * 3.95 - bubble_r
        if has_3_left_dims
        else -dim_step * 2.85 - bubble_r
    )

    for idx, gx in enumerate(x_grid_coords, start=1):
        msp.add_line(
            (gx, -grid_ext),
            (gx, top_bubble_y - bubble_r),
            dxfattribs={"layer": "A-GRID"},
        )
        msp.add_circle((gx, top_bubble_y), radius=bubble_r, dxfattribs={"layer": "A-GRID"})
        _add_text_centered(f"X{idx}", gx, top_bubble_y, bubble_txt_h, "A-GRID")

    # 좌측 중앙 복도 인접 Y 그리드 버블(Y2/Y3 또는 south의 Y3/Y4): 폭이 좁아 겹칠 경우 상하 오프셋 + 꺾임선 처리
    y_bubble_ys = list(y_grid_coords)
    min_y_bubble_gap = bubble_r * 2.45
    c0_idx, c1_idx = corr_y_pair_idx
    if len(y_bubble_ys) > c1_idx and (y_bubble_ys[c1_idx] - y_bubble_ys[c0_idx]) < min_y_bubble_gap:
        shift_y = (min_y_bubble_gap - (y_bubble_ys[c1_idx] - y_bubble_ys[c0_idx])) * 0.5
        low_bound = y_bubble_ys[c0_idx - 1] + min_y_bubble_gap * 0.75
        high_bound = y_bubble_ys[c1_idx + 1] - min_y_bubble_gap * 0.75
        y_bubble_ys[c0_idx] = max(low_bound, y_bubble_ys[c0_idx] - shift_y)
        y_bubble_ys[c1_idx] = min(high_bound, y_bubble_ys[c1_idx] + shift_y)

    jog_x = left_bubble_x + bubble_r + max(grid_ext * 0.45, bubble_r * 0.85)
    for idx, (gy, by) in enumerate(zip(y_grid_coords, y_bubble_ys), start=1):
        if abs(by - gy) > 1e-3:
            msp.add_line(
                (left_bubble_x + bubble_r, by),
                (jog_x, gy),
                dxfattribs={"layer": "A-GRID"},
            )
            msp.add_line(
                (jog_x, gy),
                (total_w + grid_ext, gy),
                dxfattribs={"layer": "A-GRID"},
            )
        else:
            msp.add_line(
                (left_bubble_x + bubble_r, gy),
                (total_w + grid_ext, gy),
                dxfattribs={"layer": "A-GRID"},
            )
        msp.add_circle((left_bubble_x, by), radius=bubble_r, dxfattribs={"layer": "A-GRID"})
        _add_text_centered(f"Y{idx}", left_bubble_x, by, bubble_txt_h, "A-GRID")

    # -----------------------------------------------------------------------
    # 2. A-DIM: 상단 치수선 & 좌측 치수선
    # -----------------------------------------------------------------------
    dim_y1 = total_len + dim_step * 0.95
    dim_y2 = total_len + dim_step * 1.95
    dim_y3 = total_len + dim_step * 2.95

    # 상단 1단: 스팬 간격 (+ east/west 시 관리동 폭)
    # 다연동(>6스팬) 시 모든 스팬 치수 틱은 유지하되 대표 1스팬(8,000) + 중앙 합산(8,000 × N = 합계)으로 표기해 겹침 원천 방지
    if frame_spans > 6:
        tick_1 = max(180.0, txt_sm * 0.38)
        rep_txt_h = min(txt_sm * 0.72, max(280.0, span_mm * 0.17))
        msp.add_line((gh_x0 - tick_1 * 0.5, dim_y1), (gh_x1 + tick_1 * 0.5, dim_y1), dxfattribs={"layer": "A-DIM"})
        for s_i in range(frame_spans + 1):
            gx_i = gh_x0 + s_i * span_mm
            msp.add_line((gx_i, total_len), (gx_i, dim_y1 + tick_1 * 0.6), dxfattribs={"layer": "A-DIM"})
            msp.add_line(
                (gx_i - tick_1 * 0.6, dim_y1 - tick_1 * 0.6),
                (gx_i + tick_1 * 0.6, dim_y1 + tick_1 * 0.6),
                dxfattribs={"layer": "A-DIM"},
            )
        _add_text_centered(
            f"{span_mm:,.0f}",
            gh_x0 + span_mm * 0.5,
            dim_y1 + rep_txt_h * 0.78,
            rep_txt_h,
            "A-DIM",
        )
        _add_text_centered(
            f"{span_mm:,.0f} × {frame_spans} = {gh_w:,.0f}",
            (gh_x0 + gh_x1) * 0.5,
            dim_y1 + txt_sm * 0.68,
            txt_sm * 0.86,
            "A-DIM",
        )
        if not is_vertical_layout:
            _add_h_dim(mgmt_x0, mgmt_x1, total_len, dim_y1, f"{mgmt_w:,.0f}", text_h=txt_sm * 0.86)
            if yard_box is not None and yard_extends_x:
                _add_h_dim(yard_box[0], yard_box[2], total_len, dim_y1, f"{yard_w:,.0f}", text_h=txt_sm * 0.86)
    else:
        for i in range(len(x_grid_coords) - 1):
            xa, xb = x_grid_coords[i], x_grid_coords[i + 1]
            seg_mm = xb - xa
            seg_txt_h = min(txt_sm * 0.90, max(280.0, seg_mm * 0.17))
            _add_h_dim(xa, xb, total_len, dim_y1, f"{seg_mm:,.0f}", text_h=seg_txt_h)

    if is_vertical_layout:
        # 상단 2단: 전체 폭 (= 재배동 폭)
        _add_h_dim(0.0, total_w, total_len, dim_y2, f"전체 폭 {total_w:,.0f} ({total_w / scale:.1f}m)")
    else:
        # 상단 2단: 재배동 + 관리동 (+ 옥외 야드) — 인접 치수 문구 겹침 방지
        gh_dim_lbl = f"재배동 {gh_w:,.0f} ({gh_w / scale:.1f}m)"
        _add_h_dim(gh_x0, gh_x1, total_len, dim_y2, gh_dim_lbl, text_h=_clamp_box_text_h(gh_dim_lbl, gh_w, txt_sm))
        mgmt_dim_lbl = f"관리동 {_fmt_m_short(mgmt_w / scale)}"
        _add_h_dim(
            mgmt_x0,
            mgmt_x1,
            total_len,
            dim_y2,
            mgmt_dim_lbl,
            text_h=_clamp_box_text_h(mgmt_dim_lbl, mgmt_w, txt_sm * 0.86),
        )
        if yard_box is not None and yard_extends_x:
            yard_dim_lbl = f"야드 {_fmt_m_short(yard_w / scale)}"
            _add_h_dim(
                yard_box[0],
                yard_box[2],
                total_len,
                dim_y2,
                yard_dim_lbl,
                text_h=_clamp_box_text_h(yard_dim_lbl, yard_w, txt_sm * 0.84),
            )
        # 상단 3단: 전체 폭
        _add_h_dim(0.0, total_w, total_len, dim_y3, f"전체 폭 {total_w:,.0f} ({total_w / scale:.1f}m)")

    # 좌측 1단: 재배동 내 하부/상부 재배구역(좌측) · 중앙 복도(우측 분리) (+ north/south 관리동 깊이 / 옥외 야드 깊이)
    dim_x1 = -dim_step * 0.98
    dim_x2 = -dim_step * 2.12
    dim_x3 = -dim_step * 3.22

    _add_v_dim(gh_y0, corr_y0, 0.0, dim_x1, f"하부 {zone_h:,.0f}", text_side="left", offset_mult=1.18)
    _add_v_dim(
        corr_y0,
        corr_y1,
        0.0,
        dim_x1,
        f"복도 {corr_w:,.0f}",
        text_side="right",
        text_h=txt_sm * 0.72,
        offset_mult=1.22,
    )
    _add_v_dim(corr_y1, gh_y1, 0.0, dim_x1, f"상부 {zone_h:,.0f}", text_side="left", offset_mult=1.18)

    if is_vertical_layout:
        _add_v_dim(mgmt_y0, mgmt_y1, 0.0, dim_x1, f"관리동 {mgmt_d:,.0f}", text_side="left", offset_mult=1.18)
    if yard_box is not None and yard_extends_y:
        _add_v_dim(yard_box[1], yard_box[3], 0.0, dim_x1, f"옥외 야드 {yard_w:,.0f}", text_side="left", offset_mult=1.18)

    if has_3_left_dims:
        # 좌측 2단: 재배동 길이 (+ 관리동 깊이 / 옥외 야드 깊이)
        _add_v_dim(
            gh_y0,
            gh_y1,
            0.0,
            dim_x2,
            f"재배동 {gh_len:,.0f} ({gh_len / scale:.1f}m)",
            text_side="left",
            offset_mult=1.18,
        )
        if is_vertical_layout:
            _add_v_dim(
                mgmt_y0,
                mgmt_y1,
                0.0,
                dim_x2,
                f"관리동 {mgmt_d:,.0f} ({mgmt_d / scale:.1f}m)",
                text_side="left",
                offset_mult=1.18,
            )
        if yard_box is not None and yard_extends_y:
            _add_v_dim(
                yard_box[1],
                yard_box[3],
                0.0,
                dim_x2,
                f"옥외 야드 {yard_w:,.0f} ({yard_w / scale:.1f}m)",
                text_side="left",
                offset_mult=1.18,
            )
        # 좌측 3단: 전체 길이
        _add_v_dim(
            0.0,
            total_len,
            0.0,
            dim_x3,
            f"전체 길이 {total_len:,.0f} ({total_len / scale:.1f}m)",
            text_side="left",
            offset_mult=1.18,
        )
    else:
        # 좌측 2단: 전체 길이
        _add_v_dim(
            0.0,
            total_len,
            0.0,
            dim_x2,
            f"전체 길이 {total_len:,.0f} ({total_len / scale:.1f}m)",
            text_side="left",
            offset_mult=1.18,
        )

    # -----------------------------------------------------------------------
    # 3. A-WALL: 재배동 외곽선, 관리동 외곽선, 중앙 복도, 북측 단열벽
    # -----------------------------------------------------------------------
    wall_t = max(180.0, ref_dim * 0.005)
    # 재배동 외곽 (이중선)
    _add_rect(gh_x0, gh_y0, gh_x1, gh_y1, "A-WALL")
    _add_rect(gh_x0 + wall_t, gh_y0 + wall_t, gh_x1 - wall_t, gh_y1 - wall_t, "A-WALL")

    # 관리동 외곽 (이중선)
    _add_rect(mgmt_x0, mgmt_y0, mgmt_x1, mgmt_y1, "A-WALL")
    _add_rect(mgmt_x0 + wall_t, mgmt_y0 + wall_t, mgmt_x1 - wall_t, mgmt_y1 - wall_t, "A-WALL")

    # 중앙 복도 (Corridor) — 재배동(gh_y0~gh_y1) 내부 기준
    msp.add_line((gh_x0, corr_y0), (gh_x1, corr_y0), dxfattribs={"layer": "A-WALL"})
    msp.add_line((gh_x0, corr_y1), (gh_x1, corr_y1), dxfattribs={"layer": "A-WALL"})
    corr_lbl = f"중앙 복도 (Corridor · W={corridor_w_m:.1f}m)"
    _add_text_centered(
        corr_lbl,
        (gh_x0 + gh_x1) * 0.5,
        (corr_y0 + corr_y1) * 0.5,
        _clamp_box_text_h(corr_lbl, gh_w, txt_md * 0.92),
        "G-TEXT",
    )
    top_zone_lbl = f"상부 재배구역 ({frame_spans}연동 × {span_m:.1f}m)"
    _add_text_centered(
        top_zone_lbl,
        (gh_x0 + gh_x1) * 0.5,
        (corr_y1 + gh_y1) * 0.5,
        _clamp_box_text_h(top_zone_lbl, gh_w, txt_md * 0.88),
        "G-TEXT",
    )
    bot_zone_lbl = f"하부 재배구역 ({frame_spans}연동 × {span_m:.1f}m)"
    _add_text_centered(
        bot_zone_lbl,
        (gh_x0 + gh_x1) * 0.5,
        (gh_y0 + corr_y0) * 0.5,
        _clamp_box_text_h(bot_zone_lbl, gh_w, txt_md * 0.88),
        "G-TEXT",
    )

    # 재배동 기둥 마커 (스팬 경계 × 재배동 Y 그리드)
    col_half = max(140.0, wall_t * 0.75)
    for i in range(frame_spans + 1):
        cx = gh_x0 + i * span_mm
        for cy in gh_y_grid_coords:
            _add_rect(cx - col_half, cy - col_half, cx + col_half, cy + col_half, "A-WALL")

    # 북측 100mm 우레탄 판넬 단열벽 강조 (건물 최상단 북측 외벽 기준 굵은 이중선 + 사선 해치)
    if north_is_urethane:
        bldg_n_x0 = min(gh_x0, mgmt_x0)
        bldg_n_x1 = max(gh_x1, mgmt_x1)
        bldg_n_y = max(gh_y1, mgmt_y1)
        bldg_n_w = max(bldg_n_x1 - bldg_n_x0, 1000.0)
        ins_t = max(380.0, wall_t * 2.2)
        _add_rect(bldg_n_x0, bldg_n_y, bldg_n_x1, bldg_n_y + ins_t, "A-WALL")
        hatch_step = max(900.0, bldg_n_w / 36.0)
        hx = bldg_n_x0
        while hx + hatch_step <= bldg_n_x1 + 1e-3:
            msp.add_line(
                (hx, bldg_n_y),
                (min(hx + hatch_step * 0.7, bldg_n_x1), bldg_n_y + ins_t),
                dxfattribs={"layer": "A-WALL"},
            )
            hx += hatch_step
        _add_text_centered(
            "북측 단열벽 (우레탄 판넬 100mm)",
            (bldg_n_x0 + bldg_n_x1) * 0.5,
            bldg_n_y + ins_t + txt_sm * 0.55,
            txt_sm * 0.88,
            "G-TEXT",
        )

    # -----------------------------------------------------------------------
    # 4. S-BRAC: 스팬 내부 행잉거터(점선) & 좌/우 외곽 베이 X-가새(점선)
    # -----------------------------------------------------------------------
    for s_idx in range(frame_spans):
        sx0 = gh_x0 + s_idx * span_mm
        # 스팬당 벤로 행잉거터/서브거터 개념 점선 2열 (재배동 gh_y0~gh_y1 기준)
        for frac in (0.33, 0.67):
            gx = sx0 + span_mm * frac
            msp.add_line((gx, gh_y0 + wall_t), (gx, corr_y0), dxfattribs={"layer": "S-BRAC"})
            msp.add_line((gx, corr_y1), (gx, gh_y1 - wall_t), dxfattribs={"layer": "S-BRAC"})

    # 좌/우 외곽 베이 X-가새 (하부·상부 재배구역 각 양끝 베이)
    outer_span_indices = [0] if frame_spans == 1 else [0, frame_spans - 1]
    br_bay_h = min(section_bay_m * scale, zone_h * 0.85)
    for s_idx in outer_span_indices:
        bx0 = gh_x0 + s_idx * span_mm
        bx1 = bx0 + span_mm
        # 재배동 남측 외곽 베이 X-가새
        msp.add_line((bx0, gh_y0), (bx1, gh_y0 + br_bay_h), dxfattribs={"layer": "S-BRAC"})
        msp.add_line((bx1, gh_y0), (bx0, gh_y0 + br_bay_h), dxfattribs={"layer": "S-BRAC"})
        # 재배동 북측 외곽 베이 X-가새
        msp.add_line((bx0, gh_y1 - br_bay_h), (bx1, gh_y1), dxfattribs={"layer": "S-BRAC"})
        msp.add_line((bx1, gh_y1 - br_bay_h), (bx0, gh_y1), dxfattribs={"layer": "S-BRAC"})

    # -----------------------------------------------------------------------
    # 5. M-TANK: 설비 탱크 원형 배치 (관리동 내부 또는 옥외 유틸리티 야드) & 관리동 참고 실 구획
    # -----------------------------------------------------------------------
    mgmt_box_w = max(mgmt_x1 - mgmt_x0, 1000.0)
    mgmt_box_h = max(mgmt_y1 - mgmt_y0, 1000.0)
    pad = max(450.0, min(mgmt_box_w, mgmt_box_h) * 0.035)
    in_x0 = mgmt_x0 + pad
    in_x1 = mgmt_x1 - pad
    in_y0 = mgmt_y0 + pad
    in_y1 = mgmt_y1 - pad
    in_w = max(in_x1 - in_x0, 1000.0)
    in_h = max(in_y1 - in_y0, 1000.0)

    if has_outdoor_yard and yard_box is not None:
        # 옥외 유틸리티 야드: 탱크는 옥외 야드에 배치하고, 관리동 내부 전체는 실 구획으로 활용
        yx0, yy0, yx1, yy1 = yard_box
        yw_box = max(yx1 - yx0, 1000.0)
        yh_box = max(yy1 - yy0, 1000.0)
        ypad = max(450.0, min(yw_box, yh_box) * 0.04)
        _add_rect(yx0, yy0, yx1, yy1, "M-TANK")
        _add_rect(yx0 + ypad * 0.5, yy0 + ypad * 0.5, yx1 - ypad * 0.5, yy1 - ypad * 0.5, "M-TANK")

        yard_hdr_str = f"옥외 유틸리티 야드 (W={_fmt_m_short(yard_width_m)})"
        yard_lbl_h = _clamp_box_text_h(
            yard_hdr_str,
            yw_box,
            min(txt_sm * 0.78, max(240.0, min(yw_box, yh_box) * 0.06)),
        )
        _add_text_centered(
            yard_hdr_str,
            (yx0 + yx1) * 0.5,
            yy1 - ypad * 0.5 - yard_lbl_h * 1.05,
            yard_lbl_h,
            "G-TEXT",
        )
        tank_box = (
            yx0 + ypad,
            yy0 + ypad,
            yx1 - ypad,
            max(yy0 + ypad + 800.0, yy1 - ypad - yard_lbl_h * 2.1),
        )
        room_box = (in_x0, in_y0, in_x1, in_y1)
    else:
        # 관리동 내부 배치: 관리동 종횡비에 따라 설비 탱크 구역과 참고 실 구획을 겹침 없이 분할
        if in_w >= in_h * 1.15:
            # 가로로 넓은 경우: 좌측 64% 탱크 구역 / 우측 36% 참고 실 구획
            split_x = in_x0 + in_w * 0.64
            tank_box = (in_x0, in_y0, split_x - pad * 0.4, in_y1)
            room_box = (split_x + pad * 0.4, in_y0, in_x1, in_y1)
        else:
            # 세로로 길거나 정사각형: 상단 60% 탱크 구역 / 하단 40% 참고 실 구획
            split_y = in_y0 + in_h * 0.40
            room_box = (in_x0, in_y0, in_x1, split_y - pad * 0.4)
            tank_box = (in_x0, split_y + pad * 0.4, in_x1, in_y1)

    tx0, ty0, tx1, ty1 = tank_box
    tw = max(tx1 - tx0, 800.0)
    th = max(ty1 - ty0, 800.0)
    _add_rect(tx0, ty0, tx1, ty1, "M-TANK")

    # 탱크 구역: 원 내부에는 짧은 기호(T1/T2/W1/W2)만 표기하고, 명칭·규격은 우측 표제란 범례로 분리
    per_raw_m3 = raw_m3 / float(max(raw_cnt, 1))
    raw_draw_cnt = min(raw_cnt, 2)
    if buffer_tank_config == "combined":
        tank_legend_lines: list[str] = [
            f"T1: 냉·온수 겸용조 Ø{combined_dia_m:.1f}m",
        ]
    else:
        tank_legend_lines = [
            f"T1: 냉수축냉조 Ø{cold_dia_m:.1f}m",
            f"T2: 온수축열조 Ø{hot_dia_m:.1f}m",
        ]
    if raw_draw_cnt >= 2:
        tank_legend_lines.append(f"W1/W2: 원수 #1/#2 {per_raw_m3:.0f}m³")
    else:
        tank_legend_lines.append(f"W1: 원수 #1 {per_raw_m3:.0f}m³")

    def _draw_tank(
        cx: float,
        cy: float,
        cell_w: float,
        cell_h: float,
        real_dia_m: float,
        code: str,
    ) -> None:
        real_r = (real_dia_m * scale) * 0.5
        max_r = max(250.0, min(cell_w, cell_h) * 0.38)
        scaled_down = real_r > max_r
        r_draw = max_r if scaled_down else max(real_r, min(cell_w, cell_h) * 0.14)
        msp.add_circle((cx, cy), radius=r_draw, dxfattribs={"layer": "M-TANK"})
        msp.add_circle((cx, cy), radius=r_draw * 0.88, dxfattribs={"layer": "M-TANK"})
        # 중심 십자선
        cr = r_draw * 0.22
        msp.add_line((cx - cr, cy), (cx + cr, cy), dxfattribs={"layer": "M-TANK"})
        msp.add_line((cx, cy - cr), (cx, cy + cr), dxfattribs={"layer": "M-TANK"})

        # 원 내부에는 짧은 기호(T1, T2, W1, W2)만 중앙 표기
        lbl_h = _clamp_box_text_h(
            code,
            r_draw * 1.65,
            min(txt_sm * 0.85, max(160.0, r_draw * 0.52)),
        )
        _add_text_centered(code, cx, cy, lbl_h, "G-TEXT")

    if (tw / max(th, 1.0)) < 0.6:
        # 세로로 긴 좁은 옥외 야드(tw/th < 0.6): 탱크 겹침 방지를 위해 1열 세로 적층 배치
        if buffer_tank_config == "combined":
            v_tanks: list[tuple[str, float]] = [("T1", combined_dia_m)]
        else:
            v_tanks = [("T1", cold_dia_m), ("T2", hot_dia_m)]
        for r_i in range(raw_draw_cnt):
            v_tanks.append((f"W{r_i + 1}", raw_dia_m))
        slot_h = th / float(max(len(v_tanks), 1))
        cx_center = tx0 + tw * 0.5
        for idx_t, (t_code, t_dia_m) in enumerate(v_tanks):
            cy_slot = ty1 - slot_h * (idx_t + 0.5)
            _draw_tank(cx_center, cy_slot, tw, slot_h, t_dia_m, t_code)
    elif buffer_tank_config == "combined":
        if tw >= th:
            # 2열 가로 배치: 좌측 겸용조(T1) / 우측 원수(W1~W2)
            col_w = tw * 0.5
            _draw_tank(tx0 + col_w * 0.5, ty0 + th * 0.5, col_w, th, combined_dia_m, "T1")
            sub_h = th / float(raw_draw_cnt)
            for r_i in range(raw_draw_cnt):
                cy = ty1 - sub_h * (r_i + 0.5)
                _draw_tank(tx0 + col_w * 1.5, cy, col_w, sub_h, raw_dia_m, f"W{r_i + 1}")
        else:
            # 2행 세로 배치: 상단 겸용조(T1) / 하단 원수(W1~W2)
            half_h = th * 0.5
            _draw_tank(tx0 + tw * 0.5, ty0 + half_h * 1.5, tw, half_h, combined_dia_m, "T1")
            sub_w = tw / float(raw_draw_cnt)
            for r_i in range(raw_draw_cnt):
                cx = tx0 + sub_w * (r_i + 0.5)
                _draw_tank(cx, ty0 + half_h * 0.5, sub_w, half_h, raw_dia_m, f"W{r_i + 1}")
    elif tw >= th:
        # 3열 가로 배치 (분리형: T1 냉수 / T2 온수 / W1~W2 원수)
        col_w = tw / 3.0
        _draw_tank(tx0 + col_w * 0.5, ty0 + th * 0.5, col_w, th, cold_dia_m, "T1")
        _draw_tank(tx0 + col_w * 1.5, ty0 + th * 0.5, col_w, th, hot_dia_m, "T2")
        sub_h = th / float(raw_draw_cnt)
        for r_i in range(raw_draw_cnt):
            cy = ty1 - sub_h * (r_i + 0.5)
            _draw_tank(tx0 + col_w * 2.5, cy, col_w, sub_h, raw_dia_m, f"W{r_i + 1}")
    else:
        # 2행 배치 (분리형: 상단 T1/T2, 하단 W1~W2)
        half_h = th * 0.5
        half_w = tw * 0.5
        _draw_tank(tx0 + half_w * 0.5, ty0 + half_h * 1.5, half_w, half_h, cold_dia_m, "T1")
        _draw_tank(tx0 + half_w * 1.5, ty0 + half_h * 1.5, half_w, half_h, hot_dia_m, "T2")
        sub_w = tw / float(raw_draw_cnt)
        for r_i in range(raw_draw_cnt):
            cx = tx0 + sub_w * (r_i + 0.5)
            _draw_tank(cx, ty0 + half_h * 0.5, sub_w, half_h, raw_dia_m, f"W{r_i + 1}")

    # 관리동 참고 실 구획 (사무실 / 제어실 / 저온저장고 / 선별·포장 / 화장실)
    rx0, ry0, rx1, ry1 = room_box
    rw = max(rx1 - rx0, 800.0)
    rh = max(ry1 - ry0, 800.0)
    _add_rect(rx0, ry0, rx1, ry1, "M-TANK")

    def _fit_room_text_h(label: str, cell_w: float, cell_h: float) -> float:
        by_w = (max(cell_w, 200.0) * 0.75) / max(len(label.strip()) * 1.15, 2.0)
        by_h = cell_h * 0.20
        return max(min(140.0, by_w), min(txt_sm * 0.68, by_w, by_h))

    # 상단 3실(사무실, 제어실, 화장실) + 하단 2실(저온저장고, 선별/포장)
    mid_ry = ry0 + rh * 0.52
    top_rh = max(ry1 - mid_ry, 400.0)
    bot_rh = max(mid_ry - ry0, 400.0)
    msp.add_line((rx0, mid_ry), (rx1, mid_ry), dxfattribs={"layer": "M-TANK"})
    # 상단 분할
    top_x1 = rx0 + rw * 0.40
    top_x2 = rx0 + rw * 0.76
    msp.add_line((top_x1, mid_ry), (top_x1, ry1), dxfattribs={"layer": "M-TANK"})
    msp.add_line((top_x2, mid_ry), (top_x2, ry1), dxfattribs={"layer": "M-TANK"})
    _add_text_centered("사무실", (rx0 + top_x1) * 0.5, (mid_ry + ry1) * 0.5, _fit_room_text_h("사무실", top_x1 - rx0, top_rh), "G-TEXT")
    _add_text_centered("제어실", (top_x1 + top_x2) * 0.5, (mid_ry + ry1) * 0.5, _fit_room_text_h("제어실", top_x2 - top_x1, top_rh), "G-TEXT")
    _add_text_centered("화장실", (top_x2 + rx1) * 0.5, (mid_ry + ry1) * 0.5, _fit_room_text_h("화장실", rx1 - top_x2, top_rh), "G-TEXT")
    # 하단 분할
    bot_x1 = rx0 + rw * 0.45
    msp.add_line((bot_x1, ry0), (bot_x1, mid_ry), dxfattribs={"layer": "M-TANK"})
    bot_cy = ry0 + bot_rh * 0.56
    _add_text_centered("저온저장고", (rx0 + bot_x1) * 0.5, bot_cy, _fit_room_text_h("저온저장고", bot_x1 - rx0, bot_rh), "G-TEXT")
    _add_text_centered("선별/포장", (bot_x1 + rx1) * 0.5, bot_cy, _fit_room_text_h("선별/포장", rx1 - bot_x1, bot_rh), "G-TEXT")
    foot_lbl = "관리동 참고 구획 (실 배치 예시)"
    foot_h = _fit_room_text_h(foot_lbl, rw, rh * 0.35)
    _add_text_centered(
        foot_lbl,
        (rx0 + rx1) * 0.5,
        ry0 + foot_h * 1.15,
        min(foot_h, txt_sm * 0.52),
        "G-TEXT",
    )

    # 평면도 제목
    plan_title_y = -grid_ext - txt_lg * 1.15
    _add_text_centered(
        "1층 평면도 (1F FLOOR PLAN)   UNIT: mm",
        total_w * 0.5,
        plan_title_y,
        txt_lg * 0.9,
        "G-TEXT",
    )

    # -----------------------------------------------------------------------
    # 6. 남측 입면도 (South Elevation) — 평면도 하단 동일 X좌표 정렬
    # -----------------------------------------------------------------------
    elev_gap = max(5500.0, total_h * 1.15, ref_dim * 0.14)
    elev_y0 = plan_title_y - elev_gap - total_h
    sl_y = elev_y0 + eave_h
    rl_y = elev_y0 + total_h

    # 레벨 기준선 (GL ±0, SL +측고, RL +총고) — GL·SL은 각 기준선 아래쪽, RL은 마루선 위쪽으로 완전 분리
    elev_txt_h = min(txt_sm * 0.72, max(350.0, eave_h * 0.22))
    lv_left = left_bubble_x
    lv_right = total_w + grid_ext * 1.2
    msp.add_line((lv_left, elev_y0), (lv_right, elev_y0), dxfattribs={"layer": "A-WALL"})
    msp.add_line((lv_left, sl_y), (lv_right, sl_y), dxfattribs={"layer": "A-GRID"})
    msp.add_line((lv_left, rl_y), (lv_right, rl_y), dxfattribs={"layer": "A-GRID"})

    _add_text_left("GL ±0", lv_left, elev_y0 - elev_txt_h * 1.45, elev_txt_h, "G-TEXT")
    _add_text_left(f"SL +{eave_h_m:.2f}m", lv_left, sl_y - elev_txt_h * 1.55, elev_txt_h, "G-TEXT")
    _add_text_left(f"RL +{eave_h_m + roof_h_m:.2f}m", lv_left, rl_y + elev_txt_h * 0.75, elev_txt_h, "G-TEXT")

    # 재배동 남측 입면 (기둥 + Venlo 톱니 지붕 프로파일 + 외곽 X-가새)
    ridges_per_span = 3 if span_m >= 9.6 else 2
    sub_w = span_mm / float(ridges_per_span)

    for s_idx in range(frame_spans):
        sx0 = gh_x0 + s_idx * span_mm
        sx1 = sx0 + span_mm
        # 기둥선
        msp.add_line((sx0, elev_y0), (sx0, sl_y), dxfattribs={"layer": "A-WALL"})
        # 처마 수평 거터선
        msp.add_line((sx0, sl_y), (sx1, sl_y), dxfattribs={"layer": "A-WALL"})
        # Venlo 톱니 지붕선
        roof_pts: list[tuple[float, float]] = [(sx0, sl_y)]
        for r_i in range(ridges_per_span):
            rx_mid = sx0 + (r_i + 0.5) * sub_w
            rx_end = sx0 + (r_i + 1.0) * sub_w
            roof_pts.append((rx_mid, rl_y))
            roof_pts.append((rx_end, sl_y))
        msp.add_lwpolyline(roof_pts, close=False, dxfattribs={"layer": "A-WALL"})
    # 마지막 기둥
    msp.add_line((gh_x1, elev_y0), (gh_x1, sl_y), dxfattribs={"layer": "A-WALL"})

    # 입면 외곽 스팬 X-가새 (개념 점선)
    for s_idx in outer_span_indices:
        bx0 = gh_x0 + s_idx * span_mm
        bx1 = bx0 + span_mm
        msp.add_line((bx0, elev_y0), (bx1, sl_y), dxfattribs={"layer": "S-BRAC"})
        msp.add_line((bx1, elev_y0), (bx0, sl_y), dxfattribs={"layer": "S-BRAC"})

    # 관리동 남측 입면 외곽 (east/west: 재배동 옆 배치 | south: 전면 윤곽 병기 | north: 배면 배치 안내)
    mgmt_roof_y = sl_y + min(roof_h * 0.65, 800.0)
    if not is_vertical_layout:
        _add_rect(mgmt_x0, elev_y0, mgmt_x1, mgmt_roof_y, "A-WALL")
        msp.add_line((mgmt_x0, sl_y), (mgmt_x1, sl_y), dxfattribs={"layer": "A-WALL"})
        # 관리동 출입 셔터/도어 심볼
        door_w = min(4000.0, mgmt_w * 0.22)
        door_h = min(4200.0, eave_h * 0.72)
        door_cx = (mgmt_x0 + mgmt_x1) * 0.5
        _add_rect(door_cx - door_w * 0.5, elev_y0, door_cx + door_w * 0.5, elev_y0 + door_h, "A-WALL")
        _add_text_centered("관리동 입면", door_cx, elev_y0 + door_h + (mgmt_roof_y - (elev_y0 + door_h)) * 0.5, elev_txt_h, "G-TEXT")
        _add_text_centered(
            f"재배동 입면 ({frame_spans}연동 Venlo)",
            (gh_x0 + gh_x1) * 0.5,
            elev_y0 + eave_h * 0.5,
            elev_txt_h,
            "G-TEXT",
        )
        # 옥외 유틸리티 야드가 동/서측 외곽에 인접한 경우 남측 입면에도 원통 탱크 실루엣 병기
        if yard_box is not None and yard_extends_x:
            yx0_e, _, yx1_e, _ = yard_box
            yw_e = max(yx1_e - yx0_e, 1000.0)
            tank_elev_h = min(5000.0, eave_h * 0.85)
            n_sil = 2 if buffer_tank_config == "combined" else 3
            slot_w = yw_e / float(n_sil)
            for t_i in range(n_sil):
                sx_c = yx0_e + slot_w * (t_i + 0.5)
                tw_sil = slot_w * 0.62
                th_sil = tank_elev_h * (0.95 if t_i == 0 else 0.78)
                _add_rect(sx_c - tw_sil * 0.5, elev_y0, sx_c + tw_sil * 0.5, elev_y0 + th_sil, "M-TANK")
            _add_text_centered(
                "옥외 탱크 야드",
                (yx0_e + yx1_e) * 0.5,
                elev_y0 + tank_elev_h + elev_txt_h * 0.95,
                elev_txt_h * 0.86,
                "G-TEXT",
            )
    elif mgmt_side == "south":
        # 남측 관리동 전면 윤곽(파라펫 + 중앙 출입 셔터)을 재배동 벤로 지붕과 동일 X폭으로 병기
        _add_rect(mgmt_x0, elev_y0, mgmt_x1, mgmt_roof_y, "M-TANK")
        door_w = min(4800.0, total_w * 0.08)
        door_h = min(4200.0, eave_h * 0.68)
        door_cx = total_w * 0.5
        _add_rect(door_cx - door_w * 0.5, elev_y0, door_cx + door_w * 0.5, elev_y0 + door_h, "M-TANK")
        south_lbl = (
            f"전면: 옥외 야드·관리동 입면 / 배면: 재배동 ({frame_spans}연동 Venlo)"
            if (has_outdoor_yard and tank_yard_side == "adjacent")
            else f"전면: 관리동 입면 / 배면: 재배동 ({frame_spans}연동 Venlo)"
        )
        _add_text_centered(
            south_lbl,
            total_w * 0.5,
            elev_y0 + eave_h * 0.52,
            elev_txt_h,
            "G-TEXT",
        )
    else:  # north
        _add_text_centered(
            f"재배동 입면 ({frame_spans}연동 Venlo · 북측 관리동은 우측 동측 입면도 참조)",
            total_w * 0.5,
            elev_y0 + eave_h * 0.5,
            elev_txt_h,
            "G-TEXT",
        )

    # 입면 우측 높이 치수선 (측고 / 지붕고 / 총고)
    edim_x1 = total_w + dim_step * 0.95
    edim_x2 = total_w + dim_step * 1.95
    _add_v_dim(elev_y0, sl_y, total_w, edim_x1, f"측고 {eave_h:,.0f}", text_side="right", text_h=elev_txt_h * 0.9)
    _add_v_dim(elev_y0, rl_y, total_w, edim_x2, f"총고 {total_h:,.0f}", text_side="right", text_h=elev_txt_h * 0.9)

    # 남측 입면도 제목
    elev_title_y = elev_y0 - txt_lg * 1.55
    _add_text_centered(
        "남측 입면도 (SOUTH ELEVATION)   UNIT: mm",
        total_w * 0.5,
        elev_title_y,
        txt_lg * 0.9,
        "G-TEXT",
    )

    # -----------------------------------------------------------------------
    # 6-2. 동측 입면도 (East Elevation · Y축 1:1 투영) — 북측/남측 관리동·북측 야드 배치 시 필수 병기
    #      건축도면 제3각법 정투영: 평면도 우측에 Y좌표를 1:1 정렬해 관리동 측면 입면과 재배동 종단 프로파일을 표시
    # -----------------------------------------------------------------------
    show_east_elevation = bool(is_vertical_layout or yard_extends_y)
    east_right_x = total_w + dim_step * 2.5
    east_top_label_y = top_bubble_y + bubble_r

    if show_east_elevation:
        east_gap = max(7500.0, dim_step * 2.55, total_h * 1.35)
        # 좌 -> 우: RL(+총고) -> SL(+측고) -> GL(±0) (동측에서 서측을 바라본 1:1 정투영)
        east_rl_x = total_w + east_gap
        east_sl_x = east_rl_x + roof_h
        east_gl_x = east_rl_x + total_h
        mgmt_east_h = eave_h + min(roof_h * 0.65, 800.0)
        mgmt_east_top_x = east_gl_x - mgmt_east_h

        # 평면도 -> 동측 입면도 1:1 Y축 투영 보조선 (A-GRID)
        proj_y_levels: list[float] = [0.0, total_len, gh_y0, corr_y0, corr_y1, gh_y1, mgmt_y0, mgmt_y1]
        if yard_box is not None and yard_extends_y:
            proj_y_levels.extend([yard_box[1], yard_box[3]])
        for py_lvl in sorted({round(v, 3) for v in proj_y_levels}):
            msp.add_line((total_w + grid_ext, py_lvl), (east_rl_x, py_lvl), dxfattribs={"layer": "A-GRID"})

        # 동측 입면 레벨 기준선 (GL ±0, SL +측고, RL +총고)
        east_lv_bot = -grid_ext * 0.75
        east_lv_top = total_len + grid_ext * 0.95
        msp.add_line((east_gl_x, east_lv_bot), (east_gl_x, east_lv_top), dxfattribs={"layer": "A-WALL"})
        msp.add_line((east_sl_x, east_lv_bot), (east_sl_x, east_lv_top), dxfattribs={"layer": "A-GRID"})
        msp.add_line((east_rl_x, east_lv_bot), (east_rl_x, east_lv_top), dxfattribs={"layer": "A-GRID"})

        # 상단 레벨 표기 (RL / SL / GL 겹침 방지 오프셋 + 90도 회전)
        east_lvl_h = min(elev_txt_h * 0.90, max(300.0, eave_h * 0.19))
        rl_lbl_txt = f"RL +{eave_h_m + roof_h_m:.2f}m"
        sl_lbl_txt = f"SL +{eave_h_m:.2f}m"
        gl_lbl_txt = "GL ±0"
        lbl_y_rl = east_lv_top + east_lvl_h * (len(rl_lbl_txt) * 0.42 + 0.5)
        lbl_y_sl = east_lv_top + east_lvl_h * (len(sl_lbl_txt) * 0.42 + 0.5)
        lbl_y_gl = east_lv_top + east_lvl_h * (len(gl_lbl_txt) * 0.42 + 0.5)
        east_top_label_y = max(east_top_label_y, east_lv_top + east_lvl_h * (len(rl_lbl_txt) * 0.85 + 1.2))
        _add_text_centered(
            rl_lbl_txt,
            east_rl_x - max(east_lvl_h * 0.90, 320.0),
            lbl_y_rl,
            east_lvl_h,
            "G-TEXT",
            rotation=90.0,
        )
        _add_text_centered(
            sl_lbl_txt,
            east_sl_x + max(east_lvl_h * 0.90, 320.0),
            lbl_y_sl,
            east_lvl_h,
            "G-TEXT",
            rotation=90.0,
        )
        _add_text_centered(
            gl_lbl_txt,
            east_gl_x + max(east_lvl_h * 0.90, 320.0),
            lbl_y_gl,
            east_lvl_h,
            "G-TEXT",
            rotation=90.0,
        )

        # (1) 재배동 동측 입면 프로파일 (gh_y0 ~ gh_y1 · Y축 1:1 투영)
        _add_rect(east_sl_x, gh_y0, east_gl_x, gh_y1, "A-WALL")
        _add_rect(east_rl_x, gh_y0, east_sl_x, gh_y1, "A-WALL")

        # 장변 섹션 베이 기둥선 (section_bay_m 간격 · A-GRID 세선)
        bay_step_mm = max(section_bay_m * scale, 2000.0)
        n_east_bays = max(1, int(round(gh_len / bay_step_mm)))
        bay_draw_stride = 1 if n_east_bays <= 50 else max(1, int(math.ceil(n_east_bays / 50.0)))
        for b_i in range(1, n_east_bays):
            if b_i % bay_draw_stride != 0:
                continue
            by_pos = gh_y0 + b_i * (gh_len / float(n_east_bays))
            if corr_y0 + 100.0 < by_pos < corr_y1 - 100.0:
                continue
            msp.add_line((east_rl_x, by_pos), (east_gl_x, by_pos), dxfattribs={"layer": "A-GRID"})

        # 중앙 복도 구획선 및 측면 출입구 심볼
        msp.add_line((east_rl_x, corr_y0), (east_gl_x, corr_y0), dxfattribs={"layer": "A-WALL"})
        msp.add_line((east_rl_x, corr_y1), (east_gl_x, corr_y1), dxfattribs={"layer": "A-WALL"})
        c_door_h = min(3200.0, eave_h * 0.68)
        c_door_pad = max(150.0, corr_w * 0.14)
        if corr_w > c_door_pad * 2.5:
            _add_rect(east_gl_x - c_door_h, corr_y0 + c_door_pad, east_gl_x, corr_y1 - c_door_pad, "A-WALL")

        # 재배동 양 끝단 베이 측벽 X-가새 (S-BRAC)
        east_br_h = min(bay_step_mm, zone_h * 0.65)
        msp.add_line((east_sl_x, gh_y0), (east_gl_x, gh_y0 + east_br_h), dxfattribs={"layer": "S-BRAC"})
        msp.add_line((east_gl_x, gh_y0), (east_sl_x, gh_y0 + east_br_h), dxfattribs={"layer": "S-BRAC"})
        msp.add_line((east_sl_x, gh_y1 - east_br_h), (east_gl_x, gh_y1), dxfattribs={"layer": "S-BRAC"})
        msp.add_line((east_gl_x, gh_y1 - east_br_h), (east_sl_x, gh_y1), dxfattribs={"layer": "S-BRAC"})

        # 재배동 동측 입면 내부 세로 라벨
        gh_east_lbl = f"재배동 동측 입면 (L={length_m:.1f}m)"
        gh_east_txt_h = min(
            elev_txt_h * 0.85,
            eave_h * 0.28,
            _clamp_box_text_h(gh_east_lbl, gh_len, elev_txt_h * 0.85),
        )
        _add_text_centered(
            gh_east_lbl,
            (east_sl_x + east_gl_x) * 0.5,
            (gh_y0 + gh_y1) * 0.5,
            gh_east_txt_h,
            "G-TEXT",
            rotation=90.0,
        )

        # (2) 관리동 동측 측면 입면 프로파일 (mgmt_y0 ~ mgmt_y1 · Y축 1:1 투영)
        if is_vertical_layout:
            _add_rect(mgmt_east_top_x, mgmt_y0, east_gl_x, mgmt_y1, "A-WALL")
            msp.add_line((east_sl_x, mgmt_y0), (east_sl_x, mgmt_y1), dxfattribs={"layer": "A-WALL"})
            # 관리동 측면 출입 셔터/도어 심볼
            m_door_w = min(4000.0, mgmt_d * 0.24)
            m_door_h = min(4200.0, eave_h * 0.70)
            m_door_cy = (mgmt_y0 + mgmt_y1) * 0.5
            _add_rect(
                east_gl_x - m_door_h,
                m_door_cy - m_door_w * 0.5,
                east_gl_x,
                m_door_cy + m_door_w * 0.5,
                "A-WALL",
            )
            # 관리동 내부 설비/실 구획 개념선 (M-TANK)
            inset_e = max(250.0, min(eave_h * 0.12, mgmt_d * 0.06))
            _add_rect(
                east_sl_x + inset_e,
                mgmt_y0 + inset_e,
                east_gl_x - inset_e,
                mgmt_y1 - inset_e,
                "M-TANK",
            )
            mgmt_east_lbl = f"관리동 {_fmt_m_short(mgmt_width_m)}"
            mgmt_east_txt_h = min(
                elev_txt_h * 0.85,
                eave_h * 0.28,
                _clamp_box_text_h(mgmt_east_lbl, mgmt_d, elev_txt_h * 0.85),
            )
            _add_text_centered(
                mgmt_east_lbl,
                (east_sl_x + east_gl_x) * 0.5,
                (mgmt_y0 + mgmt_y1) * 0.5,
                mgmt_east_txt_h,
                "G-TEXT",
                rotation=90.0,
            )

        # (3) 옥외 유틸리티 야드 동측 입면 프로파일 (yard_extends_y 시)
        if yard_box is not None and yard_extends_y:
            yy0_e, yy1_e = yard_box[1], yard_box[3]
            yh_e = max(yy1_e - yy0_e, 1000.0)
            _add_rect(east_sl_x, yy0_e, east_gl_x, yy1_e, "M-TANK")
            tank_elev_h_e = min(5000.0, eave_h * 0.85)
            n_sil_e = 2 if buffer_tank_config == "combined" else 3
            slot_h_e = yh_e / float(n_sil_e)
            for t_i in range(n_sil_e):
                sy_c = yy0_e + slot_h_e * (t_i + 0.5)
                th_sil_y = slot_h_e * 0.58
                tw_sil_x = tank_elev_h_e * (0.95 if t_i == 0 else 0.78)
                _add_rect(
                    east_gl_x - tw_sil_x,
                    sy_c - th_sil_y * 0.5,
                    east_gl_x,
                    sy_c + th_sil_y * 0.5,
                    "M-TANK",
                )

        # (4) 동측 입면 우측 구간별·전체 길이 치수선 (A-DIM) 및 N/S 방위 표기
        ed_x1 = east_gl_x + dim_step * 0.90
        ed_x2 = east_gl_x + dim_step * 1.90
        _add_v_dim(
            gh_y0,
            gh_y1,
            east_gl_x,
            ed_x1,
            f"재배동 {gh_len:,.0f} ({length_m:.1f}m)",
            text_side="right",
            text_h=min(txt_sm * 0.84, _clamp_box_text_h(f"재배동 {gh_len:,.0f}", gh_len, txt_sm * 0.84)),
        )
        if is_vertical_layout:
            side_tag_e = MGMT_SIDE_SHORT_KR.get(mgmt_side, "북측")
            mgmt_edim_lbl = (
                f"{side_tag_e} 관리동 {mgmt_d:,.0f}"
                if mgmt_d >= dim_step * 2.4
                else f"관리동 {_fmt_m_short(mgmt_width_m)}"
            )
            _add_v_dim(
                mgmt_y0,
                mgmt_y1,
                east_gl_x,
                ed_x1,
                mgmt_edim_lbl,
                text_side="right",
                text_h=min(txt_sm * 0.80, _clamp_box_text_h(mgmt_edim_lbl, mgmt_d, txt_sm * 0.80)),
            )
        if yard_box is not None and yard_extends_y:
            yy0_e, yy1_e = yard_box[1], yard_box[3]
            yard_edim_lbl = f"야드 {_fmt_m_short(yard_width_m)}"
            _add_v_dim(
                yy0_e,
                yy1_e,
                east_gl_x,
                ed_x1,
                yard_edim_lbl,
                text_side="right",
                text_h=min(txt_sm * 0.78, _clamp_box_text_h(yard_edim_lbl, yy1_e - yy0_e, txt_sm * 0.78)),
            )
        _add_v_dim(
            0.0,
            total_len,
            east_gl_x,
            ed_x2,
            f"전체 길이 {total_len:,.0f} ({total_len / scale:.1f}m)",
            text_side="right",
            text_h=txt_sm * 0.84,
        )

        # N/S 방위 표기 (GL 기준선 우측 상·하단)
        ns_txt_h = min(txt_sm * 0.72, east_lvl_h * 1.1)
        _add_text_left("↑ N (북측)", east_gl_x + dim_step * 0.28, total_len + grid_ext * 0.35, ns_txt_h, "G-TEXT")
        _add_text_left("↓ S (남측)", east_gl_x + dim_step * 0.28, -grid_ext * 0.55, ns_txt_h, "G-TEXT")

        # (5) 동측 입면 하단 높이 치수선 (SL 측고 / RL 총고) 및 도면 제목
        eh_dim_y1 = -grid_ext - dim_step * 0.40
        eh_dim_y2 = -grid_ext - dim_step * 1.25
        eh_txt_h = min(elev_txt_h * 0.86, txt_sm * 0.72)
        _add_h_dim(east_sl_x, east_gl_x, 0.0, eh_dim_y1, f"SL {eave_h:,.0f}", text_h=eh_txt_h)
        _add_h_dim(east_rl_x, east_gl_x, 0.0, eh_dim_y2, f"RL {total_h:,.0f}", text_h=eh_txt_h)

        east_block_w = max(ed_x2 - east_rl_x + dim_step * 1.4, total_h * 3.0)
        east_title_cx = (east_rl_x + ed_x2) * 0.5
        east_title_h = min(
            txt_lg * 0.76,
            _clamp_box_text_h("동측 입면도 (EAST ELEVATION)", east_block_w * 1.15, txt_lg * 0.76),
        )
        east_sub_h = min(
            east_title_h * 0.84,
            txt_sm * 0.82,
            _clamp_box_text_h("Y축 1:1 투영 · UNIT: mm", east_block_w * 1.15, txt_sm * 0.82),
        )
        east_title_y1 = eh_dim_y2 - max(eh_txt_h * 2.6, txt_md * 1.55, east_title_h * 1.8)
        east_title_y2 = east_title_y1 - max(east_title_h * 1.65, east_sub_h * 1.75)
        _add_text_centered(
            "동측 입면도 (EAST ELEVATION)",
            east_title_cx,
            east_title_y1,
            east_title_h,
            "G-TEXT",
        )
        _add_text_centered(
            "Y축 1:1 투영 · UNIT: mm",
            east_title_cx,
            east_title_y2,
            east_sub_h,
            "G-TEXT",
        )
        east_right_x = ed_x2 + dim_step * 1.15

    # -----------------------------------------------------------------------
    # 7. G-TEXT: 좌측 하단 NOTE, 우측 표제란(Title Block), 방위표(N↑)
    # -----------------------------------------------------------------------
    note_h = max(3600.0, txt_sm * 7.5)
    note_y1 = elev_title_y - txt_lg * 1.1
    note_y0 = note_y1 - note_h
    note_x0 = left_bubble_x - bubble_r
    note_x1 = max(total_w + dim_step * 2.5, east_right_x)

    # NOTE 테두리 박스 및 2~3줄 래핑 출력
    _add_rect(note_x0, note_y0, note_x1, note_y1, "G-TEXT")
    _add_text_left("[NOTE · 설계 참고 및 인허가 안내]", note_x0 + txt_sm * 0.8, note_y1 - txt_sm * 1.45, txt_sm * 0.95, "G-TEXT")
    note_lines = [
        "본 도면은 Pre-FEED 산출 데이터 기반으로 자동 생성된 개념설계 참고용 도면이며,",
        "건축 인허가 및 실시도면으로 사용하려면 관리동 내부 구획·피난 동선·설비 배관 등에 대해",
        "건축사사무소 및 관계전문기술자의 추가 편집과 설계 검토·날인이 필요합니다.",
    ]
    for l_idx, line_text in enumerate(note_lines):
        ly = note_y1 - txt_sm * (2.95 + l_idx * 1.45)
        _add_text_left(line_text, note_x0 + txt_sm * 0.8, ly, txt_sm * 0.82, "G-TEXT")

    # 전체 도면 외곽 테두리 + 우측 표제란 (Title Block)
    sheet_pad = max(1400.0, ref_dim * 0.03)
    tb_w = max(11500.0, total_w * 0.28)
    sheet_x0 = note_x0 - sheet_pad
    sheet_y0 = note_y0 - sheet_pad
    sheet_y1 = max(top_bubble_y + bubble_r, east_top_label_y) + sheet_pad
    tb_x0 = note_x1 + sheet_pad
    tb_x1 = tb_x0 + tb_w
    sheet_x1 = tb_x1 + sheet_pad

    _add_rect(sheet_x0, sheet_y0, sheet_x1, sheet_y1, "G-TEXT")
    _add_rect(tb_x0, sheet_y0 + sheet_pad, tb_x1, sheet_y1 - sheet_pad, "G-TEXT")

    # 방위표 (N ↑) — 표제란 상단 구역
    tb_top = sheet_y1 - sheet_pad
    tb_bot = sheet_y0 + sheet_pad
    tb_h = tb_top - tb_bot
    north_box_h = min(tb_h * 0.20, max(5200.0, tb_w * 0.45))
    north_y_div = tb_top - north_box_h
    msp.add_line((tb_x0, north_y_div), (tb_x1, north_y_div), dxfattribs={"layer": "G-TEXT"})

    ncx = (tb_x0 + tb_x1) * 0.5
    ncy = north_y_div + north_box_h * 0.46
    nr = min(tb_w * 0.16, north_box_h * 0.28)
    msp.add_circle((ncx, ncy), radius=nr, dxfattribs={"layer": "G-TEXT"})
    msp.add_line((ncx, ncy - nr * 0.85), (ncx, ncy + nr * 0.95), dxfattribs={"layer": "G-TEXT"})
    msp.add_lwpolyline(
        [(ncx, ncy + nr * 0.95), (ncx - nr * 0.35, ncy + nr * 0.25), (ncx + nr * 0.35, ncy + nr * 0.25)],
        close=True,
        dxfattribs={"layer": "G-TEXT"},
    )
    _add_text_centered("N", ncx, ncy + nr * 1.38, txt_md * 1.0, "G-TEXT")

    # 표제란 항목 구성
    kst_date = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d (KST)")
    side_kr = MGMT_SIDE_LABELS_KR.get(mgmt_side, "동측(East)")
    north_kr = "우레탄 판넬 100mm" if north_is_urethane else "표준 유리/피복"
    tank_cfg_tb = "겸용(단일)" if buffer_tank_config == "combined" else "분리(냉·온수)"
    if has_outdoor_yard:
        yard_dir_tb = "북측 배면" if tank_yard_side == "north" else "인접"
        tank_loc_tb = f"옥외 야드({yard_dir_tb} {yard_width_m:.0f}m)"
    else:
        tank_loc_tb = "관리동 내부"
    drawing_title_tb = "1층 평면도 · 남측/동측 입면도" if show_east_elevation else "1층 평면도 · 남측 입면도"

    tb_rows: list[tuple[str, str | list[str], float]] = [
        ("PROJECT", project_name, 1.0),
        ("DRAWING TITLE", drawing_title_tb, 1.0),
        ("DRAWING NO.", "A-000", 1.0),
        ("DATE", kst_date, 1.0),
        ("UNIT / SCALE", "mm / CAD 1:1 (NTS)", 1.0),
        ("GREENHOUSE", f"{span_m:.1f}m × {frame_spans}연동 · L={length_m:.1f}m", 1.0),
        ("HEIGHT", f"측고 {eave_h_m:.2f}m / 총고 {eave_h_m + roof_h_m:.2f}m", 1.0),
        ("MANAGEMENT", f"폭 {mgmt_width_m:.1f}m · {side_kr}", 1.0),
        ("TANK / YARD", f"{tank_cfg_tb} · {tank_loc_tb}", 1.0),
        ("TANK LEGEND", tank_legend_lines, 1.75 if len(tank_legend_lines) >= 3 else 1.40),
        ("NORTH WALL", north_kr, 1.0),
        ("LAYERS", ["A-GRID / A-DIM / A-WALL", "S-BRAC / M-TANK / G-TEXT"], 1.35),
    ]
    rem_h = max(north_y_div - tb_bot, 4000.0)
    total_w_units = sum(w for _, _, w in tb_rows)
    unit_h = rem_h / max(total_w_units, 1.0)
    tb_txt_k = min(txt_sm * 0.70, unit_h * 0.24)
    tb_txt_v = min(txt_md * 0.76, unit_h * 0.31)
    tb_inner_w = max(tb_w - txt_sm * 1.2, 800.0)

    cur_top = north_y_div
    for r_idx, (k_lbl, v_val, w_unit) in enumerate(tb_rows):
        row_h = rem_h * (w_unit / max(total_w_units, 1.0))
        ry_top = cur_top
        ry_bot = ry_top - row_h
        cur_top = ry_bot
        if r_idx > 0:
            msp.add_line((tb_x0, ry_top), (tb_x1, ry_top), dxfattribs={"layer": "G-TEXT"})
        key_drop = min(row_h * 0.30, unit_h * 0.30)
        _add_text_left(k_lbl, tb_x0 + txt_sm * 0.6, ry_top - key_drop, tb_txt_k, "G-TEXT")
        if isinstance(v_val, list):
            lines_list = [str(x) for x in v_val if str(x).strip()]
            n_lines = max(len(lines_list), 1)
            band_top = ry_top - key_drop - tb_txt_k * 0.45
            band_bot = ry_bot + max(row_h * 0.10, tb_txt_k * 0.35)
            band_h = max(band_top - band_bot, tb_txt_k * 1.2)
            step_h = band_h / float(n_lines)
            base_lh = min(tb_txt_v * 0.84, step_h * 0.64)
            for li, line_txt in enumerate(lines_list):
                lh = min(base_lh, (tb_inner_w * 0.90) / max(len(line_txt) * 0.92, 2.0))
                ly = band_top - step_h * (li + 0.78)
                _add_text_left(line_txt, tb_x0 + txt_sm * 0.6, ly, lh, "G-TEXT")
        else:
            v_str = str(v_val)
            val_h = tb_txt_v * 1.25 if k_lbl == "DRAWING NO." else tb_txt_v
            val_h = min(val_h, (tb_inner_w * 0.90) / max(len(v_str) * 0.90, 2.0))
            _add_text_left(v_str, tb_x0 + txt_sm * 0.6, ry_bot + row_h * 0.24, val_h, "G-TEXT")

    # DXF 텍스트 스트림 -> UTF-8 bytes
    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")


@st.cache_resource(show_spinner=False)
def _find_korean_ttf_font_cached() -> tuple[str | None, str | None]:
    """시스템 한글 TTF/OTF/TTC 폰트 탐색 결과를 프로세스 단위로 1회만 수행해 캐시합니다."""
    preferred_names = (
        "NanumGothic",
        "NanumBarunGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "Malgun Gothic",
        "AppleGothic",
        "Apple SD Gothic Neo",
        "UnDotum",
        "Batang",
        "Gulim",
    )
    preferred_paths = (
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansKR-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.otf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "C:/Windows/Fonts/malgun.ttf",
    )

    def _register_and_verify(font_manager_mod: Any, fpath: str) -> tuple[str | None, str | None]:
        if not fpath or not os.path.isfile(fpath):
            return None, None
        try:
            if hasattr(font_manager_mod.fontManager, "addfont"):
                font_manager_mod.fontManager.addfont(fpath)
            prop = font_manager_mod.FontProperties(fname=fpath)
            name = prop.get_name()
            if name:
                return str(name), fpath
        except Exception:
            return None, None
        return None, None

    try:
        from matplotlib import font_manager

        # 1) OS 표준 경로 우선 확인 (ttflist 전체 순회/os.walk 없이 즉시 히트)
        for fpath in preferred_paths:
            found_name, found_path = _register_and_verify(font_manager, fpath)
            if found_name is not None:
                return found_name, found_path

        # 2) Matplotlib 폰트 캐시에서 탐색 (실제 파일 존재 여부까지 검증)
        by_name: dict[str, str] = {}
        for f_entry in getattr(font_manager.fontManager, "ttflist", []) or []:
            ename = getattr(f_entry, "name", None)
            efname = getattr(f_entry, "fname", None)
            if ename and efname and ename not in by_name and os.path.isfile(str(efname)):
                by_name[str(ename)] = str(efname)
        for cand in preferred_names:
            if cand in by_name:
                try:
                    font_manager.FontProperties(fname=by_name[cand])
                    return cand, by_name[cand]
                except Exception:
                    continue

        # 3) Linux /usr/share/fonts 하위 디렉토리 폴백 탐색 (1회만 실행 후 캐시)
        linux_font_root = "/usr/share/fonts"
        if os.path.isdir(linux_font_root):
            cand_files: list[tuple[int, str]] = []
            for root_dir, _dirs, files in os.walk(linux_font_root):
                for fname in files:
                    low = fname.lower()
                    if not low.endswith((".ttf", ".otf", ".ttc")):
                        continue
                    if "nanumgothic" in low and "bold" not in low:
                        cand_files.append((0, os.path.join(root_dir, fname)))
                    elif "nanum" in low:
                        cand_files.append((1, os.path.join(root_dir, fname)))
                    elif "notosanskr" in low or "notosanscjk" in low:
                        cand_files.append((2, os.path.join(root_dir, fname)))
                    elif "undotum" in low:
                        cand_files.append((3, os.path.join(root_dir, fname)))
            cand_files.sort(key=lambda item: (item[0], item[1]))
            for _prio, fpath in cand_files:
                found_name, found_path = _register_and_verify(font_manager, fpath)
                if found_name is not None:
                    return found_name, found_path
    except Exception:
        pass
    return None, None


def _find_korean_ttf_font() -> tuple[str | None, str | None]:
    """
    시스템에 설치된 한글 TTF/OTF/TTC 폰트 `(font_family_name, font_file_path)`를 탐색합니다.
    Linux/Streamlit Cloud 환경에서 폰트가 전혀 없어도 예외를 발생시키지 않고 `(None, None)`을 반환합니다.
    """
    return _find_korean_ttf_font_cached()


def _configure_matplotlib_korean_font() -> tuple[str, str | None, bool]:
    """
    한글 폰트를 탐색해 Matplotlib 기본 폰트로 설정하고
    `(selected_family, font_path, has_korean_font)`를 반환합니다.
    시스템에 폰트가 전혀 없어도 예외를 발생시키지 않고 DejaVu Sans 폴백으로 안전하게 동작합니다.
    """
    try:
        kr_name, kr_path = _find_korean_ttf_font()
    except Exception:
        kr_name, kr_path = None, None

    if kr_name is not None:
        try:
            plt.rcParams["font.family"] = [kr_name, "DejaVu Sans", "sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
        except Exception:
            pass
        return kr_name, kr_path, True

    try:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass
    return "DejaVu Sans", None, False


def _ensure_ezdxf_fallback_font(kr_path: str | None = None) -> str | None:
    """
    Linux/Streamlit Cloud 환경에서 시스템 폰트가 없을 때 ezdxf가
    'no fonts available, not even fallback fonts' 경고를 내거나 폰트 조회에 실패하는 것을 완화합니다.
    사용 가능한 TTF 폰트 경로(한글 폰트 또는 Matplotlib 내장 DejaVuSans.ttf)를 반환합니다.
    """
    fallback_path: str | None = None
    try:
        from matplotlib import font_manager

        if kr_path and os.path.isfile(kr_path):
            fallback_path = kr_path
        else:
            dejavu_path = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
            if dejavu_path and os.path.isfile(dejavu_path):
                fallback_path = dejavu_path
    except Exception:
        fallback_path = kr_path if (kr_path and os.path.isfile(kr_path)) else None

    if fallback_path:
        try:
            from ezdxf.fonts import fonts as ezdxf_fonts  # type: ignore

            fm = getattr(ezdxf_fonts, "font_manager", None)
            if fm is not None:
                font_dirs = getattr(fm, "font_directories", None)
                fdir = os.path.dirname(fallback_path)
                if isinstance(font_dirs, list) and fdir and fdir not in font_dirs:
                    font_dirs.append(fdir)
                if hasattr(fm, "add_font_file"):
                    fm.add_font_file(fallback_path)
        except Exception:
            pass

    return fallback_path


def _korean_to_ascii_preview_text(text: str) -> str:
    """
    서버(Linux/Streamlit Cloud 등)에 한글 폰트가 전혀 없을 때 PNG 미리보기에서
    네모 깨짐(□)을 방지하기 위해 한글 라벨을 영문/숫자 건축 표기로 변환합니다.
    (다운로드되는 원본 `.dxf` 파일에는 한글 표기가 그대로 유지됩니다.)
    """
    if not text or not re.search(r"[가-힣]", text):
        return text

    exact_note_map = {
        "[NOTE · 설계 참고 및 인허가 안내]": "[NOTE] CONCEPTUAL PRE-FEED DRAWING DISCLAIMER",
        "본 도면은 Pre-FEED 산출 데이터 기반으로 자동 생성된 개념설계 참고용 도면이며,": (
            "Auto-generated conceptual plan from Pre-FEED data (reference only)."
        ),
        "건축 인허가 및 실시도면으로 사용하려면 관리동 내부 구획·피난 동선·설비 배관 등에 대해": (
            "For building permit / construction use, licensed architect & MEP/structural"
        ),
        "건축사사무소 및 관계전문기술자의 추가 편집과 설계 검토·날인이 필요합니다.": (
            "review, editing (mgmt rooms/egress/piping), and official stamp are required."
        ),
    }
    if text in exact_note_map:
        return exact_note_map[text]

    replacements = [
        ("1층 평면도 (1F FLOOR PLAN)", "1F FLOOR PLAN"),
        ("남측 입면도 (SOUTH ELEVATION)", "SOUTH ELEVATION"),
        ("동측 입면도 (EAST ELEVATION)", "EAST ELEVATION"),
        ("1층 평면도 · 남측/동측 입면도", "1F PLAN / SOUTH & EAST ELEV"),
        ("1층 평면도 · 남측 입면도", "1F FLOOR PLAN / SOUTH ELEV"),
        ("북측 관리동은 우측 동측 입면도 참조", "SEE RIGHT EAST ELEV FOR NORTH MGMT"),
        ("Y축 1:1 투영", "Y-AXIS 1:1 PROJECTION"),
        ("재배동 동측 입면", "GREENHOUSE EAST ELEV"),
        ("북측 단열벽 (우레탄 판넬 100mm)", "NORTH INSULATED WALL (URETHANE 100mm)"),
        ("우레탄 판넬 100mm", "Urethane Panel 100mm"),
        ("표준 유리/피복", "Standard Glazing"),
        ("중앙 복도 (Corridor", "CENTRAL CORRIDOR ("),
        ("상부 재배구역", "NORTH CULTIVATION ZONE"),
        ("하부 재배구역", "SOUTH CULTIVATION ZONE"),
        ("관리동 참고 구획 (실 배치 예시)", "MGMT REF. ROOMS (CONCEPT)"),
        ("전면: 옥외 야드·관리동 입면 / 배면: 재배동", "FRONT: YARD/MGMT / REAR: GH"),
        ("전면: 관리동 입면 / 배면: 재배동", "FRONT: MGMT / REAR: GH"),
        ("배면 북측 관리동", "REAR NORTH MGMT"),
        ("관리동 입면", "MGMT BLDG ELEV"),
        ("재배동 입면", "GREENHOUSE ELEV"),
        ("옥외 유틸리티 야드", "OUTDOOR UTILITY YARD"),
        ("옥외 탱크 야드", "OUTDOOR TANK YARD"),
        ("옥외 야드", "OUTDOOR YARD"),
        ("야드 ", "YARD "),
        ("관리동 내부", "INDOOR MGMT"),
        ("겸용(단일)", "COMBINED"),
        ("분리(냉·온수)", "SPLIT"),
        ("북측 배면", "NORTH REAR"),
        ("인접", "ADJ."),
        ("냉·온수 겸용조", "COMBINED BUF"),
        ("냉수 축냉조", "COLD BUFFER"),
        ("냉수축냉조", "COLD BUF"),
        ("온수 축열조", "HOT BUFFER"),
        ("온수축열조", "HOT BUF"),
        ("원수 탱크", "RAW TANK"),
        ("원수 ", "RAW "),
        ("저온저장고", "COLD STOR."),
        ("선별/포장", "SORT/PACK"),
        ("사무실", "OFFICE"),
        ("제어실", "CTRL RM"),
        ("화장실", "WC"),
        ("전체 폭", "TOTAL W"),
        ("전체 길이", "TOTAL L"),
        ("재배동", "GREENHOUSE"),
        ("관리동", "MGMT BLDG"),
        ("동측(East)", "EAST"),
        ("서측(West)", "WEST"),
        ("북측(North)", "NORTH"),
        ("남측(South)", "SOUTH"),
        ("동측", "EAST"),
        ("서측", "WEST"),
        ("북측", "NORTH"),
        ("남측", "SOUTH"),
        ("실치수", "ACT"),
        ("(축소)", "(SCALED)"),
        ("하부", "SOUTH"),
        ("상부", "NORTH"),
        ("복도", "CORR"),
        ("측고", "EAVE H"),
        ("지붕", "ROOF H"),
        ("총고", "TOTAL H"),
        ("연동", " SPANS"),
        ("폭 ", "W="),
        ("그린하우스", "GREENHOUSE"),
        ("·", "/"),
        ("×", "x"),
        ("Ø", "D="),
        ("±", "+/-"),
        ("³", "3"),
    ]
    out = text
    for k_src, en_dst in replacements:
        out = out.replace(k_src, en_dst)

    # 남은 한글(프로젝트명 등)은 깨짐(□) 대신 깔끔한 ASCII/숫자 토큰만 유지
    if re.search(r"[가-힣]", out):
        stripped = re.sub(r"[가-힣]+", " ", out)
        stripped = re.sub(r"\s+", " ", stripped).strip(" -_/")
        out = stripped if stripped else "GREENHOUSE A-000"
    return out


def _enforce_preview_artist_visibility(ax: Any, kr_font_prop: Any = None) -> None:
    """
    흰 배경(`facecolor='white'`) 위에서 ACI 7(`A-WALL`, `G-TEXT`) 선·도형·글자가
    흰색/투명으로 묻히지 않도록 보정하고, 건축 기본도면 선두께 강약을 적용합니다.
    - 보조선(A-GRID 회색, A-DIM 빨간색, S-BRAC 파란색): 0.25 ~ 0.40 pt
    - 설비/구획(M-TANK 초록색): 0.45 ~ 0.55 pt
    - 외곽선(A-WALL) · 표제란/도곽(G-TEXT): 0.60 ~ 0.80 pt
    """
    from matplotlib import colors as mcolors

    dark_slate = (0.06, 0.09, 0.16, 1.0)  # #0f172a

    def _to_rgba_safe(color_val: Any) -> tuple[float, float, float, float] | None:
        try:
            r, g, b, a = mcolors.to_rgba(color_val)
            return float(r), float(g), float(b), float(a)
        except Exception:
            return None

    def _is_too_light(color_val: Any) -> bool:
        rgba = _to_rgba_safe(color_val)
        if rgba is None or rgba[3] <= 0.05:
            return False
        # 흰색/매우 밝은 회색은 흰 배경에서 보이지 않으므로 어두운 슬레이트로 반전
        return (rgba[0] > 0.80 and rgba[1] > 0.80 and rgba[2] > 0.80)

    def _architectural_linewidth(color_val: Any, orig_lw: Any) -> float:
        try:
            w = float(orig_lw) if orig_lw is not None else 0.35
        except (TypeError, ValueError):
            w = 0.35
        if not math.isfinite(w) or w <= 0.0:
            w = 0.30

        rgba = _to_rgba_safe(color_val)
        if rgba is None:
            return max(0.28, min(w, 0.65))

        r, g, b, _ = rgba
        # 1) A-DIM (빨간색 치수선): 0.28 ~ 0.38 pt
        if r > 0.55 and g < 0.35 and b < 0.35:
            return max(0.28, min(w, 0.38))
        # 2) S-BRAC (파란색 행잉거터/가새 점선): 0.28 ~ 0.40 pt
        if b > 0.55 and r < 0.35 and g < 0.35:
            return max(0.28, min(w, 0.40))
        # 3) M-TANK (초록색 설비 탱크·구획): 0.42 ~ 0.55 pt
        if g > 0.45 and r < 0.35 and b < 0.35:
            return max(0.42, min(w, 0.55))
        # 4) A-GRID (회색 중심선·그리드 버블): 0.25 ~ 0.32 pt
        if abs(r - g) < 0.12 and abs(g - b) < 0.12 and 0.22 <= r <= 0.78:
            return max(0.25, min(w, 0.32))
        # 5) A-WALL 외곽선 / G-TEXT 표제란 테두리 (검정·다크 슬레이트): 0.60 ~ 0.80 pt
        if r < 0.22 and g < 0.22 and b < 0.25:
            if w <= 0.48:
                return 0.60
            return max(0.68, min(w, 0.80))

        # 기타 색상 보조선: 0.28 ~ 0.45 pt
        return max(0.28, min(w, 0.45))

    # 1) Line2D (선·폴리라인)
    for line in list(getattr(ax, "lines", [])):
        try:
            col_c = line.get_color()
            if _is_too_light(col_c):
                col_c = dark_slate
                line.set_color(dark_slate)
            line.set_linewidth(_architectural_linewidth(col_c, line.get_linewidth()))
        except Exception:
            pass

    # 2) Collections (LineCollection / PathCollection / PatchCollection)
    for col in list(getattr(ax, "collections", [])):
        try:
            ec = col.get_edgecolor()
            new_ec: list[tuple[float, float, float, float]] = []
            if ec is not None and len(ec) > 0:
                new_ec = [dark_slate if _is_too_light(c) else tuple(c) for c in ec]
                col.set_edgecolor(new_ec)
            fc = col.get_facecolor()
            if fc is not None and len(fc) > 0:
                new_fc = [dark_slate if _is_too_light(c) else tuple(c) for c in fc]
                col.set_facecolor(new_fc)
            lws = col.get_linewidths()
            if lws is not None and len(lws) > 0:
                n_lw = len(lws)
                n_ec = len(new_ec)
                if n_ec > 1 and n_lw == 1:
                    base_w = lws[0]
                    col.set_linewidths([_architectural_linewidth(c, base_w) for c in new_ec])
                elif n_ec > 0:
                    col.set_linewidths(
                        [
                            _architectural_linewidth(new_ec[i if i < n_ec else 0], lws[i])
                            for i in range(n_lw)
                        ]
                    )
                else:
                    col.set_linewidths([max(0.28, min(float(w), 0.60)) for w in lws])
        except Exception:
            pass

    # 3) Patches (Circle / Polygon / PathPatch)
    for patch in list(getattr(ax, "patches", [])):
        try:
            ec_val = patch.get_edgecolor()
            if _is_too_light(ec_val):
                ec_val = dark_slate
                patch.set_edgecolor(dark_slate)
            if patch.get_fill() and _is_too_light(patch.get_facecolor()):
                patch.set_facecolor(dark_slate)
            patch.set_linewidth(_architectural_linewidth(ec_val, patch.get_linewidth()))
        except Exception:
            pass

    # 4) Texts (표제란·치수·그리드 버블·NOTE)
    for txt in list(getattr(ax, "texts", [])):
        try:
            if _is_too_light(txt.get_color()):
                txt.set_color(dark_slate)
            if kr_font_prop is not None:
                txt.set_fontproperties(kr_font_prop)
        except Exception:
            pass


def _resolve_dxf_preview_text_color(doc: Any, ent: Any) -> str:
    """
    흰 배경 PNG 미리보기에서 가독성이 확보되도록 DXF TEXT/MTEXT 엔티티의
    색상(엔티티 지정 ACI 또는 레이어 ACI)을 고대비 Hex 색상으로 변환합니다.
    """
    layer_name = str(getattr(ent.dxf, "layer", "0") or "0")
    aci = int(getattr(ent.dxf, "color", 256) or 256)
    if aci in (0, 256):
        try:
            if layer_name in doc.layers:
                aci = abs(int(doc.layers.get(layer_name).dxf.color))
            else:
                aci = 7
        except Exception:
            aci = 7
    else:
        aci = abs(aci)

    aci_color_map = {
        1: "#b91c1c",  # A-DIM (Red -> crisp drafting crimson)
        2: "#b45309",  # Yellow -> readable ochre
        3: "#15803d",  # M-TANK (Green -> readable emerald)
        4: "#0e7490",  # Cyan -> readable teal
        5: "#1d4ed8",  # S-BRAC (Blue -> drafting blue)
        6: "#a21caf",  # Magenta -> readable purple
        7: "#0f172a",  # A-WALL / G-TEXT (White/Black -> deep slate ink)
        8: "#475569",  # A-GRID (Gray -> readable slate)
        9: "#64748b",  # Light gray -> medium slate
    }
    if aci in aci_color_map:
        return aci_color_map[aci]

    layer_fallback_map = {
        "A-GRID": "#475569",
        "A-DIM": "#b91c1c",
        "A-WALL": "#0f172a",
        "S-BRAC": "#1d4ed8",
        "M-TANK": "#15803d",
        "G-TEXT": "#0f172a",
    }
    return layer_fallback_map.get(layer_name.upper(), "#0f172a")


def _extract_dxf_text_records(
    doc: Any,
    msp: Any,
    has_korean_font: bool,
) -> list[dict[str, Any]]:
    """
    DXF modelspace의 TEXT / MTEXT 엔티티에서 좌표, 정렬, 높이, 회전, 색상, 표시 문자열을
    추출합니다. (리눅스/Streamlit Cloud에 한글 폰트가 없을 경우 영문/숫자 안전 표기로 변환)
    """
    records: list[dict[str, Any]] = []

    halign_map = {
        0: "left",
        1: "center",
        2: "right",
        3: "center",
        4: "center",
        5: "center",
    }
    valign_map = {
        0: "baseline",
        1: "bottom",
        2: "center",
        3: "top",
    }

    for ent in msp.query("TEXT"):
        try:
            raw_text = str(getattr(ent.dxf, "text", "") or "")
            if not raw_text.strip():
                continue
            display_text = raw_text if has_korean_font else _korean_to_ascii_preview_text(raw_text)
            if not display_text.strip():
                continue

            halign = int(getattr(ent.dxf, "halign", 0) or 0)
            valign = int(getattr(ent.dxf, "valign", 0) or 0)

            pt = None
            if (halign != 0 or valign != 0) and ent.dxf.hasattr("align_point"):
                pt = ent.dxf.align_point
            if pt is None and ent.dxf.hasattr("insert"):
                pt = ent.dxf.insert
            if pt is None:
                continue

            tx = float(pt.x) if hasattr(pt, "x") else float(pt[0])
            ty = float(pt.y) if hasattr(pt, "y") else float(pt[1])
            height = max(float(getattr(ent.dxf, "height", 500.0) or 500.0), 1.0)
            rotation = float(getattr(ent.dxf, "rotation", 0.0) or 0.0)

            ha = halign_map.get(halign, "left")
            va = "center" if (halign == 4 and valign == 0) else valign_map.get(valign, "baseline")
            color_hex = _resolve_dxf_preview_text_color(doc, ent)
            layer_name = str(getattr(ent.dxf, "layer", "0") or "0")

            records.append(
                {
                    "text": display_text,
                    "x": tx,
                    "y": ty,
                    "height": height,
                    "rotation": rotation,
                    "ha": ha,
                    "va": va,
                    "color": color_hex,
                    "layer": layer_name,
                }
            )
        except Exception:
            continue

    # MTEXT 엔티티가 포함된 경우에도 동일하게 직접 렌더링 지원
    mtext_align_map = {
        1: ("left", "top"),
        2: ("center", "top"),
        3: ("right", "top"),
        4: ("left", "center"),
        5: ("center", "center"),
        6: ("right", "center"),
        7: ("left", "bottom"),
        8: ("center", "bottom"),
        9: ("right", "bottom"),
    }
    for ent in msp.query("MTEXT"):
        try:
            raw_text = ent.plain_text() if hasattr(ent, "plain_text") else str(getattr(ent, "text", "") or "")
            if not raw_text.strip():
                continue
            display_text = raw_text if has_korean_font else _korean_to_ascii_preview_text(raw_text)
            if not display_text.strip():
                continue
            pt = ent.dxf.insert
            tx = float(pt.x) if hasattr(pt, "x") else float(pt[0])
            ty = float(pt.y) if hasattr(pt, "y") else float(pt[1])
            height = max(float(getattr(ent.dxf, "char_height", 500.0) or 500.0), 1.0)
            rotation = float(getattr(ent.dxf, "rotation", 0.0) or 0.0)
            att = int(getattr(ent.dxf, "attachment_point", 1) or 1)
            ha, va = mtext_align_map.get(att, ("left", "top"))
            color_hex = _resolve_dxf_preview_text_color(doc, ent)
            layer_name = str(getattr(ent.dxf, "layer", "0") or "0")

            records.append(
                {
                    "text": display_text,
                    "x": tx,
                    "y": ty,
                    "height": height,
                    "rotation": rotation,
                    "ha": ha,
                    "va": va,
                    "color": color_hex,
                    "layer": layer_name,
                }
            )
        except Exception:
            continue

    return records


@st.cache_resource(show_spinner=False)
def _get_cached_preview_font_props() -> tuple[Any, bool]:
    """
    A-000 도면 미리보기용 Matplotlib `FontProperties`와 한글 폰트 가용 여부를
    프로세스 단위로 1회만 초기화해 캐시합니다 (`ezdxf.fonts` 스캔 완전 제거).
    """
    try:
        from matplotlib import font_manager

        kr_family, kr_path, has_korean_font = _configure_matplotlib_korean_font()
        if has_korean_font:
            try:
                prop = (
                    font_manager.FontProperties(fname=kr_path)
                    if kr_path is not None
                    else font_manager.FontProperties(family=kr_family)
                )
                return prop, True
            except Exception:
                pass
        try:
            dejavu_path = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
            if dejavu_path and os.path.isfile(dejavu_path):
                return font_manager.FontProperties(fname=dejavu_path), False
        except Exception:
            pass
    except Exception:
        pass
    return None, False


@st.cache_data(show_spinner=False, max_entries=16)
def render_dxf_preview_png_bytes(
    dxf_bytes: bytes,
    dpi: int = 135,
) -> tuple[bytes | None, str | None]:
    """
    생성된 DXF 바이트를 단일 패스 직접 벡터 렌더링(`matplotlib.collections.LineCollection`)으로
    고속 변환해 브라우저 표시용 PNG 바이트를 생성합니다.

    - 느린 `ezdxf.addons.drawing.Frontend` / `ezdxf.fonts` 스캔 / `bbox_inches="tight"` 이중 렌더를
      제거하고, 6개 표준 레이어(`A-GRID`, `A-DIM`, `A-WALL`, `S-BRAC`, `M-TANK`, `G-TEXT`)별로
      선·폴리라인·원을 배치 렌더링해 로딩 시간을 대폭 단축했습니다.
    - 원본 `.dxf` 다운로드 파일(`dxf_bytes`)의 한글 표기와 6개 레이어 구성은 전혀 수정하지 않습니다.
    - 오류를 삼키지 않고 `(png_bytes, None)` 또는 `(None, error_message)` 튜플을 반환합니다.
    """
    if not EZDXF_AVAILABLE or ezdxf is None:
        return None, f"ezdxf 미설치: {EZDXF_IMPORT_ERROR}"

    fig = None
    try:
        from matplotlib.collections import LineCollection

        active_font_prop, has_korean_font = _get_cached_preview_font_props()

        # 원본 dxf_bytes는 변경하지 않고 메모리 사본만 파싱
        dxf_text = dxf_bytes.decode("utf-8", errors="replace")
        doc = ezdxf.read(io.StringIO(dxf_text))
        msp = doc.modelspace()

        # 6개 고정 레이어 건축 도면 스타일 (색상, 선두께, 기본 선종, Z-order)
        layer_style_map: dict[str, tuple[str, float, Any, int]] = {
            "A-GRID": ("#475569", 0.34, (0, (6, 2.5, 1.5, 2.5)), 2),
            "A-DIM": ("#b91c1c", 0.38, "solid", 4),
            "S-BRAC": ("#1d4ed8", 0.42, (0, (4, 2.2)), 5),
            "M-TANK": ("#15803d", 0.55, "solid", 6),
            "G-TEXT": ("#0f172a", 0.62, "solid", 7),
            "A-WALL": ("#0f172a", 0.78, "solid", 8),
        }

        # (layer_upper, style_mode) -> list of ((x0, y0), (x1, y1))
        seg_buckets: dict[tuple[str, str], list[tuple[tuple[float, float], tuple[float, float]]]] = {}
        bucket_colors: dict[tuple[str, str], str] = {}

        # 원(CIRCLE) 고속 폴리곤 근사용 단위 각도 벡터 (36분할)
        theta = np.linspace(0.0, 2.0 * math.pi, 37)
        unit_cos = np.cos(theta)
        unit_sin = np.sin(theta)

        xmin = float("inf")
        xmax = float("-inf")
        ymin = float("inf")
        ymax = float("-inf")

        def _push_bounds(x_val: float, y_val: float) -> None:
            nonlocal xmin, xmax, ymin, ymax
            if x_val < xmin:
                xmin = x_val
            if x_val > xmax:
                xmax = x_val
            if y_val < ymin:
                ymin = y_val
            if y_val > ymax:
                ymax = y_val

        def _get_bucket(layer_u: str, style_mode: str, ent: Any) -> list[tuple[tuple[float, float], tuple[float, float]]]:
            bkey = (layer_u, style_mode)
            if bkey not in seg_buckets:
                seg_buckets[bkey] = []
                if layer_u in layer_style_map:
                    bucket_colors[bkey] = layer_style_map[layer_u][0]
                else:
                    bucket_colors[bkey] = _resolve_dxf_preview_text_color(doc, ent)
            return seg_buckets[bkey]

        halign_map = {0: "left", 1: "center", 2: "right", 3: "center", 4: "center", 5: "center"}
        valign_map = {0: "baseline", 1: "bottom", 2: "center", 3: "top"}
        mtext_align_map = {
            1: ("left", "top"),
            2: ("center", "top"),
            3: ("right", "top"),
            4: ("left", "center"),
            5: ("center", "center"),
            6: ("right", "center"),
            7: ("left", "bottom"),
            8: ("center", "bottom"),
            9: ("right", "bottom"),
        }
        text_records: list[dict[str, Any]] = []

        # 단일 패스(Single-pass)로 모든 도형과 텍스트 추출
        for ent in msp:
            try:
                etype = ent.dxftype()
                layer_raw = str(getattr(ent.dxf, "layer", "0") or "0")
                layer_u = layer_raw.upper()

                if etype == "LINE":
                    s_pt = ent.dxf.start
                    e_pt = ent.dxf.end
                    x0, y0 = float(s_pt.x), float(s_pt.y)
                    x1, y1 = float(e_pt.x), float(e_pt.y)
                    _get_bucket(layer_u, "default", ent).append(((x0, y0), (x1, y1)))
                    _push_bounds(x0, y0)
                    _push_bounds(x1, y1)

                elif etype == "LWPOLYLINE":
                    pts = [(float(p[0]), float(p[1])) for p in ent.get_points("xy")]
                    n_pts = len(pts)
                    if n_pts >= 2:
                        bucket = _get_bucket(layer_u, "default", ent)
                        for idx in range(n_pts - 1):
                            bucket.append((pts[idx], pts[idx + 1]))
                        if bool(getattr(ent, "closed", False)):
                            bucket.append((pts[-1], pts[0]))
                        for px, py in pts:
                            _push_bounds(px, py)

                elif etype == "CIRCLE":
                    cpt = ent.dxf.center
                    cx, cy = float(cpt.x), float(cpt.y)
                    rad = abs(float(ent.dxf.radius))
                    if rad > 0.0:
                        xs = cx + rad * unit_cos
                        ys = cy + rad * unit_sin
                        # 그리드 버블(A-GRID 원) 및 탱크 원은 항상 깔끔한 실선으로 출력
                        bucket = _get_bucket(layer_u, "solid", ent)
                        for idx in range(len(xs) - 1):
                            bucket.append(((float(xs[idx]), float(ys[idx])), (float(xs[idx + 1]), float(ys[idx + 1]))))
                        _push_bounds(cx - rad, cy - rad)
                        _push_bounds(cx + rad, cy + rad)

                elif etype == "ARC":
                    cpt = ent.dxf.center
                    cx, cy = float(cpt.x), float(cpt.y)
                    rad = abs(float(ent.dxf.radius))
                    if rad > 0.0:
                        a0 = math.radians(float(ent.dxf.start_angle))
                        a1 = math.radians(float(ent.dxf.end_angle))
                        if a1 <= a0:
                            a1 += 2.0 * math.pi
                        arc_t = np.linspace(a0, a1, 25)
                        xs = cx + rad * np.cos(arc_t)
                        ys = cy + rad * np.sin(arc_t)
                        bucket = _get_bucket(layer_u, "default", ent)
                        for idx in range(len(xs) - 1):
                            bucket.append(((float(xs[idx]), float(ys[idx])), (float(xs[idx + 1]), float(ys[idx + 1]))))
                        for px, py in zip(xs, ys):
                            _push_bounds(float(px), float(py))

                elif etype == "TEXT":
                    raw_text = str(getattr(ent.dxf, "text", "") or "")
                    if not raw_text.strip():
                        continue
                    display_text = raw_text if has_korean_font else _korean_to_ascii_preview_text(raw_text)
                    if not display_text.strip():
                        continue
                    halign = int(getattr(ent.dxf, "halign", 0) or 0)
                    valign = int(getattr(ent.dxf, "valign", 0) or 0)
                    pt = None
                    if (halign != 0 or valign != 0) and ent.dxf.hasattr("align_point"):
                        pt = ent.dxf.align_point
                    if pt is None and ent.dxf.hasattr("insert"):
                        pt = ent.dxf.insert
                    if pt is None:
                        continue
                    tx = float(pt.x) if hasattr(pt, "x") else float(pt[0])
                    ty = float(pt.y) if hasattr(pt, "y") else float(pt[1])
                    height = max(float(getattr(ent.dxf, "height", 500.0) or 500.0), 1.0)
                    rotation = float(getattr(ent.dxf, "rotation", 0.0) or 0.0)
                    ha = halign_map.get(halign, "left")
                    va = "center" if (halign == 4 and valign == 0) else valign_map.get(valign, "baseline")
                    text_records.append(
                        {
                            "text": display_text,
                            "x": tx,
                            "y": ty,
                            "height": height,
                            "rotation": rotation,
                            "ha": ha,
                            "va": va,
                            "color": _resolve_dxf_preview_text_color(doc, ent),
                            "layer": layer_raw,
                        }
                    )

                elif etype == "MTEXT":
                    raw_text = ent.plain_text() if hasattr(ent, "plain_text") else str(getattr(ent, "text", "") or "")
                    if not raw_text.strip():
                        continue
                    display_text = raw_text if has_korean_font else _korean_to_ascii_preview_text(raw_text)
                    if not display_text.strip():
                        continue
                    pt = ent.dxf.insert
                    tx = float(pt.x) if hasattr(pt, "x") else float(pt[0])
                    ty = float(pt.y) if hasattr(pt, "y") else float(pt[1])
                    height = max(float(getattr(ent.dxf, "char_height", 500.0) or 500.0), 1.0)
                    rotation = float(getattr(ent.dxf, "rotation", 0.0) or 0.0)
                    att = int(getattr(ent.dxf, "attachment_point", 1) or 1)
                    ha, va = mtext_align_map.get(att, ("left", "top"))
                    text_records.append(
                        {
                            "text": display_text,
                            "x": tx,
                            "y": ty,
                            "height": height,
                            "rotation": rotation,
                            "ha": ha,
                            "va": va,
                            "color": _resolve_dxf_preview_text_color(doc, ent),
                            "layer": layer_raw,
                        }
                    )
            except Exception:
                continue

        if not math.isfinite(xmin) or not math.isfinite(xmax):
            xmin, xmax, ymin, ymax = 0.0, 10000.0, 0.0, 10000.0

        # 텍스트 범위까지 포함한 최종 경계 산정
        for rec in text_records:
            pad_t = rec["height"] * 1.4
            _push_bounds(rec["x"] - pad_t, rec["y"] - pad_t)
            _push_bounds(rec["x"] + pad_t, rec["y"] + pad_t)

        raw_x_span = max(float(xmax - xmin), 1.0)
        raw_y_span = max(float(ymax - ymin), 1.0)
        pad_x = raw_x_span * 0.028
        pad_y = raw_y_span * 0.028
        x0_lim, x1_lim = xmin - pad_x, xmax + pad_x
        y0_lim, y1_lim = ymin - pad_y, ymax + pad_y
        x_span = max(x1_lim - x0_lim, 1.0)
        y_span = max(y1_lim - y0_lim, 1.0)

        # 도면 종횡비에 맞춘 단일 패스 캔버스 (bbox_inches="tight" 이중 렌더 제거)
        fig_w = 14.5
        fig_h = max(6.2, min(fig_w * (y_span / x_span), 11.2))
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="white")
        ax = fig.add_axes([0.008, 0.008, 0.984, 0.984], facecolor="white")

        # 레이어별 배치 LineCollection 추가 (~6~8개 컬렉션으로 수천 개 선분 일괄 처리)
        for (layer_u, style_mode), segs in seg_buckets.items():
            if not segs:
                continue
            default_color, lw, default_ls, zord = layer_style_map.get(
                layer_u, (bucket_colors.get((layer_u, style_mode), "#0f172a"), 0.45, "solid", 5)
            )
            ls = "solid" if style_mode == "solid" else default_ls
            lc = LineCollection(
                segs,
                colors=default_color,
                linewidths=lw,
                linestyles=ls,
                zorder=zord,
                capstyle="butt",
                joinstyle="miter",
            )
            ax.add_collection(lc)

        ax.set_xlim(x0_lim, x1_lim)
        ax.set_ylim(y0_lim, y1_lim)
        ax.set_aspect("equal", adjustable="box")

        avail_w_in = fig_w * 0.984
        avail_h_in = fig_h * 0.984
        in_per_unit = min(avail_w_in / x_span, avail_h_in / y_span)
        pts_per_unit = in_per_unit * 72.0

        # 추출된 모든 TEXT/MTEXT를 Matplotlib ax.text()로 직접 렌더링 (CAD Text Mask 적용)
        grid_bbox = {"facecolor": "white", "edgecolor": "none", "pad": 0.12, "alpha": 0.85}
        std_bbox = {"facecolor": "white", "edgecolor": "none", "pad": 0.30, "alpha": 0.88}
        for rec in text_records:
            fs_pt = max(4.2, min(rec["height"] * pts_per_unit * 0.92, 18.0))
            is_grid_bubble = rec.get("layer", "").upper() == "A-GRID"
            text_kwargs: dict[str, Any] = {
                "fontsize": fs_pt,
                "color": rec["color"],
                "ha": rec["ha"],
                "va": rec["va"],
                "rotation": rec["rotation"],
                "rotation_mode": "anchor",
                "bbox": grid_bbox if is_grid_bubble else std_bbox,
                "zorder": 20,
                "clip_on": False,
            }
            if active_font_prop is not None:
                text_kwargs["fontproperties"] = active_font_prop
            else:
                text_kwargs["fontfamily"] = "DejaVu Sans"

            ax.text(rec["x"], rec["y"], rec["text"], **text_kwargs)

        ax.axis("off")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
        return buf.getvalue(), None
    except Exception:
        return None, traceback.format_exc()
    finally:
        if fig is not None:
            try:
                plt.close(fig)
            except Exception:
                pass


def _cached_render_dxf_preview_png(dxf_bytes: bytes, dpi: int = 135) -> tuple[bytes | None, str | None]:
    """동일 DXF 바이트에 대한 PNG 미리보기 캐시 호환 래퍼 (`render_dxf_preview_png_bytes`에 직접 캐시 적용)."""
    return render_dxf_preview_png_bytes(dxf_bytes, dpi=dpi)


@st.cache_data(show_spinner=False, max_entries=16)
def _build_a000_artifacts_from_json_bytes(
    raw_bytes: bytes,
    dpi: int = 135,
) -> dict[str, Any]:
    """
    Tab 2(`④ FEED 결과 (JSON) UP`)에서 업로드된 원본 JSON 바이트를 해시 키로 삼아
    JSON 파싱 → 유효성 검증 → 메타 추출 → DXF 생성 → 고속 PNG 미리보기 렌더링까지
    일괄 캐시합니다. 동일 파일 재렌더링 시 즉시 반환됩니다.
    """
    try:
        raw_data = json.loads(raw_bytes.decode("utf-8-sig"))
    except Exception as exc:
        return {"status": "parse_error", "error": str(exc)}

    if not is_valid_feed_result_json_for_a000(raw_data):
        return {"status": "invalid_schema"}

    prefix = sanitize_filename_prefix(extract_project_prefix(raw_data))
    dxf_file_name = f"{prefix}_A-000_plan.dxf" if prefix else "A-000_plan.dxf"

    try:
        plan_meta = extract_plan_drawing_meta(
            data=raw_data,
            params=None,
            pynite_3d_meta=None,
        )
        dxf_bytes = build_plan_a000_dxf_bytes(plan_meta)
    except Exception:
        return {
            "status": "dxf_error",
            "dxf_err": traceback.format_exc(),
            "dxf_file_name": dxf_file_name,
        }

    try:
        png_bytes, preview_err = render_dxf_preview_png_bytes(dxf_bytes, dpi=dpi)
    except Exception:
        png_bytes, preview_err = None, traceback.format_exc()

    return {
        "status": "ok",
        "plan_meta": plan_meta,
        "dxf_bytes": dxf_bytes,
        "dxf_file_name": dxf_file_name,
        "png_bytes": png_bytes,
        "preview_err": preview_err,
    }


# ===========================================================================
# Streamlit 앱 본문
# ===========================================================================
def _render_3d_verification_tab() -> None:
    """`3D 구조해석 교차 검증` 탭 본문을 렌더링합니다 (A-000 도면 탭과 상태 완전 격리)."""
    if FEModel3D is None:
        st.error(
            "PyNiteFEA 라이브러리가 설치되어 있지 않아 3D 해석을 실행할 수 없습니다.\n\n"
            f"- 오류 상세: `{PYNITE_IMPORT_ERROR}`\n"
            "- 설치 명령: `pip install PyniteFEA`"
        )
        return

    # ---------------------------------------------------------------------------
    # JSON 입력 워크벤치 (① FEED → 3D FEA (JSON) UP 전용)
    # ---------------------------------------------------------------------------
    if "show_uploader_3d" not in st.session_state:
        st.session_state["show_uploader_3d"] = True
    if "tab3d_uploaded_bytes" not in st.session_state:
        st.session_state["tab3d_uploaded_bytes"] = None
    if "tab3d_uploaded_name" not in st.session_state:
        st.session_state["tab3d_uploaded_name"] = None
    if "tab3d_uploader_had_file" not in st.session_state:
        st.session_state["tab3d_uploader_had_file"] = False

    with st.container(border=True):
        header_slot = st.empty()
        b1, _sp = st.columns([1.8, 4.7])
        with b1:
            if st.button("① FEED → 3D FEA (JSON) UP", type="primary", width="stretch", key="btn_upload_3d_fea_json"):
                st.session_state["show_uploader_3d"] = not st.session_state["show_uploader_3d"]
                if not st.session_state["show_uploader_3d"]:
                    st.session_state["tab3d_uploader_had_file"] = False

        uploaded_file = None
        if st.session_state["show_uploader_3d"]:
            uploaded_file = st.file_uploader(
                "① FEED → 3D FEA (JSON) DN으로 저장한 구조해석 JSON 파일 선택 (anastruct_pynite_v1)",
                type=["json"],
                key="struct_json_uploader_3d",
            )
            if uploaded_file is not None:
                st.session_state["tab3d_uploaded_bytes"] = uploaded_file.getvalue()
                st.session_state["tab3d_uploaded_name"] = uploaded_file.name
                st.session_state["tab3d_uploader_had_file"] = True
            elif st.session_state.get("tab3d_uploader_had_file", False):
                st.session_state["tab3d_uploaded_bytes"] = None
                st.session_state["tab3d_uploaded_name"] = None
                st.session_state["tab3d_uploader_had_file"] = False

    raw_bytes = st.session_state.get("tab3d_uploaded_bytes")
    source_label = st.session_state.get("tab3d_uploaded_name")

    if not raw_bytes or not source_label:
        header_slot.markdown(
            """
            <div class="wb-title">struct_analysis JSON → PyNite 3D 입체 프레임 교차 검증 워크벤치</div>
            <div class="wb-meta">FEED 계산기에서 <strong>① FEED → 3D FEA (JSON) DN</strong>으로 내보낸 구조해석 JSON 파일을 업로드하면 3D 입체 프레임 해석이 실행됩니다.</div>
            """,
            unsafe_allow_html=True,
        )
        st.info("FEED 계산기에서 '① FEED → 3D FEA (JSON) DN'으로 저장한 구조해석 JSON 파일을 업로드해 주세요.")
        return

    try:
        raw_loaded = json.loads(raw_bytes.decode("utf-8-sig"))
    except Exception as exc:
        st.error(f"JSON 파일 파싱 중 오류가 발생했습니다: {exc}")
        return

    data, schema_errors = extract_valid_3d_fea_struct_json(raw_loaded)
    if data is None:
        header_slot.markdown(
            f"""
            <div class="wb-title">struct_analysis JSON → PyNite 3D 입체 프레임 교차 검증 워크벤치</div>
            <div class="wb-meta">업로드 파일: {html.escape(str(source_label))}</div>
            """,
            unsafe_allow_html=True,
        )
        st.warning(PREFEED_UPLOAD_REJECT_MSG)
        return

    params = extract_model_parameters(data)
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    params_key = tuple(sorted(params.items()))

    # 새 JSON 모델 로드 시 JSON의 seismic_cs 값으로 3D 지진계수 자동 동기화
    if st.session_state.get("active_seismic_hash_3d") != file_hash:
        st.session_state["active_seismic_hash_3d"] = file_hash
        st.session_state["seismic_cs_3d"] = round(float(params.get("seismic_cs", 0.08)), 2)

    # ---------------------------------------------------------------------------
    # 사이드바: 3D 확장 모델링 파라미터
    # ---------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 3D 확장 모델링 파라미터")
        st.caption("업로드된 2D 대표 골조 JSON을 Z방향(장변)으로 확장해 3D 입체 프레임을 구성합니다.")

        n_bays_z = int(
            st.slider(
                "장변 베이 수 (n_bays_z)",
                min_value=1,
                max_value=10,
                value=3,
                step=1,
                help="장변 방향(Z축) 베이 개수입니다. 프레임 수는 n_bays_z + 1개가 됩니다.",
            )
        )
        bracing_enabled = st.toggle(
            "양 끝단 측벽·지붕 X-가새 배치 (bracing_enabled)",
            value=True,
            help="양 끝단 베이의 좌/우 측벽 및 지붕 경사면에 양단 힌지(트러스) X-가새를 배치합니다.",
        )
        bracing_area_cm2 = float(
            st.number_input(
                "가새 단면적 (bracing_area_cm2, cm²)",
                min_value=0.5,
                max_value=25.0,
                value=3.0,
                step=0.5,
                format="%.1f",
                disabled=not bracing_enabled,
            )
        )
        valley_snow_factor = float(
            st.slider(
                "연동부 골짜기 편심 적설 계수 (valley_snow_factor)",
                min_value=1.0,
                max_value=1.5,
                value=1.0,
                step=0.05,
                format="%.2f",
                help="다연동 골짜기(처마) 측 적설 편심 배율입니다. 1.0이면 균등 적설(1D DSM 기준)입니다.",
            )
        )
        seismic_cs = float(
            st.number_input(
                "등가정적 지진계수 Cs (seismic_cs)",
                min_value=0.0,
                max_value=0.40,
                step=0.01,
                format="%.2f",
                key="seismic_cs_3d",
                help="Ex/Ez = Cs × (DL + 0.25·Lc)를 각 처마 절점 수평력으로 적용합니다. JSON에 seismic_cs가 포함되면 자동으로 동기화됩니다.",
            )
        )
        if params.get("has_json_seismic_cs"):
            st.caption(f"JSON 입력값 `Cs = {float(params['seismic_cs']):.2f}` 자동 로드됨")

        st.divider()
        st.markdown("### 비교 및 모델 옵션")
        compare_bracing = st.toggle(
            "브레이싱 ON vs OFF 횡변위 비교",
            value=True,
            help="브레이싱 미설치(OFF) 3D 모델을 병행 해석해 처마 횡변위 감소율(%)을 산출합니다.",
        )
        include_eave_chord = st.checkbox(
            "처마 트러스 하현재 모델링 (truss_height_m > 0)",
            value=True,
            help="단변(X) 처마 레벨에 트러스 거더(또는 수평 타이)를 모델링합니다. 기본 ON으로 실제 유리온실 거동을 반영합니다.",
        )
        build_truss_girder = st.checkbox(
            "단변(X) 트러스 거더 래티스 생성 (build_truss_girder)",
            value=True,
            disabled=not include_eave_chord,
            help="상현재(He) + 수평 하현재(He - truss_height_m) + 대각 사재(래티스 웨브)를 스팬별로 입체 생성합니다.",
        )
        truss_pat_label = st.radio(
            "트러스 거더 사재 패턴",
            options=["Warren (워렌 래티스)", "Pratt (프랫 수직+사재)"],
            index=0,
            horizontal=True,
            disabled=not (include_eave_chord and build_truss_girder),
        )
        truss_pattern = "pratt" if "Pratt" in truss_pat_label else "warren"
        truss_panels = int(
            st.slider(
                "트러스 거더 분할 수 (패널)",
                min_value=4,
                max_value=10,
                value=6,
                step=1,
                disabled=not (include_eave_chord and build_truss_girder),
                help="각 스팬(Span)당 트러스 거더 대각 사재 분할 수입니다 (기본 6분할).",
            )
        )
        st.caption(
            f"사재 규격: `{params['arch_truss_web_spec']}` "
            f"(등가 A = `{params['truss_web_A_m2'] * 1e4:.2f} cm²`)"
        )

        st.divider()
        default_json_prefix = extract_project_prefix(data)
        if st.session_state.get("active_prefix_hash_3d") != file_hash:
            st.session_state["active_prefix_hash_3d"] = file_hash
            st.session_state["project_prefix_3d"] = default_json_prefix
        project_prefix_raw = st.text_input(
            "프로젝트명 접두어 (ZIP 파일명, 선택)",
            key="project_prefix_3d",
            placeholder="예: 김제_3연동_유리온실",
            help="입력 시 개별 PNG 일괄 ZIP 파일명 앞에 `{접두어}_`가 자동으로 붙습니다.",
        )
        project_prefix = sanitize_filename_prefix(project_prefix_raw)

    # 3D 해석 실행 (메인 모델 + 브레이싱 ON vs OFF 비교 모델)
    try:
        result_main = run_cached_3d_analysis(
            file_hash=file_hash,
            params_key=params_key,
            _params=params,
            n_bays_z=n_bays_z,
            bracing_enabled=bracing_enabled,
            bracing_area_cm2=bracing_area_cm2,
            valley_snow_factor=valley_snow_factor,
            seismic_cs=seismic_cs,
            include_eave_chord=include_eave_chord,
            build_truss_girder=build_truss_girder,
            truss_pattern=truss_pattern,
            truss_panels=truss_panels,
        )
        result_braced = result_main if bracing_enabled else None
        result_unbraced = result_main if not bracing_enabled else None
        if compare_bracing:
            if result_braced is None:
                result_braced = run_cached_3d_analysis(
                    file_hash=file_hash,
                    params_key=params_key,
                    _params=params,
                    n_bays_z=n_bays_z,
                    bracing_enabled=True,
                    bracing_area_cm2=bracing_area_cm2,
                    valley_snow_factor=valley_snow_factor,
                    seismic_cs=seismic_cs,
                    include_eave_chord=include_eave_chord,
                    build_truss_girder=build_truss_girder,
                    truss_pattern=truss_pattern,
                    truss_panels=truss_panels,
                )
            if result_unbraced is None:
                result_unbraced = run_cached_3d_analysis(
                    file_hash=file_hash,
                    params_key=params_key,
                    _params=params,
                    n_bays_z=n_bays_z,
                    bracing_enabled=False,
                    bracing_area_cm2=bracing_area_cm2,
                    valley_snow_factor=valley_snow_factor,
                    seismic_cs=seismic_cs,
                    include_eave_chord=include_eave_chord,
                    build_truss_girder=build_truss_girder,
                    truss_pattern=truss_pattern,
                    truss_panels=truss_panels,
                )
    except Exception as exc:
        st.error(f"PyNite 3D 구조해석 중 오류가 발생했습니다: {exc}")
        return

    truss_girder_active = bool(result_main.get("truss_girder_active", False))
    eff_truss_h_m = float(result_main.get("effective_truss_h_m", params["truss_height_m"]))

    # 상단 워크벤치 메타 정보 업데이트
    total_w = params["span_m"] * params["frame_spans"]
    total_l = params["section_bay_m"] * n_bays_z
    truss_meta_txt = (
        f", 트러스 거더 {result_main['n_truss_chords']}현재+{result_main['n_truss_webs']}사재"
        if truss_girder_active
        else ""
    )
    header_slot.markdown(
        f"""
        <div class="wb-title">struct_analysis JSON → PyNite 3D 입체 프레임 교차 검증 워크벤치</div>
        <div class="wb-meta">
            모델: {html.escape(source_label)} &nbsp;·&nbsp;
            3D 외형: {total_w:.1f}m(X) × {total_l:.1f}m(Z) × {params["eave_h_m"] + params["roof_h_m"]:.1f}m(Y) &nbsp;·&nbsp;
            3D 절점 {result_main["n_nodes"]}개 / 부재 {result_main["n_members"]}개 (X-가새 {result_main["n_braces"]}개{truss_meta_txt})
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 상단 리포트 HTML 다운로드 슬롯 (해석 완료 후 최상단 배치)
    top_report_slot = st.empty()

    # ---------------------------------------------------------------------------
    # 상단 요약 KPI (4컬럼)
    # ---------------------------------------------------------------------------
    st.write("")
    schema_name = str(data.get("python_solver_schema", "-"))
    raw_ver = str(data.get("engine_version", "-")).strip()
    ver_disp = raw_ver if raw_ver.startswith(("v", "V")) or raw_ver == "-" else f"v{raw_ver}"
    sup_label = "고정 지점 (Fixed)" if params["base_support"] == "fixed" else "핀 지점 (Pinned)"
    brace_label = f"ON ({bracing_area_cm2:.1f} cm²)" if bracing_enabled else "OFF"
    truss_badge = (
        f"트러스 {truss_pattern.title()} {truss_panels}분할 (Ht {eff_truss_h_m:.2f}m)"
        if truss_girder_active
        else ("단순 타이" if include_eave_chord else "트러스 OFF")
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("스키마 / 3D 솔버", f"{schema_name} / {ver_disp}")
    with k2:
        render_kpi_card(
            "3D 골조 규모",
            f"{params['span_m']:g}m × {params['frame_spans']}연동 × {n_bays_z}베이",
            f"He {params['eave_h_m']:g}m · {truss_badge}",
        )
    with k3:
        render_kpi_card("지점 / X-가새", f"{sup_label}", f"가새 {brace_label}")
    with k4:
        render_kpi_card(
            "풍압 qz / 적설 / 지진 Cs",
            f"{params['Wind_qz']:.2f} / {params['Snow']:.2f} kPa",
            f"Cs {seismic_cs:.2f} · 골짜기 ×{valley_snow_factor:.2f}",
        )

    with st.expander("입력 단면 및 하중 파라미터 상세 보기", expanded=False):
        c_a, c_b, c_c = st.columns(3)
        with c_a:
            st.markdown(
                f"**기하 치수**\n"
                f"- 스팬(`span_m`): `{params['span_m']:.2f} m` × `{params['frame_spans']}연동`\n"
                f"- 장변 베이(`section_bay_m`): `{params['section_bay_m']:.2f} m` × `{n_bays_z}베이`\n"
                f"- 처마고(`eave_h_m`): `{params['eave_h_m']:.2f} m`, 지붕고(`roof_h_m`): `{params['roof_h_m']:.2f} m`\n"
                f"- 트러스고(`truss_height_m`): `{eff_truss_h_m:.2f} m` ({truss_badge})"
            )
        with c_b:
            st.markdown(
                f"**재료 및 단면 (kN, m)**\n"
                f"- 탄성계수 `E`: `{params['E_mpa']:,.0f} MPa`, 항복강도 `Fy`: `{params['Fy_mpa']:,.0f} MPa`\n"
                f"- 기둥: `A = {params['col_A_m2']*1e4:.2f} cm²`, `I = {params['col_I_m4']*1e8:.1f} cm⁴`\n"
                f"- 래프터: `A = {params['raf_A_m2']*1e4:.2f} cm²`, `I = {params['raf_I_m4']*1e8:.1f} cm⁴`\n"
                f"- 트러스 사재(`arch_truss_web_spec`): `{params['arch_truss_web_spec']}` (`A = {params['truss_web_A_m2']*1e4:.2f} cm²`, 양단 힌지)\n"
                f"- X-가새: `A = {bracing_area_cm2:.2f} cm²` (양단 힌지)"
            )
        with c_c:
            st.markdown(
                f"**설계 하중 (kPa)**\n"
                f"- 고정하중 `DL`: `{params['DL']:.2f} kPa`\n"
                f"- 작물/유지활하중 `Lc / Lm`: `{params['LL_crop']:.2f} / {params['LL_maint']:.2f} kPa`\n"
                f"- 적설하중 `Snow`: `{params['Snow']:.2f} kPa` (골짜기 ×`{valley_snow_factor:.2f}`)\n"
                f"- 풍압 `Wind_qz`: `{params['Wind_qz']:.2f} kPa`, 지진 `Cs`: `{seismic_cs:.2f}`"
            )

    st.write("")

    # ---------------------------------------------------------------------------
    # 결과 테이블 생성
    # ---------------------------------------------------------------------------
    full_3d_df, cross_df = build_tables(
        data=data,
        result_main=result_main,
        result_braced=result_braced,
        result_unbraced=result_unbraced,
        bracing_enabled=bracing_enabled,
        truss_girder_active=truss_girder_active,
    )

    # ---------------------------------------------------------------------------
    # 섹션 1: JS 1D DSM vs PyNite 3D 교차 검증표
    # ---------------------------------------------------------------------------
    h_col, tol_col = st.columns([4.2, 1.0], vertical_alignment="bottom")
    with h_col:
        st.markdown(
            '<div class="section-heading">1. JS 1D DSM vs PyNite 3D 교차 검증표 (KDS 41 12 00)</div>'
            '<div class="section-sub">보강 부재 추가에 따른 4단계 구조 성능 변화를 쉽게 확인하고, 하단 펼침 메뉴에서 9개 조합 전체의 엔지니어용 상세 수치를 교차 검증합니다.</div>',
            unsafe_allow_html=True,
        )
    with tol_col:
        error_threshold = float(
            st.number_input(
                "오차 허용 기준 (%)",
                min_value=0.5,
                max_value=50.0,
                value=DEFAULT_ERROR_THRESHOLD_PCT,
                step=0.5,
                format="%.1f",
            )
        )

    # ---------------------------------------------------------------------------
    # 1-1. 비전공자용 4단계 보강 효과 비교표 (쉬운 요약)
    # ---------------------------------------------------------------------------
    st.markdown(
        '<div style="font-size:1.0rem;font-weight:700;color:#0f172a;margin:0.35rem 0 0.25rem 0;">'
        "1-1. 단계별 구조 보강 효과 비교 (쉬운 요약)"
        "</div>",
        unsafe_allow_html=True,
    )
    st.info(
        "※ 1D와 3D의 큰 차이는 계산 오류가 아니라, 아래 2~4단계의 보강 부재(하현재·트러스·X-가새)가 힘을 나누어 받기 때문에 발생하는 정상적인 저감 효과입니다."
    )

    stage_combo_ids = [cid for cid, _, _, _ in LOAD_COMBOS_3D]
    combo_formula_lookup = {cid: formula for cid, formula, _, _ in LOAD_COMBOS_3D}
    gov_uls_id = str(data.get("governing", {}).get("uls_combo_id", "")).strip()
    if gov_uls_id in stage_combo_ids:
        default_stage_combo = gov_uls_id
    elif "LC2" in stage_combo_ids:
        default_stage_combo = "LC2"
    elif "LC4" in stage_combo_ids:
        default_stage_combo = "LC4"
    else:
        default_stage_combo = stage_combo_ids[0]

    st_sel_col, st_ref_col = st.columns([2.2, 2.8], vertical_alignment="bottom")
    with st_sel_col:
        stage_combo_id = st.selectbox(
            "비교할 대표 하중 조합 선택",
            options=stage_combo_ids,
            index=stage_combo_ids.index(default_stage_combo),
            format_func=lambda cid: (
                f"{cid}{' (지배 ULS)' if cid == gov_uls_id else ''} · "
                f"{COMBO_PLAIN_LABEL_MAP.get(cid, cid)} ({combo_formula_lookup.get(cid, '')})"
            ),
            key="stage_compare_combo_id",
        )

    stage_specs = [
        (
            "1단계 (3D 기본 · 보강 OFF)",
            "기둥 + 지붕 래프터 + 장변 연결보만 구성 (1D 프레임과 유사)",
            "보강 전 기본 기준선 (지붕이 휨을 단독 부담)",
            False,
            False,
            False,
        ),
        (
            "2단계 (+처마 하현재 타이)",
            "1단계 + 처마 양쪽을 잡아주는 수평 타이 추가",
            "지붕 벌어짐 억제 · 처마 휨모멘트 완화",
            True,
            False,
            False,
        ),
        (
            "3단계 (+트러스 거더 래티스)",
            f"2단계 + 처마 상·하현재 삼각형 사재({truss_pattern.title()} {truss_panels}분할) 추가",
            "지붕 하중을 트러스로 분산 · Mmax 대폭 저감",
            True,
            True,
            False,
        ),
        (
            "4단계 (+X-가새 · 최종 모델)",
            f"3단계 + 양 끝단 측벽·지붕 X-가새({bracing_area_cm2:.1f} cm²) 추가",
            "태풍·지진 횡력 저항 · 단변/장변 흔들림 최소화",
            True,
            True,
            True,
        ),
    ]
    stage_results_list: list[tuple[str, str, str, dict[str, Any]]] = []
    for st_label, st_desc, st_role, st_chord, st_truss, st_brace in stage_specs:
        st_res = run_cached_3d_analysis(
            file_hash=file_hash,
            params_key=params_key,
            _params=params,
            n_bays_z=n_bays_z,
            bracing_enabled=st_brace,
            bracing_area_cm2=bracing_area_cm2,
            valley_snow_factor=valley_snow_factor,
            seismic_cs=seismic_cs,
            include_eave_chord=st_chord,
            build_truss_girder=st_truss,
            truss_pattern=truss_pattern,
            truss_panels=truss_panels,
        )
        stage_results_list.append((st_label, st_desc, st_role, st_res))

    js_combo_map_stage = {
        str(r["id"]): r
        for r in data.get("results_by_combo", [])
        if isinstance(r, dict) and "id" in r
    }
    stage_df, stage_js_m, stage_js_ry = build_stage_comparison_dataframe(
        stage_results=stage_results_list,
        combo_id=stage_combo_id,
        js_combo_map=js_combo_map_stage,
    )
    with st_ref_col:
        if stage_js_m is not None:
            ry_ref_txt = f" · 1D 기둥 반력 Ry = **{stage_js_ry:.2f} kN**" if stage_js_ry is not None else ""
            st.markdown(
                f'<div style="font-size:0.84rem;color:#334155;background:#f8fafc;border:1px solid #e2e8f0;'
                f'border-radius:8px;padding:0.52rem 0.78rem;margin-bottom:0.15rem;">'
                f'<b>{html.escape(stage_combo_id)} 1D DSM 기준값</b>: '
                f'지붕 휨모멘트 Mmax = <b>{stage_js_m:.2f} kN·m</b>{ry_ref_txt.replace("**", "")}'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="font-size:0.84rem;color:#475569;background:#f8fafc;border:1px solid #e2e8f0;'
                f'border-radius:8px;padding:0.52rem 0.78rem;margin-bottom:0.15rem;">'
                f'<b>{html.escape(stage_combo_id)}</b>: 3D 전용 장변 조합으로 1D DSM 대응값 없음 (1~4단계 3D 변화 비교)'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.dataframe(
        style_stage_comparison_dataframe(stage_df),
        width="stretch",
        hide_index=True,
    )

    # ---------------------------------------------------------------------------
    # 1-2 ~ 1-5. 단계별 상세표 (stage_results_list 재사용 · 중복 계산 없음)
    # ---------------------------------------------------------------------------
    stage_detail_meta = [
        (
            "1-2. 1단계 상세표 (3D 기본 · 보강 OFF)",
            "기둥·래프터와 종방향 연결 부재만으로 구성된 기본 3D 골조 해석 결과로, 1D 뼈대 모델과 가장 유사한 거동을 보입니다.",
            False,
            False,
        ),
        (
            "1-3. 2단계 상세표 (+처마 하현재 타이)",
            "처마 높이의 하현재 타이(인장재)가 추가되어 지붕 벌어짐을 구속하므로 지붕 휨모멘트(Mmax)와 단변 처마 변위(δx)가 줄어듭니다.",
            False,
            False,
        ),
        (
            "1-4. 3단계 상세표 (+트러스 거더 래티스)",
            "트러스 거더 래티스가 추가되어 지붕 하중을 축력으로 분산하므로 1D 대비 Mmax가 크게 저감됩니다.",
            True,
            False,
        ),
        (
            "1-5. 4단계 상세표 (+X-가새 · 최종 모델)",
            "지붕·측벽 X-가새(브레이싱)가 추가되어 단변·장변 횡력(풍하중·지진하중)에 대한 흔들림(δx, δz)을 효과적으로 제어합니다.",
            True,
            True,
        ),
    ]
    stage_detail_entries: list[tuple[str, str, pd.DataFrame, list[tuple[str, str]]]] = []
    for st_idx, (exp_title, one_liner, st_truss_on, st_brace_on) in enumerate(stage_detail_meta):
        st_res_cur = stage_results_list[st_idx][3]
        if st_brace_on and len(stage_results_list) >= 4:
            _, st_cross_df = build_tables(
                data=data,
                result_main=st_res_cur,
                result_braced=stage_results_list[3][3],
                result_unbraced=stage_results_list[2][3],
                bracing_enabled=True,
                truss_girder_active=st_truss_on,
            )
            st_display_cols = list(CSV_EXPORT_COLUMNS) + [
                c
                for c in (
                    "처마 δx(mm)",
                    "ON δx(mm)",
                    "OFF δx(mm)",
                    "횡변위 감소율(%)",
                    "장변변위 감소율(%)",
                )
                if c in st_cross_df.columns
            ]
        else:
            _, st_cross_df = build_tables(
                data=data,
                result_main=st_res_cur,
                result_braced=None,
                result_unbraced=None,
                bracing_enabled=False,
                truss_girder_active=st_truss_on,
            )
            st_display_cols = list(CSV_EXPORT_COLUMNS) + [
                c for c in ("처마 δx(mm)",) if c in st_cross_df.columns
            ]

        st_transposed_df, st_formula_notes = transpose_cross_dataframe_for_display(
            st_cross_df[st_display_cols]
        )
        stage_detail_entries.append((exp_title, one_liner, st_transposed_df, st_formula_notes))

        with st.expander(exp_title, expanded=False):
            st.caption(one_liner)
            st.dataframe(
                style_cross_dataframe(st_transposed_df, error_threshold),
                width="stretch",
                hide_index=False,
                height=min(620, 42 + 35 * len(st_transposed_df)),
            )
            if st_formula_notes:
                st_footnote_items = " &nbsp;·&nbsp; ".join(
                    f"<b>{html.escape(cid)}</b>: {html.escape(fm)}"
                    for cid, fm in st_formula_notes
                )
                st.markdown(
                    f'<div style="font-size:0.78rem;color:#475569;line-height:1.65;margin-top:0.25rem;'
                    f'background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.55rem 0.75rem;">'
                    f"<b>조합식 안내</b><br>{st_footnote_items}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------------------------------
    # 1-6. 현재 사이드바 설정 상세 수치 교차 검증표 (Expander + 전치 세로형 출력, 원본 cross_df 불변)
    # ---------------------------------------------------------------------------
    display_cross_cols = list(CSV_EXPORT_COLUMNS) + ["처마 δx(mm)"]
    if compare_bracing and result_braced is not None and result_unbraced is not None:
        display_cross_cols += ["ON δx(mm)", "OFF δx(mm)", "횡변위 감소율(%)"]

    transposed_cross_df, cross_formula_notes = transpose_cross_dataframe_for_display(
        cross_df[display_cross_cols]
    )
    with st.expander(
        "1-6. 현재 사이드바 설정 상세 교차 검증표 (엔지니어용 · 9개 조합 전체)",
        expanded=False,
    ):
        st.dataframe(
            style_cross_dataframe(transposed_cross_df, error_threshold),
            width="stretch",
            hide_index=False,
            height=min(620, 42 + 35 * len(transposed_cross_df)),
        )
        if cross_formula_notes:
            footnote_items = " &nbsp;·&nbsp; ".join(
                f"<b>{html.escape(cid)}</b>: {html.escape(fm)}"
                for cid, fm in cross_formula_notes
            )
            st.markdown(
                f'<div style="font-size:0.78rem;color:#475569;line-height:1.65;margin-top:0.25rem;'
                f'background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.55rem 0.75rem;">'
                f'<b>조합식 안내</b><br>{footnote_items}'
                f"</div>",
                unsafe_allow_html=True,
            )

    # 전 조합 포락 축력 (트러스 사재 및 X-가새)
    env_tw_t = max(
        (r["truss_web_tension_max_kn"] for r in result_main["combo_results"].values()),
        default=0.0,
    )
    env_tw_c = max(
        (r["truss_web_compression_max_kn"] for r in result_main["combo_results"].values()),
        default=0.0,
    )
    env_brace_main_t = max(
        (r["brace_tension_max_kn"] for r in result_main["combo_results"].values()),
        default=0.0,
    )
    env_brace_main_c = max(
        (r["brace_compression_max_kn"] for r in result_main["combo_results"].values()),
        default=0.0,
    )

    # 브레이싱 ON vs OFF 비교 및 트러스 사재 최대 축력 요약 카드
    if compare_bracing and result_braced is not None and result_unbraced is not None:
        wx_on = result_braced["combo_results"]["LC4"]["eave_dx_mm"]
        wx_off = result_unbraced["combo_results"]["LC4"]["eave_dx_mm"]
        ex_on = result_braced["combo_results"]["LC6"]["eave_dx_mm"]
        ex_off = result_unbraced["combo_results"]["LC6"]["eave_dx_mm"]
        wz_on = result_braced["combo_results"]["LC4z"]["eave_dz_mm"]
        wz_off = result_unbraced["combo_results"]["LC4z"]["eave_dz_mm"]

        red_x = ((wx_off - wx_on) / wx_off * 100.0) if wx_off > 1e-6 else 0.0
        red_ex = ((ex_off - ex_on) / ex_off * 100.0) if ex_off > 1e-6 else 0.0
        red_z = ((wz_off - wz_on) / wz_off * 100.0) if wz_off > 1e-6 else 0.0

        env_brace_t = max(
            (r["brace_tension_max_kn"] for r in result_braced["combo_results"].values()),
            default=0.0,
        )
        env_brace_c = max(
            (r["brace_compression_max_kn"] for r in result_braced["combo_results"].values()),
            default=0.0,
        )

        st.write("")
        st.markdown(
            '<div class="section-sub" style="margin-bottom:0.45rem;font-weight:600;color:#334155;">'
            "브레이싱 ON vs OFF 비교 및 트러스 사재 최대 축력 요약 (전 조합 포락)"
            "</div>",
            unsafe_allow_html=True,
        )
        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            render_kpi_card(
                "X방향 풍하중 (LC4) δx 감소율",
                f"{red_x:.1f}% 감소",
                f"OFF {wx_off:.2f} → ON {wx_on:.2f} mm",
            )
        with bc2:
            render_kpi_card(
                "지진하중 (LC6) δx 감소율",
                f"{red_ex:.1f}% 감소",
                f"OFF {ex_off:.2f} → ON {ex_on:.2f} mm",
            )
        with bc3:
            render_kpi_card(
                "장변 풍하중 (LC4z) δz 감소율",
                f"{red_z:.1f}% 감소",
                f"OFF {wz_off:.2f} → ON {wz_on:.2f} mm",
            )

        st.write("")
        ax_c1, ax_c2 = st.columns(2)
        with ax_c1:
            render_kpi_card(
                "트러스 사재 최대 축력 (인장 / 압축 kN)",
                f"인장 {env_tw_t:.2f} / 압축 {env_tw_c:.2f} kN" if truss_girder_active else "트러스 거더 OFF",
                f"규격 {params['arch_truss_web_spec']} · {truss_pattern.title()} {truss_panels}분할"
                if truss_girder_active
                else "사이드바에서 활성화 가능",
            )
        with ax_c2:
            render_kpi_card(
                "Section X-가새 최대 축력 (인장 / 압축 kN)",
                f"인장 {env_brace_t:.2f} / 압축 {env_brace_c:.2f} kN",
                f"단면적 {bracing_area_cm2:.1f} cm² · 양 끝단 베이",
            )
        st.write("")
    elif truss_girder_active or bracing_enabled:
        st.write("")
        ax_c1, ax_c2 = st.columns(2)
        with ax_c1:
            render_kpi_card(
                "트러스 사재 최대 축력 (인장 / 압축 kN)",
                f"인장 {env_tw_t:.2f} / 압축 {env_tw_c:.2f} kN" if truss_girder_active else "트러스 거더 OFF",
                f"규격 {params['arch_truss_web_spec']} · {truss_pattern.title()} {truss_panels}분할"
                if truss_girder_active
                else "사이드바에서 활성화 가능",
            )
        with ax_c2:
            render_kpi_card(
                "Section X-가새 최대 축력 (인장 / 압축 kN)",
                f"인장 {env_brace_main_t:.2f} / 압축 {env_brace_main_c:.2f} kN"
                if bracing_enabled
                else "X-가새 OFF",
                f"단면적 {bracing_area_cm2:.1f} cm²" if bracing_enabled else "사이드바에서 활성화 가능",
            )
        st.write("")

    # 오차 점검 알림
    exceeded_msgs: list[str] = []
    has_js_ref = cross_df["M 오차(%)"].notna().any() or cross_df["V 오차(%)"].notna().any()
    for _, row in cross_df.iterrows():
        m_err, v_err = row["M 오차(%)"], row["V 오차(%)"]
        parts = []
        if pd.notna(m_err) and float(m_err) > error_threshold:
            parts.append(f"M 오차 {float(m_err):.2f}%")
        if pd.notna(v_err) and float(v_err) > error_threshold:
            parts.append(f"V 오차 {float(v_err):.2f}%")
        if parts:
            exceeded_msgs.append(f"**{row['조합']}** ({', '.join(parts)})")

    if exceeded_msgs:
        st.warning(
            f"허용 오차 기준({error_threshold:.1f}%) 초과 조합: "
            + " · ".join(exceeded_msgs)
            + "\n\n3D 공간 강성(처마 트러스 거더 및 지붕·측벽 X-가새 하중 분배), 연동부 골짜기 편심 적설(`valley_snow_factor`), 또는 1D/3D 지점 조건 차이에 의한 영향인지 확인해 주세요."
        )
    elif has_js_ref:
        st.success(
            f"1D DSM 비교 대상 하중 조합이 모두 허용 오차 기준({error_threshold:.1f}%) 이내로 교차 검증되었습니다."
        )

    st.write("")

    # ---------------------------------------------------------------------------
    # 섹션 2: 3D 입체 프레임 조합별 상세 해석 결과표 (반력, 양압, 처짐, 트러스 사재·가새 축력)
    # ---------------------------------------------------------------------------
    st.markdown(
        '<div class="section-heading">2. 3D 입체 프레임 하중 조합별 상세 결과 (PyNiteFEA)</div>'
        '<div class="section-sub">최대 수직반력(Ry), 양압 최소(Ry_min), 수평반력(Rx, Rz), 최대 휨모멘트(Mmax), 전단력(Vmax), 지붕 처짐(δv), 처마 횡변위(δx, δz), 트러스 사재 및 X-가새 최대 인장/압축 축력을 출력합니다.</div>',
        unsafe_allow_html=True,
    )
    transposed_3d_df, formula_notes_3d = transpose_cross_dataframe_for_display(
        full_3d_df, index_name="해석 항목"
    )
    st.dataframe(
        style_3d_dataframe(transposed_3d_df),
        width="stretch",
        hide_index=False,
        height=min(560, 42 + 35 * len(transposed_3d_df)),
    )
    if formula_notes_3d:
        footnote_3d_items = " &nbsp;·&nbsp; ".join(
            f"<b>{html.escape(cid)}</b>: {html.escape(fm)}"
            for cid, fm in formula_notes_3d
        )
        st.markdown(
            f'<div style="font-size:0.78rem;color:#475569;line-height:1.65;margin-top:0.25rem;margin-bottom:0.5rem;'
            f'background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.55rem 0.75rem;">'
            f'<b>조합식 안내</b><br>{footnote_3d_items}'
            f"</div>",
            unsafe_allow_html=True,
        )

    # 양압 인발 발생 여부 요약
    lc5_ry_min = result_main["combo_results"]["LC5"]["ry_min_kn"]
    if lc5_ry_min < -0.05:
        st.warning(
            f"`LC5 (0.9D + 1.3Wx)`에서 지점 인발력(양압) **`{lc5_ry_min:.2f} kN`**이 감지되었습니다. "
            "기초 자중 및 앵커볼트 인발 저항력을 반드시 검토해 주세요."
        )

    st.write("")

    # ---------------------------------------------------------------------------
    # 섹션 3: 3D 변형도 및 반력도 다중 조합 비교 시각화 (Matplotlib 3D 그리드 + Plotly 3D)
    # ---------------------------------------------------------------------------
    st.markdown(
        '<div class="section-heading">3. 3D 변형 형상 및 지점 반력 시각화 (다중 하중 조합 동시 비교)</div>'
        '<div class="section-sub">여러 하중 조합의 원형 프레임(회색 점선) vs 변형 3D 형상(실선) 및 지점 반력 화살표를 동일한 시점·배율 기준으로 나란히 비교합니다.</div>',
        unsafe_allow_html=True,
    )

    combo_ids_all = [c[0] for c in LOAD_COMBOS_3D]
    governing_uls = str(data.get("governing", {}).get("uls_combo_id", "LC3"))
    default_combo = governing_uls if governing_uls in combo_ids_all else "LC3"

    recommended_combos, recommended_reasons = select_recommended_combos(
        result_3d=result_main,
        combo_ids_order=combo_ids_all,
        target_count=4,
    )
    if not recommended_combos:
        recommended_combos = [default_combo]

    rec_context_key = (
        file_hash,
        n_bays_z,
        bracing_enabled,
        round(bracing_area_cm2, 2),
        round(valley_snow_factor, 3),
        round(seismic_cs, 3),
        include_eave_chord,
        build_truss_girder,
        truss_pattern,
        truss_panels,
    )
    if (
        "multi_3d_selected_combos" not in st.session_state
        or st.session_state.get("active_rec_context_3d") != rec_context_key
    ):
        st.session_state["active_rec_context_3d"] = rec_context_key
        st.session_state["multi_3d_selected_combos"] = list(recommended_combos)
    else:
        st.session_state["multi_3d_selected_combos"] = [
            cid for cid in st.session_state["multi_3d_selected_combos"] if cid in combo_ids_all
        ]

    preset_col1, preset_col2 = st.columns([3.5, 1.5], vertical_alignment="center")
    with preset_col1:
        st.caption(
            "양압(들림)·최대 휨·최대 횡변위가 발생하는 보강·주의 조합을 자동 선별해 기본 선택합니다."
        )
    with preset_col2:
        if st.button(
            "보강·주의 필요 조합 자동 선택",
            key="btn_apply_recommended_combos_3d",
            width="stretch",
            help="3D 해석 결과에서 양압(Ry_min < 0), 최대 휨모멘트(Mmax), 최대 횡변위(δx/δz)가 발생하는 핵심 조합으로 되돌립니다.",
        ):
            st.session_state["multi_3d_selected_combos"] = list(recommended_combos)

    selected_combos = st.multiselect(
        "비교할 하중 조합 선택 (다중 선택 가능)",
        options=combo_ids_all,
        key="multi_3d_selected_combos",
        format_func=lambda cid: f"{cid} · {COMBO_FORMULA_MAP[cid]}"
        + (" [지배 ULS]" if cid == governing_uls else ""),
    )

    reason_parts = [
        f"**{cid}**({recommended_reasons[cid]})"
        for cid in recommended_combos
        if cid in recommended_reasons
    ]
    if reason_parts:
        st.info(f"자동 추천 이유: {', '.join(reason_parts)}")

    # 공통 시점·배율 및 단일 번들/PNG 기준 조합 컨트롤
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.6, 1.0, 1.0, 1.1, 1.1])
    with ctrl1:
        primary_options = selected_combos if selected_combos else combo_ids_all
        primary_default_idx = (
            0
            if selected_combos
            else (primary_options.index(default_combo) if default_combo in primary_options else 0)
        )
        primary_combo = st.selectbox(
            "단일 PNG · 번들 기준 조합",
            options=primary_options,
            index=primary_default_idx,
            format_func=lambda cid: f"{cid}" + (" [ULS]" if cid == governing_uls else ""),
            help="단일 pynite_3d_diagrams.png 및 struct_verification_bundle.json의 대표 이미지 기준 조합입니다.",
        )
    with ctrl2:
        view_elev = float(st.slider("시점 고도각 (Elev)", min_value=5, max_value=75, value=24, step=1))
    with ctrl3:
        view_azim = float(st.slider("시점 방위각 (Azim)", min_value=-180, max_value=180, value=-58, step=2))
    with ctrl4:
        auto_scale = st.checkbox("변형 배율 자동", value=True)
        manual_scale_val = (
            None
            if auto_scale
            else float(st.number_input("수동 배율", min_value=1.0, max_value=500.0, value=40.0, step=5.0))
        )
    with ctrl5:
        multi_png_layout = st.radio(
            "통합 PNG 배치",
            options=["2열 그리드", "1열 세로"],
            index=0,
            horizontal=False,
        )

    # 선택된 조합(및 기준 조합)에 대해 3D PNG 렌더링 수행 (동일 입력 시 세션 캐시 재사용)
    combos_to_render = list(dict.fromkeys((selected_combos or []) + [primary_combo]))
    multi_grid_cols = 2 if multi_png_layout == "2열 그리드" else 1
    png_render_cache_key = (
        file_hash,
        params_key,
        n_bays_z,
        bracing_enabled,
        bracing_area_cm2,
        valley_snow_factor,
        seismic_cs,
        include_eave_chord,
        build_truss_girder,
        truss_pattern,
        truss_panels,
        tuple(combos_to_render),
        tuple(selected_combos or []),
        view_elev,
        view_azim,
        manual_scale_val,
        multi_grid_cols,
    )
    cached_png_bundle = st.session_state.get("_tab3d_png_cache")
    if isinstance(cached_png_bundle, dict) and cached_png_bundle.get("key") == png_render_cache_key:
        rendered_map = cached_png_bundle["rendered_map"]
        combo_png_items = cached_png_bundle["combo_png_items"]
        combined_3d_png_bytes = cached_png_bundle["combined_3d_png_bytes"]
        combined_3d_err_tb = cached_png_bundle["combined_3d_err_tb"]
        zip_3d_png_bytes = cached_png_bundle["zip_3d_png_bytes"]
        zip_3d_err_tb = cached_png_bundle["zip_3d_err_tb"]
    else:
        rendered_map = {}
        for cid in combos_to_render:
            rendered_map[cid] = build_3d_diagram_png_bytes(
                result_3d=result_main,
                combo_id=cid,
                elev=view_elev,
                azim=view_azim,
                manual_scale=manual_scale_val,
                dpi=150,
            )
        combo_png_items = [
            (cid, rendered_map[cid][0], rendered_map[cid][1])
            for cid in selected_combos
            if rendered_map[cid][0] is not None
        ]
        combined_3d_png_bytes, combined_3d_err_tb = build_combined_3d_png_bytes(
            combo_png_items=combo_png_items,
            result_3d=result_main,
            cols=multi_grid_cols,
        )
        zip_3d_png_bytes, zip_3d_err_tb = build_individual_3d_png_zip_bytes(
            combo_png_items=combo_png_items,
        )
        st.session_state["_tab3d_png_cache"] = {
            "key": png_render_cache_key,
            "rendered_map": rendered_map,
            "combo_png_items": combo_png_items,
            "combined_3d_png_bytes": combined_3d_png_bytes,
            "combined_3d_err_tb": combined_3d_err_tb,
            "zip_3d_png_bytes": zip_3d_png_bytes,
            "zip_3d_err_tb": zip_3d_err_tb,
        }

    diagram_png_bytes, primary_scale, primary_err_tb = rendered_map[primary_combo]
    n_zip_imgs = len(combo_png_items)
    zip_file_name = (
        f"{project_prefix}_pynite_3d_diagrams_{n_zip_imgs}개.zip"
        if project_prefix
        else f"pynite_3d_diagrams_{n_zip_imgs}개.zip"
    )

    tab_plotly, tab_grid = st.tabs(
        [
            "인터랙티브 3D 컬러 컨투어 뷰어 (Plotly · 회전/확대)",
            f"다중 조합 3D 비교 그리드 (Matplotlib · {len(selected_combos)}개 · 리포트/ZIP)",
        ]
    )

    plotly_fig: Any = None
    plotly_cid: str = primary_combo
    plotly_mode_label: str = "변위 컨투어 (Displacement)"
    plotly_view_mode: str = "displacement"
    plotly_force_metric: str = "moment"

    # 1~4단계 및 현재 설정 모델 목록 (중복 계산 없이 stage_results_list 재사용)
    _stage_toggle_to_id = {
        (False, False, False): "stage1",
        (True, False, False): "stage2",
        (True, True, False): "stage3",
        (True, True, True): "stage4",
    }
    _cur_toggle_key = (bool(include_eave_chord), bool(build_truss_girder), bool(bracing_enabled))
    report_viewer_models: list[tuple[str, str, dict[str, Any]]] = [
        ("stage1", "1단계 · 3D 기본 (보강 OFF)", stage_results_list[0][3]),
        ("stage2", "2단계 · +처마 하현재 타이", stage_results_list[1][3]),
        ("stage3", "3단계 · +트러스 거더 래티스", stage_results_list[2][3]),
        ("stage4", "4단계 · +X-가새 (최종 모델)", stage_results_list[3][3]),
    ]
    if _cur_toggle_key in _stage_toggle_to_id:
        default_viewer_model_id = _stage_toggle_to_id[_cur_toggle_key]
    else:
        report_viewer_models.append(("current", "현재 사이드바 설정 모델", result_main))
        default_viewer_model_id = "current"
    viewer_model_lookup = {m_id: (m_lbl, m_res) for m_id, m_lbl, m_res in report_viewer_models}
    selected_plotly_model_id = default_viewer_model_id

    with tab_plotly:
        if PLOTLY_AVAILABLE:
            plotly_target_opts = selected_combos if selected_combos else [primary_combo]
            p_ctrl0, p_ctrl1, p_ctrl2 = st.columns([1.4, 1.4, 2.2])
            with p_ctrl0:
                model_id_opts = [m_id for m_id, _, _ in report_viewer_models]
                default_m_idx = (
                    model_id_opts.index(default_viewer_model_id)
                    if default_viewer_model_id in model_id_opts
                    else len(model_id_opts) - 1
                )
                selected_plotly_model_id = st.selectbox(
                    "구조 모델 선택 (보강 단계)",
                    options=model_id_opts,
                    index=default_m_idx,
                    key="plotly_3d_model_selector",
                    format_func=lambda mid: viewer_model_lookup[mid][0],
                )
            with p_ctrl1:
                plotly_cid = st.selectbox(
                    "인터랙티브 3D 뷰어 표시 조합",
                    options=plotly_target_opts,
                    index=0,
                    key="plotly_3d_combo_selector",
                    format_func=lambda cid: f"{cid} · {COMBO_FORMULA_MAP[cid]}",
                )
            with p_ctrl2:
                plotly_mode_label = st.radio(
                    "3D 컬러 컨투어 표시 모드",
                    options=[
                        "변위 컨투어 (Displacement)",
                        "부재력 컨투어 (Axial / Moment)",
                        "반력 벡터 (Support Reactions)",
                    ],
                    index=0,
                    horizontal=True,
                    key="plotly_3d_view_mode_selector",
                )

            if plotly_mode_label.startswith("변위"):
                plotly_view_mode = "displacement"
            elif plotly_mode_label.startswith("부재력"):
                plotly_view_mode = "force"
            else:
                plotly_view_mode = "reactions"

            plotly_force_metric = "moment"
            if plotly_view_mode == "force":
                force_sub_label = st.radio(
                    "부재력 컨투어 항목",
                    options=["휨모멘트 |M| (kN·m)", "축력 N (kN · 인장+/압축-)"],
                    index=0,
                    horizontal=True,
                    key="plotly_3d_force_metric_selector",
                )
                plotly_force_metric = "axial" if "축력" in force_sub_label else "moment"

            p_model_label, p_model_res = viewer_model_lookup[selected_plotly_model_id]
            p_res = p_model_res["combo_results"][plotly_cid]
            p_scale = (
                rendered_map[plotly_cid][1]
                if p_model_res is result_main and plotly_cid in rendered_map
                else _compute_3d_scale_factor(
                    p_model_res["node_coords"],
                    p_res["disp_by_node"],
                    manual_scale=manual_scale_val,
                )
            )
            p_truss_active = bool(p_model_res.get("truss_girder_active", False))
            p_truss_cap = (
                f" · 트러스 사재 인장 `{p_res['truss_web_tension_max_kn']:.2f} kN` / 압축 `{p_res['truss_web_compression_max_kn']:.2f} kN`"
                if p_truss_active
                else ""
            )
            st.caption(
                f"선택 모델: **{p_model_label}** · 조합: **{plotly_cid}** · 확대 배율 **×{p_scale:.1f}** · "
                f"Mmax `{p_res['m_max_knm']:.2f} kN·m` · Vmax `{p_res['v_max_kn']:.2f} kN` · "
                f"Ry_min `{p_res['ry_min_kn']:.2f} kN` · δv `{p_res['roof_dv_mm']:.2f} mm` · δx `{p_res['eave_dx_mm']:.2f} mm` · "
                f"가새 인장 `{p_res['brace_tension_max_kn']:.2f} kN` / 압축 `{p_res['brace_compression_max_kn']:.2f} kN`"
                f"{p_truss_cap}"
            )
            try:
                plotly_fig = build_plotly_3d_figure(
                    p_model_res,
                    plotly_cid,
                    p_scale,
                    view_mode=plotly_view_mode,
                    force_metric=plotly_force_metric,
                )
                if plotly_fig is not None:
                    st.plotly_chart(plotly_fig, width="stretch")
            except Exception:
                st.error("Plotly 3D 뷰어 렌더링 중 오류가 발생했습니다.")
                st.code(traceback.format_exc(), language="text")
        else:
            st.warning(
                "현재 실행 환경에 `plotly` 패키지가 설치되어 있지 않아 인터랙티브 3D 뷰어를 표시할 수 없습니다.\n\n"
                f"- 감지된 오류: `{PLOTLY_IMPORT_ERROR}`\n"
                "- 해결 방법: GitHub 저장소 루트의 `requirements.txt`에 **`plotly>=5.20.0`**을 추가해 커밋(또는 로컬에서 `pip install plotly`)한 뒤 앱을 재배포/새로고침해 주세요."
            )

    with tab_grid:
        if not selected_combos:
            st.info("상단에서 비교할 하중 조합을 1개 이상 선택해 주세요.")
        else:
            n_cols = 1 if len(selected_combos) == 1 else 2
            for row_start in range(0, len(selected_combos), n_cols):
                row_combos = selected_combos[row_start : row_start + n_cols]
                cols = st.columns(n_cols) if n_cols > 1 else [st.container()]
                for col_slot, cid in zip(cols, row_combos):
                    png_b, sc_val, err_tb = rendered_map[cid]
                    c_res = result_main["combo_results"][cid]
                    uls_tag = " [지배 ULS]" if cid == governing_uls else ""
                    with col_slot:
                        with st.container(border=True):
                            st.markdown(
                                f"**{cid}** · {COMBO_FORMULA_MAP[cid]}{uls_tag} "
                                f"&nbsp;·&nbsp; 확대 배율 **×{sc_val:.1f}**"
                            )
                            truss_cap = (
                                f" · 트러스 사재 `{c_res['truss_web_axial_max_kn']:.2f} kN` "
                                f"(인장 `{c_res['truss_web_tension_max_kn']:.2f}` / 압축 `{c_res['truss_web_compression_max_kn']:.2f}`)"
                                if truss_girder_active
                                else ""
                            )
                            st.caption(
                                f"Mmax `{c_res['m_max_knm']:.2f} kN·m` · Vmax `{c_res['v_max_kn']:.2f} kN` · "
                                f"Ry_min `{c_res['ry_min_kn']:.2f} kN` · "
                                f"δv `{c_res['roof_dv_mm']:.2f} mm` · δx `{c_res['eave_dx_mm']:.2f} mm` · "
                                f"가새 최대축력 `{c_res['brace_axial_max_kn']:.2f} kN` "
                                f"(인장 `{c_res['brace_tension_max_kn']:.2f}` / 압축 `{c_res['brace_compression_max_kn']:.2f}`)"
                                f"{truss_cap}"
                            )
                            if err_tb:
                                st.error(f"{cid} Matplotlib 3D PNG 생성 중 오류가 발생했습니다.")
                                st.code(err_tb, language="text")
                            elif png_b is not None:
                                st.image(png_b, width="stretch")
                            else:
                                st.warning(f"{cid} 3D 이미지를 생성하지 못했습니다.")

    if combined_3d_err_tb:
        st.error("다중 조합 통합 PNG 합성 중 오류가 발생했습니다.")
        st.code(combined_3d_err_tb, language="text")

    st.write("")

    # ---------------------------------------------------------------------------
    # 섹션 4: greenhouse_feed_app 역연동 다운로드 (4열: CSV / 단일 PNG / 다중 통합 PNG / 번들 JSON)
    # ---------------------------------------------------------------------------
    st.markdown(
        '<div class="section-heading">4. greenhouse_feed_app 역연동 파일 내보내기</div>'
        '<div class="section-sub">교차 검증표 CSV, 단일 3D PNG, 선택된 다중 조합 통합 3D PNG, 그리고 greenhouse_feed_app의 "③ 3D FEA → FEED (PNG) UP"과 바로 호환되는 번들 JSON을 다운로드합니다.</div>',
        unsafe_allow_html=True,
    )

    csv_bytes = build_csv_bytes(cross_df)
    pynite_3d_meta = {
        "n_bays_z": n_bays_z,
        "bracing_enabled": bracing_enabled,
        "bracing_area_cm2": bracing_area_cm2,
        "valley_snow_factor": valley_snow_factor,
        "seismic_cs": seismic_cs,
        "include_eave_chord": include_eave_chord,
        "build_truss_girder": build_truss_girder,
        "truss_girder_active": truss_girder_active,
        "truss_pattern": truss_pattern,
        "truss_panels": truss_panels,
        "arch_truss_web_spec": params["arch_truss_web_spec"],
        "truss_web_A_cm2": round(params["truss_web_A_m2"] * 1e4, 3),
        "arch_tie_beam_spec": params["arch_tie_beam_spec"],
        "arch_purlin_spec": params["arch_purlin_spec"],
        "arch_side_girt_spec": params["arch_side_girt_spec"],
        "span_m": params["span_m"],
        "section_bay_m": params["section_bay_m"],
        "eave_h_m": params["eave_h_m"],
        "roof_h_m": params["roof_h_m"],
        "truss_height_m": eff_truss_h_m,
        "frame_spans": params["frame_spans"],
        "base_support": params["base_support"],
        "n_nodes": result_main["n_nodes"],
        "n_members": result_main["n_members"],
        "n_braces": result_main["n_braces"],
        "n_truss_chords": result_main["n_truss_chords"],
        "n_truss_webs": result_main["n_truss_webs"],
        "truss_web_tension_max_kn": round(env_tw_t, 2),
        "truss_web_compression_max_kn": round(env_tw_c, 2),
    }
    bundle_json_bytes = build_bundle_json_bytes(
        cross_df=cross_df,
        full_3d_df=full_3d_df,
        combo_id=primary_combo,
        selected_combos=selected_combos if selected_combos else [primary_combo],
        tolerance_pct=error_threshold,
        diagram_png_bytes=diagram_png_bytes,
        combined_diagram_png_bytes=combined_3d_png_bytes,
        pynite_3d_meta=pynite_3d_meta,
    )

    if zip_3d_err_tb:
        st.error("개별 PNG ZIP 아카이브 생성 중 오류가 발생했습니다.")
        st.code(zip_3d_err_tb, language="text")

    # ② CSV 다운로드 (다크/강조 primary 버튼)
    csv_btn_col, _csv_sp = st.columns([1.8, 2.2])
    with csv_btn_col:
        st.download_button(
            label="② 3D FEA 결과 → FEED (CSV) DN",
            data=csv_bytes,
            file_name="struct_verification.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )

    # ③ PNG / ZIP / 통합 번들 JSON 그룹 박스
    with st.container(border=True):
        st.markdown(
            '<div style="font-size:0.84rem;font-weight:700;color:#0f172a;margin-bottom:0.5rem;">'
            '③ 3D FEA → FEED (PNG) DN'
            '</div>',
            unsafe_allow_html=True,
        )
        d2, d3, d4, d5 = st.columns(4)
        with d2:
            st.download_button(
                label=f"단일 3D PNG ({primary_combo})",
                data=diagram_png_bytes or b"",
                file_name="pynite_3d_diagrams.png",
                mime="image/png",
                disabled=diagram_png_bytes is None,
                width="stretch",
            )
        with d3:
            st.download_button(
                label=f"다중 통합 3D PNG ({len(combo_png_items)}개)",
                data=combined_3d_png_bytes or b"",
                file_name="pynite_3d_diagrams_multi.png",
                mime="image/png",
                disabled=combined_3d_png_bytes is None,
                width="stretch",
            )
        with d4:
            st.download_button(
                label=f"개별 PNG 일괄 다운로드 (ZIP · {n_zip_imgs}개)",
                data=zip_3d_png_bytes or b"",
                file_name=zip_file_name,
                mime="application/zip",
                disabled=zip_3d_png_bytes is None,
                width="stretch",
            )
        with d5:
            st.download_button(
                label=f"통합 번들 JSON ({primary_combo})",
                data=bundle_json_bytes,
                file_name="struct_verification_bundle.json",
                mime="application/json",
                width="stretch",
            )

    report_png_items = (
        combo_png_items
        if combo_png_items
        else ([(primary_combo, diagram_png_bytes, primary_scale)] if diagram_png_bytes is not None else [])
    )
    default_report_title = extract_default_report_title(data, source_label)
    if st.session_state.get("active_report_title_hash_3d") != file_hash:
        st.session_state["active_report_title_hash_3d"] = file_hash
        st.session_state["report_title_3d"] = default_report_title
    report_title_input_val = str(st.session_state.get("report_title_3d") or "").strip()
    report_project_name = report_title_input_val or default_report_title
    report_file_prefix = project_prefix or sanitize_filename_prefix(report_project_name)
    report_file_name = (
        f"{report_file_prefix}_3d_structural_report.html"
        if report_file_prefix
        else "greenhouse_3d_structural_report.html"
    )
    report_cache_key = (
        png_render_cache_key,
        report_project_name,
        source_label,
        governing_uls,
        error_threshold,
        stage_combo_id,
        selected_plotly_model_id,
        plotly_cid,
        plotly_view_mode,
        plotly_force_metric,
    )
    cached_report_bundle = st.session_state.get("_tab3d_report_cache")
    if isinstance(cached_report_bundle, dict) and cached_report_bundle.get("key") == report_cache_key:
        html_report_bytes = cached_report_bundle["bytes"]
    else:
        html_report_bytes = build_3d_html_report_bytes(
            project_name=report_project_name,
            source_label=source_label,
            params=params,
            pynite_3d_meta=pynite_3d_meta,
            result_main=result_main,
            governing_uls=governing_uls,
            error_threshold=error_threshold,
            stage_combo_id=stage_combo_id,
            stage_df=stage_df,
            stage_js_m=stage_js_m,
            stage_js_ry=stage_js_ry,
            stage_detail_entries=stage_detail_entries,
            combo_png_items=report_png_items,
            recommended_reasons=recommended_reasons,
            plotly_fig=plotly_fig,
            plotly_cid=plotly_cid,
            plotly_mode_label=plotly_mode_label,
            viewer_models=report_viewer_models,
            default_model_id=selected_plotly_model_id,
            plotly_view_mode=plotly_view_mode,
            plotly_force_metric=plotly_force_metric,
            selected_combos=selected_combos if selected_combos else [primary_combo],
            stage_results_list=stage_results_list,
            a000_png_bytes=None,
            a000_meta=None,
        )
        st.session_state["_tab3d_report_cache"] = {
            "key": report_cache_key,
            "bytes": html_report_bytes,
        }

    # 상단 슬롯에 리포트 제목 편집 + '3D 구조해석 리포트 HTML 다운로드' 버튼 배치
    with top_report_slot.container(border=True):
        rep_title_col, rep_btn_col = st.columns([2.65, 1.55], vertical_alignment="bottom")
        with rep_title_col:
            st.text_input(
                "리포트 제목 (HTML · PDF 헤더에 반영)",
                key="report_title_3d",
                placeholder="예: 텍사스 딸기 스마트팜 1만평 (유리온실 개념설계)",
                help="제목을 수정한 뒤 Enter를 누르거나 바깥을 클릭하면 HTML/PDF 리포트 헤더와 파일명에 즉시 반영됩니다.",
            )
        with rep_btn_col:
            st.download_button(
                label="3D 구조해석 리포트 HTML 다운로드",
                data=html_report_bytes,
                file_name=report_file_name,
                mime="text/html; charset=utf-8",
                type="primary",
                width="stretch",
                key="btn_top_3d_html_report_download",
                help="1-1 요약표, 1-2~1-5 단계별 상세표, 다중 조합 3D 정적 비교 이미지 전체, 인터랙티브 Plotly 3D 뷰어가 모두 포함된 단독 HTML 리포트(인쇄/PDF 대응)입니다.",
            )
        st.markdown(
            '<div style="font-size:0.80rem;color:#475569;line-height:1.4;margin-top:2px;">'
            '<strong style="color:#1e3a8a;">FEED 리포트 통합 양식 (HTML · A4 PDF 인쇄 대응)</strong> · '
            '브라우저에서 열어 제목을 클릭해도 바로 수정 가능 · <code>Ctrl+P</code>(인쇄)로 A4 PDF 저장'
            '</div>',
            unsafe_allow_html=True,
        )

    freecad_script_bytes = build_freecad_script_bytes(
        data=data,
        params=params,
        pynite_3d_meta=pynite_3d_meta,
    )
    fc_btn_col, fc_guide_col = st.columns([1.55, 2.45])
    with fc_btn_col:
        st.download_button(
            label="FreeCAD 3D CAD/BIM 스크립트 (.py)",
            data=freecad_script_bytes,
            file_name="generate_freecad_model.py",
            mime="text/x-python",
            width="stretch",
            help="현재 3D 온실 모델 치수·단면·트러스·X-브레이싱을 실제 3D 사각관 솔리드(STEP/DXF)로 생성하는 FreeCAD 독립 실행 스크립트입니다.",
        )
    with fc_guide_col:
        st.markdown(
            '<div style="font-size:0.82rem;color:#475569;padding-top:0.52rem;line-height:1.4;">'
            '다운로드 후 PC의 FreeCAD 명령줄에서 <code>freecadcmd generate_freecad_model.py</code> 실행'
            '</div>',
            unsafe_allow_html=True,
        )

    fem_script_bytes = build_truss_joint_fem_script_bytes(
        data=data,
        params=params,
        pynite_3d_meta=pynite_3d_meta,
        result_main=result_main,
        combo_id=primary_combo,
    )
    fem_btn_col, fem_guide_col = st.columns([1.55, 2.45])
    with fem_btn_col:
        st.download_button(
            label=f"접합부 국부 응력(FEM) 스크립트 ({primary_combo} · .py)",
            data=fem_script_bytes,
            file_name="generate_truss_joint_fem.py",
            mime="text/x-python",
            width="stretch",
            help=f"선택 조합({primary_combo})의 기둥 축력·전단력 및 트러스 상·하현재 최대 축력을 자동 반영한 FreeCAD FEM/CalculiX 국부 응력 해석 스크립트입니다.",
        )
    with fem_guide_col:
        st.markdown(
            '<div style="font-size:0.82rem;color:#475569;padding-top:0.52rem;line-height:1.4;">'
            '다운로드 후 FreeCAD에서 스크립트 실행 → FEM 워크벤치에서 CalculiX 해석 (von Mises 응력 확인)'
            '</div>',
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------------------------
    # 하단 엔진 및 건축 인허가 안내 문구 (engine_note 동일)
    # ---------------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="disclaimer-box">
            <strong>[해석 엔진 및 건축 인허가 안내]</strong><br/>
            {html.escape(ENGINE_NOTE)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_a000_drawing_tab() -> None:
    """`A-000 도면 미리보기 / DXF` 전용 탭을 렌더링합니다 (3D 구조해석 탭과 상태 완전 격리)."""
    if "a000_show_uploader" not in st.session_state:
        st.session_state["a000_show_uploader"] = True
    if "a000_uploaded_bytes" not in st.session_state:
        st.session_state["a000_uploaded_bytes"] = None
    if "a000_uploaded_name" not in st.session_state:
        st.session_state["a000_uploaded_name"] = None
    if "a000_uploader_had_file" not in st.session_state:
        st.session_state["a000_uploader_had_file"] = False

    with st.container(border=True):
        a000_header_slot = st.empty()
        ub_col, _ub_sp = st.columns([1.8, 4.7])
        with ub_col:
            if st.button("④ FEED 결과 (JSON) UP", type="primary", width="stretch", key="btn_upload_a000_feed_json"):
                st.session_state["a000_show_uploader"] = not st.session_state["a000_show_uploader"]
                if not st.session_state["a000_show_uploader"]:
                    st.session_state["a000_uploader_had_file"] = False

        a000_uploaded_file = None
        if st.session_state["a000_show_uploader"]:
            a000_uploaded_file = st.file_uploader(
                "④ FEED 결과 (JSON) DN으로 저장한 결과 JSON 파일 선택",
                type=["json"],
                key="a000_feed_result_json_uploader",
            )
            if a000_uploaded_file is not None:
                st.session_state["a000_uploaded_bytes"] = a000_uploaded_file.getvalue()
                st.session_state["a000_uploaded_name"] = a000_uploaded_file.name
                st.session_state["a000_uploader_had_file"] = True
            elif st.session_state.get("a000_uploader_had_file", False):
                st.session_state["a000_uploaded_bytes"] = None
                st.session_state["a000_uploaded_name"] = None
                st.session_state["a000_uploader_had_file"] = False

    a000_raw_bytes = st.session_state.get("a000_uploaded_bytes")
    a000_source_name = st.session_state.get("a000_uploaded_name")

    if not a000_raw_bytes or not a000_source_name:
        a000_header_slot.markdown(
            """
            <div class="wb-title">A-000 기초 평면도 · 남측 입면도 (CAD 없이 미리보기 / DXF 다운로드)</div>
            <div class="wb-meta">FEED 계산기에서 <strong>④ FEED 결과 (JSON) DN</strong>으로 저장한 결과 JSON 파일을 업로드하면 전체 부지 배치 평면도·남측 입면도를 생성합니다.</div>
            """,
            unsafe_allow_html=True,
        )
        st.info(A000_UPLOAD_GUIDE_MSG)
        return

    if not EZDXF_AVAILABLE:
        a000_header_slot.markdown(
            f"""
            <div class="wb-title">A-000 기초 평면도 · 남측 입면도 (CAD 없이 미리보기 / DXF 다운로드)</div>
            <div class="wb-meta">업로드 파일: {html.escape(str(a000_source_name))}</div>
            """,
            unsafe_allow_html=True,
        )
        st.warning(
            "A-000 DXF 자동 생성 및 도면 미리보기 기능을 사용하려면 `ezdxf` 패키지가 필요합니다.\n\n"
            f"- 임포트 오류: `{EZDXF_IMPORT_ERROR}`\n"
            "- 해결 방법: `requirements.txt`에 `ezdxf>=1.3.0`을 추가하거나 `pip install ezdxf>=1.3.0`으로 설치해 주세요."
        )
        return

    with st.spinner("A-000 도면을 생성하고 있습니다..."):
        a000_art = _build_a000_artifacts_from_json_bytes(a000_raw_bytes, dpi=135)

    art_status = str(a000_art.get("status", ""))
    if art_status == "parse_error":
        a000_header_slot.markdown(
            f"""
            <div class="wb-title">A-000 기초 평면도 · 남측 입면도 (CAD 없이 미리보기 / DXF 다운로드)</div>
            <div class="wb-meta">업로드 파일: {html.escape(str(a000_source_name))}</div>
            """,
            unsafe_allow_html=True,
        )
        st.error(f"JSON 파일 파싱 중 오류가 발생했습니다: {a000_art.get('error', '')}")
        return

    if art_status == "invalid_schema":
        a000_header_slot.markdown(
            f"""
            <div class="wb-title">A-000 기초 평면도 · 남측 입면도 (CAD 없이 미리보기 / DXF 다운로드)</div>
            <div class="wb-meta">업로드 파일: {html.escape(str(a000_source_name))}</div>
            """,
            unsafe_allow_html=True,
        )
        st.warning(A000_UPLOAD_GUIDE_MSG)
        return

    plan_meta: dict[str, Any] | None = a000_art.get("plan_meta")
    a000_dxf_bytes: bytes | None = a000_art.get("dxf_bytes")
    a000_dxf_err: str | None = a000_art.get("dxf_err")
    a000_preview_png_bytes: bytes | None = a000_art.get("png_bytes")
    a000_preview_err: str | None = a000_art.get("preview_err")
    a000_dxf_file_name = str(a000_art.get("dxf_file_name") or "A-000_plan.dxf")

    if plan_meta is not None:
        span_hdr = float(plan_meta.get("span_m", 8.0))
        spans_hdr = int(plan_meta.get("frame_spans", 2))
        len_hdr = float(plan_meta.get("length_m", 13.5))
        mgmt_side_hdr = _normalize_mgmt_side(plan_meta.get("mgmt_side", "east"))
        side_hdr = MGMT_SIDE_SHORT_KR.get(mgmt_side_hdr, "동측")
        mgmt_w_hdr = float(plan_meta.get("mgmt_width_m", 32.0))
        has_east_elev_hdr = (
            mgmt_side_hdr in ("north", "south")
            or (
                str(plan_meta.get("tank_location", "indoor")) == "outdoor"
                and float(plan_meta.get("yard_width_m", 0.0)) > 0.0
                and str(plan_meta.get("tank_yard_side", "adjacent")) == "north"
            )
        )
        elev_title_str = "남측·동측 입면도" if has_east_elev_hdr else "남측 입면도"
        a000_header_slot.markdown(
            f"""
            <div class="wb-title">A-000 기초 평면도 · {elev_title_str} (CAD 없이 미리보기 / DXF 다운로드)</div>
            <div class="wb-meta">
                파일: {html.escape(str(a000_source_name))} &nbsp;·&nbsp;
                재배동 {span_hdr:.1f}m × {spans_hdr}연동 = {span_hdr * spans_hdr:.1f}m (L={len_hdr:.1f}m) &nbsp;·&nbsp;
                관리동 {mgmt_w_hdr:.1f}m ({side_hdr})
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        has_east_elev_hdr = False
        elev_title_str = "남측 입면도"
        a000_header_slot.markdown(
            f"""
            <div class="wb-title">A-000 기초 평면도 · 남측 입면도 (CAD 없이 미리보기 / DXF 다운로드)</div>
            <div class="wb-meta">업로드 파일: {html.escape(str(a000_source_name))}</div>
            """,
            unsafe_allow_html=True,
        )

    if a000_dxf_err is not None or a000_dxf_bytes is None or plan_meta is None:
        st.error("A-000 DXF 생성 중 오류가 발생했습니다.")
        if a000_dxf_err:
            st.code(a000_dxf_err, language="text")
        return

    dxf_btn_col, dxf_guide_col = st.columns([1.55, 2.45])
    with dxf_btn_col:
        st.download_button(
            label=f"A-000 기초 평면도 · {elev_title_str} (.dxf)",
            data=a000_dxf_bytes,
            file_name=a000_dxf_file_name,
            mime="application/dxf",
            type="primary",
            width="stretch",
            help=f"재배동·관리동 평면도(그리드·치수·복도·북측 단열벽·X-가새·설비 탱크)와 {elev_title_str}(1:1 정투영)가 6개 표준 레이어(mm 단위)로 구성된 AutoCAD R2010 DXF 파일입니다.",
        )
    with dxf_guide_col:
        st.markdown(
            '<div style="font-size:0.82rem;color:#475569;padding-top:0.52rem;line-height:1.4;">'
            '브라우저에서 바로 확인 가능 · 건축사사무소 후편집(관리동 내부 실 배치 등) 시에만 <code>.dxf</code> 파일 전달'
            '</div>',
            unsafe_allow_html=True,
        )

    with st.expander("A-000 도면 미리보기 (PNG · CAD 불필요)", expanded=True):
        if a000_preview_png_bytes is not None:
            side_label_kr = MGMT_SIDE_SHORT_KR.get(str(plan_meta.get("mgmt_side", "east")), "동측")
            north_label_kr = "북측 100mm 우레탄 판넬" if plan_meta.get("north_is_urethane") else "표준 외피"
            tanks_info = plan_meta.get("tanks") if isinstance(plan_meta.get("tanks"), dict) else {}
            hot_d = float(tanks_info.get("hot_buffer_dia_m", 7.7))
            cold_d = float(tanks_info.get("cold_buffer_dia_m", 10.6))
            comb_d = float(tanks_info.get("combined_buffer_dia_m", max(hot_d, cold_d)))
            raw_m3_cap = float(tanks_info.get("raw_tank_m3", 92.0))
            raw_cnt_cap = int(tanks_info.get("raw_tank_count", 2))
            tank_cfg_val = str(plan_meta.get("buffer_tank_config", "split"))
            tank_loc_val = str(plan_meta.get("tank_location", "indoor"))
            yard_side_val = str(plan_meta.get("tank_yard_side", "adjacent"))
            yard_w_val = float(plan_meta.get("yard_width_m", 0.0))
            if tank_cfg_val == "combined":
                buf_cap_str = f"냉·온수 겸용 Ø{comb_d:.2f}m"
            else:
                buf_cap_str = f"온수 Ø{hot_d:.2f}m / 냉수 Ø{cold_d:.2f}m"
            loc_cap_str = (
                f"옥외 야드({'북측 배면' if yard_side_val == 'north' else '관리동 인접'} {yard_w_val:.0f}m)"
                if tank_loc_val == "outdoor" and yard_w_val > 0.0
                else "관리동 내부"
            )
            span_cap = float(plan_meta.get("span_m", 8.0))
            spans_cap = int(plan_meta.get("frame_spans", 2))
            len_cap = float(plan_meta.get("length_m", 13.5))
            mgmt_w_cap = float(plan_meta.get("mgmt_width_m", 32.0))
            corr_w_cap = float(plan_meta.get("corridor_w_m", 4.5))
            st.image(
                a000_preview_png_bytes,
                caption=(
                    f"A-000 1층 평면도 · {elev_title_str} ({plan_meta.get('project_name', '그린하우스 A-000')}) | "
                    f"재배동 {span_cap:.1f}m×{spans_cap}연동={span_cap * spans_cap:.1f}m "
                    f"(L={len_cap:.1f}m) · "
                    f"관리동 {mgmt_w_cap:.1f}m({side_label_kr}) · "
                    f"중앙 복도 {corr_w_cap:.1f}m · {north_label_kr} · "
                    f"{loc_cap_str} · {buf_cap_str} / "
                    f"원수 {raw_m3_cap:.1f}m³×{raw_cnt_cap}기"
                ),
                width="stretch",
            )
            if _find_korean_ttf_font()[0] is None:
                st.caption(
                    "※ 현재 실행 서버에 한글 TTF 폰트가 설치되어 있지 않아 PNG 미리보기는 영문/숫자 표기로 표시됩니다. "
                    "상단에서 다운로드하는 `.dxf` 원본 파일에는 한글 표기가 그대로 포함되어 있습니다."
                )
        else:
            st.warning(
                "A-000 도면 PNG 미리보기 렌더링에 실패했습니다. 상단의 다운로드 버튼으로 `.dxf` 원본 파일은 정상 저장할 수 있습니다."
            )
            if a000_preview_err:
                st.code(a000_preview_err, language="text")


SOLAR_UPLOAD_GUIDE_MSG = (
    "FEED 계산기에서 '④ FEED 결과 (JSON) DN'으로 저장한 결과 JSON 파일을 "
    "'A-000 도면 미리보기 / DXF' 탭에서 먼저 업로드해 주세요."
)


@st.cache_data(show_spinner=False, max_entries=8)
def _parse_feed_json_for_solar(raw_bytes: bytes) -> dict[str, Any]:
    """2번 탭의 `④ FEED 결과 (JSON)` 바이트를 파싱·검증하고 `extract_plan_drawing_meta()` 결과를 반환합니다."""
    try:
        raw_data = json.loads(raw_bytes.decode("utf-8-sig"))
    except Exception as exc:
        return {"status": "parse_error", "error": str(exc)}
    if not is_valid_feed_result_json_for_a000(raw_data):
        return {"status": "invalid_schema"}
    plan_meta = extract_plan_drawing_meta(raw_data, None, None)
    return {
        "status": "ok",
        "raw_data": raw_data,
        "plan_meta": plan_meta,
    }


_ST_FRAGMENT = getattr(st, "fragment", getattr(st, "experimental_fragment", lambda fn: fn))


@_ST_FRAGMENT
def _render_solar_time_interactive_block(
    cfg: Any,
    geom: dict[str, Any],
    selected_date: date,
    day_eph: dict[str, Any],
    day_series: dict[str, Any],
) -> None:
    """일출~일몰 시각 슬라이더·표시 모드·실시간 KPI·3D/평면/히트맵·시간별 곡선을 독립 프래그먼트로 렌더링합니다."""
    if _solar_mod is None:
        return

    sr_min = day_eph["sunrise_min"] if day_eph["sunrise_min"] is not None else 360.0
    ss_min = day_eph["sunset_min"] if day_eph["sunset_min"] is not None else 1080.0
    t_start = max(0, int(math.ceil(sr_min / 5.0) * 5))
    t_end = min(1435, int(math.floor(ss_min / 5.0) * 5))
    if t_end <= t_start:
        t_start, t_end = 360, 1080
    time_mins_opts = list(range(t_start, t_end + 1, 5))
    time_str_opts = [_solar_mod.minutes_to_hhmm(float(m)) for m in time_mins_opts]

    cur_t_str = str(st.session_state.get("solar_selected_time_str", "10:00"))
    if cur_t_str not in time_str_opts:
        try:
            hh_c, mm_c = map(int, cur_t_str.split(":"))
            target_m = hh_c * 60 + mm_c
        except Exception:
            target_m = int(round(day_eph["noon_min"]))
        nearest_m = min(time_mins_opts, key=lambda m: abs(m - target_m))
        st.session_state["solar_selected_time_str"] = _solar_mod.minutes_to_hhmm(float(nearest_m))

    with st.container(border=True):
        t_col, m_col = st.columns([2.2, 2.0], vertical_alignment="center")
        with t_col:
            selected_time_str = st.select_slider(
                f"일출~일몰 시각 슬라이더 (일출 {day_eph['sunrise_str']} · 남중 {day_eph['noon_str']} · 일몰 {day_eph['sunset_str']})",
                options=time_str_opts,
                key="solar_selected_time_str",
            )
        with m_col:
            view_mode = st.radio(
                "시각화 표시 모드",
                options=[
                    "3D (태양 궤적 + 그림자)",
                    "평면 그림자",
                    "하루 누적 음영 히트맵 (0.5m 격자)",
                ],
                horizontal=True,
                key="solar_view_mode",
            )

    hh_sel, mm_sel = map(int, str(selected_time_str).split(":"))
    selected_minute = float(hh_sel * 60 + mm_sel)
    pos_now = _solar_mod.compute_solar_positions(
        selected_date,
        np.array([selected_minute], dtype=np.float64),
        cfg.lat,
        cfg.lon,
        cfg.tz_offset,
    )
    elev_geom_now = float(pos_now["elev_geom"][0])
    elev_corr_now = float(pos_now["elev_corr"][0])
    az_now = float(pos_now["az_deg"][0])

    instant_shadow = _solar_mod.compute_instant_shadow(cfg, geom, elev_corr_now, az_now)

    # 3. 실시간 핵심 KPI 카드 4개
    st.write("")
    sk1, sk2, sk3, sk4 = st.columns(4)
    with sk1:
        render_kpi_card(
            f"태양 고도 · 방위각 ({selected_time_str})",
            f"{elev_corr_now:.1f}° / {az_now:.1f}°",
            f"기하 {elev_geom_now:.1f}° · 일출 {day_eph['sunrise_str']} · 일몰 {day_eph['sunset_str']}",
        )
    with sk2:
        render_kpi_card(
            "실시간 음영 면적 / 음영률",
            f"{instant_shadow['area_total_m2']:,.1f} ㎡ ({instant_shadow['ratio_total_pct']:.2f}%)",
            f"구역 A {instant_shadow['area_a_m2']:,.1f}㎡ ({instant_shadow['ratio_a_pct']:.1f}%) · 구역 B {instant_shadow['area_b_m2']:,.1f}㎡ ({instant_shadow['ratio_b_pct']:.1f}%)",
        )
    with sk3:
        render_kpi_card(
            "실시간 최대 도달 거리",
            f"{instant_shadow['max_reach_m']:.1f} m",
            f"선택일 최대 도달 {day_series['max_reach_m']:.1f} m · 최저고도 기준 ≥ {cfg.limit_deg:.0f}°",
        )
    with sk4:
        render_kpi_card(
            f"{selected_date.isoformat()} 일일 음영 요약",
            f"{day_series['avg_shadow_min_per_day']:.1f} 분/일",
            f"전일 평균 {day_series['daylight_avg_ratio_pct']:.2f}% · 09–15시 {day_series['core_09_15_avg_ratio_pct']:.2f}%",
        )

    st.write("")

    # 4. 선택 표시 모드 메인 시각화 (3D는 태양 직접 드래그·궤적 클릭 지원 인터랙티브 뷰어)
    if view_mode == "3D (태양 궤적 + 그림자)":
        solar_3d_html = _solar_mod.build_embedded_solar_3d_html(
            cfg, selected_date, selected_minute, height_px=560
        )
        st_components.html(solar_3d_html, height=725, scrolling=False)
    elif view_mode == "평면 그림자":
        fig_main = _solar_mod.build_solar_plan_figure(
            cfg, geom, selected_date, selected_minute, instant_shadow, elev_corr_now, az_now
        )
        st.plotly_chart(fig_main, width="stretch", key="solar_plotly_plan_view")
    else:
        with st.spinner("0.5m 정밀 격자 하루 누적 음영 히트맵을 계산하고 있습니다..."):
            heatmap_data = _solar_mod.compute_daily_heatmap_grid(
                cfg.cache_key(), cfg, selected_date.isoformat(), grid_step_m=0.5, time_step_min=5
            )
        fig_main = _solar_mod.build_solar_heatmap_figure(cfg, geom, selected_date, heatmap_data)
        st.plotly_chart(fig_main, width="stretch", key="solar_plotly_heatmap_view")
        st.caption(
            f"0.5m 격자({heatmap_data['nx']}×{heatmap_data['ny']}셀 · 중앙 복도 제외) 분석 결과: "
            f"음영 영향 면적 **{heatmap_data['affected_area_m2']:,.0f} ㎡** ({heatmap_data['affected_ratio_pct']:.1f}%) · "
            f"1시간 이상 음영 **{heatmap_data['over_60m_area_m2']:,.0f} ㎡** · "
            f"2시간 이상 음영 **{heatmap_data['over_120m_area_m2']:,.0f} ㎡** · "
            f"최대 누적 **{heatmap_data['max_shadow_min']:.0f} 분/일** · 전체 평균 **{heatmap_data['mean_shadow_min']:.1f} 분/일**"
        )

    # 5. 시간별 음영 면적·음영률 그래프
    st.markdown(
        '<div class="section-heading">1. 시간별 음영 면적 및 음영률 변화</div>'
        '<div class="section-sub">중앙 복도를 제외한 재배구역 A(하부)·B(상부) 및 전체 순작물 면적 기준 실시간 음영 곡선입니다.</div>',
        unsafe_allow_html=True,
    )
    fig_hourly = _solar_mod.build_hourly_shadow_chart(day_series, selected_date, selected_minute)
    st.plotly_chart(fig_hourly, width="stretch", key="solar_plotly_hourly_chart")


def _render_solar_shadow_tab() -> None:
    """세 번째 탭 `3D 일영 분석`을 렌더링합니다 (2번 탭 `④ FEED 결과 JSON` 상태 공유)."""
    if not SOLAR_SHADOW_AVAILABLE or _solar_mod is None:
        st.error(f"3D 일영 분석 모듈(`solar_shadow.py`)을 불러오지 못했습니다: {SOLAR_SHADOW_IMPORT_ERROR}")
        return

    a000_raw_bytes = st.session_state.get("a000_uploaded_bytes")
    a000_source_name = st.session_state.get("a000_uploaded_name")

    if not a000_raw_bytes or not a000_source_name:
        with st.container(border=True):
            st.markdown(
                """
                <div class="wb-title">3D 일영 분석 (NOAA/SPA 태양 궤도 · 관리동 음영 시뮬레이션)</div>
                <div class="wb-meta">2번 탭(<strong>A-000 도면 미리보기 / DXF</strong>)에 업로드된 <strong>④ FEED 결과 (JSON)</strong>의 부지·온실·관리동 제원을 그대로 연동해 3D/평면/0.5m 격자 누적 음영 및 연간 365일 일영을 정량 분석합니다.</div>
                """,
                unsafe_allow_html=True,
            )
        st.info(SOLAR_UPLOAD_GUIDE_MSG)
        return

    parsed = _parse_feed_json_for_solar(a000_raw_bytes)
    if parsed.get("status") != "ok":
        st.warning(SOLAR_UPLOAD_GUIDE_MSG)
        return

    raw_data: dict[str, Any] = parsed["raw_data"]
    plan_meta: dict[str, Any] = parsed["plan_meta"]
    defaults = _solar_mod.extract_solar_site_defaults(raw_data, plan_meta)
    feed_hash = hashlib.sha256(a000_raw_bytes).hexdigest()[:16]

    # 새 ④ JSON 업로드 시 입력 기본값 자동 동기화
    if st.session_state.get("solar_synced_hash") != feed_hash:
        st.session_state["solar_synced_hash"] = feed_hash
        st.session_state["solar_lat"] = float(defaults["lat"])
        st.session_state["solar_lon"] = float(defaults["lon"])
        st.session_state["solar_tz_offset"] = float(defaults["tz_offset"])
        st.session_state["solar_axis_deg"] = float(defaults["axis_deg"])
        st.session_state["solar_limit_deg"] = 5.0
        st.session_state["solar_mgmt_eave_h"] = float(defaults["mgmt_eave_h_m"])
        st.session_state["solar_mgmt_ridge_h"] = float(defaults["mgmt_ridge_h_m"])
        st.session_state["solar_analysis_year"] = 2027
        st.session_state["solar_selected_date"] = date(2027, 6, 21)
        st.session_state["solar_selected_time_str"] = "10:00"
        st.session_state["solar_project_name"] = str(defaults["project_name"])
        st.session_state["_solar_prev_project_name"] = str(defaults["project_name"])
        st.session_state["solar_report_title"] = f"{defaults['project_name']} 3D 일영 분석 리포트"

    if "solar_project_name" not in st.session_state:
        st.session_state["solar_project_name"] = str(defaults["project_name"])
        st.session_state["_solar_prev_project_name"] = str(defaults["project_name"])

    def _sync_solar_project_title() -> None:
        new_name = str(st.session_state.get("solar_project_name", "")).strip() or str(defaults["project_name"])
        prev_name = str(st.session_state.get("_solar_prev_project_name", defaults["project_name"]))
        cur_rep = str(st.session_state.get("solar_report_title", "")).strip()
        if not cur_rep or cur_rep == f"{prev_name} 3D 일영 분석 리포트" or cur_rep == prev_name:
            st.session_state["solar_report_title"] = f"{new_name} 3D 일영 분석 리포트"
        st.session_state["_solar_prev_project_name"] = new_name

    # 상단 연동 요약 헤더 (프로젝트·분석 제목 직접 수정 가능)
    side_kr = _solar_mod.MGMT_SIDE_KR.get(defaults["mgmt_side"], defaults["mgmt_side"])
    align_kr = _solar_mod.MGMT_ALIGN_KR.get(defaults["mgmt_align"], defaults["mgmt_align"])
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([2.35, 1.45], vertical_alignment="bottom")
        with hdr_r:
            edited_proj_name = st.text_input(
                "분석 제목 (프로젝트명 수정)",
                key="solar_project_name",
                on_change=_sync_solar_project_title,
                placeholder="예: 예산 유리온실 3D 일영 분석",
                help="수정한 제목이 상단 헤더, HTML 리포트 프로젝트명·제목, 다운로드 파일명에 함께 반영됩니다.",
            )
        active_project_name = str(edited_proj_name or "").strip() or str(defaults["project_name"])
        with hdr_l:
            st.markdown(
                f"""
                <div class="wb-title">3D 일영 분석 · {html.escape(active_project_name)}</div>
                <div class="wb-meta">
                    연동 파일: {html.escape(str(a000_source_name))} &nbsp;·&nbsp;
                    온실 부지: W={defaults['w_site']:.1f}m × L={defaults['l_site']:.1f}m (스팬 {defaults['arch_span_m']:.1f}m · 측고 {defaults['arch_eave_h_m']:.2f}m / 지붕고 {defaults['arch_roof_h_m']:.2f}m · 중앙 복도 {defaults['corridor_w_m']:.1f}m) &nbsp;·&nbsp;
                    관리동: {html.escape(side_kr)} {defaults['mgmt_width_m']:.1f}×{defaults['mgmt_length_m']:.1f}m ({html.escape(align_kr)}) &nbsp;·&nbsp;
                    좌표 출처: {html.escape(str(defaults['coord_source']))}
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 1. 일영 분석 입력 파라미터 패널 (상단 bordered 패널)
    def _auto_adjust_tz() -> None:
        lon_now = float(st.session_state.get("solar_lon", 127.5))
        lat_now = float(st.session_state.get("solar_lat", 36.5))
        if 124.0 <= lon_now <= 132.0 and 33.0 <= lat_now <= 39.0:
            st.session_state["solar_tz_offset"] = 9.0
        else:
            st.session_state["solar_tz_offset"] = float(max(-12.0, min(14.0, round(lon_now / 15.0))))

    with st.container(border=True):
        st.markdown(
            '<div style="font-size:0.9rem;font-weight:700;color:#1e3a8a;margin-bottom:6px;">일영 분석 입력 파라미터 (좌표 · 방위 · 관리동 높이 · 분석 연도)</div>',
            unsafe_allow_html=True,
        )
        p1, p2, p3, p4, p5 = st.columns([1.05, 1.05, 1.25, 1.05, 1.1])
        with p1:
            lat_val = st.number_input(
                "위도 (lat, °)",
                min_value=-66.5,
                max_value=66.5,
                step=0.05,
                format="%.4f",
                key="solar_lat",
                help="북위(+), 남위(-). 예: 안동 36.57, 미국 텍사스 오스틴 30.27",
            )
        with p2:
            lon_val = st.number_input(
                "경도 (lon, °)",
                min_value=-180.0,
                max_value=180.0,
                step=0.05,
                format="%.4f",
                key="solar_lon",
                help="동경(+), 서경(-). 예: 안동 128.73, 미국 텍사스 오스틴 -97.74",
            )
        with p3:
            tz_c1, tz_c2 = st.columns([1.2, 1.0], vertical_alignment="bottom")
            with tz_c1:
                tz_val = st.number_input(
                    "표준시 (UTC±h)",
                    min_value=-12.0,
                    max_value=14.0,
                    step=0.5,
                    format="%.1f",
                    key="solar_tz_offset",
                    help="한국 +9.0, 미국 중부(텍사스 CST) -6.0, 네덜란드 +1.0",
                )
            with tz_c2:
                st.button(
                    "경도 자동보정",
                    key="btn_solar_auto_tz",
                    on_click=_auto_adjust_tz,
                    width="stretch",
                    help="입력된 경도(lon)를 기준으로 현지 표준시 오프셋을 자동 계산합니다.",
                )
        with p4:
            axis_val = st.number_input(
                "장축 방위각 (axis_deg, °)",
                min_value=0.0,
                max_value=180.0,
                step=5.0,
                format="%.1f",
                key="solar_axis_deg",
                help="부지 +X축(폭 W_site 방향)의 나침반 방위각. 기본 90.0° = 동서 배치(상단이 진북 N)",
            )
        with p5:
            limit_val = st.selectbox(
                "최저 보정 태양 고도 (°)",
                options=[0.0, 5.0, 10.0, 15.0],
                format_func=lambda v: f"{v:.0f}°",
                key="solar_limit_deg",
                help="설정한 보정 태양 고도 미만 구간은 극저고도 그림자 왜곡을 막기 위해 음영 집계에서 제외합니다.",
            )

        q1, q2, q3, q4 = st.columns([1.15, 1.15, 1.0, 2.2])
        with q1:
            mgmt_eave_h = st.number_input(
                "관리동 처마 높이 (m)",
                min_value=2.0,
                max_value=30.0,
                step=0.2,
                format="%.2f",
                key="solar_mgmt_eave_h",
            )
        with q2:
            if float(st.session_state.get("solar_mgmt_ridge_h", mgmt_eave_h)) < mgmt_eave_h:
                st.session_state["solar_mgmt_ridge_h"] = float(mgmt_eave_h)
            mgmt_ridge_h = st.number_input(
                "관리동 최고점 높이 (m)",
                min_value=float(mgmt_eave_h),
                max_value=35.0,
                step=0.2,
                format="%.2f",
                key="solar_mgmt_ridge_h",
            )
        with q3:
            analysis_year = int(
                st.number_input(
                    "분석 연도",
                    min_value=2020,
                    max_value=2050,
                    step=1,
                    key="solar_analysis_year",
                )
            )
        with q4:
            st.markdown(
                f'<div style="font-size:0.79rem;color:#475569;padding-top:1.55rem;line-height:1.45;">'
                f'자동 연동: 재배동 <strong>{defaults["w_site"]:.1f}×{defaults["l_site"]:.1f}m</strong> · '
                f'중앙 복도 <strong>{defaults["corridor_w_m"]:.1f}m</strong> 제외 → 구역 A·B 분할 · '
                f'관리동 <strong>{html.escape(side_kr)}</strong> ({defaults["mgmt_width_m"]:.1f}×{defaults["mgmt_length_m"]:.1f}m)'
                f'</div>',
                unsafe_allow_html=True,
            )

    cfg = _solar_mod.SolarSiteConfig(
        project_name=active_project_name,
        w_site=float(defaults["w_site"]),
        l_site=float(defaults["l_site"]),
        arch_span_m=float(defaults["arch_span_m"]),
        arch_eave_h_m=float(defaults["arch_eave_h_m"]),
        arch_roof_h_m=float(defaults["arch_roof_h_m"]),
        corridor_w_m=float(defaults["corridor_w_m"]),
        mgmt_side=str(defaults["mgmt_side"]),
        mgmt_width_m=float(defaults["mgmt_width_m"]),
        mgmt_length_m=float(defaults["mgmt_length_m"]),
        mgmt_align=str(defaults["mgmt_align"]),
        mgmt_eave_h_m=float(mgmt_eave_h),
        mgmt_ridge_h_m=float(max(mgmt_ridge_h, mgmt_eave_h)),
        lat=float(lat_val),
        lon=float(lon_val),
        tz_offset=float(tz_val),
        axis_deg=float(axis_val),
        limit_deg=float(limit_val),
        analysis_year=analysis_year,
    )
    geom = _solar_mod.compute_site_rectangles(cfg)

    # 분석 연도가 변경된 경우 선택 날짜의 연도 동기화
    cur_dt_state = st.session_state.get("solar_selected_date")
    if isinstance(cur_dt_state, date) and cur_dt_state.year != analysis_year:
        safe_day = min(cur_dt_state.day, 28) if cur_dt_state.month == 2 else cur_dt_state.day
        st.session_state["solar_selected_date"] = date(analysis_year, cur_dt_state.month, safe_day)

    # 2. 비교일 프리셋 · 날짜 선택 · 일출~일몰 시각 슬라이더 · 표시 모드 전환
    with st.container(border=True):
        pr_cols = st.columns([1.0, 1.0, 1.0, 1.0, 1.45])
        for idx, (s_key, s_label, mo, dy) in enumerate(_solar_mod.SEASON_PRESETS):
            with pr_cols[idx]:
                if st.button(s_label, key=f"btn_solar_preset_{s_key}", width="stretch"):
                    st.session_state["solar_selected_date"] = date(analysis_year, mo, dy)
        with pr_cols[4]:
            selected_date = st.date_input(
                "분석 날짜 선택",
                min_value=date(analysis_year, 1, 1),
                max_value=date(analysis_year, 12, 31),
                key="solar_selected_date",
                label_visibility="collapsed",
            )

    day_eph = _solar_mod.compute_cached_day_ephemeris(
        selected_date.isoformat(), cfg.lat, cfg.lon, cfg.tz_offset
    )
    day_series = _solar_mod.compute_cached_day_series(
        cfg.cache_key(), cfg, selected_date.isoformat(), step_min=10
    )

    _render_solar_time_interactive_block(cfg, geom, selected_date, day_eph, day_series)

    # 6. 절기별(춘분·하지·추분·동지) 비교표 & 연간 365일 분석
    with st.spinner(f"{cfg.analysis_year}년 절기별 및 연간 365일 일영 분석을 계산하고 있습니다..."):
        seasonal_data = _solar_mod.compute_seasonal_summary(cfg.cache_key(), cfg)
        annual_data = _solar_mod.compute_annual_365_summary(cfg.cache_key(), cfg)

    st.markdown(
        f'<div class="section-heading">2. 절기별(춘분·하지·추분·동지) 평균 음영 시간 및 음영률 비교 ({cfg.analysis_year}년)</div>'
        '<div class="section-sub">4대 절기의 일출·남중·일몰, 평균 음영 시간(분/일), 하루 평균 및 09–15시 평균 음영률(%) 비교표입니다.</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(seasonal_data["table_df"], width="stretch", hide_index=True)

    ak = annual_data["annual_kpis"]
    st.markdown(
        f'<div class="section-heading">3. 연간 {ak["n_days"]}일 일영 정량 요약 ({cfg.analysis_year}년)</div>'
        '<div class="section-sub">일출~일몰 전체 시간대 평균 음영률과 핵심 광합성 시간대(09–15시) 평균 음영률을 월별·일별로 집계합니다.</div>',
        unsafe_allow_html=True,
    )
    ak1, ak2, ak3, ak4 = st.columns(4)
    with ak1:
        render_kpi_card("연간 일출~일몰 평균 음영률", f"{ak['annual_daylight_avg_ratio_pct']:.2f} %", f"{ak['n_days']}일 전체 평균")
    with ak2:
        render_kpi_card("연간 09–15시 평균 음영률", f"{ak['annual_core_09_15_avg_ratio_pct']:.2f} %", "핵심 일조 구간 기준")
    with ak3:
        render_kpi_card("연간 일평균 음영 시간", f"{ak['annual_avg_shadow_min_per_day']:.1f} 분/일", f"최대 음영일 {ak['annual_max_ratio_day']}")
    with ak4:
        render_kpi_card("연간 최대 도달 거리", f"{ak['annual_max_reach_m']:.1f} m", f"최대 일평균 음영률 {ak['annual_max_daylight_ratio_pct']:.2f}%")

    monthly_disp_df = annual_data["monthly_df"].drop(columns=["월번호"], errors="ignore")
    st.dataframe(monthly_disp_df, width="stretch", hide_index=True)

    with st.expander(f"연간 {ak['n_days']}일 일별 상세 표 보기 (일출 · 남중 · 일몰 · 음영률)", expanded=False):
        st.dataframe(annual_data["daily_df"].drop(columns=["월"], errors="ignore"), width="stretch", hide_index=True)

    # 7. 내보내기 (CSV 2종 + A4 3쪽 인쇄/PDF 대응 HTML 리포트)
    st.markdown(
        '<div class="section-heading">4. 일영 분석 데이터 및 인쇄용 리포트 내보내기</div>'
        '<div class="section-sub">시간별 음영 CSV(UTF-8 BOM), 연간 365일 일출·남중·일몰 CSV(UTF-8 BOM), 그리고 A4 3쪽 인쇄/PDF 대응 HTML 리포트를 다운로드합니다.</div>',
        unsafe_allow_html=True,
    )

    hourly_csv_bytes = _solar_mod.build_hourly_shadow_csv_bytes(cfg, selected_date, day_series)
    annual_csv_bytes = _solar_mod.build_annual_ephemeris_csv_bytes(annual_data)
    safe_proj_prefix = sanitize_filename_prefix(cfg.project_name) or "greenhouse"

    with st.container(border=True):
        r_title_col, r_btn_col = st.columns([2.5, 1.5], vertical_alignment="bottom")
        with r_title_col:
            solar_rep_title = st.text_input(
                "일영 리포트 제목 (HTML · PDF 1쪽 헤더에 반영)",
                key="solar_report_title",
                placeholder="예: 텍사스 딸기 스마트팜 1만평 3D 일영 분석 리포트",
            )
        has_kr_font = _find_korean_ttf_font()[0] is not None
        if has_kr_font:
            _configure_matplotlib_korean_font()

        a000_layout_sig = (
            bool(plan_meta.get("north_is_urethane", False)),
            str(plan_meta.get("tank_location", "auto")),
            str(plan_meta.get("tank_yard_side", "adjacent")),
            float(plan_meta.get("yard_width_m", 0.0) or 0.0),
            str(plan_meta.get("buffer_tank_config", "split")),
        )
        solar_report_cache_key = (
            getattr(_solar_mod, "REPORT_TEMPLATE_VERSION", "v2"),
            cfg.cache_key(),
            selected_date.isoformat(),
            str(solar_rep_title).strip(),
            str(a000_source_name),
            has_kr_font,
            a000_layout_sig,
        )
        cached_solar_rep = st.session_state.get("_solar_html_report_cache")
        if isinstance(cached_solar_rep, dict) and cached_solar_rep.get("key") == solar_report_cache_key:
            solar_html_bytes = cached_solar_rep["bytes"]
        else:
            solar_html_bytes = _solar_mod.build_solar_html_report_bytes(
                cfg=cfg,
                report_title=solar_rep_title,
                source_name=str(a000_source_name),
                seasonal_data=seasonal_data,
                annual_data=annual_data,
                has_korean_font=has_kr_font,
                selected_date=selected_date,
                selected_time_str=str(st.session_state.get("solar_selected_time_str", "10:00")),
                plan_meta=plan_meta,
            )
            st.session_state["_solar_html_report_cache"] = {
                "key": solar_report_cache_key,
                "bytes": solar_html_bytes,
            }

        with r_btn_col:
            st.download_button(
                label="일영 분석 리포트 HTML 다운로드",
                data=solar_html_bytes,
                file_name=f"{safe_proj_prefix}_solar_shadow_report_{cfg.analysis_year}.html",
                mime="text/html; charset=utf-8",
                type="primary",
                width="stretch",
                key="btn_solar_html_report_download",
                help="웹 브라우저 전용 인터랙티브 3D 일영 뷰어(태양 드래그·회전·확대·4절기 전환) + A4 세로 3쪽 인쇄/PDF 리포트 (1쪽 배치·면적 요약, 2쪽 절기별 누적 음영도 4장, 3쪽 시간대별 음영률·연간 비교·계산 기준)",
            )

        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            st.download_button(
                label=f"시간별 음영 CSV 다운로드 ({selected_date.isoformat()})",
                data=hourly_csv_bytes,
                file_name=f"{safe_proj_prefix}_hourly_shadow_{selected_date.isoformat()}.csv",
                mime="text/csv; charset=utf-8",
                width="stretch",
                key="btn_solar_hourly_csv_download",
            )
        with c_exp2:
            st.download_button(
                label=f"연간 일출·남중·일몰 CSV 다운로드 ({cfg.analysis_year}년)",
                data=annual_csv_bytes,
                file_name=f"{safe_proj_prefix}_annual_ephemeris_shadow_{cfg.analysis_year}.csv",
                mime="text/csv; charset=utf-8",
                width="stretch",
                key="btn_solar_annual_csv_download",
            )


def run_pynite_3d_app(embedded: bool = False) -> None:
    """PyNiteFEA 3D 입체 프레임 교차 검증기, A-000 도면 미리보기/DXF 및 3D 일영 분석 3개 탭 UI를 실행합니다."""
    _ = embedded
    inject_workbench_theme()

    st.markdown(
        f"""
        <div class="top-bar">
            <div class="top-bar-brand">온실 3D 입체 프레임 구조해석 교차 검증기</div>
            <div class="top-bar-meta">PyNiteFEA 3D ({html.escape(PYNITE_IMPORT_NAME or '미설치')}) · KDS 41 12 00 · kN, m</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_3d_verify, tab_a000_draw, tab_solar_3d = st.tabs([
        "3D 구조해석 교차 검증",
        "A-000 도면 미리보기 / DXF",
        "3D 일영 분석",
    ])
    with tab_3d_verify:
        _render_3d_verification_tab()
    with tab_a000_draw:
        _render_a000_drawing_tab()
    with tab_solar_3d:
        _render_solar_shadow_tab()


def _resolve_admin_password() -> tuple[str | None, str]:
    """
    Streamlit Secrets(`APP_PASSWORD`)를 우선 조회하고,
    로컬 테스트 환경에서는 환경변수 `APP_PASSWORD`를 Fallback으로 반환합니다.
    """
    try:
        secret_pw = st.secrets.get("APP_PASSWORD")
        if secret_pw is not None and str(secret_pw).strip():
            return str(secret_pw), "secrets"
    except Exception:
        pass

    env_pw = os.environ.get("APP_PASSWORD")
    if env_pw is not None and str(env_pw).strip():
        return str(env_pw), "env"

    return None, "missing"


def require_admin_login() -> None:
    """
    관리자 전용 로그인 게이트.
    미인증 상태에서는 비밀번호 입력과 로그인 버튼만 표시하고 st.stop()으로
    하단 해석 UI·사이드바·다운로드 기능을 완전히 차단합니다.
    """
    if st.session_state.get("authenticated", False):
        return

    inject_workbench_theme()
    expected_pw, _source = _resolve_admin_password()

    st.write("")
    st.write("")
    _left, center_col, _right = st.columns([1.2, 1.8, 1.2])
    with center_col:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size:1.12rem;font-weight:700;color:#0f172a;margin-bottom:0.25rem;">
                    관리자 전용 로그인
                </div>
                <div style="font-size:0.8rem;color:#64748b;margin-bottom:0.9rem;">
                    온실 1D / 3D 구조해석 교차 검증기 접근을 위해 관리자 비밀번호를 입력해 주세요.
                </div>
                """,
                unsafe_allow_html=True,
            )

            if expected_pw is None:
                st.warning(
                    "관리자 비밀번호(`APP_PASSWORD`)가 설정되어 있지 않습니다.\n\n"
                    "- **Streamlit Cloud**: 앱 Settings → Secrets에 `APP_PASSWORD = \"비밀번호\"`를 등록해 주세요.\n"
                    "- **로컬 실행**: `.streamlit/secrets.toml`에 `APP_PASSWORD`를 설정하거나 "
                    "환경변수 `APP_PASSWORD`를 지정한 뒤 다시 실행해 주세요."
                )
                st.stop()

            with st.form("admin_login_form", clear_on_submit=False):
                entered_pw = st.text_input(
                    "관리자 비밀번호",
                    type="password",
                    placeholder="비밀번호를 입력하세요",
                    key="admin_login_password_input",
                )
                submitted = st.form_submit_button(
                    "로그인",
                    type="primary",
                    width="stretch",
                )

            if submitted:
                if hmac.compare_digest(
                    entered_pw.encode("utf-8"),
                    expected_pw.encode("utf-8"),
                ):
                    st.session_state["authenticated"] = True
                    st.session_state.pop("admin_login_password_input", None)
                    st.rerun()
                else:
                    st.error("비밀번호가 올바르지 않습니다. 다시 확인해 주세요.")

    st.stop()


def render_sidebar_logout() -> None:
    """로그인 완료 후 좌측 사이드바 상단에 관리자 로그아웃 버튼을 표시합니다."""
    with st.sidebar:
        st.caption("관리자 인증됨")
        if st.button("로그아웃", key="btn_admin_logout", width="stretch"):
            st.session_state["authenticated"] = False
            st.session_state.pop("admin_login_password_input", None)
            st.rerun()
        st.divider()


def run_unified_app() -> None:
    """1D(anastruct) / 3D(PyNiteFEA) 통합 교차 검증기 메인 진입점(app.py)입니다."""
    require_admin_login()
    inject_workbench_theme()
    render_sidebar_logout()

    mode_1d = "1D 평면 골조 검증 (anastruct)"
    mode_3d = "3D 입체 프레임 검증 (PyNiteFEA 3D)"
    backup_1d_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_1d_backup.py")
    has_1d_backup = os.path.isfile(backup_1d_file)

    q_mode = ""
    try:
        raw_mode = st.query_params.get("mode", "")
        q_mode = str(raw_mode[0] if isinstance(raw_mode, list) else raw_mode).strip().lower()
    except Exception:
        q_mode = ""

    default_mode_idx = 0 if q_mode == "1d" else 1

    with st.container(border=True):
        m_col1, m_col2 = st.columns([2.4, 2.6], vertical_alignment="center")
        with m_col1:
            st.markdown(
                '<div style="font-size:0.86rem;font-weight:700;color:#0f172a;">해석 엔진 모드 전환</div>'
                '<div style="font-size:0.74rem;color:#64748b;">1D 평면 골조(anastruct · <code>app_1d_backup.py</code>)와 3D 입체 프레임(PyNiteFEA · <code>app.py</code>) 검증기를 전환합니다.</div>',
                unsafe_allow_html=True,
            )
        with m_col2:
            selected_engine_mode = st.radio(
                "해석 엔진 모드",
                options=[mode_1d, mode_3d],
                index=default_mode_idx,
                horizontal=True,
                label_visibility="collapsed",
                key="greenhouse_engine_mode_selector",
            )

    if selected_engine_mode == mode_1d:
        if not has_1d_backup:
            st.error(
                "`app_1d_backup.py` 파일을 찾을 수 없습니다.\n\n"
                "GitHub 저장소 루트에 `app.py`, `app_1d_backup.py`, `requirements.txt`를 함께 커밋한 뒤 재배포해 주세요."
            )
            st.stop()
        try:
            app_dir = os.path.dirname(os.path.abspath(__file__))
            if app_dir and app_dir not in sys.path:
                sys.path.insert(0, app_dir)
            mod_1d = importlib.import_module("app_1d_backup")
            if hasattr(mod_1d, "run_anastruct_1d_app"):
                mod_1d.run_anastruct_1d_app(embedded=True)
            else:
                st.error(
                    "`app_1d_backup.py`에 `run_anastruct_1d_app()` 진입 함수가 없습니다. 최신 `app_1d_backup.py`로 업데이트해 주세요."
                )
        except Exception:
            st.error("1D 평면 골조 검증기(`app_1d_backup.py`) 실행 중 오류가 발생했습니다.")
            st.code(traceback.format_exc(), language="text")
        st.stop()

    run_pynite_3d_app(embedded=True)


if __name__ == "__main__":
    _is_authenticated = bool(st.session_state.get("authenticated", False))
    st.set_page_config(
        page_title="온실 1D / 3D 구조해석 교차 검증기",
        layout="wide",
        initial_sidebar_state="expanded" if _is_authenticated else "collapsed",
    )
    require_admin_login()
    run_unified_app()
