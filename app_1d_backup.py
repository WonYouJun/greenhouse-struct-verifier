import base64
import hashlib
import html
import importlib
import io
import json
import math
import os
import re
import traceback
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

ANASTRUCT_IMPORT_ERROR: str | None = None
try:
    from anastruct import SystemElements
except ImportError as exc:
    SystemElements = None
    ANASTRUCT_IMPORT_ERROR = str(exc)

REQUIRED_TOP_KEYS = ["geometry", "material", "loads_kpa", "nodes", "elements", "supports"]
REQUIRED_GEOM_KEYS = ["span_m", "section_bay_m", "roof_h_m"]
REQUIRED_MAT_KEYS = ["E_mpa"]
REQUIRED_LOAD_KEYS = ["DL", "LL_crop", "LL_maint", "Snow", "Wind_qz"]

LOAD_COMBOS: list[tuple[str, str, tuple[float, float, float, float, float, float]]] = [
    ("LC1", "1.4D", (1.4, 0.0, 0.0, 0.0, 0.0, 0.0)),
    ("LC2", "1.2D + 1.6(Lc+Lm) + 0.5S", (1.2, 1.6, 1.6, 0.5, 0.0, 0.0)),
    ("LC3", "1.2D + 1.6S + 1.0Lc", (1.2, 1.0, 0.0, 1.6, 0.0, 0.0)),
    ("LC4", "1.2D + 1.3W + 1.0Lc + 0.5S", (1.2, 1.0, 0.0, 0.5, 1.3, 0.0)),
    ("LC5", "0.9D + 1.3W (양압·전도)", (0.9, 0.0, 0.0, 0.0, 1.3, 0.0)),
    ("LC6", "1.2D + 1.0E + 1.0Lc + 0.2S (지진)", (1.2, 1.0, 0.0, 0.2, 0.0, 1.0)),
    ("SLS", "1.0D + 1.0Lc + 1.0S + 0.6W", (1.0, 1.0, 0.0, 1.0, 0.6, 0.0)),
]
COMBO_FORMULA_MAP = {cid: cname for cid, cname, _ in LOAD_COMBOS}
COMBO_PNG_FORMULA_MAP = {
    "LC1": "1.4D",
    "LC2": "1.2D + 1.6(Lc+Lm) + 0.5S",
    "LC3": "1.2D + 1.6S + 1.0Lc",
    "LC4": "1.2D + 1.3W + 1.0Lc + 0.5S",
    "LC5": "0.9D + 1.3W (Uplift/Overturning)",
    "LC6": "1.2D + 1.0E + 1.0Lc + 0.2S (Seismic)",
    "SLS": "1.0D + 1.0Lc + 1.0S + 0.6W",
}
DEFAULT_ERROR_THRESHOLD_PCT = 5.0
DEFAULT_SEISMIC_CS = 0.08


def inject_preview_theme() -> None:
    """프리뷰 화면과 동일한 화이트·슬레이트 엔지니어링 워크벤치 UI 스타일을 적용합니다."""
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
            max-width: 1280px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }
        /* 상단 네비게이션 바 */
        .top-bar {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.85rem 1.25rem;
            margin-bottom: 1.25rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }
        .top-bar-brand {
            font-size: 1rem;
            font-weight: 700;
            color: #0f172a;
            letter-spacing: -0.02em;
        }
        .top-bar-meta {
            font-size: 0.78rem;
            color: #64748b;
            font-family: "IBM Plex Mono", "IBM Plex Sans KR", monospace;
        }
        /* 워크벤치 헤더 텍스트 */
        .wb-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #0f172a;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
        }
        .wb-meta {
            font-size: 0.78rem;
            color: #64748b;
            margin: 0 0 0.9rem 0;
        }
        /* 4컬럼 KPI 카드 */
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 1rem 1.2rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.75rem;
            color: #64748b;
            font-weight: 500;
            margin-bottom: 0.45rem;
        }
        .kpi-value {
            font-family: "IBM Plex Mono", "IBM Plex Sans KR", monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1rem;
            font-weight: 600;
            color: #0f172a;
            line-height: 1.35;
            word-break: break-word;
        }
        .kpi-unit {
            font-family: "IBM Plex Sans KR", sans-serif;
            font-size: 0.78rem;
            font-weight: 400;
            color: #64748b;
            margin-left: 0.35rem;
        }
        /* 섹션 제목 */
        .section-heading {
            font-size: 1.1rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0.25rem 0 0.2rem 0;
        }
        .section-sub {
            font-size: 0.78rem;
            color: #64748b;
            margin: 0 0 0.75rem 0;
        }
        /* 다이어그램 카드 헤더 */
        .diag-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            margin-bottom: 0.5rem;
        }
        .diag-title {
            font-size: 0.88rem;
            font-weight: 600;
            color: #0f172a;
        }
        .diag-stat {
            font-family: "IBM Plex Mono", monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.75rem;
            color: #64748b;
        }
        /* Streamlit 컨테이너·위젯 통일 스타일 */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
        }
        div[data-testid="stFileUploader"] section {
            background-color: #f8fafc;
            border: 1px dashed #cbd5e1;
            border-radius: 8px;
            padding: 0.65rem 1rem;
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
        .stButton > button[kind="primary"] {
            background-color: #0f172a;
            color: #ffffff;
            border-color: #0f172a;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1e293b;
            border-color: #1e293b;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _pf_to_float(val: Any, default: float, min_val: float | None = None) -> float:
    """숫자 또는 문자열에서 유한한 실수를 안전하게 추출합니다."""
    if val is None or isinstance(val, bool):
        num = default
    else:
        try:
            num = float(val)
            if not math.isfinite(num):
                num = default
        except (TypeError, ValueError):
            m = re.search(r"[-+]?\d+(?:\.\d+)?", str(val))
            num = float(m.group(0)) if m else default
    if min_val is not None and num < min_val:
        num = min_val
    return num


def _pf_to_int(val: Any, default: int, min_val: int = 1) -> int:
    """숫자 또는 문자열에서 정수를 안전하게 추출합니다."""
    f = _pf_to_float(val, float(default), min_val=float(min_val))
    return max(min_val, int(round(f)))


def _pf_lookup(containers: list[Any], keys: tuple[str, ...]) -> Any:
    """여러 dict 컨테이너에서 첫 번째 유효 키 값을 반환합니다."""
    for container in containers:
        if not isinstance(container, dict):
            continue
        for key in keys:
            if key in container and container[key] is not None and container[key] != "":
                return container[key]
    return None


def parse_section_spec(
    spec_raw: Any,
    default_spec: str = "SHS 100x100x3.2t",
) -> tuple[float, float, str]:
    """
    부재 규격 문자열(예: 'SHS 100x100x3.2t', 'RHS 100x50x3.2t', 'CHS 60.5x2.3t')에서
    등가 단면적 A(m²), 단면2차모멘트 I(m⁴), 표시 라벨을 계산합니다.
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
    def_a, def_i = def_props if def_props is not None else _shs_props(100.0, 100.0, 3.2)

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
        spec_raw = label

    spec_text = str(spec_raw or "").strip()
    if not spec_text:
        return def_a, def_i, default_spec

    parsed = _parse_spec_dims(spec_text)
    if parsed is not None:
        return parsed[0], parsed[1], spec_text
    return def_a, def_i, spec_text


def is_prefeed_json(data: Any) -> bool:
    """
    업로드된 JSON이 `anastruct_pynite_v1` 구조해석 스키마(`nodes`, `elements`, `supports`)가
    아닌 Pre-FEED 계산기(V91 등) 내보내기 JSON인지 자동 판별합니다.
    """
    if not isinstance(data, dict):
        return False
    has_struct_core = (
        all(
            isinstance(data.get(k), list) and len(data[k]) > 0
            for k in ("nodes", "elements", "supports")
        )
        and isinstance(data.get("geometry"), dict)
        and isinstance(data.get("loads_kpa"), dict)
    )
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


def convert_prefeed_json_to_struct_json(prefeed_data: dict[str, Any]) -> dict[str, Any]:
    """
    Pre-FEED 계산기(`greenhouse_prefeed_calculator91.html`) 내보내기 JSON을
    `anastruct_pynite_v1` 호환 1D 구조해석 JSON(`nodes`, `elements`, `supports`,
    `geometry`, `material`, `loads_kpa`)으로 자동 변환합니다.
    """
    raw = prefeed_data if isinstance(prefeed_data, dict) else {}
    inputs = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
    outputs = raw.get("outputs") if isinstance(raw.get("outputs"), dict) else {}
    modules = outputs.get("modules") if isinstance(outputs.get("modules"), dict) else {}
    m1 = modules.get("module_1_structure") if isinstance(modules.get("module_1_structure"), dict) else {}
    m6 = modules.get("module_6_semi_closed") if isinstance(modules.get("module_6_semi_closed"), dict) else {}
    proj_meta = raw.get("project_meta") if isinstance(raw.get("project_meta"), dict) else {}
    struct_sub = raw.get("struct_analysis") if isinstance(raw.get("struct_analysis"), dict) else {}
    env = (
        raw.get("envelope")
        if isinstance(raw.get("envelope"), dict)
        else (struct_sub.get("envelope") if isinstance(struct_sub.get("envelope"), dict) else {})
    )

    # 기본 구조 제원 추출
    span_m = _pf_to_float(_pf_lookup([inputs, m6, raw], ("arch_span_m", "span_m")), default=8.0, min_val=2.0)
    bay_m = _pf_to_float(_pf_lookup([inputs, raw], ("arch_section_m", "section_bay_m", "bay_m")), default=4.5, min_val=1.5)
    eave_h_m = _pf_to_float(_pf_lookup([inputs, m6, raw], ("arch_eave_h_m", "eave_h_m")), default=6.0, min_val=2.0)
    roof_h_m = _pf_to_float(_pf_lookup([inputs, raw], ("arch_roof_h_m", "roof_h_m")), default=1.0, min_val=0.3)
    truss_h_m = _pf_to_float(_pf_lookup([inputs, m1, raw], ("arch_truss_height_m", "truss_height_m")), default=0.5, min_val=0.0)

    # 전체 부지 치수 및 대표 2D 골조 연동 수
    w_site_m = _pf_to_float(_pf_lookup([inputs, m6, raw], ("W_site", "w_site")), default=span_m * 2.0, min_val=span_m)
    l_site_m = _pf_to_float(_pf_lookup([inputs, m6, raw], ("L_site", "l_site", "length_m")), default=bay_m * 3.0, min_val=bay_m)
    site_span_count = _pf_to_int(
        _pf_lookup([m1, inputs, raw], ("arch_span_count", "total_spans", "site_spans")),
        default=max(1, int(round(w_site_m / max(span_m, 1e-6)))),
        min_val=1,
    )
    site_section_count = _pf_to_int(
        _pf_lookup([m1, inputs, raw], ("arch_section_count", "total_sections")),
        default=max(1, int(round(l_site_m / max(bay_m, 1e-6)))),
        min_val=1,
    )
    frame_spans = 2 if site_span_count >= 2 else 1

    # 부재 단면 규격 추출 및 등가 A, I 계산
    col_spec = str(_pf_lookup([inputs, m1, raw], ("arch_col_spec",)) or "SHS 100x100x3.2t")
    truss_spec = str(_pf_lookup([inputs, m1, raw], ("arch_truss_spec",)) or "SHS 100x100x4.0t")
    truss_web_spec = str(_pf_lookup([inputs, m1, raw], ("arch_truss_web_spec",)) or "SHS 25x25x2.3t")
    tie_beam_spec = str(_pf_lookup([raw, inputs, m1], ("arch_tie_beam_spec",)) or "SHS 60x60x2.3t")
    purlin_spec = str(_pf_lookup([raw, inputs, m1], ("arch_purlin_spec",)) or "SHS 50x50x2.3t")
    side_girt_spec = str(_pf_lookup([raw, inputs, m1], ("arch_side_girt_spec",)) or "SHS 50x50x2.3t")

    col_a, col_i, col_label = parse_section_spec(col_spec, default_spec="SHS 100x100x3.2t")
    raf_a, raf_i, raf_label = parse_section_spec(truss_spec, default_spec="SHS 100x100x4.0t")

    # 하중 (kPa) 추출
    dl_kpa = _pf_to_float(
        _pf_lookup([m1, inputs, raw], ("q_dead_total_kpa", "ref_dl_struct_kpa", "DL")),
        default=0.45,
        min_val=0.05,
    )
    ll_crop_kpa = _pf_to_float(
        _pf_lookup([m1, inputs, raw], ("ref_ll_crop_kpa", "ref_ll_crop_auto_kpa", "LL_crop")),
        default=0.15,
        min_val=0.0,
    )
    ll_maint_kpa = _pf_to_float(
        _pf_lookup([inputs, m1, raw], ("ref_ll_maint_kpa", "LL_maint")),
        default=0.20,
        min_val=0.0,
    )
    snow_kpa = _pf_to_float(
        _pf_lookup([m1, inputs, raw], ("geo_snow_eff_kpa", "geo_snow_load_kpa", "Snow")),
        default=0.50,
        min_val=0.0,
    )
    wind_v_ms = _pf_to_float(_pf_lookup([inputs, raw], ("geo_wind_speed_ms",)), default=30.0, min_val=5.0)
    fallback_qz = round(0.5 * 1.25 * (wind_v_ms**2) / 1000.0, 4)
    wind_qz_kpa = _pf_to_float(
        _pf_lookup([m1, inputs, raw], ("geo_wind_press_kpa", "q_env_kpa", "ref_q_env_kpa", "Wind_qz")),
        default=fallback_qz,
        min_val=0.05,
    )
    seismic_cs = _pf_to_float(_pf_lookup([inputs, m1, raw], ("seismic_cs",)), default=DEFAULT_SEISMIC_CS, min_val=0.0)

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
    site_name = str(
        _pf_lookup([proj_meta, inputs, raw], ("site_name", "project_name")) or "Pre-FEED 온실 프로젝트"
    ).strip()

    existing_results = raw.get("results_by_combo")
    results_by_combo = existing_results if isinstance(existing_results, list) else []

    return {
        "python_solver_schema": "anastruct_pynite_v1",
        "engine_version": str(proj_meta.get("engine_version") or "prefeed-v91"),
        "project_name": site_name,
        "project_meta": proj_meta,
        "envelope": env,
        "inputs": inputs,
        "outputs": outputs,
        "geometry": {
            "span_m": round(span_m, 4),
            "frame_spans": int(frame_spans),
            "site_spans": int(site_span_count),
            "site_sections": int(site_section_count),
            "W_site": round(w_site_m, 3),
            "L_site": round(l_site_m, 3),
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
        "governing": {"uls_combo_id": "LC2"},
        "results_by_combo": results_by_combo,
        "_prefeed_converted": True,
        "_prefeed_summary": {
            "site_name": site_name,
            "w_site_m": round(w_site_m, 2),
            "l_site_m": round(l_site_m, 2),
            "site_spans": int(site_span_count),
            "span_m": round(span_m, 2),
            "frame_spans_fea": int(frame_spans),
            "col_spec": col_label,
            "rafter_spec": raf_label,
        },
    }


def validate_struct_json(data: Any) -> list[str]:
    """struct_analysis JSON 필수 키 및 기본 데이터 구조를 검증합니다."""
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


def safe_rel_error_pct(py_val: float, js_val: Any) -> float | None:
    """JS DSM 결과 대비 Python anastruct 상대 오차(%)를 계산합니다."""
    if js_val is None:
        return None
    try:
        js_num = float(js_val)
    except (TypeError, ValueError):
        return None

    if abs(js_num) < 1e-9:
        return 0.0 if abs(py_val) < 1e-6 else None
    return round(abs(py_val - js_num) / abs(js_num) * 100.0, 2)


def extract_max_support_reactions(
    ss: SystemElements,
    support_node_ids: list[int],
) -> tuple[float, float]:
    """지점 절점의 최대 수직(Ry) 및 수평(Rx) 반력 절대값(kN)을 안전하게 추출합니다."""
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


def extract_max_member_forces(ss: SystemElements) -> tuple[float, float]:
    """전체 부재의 최대 휨모멘트(kN·m) 및 최대 전단력(kN) 절대값을 추출합니다."""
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


def extract_max_displacement_mm(ss: SystemElements) -> float:
    """전체 부재의 최대 변위 크기(mm)를 추출합니다."""
    max_disp_m = 0.0
    try:
        for res in ss.get_element_results():
            for key in ("umax", "umin", "wmax", "wmin"):
                val = res.get(key)
                if val is not None:
                    max_disp_m = max(max_disp_m, abs(float(val)))
    except Exception:
        pass
    return round(max_disp_m * 1000.0, 2)


def extract_seismic_cs(data: dict[str, Any], default: float = DEFAULT_SEISMIC_CS) -> tuple[float, bool]:
    """JSON의 loads_kpa.seismic_cs 또는 seismic.cs에서 등가정적 지진계수 Cs를 추출합니다."""
    loads_kpa = data.get("loads_kpa") if isinstance(data.get("loads_kpa"), dict) else {}
    seismic_meta = data.get("seismic") if isinstance(data.get("seismic"), dict) else {}
    for candidate in (
        loads_kpa.get("seismic_cs"),
        seismic_meta.get("cs"),
        seismic_meta.get("seismic_cs"),
    ):
        if candidate is not None:
            try:
                val = float(candidate)
                if math.isfinite(val):
                    return max(0.0, min(0.40, val)), True
            except (TypeError, ValueError):
                pass
    return float(default), False


def solve_combo_anastruct(
    data: dict[str, Any],
    factors: tuple[float, float, float, float, float, float],
    seismic_cs: float | None = None,
) -> tuple[SystemElements, list[int]]:
    """단일 하중 조합에 대해 anastruct 1D 골조 해석을 수행합니다 (단위계: kN, m)."""
    geom = data["geometry"]
    mat = data["material"]
    loads_kpa = data["loads_kpa"]
    nodes = data["nodes"]
    elements = data["elements"]
    supports = data["supports"]

    span_w = float(geom["span_m"])
    bay_s = float(geom["section_bay_m"])
    roof_h = float(geom["roof_h_m"])
    e_kpa = float(mat["E_mpa"]) * 1000.0  # MPa -> kN/m^2

    roof_slope_len = math.hypot(span_w / 2.0, roof_h)
    if roof_slope_len <= 1e-9:
        raise ValueError("지붕 경사 길이가 0입니다. `span_m`과 `roof_h_m` 값을 확인해 주세요.")
    cos_alpha = (span_w / 2.0) / roof_slope_len
    sin_alpha = roof_h / roof_slope_len

    dl = float(loads_kpa["DL"])
    lc = float(loads_kpa["LL_crop"])
    lm = float(loads_kpa["LL_maint"])
    snow = float(loads_kpa["Snow"])
    qz = float(loads_kpa["Wind_qz"])

    if len(factors) >= 6:
        f_d, f_lc, f_lm, f_s, f_w, f_e = factors[:6]
    else:
        f_d, f_lc, f_lm, f_s, f_w = factors[:5]
        f_e = 0.0

    cs_val = float(seismic_cs) if seismic_cs is not None else extract_seismic_cs(data)[0]
    grav_kpa = f_d * dl + f_lc * lc + f_lm * lm + f_s * snow

    ss = SystemElements()
    node_map = {n["id"]: (float(n["x_m"]), float(n["y_m"])) for n in nodes}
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
            raise ValueError(f"지점 절점({sup['node']}) 좌표를 anastruct 모델에서 찾을 수 없습니다.")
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
            # 중력하중: 전역 y축 하향 (-)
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

        # anastruct 전역 좌표계(x, y)로 직접 부과 (변환 오류 방지)
        if abs(qx) > 1e-6:
            ss.q_load(q=qx, element_id=eid, direction="x")
        if abs(qy) > 1e-6:
            ss.q_load(q=qy, element_id=eid, direction="y")

    # 등가정적 수평 지진하중 (LC6: E = Cs * (DL + 0.25*Lc)) 처마 기둥 상단 절점 재하
    if abs(f_e) > 1e-9 and cs_val > 0.0:
        w_eff_kpa = dl + 0.25 * lc
        if w_eff_kpa > 0.0:
            if geom.get("eave_h_m") is not None:
                eave_h = float(geom["eave_h_m"])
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
    return ss, support_node_ids


@st.cache_data(show_spinner=False)
def get_sample_struct_json() -> dict[str, Any]:
    """프리뷰와 동일한 3연동 온실(8.0m × 3연동, He 4.0m, Hr 1.8m, 고정 지점) 샘플 JSON을 생성합니다."""
    span_m = 8.0
    frame_spans = 3
    eave_h = 4.0
    roof_h = 1.8
    bay_m = 4.0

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
            {
                "id": len(elements) + 1,
                "i": left_eave,
                "j": ridge,
                "A_m2": raf_a,
                "I_m4": raf_i,
                "role": "rafter_left",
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
            }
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
            "section_bay_m": bay_m,
            "base_support": "fixed",
        },
        "material": {
            "E_mpa": 205000,
            "Fy_mpa": 275,
        },
        "loads_kpa": {
            "DL": 0.25,
            "LL_crop": 0.15,
            "LL_maint": 0.20,
            "Snow": 0.50,
            "Wind_qz": 0.55,
            "seismic_cs": DEFAULT_SEISMIC_CS,
        },
        "seismic": {
            "cs": DEFAULT_SEISMIC_CS,
        },
        "nodes": nodes,
        "elements": elements,
        "supports": supports,
        "governing": {
            "uls_combo_id": "LC3",
        },
        "results_by_combo": [],
    }

    drift = {
        "LC1": (1.003, 0.996, 1.004, 0.998),
        "LC2": (0.997, 1.004, 0.995, 1.005),
        "LC3": (1.002, 0.996, 1.003, 0.997),
        "LC4": (0.995, 1.008, 1.010, 0.993),
        "LC5": (1.005, 0.994, 0.990, 1.008),
        "LC6": (1.002, 0.997, 1.004, 0.996),
        "SLS": (1.001, 0.997, 1.003, 0.998),
    }
    results_by_combo = []
    for cid, _, factors in LOAD_COMBOS:
        ss, sup_ids = solve_combo_anastruct(sample, factors, seismic_cs=DEFAULT_SEISMIC_CS)
        max_ry, max_rx = extract_max_support_reactions(ss, sup_ids)
        max_m, max_v = extract_max_member_forces(ss)
        d_ry, d_rx, d_m, d_v = drift[cid]
        results_by_combo.append(
            {
                "id": cid,
                "maxRyDown_kN": round(max_ry * d_ry, 2),
                "maxRx_kN": round(max_rx * d_rx, 2),
                "maxM_kNm": round(max_m * d_m, 2),
                "maxV_kN": round(max_v * d_v, 2),
            }
        )
    sample["results_by_combo"] = results_by_combo
    return sample


@st.cache_resource(show_spinner="7개 하중 조합(LC1~LC6, SLS)에 대해 Python anastruct 해석을 수행하는 중입니다...")
def run_all_combos(
    solve_key: str,
    _data: dict[str, Any],
    seismic_cs: float = DEFAULT_SEISMIC_CS,
) -> tuple[pd.DataFrame, dict[str, SystemElements], dict[str, dict[str, float]]]:
    """7개 하중 조합(LC1~LC6, SLS)을 모두 해석하고 교차 검증표와 해석 시스템 객체를 반환합니다."""
    _ = solve_key
    js_results = {
        r["id"]: r
        for r in _data.get("results_by_combo", [])
        if isinstance(r, dict) and "id" in r
    }
    governing_uls = _data.get("governing", {}).get("uls_combo_id", "LC3")

    comparison_rows: list[dict[str, Any]] = []
    solved_systems: dict[str, SystemElements] = {}
    combo_stats: dict[str, dict[str, float]] = {}

    for cid, cname, factors in LOAD_COMBOS:
        ss, support_node_ids = solve_combo_anastruct(_data, factors, seismic_cs=seismic_cs)
        solved_systems[cid] = ss

        max_ry, max_rx = extract_max_support_reactions(ss, support_node_ids)
        max_m, max_v = extract_max_member_forces(ss)
        max_disp_mm = extract_max_displacement_mm(ss)

        combo_stats[cid] = {
            "max_ry": round(max_ry, 2),
            "max_rx": round(max_rx, 2),
            "max_m": round(max_m, 2),
            "max_v": round(max_v, 2),
            "max_disp_mm": max_disp_mm,
        }

        js = js_results.get(cid, {})
        js_ry = js.get("maxRyDown_kN")
        js_rx = js.get("maxRx_kN")
        js_m = js.get("maxM_kNm")
        js_v = js.get("maxV_kN")

        combo_display = f"{cid} (ULS)" if cid == governing_uls else cid
        comparison_rows.append(
            {
                "조합": combo_display,
                "조합식": cname,
                "JS Ry(kN)": round(float(js_ry), 2) if js_ry is not None else None,
                "Py Ry(kN)": round(max_ry, 2),
                "JS Rx(kN)": round(float(js_rx), 2) if js_rx is not None else None,
                "Py Rx(kN)": round(max_rx, 2),
                "JS Mmax(kN·m)": round(float(js_m), 2) if js_m is not None else None,
                "Py Mmax(kN·m)": round(max_m, 2),
                "M 오차(%)": safe_rel_error_pct(max_m, js_m),
                "JS Vmax(kN)": round(float(js_v), 2) if js_v is not None else None,
                "Py Vmax(kN)": round(max_v, 2),
                "V 오차(%)": safe_rel_error_pct(max_v, js_v),
            }
        )

    return pd.DataFrame(comparison_rows), solved_systems, combo_stats


def style_error_dataframe(df: pd.DataFrame, threshold_pct: float) -> Any:
    """오차 기준을 초과하는 M/V 오차 셀을 시각적으로 강조합니다."""

    def highlight_exceed(val: Any) -> str:
        if pd.isna(val):
            return ""
        try:
            if float(val) > threshold_pct:
                return "background-color: #fff1f2; color: #be123c; font-weight: 600;"
        except (TypeError, ValueError):
            pass
        return ""

    num_cols = [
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
    ]
    fmt_map = {col: lambda v: "-" if pd.isna(v) else f"{float(v):.2f}" for col in num_cols}
    styler = df.style.format(fmt_map)

    if hasattr(styler, "map"):
        return styler.map(highlight_exceed, subset=["M 오차(%)", "V 오차(%)"])
    return styler.applymap(highlight_exceed, subset=["M 오차(%)", "V 오차(%)"])


def render_kpi_card(label: str, value: str, unit: str = "") -> None:
    """프리뷰와 동일한 글자 잘림 없는 카드형 KPI를 렌더링합니다."""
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


def render_diagram_card(title: str, stat_text: str, plot_fn: Any) -> None:
    """프리뷰와 동일한 화이트 카드 테두리 안에 anastruct 그래프를 렌더링합니다."""
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="diag-header">
                <span class="diag-title">{html.escape(title)}</span>
                <span class="diag-stat">{html.escape(stat_text)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig = None
        try:
            fig = plot_fn(figsize=(9, 4.4), show=False)
            if fig is None:
                st.info("표시할 다이어그램 데이터가 없습니다.")
            else:
                st.pyplot(fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"{title} 렌더링 중 오류가 발생했습니다: {exc}")
        finally:
            if fig is not None:
                plt.close(fig)


def build_2x2_png_bytes(
    ss: SystemElements,
    combo_id: str,
    stats: dict[str, float] | None = None,
    dpi: int = 150,
) -> bytes | None:
    """선택된 하중 조합의 BMD, SFD, 반력도, 변형도를 2×2 격자 PNG(dpi=150)로 합성합니다."""
    panels = [
        (
            f"BMD ({combo_id})"
            + (f"  |  Mmax {stats['max_m']:.2f} kN·m" if stats else ""),
            ss.show_bending_moment,
        ),
        (
            f"SFD ({combo_id})"
            + (f"  |  Vmax {stats['max_v']:.2f} kN" if stats else ""),
            ss.show_shear_force,
        ),
        (
            f"Reactions ({combo_id})"
            + (
                f"  |  Ry {stats['max_ry']:.2f} kN, Rx {stats['max_rx']:.2f} kN"
                if stats
                else ""
            ),
            ss.show_reaction_force,
        ),
        (
            f"Displacement ({combo_id})"
            + (f"  |  max {stats['max_disp_mm']:.2f} mm" if stats else ""),
            ss.show_displacement,
        ),
    ]

    rendered_images: list[tuple[str, Any]] = []
    for title, plot_fn in panels:
        sub_fig = None
        try:
            # anastruct의 show_*는 자체 Figure를 생성하므로 PNG 버퍼로 안전하게 캡처 후 해제
            sub_fig = plot_fn(figsize=(7.2, 4.0), show=False)
            if sub_fig is not None:
                sub_buf = io.BytesIO()
                sub_fig.savefig(
                    sub_buf,
                    format="png",
                    dpi=dpi,
                    bbox_inches="tight",
                    facecolor="white",
                )
                sub_buf.seek(0)
                img_arr = plt.imread(sub_buf, format="png")
                rendered_images.append((title, img_arr))
            else:
                rendered_images.append((title, None))
        except Exception:
            rendered_images.append((title, None))
        finally:
            if sub_fig is not None:
                plt.close(sub_fig)

    if not any(img is not None for _, img in rendered_images):
        return None

    master_fig = None
    try:
        master_fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.6), dpi=dpi, facecolor="white")
        master_fig.suptitle(
            f"Greenhouse 1D Structural Analysis Diagrams ({combo_id})",
            fontsize=13,
            fontweight="bold",
            color="#0f172a",
            y=0.98,
        )
        for ax, (title, img_arr) in zip(axes.flat, rendered_images):
            ax.set_facecolor("white")
            ax.set_title(title, fontsize=10.5, fontweight="semibold", color="#1e293b", pad=6)
            if img_arr is not None:
                ax.imshow(img_arr)
                ax.axis("off")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No diagram data",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#64748b",
                    transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])

        master_fig.subplots_adjust(
            left=0.02,
            right=0.98,
            top=0.91,
            bottom=0.03,
            wspace=0.06,
            hspace=0.14,
        )
        out_buf = io.BytesIO()
        master_fig.savefig(
            out_buf,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )
        return out_buf.getvalue()
    except Exception:
        return None
    finally:
        if master_fig is not None:
            plt.close(master_fig)


@st.cache_data(show_spinner=False)
def get_cached_2x2_png(
    file_hash: str,
    combo_id: str,
    _ss: SystemElements,
    stats: dict[str, float],
) -> bytes | None:
    """동일 모델·하중 조합에 대한 2×2 다이어그램 PNG 바이트를 캐시합니다."""
    _ = file_hash
    return build_2x2_png_bytes(_ss, combo_id, stats, dpi=150)


def _load_pil_font(size: int, bold: bool = False) -> Any:
    """Matplotlib 내장 DejaVuSans 폰트를 우선 로드해 Linux 환경에서도 선명한 라벨을 렌더링합니다."""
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


def build_combined_combo_png_bytes(
    file_hash: str,
    selected_combos: list[str],
    solved_systems: dict[str, SystemElements],
    combo_stats: dict[str, dict[str, float]],
) -> bytes | None:
    """선택된 하중 조합들의 2×2 다이어그램 PNG를 PIL.Image로 단일 통합 PNG로 합성합니다."""
    valid_combos = [cid for cid in selected_combos if cid in solved_systems]
    if not valid_combos:
        return None

    # 1개 선택: 기존 2×2 단일 PNG 그대로 반환
    if len(valid_combos) == 1:
        cid = valid_combos[0]
        return get_cached_2x2_png(file_hash, cid, solved_systems[cid], combo_stats[cid])

    cell_payloads: list[tuple[str, bytes]] = []
    for cid in valid_combos:
        png_data = get_cached_2x2_png(file_hash, cid, solved_systems[cid], combo_stats[cid])
        if png_data is not None:
            cell_payloads.append((cid, png_data))

    if not cell_payloads:
        return None
    if len(cell_payloads) == 1:
        return cell_payloads[0][1]

    n_cells = len(cell_payloads)
    # 2개: 1행 2열, 3~4개: 2×2 그리드, 5개 이상: 2열 N행 그리드
    cols = 2
    rows = math.ceil(n_cells / cols)

    opened_images: list[tuple[str, Image.Image]] = []
    canvas: Image.Image | None = None
    try:
        resample_filter = getattr(Image, "Resampling", Image).LANCZOS
        for cid, png_data in cell_payloads:
            with io.BytesIO(png_data) as buf:
                img = Image.open(buf).convert("RGB")
                opened_images.append((cid, img))

        # 셀 가로·세로 크기를 통일해 비율 왜곡 없이 깔끔한 격자 구성
        target_cell_w = min(max(im.width for _, im in opened_images), 1600)
        scaled_cells: list[tuple[str, Image.Image]] = []
        max_cell_h = 0
        for cid, im in opened_images:
            if im.width != target_cell_w:
                new_h = max(1, int(round(im.height * (target_cell_w / im.width))))
                resized = im.resize((target_cell_w, new_h), resample_filter)
                im.close()
                im = resized
            max_cell_h = max(max_cell_h, im.height)
            scaled_cells.append((cid, im))
        opened_images = scaled_cells

        outer_pad = 36
        gap_x = 28
        gap_y = 28
        cell_header_h = 54
        cell_inner_pad = 12
        top_banner_h = 64

        box_w = target_cell_w + cell_inner_pad * 2
        box_h = cell_header_h + max_cell_h + cell_inner_pad * 2

        canvas_w = outer_pad * 2 + cols * box_w + (cols - 1) * gap_x
        canvas_h = top_banner_h + outer_pad * 2 + rows * box_h + (rows - 1) * gap_y

        canvas = Image.new("RGB", (canvas_w, canvas_h), "#FFFFFF")
        draw = ImageDraw.Draw(canvas)

        banner_font = _load_pil_font(26, bold=True)
        cell_font = _load_pil_font(20, bold=True)
        sub_font = _load_pil_font(17, bold=False)

        combo_summary = ", ".join(cid for cid, _ in opened_images)
        draw.text(
            (outer_pad, 24),
            f"Greenhouse 1D Structural Multi-Combo Diagrams ({combo_summary})",
            fill="#0F172A",
            font=banner_font,
        )

        for idx, (cid, im) in enumerate(opened_images):
            r = idx // cols
            c = idx % cols
            x0 = outer_pad + c * (box_w + gap_x)
            y0 = top_banner_h + outer_pad + r * (box_h + gap_y)
            x1 = x0 + box_w
            y1 = y0 + box_h

            # 셀 카드 배경·헤더·테두리
            draw.rectangle([x0, y0, x1, y1], fill="#FFFFFF", outline="#CBD5E1", width=2)
            draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y0 + cell_header_h], fill="#F8FAFC")
            draw.line([x0 + 1, y0 + cell_header_h, x1 - 1, y0 + cell_header_h], fill="#E2E8F0", width=2)

            formula_text = COMBO_PNG_FORMULA_MAP.get(cid, COMBO_FORMULA_MAP.get(cid, ""))
            draw.text((x0 + 16, y0 + 14), f"{cid}", fill="#0F172A", font=cell_font)
            draw.text((x0 + 82, y0 + 16), f"|  {formula_text}", fill="#475569", font=sub_font)

            # 다이어그램 이미지 중앙 배치
            paste_x = x0 + cell_inner_pad + (target_cell_w - im.width) // 2
            paste_y = y0 + cell_header_h + cell_inner_pad + (max_cell_h - im.height) // 2
            canvas.paste(im, (paste_x, paste_y))

        out_buf = io.BytesIO()
        canvas.save(out_buf, format="PNG", optimize=True)
        return out_buf.getvalue()
    except Exception:
        return None
    finally:
        for _, im in opened_images:
            try:
                im.close()
            except Exception:
                pass
        if canvas is not None:
            try:
                canvas.close()
            except Exception:
                pass


@st.cache_data(show_spinner=False)
def get_cached_combined_png(
    file_hash: str,
    selected_combos_key: tuple[str, ...],
    _solved_systems: dict[str, SystemElements],
    combo_stats: dict[str, dict[str, float]],
) -> bytes | None:
    """동일 모델·다중 조합 선택에 대한 통합 PNG 바이트를 캐시합니다."""
    return build_combined_combo_png_bytes(
        file_hash=file_hash,
        selected_combos=list(selected_combos_key),
        solved_systems=_solved_systems,
        combo_stats=combo_stats,
    )


def build_verification_bundle_bytes(
    df: pd.DataFrame,
    combo_id: str,
    selected_combos: list[str],
    tolerance_pct: float,
    diagram_png_bytes: bytes | None,
    combined_diagram_png_bytes: bytes | None,
    seismic_cs: float = DEFAULT_SEISMIC_CS,
) -> bytes:
    """greenhouse_feed_app 연동용 통합 번들 JSON 바이트를 생성합니다."""
    export_df = df.copy()
    export_df["조합"] = export_df["조합"].str.replace(" (ULS)", "", regex=False)
    clean_rows = [
        {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        for rec in export_df.to_dict(orient="records")
    ]
    bundle = {
        "schema": "struct_verification_bundle_v1",
        "combo_id": combo_id,
        "selected_combos": list(selected_combos),
        "tolerance_pct": float(tolerance_pct),
        "seismic_cs": float(seismic_cs),
        "rows": clean_rows,
        "diagram_png_base64": (
            base64.b64encode(diagram_png_bytes).decode("ascii")
            if diagram_png_bytes is not None
            else None
        ),
        "combined_diagram_png_base64": (
            base64.b64encode(combined_diagram_png_bytes).decode("ascii")
            if combined_diagram_png_bytes is not None
            else None
        ),
    }
    return json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


# ---------------------------------------------------------------------------
# 1D anastruct Streamlit 앱 본문 (단독 실행 및 app.py 임베드 공용)
# ---------------------------------------------------------------------------
def run_anastruct_1d_app(embedded: bool = False) -> None:
    """Python anastruct 1D 평면 골조 교차 검증기 Streamlit UI를 실행합니다."""
    _ = embedded
    inject_preview_theme()

    if SystemElements is None:
        st.error(
            "1D 해석에 필요한 `anastruct` 라이브러리가 설치되어 있지 않습니다.\n\n"
            f"- 오류 상세: `{ANASTRUCT_IMPORT_ERROR}`\n"
            "- 해결 방법: `requirements.txt`에 `anastruct>=1.7.1`을 추가한 뒤 다시 실행해 주세요."
        )
        st.stop()

    st.markdown(
        """
        <div class="top-bar">
            <div class="top-bar-brand">온실 1D 구조해석 교차 검증기</div>
            <div class="top-bar-meta">Python anastruct · kN, m</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------------------
    # 샘플 및 파일 업로드 상태 관리
    # ---------------------------------------------------------------------------
    sample_json = get_sample_struct_json()
    sample_json_bytes = json.dumps(sample_json, ensure_ascii=False, indent=2).encode("utf-8")

    if "use_sample" not in st.session_state:
        st.session_state["use_sample"] = True
    if "last_upload_hash" not in st.session_state:
        st.session_state["last_upload_hash"] = None
    if "show_uploader" not in st.session_state:
        st.session_state["show_uploader"] = False

    # 현재 모델 메타 표시를 위해 먼저 업로드 상태를 확인할 슬롯 준비
    workbench_card = st.container(border=True)
    with workbench_card:
        header_placeholder = st.empty()

        b1, b2, b3, _spacer = st.columns([1.3, 1.35, 1.25, 2.6])
        with b1:
            if st.button("JSON 파일 업로드", type="primary", use_container_width=True):
                st.session_state["show_uploader"] = not st.session_state["show_uploader"]
        with b2:
            if st.button("샘플 모델 불러오기", use_container_width=True):
                st.session_state["use_sample"] = True
                st.session_state["show_uploader"] = False
        with b3:
            st.download_button(
                label="샘플 JSON 저장",
                data=sample_json_bytes,
                file_name="sample_struct_analysis.json",
                mime="application/json",
                use_container_width=True,
            )

        uploaded_file = None
        if st.session_state["show_uploader"] or not st.session_state["use_sample"]:
            uploaded_file = st.file_uploader(
                "JSON 파일 선택 (struct_analysis 또는 Pre-FEED 계산기 V91 내보내기 파일)",
                type=["json"],
                key="struct_json_uploader",
            )

    # 업로드 파일 파싱 또는 샘플 모델 로드
    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        upload_hash = hashlib.sha256(uploaded_bytes).hexdigest()
        if upload_hash != st.session_state["last_upload_hash"]:
            st.session_state["last_upload_hash"] = upload_hash
            st.session_state["use_sample"] = False
    else:
        uploaded_bytes = None
        if not st.session_state["show_uploader"]:
            st.session_state["last_upload_hash"] = None
            st.session_state["use_sample"] = True

    prefeed_auto_converted = False
    if not st.session_state["use_sample"] and uploaded_file is not None and uploaded_bytes is not None:
        raw_bytes = uploaded_bytes
        source_label = uploaded_file.name
        try:
            data = json.loads(raw_bytes.decode("utf-8-sig"))
        except Exception as exc:
            st.error(f"JSON 파일을 파싱하는 중 오류가 발생했습니다: {exc}")
            st.stop()
        if is_prefeed_json(data):
            data = convert_prefeed_json_to_struct_json(data)
            prefeed_auto_converted = True
    else:
        raw_bytes = sample_json_bytes
        source_label = "샘플 3연동 온실 모델 (8.0m × 3연동)"
        data = sample_json

    validation_errors = validate_struct_json(data)
    if validation_errors:
        st.error(
            "지원하지 않는 JSON 구조입니다. `struct_analysis` JSON 또는 Pre-FEED 계산기(V91) 내보내기 파일인지 확인해 주세요.\n\n"
            + "\n".join(f"- {msg}" for msg in validation_errors)
        )
        st.stop()

    if prefeed_auto_converted:
        pf_info = data.get("_prefeed_summary") if isinstance(data.get("_prefeed_summary"), dict) else {}
        st.info(
            f"**Pre-FEED 계산기 JSON 자동 변환 완료** — "
            f"전체 부지 **{pf_info.get('w_site_m', 0):.1f}m × {pf_info.get('l_site_m', 0):.1f}m** "
            f"({pf_info.get('site_spans', 2)}연동 × {pf_info.get('span_m', 8.0):.1f}m · "
            f"기둥 `{pf_info.get('col_spec', '-')}` · 지붕 `{pf_info.get('rafter_spec', '-')}`)에서 "
            f"1D 대표 **{pf_info.get('frame_spans_fea', 2)}연동** 골조를 자동 생성해 `anastruct` 1D 해석을 실행합니다."
        )

    # 상단 워크벤치 카드 내부 제목 + 모델 메타 정보 업데이트
    header_placeholder.markdown(
        f"""
        <div class="wb-title">struct_analysis JSON 교차 검증 워크벤치</div>
        <div class="wb-meta">
            현재 모델: {html.escape(source_label)} &nbsp;·&nbsp; 단위계: kN, m &nbsp;·&nbsp;
            절점 {len(data["nodes"])}개 / 부재 {len(data["elements"])}개
        </div>
        """,
        unsafe_allow_html=True,
    )

    schema_name = str(data.get("python_solver_schema", "-"))
    if schema_name != "anastruct_pynite_v1":
        st.warning(
            f"스키마 버전이 `anastruct_pynite_v1`이 아닙니다 (감지된 값: `{schema_name}`). "
            "필수 키가 존재하여 해석을 계속 진행하지만 결과를 주의 깊게 확인해 주세요."
        )

    st.write("")

    # ---------------------------------------------------------------------------
    # 상단 요약 KPI (4컬럼 카드형)
    # ---------------------------------------------------------------------------
    geom = data["geometry"]
    loads_kpa = data["loads_kpa"]
    supports = data["supports"]

    raw_ver = str(data.get("engine_version", "-")).strip()
    ver_display = raw_ver if raw_ver.startswith(("v", "V")) or raw_ver == "-" else f"v{raw_ver}"

    span_w = geom.get("span_m", "-")
    frame_spans = geom.get("frame_spans", "-")
    eave_h = geom.get("eave_h_m", "-")

    base_support = geom.get("base_support")
    if base_support == "fixed":
        support_label = "고정 지점"
    elif base_support == "pinned":
        support_label = "핀 지점"
    else:
        support_label = "고정 지점" if any(s.get("rz") for s in supports) else "핀 지점"

    qz_val = float(loads_kpa["Wind_qz"])
    snow_val = float(loads_kpa["Snow"])

    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    json_seismic_cs, has_json_seismic_cs = extract_seismic_cs(data)

    # 새 JSON 모델 로드 시 JSON의 seismic_cs 값으로 1D 지진계수 동기화
    if st.session_state.get("active_seismic_hash_1d") != file_hash:
        st.session_state["active_seismic_hash_1d"] = file_hash
        st.session_state["seismic_cs_1d"] = round(float(json_seismic_cs), 2)

    with st.sidebar:
        st.markdown("### 1D 지진하중(LC6) 파라미터")
        seismic_cs = float(
            st.number_input(
                "등가정적 지진계수 Cs (seismic_cs)",
                min_value=0.0,
                max_value=0.40,
                step=0.01,
                format="%.2f",
                key="seismic_cs_1d",
                help="LC6 (1.2D + 1.0E + 1.0Lc + 0.2S)에 적용할 지진계수 Cs입니다. JSON에 seismic_cs가 포함되면 자동으로 동기화됩니다.",
            )
        )
        if has_json_seismic_cs:
            st.caption(f"JSON 입력값 `Cs = {json_seismic_cs:.2f}` 자동 로드됨")
        else:
            st.caption(f"JSON에 `seismic_cs`가 없어 기본값 `{DEFAULT_SEISMIC_CS:.2f}` 적용 중")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("스키마 / 엔진 버전", f"{schema_name} / {ver_display}")
    with k2:
        render_kpi_card("대표 골조", f"{span_w} m × {frame_spans}연동", f"He {eave_h} m")
    with k3:
        render_kpi_card("지점 조건", support_label)
    with k4:
        render_kpi_card("풍압 qz / 적설 / 지진 Cs", f"{qz_val:.2f} / {snow_val:.2f} kPa", f"Cs {seismic_cs:.2f}")

    st.write("")

    # ---------------------------------------------------------------------------
    # 7개 하중 조합(LC1~LC6, SLS) 해석 실행
    # ---------------------------------------------------------------------------
    solve_key = f"{file_hash}:cs={seismic_cs:.4f}"
    try:
        df, solved_systems, combo_stats = run_all_combos(solve_key, data, seismic_cs=seismic_cs)
    except Exception as exc:
        st.error(f"Python anastruct 구조해석 중 오류가 발생했습니다: {exc}")
        st.stop()

    # 선택 하중 조합 상태 동기화 (새 모델 로드 시 지배 ULS 조합으로 초기화)
    governing_uls = data.get("governing", {}).get("uls_combo_id", "LC3")
    if prefeed_auto_converted and combo_stats:
        uls_cids = [c for c in ("LC1", "LC2", "LC3", "LC4", "LC5", "LC6") if c in combo_stats]
        if uls_cids:
            governing_uls = max(
                uls_cids,
                key=lambda c: (
                    float(combo_stats[c].get("py_m", 0.0)),
                    float(combo_stats[c].get("py_ry", 0.0)),
                ),
            )
    combo_ids = [c[0] for c in LOAD_COMBOS]
    default_cid = governing_uls if governing_uls in combo_ids else "LC3"

    if st.session_state.get("active_model_hash") != file_hash:
        st.session_state["active_model_hash"] = file_hash
        st.session_state["selected_combo_id"] = default_cid
    elif st.session_state.get("selected_combo_id") not in combo_ids:
        st.session_state["selected_combo_id"] = default_cid

    selected_cid = str(st.session_state["selected_combo_id"])

    # ---------------------------------------------------------------------------
    # 섹션 1: 하중 조합별 교차 검증표
    # ---------------------------------------------------------------------------
    header_col, tol_col = st.columns([4.2, 1.0], vertical_alignment="bottom")
    with header_col:
        st.markdown(
            '<div class="section-heading">1. 하중 조합별 교차 검증표 (JS DSM vs Python anastruct)</div>'
            '<div class="section-sub">7개 하중 조합(LC1~LC6 지진 포함, SLS)에 대해 반력(Ry, Rx), 최대 휨모멘트(Mmax), 최대 전단력(Vmax) 및 상대 오차를 비교합니다.</div>',
            unsafe_allow_html=True,
        )
    with tol_col:
        error_threshold = st.number_input(
            "오차 허용 기준 (%)",
            min_value=0.1,
            max_value=50.0,
            value=DEFAULT_ERROR_THRESHOLD_PCT,
            step=0.5,
            format="%.1f",
        )

    st.dataframe(
        style_error_dataframe(df, error_threshold),
        use_container_width=True,
        hide_index=True,
    )

    # 오차 기준 초과 및 NG 조합 점검 안내
    exceeded_messages: list[str] = []
    exceeded_combo_ids: list[str] = []
    has_js_comparison = df["M 오차(%)"].notna().any() or df["V 오차(%)"].notna().any()

    ng_combo_ids_from_json = {
        str(r.get("id"))
        for r in data.get("results_by_combo", [])
        if isinstance(r, dict)
        and (
            str(r.get("status", "")).upper() == "NG"
            or str(r.get("judge", "")).upper() == "NG"
            or r.get("ok") is False
        )
    }

    for _, row in df.iterrows():
        raw_cid = str(row["조합"]).replace(" (ULS)", "")
        m_err = row["M 오차(%)"]
        v_err = row["V 오차(%)"]
        issues: list[str] = []
        if pd.notna(m_err) and float(m_err) > error_threshold:
            issues.append(f"M 오차 {float(m_err):.2f}%")
        if pd.notna(v_err) and float(v_err) > error_threshold:
            issues.append(f"V 오차 {float(v_err):.2f}%")
        if issues:
            exceeded_messages.append(f"**{row['조합']}** ({', '.join(issues)})")
            if raw_cid in combo_ids and raw_cid not in exceeded_combo_ids:
                exceeded_combo_ids.append(raw_cid)

    default_multi_combos = [
        cid for cid in combo_ids if cid in exceeded_combo_ids or cid in ng_combo_ids_from_json
    ]
    if not default_multi_combos:
        default_multi_combos = [selected_cid]

    if exceeded_messages:
        st.warning(
            f"허용 오차 기준({error_threshold:.1f}%)을 초과한 하중 조합이 감지되었습니다: "
            + " · ".join(exceeded_messages)
            + "\n\n지붕 경사 투영 하중, 부재 축방향 분산하중 처리 방식, 또는 지점 자유도(고정/핀) 일치 여부를 확인해 주세요."
        )
    elif has_js_comparison:
        max_m_err = df["M 오차(%)"].dropna().max() if df["M 오차(%)"].notna().any() else 0.0
        max_v_err = df["V 오차(%)"].dropna().max() if df["V 오차(%)"].notna().any() else 0.0
        st.success(
            f"모든 하중 조합이 허용 오차 기준({error_threshold:.1f}%) 이내로 교차 검증되었습니다. "
            f"(최대 M 오차: {float(max_m_err):.2f}%, 최대 V 오차: {float(max_v_err):.2f}%)"
        )
    else:
        st.info("업로드된 JSON에 `results_by_combo` 비교 데이터가 없어 Python anastruct 계산 결과만 표시합니다.")

    # 다중 하중 조합 통합 PNG 선택 UI (NG/오차 초과 조합 자동 기본 선택)
    multi_sync_key = (solve_key, round(float(error_threshold), 2))
    if st.session_state.get("multi_sync_key") != multi_sync_key:
        st.session_state["multi_sync_key"] = multi_sync_key
        st.session_state["multi_selected_combos"] = default_multi_combos

    with st.container(border=True):
        ms_col, multi_dl_col = st.columns([3.4, 1.4], vertical_alignment="bottom")
        with ms_col:
            multi_selected_combos = st.multiselect(
                "다중 조합 통합 PNG 내보내기 대상 선택 (2개 이상 비교 가능)",
                options=combo_ids,
                key="multi_selected_combos",
                format_func=lambda cid: f"{cid} · {COMBO_FORMULA_MAP[cid]}"
                + (" [오차 초과]" if cid in exceeded_combo_ids else "")
                + (" [NG]" if cid in ng_combo_ids_from_json else ""),
            )

        combined_png_bytes = (
            get_cached_combined_png(
                solve_key,
                tuple(multi_selected_combos),
                solved_systems,
                combo_stats,
            )
            if multi_selected_combos
            else None
        )

        with multi_dl_col:
            multi_btn_label = (
                f"통합 PNG 다운로드 ({len(multi_selected_combos)}개 조합)"
                if multi_selected_combos
                else "통합 PNG 다운로드 (조합 선택)"
            )
            st.download_button(
                label=multi_btn_label,
                data=combined_png_bytes or b"",
                file_name="anastruct_diagrams_multi.png",
                mime="image/png",
                disabled=combined_png_bytes is None,
                use_container_width=True,
            )

        if not multi_selected_combos:
            st.caption("통합 PNG를 생성하려면 비교할 하중 조합을 1개 이상 선택해 주세요.")

    # 기존 다운로드 영역 (3열: CSV / 단일 2×2 PNG / 통합 번들 JSON)
    csv_df = df.copy()
    csv_df["조합"] = csv_df["조합"].str.replace(" (ULS)", "", regex=False)
    csv_bytes = csv_df.to_csv(index=False).encode("utf-8-sig")

    png_bytes = get_cached_2x2_png(
        solve_key,
        selected_cid,
        solved_systems[selected_cid],
        combo_stats[selected_cid],
    )
    bundle_bytes = build_verification_bundle_bytes(
        df=df,
        combo_id=selected_cid,
        selected_combos=multi_selected_combos,
        tolerance_pct=error_threshold,
        diagram_png_bytes=png_bytes,
        combined_diagram_png_bytes=combined_png_bytes,
        seismic_cs=seismic_cs,
    )

    dl_csv_col, dl_png_col, dl_bundle_col = st.columns(3)
    with dl_csv_col:
        st.download_button(
            label="교차 검증표 CSV 다운로드 (UTF-8 BOM)",
            data=csv_bytes,
            file_name="struct_verification.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl_png_col:
        st.download_button(
            label=f"2×2 다이어그램 PNG 다운로드 ({selected_cid})",
            data=png_bytes or b"",
            file_name="anastruct_diagrams.png",
            mime="image/png",
            disabled=png_bytes is None,
            use_container_width=True,
        )
    with dl_bundle_col:
        st.download_button(
            label=f"통합 번들 JSON 다운로드 ({selected_cid})",
            data=bundle_bytes,
            file_name="struct_verification_bundle.json",
            mime="application/json",
            use_container_width=True,
        )

    st.write("")

    # ---------------------------------------------------------------------------
    # 섹션 2: 구조해석 다이어그램 (2×2 카드 레이아웃)
    # ---------------------------------------------------------------------------
    diag_head_col, diag_sel_col = st.columns([3.4, 1.8], vertical_alignment="bottom")
    with diag_head_col:
        st.markdown(
            '<div class="section-heading">2. 구조해석 다이어그램 (2×2 레이아웃)</div>'
            '<div class="section-sub">하중 조합을 전환해 BMD · SFD · 반력도 · 변형도를 확인하세요.</div>',
            unsafe_allow_html=True,
        )

    with diag_sel_col:
        selected_cid = st.selectbox(
            "하중 조합 선택",
            options=combo_ids,
            key="selected_combo_id",
            format_func=lambda cid: f"{cid} · {COMBO_FORMULA_MAP[cid]}"
            + (" [지배 ULS]" if cid == governing_uls else ""),
        )

    ss_plot = solved_systems[selected_cid]
    stats = combo_stats[selected_cid]

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        render_diagram_card(
            f"BMD · 휨모멘트도 ({selected_cid})",
            f"Mmax {stats['max_m']:.2f} kN·m",
            ss_plot.show_bending_moment,
        )
    with row1_col2:
        render_diagram_card(
            f"SFD · 전단력도 ({selected_cid})",
            f"Vmax {stats['max_v']:.2f} kN",
            ss_plot.show_shear_force,
        )

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        render_diagram_card(
            f"반력도 · Reaction Force ({selected_cid})",
            f"Ry max {stats['max_ry']:.2f} kN · Rx max {stats['max_rx']:.2f} kN",
            ss_plot.show_reaction_force,
        )
    with row2_col2:
        render_diagram_card(
            f"변형도 · Displacement ({selected_cid})",
            f"δmax {stats['max_disp_mm']:.2f} mm",
            ss_plot.show_displacement,
        )


if __name__ == "__main__":
    st.set_page_config(
        page_title="온실 1D 구조해석 교차 검증기",
        layout="wide",
    )
    run_anastruct_1d_app(embedded=False)
