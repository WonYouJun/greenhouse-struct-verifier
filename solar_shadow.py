"""
3D 일영(태양 음영) 분석 엔진 및 시각화·리포트 모듈 (solar_shadow.py)
- 외부 천문 API 없이 NOAA/SPA 근사 천문 계산식으로 분 단위 태양 고도(대기 굴절 보정)·방위각·일출·남중·일몰 산출
- 관리동 3D 박공/경사지붕 형상의 정확한 2D 볼록껍질(Convex Hull) 그림자 투영 및
  Sutherland-Hodgman 해석적 다각형 클리핑으로 중앙 복도 제외 재배구역 A·B 음영 면적(㎡)·음영률(%)·최대 도달 거리(m) 계산
- 0.5m 정밀 격자 하루 누적 음영 히트맵(NumPy 벡터화), 절기별 4일 비교, 연간 365일(전일 / 09–15시) 정량 분석
- Plotly 3D/평면/히트맵/시간별 차트 + UTF-8 BOM CSV + A4 3쪽 인쇄/PDF HTML 리포트 생성
"""

from __future__ import annotations

import base64
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import html
import io
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from PIL import Image as _PilImage
except Exception:
    _PilImage = None  # type: ignore[assignment]

try:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.image as _mpl_image
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon
    from matplotlib.patches import Rectangle as MplRectangle
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    MPL_SOLAR_AVAILABLE = True
except Exception:
    LinearSegmentedColormap = None  # type: ignore[assignment]
    _mpl_image = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    MplPolygon = None  # type: ignore[assignment]
    MplRectangle = None  # type: ignore[assignment]
    Poly3DCollection = None  # type: ignore[assignment]
    MPL_SOLAR_AVAILABLE = False


# ---------------------------------------------------------------------------
# 상수 · 지역 프리셋 · ASCII 폴백
# ---------------------------------------------------------------------------

MGMT_SIDE_KR: dict[str, str] = {
    "east": "동측 (East)",
    "west": "서측 (West)",
    "north": "북측 (North)",
    "south": "남측 (South)",
}

MGMT_ALIGN_KR: dict[str, str] = {
    "center": "중앙 정렬",
    "start": "시작측 정렬 (남/서)",
    "end": "끝측 정렬 (북/동)",
}

SEASON_PRESETS: list[tuple[str, str, int, int]] = [
    ("vernal", "춘분 (03-21)", 3, 21),
    ("summer", "하지 (06-21)", 6, 21),
    ("autumnal", "추분 (09-23)", 9, 23),
    ("winter", "동지 (12-22)", 12, 22),
]

REPORT_TEMPLATE_VERSION: str = "2026-12-31-a4-portrait-sfe-v2"

# 주요 국내·해외 스마트팜 부지 좌표 자동 추정 테이블 (키워드, 위도, 경도, UTC 오프셋, 표시명)
SITE_COORDINATE_HINTS: list[tuple[tuple[str, ...], float, float, float, str]] = [
    (("텍사스", "texas", "austin", "오스틴"), 30.27, -97.74, -6.0, "미국 텍사스 (오스틴 기준)"),
    (("댈러스", "dallas"), 32.78, -96.80, -6.0, "미국 텍사스 (댈러스)"),
    (("휴스턴", "houston"), 29.76, -95.37, -6.0, "미국 텍사스 (휴스턴)"),
    (("캘리포니아", "california"), 36.74, -119.79, -8.0, "미국 캘리포니아"),
    (("네덜란드", "netherlands", "holland", "westland"), 52.00, 4.21, 1.0, "네덜란드 (웨스트랜드)"),
    (("두바이", "dubai", "uae", "아부다비", "사우디", "riyadh"), 25.20, 55.27, 4.0, "중동 (UAE)"),
    (("안동", "andong"), 36.57, 128.73, 9.0, "경북 안동"),
    (("상주", "sangju"), 36.41, 128.16, 9.0, "경북 상주"),
    (("김제", "gimje"), 35.80, 126.88, 9.0, "전북 김제"),
    (("밀양", "miryang"), 35.50, 128.75, 9.0, "경남 밀양"),
    (("고흥", "goheung"), 34.61, 127.28, 9.0, "전남 고흥"),
    (("진주", "jinju"), 35.18, 128.11, 9.0, "경남 진주"),
    (("나주", "naju"), 35.02, 126.71, 9.0, "전남 나주"),
    (("화성", "hwaseong"), 37.20, 126.83, 9.0, "경기 화성"),
    (("평택", "pyeongtaek"), 36.99, 127.11, 9.0, "경기 평택"),
    (("세종", "sejong"), 36.48, 127.29, 9.0, "세종시"),
    (("대전", "daejeon"), 36.35, 127.38, 9.0, "대전시"),
    (("춘천", "chuncheon"), 37.88, 127.73, 9.0, "강원 춘천"),
    (("제주", "jeju"), 33.50, 126.53, 9.0, "제주도"),
    (("서울", "seoul"), 37.57, 126.98, 9.0, "서울시"),
]


def _to_float(val: Any, default: float, min_val: float | None = None, max_val: float | None = None) -> float:
    try:
        if val is None or isinstance(val, bool):
            out = float(default)
        else:
            out = float(val)
        if not math.isfinite(out):
            out = float(default)
    except Exception:
        out = float(default)
    if min_val is not None:
        out = max(min_val, out)
    if max_val is not None:
        out = min(max_val, out)
    return out


def _normalize_side(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in ("west", "w", "서", "서측", "서쪽", "좌", "left"):
        return "west"
    if s in ("north", "n", "북", "북측", "북쪽", "상", "top", "rear"):
        return "north"
    if s in ("south", "s", "남", "남측", "남쪽", "하", "bottom", "front"):
        return "south"
    return "east"


def _normalize_align(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in ("start", "south", "west", "left", "bottom", "min", "남", "남측", "서", "서측", "좌", "하단", "시작"):
        return "start"
    if s in ("end", "north", "east", "right", "top", "max", "북", "북측", "동", "동측", "우", "상단", "끝"):
        return "end"
    return "center"


def _lookup_nested(containers: list[dict[str, Any]], keys: tuple[str, ...]) -> Any:
    for c in containers:
        if not isinstance(c, dict):
            continue
        for k in keys:
            if k in c and c[k] is not None and str(c[k]).strip() != "":
                return c[k]
    return None


def _ascii_safe_label(text: str, has_korean_font: bool) -> str:
    if has_korean_font:
        return text
    replacements = [
        ("춘분 (03-21)", "Vernal (03-21)"),
        ("하지 (06-21)", "Summer (06-21)"),
        ("추분 (09-23)", "Autumnal (09-23)"),
        ("동지 (12-22)", "Winter (12-22)"),
        ("재배구역 A (하부)", "Zone A (Lower)"),
        ("재배구역 B (상부)", "Zone B (Upper)"),
        ("중앙 복도", "Corridor"),
        ("관리동", "Mgmt Bldg"),
        ("누적 음영 시간 (분/일)", "Cumulative Shadow (min/day)"),
        ("시간대별 음영률 비교 (%)", "Hourly Shadow Ratio (%)"),
        ("월별 평균 음영률 추이 (%)", "Monthly Avg Shadow Ratio (%)"),
        ("일출~일몰 평균", "Daylight Avg"),
        ("09–15시 평균", "09-15h Avg"),
        ("시각 (시)", "Local Time (h)"),
        ("음영률 (%)", "Shadow Ratio (%)"),
        ("부지 배치 평면 개요", "Site Layout Overview"),
        ("동서 방향 X (m)", "Local X (m)"),
        ("남북 방향 Y (m)", "Local Y (m)"),
        ("분/일", "min/d"),
        ("월", "M"),
    ]
    out = str(text)
    for k, v in replacements:
        out = out.replace(k, v)
    out = re.sub(r"[가-힣]+", "", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out or "Solar Analysis"


# ---------------------------------------------------------------------------
# 1. 부지·건물 형상 데이터 모델 및 FEED JSON 연동 추출
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SolarSiteConfig:
    """일영 분석에 필요한 부지·온실·관리동·좌표·천문 파라미터 불변 설정."""

    project_name: str
    w_site: float  # 재배동 폭 X (m)
    l_site: float  # 재배동 길이 Y (m)
    arch_span_m: float
    arch_eave_h_m: float
    arch_roof_h_m: float
    corridor_w_m: float
    mgmt_side: str  # east | west | north | south
    mgmt_width_m: float  # 관리동 깊이(부착변 수직 방향 폭, m)
    mgmt_length_m: float  # 관리동 길이(부착변 평행 방향 길이, m)
    mgmt_align: str  # center | start | end
    mgmt_eave_h_m: float
    mgmt_ridge_h_m: float
    lat: float
    lon: float
    tz_offset: float
    axis_deg: float  # +X축(W_site 방향)의 나침반 방위각(°). 기본 90°=동쪽(+Y=북쪽)
    limit_deg: float  # 최저 보정 태양 고도 (0 / 5 / 10 / 15 °)
    analysis_year: int

    def cache_key(self) -> tuple[Any, ...]:
        return (
            round(self.w_site, 3),
            round(self.l_site, 3),
            round(self.arch_span_m, 3),
            round(self.arch_eave_h_m, 3),
            round(self.arch_roof_h_m, 3),
            round(self.corridor_w_m, 3),
            self.mgmt_side,
            round(self.mgmt_width_m, 3),
            round(self.mgmt_length_m, 3),
            self.mgmt_align,
            round(self.mgmt_eave_h_m, 3),
            round(self.mgmt_ridge_h_m, 3),
            round(self.lat, 5),
            round(self.lon, 5),
            round(self.tz_offset, 2),
            round(self.axis_deg, 2),
            round(self.limit_deg, 2),
            int(self.analysis_year),
        )


def extract_solar_site_defaults(
    raw_data: dict[str, Any] | None,
    plan_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    2번 탭의 `④ FEED 결과 (JSON)` 원본과 `extract_plan_drawing_meta()` 결과에서
    3D 일영 분석용 기본 제원 및 좌표를 자동 추출합니다.
    """
    raw = raw_data if isinstance(raw_data, dict) else {}
    pm = plan_meta if isinstance(plan_meta, dict) else {}

    inputs = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
    outputs = raw.get("outputs") if isinstance(raw.get("outputs"), dict) else {}
    modules = outputs.get("modules") if isinstance(outputs.get("modules"), dict) else {}
    m1 = modules.get("module_1_structure") if isinstance(modules.get("module_1_structure"), dict) else {}
    m4 = modules.get("module_4_heating_emergency") if isinstance(modules.get("module_4_heating_emergency"), dict) else {}
    m6 = modules.get("module_6_semi_closed") if isinstance(modules.get("module_6_semi_closed"), dict) else {}
    geom = raw.get("geometry") if isinstance(raw.get("geometry"), dict) else {}
    mgmt = raw.get("management") if isinstance(raw.get("management"), dict) else {}
    layout = raw.get("layout") if isinstance(raw.get("layout"), dict) else {}
    site = raw.get("site") if isinstance(raw.get("site"), dict) else {}
    proj_meta = raw.get("project_meta") if isinstance(raw.get("project_meta"), dict) else {}
    weather = raw.get("weather") if isinstance(raw.get("weather"), dict) else {}
    climate = raw.get("climate") if isinstance(raw.get("climate"), dict) else {}
    location = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    struct_sub = raw.get("struct_analysis") if isinstance(raw.get("struct_analysis"), dict) else {}
    env = (
        raw.get("envelope")
        if isinstance(raw.get("envelope"), dict)
        else (struct_sub.get("envelope") if isinstance(struct_sub.get("envelope"), dict) else {})
    )

    arch_span_m = _to_float(
        _lookup_nested([inputs, m6, pm, geom, raw], ("arch_span_m", "span_m")),
        default=float(pm.get("span_m", 8.0)),
        min_val=2.0,
    )
    frame_spans = max(1, int(pm.get("frame_spans", 10)))
    w_site = _to_float(
        _lookup_nested([inputs, m6, geom, site, pm, raw], ("W_site", "w_site")),
        default=arch_span_m * frame_spans,
        min_val=4.0,
    )
    l_site = _to_float(
        _lookup_nested([inputs, m6, geom, layout, site, pm, raw], ("L_site", "l_site", "length_m")),
        default=float(pm.get("length_m", 60.0)),
        min_val=6.0,
    )
    arch_eave_h_m = _to_float(
        _lookup_nested([inputs, m6, pm, geom, raw], ("arch_eave_h_m", "eave_h_m")),
        default=float(pm.get("eave_h_m", 5.5)),
        min_val=2.0,
    )
    arch_roof_h_m = _to_float(
        _lookup_nested([inputs, pm, geom, raw], ("arch_roof_h_m", "roof_h_m")),
        default=float(pm.get("roof_h_m", 1.0)),
        min_val=0.3,
    )
    corridor_w_m = _to_float(
        _lookup_nested(
            [inputs, m6, geom, layout, mgmt, env, pm, raw],
            ("sc_central_corridor_w_m", "central_corridor_w_m", "corridor_w_m", "corridor_width_m"),
        ),
        default=float(pm.get("corridor_w_m", 4.0)),
        min_val=0.0,
        max_val=max(l_site * 0.4, 0.0),
    )

    mgmt_side = _normalize_side(
        _lookup_nested(
            [mgmt, env, inputs, m4, layout, geom, pm, raw],
            ("mgmt_bldg_side", "side", "mgmt_side", "management_side"),
        )
        or pm.get("mgmt_side", "east")
    )
    mgmt_width_m = _to_float(
        _lookup_nested(
            [mgmt, env, inputs, m4, layout, geom, pm, raw],
            ("mgmt_bldg_width_m", "width_m", "mgmt_width_m", "management_width_m"),
        ),
        default=float(pm.get("mgmt_width_m", 32.0)),
        min_val=4.0,
    )

    attached_edge_m = l_site if mgmt_side in ("east", "west") else w_site
    mgmt_len_raw = _lookup_nested(
        [mgmt, env, inputs, m4, layout, geom, pm, raw],
        ("mgmt_bldg_length_m", "mgmt_length_m", "management_length_m"),
    )
    if mgmt_len_raw is not None:
        mgmt_length_m = _to_float(mgmt_len_raw, default=attached_edge_m, min_val=4.0, max_val=attached_edge_m)
    else:
        mgmt_length_m = attached_edge_m

    mgmt_align = _normalize_align(
        _lookup_nested(
            [mgmt, env, inputs, m4, layout, geom, pm, raw],
            ("mgmt_bldg_align", "mgmt_align", "align", "management_align"),
        )
    )

    # 관리동 높이 (JSON에 명시된 값 우선, 없으면 온실 측고/총고 기준 합리적 기본값)
    mgmt_eave_h_m = _to_float(
        _lookup_nested(
            [mgmt, env, inputs, m4, layout, geom, raw],
            ("mgmt_eave_h_m", "mgmt_bldg_eave_h_m", "mgmt_height_m", "mgmt_bldg_height_m"),
        ),
        default=max(arch_eave_h_m, 4.5),
        min_val=2.5,
        max_val=30.0,
    )
    mgmt_ridge_default = round(mgmt_eave_h_m + max(min(arch_roof_h_m * 1.2, 2.0), 0.8), 2)
    mgmt_ridge_h_m = _to_float(
        _lookup_nested(
            [mgmt, env, inputs, m4, layout, geom, raw],
            ("mgmt_ridge_h_m", "mgmt_bldg_ridge_h_m", "mgmt_top_h_m", "mgmt_peak_h_m"),
        ),
        default=mgmt_ridge_default,
        min_val=mgmt_eave_h_m,
        max_val=35.0,
    )

    project_name = str(
        _lookup_nested([proj_meta, inputs, pm, raw], ("project_name", "site_name", "geo_site_name"))
        or pm.get("project_name")
        or "스마트팜 온실 프로젝트"
    ).strip()

    # 좌표 및 표준시 추출 (JSON 명시 좌표 최우선 → 지역명 자동 추정 → 한국 기본값)
    coord_containers = [inputs, site, location, weather, climate, proj_meta, m1, raw]
    lat_raw = _lookup_nested(coord_containers, ("lat", "latitude", "geo_lat", "site_lat", "location_lat"))
    lon_raw = _lookup_nested(coord_containers, ("lon", "lng", "longitude", "geo_lon", "site_lon", "location_lon"))
    tz_raw = _lookup_nested(coord_containers, ("tz_offset", "utc_offset", "timezone_offset", "tz_hours"))

    coord_source = "기본값 (대한민국 중부)"
    if lat_raw is not None and lon_raw is not None:
        lat = _to_float(lat_raw, default=36.57, min_val=-66.5, max_val=66.5)
        lon = _to_float(lon_raw, default=128.73, min_val=-180.0, max_val=180.0)
        if tz_raw is not None:
            tz_offset = _to_float(tz_raw, default=round(lon / 15.0), min_val=-12.0, max_val=14.0)
        else:
            tz_offset = 9.0 if (124.0 <= lon <= 132.0 and 33.0 <= lat <= 39.0) else float(round(lon / 15.0))
        coord_source = "JSON 좌표 자동 연동"
    else:
        search_blob = " ".join(
            str(x or "")
            for x in (
                project_name,
                inputs.get("site_name"),
                inputs.get("region"),
                inputs.get("city"),
                inputs.get("country"),
                proj_meta.get("site_name"),
                proj_meta.get("region"),
                site.get("name"),
                site.get("region"),
            )
        ).lower()
        lat, lon, tz_offset = 36.57, 128.73, 9.0
        for keywords, h_lat, h_lon, h_tz, h_label in SITE_COORDINATE_HINTS:
            if any(kw in search_blob for kw in keywords):
                lat, lon, tz_offset = h_lat, h_lon, h_tz
                coord_source = f"부지명 자동 추정 ({h_label})"
                break

    axis_deg = _to_float(
        _lookup_nested([inputs, layout, site, geom, raw], ("axis_deg", "site_axis_deg", "azimuth_deg")),
        default=90.0,
        min_val=0.0,
        max_val=180.0,
    )

    return {
        "project_name": project_name,
        "w_site": round(w_site, 2),
        "l_site": round(l_site, 2),
        "arch_span_m": round(arch_span_m, 2),
        "arch_eave_h_m": round(arch_eave_h_m, 2),
        "arch_roof_h_m": round(arch_roof_h_m, 2),
        "corridor_w_m": round(corridor_w_m, 2),
        "mgmt_side": mgmt_side,
        "mgmt_width_m": round(mgmt_width_m, 2),
        "mgmt_length_m": round(mgmt_length_m, 2),
        "mgmt_align": mgmt_align,
        "mgmt_eave_h_m": round(mgmt_eave_h_m, 2),
        "mgmt_ridge_h_m": round(mgmt_ridge_h_m, 2),
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "tz_offset": round(tz_offset, 1),
        "coord_source": coord_source,
        "axis_deg": round(axis_deg, 1),
    }


def compute_site_rectangles(cfg: SolarSiteConfig) -> dict[str, Any]:
    """
    로컬 부지 좌표계(원점 = 재배동 남서 모서리, X = W_site, Y = L_site)에서
    재배구역 A(하부), 재배구역 B(상부), 중앙 복도, 관리동 평면 박스 및 3D 정점을 계산합니다.
    """
    w = cfg.w_site
    l = cfg.l_site
    cw = max(0.0, min(cfg.corridor_w_m, l * 0.45))

    if cw > 0.05:
        corr_y0 = (l - cw) * 0.5
        corr_y1 = (l + cw) * 0.5
        zone_a = (0.0, 0.0, w, corr_y0)
        zone_b = (0.0, corr_y1, w, l)
        corridor = (0.0, corr_y0, w, corr_y1)
    else:
        zone_a = (0.0, 0.0, w, l * 0.5)
        zone_b = (0.0, l * 0.5, w, l)
        corridor = None

    area_a = (zone_a[2] - zone_a[0]) * (zone_a[3] - zone_a[1])
    area_b = (zone_b[2] - zone_b[0]) * (zone_b[3] - zone_b[1])
    area_total = max(area_a + area_b, 1e-6)

    # 관리동 위치 (east / west / north / south + align: center / start / end)
    mw = cfg.mgmt_width_m
    if cfg.mgmt_side in ("east", "west"):
        ml = min(max(cfg.mgmt_length_m, 4.0), l)
        if cfg.mgmt_align == "start":
            my0 = 0.0
        elif cfg.mgmt_align == "end":
            my0 = l - ml
        else:
            my0 = (l - ml) * 0.5
        my1 = my0 + ml
        if cfg.mgmt_side == "east":
            mx0, mx1 = w, w + mw
        else:
            mx0, mx1 = -mw, 0.0
        # 박공 지붕 용마루는 장변(Y) 방향 중심선
        ridge_pts = [
            ((mx0 + mx1) * 0.5, my0, cfg.mgmt_ridge_h_m),
            ((mx0 + mx1) * 0.5, my1, cfg.mgmt_ridge_h_m),
        ]
    else:
        ml = min(max(cfg.mgmt_length_m, 4.0), w)
        if cfg.mgmt_align == "start":
            mx0 = 0.0
        elif cfg.mgmt_align == "end":
            mx0 = w - ml
        else:
            mx0 = (w - ml) * 0.5
        mx1 = mx0 + ml
        if cfg.mgmt_side == "north":
            my0, my1 = l, l + mw
        else:
            my0, my1 = -mw, 0.0
        # 박공 지붕 용마루는 장변(X) 방향 중심선
        ridge_pts = [
            (mx0, (my0 + my1) * 0.5, cfg.mgmt_ridge_h_m),
            (mx1, (my0 + my1) * 0.5, cfg.mgmt_ridge_h_m),
        ]

    mgmt_rect = (mx0, my0, mx1, my1)
    base_pts = [
        (mx0, my0, 0.0),
        (mx1, my0, 0.0),
        (mx1, my1, 0.0),
        (mx0, my1, 0.0),
    ]
    eave_pts = [
        (mx0, my0, cfg.mgmt_eave_h_m),
        (mx1, my0, cfg.mgmt_eave_h_m),
        (mx1, my1, cfg.mgmt_eave_h_m),
        (mx0, my1, cfg.mgmt_eave_h_m),
    ]
    caster_vertices_3d = base_pts + eave_pts + ridge_pts

    return {
        "zone_a": zone_a,
        "zone_b": zone_b,
        "corridor": corridor,
        "mgmt_rect": mgmt_rect,
        "area_a": area_a,
        "area_b": area_b,
        "area_total": area_total,
        "corridor_area": (w * cw) if corridor is not None else 0.0,
        "mgmt_area": (mx1 - mx0) * (my1 - my0),
        "caster_vertices_3d": caster_vertices_3d,
        "ridge_pts": ridge_pts,
    }


# ---------------------------------------------------------------------------
# 2. NOAA/SPA 근사 천문 계산식 (외부 API 없음 · 벡터화 NumPy)
# ---------------------------------------------------------------------------


def _julian_day_from_ymd(year: int, month: int, day: int) -> float:
    """UTC 00:00 기준 율리우스일(JD)을 계산합니다 (Meeus Algorithm)."""
    y = int(year)
    m = int(month)
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + (a // 4)
    return math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + day + b - 1524.5


def compute_solar_positions(
    target_date: date,
    local_minutes: np.ndarray,
    lat_deg: float,
    lon_deg: float,
    tz_offset_h: float,
) -> dict[str, np.ndarray]:
    """
    NOAA/SPA 근사 천문 계산식(Meeus 기반)으로 주어진 날짜·현지 시각 배열(분)에 대한
    기하 고도, 대기 굴절 보정 고도, 방위각(0°=북, 90°=동, 180°=남, 270°=서), 균시차 등을 벡터 계산합니다.
    """
    mins = np.asarray(local_minutes, dtype=np.float64)
    jd0 = _julian_day_from_ymd(target_date.year, target_date.month, target_date.day)
    jd = jd0 + (mins / 60.0 - tz_offset_h) / 24.0
    t_cent = (jd - 2451545.0) / 36525.0

    # 태양 기하 평균 황경 L0 (deg) & 평균 근점이각 M (deg)
    l0 = (280.46646 + t_cent * (36000.76983 + t_cent * 0.0003032)) % 360.0
    m_anom = 357.52911 + t_cent * (35999.05029 - 0.0001537 * t_cent)
    m_rad = np.deg2rad(m_anom)

    # 지구 궤도 이심률 e
    ecc = 0.016708634 - t_cent * (0.000042037 + 0.0000001267 * t_cent)

    # 중심차 C -> 진황경 -> 시황경
    eq_center = (
        np.sin(m_rad) * (1.914602 - t_cent * (0.004817 + 0.000014 * t_cent))
        + np.sin(2.0 * m_rad) * (0.019993 - 0.000101 * t_cent)
        + np.sin(3.0 * m_rad) * 0.000289
    )
    sun_true_lon = l0 + eq_center
    omega = np.deg2rad(125.04 - 1934.136 * t_cent)
    sun_app_lon = sun_true_lon - 0.00569 - 0.00478 * np.sin(omega)

    # 황도 경사각 (보정)
    mean_obliq = 23.0 + (26.0 + (21.448 - t_cent * (46.815 + t_cent * (0.00059 - t_cent * 0.001813))) / 60.0) / 60.0
    obliq_corr = mean_obliq + 0.00256 * np.cos(omega)
    obliq_rad = np.deg2rad(obliq_corr)
    app_lon_rad = np.deg2rad(sun_app_lon)

    # 태양 적위 delta
    sin_decl = np.sin(obliq_rad) * np.sin(app_lon_rad)
    decl_rad = np.arcsin(np.clip(sin_decl, -1.0, 1.0))

    # 균시차 (Equation of Time, 분)
    var_y = np.tan(obliq_rad * 0.5) ** 2
    l0_rad = np.deg2rad(l0)
    eot_min = 4.0 * np.rad2deg(
        var_y * np.sin(2.0 * l0_rad)
        - 2.0 * ecc * np.sin(m_rad)
        + 4.0 * ecc * var_y * np.sin(m_rad) * np.cos(2.0 * l0_rad)
        - 0.5 * (var_y ** 2) * np.sin(4.0 * l0_rad)
        - 1.25 * (ecc ** 2) * np.sin(2.0 * m_rad)
    )

    # 진태양시(분) & 시간각(°)
    tst_min = (mins + eot_min + 4.0 * lon_deg - 60.0 * tz_offset_h) % 1440.0
    ha_deg = np.where(tst_min / 4.0 < 0.0, tst_min / 4.0 + 180.0, tst_min / 4.0 - 180.0)
    ha_rad = np.deg2rad(ha_deg)

    lat_rad = math.radians(lat_deg)
    cos_zen = np.sin(lat_rad) * np.sin(decl_rad) + np.cos(lat_rad) * np.cos(decl_rad) * np.cos(ha_rad)
    cos_zen = np.clip(cos_zen, -1.0, 1.0)
    zen_rad = np.arccos(cos_zen)
    zen_deg = np.rad2deg(zen_rad)
    elev_geom = 90.0 - zen_deg

    # NOAA 대기 굴절 보정 (Atmospheric Refraction, deg)
    tan_e = np.tan(np.deg2rad(np.where(np.abs(elev_geom) < 1e-4, 1e-4, elev_geom)))
    refrac_high = (58.1 / tan_e - 0.07 / (tan_e ** 3) + 0.000086 / (tan_e ** 5)) / 3600.0
    refrac_mid = (
        1735.0
        + elev_geom * (-518.2 + elev_geom * (103.4 + elev_geom * (-12.79 + elev_geom * 0.711)))
    ) / 3600.0
    refrac_low = (-20.772 / tan_e) / 3600.0

    refrac_deg = np.where(
        elev_geom > 85.0,
        0.0,
        np.where(
            elev_geom > 5.0,
            refrac_high,
            np.where(elev_geom > -0.575, refrac_mid, refrac_low),
        ),
    )
    elev_corr = elev_geom + refrac_deg

    # 태양 방위각 (시계 방향, 북=0°, 동=90°, 남=180°, 서=270°)
    denom = np.cos(lat_rad) * np.sin(zen_rad)
    safe_denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    cos_az = (np.sin(lat_rad) * cos_zen - np.sin(decl_rad)) / safe_denom
    az_base = np.rad2deg(np.arccos(np.clip(cos_az, -1.0, 1.0)))
    az_deg = np.where(
        ha_deg > 0.0,
        (az_base + 180.0) % 360.0,
        (540.0 - az_base) % 360.0,
    )

    return {
        "minutes": mins,
        "elev_geom": elev_geom,
        "refrac_deg": refrac_deg,
        "elev_corr": elev_corr,
        "az_deg": az_deg,
        "decl_deg": np.rad2deg(decl_rad),
        "eot_min": eot_min,
    }


def minutes_to_hhmm(minutes_val: float | None) -> str:
    if minutes_val is None or not math.isfinite(minutes_val):
        return "-"
    total_m = int(round(minutes_val)) % 1440
    hh = total_m // 60
    mm = total_m % 60
    return f"{hh:02d}:{mm:02d}"


@st.cache_data(show_spinner=False, max_entries=64)
def compute_cached_day_ephemeris(
    target_date_iso: str,
    lat_deg: float,
    lon_deg: float,
    tz_offset_h: float,
) -> dict[str, Any]:
    """특정 날짜의 일출·남중·일몰 및 61포인트 주간 태양 궤적 캐시를 반환합니다."""
    t_date = date.fromisoformat(target_date_iso)
    eph = compute_day_ephemeris(t_date, lat_deg, lon_deg, tz_offset_h)
    arc_data: list[tuple[float, float, float]] = []
    if eph["sunrise_min"] is not None and eph["sunset_min"] is not None and eph["sunset_min"] > eph["sunrise_min"]:
        arc_mins = np.linspace(eph["sunrise_min"], eph["sunset_min"], 61)
        arc_pos = compute_solar_positions(t_date, arc_mins, lat_deg, lon_deg, tz_offset_h)
        for k in range(len(arc_mins)):
            arc_data.append(
                (
                    float(arc_mins[k]),
                    max(0.0, float(arc_pos["elev_corr"][k])),
                    float(arc_pos["az_deg"][k]),
                )
            )
    return {
        "date": eph["date"],
        "sunrise_min": eph["sunrise_min"],
        "noon_min": eph["noon_min"],
        "sunset_min": eph["sunset_min"],
        "sunrise_str": eph["sunrise_str"],
        "noon_str": eph["noon_str"],
        "sunset_str": eph["sunset_str"],
        "daylight_min": eph["daylight_min"],
        "max_elev_corr": eph["max_elev_corr"],
        "max_elev_geom": eph["max_elev_geom"],
        "arc_points": arc_data,
    }


def compute_day_ephemeris(
    target_date: date,
    lat_deg: float,
    lon_deg: float,
    tz_offset_h: float,
) -> dict[str, Any]:
    """특정 날짜의 1분 간격 태양 궤도 및 일출·남중·일몰 시각, 최대 보정 고도를 계산합니다."""
    mins_1m = np.arange(0.0, 1440.0, 1.0, dtype=np.float64)
    pos = compute_solar_positions(target_date, mins_1m, lat_deg, lon_deg, tz_offset_h)
    eg = pos["elev_geom"]
    ec = pos["elev_corr"]

    # NOAA 표준 일출·일몰 기준: 기하 고도 -0.833° (태양 상연 + 표준 대기굴절)
    thresh = -0.833
    noon_idx = int(np.argmax(eg))
    noon_min = float(mins_1m[noon_idx])
    max_elev_corr = float(ec[noon_idx])
    max_elev_geom = float(eg[noon_idx])

    sunrise_min: float | None = None
    sunset_min: float | None = None

    above = eg >= thresh
    # 상승 교차 (일출)
    for i in range(1, noon_idx + 1):
        if (not above[i - 1]) and above[i]:
            d0 = thresh - eg[i - 1]
            span = eg[i] - eg[i - 1]
            frac = float(d0 / span) if abs(span) > 1e-9 else 0.0
            sunrise_min = float(mins_1m[i - 1] + frac)
            break
    # 하강 교차 (일몰)
    for i in range(noon_idx + 1, len(eg)):
        if above[i - 1] and (not above[i]):
            d0 = eg[i - 1] - thresh
            span = eg[i - 1] - eg[i]
            frac = float(d0 / span) if abs(span) > 1e-9 else 0.0
            sunset_min = float(mins_1m[i - 1] + frac)
            break

    if sunrise_min is None and above[0] and above[noon_idx]:
        sunrise_min = 0.0
    if sunset_min is None and above[-1] and above[noon_idx]:
        sunset_min = 1439.0

    daylight_min = (
        max(0.0, sunset_min - sunrise_min)
        if (sunrise_min is not None and sunset_min is not None)
        else 0.0
    )

    return {
        "date": target_date,
        "sunrise_min": sunrise_min,
        "noon_min": noon_min,
        "sunset_min": sunset_min,
        "sunrise_str": minutes_to_hhmm(sunrise_min),
        "noon_str": minutes_to_hhmm(noon_min),
        "sunset_str": minutes_to_hhmm(sunset_min),
        "daylight_min": daylight_min,
        "max_elev_corr": max_elev_corr,
        "max_elev_geom": max_elev_geom,
        "pos_1m": pos,
    }


# ---------------------------------------------------------------------------
# 3. 2D 기하 연산 (볼록껍질 · Sutherland-Hodgman 직사각형 클리핑 · 면적 · 도달 거리)
# ---------------------------------------------------------------------------


def _cross_2d(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull_2d(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's Monotone Chain으로 반시계 방향(CCW) 2D 볼록껍질을 반환합니다."""
    pts = sorted(set((round(p[0], 6), round(p[1], 6)) for p in points))
    if len(pts) <= 2:
        return pts
    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and _cross_2d(lower[-2], lower[-1], p) <= 1e-9:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross_2d(upper[-2], upper[-1], p) <= 1e-9:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def clip_polygon_to_rect(
    poly: list[tuple[float, float]],
    rect: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman 알고리즘으로 2D 다각형을 축정렬 직사각형(x0, y0, x1, y1)에 클리핑합니다."""
    if len(poly) < 3:
        return []
    x0, y0, x1, y1 = rect
    output = list(poly)

    # 4개 반평면 순차 클리핑: x >= x0, x <= x1, y >= y0, y <= y1
    for edge in range(4):
        if not output:
            return []
        inp = output
        output = []
        s = inp[-1]
        for e in inp:
            if edge == 0:
                s_in, e_in = (s[0] >= x0), (e[0] >= x0)
            elif edge == 1:
                s_in, e_in = (s[0] <= x1), (e[0] <= x1)
            elif edge == 2:
                s_in, e_in = (s[1] >= y0), (e[1] >= y0)
            else:
                s_in, e_in = (s[1] <= y1), (e[1] <= y1)

            def _intersect(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                if edge == 0:
                    t = (x0 - p1[0]) / dx if abs(dx) > 1e-12 else 0.0
                    return (x0, p1[1] + t * dy)
                if edge == 1:
                    t = (x1 - p1[0]) / dx if abs(dx) > 1e-12 else 0.0
                    return (x1, p1[1] + t * dy)
                if edge == 2:
                    t = (y0 - p1[1]) / dy if abs(dy) > 1e-12 else 0.0
                    return (p1[0] + t * dx, y0)
                t = (y1 - p1[1]) / dy if abs(dy) > 1e-12 else 0.0
                return (p1[0] + t * dx, y1)

            if e_in:
                if not s_in:
                    output.append(_intersect(s, e))
                output.append(e)
            elif s_in:
                output.append(_intersect(s, e))
            s = e
    return output


def polygon_area(poly: list[tuple[float, float]]) -> float:
    """Shoelace 공식으로 2D 단순 다각형의 면적(㎡)을 반환합니다."""
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


def solar_vector_local(elev_deg: float, az_deg: float, axis_deg: float) -> tuple[float, float, float]:
    """
    태양 고도·방위각(0°=북, 90°=동)을 로컬 부지 좌표계(+X=axis_deg, +Y=axis_deg-90°, +Z=상향)
    단위 벡터 (sx, sy, sz)로 변환합니다. (태양을 향하는 방향)
    """
    el_r = math.radians(elev_deg)
    az_r = math.radians(az_deg)
    e_world = math.cos(el_r) * math.sin(az_r)
    n_world = math.cos(el_r) * math.cos(az_r)
    u_world = math.sin(el_r)

    ax_r = math.radians(axis_deg)
    sx = e_world * math.sin(ax_r) + n_world * math.cos(ax_r)
    sy = -e_world * math.cos(ax_r) + n_world * math.sin(ax_r)
    return (sx, sy, u_world)


def compute_instant_shadow(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    elev_corr_deg: float,
    az_deg: float,
) -> dict[str, Any]:
    """
    특정 시각의 태양 고도(보정)·방위각에 대해 관리동 그림자 다각형,
    재배구역 A·B 음영 면적(㎡)·음영률(%)·최대 도달 거리(m)를 해석적으로 산출합니다.
    """
    eff_min = max(cfg.limit_deg, 0.25)
    if elev_corr_deg < eff_min:
        return {
            "active": False,
            "shadow_poly": [],
            "clip_a": [],
            "clip_b": [],
            "area_a_m2": 0.0,
            "area_b_m2": 0.0,
            "area_total_m2": 0.0,
            "ratio_a_pct": 0.0,
            "ratio_b_pct": 0.0,
            "ratio_total_pct": 0.0,
            "max_reach_m": 0.0,
            "sun_vec": solar_vector_local(max(elev_corr_deg, 0.0), az_deg, cfg.axis_deg),
        }

    sx, sy, sz = solar_vector_local(elev_corr_deg, az_deg, cfg.axis_deg)
    inv_sz = 1.0 / max(sz, 1e-6)
    dx_per_m = -sx * inv_sz
    dy_per_m = -sy * inv_sz

    proj_pts: list[tuple[float, float]] = [
        (vx + vz * dx_per_m, vy + vz * dy_per_m)
        for (vx, vy, vz) in geom["caster_vertices_3d"]
    ]
    shadow_poly = convex_hull_2d(proj_pts)
    clip_a = clip_polygon_to_rect(shadow_poly, geom["zone_a"])
    clip_b = clip_polygon_to_rect(shadow_poly, geom["zone_b"])
    area_a = polygon_area(clip_a)
    area_b = polygon_area(clip_b)
    area_tot = area_a + area_b

    # 최대 도달 거리 (관리동 부착 경계선에서 재배구역 내부로의 수직 침투 거리, m)
    max_reach = 0.0
    crop_pts = clip_a + clip_b
    if crop_pts and area_tot > 1e-4:
        if cfg.mgmt_side == "east":
            max_reach = max(0.0, max(cfg.w_site - px for px, _ in crop_pts))
        elif cfg.mgmt_side == "west":
            max_reach = max(0.0, max(px for px, _ in crop_pts))
        elif cfg.mgmt_side == "north":
            max_reach = max(0.0, max(cfg.l_site - py for _, py in crop_pts))
        else:  # south
            max_reach = max(0.0, max(py for _, py in crop_pts))

    return {
        "active": True,
        "shadow_poly": shadow_poly,
        "clip_a": clip_a,
        "clip_b": clip_b,
        "area_a_m2": area_a,
        "area_b_m2": area_b,
        "area_total_m2": area_tot,
        "ratio_a_pct": (area_a / max(geom["area_a"], 1e-6)) * 100.0,
        "ratio_b_pct": (area_b / max(geom["area_b"], 1e-6)) * 100.0,
        "ratio_total_pct": (area_tot / max(geom["area_total"], 1e-6)) * 100.0,
        "max_reach_m": max_reach,
        "sun_vec": (sx, sy, sz),
    }


def _compute_peak90_window_str(rows: list[dict[str, Any]], key: str, step_min: int) -> str:
    """최대 음영 면적의 90% 이상 가려지는 시간대 구간 문자열을 생성합니다."""
    if not rows:
        return "음영 없음"
    max_v = max(float(r.get(key, 0.0)) for r in rows)
    if max_v <= 1e-3:
        return "음영 없음"
    thresh = max_v * 0.90
    hit_mins = [float(r["minute"]) for r in rows if float(r.get(key, 0.0)) >= thresh]
    if not hit_mins:
        return "음영 없음"
    runs: list[tuple[float, float]] = []
    run_s = hit_mins[0]
    run_e = hit_mins[0]
    gap_lim = float(step_min) * 1.5
    for m_v in hit_mins[1:]:
        if m_v - run_e <= gap_lim:
            run_e = m_v
        else:
            runs.append((run_s, run_e))
            run_s = m_v
            run_e = m_v
    runs.append((run_s, run_e))
    parts: list[str] = []
    for s_m, e_m in runs:
        if abs(e_m - s_m) < 1e-3:
            parts.append(f"{minutes_to_hhmm(s_m)} 전후")
        else:
            parts.append(f"{minutes_to_hhmm(s_m)}~{minutes_to_hhmm(e_m)}")
    return ", ".join(parts)


def _evaluate_day_series(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    target_date: date,
    step_min: int = 10,
) -> dict[str, Any]:
    """하루 전체(step_min 간격) 시간별 음영 시계열 및 요약 통계를 해석적으로 산출합니다."""
    eph = compute_day_ephemeris(target_date, cfg.lat, cfg.lon, cfg.tz_offset)
    sr = eph["sunrise_min"]
    ss = eph["sunset_min"]
    if sr is None or ss is None or ss <= sr:
        return {
            "ephemeris": eph,
            "rows": [],
            "avg_shadow_min_per_day": 0.0,
            "avg_shadow_min_a": 0.0,
            "avg_shadow_min_b": 0.0,
            "daylight_avg_ratio_pct": 0.0,
            "daylight_avg_ratio_a_pct": 0.0,
            "daylight_avg_ratio_b_pct": 0.0,
            "core_09_15_avg_ratio_pct": 0.0,
            "core_09_15_avg_ratio_a_pct": 0.0,
            "core_09_15_avg_ratio_b_pct": 0.0,
            "max_ratio_pct": 0.0,
            "max_area_m2": 0.0,
            "max_reach_m": 0.0,
            "peak_total_time_str": "-",
            "peak_a_time_str": "-",
            "peak_a_area_m2": 0.0,
            "peak_a_ratio_pct": 0.0,
            "peak_b_time_str": "-",
            "peak_b_area_m2": 0.0,
            "peak_b_ratio_pct": 0.0,
            "peak90_window_str": "음영 없음",
            "peak90_a_window_str": "음영 없음",
            "peak90_b_window_str": "음영 없음",
        }

    # 등간격 (00:00~23:50 중 일출~일몰 구간)
    start_m = math.ceil(sr / step_min) * step_min
    end_m = math.floor(ss / step_min) * step_min
    if end_m < start_m:
        sample_mins = np.array([eph["noon_min"]], dtype=np.float64)
    else:
        sample_mins = np.arange(start_m, end_m + 0.1, float(step_min), dtype=np.float64)

    pos = compute_solar_positions(target_date, sample_mins, cfg.lat, cfg.lon, cfg.tz_offset)
    rows: list[dict[str, Any]] = []
    tot_ratio_sum = 0.0
    a_ratio_sum = 0.0
    b_ratio_sum = 0.0
    tot_steps = 0
    core_ratio_sum = 0.0
    core_a_ratio_sum = 0.0
    core_b_ratio_sum = 0.0
    core_steps = 0
    weighted_shadow_min = 0.0
    weighted_shadow_min_a = 0.0
    weighted_shadow_min_b = 0.0
    max_ratio = 0.0
    max_area = 0.0
    max_reach = 0.0
    peak_total_time = "-"
    peak_a_time = "-"
    peak_a_area = 0.0
    peak_a_ratio = 0.0
    peak_b_time = "-"
    peak_b_area = 0.0
    peak_b_ratio = 0.0

    for idx in range(len(sample_mins)):
        m_val = float(sample_mins[idx])
        el_g = float(pos["elev_geom"][idx])
        el_c = float(pos["elev_corr"][idx])
        az = float(pos["az_deg"][idx])
        sh = compute_instant_shadow(cfg, geom, el_c, az)
        r_tot = float(sh["ratio_total_pct"])
        r_a = float(sh["ratio_a_pct"])
        r_b = float(sh["ratio_b_pct"])
        a_tot = float(sh["area_total_m2"])
        a_a = float(sh["area_a_m2"])
        a_b = float(sh["area_b_m2"])
        reach = float(sh["max_reach_m"])
        t_str = minutes_to_hhmm(m_val)

        rows.append(
            {
                "minute": m_val,
                "time_str": t_str,
                "hour_float": m_val / 60.0,
                "elev_geom_deg": round(el_g, 2),
                "elev_corr_deg": round(el_c, 2),
                "az_deg": round(az, 2),
                "area_a_m2": round(a_a, 2),
                "area_b_m2": round(a_b, 2),
                "area_total_m2": round(a_tot, 2),
                "ratio_a_pct": round(r_a, 2),
                "ratio_b_pct": round(r_b, 2),
                "ratio_total_pct": round(r_tot, 2),
                "max_reach_m": round(reach, 2),
            }
        )
        tot_ratio_sum += r_tot
        a_ratio_sum += r_a
        b_ratio_sum += r_b
        tot_steps += 1
        weighted_shadow_min += (r_tot / 100.0) * float(step_min)
        weighted_shadow_min_a += (r_a / 100.0) * float(step_min)
        weighted_shadow_min_b += (r_b / 100.0) * float(step_min)
        if 540.0 <= m_val <= 900.0:  # 09:00 ~ 15:00
            core_ratio_sum += r_tot
            core_a_ratio_sum += r_a
            core_b_ratio_sum += r_b
            core_steps += 1
        if r_tot > max_ratio:
            max_ratio = r_tot
        if a_tot > max_area:
            max_area = a_tot
            peak_total_time = t_str
        if a_a > peak_a_area:
            peak_a_area = a_a
            peak_a_ratio = r_a
            peak_a_time = t_str
        if a_b > peak_b_area:
            peak_b_area = a_b
            peak_b_ratio = r_b
            peak_b_time = t_str
        if reach > max_reach:
            max_reach = reach

    return {
        "ephemeris": eph,
        "rows": rows,
        "avg_shadow_min_per_day": weighted_shadow_min,
        "avg_shadow_min_a": weighted_shadow_min_a,
        "avg_shadow_min_b": weighted_shadow_min_b,
        "daylight_avg_ratio_pct": (tot_ratio_sum / tot_steps) if tot_steps > 0 else 0.0,
        "daylight_avg_ratio_a_pct": (a_ratio_sum / tot_steps) if tot_steps > 0 else 0.0,
        "daylight_avg_ratio_b_pct": (b_ratio_sum / tot_steps) if tot_steps > 0 else 0.0,
        "core_09_15_avg_ratio_pct": (core_ratio_sum / core_steps) if core_steps > 0 else 0.0,
        "core_09_15_avg_ratio_a_pct": (core_a_ratio_sum / core_steps) if core_steps > 0 else 0.0,
        "core_09_15_avg_ratio_b_pct": (core_b_ratio_sum / core_steps) if core_steps > 0 else 0.0,
        "max_ratio_pct": max_ratio,
        "max_area_m2": max_area,
        "max_reach_m": max_reach,
        "peak_total_time_str": peak_total_time if max_area > 1e-3 else "-",
        "peak_a_time_str": peak_a_time if peak_a_area > 1e-3 else "-",
        "peak_a_area_m2": peak_a_area,
        "peak_a_ratio_pct": peak_a_ratio,
        "peak_b_time_str": peak_b_time if peak_b_area > 1e-3 else "-",
        "peak_b_area_m2": peak_b_area,
        "peak_b_ratio_pct": peak_b_ratio,
        "peak90_window_str": _compute_peak90_window_str(rows, "area_total_m2", step_min),
        "peak90_a_window_str": _compute_peak90_window_str(rows, "area_a_m2", step_min),
        "peak90_b_window_str": _compute_peak90_window_str(rows, "area_b_m2", step_min),
    }


@st.cache_data(show_spinner=False, max_entries=32)
def compute_cached_day_series(cfg_key: tuple[Any, ...], cfg: SolarSiteConfig, target_date_iso: str, step_min: int = 10) -> dict[str, Any]:
    _ = cfg_key
    geom = compute_site_rectangles(cfg)
    t_date = date.fromisoformat(target_date_iso)
    return _evaluate_day_series(cfg, geom, t_date, step_min=step_min)


@st.cache_data(show_spinner=False, max_entries=24)
def compute_daily_heatmap_grid(
    cfg_key: tuple[Any, ...],
    cfg: SolarSiteConfig,
    target_date_iso: str,
    grid_step_m: float = 0.5,
    time_step_min: int = 5,
) -> dict[str, Any]:
    """
    0.5m 정밀 격자 위에서 하루 누적 음영 시간(분/일)을 벡터화 NumPy 반평면 판정으로 계산합니다.
    중앙 복도 셀은 NaN으로 마스킹해 재배구역 A·B만 정량화합니다.
    """
    _ = cfg_key
    geom = compute_site_rectangles(cfg)
    t_date = date.fromisoformat(target_date_iso)
    eph = compute_day_ephemeris(t_date, cfg.lat, cfg.lon, cfg.tz_offset)

    # 0.5m 격자 중심 좌표 생성
    nx = max(2, int(round(cfg.w_site / grid_step_m)))
    ny = max(2, int(round(cfg.l_site / grid_step_m)))
    xs = (np.arange(nx, dtype=np.float32) + 0.5) * (cfg.w_site / nx)
    ys = (np.arange(ny, dtype=np.float32) + 0.5) * (cfg.l_site / ny)
    gx, gy = np.meshgrid(xs, ys)  # shape: (ny, nx)

    # 중앙 복도 마스킹 (True = 재배구역 A 또는 B)
    corridor = geom["corridor"]
    if corridor is not None:
        _, cy0, _, cy1 = corridor
        crop_mask = (gy <= cy0) | (gy >= cy1)
    else:
        crop_mask = np.ones_like(gx, dtype=bool)

    accum_min = np.zeros((ny, nx), dtype=np.float32)
    sr = eph["sunrise_min"]
    ss = eph["sunset_min"]
    eff_min = max(cfg.limit_deg, 0.25)

    if sr is not None and ss is not None and ss > sr:
        start_m = math.ceil(sr / time_step_min) * time_step_min
        end_m = math.floor(ss / time_step_min) * time_step_min
        sample_mins = (
            np.arange(start_m, end_m + 0.1, float(time_step_min), dtype=np.float64)
            if end_m >= start_m
            else np.array([eph["noon_min"]], dtype=np.float64)
        )
        pos = compute_solar_positions(t_date, sample_mins, cfg.lat, cfg.lon, cfg.tz_offset)

        for idx in range(len(sample_mins)):
            el_c = float(pos["elev_corr"][idx])
            if el_c < eff_min:
                continue
            az = float(pos["az_deg"][idx])
            sx, sy, sz = solar_vector_local(el_c, az, cfg.axis_deg)
            inv_sz = 1.0 / max(sz, 1e-6)
            dx_m = -sx * inv_sz
            dy_m = -sy * inv_sz
            proj = [(vx + vz * dx_m, vy + vz * dy_m) for (vx, vy, vz) in geom["caster_vertices_3d"]]
            hull = convex_hull_2d(proj)
            if len(hull) < 3:
                continue

            # 빠른 바운딩박스 프리체크 (온실 [0..W, 0..L]과 교차하지 않으면 스킵)
            hx = [p[0] for p in hull]
            hy = [p[1] for p in hull]
            hx_min, hx_max = min(hx), max(hx)
            hy_min, hy_max = min(hy), max(hy)
            if hx_max <= 0.0 or hx_min >= cfg.w_site or hy_max <= 0.0 or hy_min >= cfg.l_site:
                continue

            # 교차하는 부분 슬라이스에만 반평면 검사 수행 -> 매우 빠름!
            ix0 = max(0, int(math.floor(hx_min / (cfg.w_site / nx))) - 1)
            ix1 = min(nx, int(math.ceil(hx_max / (cfg.w_site / nx))) + 1)
            iy0 = max(0, int(math.floor(hy_min / (cfg.l_site / ny))) - 1)
            iy1 = min(ny, int(math.ceil(hy_max / (cfg.l_site / ny))) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            sub_x = gx[iy0:iy1, ix0:ix1]
            sub_y = gy[iy0:iy1, ix0:ix1]
            inside = np.ones(sub_x.shape, dtype=bool)
            n_h = len(hull)
            for k in range(n_h):
                x1, y1 = hull[k]
                x2, y2 = hull[(k + 1) % n_h]
                ex = x2 - x1
                ey = y2 - y1
                inside &= (ex * (sub_y - y1) - ey * (sub_x - x1)) >= -1e-5
            accum_min[iy0:iy1, ix0:ix1] += inside.astype(np.float32) * float(time_step_min)

    z_grid = np.where(crop_mask, accum_min, np.nan)
    valid_vals = accum_min[crop_mask]
    cell_area = (cfg.w_site / nx) * (cfg.l_site / ny)
    affected_cells = int(np.sum(valid_vals > 0.0))
    affected_area_m2 = affected_cells * cell_area
    max_shadow_min = float(np.max(valid_vals)) if valid_vals.size > 0 else 0.0
    mean_shadow_min = float(np.mean(valid_vals)) if valid_vals.size > 0 else 0.0
    over_60m_area_m2 = float(np.sum(valid_vals >= 60.0)) * cell_area
    over_120m_area_m2 = float(np.sum(valid_vals >= 120.0)) * cell_area

    return {
        "xs": xs,
        "ys": ys,
        "z_min": z_grid,
        "grid_step_m": grid_step_m,
        "nx": nx,
        "ny": ny,
        "affected_area_m2": affected_area_m2,
        "affected_ratio_pct": (affected_area_m2 / max(geom["area_total"], 1e-6)) * 100.0,
        "over_60m_area_m2": over_60m_area_m2,
        "over_120m_area_m2": over_120m_area_m2,
        "max_shadow_min": max_shadow_min,
        "mean_shadow_min": mean_shadow_min,
    }


@st.cache_data(show_spinner=False, max_entries=16)
def compute_seasonal_summary(cfg_key: tuple[Any, ...], cfg: SolarSiteConfig) -> dict[str, Any]:
    """춘분·하지·추분·동지 4개 절기의 일영 비교표 및 시간별 시계열을 계산합니다."""
    _ = cfg_key
    geom = compute_site_rectangles(cfg)
    records: list[dict[str, Any]] = []
    series_map: dict[str, dict[str, Any]] = {}
    for s_key, s_label, mo, dy in SEASON_PRESETS:
        dt = date(cfg.analysis_year, mo, dy)
        res = _evaluate_day_series(cfg, geom, dt, step_min=10)
        eph = res["ephemeris"]
        series_map[s_key] = {"label": s_label, "date": dt, "result": res}
        records.append(
            {
                "절기": s_label,
                "날짜": dt.isoformat(),
                "일출": eph["sunrise_str"],
                "남중": eph["noon_str"],
                "일몰": eph["sunset_str"],
                "남중 보정고도 (°)": round(eph["max_elev_corr"], 1),
                "평균 음영 시간 (분/일)": round(res["avg_shadow_min_per_day"], 1),
                "하루 평균 음영률 (%)": round(res["daylight_avg_ratio_pct"], 2),
                "09–15시 평균 음영률 (%)": round(res["core_09_15_avg_ratio_pct"], 2),
                "최대 음영 면적 (㎡)": round(res["max_area_m2"], 1),
                "최대 음영률 (%)": round(res["max_ratio_pct"], 2),
                "최대 도달 거리 (m)": round(res["max_reach_m"], 1),
            }
        )
    return {"table_df": pd.DataFrame(records), "series_map": series_map}


@st.cache_data(show_spinner=False, max_entries=8)
def compute_annual_365_summary(cfg_key: tuple[Any, ...], cfg: SolarSiteConfig) -> dict[str, Any]:
    """
    연간 365일(윤년 366일) 전체에 대해 일출·남중·일몰, 하루 평균 음영률(%),
    09–15시 평균 음영률(%), 하루 평균 음영 시간(분/일), 최대 도달 거리를 계산합니다.
    """
    _ = cfg_key
    geom = compute_site_rectangles(cfg)
    start_dt = date(cfg.analysis_year, 1, 1)
    end_dt = date(cfg.analysis_year, 12, 31)
    n_days = (end_dt - start_dt).days + 1

    daily_rows: list[dict[str, Any]] = []
    sum_min_a = 0.0
    sum_min_b = 0.0
    sum_day_a = 0.0
    sum_day_b = 0.0
    sum_core_a = 0.0
    sum_core_b = 0.0
    # 연간 365일 해석적 클리핑 (15분 간격 -> 365일 전체 < 0.35초)
    for d_idx in range(n_days):
        cur_dt = start_dt + timedelta(days=d_idx)
        res = _evaluate_day_series(cfg, geom, cur_dt, step_min=15)
        eph = res["ephemeris"]
        sum_min_a += float(res.get("avg_shadow_min_a", 0.0))
        sum_min_b += float(res.get("avg_shadow_min_b", 0.0))
        sum_day_a += float(res.get("daylight_avg_ratio_a_pct", 0.0))
        sum_day_b += float(res.get("daylight_avg_ratio_b_pct", 0.0))
        sum_core_a += float(res.get("core_09_15_avg_ratio_a_pct", 0.0))
        sum_core_b += float(res.get("core_09_15_avg_ratio_b_pct", 0.0))
        daily_rows.append(
            {
                "날짜": cur_dt.isoformat(),
                "월": cur_dt.month,
                "일출": eph["sunrise_str"],
                "남중": eph["noon_str"],
                "일몰": eph["sunset_str"],
                "가조시간 (h)": round(eph["daylight_min"] / 60.0, 2),
                "남중 보정고도 (°)": round(eph["max_elev_corr"], 1),
                "하루 평균 음영률 (%)": round(res["daylight_avg_ratio_pct"], 2),
                "09–15시 평균 음영률 (%)": round(res["core_09_15_avg_ratio_pct"], 2),
                "평균 음영 시간 (분/일)": round(res["avg_shadow_min_per_day"], 1),
                "최대 음영 면적 (㎡)": round(res["max_area_m2"], 1),
                "최대 도달 거리 (m)": round(res["max_reach_m"], 1),
            }
        )

    daily_df = pd.DataFrame(daily_rows)
    monthly_rows: list[dict[str, Any]] = []
    for mo in range(1, 13):
        sub = daily_df[daily_df["월"] == mo]
        if sub.empty:
            continue
        monthly_rows.append(
            {
                "월": f"{mo}월",
                "월번호": mo,
                "일수": int(len(sub)),
                "평균 가조시간 (h)": round(float(sub["가조시간 (h)"].mean()), 2),
                "평균 남중고도 (°)": round(float(sub["남중 보정고도 (°)"].mean()), 1),
                "하루 평균 음영률 (%)": round(float(sub["하루 평균 음영률 (%)"].mean()), 2),
                "09–15시 평균 음영률 (%)": round(float(sub["09–15시 평균 음영률 (%)"].mean()), 2),
                "평균 음영 시간 (분/일)": round(float(sub["평균 음영 시간 (분/일)"].mean()), 1),
                "월 최대 도달 거리 (m)": round(float(sub["최대 도달 거리 (m)"].max()), 1),
            }
        )
    monthly_df = pd.DataFrame(monthly_rows)

    inv_days = 1.0 / max(1, n_days)
    annual_kpis = {
        "n_days": n_days,
        "annual_daylight_avg_ratio_pct": round(float(daily_df["하루 평균 음영률 (%)"].mean()), 2),
        "annual_daylight_avg_ratio_a_pct": round(sum_day_a * inv_days, 2),
        "annual_daylight_avg_ratio_b_pct": round(sum_day_b * inv_days, 2),
        "annual_core_09_15_avg_ratio_pct": round(float(daily_df["09–15시 평균 음영률 (%)"].mean()), 2),
        "annual_core_09_15_avg_ratio_a_pct": round(sum_core_a * inv_days, 2),
        "annual_core_09_15_avg_ratio_b_pct": round(sum_core_b * inv_days, 2),
        "annual_avg_shadow_min_per_day": round(float(daily_df["평균 음영 시간 (분/일)"].mean()), 1),
        "annual_avg_shadow_min_a": round(sum_min_a * inv_days, 1),
        "annual_avg_shadow_min_b": round(sum_min_b * inv_days, 1),
        "annual_max_ratio_day": str(daily_df.loc[daily_df["하루 평균 음영률 (%)"].idxmax(), "날짜"]),
        "annual_max_daylight_ratio_pct": round(float(daily_df["하루 평균 음영률 (%)"].max()), 2),
        "annual_max_reach_m": round(float(daily_df["최대 도달 거리 (m)"].max()), 1),
    }

    return {
        "daily_df": daily_df,
        "monthly_df": monthly_df,
        "annual_kpis": annual_kpis,
    }


# ---------------------------------------------------------------------------
# 4. Plotly 인터랙티브 시각화 (3D / 평면 / 0.5m 히트맵 / 시간별 차트)
# ---------------------------------------------------------------------------


def _north_unit_local(axis_deg: float) -> tuple[float, float]:
    """로컬 좌표계에서 진북(True North) 방향 단위 벡터 (nx, ny)를 반환합니다."""
    ax_r = math.radians(axis_deg)
    return (math.cos(ax_r), math.sin(ax_r))


def _mesh_rect_xy(rect: tuple[float, float, float, float], z: float = 0.0) -> tuple[list[float], list[float], list[float], list[int], list[int], list[int]]:
    x0, y0, x1, y1 = rect
    return (
        [x0, x1, x1, x0],
        [y0, y0, y1, y1],
        [z, z, z, z],
        [0, 0],
        [1, 2],
        [2, 3],
    )


def _mesh_polygon_xy(poly: list[tuple[float, float]], z: float = 0.05) -> tuple[list[float], list[float], list[float], list[int], list[int], list[int]]:
    """볼록 2D 다각형을 부채꼴 삼각분할(Fan Triangulation)해 Mesh3d 좌표로 변환합니다."""
    n = len(poly)
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    zs = [z] * n
    ii = [0] * max(0, n - 2)
    jj = list(range(1, max(1, n - 1)))
    kk = list(range(2, n))
    return xs, ys, zs, ii, jj, kk


def _solar_arc_radius(cfg: SolarSiteConfig) -> float:
    """3D 태양 궤적 반경을 온실 부지 크기에 맞춰 콤팩트하게 산출합니다."""
    return max(float(cfg.w_site), float(cfg.l_site)) * 0.52 + 6.0


def _compute_solar_3d_scene_bounds(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
) -> dict[str, Any]:
    """
    태양 이동(일출~일몰) 및 절기 변경 시에도 3D 온실·관리동 모델 크기가
    커졌다 작아졌다 하지 않도록 고정 3D 축 범위(range)와 비율(aspectratio)을 계산합니다.
    """
    w, l = float(cfg.w_site), float(cfg.l_site)
    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    cx_site, cy_site = w * 0.5, l * 0.5
    arc_r = _solar_arc_radius(cfg)
    n_len = max(w, l) * 0.12
    n_ox = min(0.0, mx0) - max(w, l) * 0.06
    n_oy = max(l, my1) - n_len * 0.5

    x_min = min(0.0, mx0, n_ox - n_len, cx_site - arc_r) - 4.0
    x_max = max(w, mx1, n_ox + n_len, cx_site + arc_r) + 4.0
    y_min = min(0.0, my0, n_oy - n_len, cy_site - arc_r) - 4.0
    y_max = max(l, my1, n_oy + n_len, cy_site + arc_r) + 4.0
    z_max = max(arc_r * 1.02, float(cfg.mgmt_ridge_h_m) + 18.0, 36.0)

    dx = max(x_max - x_min, 1.0)
    dy = max(y_max - y_min, 1.0)
    dz = max(z_max, 1.0)
    ref_span = max(dx, dy, dz, 1.0)
    return {
        "x_range": [round(x_min, 2), round(x_max, 2)],
        "y_range": [round(y_min, 2), round(y_max, 2)],
        "z_range": [0.0, round(z_max, 2)],
        "clip_rect": (x_min, y_min, x_max, y_max),
        "aspectratio": dict(
            x=round((dx / ref_span) * 1.08, 4),
            y=round((dy / ref_span) * 1.08, 4),
            z=round((dz / ref_span) * 0.94, 4),
        ),
    }


def _clip_visual_shadow_poly(
    poly: list[tuple[float, float]],
    clip_rect: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """3D 뷰어 표시용 전체 그림자 다각형을 고정 뷰 박스 경계 안으로 깔끔하게 자릅니다."""
    if len(poly) < 3:
        return []
    return clip_polygon_to_rect(poly, clip_rect)


def build_solar_3d_figure(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    target_date: date,
    selected_minute: float,
    instant_shadow: dict[str, Any],
    elev_corr_deg: float,
    az_deg: float,
    day_eph: dict[str, Any] | None = None,
) -> go.Figure:
    """모드 1: 3D (태양 궤적 + 온실·관리동 + 실시간 그림자) 인터랙티브 Plotly 3D 뷰어를 생성합니다."""
    fig = go.Figure()
    scene_bounds = _compute_solar_3d_scene_bounds(cfg, geom)

    # 1) 재배구역 A (하부) & B (상부) & 중앙 복도 바닥면
    for z_key, z_name, z_col in (
        ("zone_a", "재배구역 A (하부)", "rgba(167, 243, 208, 0.78)"),
        ("zone_b", "재배구역 B (상부)", "rgba(209, 250, 229, 0.76)"),
    ):
        mx, my, mz, mi, mj, mk = _mesh_rect_xy(geom[z_key], z=0.0)
        fig.add_trace(
            go.Mesh3d(
                x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
                color=z_col, opacity=0.80, flatshading=True,
                name=z_name, hoverinfo="name", showscale=False,
            )
        )
    if geom["corridor"] is not None:
        mx, my, mz, mi, mj, mk = _mesh_rect_xy(geom["corridor"], z=0.01)
        fig.add_trace(
            go.Mesh3d(
                x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
                color="rgba(203, 213, 225, 0.95)", opacity=0.95, flatshading=True,
                name="중앙 복도 (비재배)", hoverinfo="name", showscale=False,
            )
        )

    # 2) 온실 외곽 와이어프레임 (투명 유리온실 볼륨)
    w, l = cfg.w_site, cfg.l_site
    gh_e = cfg.arch_eave_h_m
    gh_r = cfg.arch_eave_h_m + cfg.arch_roof_h_m
    wx: list[float | None] = []
    wy: list[float | None] = []
    wz: list[float | None] = []

    def _add_seg(p1: tuple[float, float, float], p2: tuple[float, float, float]) -> None:
        wx.extend([p1[0], p2[0], None])
        wy.extend([p1[1], p2[1], None])
        wz.extend([p1[2], p2[2], None])

    # 외곽 기둥 + 처마 테두리
    for cx, cy in ((0, 0), (w, 0), (w, l), (0, l)):
        _add_seg((cx, cy, 0.0), (cx, cy, gh_e))
    _add_seg((0, 0, gh_e), (w, 0, gh_e))
    _add_seg((w, 0, gh_e), (w, l, gh_e))
    _add_seg((w, l, gh_e), (0, l, gh_e))
    _add_seg((0, l, gh_e), (0, 0, gh_e))

    # 스팬별 거터 & 용마루 선 (시각적 과밀 방지 위해 최대 16연동 샘플링)
    n_spans = max(1, int(round(w / max(cfg.arch_span_m, 2.0))))
    span_stride = 1 if n_spans <= 14 else max(1, int(math.ceil(n_spans / 14.0)))
    for s_i in range(0, n_spans + 1, span_stride):
        gx_pos = min(w, s_i * (w / n_spans))
        _add_seg((gx_pos, 0, gh_e), (gx_pos, l, gh_e))
        if s_i < n_spans:
            rx_mid = min(w, (s_i + 0.5 * span_stride) * (w / n_spans))
            _add_seg((rx_mid, 0, gh_r), (rx_mid, l, gh_r))

    fig.add_trace(
        go.Scatter3d(
            x=wx, y=wy, z=wz, mode="lines",
            line=dict(color="rgba(14, 116, 144, 0.44)", width=1.9),
            name=f"유리온실 골조 (측고 {gh_e:.1f}m)", hoverinfo="name",
        )
    )

    # 3) 관리동 3D 솔리드 (딥 네이비 벽체 + 경사 지붕 명암 대비 Mesh3d)
    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    me = cfg.mgmt_eave_h_m
    mr = cfg.mgmt_ridge_h_m
    r0, r1 = geom["ridge_pts"]
    # 정점 0..3: 바닥, 4..7: 처마, 8..9: 용마루
    verts = [
        (mx0, my0, 0.0), (mx1, my0, 0.0), (mx1, my1, 0.0), (mx0, my1, 0.0),
        (mx0, my0, me), (mx1, my0, me), (mx1, my1, me), (mx0, my1, me),
        r0, r1,
    ]
    # 벽면 삼각형 (4벽 * 2) + 지붕 경사면 + 박공 삼각형
    if cfg.mgmt_side in ("east", "west"):
        # 용마루가 Y축 평행: r0=(mid_x, my0, mr), r1=(mid_x, my1, mr)
        faces = [
            (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
            (4, 5, 8), (6, 7, 9),  # 박공 삼각형
            (4, 8, 9), (4, 9, 7),  # 서측 경사지붕
            (5, 6, 9), (5, 9, 8),  # 동측 경사지붕
        ]
    else:
        # 용마루가 X축 평행: r0=(mx0, mid_y, mr), r1=(mx1, mid_y, mr)
        faces = [
            (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
            (4, 7, 8), (5, 6, 9),  # 박공 삼각형
            (4, 5, 9), (4, 9, 8),  # 남측 경사지붕
            (6, 7, 8), (6, 8, 9),  # 북측 경사지붕
        ]
    face_colors = [
        "#0f172a", "#0f172a", "#1e293b", "#1e293b",
        "#0f172a", "#0f172a", "#1e293b", "#1e293b",
        "#1e3a8a", "#1e3a8a",
        "#2563eb", "#2563eb",
        "#38bdf8", "#38bdf8",
    ]
    fig.add_trace(
        go.Mesh3d(
            x=[v[0] for v in verts],
            y=[v[1] for v in verts],
            z=[v[2] for v in verts],
            i=[f[0] for f in faces],
            j=[f[1] for f in faces],
            k=[f[2] for f in faces],
            facecolor=face_colors,
            opacity=0.94,
            flatshading=True,
            name=f"관리동 (처마 {me:.1f}m / 최고 {mr:.1f}m)",
            hoverinfo="name",
            showscale=False,
        )
    )

    # 4) 실시간 그림자 다각형 (고정 뷰 박스로 클리핑해 태양 이동 시 모델 크기 변화 방지)
    vis_full_poly = (
        _clip_visual_shadow_poly(instant_shadow["shadow_poly"], scene_bounds["clip_rect"])
        if instant_shadow["active"]
        else []
    )
    has_full_shadow = len(vis_full_poly) >= 3
    if has_full_shadow:
        sx_p, sy_p, sz_p, si_p, sj_p, sk_p = _mesh_polygon_xy(vis_full_poly, z=0.06)
    else:
        sx_p, sy_p, sz_p, si_p, sj_p, sk_p = [], [], [], [], [], []
    fig.add_trace(
        go.Mesh3d(
            x=sx_p, y=sy_p, z=sz_p, i=si_p, j=sj_p, k=sk_p,
            color="rgba(15, 23, 42, 0.56)", opacity=0.58, flatshading=True,
            name="관리동 전체 그림자", hoverinfo="name", showscale=False,
            visible=has_full_shadow, showlegend=has_full_shadow,
        )
    )
    for c_key, c_lbl, c_col in (
        ("clip_a", "재배구역 A 음영", "rgba(5, 150, 105, 0.82)"),
        ("clip_b", "재배구역 B 음영", "rgba(234, 88, 12, 0.82)"),
    ):
        c_poly = instant_shadow[c_key] if instant_shadow["active"] else []
        has_clip = len(c_poly) >= 3
        if has_clip:
            cx_p, cy_p, cz_p, ci_p, cj_p, ck_p = _mesh_polygon_xy(c_poly, z=0.12)
        else:
            cx_p, cy_p, cz_p, ci_p, cj_p, ck_p = [], [], [], [], [], []
        fig.add_trace(
            go.Mesh3d(
                x=cx_p, y=cy_p, z=cz_p, i=ci_p, j=cj_p, k=ck_p,
                color=c_col, opacity=0.80, flatshading=True,
                name=c_lbl, hoverinfo="name", showscale=False,
                visible=has_clip, showlegend=has_clip,
            )
        )

    # 5) 태양 궤적 아크 (캐시된 61포인트 일출~일몰 궤적 재사용) & 현재 태양 위치
    cx_site = w * 0.5
    cy_site = l * 0.5
    arc_r = _solar_arc_radius(cfg)
    eph = day_eph if isinstance(day_eph, dict) else compute_cached_day_ephemeris(
        target_date.isoformat(), cfg.lat, cfg.lon, cfg.tz_offset
    )
    arc_pts_raw = eph.get("arc_points")
    ax_pts, ay_pts, az_pts, arc_txt, arc_mins = [], [], [], [], []
    if arc_pts_raw:
        for m_v, el_c, az_v in arc_pts_raw:
            vx, vy, vz = solar_vector_local(el_c, az_v, cfg.axis_deg)
            ax_pts.append(cx_site + vx * arc_r)
            ay_pts.append(cy_site + vy * arc_r)
            az_pts.append(max(0.0, vz * arc_r))
            arc_txt.append(f"{minutes_to_hhmm(m_v)} · 고도 {el_c:.1f}° · 방위 {az_v:.1f}° (클릭/드래그로 이동)")
            arc_mins.append(round(float(m_v), 1))
    has_arc = len(ax_pts) >= 2
    fig.add_trace(
        go.Scatter3d(
            x=ax_pts, y=ay_pts, z=az_pts,
            mode="lines+markers",
            line=dict(color="#f59e0b", width=3.6),
            marker=dict(size=1.8, color="#fbbf24", opacity=0.55),
            customdata=arc_mins,
            text=arc_txt, hoverinfo="text",
            name=f"태양 궤적 ({target_date.isoformat()})",
            visible=has_arc, showlegend=has_arc,
        )
    )

    has_sun = elev_corr_deg > 0.0
    if has_sun:
        svx, svy, svz = solar_vector_local(elev_corr_deg, az_deg, cfg.axis_deg)
        sun_x = cx_site + svx * arc_r
        sun_y = cy_site + svy * arc_r
        sun_z = max(1.0, svz * arc_r)
        mcx = (mx0 + mx1) * 0.5
        mcy = (my0 + my1) * 0.5
        sun_pt_x, sun_pt_y, sun_pt_z = [sun_x], [sun_y], [sun_z]
        sun_pt_txt = [f"☀ {minutes_to_hhmm(selected_minute)} ({elev_corr_deg:.1f}°)"]
        ray_x, ray_y, ray_z = [sun_x, mcx], [sun_y, mcy], [sun_z, mr]
    else:
        sun_pt_x, sun_pt_y, sun_pt_z, sun_pt_txt = [], [], [], []
        ray_x, ray_y, ray_z = [], [], []

    fig.add_trace(
        go.Scatter3d(
            x=sun_pt_x, y=sun_pt_y, z=sun_pt_z,
            mode="markers+text",
            marker=dict(size=8.5, color="#f59e0b", line=dict(color="#b45309", width=2.0)),
            text=sun_pt_txt,
            textposition="top center",
            textfont=dict(size=11.5, color="#b45309"),
            name="현재 태양 위치 (드래그)",
            hoverinfo="text",
            visible=has_sun, showlegend=has_sun,
        )
    )
    # 태양 -> 관리동 지붕 중심 직달 광선 벡터
    fig.add_trace(
        go.Scatter3d(
            x=ray_x, y=ray_y, z=ray_z,
            mode="lines",
            line=dict(color="rgba(245, 158, 11, 0.55)", width=2.2, dash="dash"),
            name="태양 광선", hoverinfo="skip",
            visible=has_sun, showlegend=has_sun,
        )
    )

    # 6) 방위표 (N ↑)
    nx_u, ny_u = _north_unit_local(cfg.axis_deg)
    n_len = max(w, l) * 0.14
    n_ox = min(0.0, mx0) - max(w, l) * 0.08
    n_oy = max(l, my1) - n_len * 0.5
    fig.add_trace(
        go.Scatter3d(
            x=[n_ox, n_ox + nx_u * n_len],
            y=[n_oy, n_oy + ny_u * n_len],
            z=[0.2, 0.2],
            mode="lines+text",
            line=dict(color="#1e3a8a", width=4),
            text=["", "N ↑"],
            textposition="top center",
            textfont=dict(size=12, color="#1e3a8a"),
            name="진북 (N)", hoverinfo="skip",
        )
    )

    fig.update_layout(
        height=600,
        margin=dict(l=0, r=155, t=36, b=0),
        paper_bgcolor="#ffffff",
        uirevision=f"solar3d_{cfg.cache_key()}_{target_date.isoformat()}",
        title=dict(
            text=(
                f"3D 태양 궤적 및 관리동 음영 ({target_date.isoformat()} {minutes_to_hhmm(selected_minute)} · "
                f"보정고도 {elev_corr_deg:.1f}° · 방위각 {az_deg:.1f}°)"
            ),
            font=dict(size=14, color="#0f172a"),
            x=0.02,
        ),
        legend=dict(
            orientation="v", yanchor="top", y=0.98, xanchor="left", x=1.01,
            bgcolor="rgba(255,255,255,0.92)", bordercolor="#cbd5e1", borderwidth=1,
            font=dict(size=10.5),
            tracegroupgap=2,
        ),
        scene=dict(
            xaxis=dict(title="X (폭, m)", range=scene_bounds["x_range"], autorange=False),
            yaxis=dict(title="Y (길이, m)", range=scene_bounds["y_range"], autorange=False),
            zaxis=dict(title="Z (높이, m)", range=scene_bounds["z_range"], autorange=False),
            aspectmode="manual",
            aspectratio=scene_bounds["aspectratio"],
            bgcolor="#f8fafc",
            camera=dict(
                eye=dict(x=0.94, y=-1.00, z=0.66),
                center=dict(x=0.0, y=0.0, z=-0.05),
            ),
        ),
    )
    return fig


def build_solar_plan_figure(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    target_date: date,
    selected_minute: float,
    instant_shadow: dict[str, Any],
    elev_corr_deg: float,
    az_deg: float,
) -> go.Figure:
    """모드 2: 2D 평면 그림자 뷰 (1:1 축척, 재배구역 A·B 음영 침투 및 최대 도달 거리 표시)."""
    fig = go.Figure()

    def _add_rect_trace(rect: tuple[float, float, float, float], name: str, fill: str, line_col: str, width: float = 1.6) -> None:
        x0, y0, x1, y1 = rect
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, x1, x0, x0],
                y=[y0, y0, y1, y1, y0],
                mode="lines",
                fill="toself",
                fillcolor=fill,
                line=dict(color=line_col, width=width),
                name=name,
                hoverinfo="name",
            )
        )

    _add_rect_trace(geom["zone_a"], f"재배구역 A ({geom['area_a']:,.0f}㎡)", "rgba(220, 252, 231, 0.85)", "#15803d", 1.5)
    _add_rect_trace(geom["zone_b"], f"재배구역 B ({geom['area_b']:,.0f}㎡)", "rgba(209, 250, 229, 0.85)", "#047857", 1.5)
    if geom["corridor"] is not None:
        _add_rect_trace(geom["corridor"], f"중앙 복도 (폭 {cfg.corridor_w_m:.1f}m)", "rgba(226, 232, 240, 0.95)", "#64748b", 1.0)

    # 관리동 평면 + 용마루 점선
    _add_rect_trace(geom["mgmt_rect"], f"관리동 ({MGMT_SIDE_KR.get(cfg.mgmt_side, cfg.mgmt_side)})", "rgba(30, 58, 138, 0.85)", "#0f172a", 2.0)
    r0, r1 = geom["ridge_pts"]
    fig.add_trace(
        go.Scatter(
            x=[r0[0], r1[0]], y=[r0[1], r1[1]],
            mode="lines", line=dict(color="#93c5fd", width=1.6, dash="dash"),
            name="관리동 용마루", hoverinfo="skip", showlegend=False,
        )
    )

    # 실시간 전체 그림자 & 재배구역 A·B 침투 음영
    if instant_shadow["active"] and len(instant_shadow["shadow_poly"]) >= 3:
        sp = instant_shadow["shadow_poly"] + [instant_shadow["shadow_poly"][0]]
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in sp], y=[p[1] for p in sp],
                mode="lines", fill="toself",
                fillcolor="rgba(30, 41, 59, 0.32)",
                line=dict(color="#334155", width=1.5, dash="dot"),
                name="전체 그림자 윤곽",
            )
        )
        for c_key, c_name, c_fill, c_line in (
            ("clip_a", f"구역 A 음영 ({instant_shadow['area_a_m2']:,.1f}㎡)", "rgba(220, 38, 38, 0.48)", "#b91c1c"),
            ("clip_b", f"구역 B 음영 ({instant_shadow['area_b_m2']:,.1f}㎡)", "rgba(234, 88, 12, 0.48)", "#c2410c"),
        ):
            cp = instant_shadow[c_key]
            if len(cp) >= 3:
                cp_cl = cp + [cp[0]]
                fig.add_trace(
                    go.Scatter(
                        x=[p[0] for p in cp_cl], y=[p[1] for p in cp_cl],
                        mode="lines", fill="toself",
                        fillcolor=c_fill,
                        line=dict(color=c_line, width=2.0),
                        name=c_name,
                    )
                )

    # 태양 방위 화살표 + 진북 화살표 주석
    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    mcx, mcy = (mx0 + mx1) * 0.5, (my0 + my1) * 0.5
    pad = max(cfg.w_site, cfg.l_site) * 0.14
    if elev_corr_deg > 0.0:
        svx, svy, _ = solar_vector_local(elev_corr_deg, az_deg, cfg.axis_deg)
        norm_xy = math.hypot(svx, svy)
        if norm_xy > 1e-5:
            ux, uy = svx / norm_xy, svy / norm_xy
            fig.add_annotation(
                x=mcx + ux * pad * 0.25,
                y=mcy + uy * pad * 0.25,
                ax=mcx + ux * pad * 1.15,
                ay=mcy + uy * pad * 1.15,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2.5, arrowcolor="#d97706",
                text=f"☀ 태양 ({elev_corr_deg:.1f}°)",
                font=dict(size=11, color="#b45309"),
                bgcolor="rgba(255,251,235,0.92)", bordercolor="#f59e0b", borderwidth=1,
            )

    # 재배구역 A/B 중앙 텍스트 라벨
    for z_key, lbl in (("zone_a", "Zone A (하부 재배구역)"), ("zone_b", "Zone B (상부 재배구역)")):
        x0, y0, x1, y1 = geom[z_key]
        fig.add_annotation(
            x=(x0 + x1) * 0.5, y=(y0 + y1) * 0.5,
            text=f"<b>{lbl}</b>",
            showarrow=False, font=dict(size=12, color="#14532d"),
            bgcolor="rgba(255,255,255,0.72)", borderpad=4,
        )

    # 진북 방위표
    nx_u, ny_u = _north_unit_local(cfg.axis_deg)
    all_x0 = min(0.0, mx0)
    all_x1 = max(cfg.w_site, mx1)
    all_y0 = min(0.0, my0)
    all_y1 = max(cfg.l_site, my1)
    n_bx = all_x1 + pad * 0.35
    n_by = all_y1 - pad * 0.45
    fig.add_annotation(
        x=n_bx + nx_u * pad * 0.45,
        y=n_by + ny_u * pad * 0.45,
        ax=n_bx, ay=n_by,
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2.2, arrowcolor="#1e3a8a",
        text="<b>N</b>", font=dict(size=12, color="#1e3a8a"),
    )

    fig.update_layout(
        height=600,
        margin=dict(l=45, r=20, t=48, b=45),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        uirevision=f"solar2d_{cfg.cache_key()}_{target_date.isoformat()}",
        title=dict(
            text=(
                f"평면 그림자 배치도 ({target_date.isoformat()} {minutes_to_hhmm(selected_minute)} · "
                f"음영 면적 {instant_shadow['area_total_m2']:,.1f}㎡ · 음영률 {instant_shadow['ratio_total_pct']:.2f}% · "
                f"최대 도달 {instant_shadow['max_reach_m']:.1f}m)"
            ),
            font=dict(size=13.5, color="#0f172a"),
            x=0.02,
        ),
        xaxis=dict(title="X 방향 (m)", range=[all_x0 - pad * 0.6, all_x1 + pad * 0.9], gridcolor="#e2e8f0"),
        yaxis=dict(
            title="Y 방향 (m)",
            range=[all_y0 - pad * 0.6, all_y1 + pad * 0.6],
            scaleanchor="x",
            scaleratio=1,
            gridcolor="#e2e8f0",
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="left", x=0.0, font=dict(size=11)),
    )
    return fig


def build_solar_heatmap_figure(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    target_date: date,
    heatmap_data: dict[str, Any],
) -> go.Figure:
    """모드 3: 하루 누적 음영 히트맵 (0.5m 격자 · 중앙 복도 제외) 인터랙티브 Plotly 차트."""
    fig = go.Figure()
    z_max = max(float(heatmap_data["max_shadow_min"]), 60.0)

    fig.add_trace(
        go.Heatmap(
            x=heatmap_data["xs"],
            y=heatmap_data["ys"],
            z=heatmap_data["z_min"],
            zmin=0.0,
            zmax=z_max,
            colorscale=[
                [0.0, "#f0fdf4"],
                [0.001, "#fef9c3"],
                [0.25, "#fde047"],
                [0.50, "#fb923c"],
                [0.75, "#dc2626"],
                [1.0, "#4c1d95"],
            ],
            colorbar=dict(title="누적 음영<br>(분/일)", thickness=16),
            hovertemplate="X: %{x:.1f}m<br>Y: %{y:.1f}m<br>누적 음영: <b>%{z:.0f} 분/일</b><extra></extra>",
        )
    )

    # 재배동 외곽 & 중앙 복도 & 관리동 표시
    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    fig.add_shape(type="rect", x0=0, y0=0, x1=cfg.w_site, y1=cfg.l_site, line=dict(color="#0f172a", width=1.6))
    if geom["corridor"] is not None:
        cx0, cy0, cx1, cy1 = geom["corridor"]
        fig.add_shape(
            type="rect", x0=cx0, y0=cy0, x1=cx1, y1=cy1,
            fillcolor="rgba(226, 232, 240, 0.92)", line=dict(color="#64748b", width=1.0),
        )
        fig.add_annotation(
            x=(cx0 + cx1) * 0.5, y=(cy0 + cy1) * 0.5,
            text=f"중앙 복도 ({cfg.corridor_w_m:.1f}m · 분석 제외)",
            showarrow=False, font=dict(size=10.5, color="#334155"),
        )
    fig.add_shape(
        type="rect", x0=mx0, y0=my0, x1=mx1, y1=my1,
        fillcolor="rgba(30, 58, 138, 0.88)", line=dict(color="#0f172a", width=1.8),
    )
    fig.add_annotation(
        x=(mx0 + mx1) * 0.5, y=(my0 + my1) * 0.5,
        text=f"<b>관리동</b><br>({cfg.mgmt_eave_h_m:.1f}~{cfg.mgmt_ridge_h_m:.1f}m)",
        showarrow=False, font=dict(size=11, color="#ffffff"),
    )

    pad = max(cfg.w_site, cfg.l_site) * 0.06
    fig.update_layout(
        height=600,
        margin=dict(l=45, r=20, t=48, b=45),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        uirevision=f"solarhm_{cfg.cache_key()}_{target_date.isoformat()}",
        title=dict(
            text=(
                f"하루 누적 음영 히트맵 ({target_date.isoformat()} · {heatmap_data['grid_step_m']:.1f}m 격자 · "
                f"음영 영향 면적 {heatmap_data['affected_area_m2']:,.0f}㎡ · 최대 {heatmap_data['max_shadow_min']:.0f}분/일)"
            ),
            font=dict(size=13.5, color="#0f172a"),
            x=0.02,
        ),
        xaxis=dict(title="X 방향 (m)", range=[min(0.0, mx0) - pad, max(cfg.w_site, mx1) + pad]),
        yaxis=dict(
            title="Y 방향 (m)",
            range=[min(0.0, my0) - pad, max(cfg.l_site, my1) + pad],
            scaleanchor="x",
            scaleratio=1,
        ),
    )
    return fig


def build_hourly_shadow_chart(
    day_series: dict[str, Any],
    target_date: date,
    selected_minute: float,
) -> go.Figure:
    """시간별 음영 면적(㎡) 및 음영률(%) 그래프 (09–15시 핵심 광합성 구간 강조)."""
    rows = day_series.get("rows") or []
    fig = go.Figure()
    if not rows:
        fig.update_layout(height=340, title="표시할 주간 태양 고도 데이터가 없습니다.")
        return fig

    hrs = [r["hour_float"] for r in rows]
    lbls = [r["time_str"] for r in rows]
    tot_a = [r["area_total_m2"] for r in rows]
    a_a = [r["area_a_m2"] for r in rows]
    b_a = [r["area_b_m2"] for r in rows]
    tot_r = [r["ratio_total_pct"] for r in rows]

    # 09–15시 핵심 일조 시간대 음영 배경
    fig.add_vrect(
        x0=9.0, x1=15.0,
        fillcolor="rgba(219, 234, 254, 0.45)",
        line_width=0,
        annotation_text="핵심 일조 (09–15시)",
        annotation_position="top left",
        annotation_font=dict(size=10.5, color="#1e3a8a"),
    )

    fig.add_trace(
        go.Scatter(
            x=hrs, y=tot_a, mode="lines",
            name="전체 재배구역 음영 면적 (㎡)",
            line=dict(color="#1e3a8a", width=2.8),
            fill="tozeroy", fillcolor="rgba(30, 58, 138, 0.14)",
            customdata=list(zip(lbls, tot_r)),
            hovertemplate="시각 %{customdata[0]}<br>전체 음영: <b>%{y:,.1f} ㎡</b> (%{customdata[1]:.2f}%)<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hrs, y=a_a, mode="lines",
            name="재배구역 A (하부, ㎡)",
            line=dict(color="#dc2626", width=1.6, dash="dash"),
            hovertemplate="구역 A: %{y:,.1f} ㎡<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hrs, y=b_a, mode="lines",
            name="재배구역 B (상부, ㎡)",
            line=dict(color="#ea580c", width=1.6, dash="dot"),
            hovertemplate="구역 B: %{y:,.1f} ㎡<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hrs, y=tot_r, mode="lines",
            name="전체 음영률 (%)",
            yaxis="y2",
            line=dict(color="#0284c7", width=1.8),
            hovertemplate="음영률: <b>%{y:.2f}%</b><extra></extra>",
        )
    )

    sel_h = selected_minute / 60.0
    fig.add_vline(
        x=sel_h,
        line_color="#d97706",
        line_width=2.0,
        line_dash="solid",
        annotation_text=f"선택 시각 {minutes_to_hhmm(selected_minute)}",
        annotation_position="top right",
        annotation_font=dict(size=10.5, color="#b45309"),
    )

    fig.update_layout(
        height=355,
        margin=dict(l=52, r=52, t=42, b=42),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        uirevision=f"solarhr_{target_date.isoformat()}",
        title=dict(
            text=f"시간별 재배구역 음영 면적 및 음영률 ({target_date.isoformat()})",
            font=dict(size=13.5, color="#0f172a"),
            x=0.01,
        ),
        xaxis=dict(title="현지 시각 (시)", dtick=1, gridcolor="#e2e8f0"),
        yaxis=dict(title="음영 면적 (㎡)", rangemode="tozero", gridcolor="#e2e8f0"),
        yaxis2=dict(
            title="음영률 (%)",
            overlaying="y",
            side="right",
            rangemode="tozero",
            showgrid=False,
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0.0, font=dict(size=11)),
    )
    return fig


# ---------------------------------------------------------------------------
# 5. CSV 내보내기 (UTF-8 BOM)
# ---------------------------------------------------------------------------


def build_hourly_shadow_csv_bytes(
    cfg: SolarSiteConfig,
    target_date: date,
    day_series: dict[str, Any],
) -> bytes:
    """선택 날짜의 시간별 음영 분석 결과를 UTF-8 BOM CSV 바이트로 반환합니다."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "날짜",
            "시각",
            "기하고도(deg)",
            "보정고도(deg)",
            "방위각(deg)",
            "재배구역A_음영면적(m2)",
            "재배구역B_음영면적(m2)",
            "전체_음영면적(m2)",
            "재배구역A_음영률(%)",
            "재배구역B_음영률(%)",
            "전체_음영률(%)",
            "최대도달거리(m)",
        ]
    )
    dt_str = target_date.isoformat()
    for r in day_series.get("rows") or []:
        writer.writerow(
            [
                dt_str,
                r["time_str"],
                r["elev_geom_deg"],
                r["elev_corr_deg"],
                r["az_deg"],
                r["area_a_m2"],
                r["area_b_m2"],
                r["area_total_m2"],
                r["ratio_a_pct"],
                r["ratio_b_pct"],
                r["ratio_total_pct"],
                r["max_reach_m"],
            ]
        )
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def build_annual_ephemeris_csv_bytes(annual_data: dict[str, Any]) -> bytes:
    """연간 365일 일출·남중·일몰 및 음영 요약표를 UTF-8 BOM CSV 바이트로 반환합니다."""
    df: pd.DataFrame = annual_data["daily_df"]
    cols = [
        "날짜",
        "일출",
        "남중",
        "일몰",
        "가조시간 (h)",
        "남중 보정고도 (°)",
        "하루 평균 음영률 (%)",
        "09–15시 평균 음영률 (%)",
        "평균 음영 시간 (분/일)",
        "최대 음영 면적 (㎡)",
        "최대 도달 거리 (m)",
    ]
    csv_txt = df[cols].to_csv(index=False)
    return ("\ufeff" + csv_txt).encode("utf-8")


# ---------------------------------------------------------------------------
# 6. 인터랙티브 3D 태양 드래그 뷰어 + A4 3쪽 인쇄/PDF 대응 HTML 리포트 생성
# ---------------------------------------------------------------------------

_PYEONG_DIV = 3.305785


def _m2_to_pyeong(area_m2: float) -> float:
    return float(area_m2) / _PYEONG_DIV


def _fig_to_b64_png(fig: Any, dpi: int = 150) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _get_report_shadow_cmap() -> Any:
    """0분~45분~90분~135분~180분+ 공통 컬러바와 1:1 일치하는 민트→청록→딥블루→네이비 연속 컬러맵을 반환합니다."""
    cmap = LinearSegmentedColormap.from_list(
        "solar_shadow_180_teal_navy",
        [
            (0.00, "#f8fafc"),
            (0.03, "#ccfbf1"),
            (0.25, "#5eead4"),
            (0.50, "#0d9488"),
            (0.75, "#0369a1"),
            (1.00, "#0f172a"),
        ],
    )
    cmap.set_bad(color="#cbd5e1")
    return cmap


def _sky_bg_for_solar_moment(
    minute: float,
    sr_min: float,
    ss_min: float,
    elev_corr: float,
) -> str:
    """시각·태양 고도에 맞춰 새벽 연주황(#fff7ed) → 낮 연하늘(#f0f9ff) → 노을(#ffedd5) 배경색을 보간합니다."""
    span = max(float(ss_min) - float(sr_min), 60.0)
    frac = min(1.0, max(0.0, (float(minute) - float(sr_min)) / span))
    t_raw = min(1.0, max(0.0, (float(elev_corr) - 2.0) / 22.0))
    t = t_raw * t_raw * (3.0 - 2.0 * t_raw)

    day_rgb = (240, 249, 255)      # #f0f9ff
    edge_rgb = (255, 247, 237) if frac <= 0.5 else (255, 237, 213)  # #fff7ed / #ffedd5
    r = int(round((edge_rgb[0] + (day_rgb[0] - edge_rgb[0]) * t) / 2.0) * 2)
    g = int(round((edge_rgb[1] + (day_rgb[1] - edge_rgb[1]) * t) / 2.0) * 2)
    b = int(round((edge_rgb[2] + (day_rgb[2] - edge_rgb[2]) * t) / 2.0) * 2)
    return f"#{min(255, max(0, r)):02x}{min(255, max(0, g)):02x}{min(255, max(0, b)):02x}"


def _safe_json_for_script(obj: Any) -> str:
    raw = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return raw.replace("</", "<\\/")


@st.cache_data(show_spinner=False, max_entries=24)
def compute_cached_solar_3d_day_payload(
    cfg_key: tuple[Any, ...],
    cfg: SolarSiteConfig,
    target_date_iso: str,
    step_min: int = 5,
    height_px: int = 540,
) -> dict[str, Any]:
    """
    선택일의 일출~일몰 3D 태양·그림자 스냅샷(step_min 간격)과 기본 Plotly 3D Figure JSON을 캐싱 생성합니다.
    - 마우스로 태양을 직접 잡아 궤적을 따라 드래그하거나 궤적을 클릭해 60fps로 실시간 이동할 수 있습니다.
    """
    _ = cfg_key
    viewer_date = date.fromisoformat(target_date_iso)
    geom = compute_site_rectangles(cfg)
    eph = compute_cached_day_ephemeris(target_date_iso, cfg.lat, cfg.lon, cfg.tz_offset)

    sr = eph["sunrise_min"] if eph["sunrise_min"] is not None else 360.0
    ss = eph["sunset_min"] if eph["sunset_min"] is not None else 1080.0
    t0 = max(0, int(math.ceil(sr / float(step_min)) * step_min))
    t1 = min(1435, int(math.floor(ss / float(step_min)) * step_min))
    if t1 <= t0:
        t0, t1 = 360, 1080
    snap_mins = list(range(t0, t1 + 1, step_min))

    pos_all = compute_solar_positions(
        viewer_date, np.array(snap_mins, dtype=np.float64), cfg.lat, cfg.lon, cfg.tz_offset
    )
    w, l = cfg.w_site, cfg.l_site
    cx_site, cy_site = w * 0.5, l * 0.5
    arc_r = _solar_arc_radius(cfg)
    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    mcx, mcy = (mx0 + mx1) * 0.5, (my0 + my1) * 0.5
    mr = cfg.mgmt_ridge_h_m
    scene_bounds = _compute_solar_3d_scene_bounds(cfg, geom)
    vis_clip_rect = scene_bounds["clip_rect"]

    snapshots: list[dict[str, Any]] = []
    for idx, m_val in enumerate(snap_mins):
        el_c = float(pos_all["elev_corr"][idx])
        az_v = float(pos_all["az_deg"][idx])
        sh = compute_instant_shadow(cfg, geom, el_c, az_v)
        t_str = minutes_to_hhmm(float(m_val))

        def _pack_mesh(poly: list[tuple[float, float]], z_val: float, active_flag: bool) -> dict[str, Any]:
            if active_flag and len(poly) >= 3:
                px, py, pz, pi, pj, pk = _mesh_polygon_xy(poly, z=z_val)
                return {
                    "x": [round(v, 2) for v in px],
                    "y": [round(v, 2) for v in py],
                    "z": [round(v, 2) for v in pz],
                    "i": pi,
                    "j": pj,
                    "k": pk,
                    "visible": True,
                }
            return {"x": [], "y": [], "z": [], "i": [], "j": [], "k": [], "visible": False}

        has_sun = el_c > 0.0
        if has_sun:
            svx, svy, svz = solar_vector_local(el_c, az_v, cfg.axis_deg)
            sx = round(cx_site + svx * arc_r, 2)
            sy = round(cy_site + svy * arc_r, 2)
            sz = round(max(1.0, svz * arc_r), 2)
            sun_pt = {"x": [sx], "y": [sy], "z": [sz], "text": [f"☀ {t_str} ({el_c:.1f}°)"], "visible": True}
            sun_ray = {"x": [sx, round(mcx, 2)], "y": [sy, round(mcy, 2)], "z": [sz, round(mr, 2)], "visible": True}
        else:
            sx = sy = sz = 0.0
            sun_pt = {"x": [], "y": [], "z": [], "text": [], "visible": False}
            sun_ray = {"x": [], "y": [], "z": [], "visible": False}

        vis_shadow_full = _clip_visual_shadow_poly(sh["shadow_poly"], vis_clip_rect) if sh["active"] else []
        sky_bg = _sky_bg_for_solar_moment(float(m_val), float(sr), float(ss), el_c)
        snapshots.append(
            {
                "minute": int(m_val),
                "time_str": t_str,
                "elev_corr": round(el_c, 1),
                "az_deg": round(az_v, 1),
                "sun_xyz": [sx, sy, sz],
                "sky_bg": sky_bg,
                "area_total": round(float(sh["area_total_m2"]), 1),
                "ratio_total": round(float(sh["ratio_total_pct"]), 2),
                "area_a": round(float(sh["area_a_m2"]), 1),
                "ratio_a": round(float(sh["ratio_a_pct"]), 2),
                "area_b": round(float(sh["area_b_m2"]), 1),
                "ratio_b": round(float(sh["ratio_b_pct"]), 2),
                "max_reach": round(float(sh["max_reach_m"]), 1),
                "title": (
                    f"3D 태양 궤적 및 관리동 음영 ({target_date_iso} {t_str} · "
                    f"보정고도 {el_c:.1f}° · 방위각 {az_v:.1f}°)"
                ),
                "shadow_full": _pack_mesh(vis_shadow_full, 0.06, bool(sh["active"])),
                "shadow_a": _pack_mesh(sh["clip_a"], 0.12, bool(sh["active"])),
                "shadow_b": _pack_mesh(sh["clip_b"], 0.12, bool(sh["active"])),
                "sun_pt": sun_pt,
                "sun_ray": sun_ray,
            }
        )

    mid_idx = len(snapshots) // 2
    mid_m = float(snapshots[mid_idx]["minute"])
    mid_pos = compute_solar_positions(viewer_date, np.array([mid_m], dtype=np.float64), cfg.lat, cfg.lon, cfg.tz_offset)
    mid_el = float(mid_pos["elev_corr"][0])
    mid_az = float(mid_pos["az_deg"][0])
    mid_sh = compute_instant_shadow(cfg, geom, mid_el, mid_az)
    fig_3d = build_solar_3d_figure(cfg, geom, viewer_date, mid_m, mid_sh, mid_el, mid_az, day_eph=eph)
    fig_3d.update_layout(
        height=height_px,
        margin=dict(l=0, r=0, t=8, b=0),
        showlegend=False,
        title=None,
    )

    base_idx = 5 if geom["corridor"] is not None else 4
    trace_indices = {
        "shadow_full": base_idx,
        "shadow_a": base_idx + 1,
        "shadow_b": base_idx + 2,
        "solar_arc": base_idx + 3,
        "sun_pt": base_idx + 4,
        "sun_ray": base_idx + 5,
    }
    arc_tr = fig_3d.data[trace_indices["solar_arc"]]
    solar_arc_data = {
        "x": [round(float(v), 2) for v in (arc_tr.x or [])],
        "y": [round(float(v), 2) for v in (arc_tr.y or [])],
        "z": [round(float(v), 2) for v in (arc_tr.z or [])],
        "customdata": list(arc_tr.customdata) if arc_tr.customdata is not None else [],
        "text": list(arc_tr.text) if arc_tr.text is not None else [],
        "name": f"태양 궤적 ({target_date_iso})",
        "visible": bool(arc_tr.visible) if arc_tr.visible is not None else True,
    }
    return {
        "fig_json": fig_3d.to_json(),
        "snapshots": snapshots,
        "solar_arc": solar_arc_data,
        "trace_indices": trace_indices,
        "date_iso": target_date_iso,
        "sunrise_str": eph["sunrise_str"],
        "noon_str": eph["noon_str"],
        "sunset_str": eph["sunset_str"],
    }


def _find_nearest_snapshot_index(snapshots: list[dict[str, Any]], target_minute: float) -> int:
    if not snapshots:
        return 0
    return min(range(len(snapshots)), key=lambda i: abs(float(snapshots[i]["minute"]) - float(target_minute)))


def _build_solar_3d_legend_html(cfg: SolarSiteConfig, target_date_iso: str) -> str:
    """3D 뷰어 하단용 겹침 없는 HTML 범례 바를 생성합니다."""
    items = [
        ('<span class="lg-line" style="background:#0e7490;"></span>', f"유리온실 골조 (측고 {cfg.arch_eave_h_m:.1f}m)"),
        ('<span class="lg-box" style="background:#0f172a;"></span>', f"관리동 (처마 {cfg.mgmt_eave_h_m:.1f}m / 최고 {cfg.mgmt_ridge_h_m:.1f}m)"),
    ]
    if cfg.corridor_w_m > 0:
        items.append(('<span class="lg-box" style="background:#cbd5e1;border-color:#94a3b8;"></span>', f"중앙 복도 ({cfg.corridor_w_m:.1f}m)"))
    items.extend([
        ('<span class="lg-box" style="background:rgba(15,23,42,0.58);"></span>', "관리동 그림자"),
        ('<span class="lg-box" style="background:#059669;"></span>', "재배구역 A 음영"),
        ('<span class="lg-box" style="background:#ea580c;"></span>', "재배구역 B 음영"),
        ('<span class="lg-line" style="background:#f59e0b;height:3px;"></span>', f"태양 궤적 ({target_date_iso})", "solar-legend-arc-label"),
        ('<span class="lg-dot" style="background:#f59e0b;border-color:#b45309;"></span>', "현재 태양 (☀ 드래그 가능)"),
        ('<span class="lg-dash"></span>', "태양 광선"),
        ('<span class="lg-line" style="background:#0f172a;height:3px;"></span>', "진북 (N↑)"),
    ])
    parts: list[str] = []
    for entry in items:
        if len(entry) == 3:
            sw, lbl, span_id = entry
            parts.append(f'<span class="lg-item">{sw}<span id="{span_id}">{html.escape(lbl)}</span></span>')
        else:
            sw, lbl = entry
            parts.append(f'<span class="lg-item">{sw}{html.escape(lbl)}</span>')
    return f'<div class="solar-legend-bar">{"".join(parts)}</div>'


def _build_solar_3d_interactive_script_js(
    viewer_payload: dict[str, Any],
    init_idx: int,
    viewer_dom_id: str = "solar-3d-viewer",
    day_datasets: dict[str, Any] | None = None,
    init_day_key: str | None = None,
) -> str:
    """
    Plotly 3D 태양·음영 뷰어에서:
    1) 마우스로 태양(☀)을 몇 번이든 반복해서 직접 선택·드래그해 태양 궤적을 따라 실시간 이동
       (실시간 카메라 투영 기반 직접 히트 테스트 + pointer/mouse 캡처 차단으로 재선택 실패 원천 차단)
    2) 황금색 태양 궤적 아크의 임의 지점을 클릭·드래그하여 즉시 이동
    3) 직렬화된 단일 Plotly.restyle 큐로 WebGL 충돌/지연 없는 60fps 갱신
    4) '태양 드래그 모드' 토글 / 시각 슬라이더 / 자동 재생(▶) / 카메라 프리셋 / 4절기(춘분·하지·추분·동지) 실시간 전환 지원
    을 구현하는 공용 JavaScript 코드를 반환합니다.
    """
    fig_json_safe = _safe_json_for_script(viewer_payload["fig_json"])
    snaps_json_safe = _safe_json_for_script(viewer_payload["snapshots"])
    tidx_json_safe = _safe_json_for_script(viewer_payload["trace_indices"])
    datasets_json_safe = _safe_json_for_script(day_datasets) if day_datasets else "null"
    init_day_key_json = json.dumps(init_day_key or "", ensure_ascii=False)

    return f"""
    (function() {{
      var viewerEl = document.getElementById("{viewer_dom_id}");
      if (!viewerEl || typeof Plotly === "undefined") {{
        if (viewerEl) {{
          viewerEl.innerHTML = '<div style="padding:40px;text-align:center;color:#64748b;">오프라인 환경에서는 Plotly CDN을 불러올 수 없어 3D 인터랙티브 뷰어가 비활성화됩니다.</div>';
        }}
        return;
      }}

      var figSpec = {fig_json_safe};
      var dayDatasets = {datasets_json_safe};
      var curDayKey = {init_day_key_json};
      var snapshots = (dayDatasets && curDayKey && dayDatasets[curDayKey]) ? dayDatasets[curDayKey].snapshots : {snaps_json_safe};
      var tIdx = {tidx_json_safe};
      var curIdx = {int(init_idx)};
      if (curIdx < 0 || curIdx >= snapshots.length) curIdx = 0;

      function syncSpecToSnapshot(spec, s) {{
        if (!s || !spec || !spec.data) return;
        function applyMesh(idx, m) {{
          if (!spec.data[idx]) return;
          spec.data[idx].x = m.x; spec.data[idx].y = m.y; spec.data[idx].z = m.z;
          spec.data[idx].i = m.i; spec.data[idx].j = m.j; spec.data[idx].k = m.k;
          spec.data[idx].visible = m.visible;
          spec.data[idx].showlegend = false;
        }}
        applyMesh(tIdx.shadow_full, s.shadow_full);
        applyMesh(tIdx.shadow_a, s.shadow_a);
        applyMesh(tIdx.shadow_b, s.shadow_b);
        if (spec.data[tIdx.sun_pt]) {{
          spec.data[tIdx.sun_pt].x = s.sun_pt.x; spec.data[tIdx.sun_pt].y = s.sun_pt.y; spec.data[tIdx.sun_pt].z = s.sun_pt.z;
          spec.data[tIdx.sun_pt].text = s.sun_pt.text;
          spec.data[tIdx.sun_pt].visible = s.sun_pt.visible;
          spec.data[tIdx.sun_pt].showlegend = false;
        }}
        if (spec.data[tIdx.sun_ray]) {{
          spec.data[tIdx.sun_ray].x = s.sun_ray.x; spec.data[tIdx.sun_ray].y = s.sun_ray.y; spec.data[tIdx.sun_ray].z = s.sun_ray.z;
          spec.data[tIdx.sun_ray].visible = s.sun_ray.visible;
          spec.data[tIdx.sun_ray].showlegend = false;
        }}
        if (s.sky_bg && spec.layout) {{
          spec.layout.paper_bgcolor = s.sky_bg;
          if (spec.layout.scene) spec.layout.scene.bgcolor = s.sky_bg;
          viewerEl.style.backgroundColor = s.sky_bg;
        }}
      }}
      syncSpecToSnapshot(figSpec, snapshots[curIdx]);

      var rangeEl = document.getElementById("solar-time-range");
      var lblTime = document.getElementById("lbl-cur-time");
      var titleEl = document.getElementById("solar-viewer-title");
      var mSun = document.getElementById("m-sun");
      var mTot = document.getElementById("m-tot");
      var mAb = document.getElementById("m-ab");
      var mReach = document.getElementById("m-reach");
      var dragModeBtn = document.getElementById("btn-sun-drag-mode");
      var playBtn = document.getElementById("btn-sun-play");
      var dragBadge = document.getElementById("sun-drag-badge");

      var sunDragModeLocked = false;
      var hoveredSolarTarget = false;
      var hoveredCurveNum = -1;
      var nearSolarTarget = false;
      var isDraggingSun = false;
      var activePointerId = null;
      var dragProjectedPts = null;
      var pendingIdx = null;
      var rafScheduled = false;
      var isUpdatingPlot = false;
      var playTimer = null;
      var lastSkyBg = (snapshots[curIdx] && snapshots[curIdx].sky_bg) ? snapshots[curIdx].sky_bg : "#f0f9ff";

      function updateHud(s) {{
        if (!s) return;
        if (rangeEl) rangeEl.value = String(curIdx);
        if (lblTime) lblTime.textContent = s.time_str;
        if (titleEl) titleEl.textContent = s.title;
        if (mSun) mSun.textContent = s.elev_corr.toFixed(1) + "° / " + s.az_deg.toFixed(1) + "°";
        if (mTot) mTot.textContent = s.area_total.toLocaleString("ko-KR", {{minimumFractionDigits:1, maximumFractionDigits:1}}) + " ㎡ (" + s.ratio_total.toFixed(2) + "%)";
        if (mAb) mAb.textContent = s.area_a.toLocaleString("ko-KR", {{minimumFractionDigits:1, maximumFractionDigits:1}}) + " / " + s.area_b.toLocaleString("ko-KR", {{minimumFractionDigits:1, maximumFractionDigits:1}}) + " ㎡";
        if (mReach) mReach.textContent = s.max_reach.toFixed(1) + " m";
      }}

      var pendingDayKey = null;
      var plotReady = false;

      function applyDaySwitch(dayKey) {{
        if (!dayDatasets || !dayDatasets[dayKey]) return;
        if (!plotReady || isUpdatingPlot) {{
          pendingDayKey = dayKey;
          return;
        }}
        if (playTimer) {{
          clearInterval(playTimer);
          playTimer = null;
          if (playBtn) playBtn.textContent = "▶ 재생";
        }}
        if (isDraggingSun) {{
          endSunDrag();
        }}

        var prevMin = (snapshots[curIdx] && typeof snapshots[curIdx].minute === "number")
          ? snapshots[curIdx].minute
          : 600;
        var ds = dayDatasets[dayKey];
        var nextSnaps = ds.snapshots || [];
        if (!nextSnaps.length) return;

        var bestI = 0;
        var bestD = Infinity;
        for (var i = 0; i < nextSnaps.length; i++) {{
          var d = Math.abs(nextSnaps[i].minute - prevMin);
          if (d < bestD) {{ bestD = d; bestI = i; }}
        }}

        curDayKey = dayKey;
        snapshots = nextSnaps;
        curIdx = bestI;
        pendingIdx = null;
        var s = snapshots[curIdx];

        if (rangeEl) {{
          rangeEl.max = String(Math.max(0, snapshots.length - 1));
          rangeEl.value = String(curIdx);
        }}
        var dateLblEl = document.getElementById("viewer-date-label");
        if (dateLblEl) dateLblEl.textContent = ds.date_iso + " (" + ds.label + ")";
        var dateChipEl = document.getElementById("viewer-date-chip");
        if (dateChipEl) dateChipEl.textContent = ds.date_iso.replace(/-/g, " / ");
        var ephLblEl = document.getElementById("viewer-eph-label");
        if (ephLblEl) ephLblEl.textContent = "일출 " + ds.sunrise_str + " / 남중 " + ds.noon_str + " / 일몰 " + ds.sunset_str;
        var legendArcEl = document.getElementById("solar-legend-arc-label");
        if (legendArcEl) legendArcEl.textContent = "태양 궤적 (" + ds.date_iso + ")";

        var sBtns = document.querySelectorAll(".season-preset-btn");
        for (var b = 0; b < sBtns.length; b++) {{
          var isAct = sBtns[b].getAttribute("data-day-key") === dayKey;
          sBtns[b].classList.toggle("is-active", isAct);
          sBtns[b].setAttribute("aria-pressed", isAct ? "true" : "false");
        }}

        updateHud(s);
        isUpdatingPlot = true;

        var arc = ds.solar_arc || {{ x: [], y: [], z: [], customdata: [], text: [], name: "태양 궤적", visible: false }};
        var pArc = Plotly.restyle(viewerEl, {{
          x: [arc.x],
          y: [arc.y],
          z: [arc.z],
          customdata: [arc.customdata],
          text: [arc.text],
          name: [arc.name],
          visible: [arc.visible]
        }}, [tIdx.solar_arc]);

        Promise.resolve(pArc).then(function() {{
          return Plotly.restyle(viewerEl, {{
            x: [s.shadow_full.x, s.shadow_a.x, s.shadow_b.x],
            y: [s.shadow_full.y, s.shadow_a.y, s.shadow_b.y],
            z: [s.shadow_full.z, s.shadow_a.z, s.shadow_b.z],
            i: [s.shadow_full.i, s.shadow_a.i, s.shadow_b.i],
            j: [s.shadow_full.j, s.shadow_a.j, s.shadow_b.j],
            k: [s.shadow_full.k, s.shadow_a.k, s.shadow_b.k],
            visible: [s.shadow_full.visible, s.shadow_a.visible, s.shadow_b.visible]
          }}, [tIdx.shadow_full, tIdx.shadow_a, tIdx.shadow_b]);
        }}).then(function() {{
          return Plotly.restyle(viewerEl, {{
            x: [s.sun_pt.x, s.sun_ray.x],
            y: [s.sun_pt.y, s.sun_ray.y],
            z: [s.sun_pt.z, s.sun_ray.z],
            text: [s.sun_pt.text, []],
            visible: [s.sun_pt.visible, s.sun_ray.visible]
          }}, [tIdx.sun_pt, tIdx.sun_ray]);
        }}).then(function() {{
          if (s.sky_bg && s.sky_bg !== lastSkyBg) {{
            lastSkyBg = s.sky_bg;
            viewerEl.style.backgroundColor = s.sky_bg;
            return Plotly.relayout(viewerEl, {{
              "scene.bgcolor": s.sky_bg,
              "paper_bgcolor": s.sky_bg
            }});
          }}
        }}).then(function() {{
          isUpdatingPlot = false;
          if (pendingDayKey !== null && pendingDayKey !== curDayKey) {{
            var nextDay = pendingDayKey;
            pendingDayKey = null;
            applyDaySwitch(nextDay);
          }} else if (pendingIdx !== null && pendingIdx !== curIdx && !rafScheduled) {{
            rafScheduled = true;
            requestAnimationFrame(flushSnapshot);
          }}
        }}, function() {{
          isUpdatingPlot = false;
        }});
      }}

      function flushSnapshot() {{
        rafScheduled = false;
        if (isUpdatingPlot) return;
        if (pendingDayKey !== null && pendingDayKey !== curDayKey) {{
          var nextDay = pendingDayKey;
          pendingDayKey = null;
          applyDaySwitch(nextDay);
          return;
        }}
        if (pendingIdx === null) return;
        var idx = pendingIdx;
        pendingIdx = null;
        if (idx === curIdx || idx < 0 || idx >= snapshots.length) return;
        curIdx = idx;
        var s = snapshots[curIdx];
        updateHud(s);
        isUpdatingPlot = true;

        var p1 = Plotly.restyle(viewerEl, {{
          x: [s.shadow_full.x, s.shadow_a.x, s.shadow_b.x],
          y: [s.shadow_full.y, s.shadow_a.y, s.shadow_b.y],
          z: [s.shadow_full.z, s.shadow_a.z, s.shadow_b.z],
          i: [s.shadow_full.i, s.shadow_a.i, s.shadow_b.i],
          j: [s.shadow_full.j, s.shadow_a.j, s.shadow_b.j],
          k: [s.shadow_full.k, s.shadow_a.k, s.shadow_b.k],
          visible: [s.shadow_full.visible, s.shadow_a.visible, s.shadow_b.visible]
        }}, [tIdx.shadow_full, tIdx.shadow_a, tIdx.shadow_b]);

        Promise.resolve(p1).then(function() {{
          return Plotly.restyle(viewerEl, {{
            x: [s.sun_pt.x, s.sun_ray.x],
            y: [s.sun_pt.y, s.sun_ray.y],
            z: [s.sun_pt.z, s.sun_ray.z],
            text: [s.sun_pt.text, []],
            visible: [s.sun_pt.visible, s.sun_ray.visible]
          }}, [tIdx.sun_pt, tIdx.sun_ray]);
        }}).then(function() {{
          if (s.sky_bg && s.sky_bg !== lastSkyBg) {{
            lastSkyBg = s.sky_bg;
            viewerEl.style.backgroundColor = s.sky_bg;
            return Plotly.relayout(viewerEl, {{
              "scene.bgcolor": s.sky_bg,
              "paper_bgcolor": s.sky_bg
            }});
          }}
        }}).then(function() {{
          isUpdatingPlot = false;
          if (pendingDayKey !== null && pendingDayKey !== curDayKey) {{
            var nextDay2 = pendingDayKey;
            pendingDayKey = null;
            applyDaySwitch(nextDay2);
          }} else if (pendingIdx !== null && pendingIdx !== curIdx && !rafScheduled) {{
            rafScheduled = true;
            requestAnimationFrame(flushSnapshot);
          }}
        }}, function() {{
          isUpdatingPlot = false;
        }});
      }}

      function requestSnapshot(idx) {{
        idx = Math.max(0, Math.min(snapshots.length - 1, idx));
        if (idx === curIdx && pendingIdx === null) return;
        pendingIdx = idx;
        if (!rafScheduled && !isUpdatingPlot) {{
          rafScheduled = true;
          requestAnimationFrame(flushSnapshot);
        }}
      }}

      function getLiveSceneCamera(sc) {{
        if (sc && sc._scene && typeof sc._scene.getCamera === "function") {{
          try {{
            var liveC = sc._scene.getCamera();
            if (liveC && liveC.eye) return liveC;
          }} catch (_e) {{}}
        }}
        if (sc && sc.camera && sc.camera.eye) return sc.camera;
        return {{ eye: {{x:0.94, y:-1.00, z:0.66}}, center: {{x:0, y:0, z:-0.05}}, up: {{x:0, y:0, z:1}} }};
      }}

      function projectAllSunPointsToScreen() {{
        var fl = viewerEl._fullLayout;
        var sc = fl && fl.scene ? fl.scene : null;
        var cam = getLiveSceneCamera(sc);
        var eye = cam.eye || {{x:0.94, y:-1.00, z:0.66}};
        var ctr = cam.center || {{x:0, y:0, z:-0.05}};
        var up = cam.up || {{x:0, y:0, z:1}};

        var xr = (sc && sc.xaxis && sc.xaxis.range) ? sc.xaxis.range : [-100, 300];
        var yr = (sc && sc.yaxis && sc.yaxis.range) ? sc.yaxis.range : [-100, 300];
        var zr = (sc && sc.zaxis && sc.zaxis.range) ? sc.zaxis.range : [0, 200];
        var ar = (sc && sc.aspectratio) ? sc.aspectratio : {{x:1, y:1, z:1}};
        var ax = Number(ar.x) || 1.0;
        var ay = Number(ar.y) || 1.0;
        var az = Number(ar.z) || 1.0;
        var dxR = (xr[1] - xr[0]) || 1.0;
        var dyR = (yr[1] - yr[0]) || 1.0;
        var dzR = (zr[1] - zr[0]) || 1.0;

        function sub(a, b) {{ return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }}
        function dot(a, b) {{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }}
        function cross(a, b) {{ return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }}
        function norm(a) {{
          var l = Math.hypot(a[0], a[1], a[2]) || 1.0;
          return [a[0]/l, a[1]/l, a[2]/l];
        }}

        var eyeV = [Number(eye.x) || 0, Number(eye.y) || 0, Number(eye.z) || 0];
        var ctrV = [Number(ctr.x) || 0, Number(ctr.y) || 0, Number(ctr.z) || 0];
        var upV = [Number(up.x) || 0, Number(up.y) || 0, Number(up.z) || 1];
        var fwd = norm(sub(ctrV, eyeV));
        var right = norm(cross(fwd, upV));
        if (Math.hypot(right[0], right[1], right[2]) < 1e-4) right = [1, 0, 0];
        var camUp = norm(cross(right, fwd));

        var canvasEl = viewerEl.querySelector("canvas") || viewerEl;
        var rect = canvasEl.getBoundingClientRect();
        var aspect = rect.width / Math.max(1.0, rect.height);
        var tanHalf = Math.tan(Math.PI / 8.0); // Plotly gl3d default 45deg vertical FOV

        var pts = [];
        for (var i = 0; i < snapshots.length; i++) {{
          var xyz = snapshots[i].sun_xyz;
          var p = [
            ((xyz[0] - xr[0]) / dxR - 0.5) * ax,
            ((xyz[1] - yr[0]) / dyR - 0.5) * ay,
            ((xyz[2] - zr[0]) / dzR - 0.5) * az
          ];
          var rel = sub(p, eyeV);
          var zCam = Math.max(0.08, dot(rel, fwd));
          var ndcX = dot(rel, right) / (zCam * tanHalf * aspect);
          var ndcY = dot(rel, camUp) / (zCam * tanHalf);
          pts.push([
            rect.left + (ndcX * 0.5 + 0.5) * rect.width,
            rect.top + (0.5 - ndcY * 0.5) * rect.height
          ]);
        }}
        return pts;
      }}

      function hitTestSunOrArc(clientX, clientY) {{
        var pts = projectAllSunPointsToScreen();
        if (!pts.length) return {{ hit: false, hitSun: false, nearestIdx: curIdx, pts: pts }};
        var sunPt = pts[curIdx] || pts[0];
        var dSun = Math.hypot(clientX - sunPt[0], clientY - sunPt[1]);
        var bestI = curIdx;
        var bestD = Infinity;
        for (var i = 0; i < pts.length; i++) {{
          var d = Math.hypot(clientX - pts[i][0], clientY - pts[i][1]);
          if (d < bestD) {{
            bestD = d;
            bestI = i;
          }}
        }}
        var hitSun = (dSun <= 38) || (hoveredSolarTarget && hoveredCurveNum === tIdx.sun_pt);
        var hitArc = (bestD <= 16) || (hoveredSolarTarget && hoveredCurveNum === tIdx.solar_arc);
        return {{
          hit: hitSun || hitArc,
          hitSun: hitSun,
          hitArc: hitArc,
          nearestIdx: bestI,
          pts: pts
        }};
      }}

      function setBadge(text, active) {{
        if (!dragBadge) return;
        dragBadge.textContent = text;
        dragBadge.style.background = active ? "#fef3c7" : "#f1f5f9";
        dragBadge.style.color = active ? "#92400e" : "#475569";
        dragBadge.style.borderColor = active ? "#f59e0b" : "#cbd5e1";
      }}

      function updateCursor() {{
        var cVal = "";
        if (isDraggingSun) {{
          cVal = "grabbing";
        }} else if (sunDragModeLocked || hoveredSolarTarget || nearSolarTarget) {{
          cVal = "grab";
        }}
        viewerEl.style.cursor = cVal;
        var canvasEl = viewerEl.querySelector("canvas");
        if (canvasEl) canvasEl.style.cursor = cVal;
      }}

      function beginSunDrag(clientX, clientY, pointerId) {{
        var ht = hitTestSunOrArc(clientX, clientY);
        if (!(sunDragModeLocked || ht.hit)) return false;

        if (playTimer) {{
          clearInterval(playTimer);
          playTimer = null;
          if (playBtn) playBtn.textContent = "▶ 재생";
        }}

        isDraggingSun = true;
        activePointerId = pointerId !== undefined ? pointerId : null;
        if (activePointerId !== null && typeof viewerEl.setPointerCapture === "function") {{
          try {{ viewerEl.setPointerCapture(activePointerId); }} catch (_e) {{}}
        }}

        var rawPts = ht.pts;
        if (!sunDragModeLocked && !ht.hitSun && ht.hitArc) {{
          // 궤적 위의 다른 지점을 직접 클릭·드래그한 경우 즉시 해당 시각으로 점프 후 드래그
          requestSnapshot(ht.nearestIdx);
          dragProjectedPts = rawPts;
        }} else {{
          // 현재 태양을 잡았거나 드래그 고정 모드인 경우 시작 오프셋을 보정해 점프 없이 부드럽게 이동
          var anchorPt = rawPts[curIdx] || [clientX, clientY];
          var offX = clientX - anchorPt[0];
          var offY = clientY - anchorPt[1];
          dragProjectedPts = [];
          for (var i = 0; i < rawPts.length; i++) {{
            dragProjectedPts.push([rawPts[i][0] + offX, rawPts[i][1] + offY]);
          }}
        }}
        updateCursor();
        setBadge("☀ 태양 이동 중 — 궤적을 따라 마우스를 움직이세요", true);
        return true;
      }}

      function moveSunDrag(clientX, clientY) {{
        if (!isDraggingSun || !dragProjectedPts || !dragProjectedPts.length) return;
        var bestI = curIdx;
        var bestD2 = Infinity;
        for (var i = 0; i < dragProjectedPts.length; i++) {{
          var dx = clientX - dragProjectedPts[i][0];
          var dy = clientY - dragProjectedPts[i][1];
          var d2 = dx * dx + dy * dy;
          if (d2 < bestD2) {{
            bestD2 = d2;
            bestI = i;
          }}
        }}
        requestSnapshot(bestI);
      }}

      function endSunDrag() {{
        if (!isDraggingSun) return;
        if (activePointerId !== null && typeof viewerEl.releasePointerCapture === "function") {{
          try {{ viewerEl.releasePointerCapture(activePointerId); }} catch (_e) {{}}
        }}
        isDraggingSun = false;
        activePointerId = null;
        dragProjectedPts = null;
        hoveredSolarTarget = false;
        hoveredCurveNum = -1;
        updateCursor();
        if (sunDragModeLocked) {{
          setBadge("☀ 태양 궤적 드래그 고정 모드 — 화면을 드래그해 태양 이동", true);
        }} else {{
          setBadge("태양(☀)을 잡아 궤적을 따라 드래그하거나 궤적을 클릭하세요", false);
        }}
      }}

      Plotly.newPlot(viewerEl, figSpec.data, figSpec.layout, {{
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["toImage", "sendDataToCloud"]
      }}).then(function() {{
        plotReady = true;
        updateHud(snapshots[curIdx]);
        if (pendingDayKey !== null && pendingDayKey !== curDayKey) {{
          var initQueuedDay = pendingDayKey;
          pendingDayKey = null;
          applyDaySwitch(initQueuedDay);
        }}

        viewerEl.on("plotly_hover", function(ev) {{
          if (!ev || !ev.points || !ev.points.length) return;
          var cn = ev.points[0].curveNumber;
          if (cn === tIdx.sun_pt || cn === tIdx.solar_arc) {{
            hoveredSolarTarget = true;
            hoveredCurveNum = cn;
            updateCursor();
            if (!isDraggingSun) {{
              setBadge("☀ 태양/궤적 선택됨 — 누른 채 드래그 또는 클릭하여 이동", true);
            }}
          }}
        }});

        viewerEl.on("plotly_unhover", function() {{
          hoveredSolarTarget = false;
          hoveredCurveNum = -1;
          if (!isDraggingSun) {{
            updateCursor();
          }}
        }});

        viewerEl.on("plotly_click", function(ev) {{
          if (isDraggingSun) return;
          if (!ev || !ev.points || !ev.points.length) return;
          var pt = ev.points[0];
          if (pt.curveNumber === tIdx.solar_arc && pt.customdata !== undefined) {{
            var targetMin = Number(pt.customdata);
            var bestI = 0, bestD = 1e9;
            for (var i = 0; i < snapshots.length; i++) {{
              var d = Math.abs(snapshots[i].minute - targetMin);
              if (d < bestD) {{ bestD = d; bestI = i; }}
            }}
            requestSnapshot(bestI);
          }}
        }});

        // 1) pointerdown 캡처: 모드바 버튼 클릭은 통과시키고, 태양/궤적 위에서만 카메라 대신 태양 드래그 개시
        viewerEl.addEventListener("pointerdown", function(e) {{
          if (e.button !== 0) return;
          if (e.target && e.target.closest && e.target.closest(".modebar")) return;
          if (beginSunDrag(e.clientX, e.clientY, e.pointerId)) {{
            e.stopImmediatePropagation();
            e.preventDefault();
          }}
        }}, true);

        // 2) mousedown 캡처: Plotly WebGL(mouse-change)이 mousedown으로 카메라 회전을 훔치지 못하게 동시 차단
        viewerEl.addEventListener("mousedown", function(e) {{
          if (e.button !== 0) return;
          if (e.target && e.target.closest && e.target.closest(".modebar")) return;
          if (isDraggingSun || beginSunDrag(e.clientX, e.clientY, null)) {{
            e.stopImmediatePropagation();
            e.preventDefault();
          }}
        }}, true);

        // 3) 드래그 중에는 viewerEl 내부 mousemove도 차단해 카메라가 절대 회전하지 않게 보장
        viewerEl.addEventListener("mousemove", function(e) {{
          if (isDraggingSun) {{
            e.stopImmediatePropagation();
            e.preventDefault();
            moveSunDrag(e.clientX, e.clientY);
          }}
        }}, true);

        window.addEventListener("pointermove", function(e) {{
          if (isDraggingSun) {{
            moveSunDrag(e.clientX, e.clientY);
            return;
          }}
          var rect = viewerEl.getBoundingClientRect();
          if (e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom) {{
            var ht = hitTestSunOrArc(e.clientX, e.clientY);
            if (ht.hit !== nearSolarTarget) {{
              nearSolarTarget = ht.hit;
              updateCursor();
              if (!sunDragModeLocked) {{
                if (nearSolarTarget) {{
                  setBadge("☀ 태양/궤적 선택 가능 — 누른 채 드래그하여 이동", true);
                }} else if (!hoveredSolarTarget) {{
                  setBadge("태양(☀)을 잡아 궤적을 따라 드래그하거나 궤적을 클릭하세요", false);
                }}
              }}
            }}
          }} else if (nearSolarTarget) {{
            nearSolarTarget = false;
            updateCursor();
          }}
        }});

        window.addEventListener("pointerup", endSunDrag);
        window.addEventListener("pointercancel", endSunDrag);
        window.addEventListener("mouseup", endSunDrag);
        window.addEventListener("blur", endSunDrag);
      }});

      window.setSolarCam = function(x, y, z, cz) {{
        var centerZ = (typeof cz === "number" && isFinite(cz)) ? cz : -0.05;
        Plotly.relayout(viewerEl, {{
          "scene.camera": {{
            eye: {{ x: x, y: y, z: z }},
            center: {{ x: 0, y: 0, z: centerZ }}
          }}
        }});
      }};

      if (dragModeBtn) {{
        dragModeBtn.addEventListener("click", function() {{
          sunDragModeLocked = !sunDragModeLocked;
          if (sunDragModeLocked) {{
            dragModeBtn.textContent = "☀ 태양 드래그 ON (클릭해 카메라 회전 복귀)";
            dragModeBtn.style.background = "#f59e0b";
            dragModeBtn.style.color = "#ffffff";
            dragModeBtn.style.borderColor = "#d97706";
            setBadge("☀ 태양 궤적 드래그 고정 모드 — 화면을 드래그해 태양 이동", true);
          }} else {{
            dragModeBtn.textContent = "☀ 태양 궤적 드래그 모드";
            dragModeBtn.style.background = "#fffbeb";
            dragModeBtn.style.color = "#b45309";
            dragModeBtn.style.borderColor = "#f59e0b";
            setBadge("태양(☀)을 잡아 궤적을 따라 드래그하거나 궤적을 클릭하세요", false);
          }}
          updateCursor();
        }});
      }}

      if (playBtn) {{
        playBtn.addEventListener("click", function() {{
          if (playTimer) {{
            clearInterval(playTimer);
            playTimer = null;
            playBtn.textContent = "▶ 재생";
            return;
          }}
          playBtn.textContent = "⏸ 정지";
          playTimer = setInterval(function() {{
            var nextI = (curIdx + 1) % snapshots.length;
            requestSnapshot(nextI);
          }}, 110);
        }});
      }}

      window.selectSolarDay = function(dayKey) {{
        if (!dayDatasets || !dayDatasets[dayKey] || dayKey === curDayKey) return;
        applyDaySwitch(dayKey);
      }};

      if (dayDatasets) {{
        var seasonBtns = document.querySelectorAll(".season-preset-btn");
        for (var sb = 0; sb < seasonBtns.length; sb++) {{
          seasonBtns[sb].addEventListener("click", function() {{
            var dk = this.getAttribute("data-day-key");
            if (dk) window.selectSolarDay(dk);
          }});
        }}
      }}

      if (rangeEl) {{
        rangeEl.addEventListener("input", function() {{
          if (playTimer) {{
            clearInterval(playTimer);
            playTimer = null;
            if (playBtn) playBtn.textContent = "▶ 재생";
          }}
          requestSnapshot(parseInt(rangeEl.value, 10) || 0);
        }});
      }}
    }})();
    """


def build_embedded_solar_3d_html(
    cfg: SolarSiteConfig,
    target_date: date,
    selected_minute: float,
    height_px: int = 560,
) -> str:
    """
    Streamlit Tab 3 전용 인터랙티브 3D 태양·음영 뷰어 HTML을 생성합니다.
    - 마우스로 태양(☀)을 몇 번이든 직접 선택·드래그하거나 태양 궤적을 클릭해 실시간 이동 가능
    - 일출~일몰 5분 간격 스냅샷을 캐시 재사용하며 겹침 없는 HTML 범례 바 제공
    """
    payload = compute_cached_solar_3d_day_payload(
        cfg.cache_key(), cfg, target_date.isoformat(), step_min=5, height_px=height_px
    )
    init_idx = _find_nearest_snapshot_index(payload["snapshots"], selected_minute)
    init_snap = payload["snapshots"][init_idx]
    max_idx = max(0, len(payload["snapshots"]) - 1)
    viewer_js = _build_solar_3d_interactive_script_js(payload, init_idx, viewer_dom_id="solar-3d-viewer")
    legend_html = _build_solar_3d_legend_html(cfg, target_date.isoformat())

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; background: #ffffff;
      font-family: "Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", sans-serif;
      color: #0f172a; overflow: hidden;
    }}
    .wrap {{
      border: 1px solid #dbe4f0; border-radius: 10px; background: #ffffff;
      padding: 8px 10px 8px 10px;
    }}
    .top-bar {{
      display: flex; justify-content: space-between; align-items: center;
      gap: 8px; flex-wrap: wrap; margin-bottom: 6px;
    }}
    .drag-badge {{
      font-size: 11.2px; font-weight: 700; color: #475569;
      background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px;
      padding: 4px 9px; transition: all 0.15s ease;
    }}
    .btn-group {{ display: flex; gap: 5px; flex-wrap: wrap; align-items: center; }}
    .ctrl-btn {{
      padding: 4px 9px; border: 1px solid #cbd5e1; border-radius: 5px;
      background: #f8fafc; color: #1e3a8a; font-size: 11px; font-weight: 700;
      cursor: pointer;
    }}
    .ctrl-btn:hover {{ background: #eff6ff; border-color: #93c5fd; }}
    .ctrl-btn.sun-btn {{
      background: #fffbeb; color: #b45309; border-color: #f59e0b;
    }}
    .ctrl-btn.sun-btn:hover {{ background: #fef3c7; }}
    .hud-bar {{
      display: flex; align-items: center; justify-content: space-between;
      gap: 12px; flex-wrap: wrap;
      background: #f8fbff; border: 1px solid #dbeafe; border-radius: 7px;
      padding: 6px 10px; margin-bottom: 5px;
    }}
    .slider-box {{
      flex: 1 1 260px; display: flex; align-items: center; gap: 8px;
    }}
    .slider-box label {{
      font-size: 11.5px; font-weight: 800; color: #1e3a8a; white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }}
    .slider-box input[type="range"] {{
      flex: 1; accent-color: #f59e0b; cursor: pointer;
    }}
    .hud-metrics {{
      display: flex; gap: 11px; flex-wrap: wrap; font-size: 11px; color: #334155;
      font-variant-numeric: tabular-nums;
    }}
    .hud-metrics strong {{ color: #1e3a8a; }}
    .viewer-live-title {{
      font-size: 12.2px; font-weight: 700; color: #0f172a;
      padding: 2px 4px 4px 4px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }}
    #solar-3d-viewer {{
      width: 100%; height: {height_px}px;
      border: 1px solid #cbd5e1; border-radius: 10px; background: #f0f9ff;
      transition: background-color 0.25s ease;
      touch-action: none;
    }}
    .solar-legend-bar {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px;
      margin-top: 6px; padding: 6px 10px;
      background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px;
      font-size: 10.8px; color: #334155; line-height: 1.3;
    }}
    .lg-item {{
      display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
    }}
    .lg-box {{
      width: 11px; height: 9px; border-radius: 2px; border: 1px solid rgba(15,23,42,0.22);
      display: inline-block; flex-shrink: 0;
    }}
    .lg-line {{
      width: 15px; height: 2.5px; border-radius: 2px; display: inline-block; flex-shrink: 0;
    }}
    .lg-dash {{
      width: 15px; height: 0; border-top: 2px dashed #f59e0b; display: inline-block; flex-shrink: 0;
    }}
    .lg-dot {{
      width: 10px; height: 10px; border-radius: 50%; border: 2px solid #b45309;
      display: inline-block; flex-shrink: 0;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="top-bar">
      <span class="drag-badge" id="sun-drag-badge">태양(☀)을 잡아 궤적을 따라 드래그하거나 궤적을 클릭하세요</span>
      <div class="btn-group">
        <button type="button" class="ctrl-btn sun-btn" id="btn-sun-drag-mode">☀ 태양 궤적 드래그 모드</button>
        <button type="button" class="ctrl-btn" id="btn-sun-play">▶ 재생</button>
        <button type="button" class="ctrl-btn" onclick="setSolarCam(0.94, -1.00, 0.66, -0.05)">등각</button>
        <button type="button" class="ctrl-btn" onclick="setSolarCam(0.01, -0.01, 1.85, 0.0)">평면</button>
        <button type="button" class="ctrl-btn" onclick="setSolarCam(0.0, -1.38, 0.36, -0.04)">남측</button>
        <button type="button" class="ctrl-btn" onclick="setSolarCam(1.38, 0.0, 0.36, -0.04)">동측</button>
      </div>
    </div>
    <div class="hud-bar">
      <div class="slider-box">
        <label for="solar-time-range">☀ <span id="lbl-cur-time">{html.escape(init_snap['time_str'])}</span></label>
        <input type="range" id="solar-time-range" min="0" max="{max_idx}" step="1" value="{init_idx}" />
      </div>
      <div class="hud-metrics">
        <span>고도/방위 <strong id="m-sun">{init_snap['elev_corr']:.1f}° / {init_snap['az_deg']:.1f}°</strong></span>
        <span>전체 음영 <strong id="m-tot">{init_snap['area_total']:,.1f} ㎡ ({init_snap['ratio_total']:.2f}%)</strong></span>
        <span>A/B <strong id="m-ab">{init_snap['area_a']:,.1f} / {init_snap['area_b']:,.1f} ㎡</strong></span>
        <span>도달 <strong id="m-reach">{init_snap['max_reach']:.1f} m</strong></span>
      </div>
    </div>
    <div class="viewer-live-title" id="solar-viewer-title">{html.escape(init_snap['title'])}</div>
    <div id="solar-3d-viewer"></div>
    {legend_html}
  </div>
  <script>{viewer_js}</script>
</body>
</html>
"""


def _trim_white_png_bytes(
    png_bytes: bytes,
    pad_px: int = 10,
    white_thresh: int = 252,
) -> bytes:
    """Matplotlib 3D 축 바깥의 불필요한 순백 여백을 픽셀 단위로 자동 크롭합니다."""
    if not png_bytes:
        return png_bytes
    try:
        if _PilImage is not None:
            with _PilImage.open(io.BytesIO(png_bytes)) as img:
                rgb = img.convert("RGB")
                arr = np.asarray(rgb)
                non_white = (
                    (arr[:, :, 0] < white_thresh)
                    | (arr[:, :, 1] < white_thresh)
                    | (arr[:, :, 2] < white_thresh)
                )
                if not bool(np.any(non_white)):
                    return png_bytes
                ys, xs = np.where(non_white)
                h, w = arr.shape[:2]
                y0 = max(0, int(ys.min()) - pad_px)
                y1 = min(h, int(ys.max()) + 1 + pad_px)
                x0 = max(0, int(xs.min()) - pad_px)
                x1 = min(w, int(xs.max()) + 1 + pad_px)
                cropped = img.crop((x0, y0, x1, y1))
                out = io.BytesIO()
                cropped.save(out, format="PNG", optimize=True)
                return out.getvalue()
        if _mpl_image is not None:
            arr_f = _mpl_image.imread(io.BytesIO(png_bytes), format="png")
            rgb_f = arr_f[:, :, :3]
            thr = float(white_thresh) / 255.0
            non_white = np.any(rgb_f < thr, axis=-1)
            if not bool(np.any(non_white)):
                return png_bytes
            ys, xs = np.where(non_white)
            h, w = arr_f.shape[:2]
            y0 = max(0, int(ys.min()) - pad_px)
            y1 = min(h, int(ys.max()) + 1 + pad_px)
            x0 = max(0, int(xs.min()) - pad_px)
            x1 = min(w, int(xs.max()) + 1 + pad_px)
            out = io.BytesIO()
            _mpl_image.imsave(out, arr_f[y0:y1, x0:x1], format="png")
            return out.getvalue()
    except Exception:
        return png_bytes
    return png_bytes


def _render_report_layout_png_b64(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    has_korean_font: bool,
    plan_meta: dict[str, Any] | None = None,
) -> str:
    """
    Page 1 좌측용 북방위표(N↑) 포함 부지 전체 3D 입체 배치도 PNG(base64)를 생성합니다.
    Tab 2 `A-000 기초 평면도 · 남측 입면도` DXF 제원(Venlo 톱니 지붕 · 외곽 베이 X-가새 · 중앙 복도 ·
    북측 100mm 우레탄 단열벽 · 관리동 박공/출입 셔터 · 옥외 유틸리티 야드 원통형 설비 탱크)을 참조해
    정확한 등각 투시 투영(Isometric Projection) + 백페이스 컬링 + 원→근 화가 정렬로 렌더링하여
    Matplotlib mplot3d 면 겹침·잘림 현상을 원천 차단합니다.
    """
    if not MPL_SOLAR_AVAILABLE or MplPolygon is None:
        return ""

    pm = plan_meta if isinstance(plan_meta, dict) else {}
    w, l = float(cfg.w_site), float(cfg.l_site)
    gh_e = float(cfg.arch_eave_h_m)
    gh_r = float(cfg.arch_eave_h_m + cfg.arch_roof_h_m)
    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    me = float(cfg.mgmt_eave_h_m)
    mr = float(cfg.mgmt_ridge_h_m)
    r0, r1 = geom["ridge_pts"]

    # Tab 2 A-000 DXF 참조 파라미터 추출 (plan_meta 미전달 시 cfg 기준 안전 폴백)
    span_m = max(float(pm.get("span_m", cfg.arch_span_m) or cfg.arch_span_m), 2.0)
    frame_spans = max(1, int(pm.get("frame_spans", round(w / span_m)) or round(w / span_m)))
    ridges_per_span = 3 if span_m >= 9.6 else 2
    north_is_urethane = bool(pm.get("north_is_urethane", False))

    crop_area_m2 = float(pm.get("crop_area_m2", w * l) or (w * l))
    raw_tank_loc = str(pm.get("tank_location", "auto") or "auto").strip().lower()
    if raw_tank_loc in ("indoor", "inside", "mgmt", "내부", "관리동"):
        tank_loc = "indoor"
    elif raw_tank_loc in ("outdoor", "outside", "yard", "옥외", "외부"):
        tank_loc = "outdoor"
    else:
        tank_loc = "outdoor" if (bool(pm) and crop_area_m2 < 20000.0) else "indoor"

    raw_yard_side = str(pm.get("tank_yard_side", "adjacent") or "adjacent").strip().lower()
    yard_side = "north" if raw_yard_side in ("north", "rear", "북측", "배면") else "adjacent"
    yard_w_m = float(pm.get("yard_width_m", 20.0 if tank_loc == "outdoor" else 0.0) or 0.0)
    has_outdoor_yard = bool(pm) and tank_loc == "outdoor" and yard_w_m > 0.5

    raw_buf_cfg = str(pm.get("buffer_tank_config", "split") or "split").strip().lower()
    buf_cfg = "combined" if raw_buf_cfg in ("combined", "single", "겸용", "단일") else "split"
    tanks_meta = pm.get("tanks") if isinstance(pm.get("tanks"), dict) else {}
    hot_dia_m = float(tanks_meta.get("hot_buffer_dia_m", 7.7) or 7.7)
    cold_dia_m = float(tanks_meta.get("cold_buffer_dia_m", 10.6) or 10.6)
    comb_dia_m = float(tanks_meta.get("combined_buffer_dia_m", max(hot_dia_m, cold_dia_m)) or max(hot_dia_m, cold_dia_m))
    raw_m3 = float(tanks_meta.get("raw_tank_m3", 92.0) or 92.0)
    raw_cnt = max(1, int(tanks_meta.get("raw_tank_count", 2) or 2))
    raw_dia_m = float(
        tanks_meta.get("raw_tank_dia_m", math.sqrt(4.0 * (raw_m3 / float(raw_cnt)) / (math.pi * 5.0)))
        or 4.8
    )

    # A-000 기준 옥외 유틸리티 야드 배치 영역 (태양 로컬 좌표계: 재배동 [0, w]×[0, l])
    yard_rect: tuple[float, float, float, float] | None = None
    if has_outdoor_yard:
        if cfg.mgmt_side == "east":
            if yard_side == "north":
                yard_rect = (0.0, l, mx1, l + yard_w_m)
            else:
                yard_rect = (mx1, my0, mx1 + yard_w_m, my1)
        elif cfg.mgmt_side == "west":
            if yard_side == "north":
                yard_rect = (mx0, l, w, l + yard_w_m)
            else:
                yard_rect = (mx0 - yard_w_m, my0, mx0, my1)
        elif cfg.mgmt_side == "north":
            yard_rect = (mx0, my1, mx1, my1 + yard_w_m)
        else:  # south
            if yard_side == "north":
                yard_rect = (0.0, l, w, l + yard_w_m)
            else:
                yard_rect = (mx0, my0 - yard_w_m, mx1, my0)

    # 전체 부지 경계 계산
    xs_b = [0.0, w, mx0, mx1]
    ys_b = [0.0, l, my0, my1]
    if yard_rect is not None:
        xs_b.extend([yard_rect[0], yard_rect[2]])
        ys_b.extend([yard_rect[1], yard_rect[3]])
    all_x0, all_x1 = min(xs_b), max(xs_b)
    all_y0, all_y1 = min(ys_b), max(ys_b)
    dx_tot = max(all_x1 - all_x0, 20.0)
    dy_tot = max(all_y1 - all_y0, 20.0)
    max_h = max(gh_r, mr, 6.0)
    pad = max(dx_tot, dy_tot) * 0.045

    # 카메라 시점 설정 (항상 관리동이 전면 측에 보이도록 최적 등각 각도 선택)
    el_deg = 27.5
    if cfg.mgmt_side == "west":
        az_deg = -124.0
    elif cfg.mgmt_side == "north":
        az_deg = 56.0
    else:
        # east / south
        az_deg = -56.0

    az_rad = math.radians(az_deg)
    el_rad = math.radians(el_deg)
    cam = (
        math.cos(el_rad) * math.cos(az_rad),
        math.cos(el_rad) * math.sin(az_rad),
        math.sin(el_rad),
    )
    u_vec = (-math.sin(az_rad), math.cos(az_rad), 0.0)
    v_vec = (
        -math.sin(el_rad) * math.cos(az_rad),
        -math.sin(el_rad) * math.sin(az_rad),
        math.cos(el_rad),
    )
    # 건축 조감도 입체 비율 보정 (넓은 부지에서도 처마·Venlo 지붕·셔터·탱크가 또렷하게 표현)
    z_scale = max(1.6, min(3.8, (max(dx_tot, dy_tot) * 0.135) / max(max_h, 6.0)))

    all_u: list[float] = []
    all_v: list[float] = []

    def _proj(pt: tuple[float, float, float], track: bool = True) -> tuple[float, float]:
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2]) * z_scale
        u = x * u_vec[0] + y * u_vec[1]
        v = x * v_vec[0] + y * v_vec[1] + z * v_vec[2]
        if track:
            all_u.append(u)
            all_v.append(v)
        return (u, v)

    def _is_front_facing(pts_3d: list[tuple[float, float, float]]) -> bool:
        if len(pts_3d) < 3:
            return True
        p0 = (pts_3d[0][0], pts_3d[0][1], pts_3d[0][2] * z_scale)
        p1 = (pts_3d[1][0], pts_3d[1][1], pts_3d[1][2] * z_scale)
        p2 = (pts_3d[2][0], pts_3d[2][1], pts_3d[2][2] * z_scale)
        ax_v, ay_v, az_v = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        bx_v, by_v, bz_v = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = ay_v * bz_v - az_v * by_v
        ny = az_v * bx_v - ax_v * bz_v
        nz = ax_v * by_v - ay_v * bx_v
        return (nx * cam[0] + ny * cam[1] + nz * cam[2]) > 1e-6

    fig, ax = plt.subplots(figsize=(7.9, 4.45))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    z_cursor = [1.0]

    def _next_z(step: float = 0.05) -> float:
        z_cursor[0] += step
        return z_cursor[0]

    def _draw_poly(
        pts_3d: list[tuple[float, float, float]],
        fc: Any,
        ec: Any = "none",
        lw: float = 0.6,
        alpha: float | None = None,
        ls: str = "-",
        track: bool = True,
    ) -> None:
        pts_2d = [_proj(p, track=track) for p in pts_3d]
        kw: dict[str, Any] = dict(
            closed=True,
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            joinstyle="round",
            zorder=_next_z(),
        )
        if alpha is not None:
            kw["alpha"] = alpha
        ax.add_patch(MplPolygon(pts_2d, **kw))

    def _draw_line(
        p_a: tuple[float, float, float],
        p_b: tuple[float, float, float],
        color: str,
        lw: float = 0.8,
        ls: str = "-",
        alpha: float = 1.0,
        track: bool = True,
    ) -> None:
        ua, va = _proj(p_a, track=track)
        ub, vb = _proj(p_b, track=track)
        ax.plot([ua, ub], [va, vb], color=color, linewidth=lw, linestyle=ls, alpha=alpha, solid_capstyle="round", zorder=_next_z(0.02))

    # 1) 부지 대지 패드(z=0) 및 은은한 CAD 기준 그리드
    bx0, bx1 = all_x0 - pad * 0.85, all_x1 + pad * 0.85
    by0, by1 = all_y0 - pad * 0.95, all_y1 + pad * 0.85
    _draw_poly(
        [(bx0, by0, 0.0), (bx1, by0, 0.0), (bx1, by1, 0.0), (bx0, by1, 0.0)],
        fc="#f8fafc",
        ec="#cbd5e1",
        lw=0.95,
    )
    # 대지 패드 두께(건축 단면 베이스 엣지)
    base_thick = -max_h * 0.14
    for edge_pts, edge_fc in (
        ([(bx0, by0, base_thick), (bx1, by0, base_thick), (bx1, by0, 0.0), (bx0, by0, 0.0)], "#e2e8f0"),
        ([(bx1, by0, base_thick), (bx1, by1, base_thick), (bx1, by1, 0.0), (bx1, by0, 0.0)], "#cbd5e1"),
        ([(bx0, by1, base_thick), (bx0, by0, base_thick), (bx0, by0, 0.0), (bx0, by1, 0.0)], "#cbd5e1"),
        ([(bx1, by1, base_thick), (bx0, by1, base_thick), (bx0, by1, 0.0), (bx1, by1, 0.0)], "#e2e8f0"),
    ):
        if _is_front_facing(edge_pts):
            _draw_poly(edge_pts, fc=edge_fc, ec="#94a3b8", lw=0.65)

    # 대지 내부 보조 격자선 (A-GRID 참조)
    grid_step = 40.0 if max(dx_tot, dy_tot) >= 160.0 else 20.0
    gx = math.ceil(bx0 / grid_step) * grid_step
    while gx < bx1:
        _draw_line((gx, by0, 0.01), (gx, by1, 0.01), color="#e2e8f0", lw=0.45, ls="--", alpha=0.75, track=False)
        gx += grid_step
    gy = math.ceil(by0 / grid_step) * grid_step
    while gy < by1:
        _draw_line((bx0, gy, 0.01), (bx1, gy, 0.01), color="#e2e8f0", lw=0.45, ls="--", alpha=0.75, track=False)
        gy += grid_step

    # 2) 모든 부지 볼륨(재배구역 A·B / 중앙 복도 / 관리동 / 옥외 탱크 야드)을 카메라 깊이(원→근)로 정렬
    volumes: list[tuple[float, str, tuple[float, float, float, float]]] = []
    for key_v, rect_v in (
        ("zone_a", geom["zone_a"]),
        ("zone_b", geom["zone_b"]),
        ("mgmt", geom["mgmt_rect"]),
    ):
        cx_v = (rect_v[0] + rect_v[2]) * 0.5
        cy_v = (rect_v[1] + rect_v[3]) * 0.5
        volumes.append((cx_v * cam[0] + cy_v * cam[1], key_v, rect_v))
    if geom["corridor"] is not None:
        cr_r = geom["corridor"]
        volumes.append((((cr_r[0] + cr_r[2]) * 0.5) * cam[0] + ((cr_r[1] + cr_r[3]) * 0.5) * cam[1], "corridor", cr_r))
    if yard_rect is not None:
        volumes.append((((yard_rect[0] + yard_rect[2]) * 0.5) * cam[0] + ((yard_rect[1] + yard_rect[3]) * 0.5) * cam[1], "yard", yard_rect))
    volumes.sort(key=lambda item: item[0])

    # Venlo 지붕 시각 톱니 수 산정 (A-000 남측 입면도 프로파일 반영, 과밀 시 16베이로 선명도 유지)
    raw_ridges = frame_spans * ridges_per_span
    n_roof_bays = raw_ridges if raw_ridges <= 20 else min(16, max(8, frame_spans // 2))
    bay_w_draw = w / float(n_roof_bays)

    def _draw_greenhouse_zone(z_key: str, rect_z: tuple[float, float, float, float]) -> None:
        x0, y0, x1, y1 = rect_z
        is_a = z_key == "zone_a"
        floor_fc = "#d1fae5" if is_a else "#ffedd5"
        floor_ec = "#059669" if is_a else "#ea580c"
        row_col = "#6ee7b7" if is_a else "#fdba74"

        # (a) 재배구역 바닥 슬래브 + A-000 행잉거터/재배열 라인
        _draw_poly([(x0, y0, 0.04), (x1, y0, 0.04), (x1, y1, 0.04), (x0, y1, 0.04)], fc=floor_fc, ec=floor_ec, lw=1.1)
        for bi in range(1, n_roof_bays):
            rx = x0 + bi * bay_w_draw
            _draw_line((rx, y0 + 0.6, 0.06), (rx, y1 - 0.6, 0.06), color=row_col, lw=0.45, ls=":", alpha=0.85, track=False)

        # (b) 외벽 4면 분류 (후면 벽 먼저, 전면 벽은 지붕 이후 렌더링)
        walls_spec = [
            ("south", [(x0, y0, 0.04), (x1, y0, 0.04), (x1, y0, gh_e), (x0, y0, gh_e)]),
            ("north", [(x1, y1, 0.04), (x0, y1, 0.04), (x0, y1, gh_e), (x1, y1, gh_e)]),
            ("east", [(x1, y0, 0.04), (x1, y1, 0.04), (x1, y1, gh_e), (x1, y0, gh_e)]),
            ("west", [(x0, y1, 0.04), (x0, y0, 0.04), (x0, y0, gh_e), (x0, y1, gh_e)]),
        ]
        back_walls = [(tag, pts) for tag, pts in walls_spec if not _is_front_facing(pts)]
        front_walls = [(tag, pts) for tag, pts in walls_spec if _is_front_facing(pts)]

        def _render_gh_wall(tag: str, pts: list[tuple[float, float, float]], is_front: bool) -> None:
            is_north_ins = north_is_urethane and tag == "north" and abs(y1 - l) < 1e-3
            if is_north_ins:
                # A-000 북측 100mm 우레탄 단열벽 (불투명 다크 슬레이트 패널 + 세로 리브)
                _draw_poly(pts, fc="#334155", ec="#0f172a", lw=0.9, alpha=0.92)
                for bi in range(1, n_roof_bays):
                    rx = x0 + bi * bay_w_draw
                    _draw_line((rx, y1, 0.04), (rx, y1, gh_e), color="#64748b", lw=0.45, alpha=0.75, track=False)
                return

            w_alpha = 0.16 if is_front else 0.11
            w_ec = "#0284c7" if is_front else "#7dd3fc"
            w_lw = 0.72 if is_front else 0.45
            _draw_poly(pts, fc="#e0f2fe", ec=w_ec, lw=w_lw, alpha=w_alpha)

            # 기둥 멀리언 및 A-000 남측 입면도 외곽 베이 X-가새(S-BRAC)
            if tag in ("south", "north"):
                yy = y0 if tag == "south" else y1
                for bi in range(1, n_roof_bays):
                    rx = x0 + bi * bay_w_draw
                    _draw_line((rx, yy, 0.04), (rx, yy, gh_e), color="#38bdf8", lw=0.42 if is_front else 0.30, alpha=0.72 if is_front else 0.40, track=False)
                if is_front:
                    # 좌·우 외곽 베이 X-가새
                    for bx_a, bx_b in ((x0, x0 + bay_w_draw), (x1 - bay_w_draw, x1)):
                        _draw_line((bx_a, yy, 0.08), (bx_b, yy, gh_e), color="#0369a1", lw=0.55, ls="--", alpha=0.68, track=False)
                        _draw_line((bx_b, yy, 0.08), (bx_a, yy, gh_e), color="#0369a1", lw=0.55, ls="--", alpha=0.68, track=False)
            else:
                xx = x1 if tag == "east" else x0
                n_side_col = max(3, int(round((y1 - y0) / 14.0)))
                for ci in range(1, n_side_col):
                    ry = y0 + (y1 - y0) * (ci / float(n_side_col))
                    _draw_line((xx, ry, 0.04), (xx, ry, gh_e), color="#38bdf8", lw=0.40 if is_front else 0.28, alpha=0.68 if is_front else 0.35, track=False)

        for tag, pts in back_walls:
            _render_gh_wall(tag, pts, is_front=False)

        # (c) A-000 Venlo 톱니 지붕 베이 (카메라 기준 X축 원→근 순차 렌더링 → 지붕 겹침 0%)
        bay_indices = list(range(n_roof_bays)) if cam[0] >= 0.0 else list(reversed(range(n_roof_bays)))
        y_far, y_near = (y1, y0) if cam[1] < 0.0 else (y0, y1)
        for bi in bay_indices:
            sx0 = x0 + bi * bay_w_draw
            sx1 = x0 + (bi + 1) * bay_w_draw
            sxm = (sx0 + sx1) * 0.5
            # 후면 삼각 박공
            _draw_poly([(sx0, y_far, gh_e), (sx1, y_far, gh_e), (sxm, y_far, gh_r)], fc="#bae6fd", ec="#7dd3fc", lw=0.35, alpha=0.30)
            # 양측 지붕 경사면 (원→근 순서)
            slope_w = [(sx0, y1, gh_e), (sx0, y0, gh_e), (sxm, y0, gh_r), (sxm, y1, gh_r)]
            slope_e = [(sx1, y0, gh_e), (sx1, y1, gh_e), (sxm, y1, gh_r), (sxm, y0, gh_r)]
            if cam[0] >= 0.0:
                _draw_poly(slope_w, fc="#bae6fd", ec="#38bdf8", lw=0.42, alpha=0.32)
                _draw_poly(slope_e, fc="#e0f2fe", ec="#0284c7", lw=0.48, alpha=0.44)
            else:
                _draw_poly(slope_e, fc="#bae6fd", ec="#38bdf8", lw=0.42, alpha=0.32)
                _draw_poly(slope_w, fc="#e0f2fe", ec="#0284c7", lw=0.48, alpha=0.44)
            # 용마루선 & 전면 삼각 박공
            _draw_line((sxm, y0, gh_r), (sxm, y1, gh_r), color="#0284c7", lw=0.52, alpha=0.78, track=False)
            _draw_poly([(sx0, y_near, gh_e), (sx1, y_near, gh_e), (sxm, y_near, gh_r)], fc="#7dd3fc", ec="#0284c7", lw=0.45, alpha=0.38)

        # (d) 전면 유리벽 (처마 빔 + 멀리언 + X-가새)
        for tag, pts in front_walls:
            _render_gh_wall(tag, pts, is_front=True)

    def _draw_corridor_box(rect_c: tuple[float, float, float, float]) -> None:
        cx0, cy0, cx1, cy1 = rect_c
        ch = gh_e * 0.86
        faces = [
            ([(cx0, cy0, 0.05), (cx1, cy0, 0.05), (cx1, cy0, ch), (cx0, cy0, ch)], "#94a3b8", "#475569"),
            ([(cx1, cy1, 0.05), (cx0, cy1, 0.05), (cx0, cy1, ch), (cx1, cy1, ch)], "#94a3b8", "#475569"),
            ([(cx1, cy0, 0.05), (cx1, cy1, 0.05), (cx1, cy1, ch), (cx1, cy0, ch)], "#64748b", "#334155"),
            ([(cx0, cy1, 0.05), (cx0, cy0, 0.05), (cx0, cy0, ch), (cx0, cy1, ch)], "#64748b", "#334155"),
            ([(cx0, cy0, ch), (cx1, cy0, ch), (cx1, cy1, ch), (cx0, cy1, ch)], "#e2e8f0", "#475569"),
        ]
        for pts, fc, ec in faces:
            if _is_front_facing(pts):
                _draw_poly(pts, fc=fc, ec=ec, lw=0.72, alpha=0.94)

    def _draw_management_building(rect_m: tuple[float, float, float, float]) -> None:
        x0, y0, x1, y1 = rect_m
        # 관리동 바닥 접지 하이라이트
        _draw_poly([(x0, y0, 0.03), (x1, y0, 0.03), (x1, y1, 0.03), (x0, y1, 0.03)], fc="#0f172a", ec="#020617", lw=0.8)

        # CCW 외향 법선 기준 8개 외피 면 (벽 4면 + 박공 2면 + 박공 지붕 2면)
        walls_m = [
            ("south", [(x0, y0, 0.04), (x1, y0, 0.04), (x1, y0, me), (x0, y0, me)], "#0f172a"),
            ("north", [(x1, y1, 0.04), (x0, y1, 0.04), (x0, y1, me), (x1, y1, me)], "#0f172a"),
            ("east", [(x1, y0, 0.04), (x1, y1, 0.04), (x1, y1, me), (x1, y0, me)], "#1e293b"),
            ("west", [(x0, y1, 0.04), (x0, y0, 0.04), (x0, y0, me), (x0, y1, me)], "#1e293b"),
        ]
        if cfg.mgmt_side in ("east", "west"):
            roof_m = [
                ([(x0, y0, me), (x1, y0, me), r0], "#1e3a8a"),               # South gable
                ([(x1, y1, me), (x0, y1, me), r1], "#1e3a8a"),               # North gable
                ([(x0, y1, me), (x0, y0, me), r0, r1], "#1d4ed8"),           # West roof slope
                ([(x1, y0, me), (x1, y1, me), r1, r0], "#38bdf8"),           # East roof slope (sunlit)
            ]
        else:
            roof_m = [
                ([(x0, y1, me), (x0, y0, me), r0], "#1e3a8a"),               # West gable
                ([(x1, y0, me), (x1, y1, me), r1], "#1e3a8a"),               # East gable
                ([(x0, y0, me), (x1, y0, me), r1, r0], "#38bdf8"),           # South roof slope
                ([(x1, y1, me), (x0, y1, me), r0, r1], "#1d4ed8"),           # North roof slope
            ]

        # 백페이스 컬링: 카메라를 향하는 앞면만 정확히 렌더링 (100% 솔리드·절단 없음)
        visible_wall_tags: set[str] = set()
        for tag, pts, fc in walls_m:
            if _is_front_facing(pts):
                visible_wall_tags.add(tag)
                _draw_poly(pts, fc=fc, ec="#020617", lw=0.88)

        # A-000 남측 입면도 출입 셔터/도어 심볼 (가시 전면 벽에 배치)
        if "south" in visible_wall_tags:
            mw_cur = x1 - x0
            dw = min(4.8, mw_cur * 0.28) if cfg.mgmt_side in ("east", "west") else min(6.2, mw_cur * 0.08)
            dh = min(4.2, me * 0.72)
            dcx = (x0 + x1) * 0.5
            _draw_poly(
                [(dcx - dw * 0.5, y0, 0.08), (dcx + dw * 0.5, y0, 0.08), (dcx + dw * 0.5, y0, dh), (dcx - dw * 0.5, y0, dh)],
                fc="#334155",
                ec="#94a3b8",
                lw=0.75,
            )
            for s_frac in (0.25, 0.50, 0.75):
                _draw_line((dcx - dw * 0.46, y0, dh * s_frac), (dcx + dw * 0.46, y0, dh * s_frac), color="#64748b", lw=0.5, track=False)
        elif "north" in visible_wall_tags:
            mw_cur = x1 - x0
            dw = min(6.2, mw_cur * 0.08)
            dh = min(4.2, me * 0.72)
            dcx = (x0 + x1) * 0.5
            _draw_poly(
                [(dcx + dw * 0.5, y1, 0.08), (dcx - dw * 0.5, y1, 0.08), (dcx - dw * 0.5, y1, dh), (dcx + dw * 0.5, y1, dh)],
                fc="#334155",
                ec="#94a3b8",
                lw=0.75,
            )

        for pts, fc in roof_m:
            if _is_front_facing(pts):
                _draw_poly(pts, fc=fc, ec="#0f172a", lw=0.85)
        # 용마루 하이라이트 라인
        _draw_line((r0[0], r0[1], r0[2] + 0.05), (r1[0], r1[1], r1[2] + 0.05), color="#e0f2fe", lw=1.7)

    def _draw_cylinder_tank(tcx: float, tcy: float, rad: float, th_m: float, code: str) -> None:
        n_seg = 24
        angles = [2.0 * math.pi * i / float(n_seg) for i in range(n_seg + 1)]
        # 바닥 그림자 링
        base_ring = [(tcx + rad * 1.05 * math.cos(a), tcy + rad * 1.05 * math.sin(a), 0.06) for a in angles[:-1]]
        _draw_poly(base_ring, fc="#94a3b8", ec="none", alpha=0.45, track=False)
        # 원통 측면 세그먼트 (앞면만 방향성 명암 셰이딩 적용)
        strips: list[tuple[float, list[tuple[float, float, float]], tuple[float, float, float]]] = []
        for i in range(n_seg):
            a0, a1 = angles[i], angles[i + 1]
            am = 0.5 * (a0 + a1)
            nx_t, ny_t = math.cos(am), math.sin(am)
            if (nx_t * cam[0] + ny_t * cam[1]) <= -0.04:
                continue
            pts_s = [
                (tcx + rad * math.cos(a0), tcy + rad * math.sin(a0), 0.08),
                (tcx + rad * math.cos(a1), tcy + rad * math.sin(a1), 0.08),
                (tcx + rad * math.cos(a1), tcy + rad * math.sin(a1), th_m),
                (tcx + rad * math.cos(a0), tcy + rad * math.sin(a0), th_m),
            ]
            # 방향성 금속 광택 보간
            lit = max(0.0, min(1.0, 0.48 + 0.52 * (nx_t * (-0.50) + ny_t * (-0.86))))
            rgb = (
                0.18 + 0.64 * lit,
                0.26 + 0.62 * lit,
                0.38 + 0.56 * lit,
            )
            depth_s = (tcx + rad * nx_t) * cam[0] + (tcy + rad * ny_t) * cam[1]
            strips.append((depth_s, pts_s, rgb))
        strips.sort(key=lambda s: s[0])
        for _d, pts_s, rgb in strips:
            _draw_poly(pts_s, fc=rgb, ec=rgb, lw=0.25)
        # 원통 상판 덮개 및 탱크 기호
        top_ring = [(tcx + rad * math.cos(a), tcy + rad * math.sin(a), th_m) for a in angles[:-1]]
        _draw_poly(top_ring, fc="#e2e8f0", ec="#334155", lw=0.72)
        ut, vt = _proj((tcx, tcy, th_m), track=False)
        ax.text(
            ut, vt, code,
            ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0f172a",
            zorder=_next_z(0.1),
        )

    def _draw_outdoor_yard(rect_y: tuple[float, float, float, float]) -> None:
        yx0, yy0, yx1, yy1 = rect_y
        yw = max(yx1 - yx0, 2.0)
        yh = max(yy1 - yy0, 2.0)
        ypad = max(0.8, min(yw, yh) * 0.06)
        _draw_poly([(yx0, yy0, 0.04), (yx1, yy0, 0.04), (yx1, yy1, 0.04), (yx0, yy1, 0.04)], fc="#e2e8f0", ec="#475569", lw=0.95)
        _draw_poly(
            [(yx0 + ypad, yy0 + ypad, 0.06), (yx1 - ypad, yy0 + ypad, 0.06), (yx1 - ypad, yy1 - ypad, 0.06), (yx0 + ypad, yy1 - ypad, 0.06)],
            fc="#f1f5f9",
            ec="#64748b",
            lw=0.65,
            ls="--",
        )
        # A-000 `build_plan_a000_dxf_bytes`와 동일한 탱크 배치 규칙(T1/T2/W1/W2)
        tx0, ty0, tx1, ty1 = yx0 + ypad, yy0 + ypad, yx1 - ypad, yy1 - ypad
        tw, th = max(tx1 - tx0, 1.0), max(ty1 - ty0, 1.0)
        raw_draw_cnt = min(raw_cnt, 2)
        tank_items: list[tuple[float, float, float, float, float, str]] = []
        tank_h_buf = min(5.2, gh_e * 0.82)
        tank_h_raw = min(4.3, gh_e * 0.68)

        def _push_tank(cx_t: float, cy_t: float, cell_w: float, cell_h: float, dia_m: float, h_m: float, code: str) -> None:
            r_real = dia_m * 0.5
            r_max = max(0.9, min(cell_w, cell_h) * 0.38)
            r_draw = min(r_real, r_max) if r_real > r_max else max(r_real, min(cell_w, cell_h) * 0.18)
            tank_items.append((cx_t * cam[0] + cy_t * cam[1], cx_t, cy_t, r_draw, h_m, code))

        if (tw / max(th, 0.1)) < 0.6:
            v_list = [("T1", comb_dia_m, tank_h_buf)] if buf_cfg == "combined" else [("T1", cold_dia_m, tank_h_buf), ("T2", hot_dia_m, tank_h_buf)]
            for ri in range(raw_draw_cnt):
                v_list.append((f"W{ri + 1}", raw_dia_m, tank_h_raw))
            slot_h = th / float(len(v_list))
            for idx_t, (code, dm, hm_v) in enumerate(v_list):
                _push_tank(tx0 + tw * 0.5, ty1 - slot_h * (idx_t + 0.5), tw, slot_h, dm, hm_v, code)
        elif buf_cfg == "combined":
            if tw >= th:
                cw = tw * 0.5
                _push_tank(tx0 + cw * 0.5, ty0 + th * 0.5, cw, th, comb_dia_m, tank_h_buf, "T1")
                sh = th / float(raw_draw_cnt)
                for ri in range(raw_draw_cnt):
                    _push_tank(tx0 + cw * 1.5, ty1 - sh * (ri + 0.5), cw, sh, raw_dia_m, tank_h_raw, f"W{ri + 1}")
            else:
                hh = th * 0.5
                _push_tank(tx0 + tw * 0.5, ty0 + hh * 1.5, tw, hh, comb_dia_m, tank_h_buf, "T1")
                sw = tw / float(raw_draw_cnt)
                for ri in range(raw_draw_cnt):
                    _push_tank(tx0 + sw * (ri + 0.5), ty0 + hh * 0.5, sw, hh, raw_dia_m, tank_h_raw, f"W{ri + 1}")
        elif tw >= th:
            cw = tw / 3.0
            _push_tank(tx0 + cw * 0.5, ty0 + th * 0.5, cw, th, cold_dia_m, tank_h_buf, "T1")
            _push_tank(tx0 + cw * 1.5, ty0 + th * 0.5, cw, th, hot_dia_m, tank_h_buf, "T2")
            sh = th / float(raw_draw_cnt)
            for ri in range(raw_draw_cnt):
                _push_tank(tx0 + cw * 2.5, ty1 - sh * (ri + 0.5), cw, sh, raw_dia_m, tank_h_raw, f"W{ri + 1}")
        else:
            hh, hw = th * 0.5, tw * 0.5
            _push_tank(tx0 + hw * 0.5, ty0 + hh * 1.5, hw, hh, cold_dia_m, tank_h_buf, "T1")
            _push_tank(tx0 + hw * 1.5, ty0 + hh * 1.5, hw, hh, hot_dia_m, tank_h_buf, "T2")
            sw = tw / float(raw_draw_cnt)
            for ri in range(raw_draw_cnt):
                _push_tank(tx0 + sw * (ri + 0.5), ty0 + hh * 0.5, sw, hh, raw_dia_m, tank_h_raw, f"W{ri + 1}")

        tank_items.sort(key=lambda t: t[0])
        for _dt, tcx, tcy, trad, th_m, code in tank_items:
            _draw_cylinder_tank(tcx, tcy, trad, th_m, code)

    # 정렬된 원→근 순서대로 모든 3D 볼륨 렌더링
    for _depth_v, v_key, v_rect in volumes:
        if v_key in ("zone_a", "zone_b"):
            _draw_greenhouse_zone(v_key, v_rect)
        elif v_key == "corridor":
            _draw_corridor_box(v_rect)
        elif v_key == "mgmt":
            _draw_management_building(v_rect)
        elif v_key == "yard":
            _draw_outdoor_yard(v_rect)

    # 3) CAD 치수 보조선 (A-000 기준 부지 폭·관리동 폭·길이·높이)
    dim_z = 0.02
    dim_off_y = by0 - pad * 0.45 if cam[1] < 0.0 else by1 + pad * 0.45

    def _draw_dim_span(p0: tuple[float, float, float], p1: tuple[float, float, float], label_txt: str, v_shift: float = -3.0) -> None:
        u0, v0 = _proj(p0)
        u1, v1 = _proj(p1)
        ax.annotate(
            "",
            xy=(u1, v1),
            xytext=(u0, v0),
            arrowprops=dict(arrowstyle="<->", color="#475569", lw=0.85, shrinkA=0, shrinkB=0),
            zorder=_next_z(0.1),
        )
        um, vm = (u0 + u1) * 0.5, (v0 + v1) * 0.5 + v_shift
        all_u.append(um)
        all_v.append(vm)
        ax.text(
            um, vm, label_txt,
            ha="center", va="top" if v_shift < 0 else "bottom",
            fontsize=7.2, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#ffffff", edgecolor="#cbd5e1", lw=0.55, alpha=0.92),
            zorder=_next_z(0.1),
        )

    _draw_dim_span((0.0, dim_off_y, dim_z), (w, dim_off_y, dim_z), f"{_ascii_safe_label('재배동', has_korean_font)} {w:.1f}m", v_shift=-2.8)
    if cfg.mgmt_side in ("east", "west"):
        _draw_dim_span((mx0, dim_off_y, dim_z), (mx1, dim_off_y, dim_z), f"{mx1 - mx0:.1f}m", v_shift=-2.8)
    side_dim_x = bx1 + pad * 0.42 if cam[0] >= 0.0 else bx0 - pad * 0.42
    _draw_dim_span((side_dim_x, 0.0, dim_z), (side_dim_x, l, dim_z), f"L={l:.1f}m", v_shift=-2.6)

    # 4) 지면 진북 방위표 (N ↑) — 전면 외곽 모서리에 깔끔하게 배치
    nx_u, ny_u = _north_unit_local(cfg.axis_deg)
    arr_len = max(dx_tot, dy_tot) * 0.105
    if cfg.mgmt_side == "west":
        n_ox, n_oy = all_x1 - dx_tot * 0.05, by0 + pad * 0.18
    elif cfg.mgmt_side == "north":
        n_ox, n_oy = all_x0 + dx_tot * 0.05, by1 - pad * 0.18
    else:
        n_ox, n_oy = all_x0 + dx_tot * 0.02, by0 + pad * 0.15
    u_n0, v_n0 = _proj((n_ox, n_oy, 0.12))
    u_n1, v_n1 = _proj((n_ox + nx_u * arr_len, n_oy + ny_u * arr_len, 0.12))
    ax.annotate(
        "",
        xy=(u_n1, v_n1),
        xytext=(u_n0, v_n0),
        arrowprops=dict(arrowstyle="-|>", color="#0f172a", lw=2.1, mutation_scale=12),
        zorder=_next_z(0.2),
    )
    ax.text(
        u_n0, v_n0 - 3.0,
        f"N↑ ({cfg.axis_deg:.0f}°)",
        ha="center", va="top", fontsize=7.4, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.7, alpha=0.96),
        zorder=_next_z(0.2),
    )

    # 5) 최상단 플로팅 콜아웃 배지 (겹침·가림 0% · 에메랄드 A / 오렌지 B / 딥네이비 관리동 통일)
    def _draw_callout(
        anchor_3d: tuple[float, float, float],
        lift_v: float,
        shift_u: float,
        text_str: str,
        fg_col: str,
        bg_col: str,
        bd_col: str,
        fsize: float = 7.5,
    ) -> None:
        ua, va = _proj(anchor_3d)
        ut, vt = ua + shift_u, va + lift_v
        all_u.extend([ua, ut])
        all_v.extend([va, vt + 6.0])
        ax.plot([ua, ut], [va, vt], color=bd_col, lw=0.95, ls=":", zorder=_next_z(0.1))
        ax.scatter([ua], [va], s=18, color=bd_col, edgecolor="#ffffff", linewidth=0.6, zorder=_next_z(0.1))
        ax.text(
            ut, vt, text_str,
            ha="center", va="bottom", fontsize=fsize, fontweight="bold", color=fg_col,
            bbox=dict(boxstyle="round,pad=0.26", facecolor=bg_col, edgecolor=bd_col, lw=0.95, alpha=0.97),
            zorder=_next_z(0.2),
        )

    za_x0, za_y0, za_x1, za_y1 = geom["zone_a"]
    zb_x0, zb_y0, zb_x1, zb_y1 = geom["zone_b"]
    span_v_est = max(all_v) - min(all_v) if len(all_v) >= 2 else 100.0
    lift_unit = max(12.0, span_v_est * 0.14)

    _draw_callout(
        (za_x0 + (za_x1 - za_x0) * 0.36, za_y0 + (za_y1 - za_y0) * 0.35, gh_r),
        lift_v=lift_unit * 1.10,
        shift_u=-span_v_est * 0.08,
        text_str=f"{_ascii_safe_label('재배구역 A (하부)', has_korean_font)}\n{za_x1 - za_x0:.1f}×{za_y1 - za_y0:.1f}m ({geom['area_a']:,.0f}㎡)",
        fg_col="#047857",
        bg_col="#ffffff",
        bd_col="#059669",
    )
    _draw_callout(
        (zb_x0 + (zb_x1 - zb_x0) * 0.60, zb_y0 + (zb_y1 - zb_y0) * 0.65, gh_r),
        lift_v=lift_unit * 1.38,
        shift_u=span_v_est * 0.04,
        text_str=f"{_ascii_safe_label('재배구역 B (상부)', has_korean_font)}\n{zb_x1 - zb_x0:.1f}×{zb_y1 - zb_y0:.1f}m ({geom['area_b']:,.0f}㎡)",
        fg_col="#c2410c",
        bg_col="#ffffff",
        bd_col="#ea580c",
    )
    if geom["corridor"] is not None:
        cx0, cy0, cx1, cy1 = geom["corridor"]
        _draw_callout(
            (cx0 + (cx1 - cx0) * 0.10, (cy0 + cy1) * 0.5, gh_e * 0.86),
            lift_v=lift_unit * 0.72,
            shift_u=-span_v_est * 0.14,
            text_str=f"{_ascii_safe_label('중앙 복도', has_korean_font)} {cfg.corridor_w_m:.1f}m",
            fg_col="#334155",
            bg_col="#f8fafc",
            bd_col="#64748b",
            fsize=6.9,
        )

    mw_box, ml_box = mx1 - mx0, my1 - my0
    _draw_callout(
        ((mx0 + mx1) * 0.5, (my0 + my1) * 0.5, mr),
        lift_v=lift_unit * 1.12,
        shift_u=span_v_est * 0.04,
        text_str=f"{_ascii_safe_label('관리동', has_korean_font)} ({mw_box:.1f}×{ml_box:.1f}m)\nH={me:.1f}~{mr:.1f}m",
        fg_col="#ffffff",
        bg_col="#0f172a",
        bd_col="#334155",
    )
    if yard_rect is not None:
        yx0, yy0, yx1, yy1 = yard_rect
        _draw_callout(
            ((yx0 + yx1) * 0.5, (yy0 + yy1) * 0.5, min(5.2, gh_e * 0.82)),
            lift_v=lift_unit * 0.82,
            shift_u=span_v_est * 0.10,
            text_str=f"{_ascii_safe_label('옥외 탱크 야드', has_korean_font)}\n({yx1 - yx0:.0f}×{yy1 - yy0:.0f}m)",
            fg_col="#0f172a",
            bg_col="#f1f5f9",
            bd_col="#475569",
            fsize=6.9,
        )

    # 6) 정확한 2D 투영 경계 기준 자동 확대 프레이밍 (여백 최소화 · 잘림 방지)
    u_min, u_max = min(all_u), max(all_u)
    v_min, v_max = min(all_v), max(all_v)
    u_span = max(u_max - u_min, 10.0)
    v_span = max(v_max - v_min, 10.0)
    ax.set_xlim(u_min - u_span * 0.065, u_max + u_span * 0.075)
    ax.set_ylim(v_min - v_span * 0.095, v_max + v_span * 0.135)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=195, bbox_inches="tight", pad_inches=0.04, facecolor="#ffffff")
    plt.close(fig)
    trimmed_png = _trim_white_png_bytes(buf.getvalue(), pad_px=8, white_thresh=252)
    return base64.b64encode(trimmed_png).decode("ascii")


def _render_single_season_heatmap_png_b64(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    hm: dict[str, Any],
    has_korean_font: bool,
) -> str:
    """Page 2의 2×2 절기 카드용 개별 0.5m 격자 누적 음영 히트맵 PNG(0~180분+ 민트→청록→딥블루→네이비)를 생성합니다."""
    if not MPL_SOLAR_AVAILABLE:
        return ""
    cmap = _get_report_shadow_cmap()
    fig, ax = plt.subplots(figsize=(4.6, 2.35))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    all_x0, all_x1 = min(0.0, mx0), max(cfg.w_site, mx1)
    all_y0, all_y1 = min(0.0, my0), max(cfg.l_site, my1)
    pad = max(all_x1 - all_x0, all_y1 - all_y0, 20.0) * 0.04

    ax.imshow(
        hm["z_min"],
        origin="lower",
        extent=[0.0, cfg.w_site, 0.0, cfg.l_site],
        vmin=0.0,
        vmax=180.0,
        cmap=cmap,
        aspect="equal",
        interpolation="nearest",
    )
    ax.add_patch(MplRectangle((0.0, 0.0), cfg.w_site, cfg.l_site, fill=False, edgecolor="#0f172a", linewidth=1.1))
    if geom["corridor"] is not None:
        cx0, cy0, cx1, cy1 = geom["corridor"]
        ax.add_patch(
            MplRectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, facecolor="#e2e8f0", edgecolor="#64748b", linewidth=0.55)
        )
    ax.add_patch(
        MplRectangle(
            (mx0, my0),
            mx1 - mx0,
            my1 - my0,
            facecolor="#1e293b",
            edgecolor="#ffffff",
            linewidth=1.2,
            hatch="///",
            alpha=0.96,
        )
    )
    ax.add_patch(
        MplRectangle((mx0, my0), mx1 - mx0, my1 - my0, fill=False, edgecolor="#0f172a", linewidth=1.05)
    )

    for z_key, short_lbl, z_edge, z_txt in (
        ("zone_a", "A", "#059669", "#047857"),
        ("zone_b", "B", "#ea580c", "#c2410c"),
    ):
        zx0, zy0, zx1, zy1 = geom[z_key]
        ax.text(
            (zx0 + zx1) * 0.5,
            (zy0 + zy1) * 0.5,
            short_lbl,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=z_txt,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor=z_edge, linewidth=0.9, alpha=0.88),
        )

    ax.set_xlim(all_x0 - pad, all_x1 + pad)
    ax.set_ylim(all_y0 - pad, all_y1 + pad)
    ax.tick_params(labelsize=6.8, colors="#475569", length=2.5)
    for sp_name in ("top", "right"):
        ax.spines[sp_name].set_color("#e2e8f0")
    for sp_name in ("bottom", "left"):
        ax.spines[sp_name].set_color("#cbd5e1")
    _ = has_korean_font
    return _fig_to_b64_png(fig, dpi=150)


def _render_report_hourly_ab_png_b64(
    day_series: dict[str, Any],
    target_date: date,
    target_label: str,
    has_korean_font: bool,
) -> str:
    """
    Page 3 상단용 선택일(기본 하지) 시간대별 음영률(%) 꺾은선 그래프 PNG를 생성합니다.
    - A 구역(#059669 에메랄드) / B 구역(#ea580c 오렌지) 구분 + 부드러운 반투명 면적 채우기
    - 최대 음영 피크 · 06:00 · 09:00 · 12:00 핵심 포인트 원형 마커 + 말풍선형 수치 라벨 표시
    """
    if not MPL_SOLAR_AVAILABLE:
        return ""
    rows = day_series.get("rows") or []
    fig, ax = plt.subplots(figsize=(9.6, 3.1))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.axvspan(9.0, 15.0, color="#f0f9ff", alpha=0.85, zorder=0)
    ax.axvline(6.0, color="#e2e8f0", linestyle=":", linewidth=1.0, zorder=1)
    ax.axvline(9.0, color="#7dd3fc", linestyle="--", linewidth=1.05, zorder=1)
    ax.axvline(12.0, color="#e2e8f0", linestyle=":", linewidth=1.0, zorder=1)
    ax.axvline(15.0, color="#7dd3fc", linestyle="--", linewidth=1.05, zorder=1)

    if not rows:
        ax.text(
            0.5, 0.5,
            _ascii_safe_label("표시할 주간 태양 고도 데이터가 없습니다.", has_korean_font),
            transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#64748b",
        )
        return _fig_to_b64_png(fig, dpi=155)

    hrs = [float(r["hour_float"]) for r in rows]
    ra = [float(r["ratio_a_pct"]) for r in rows]
    rb = [float(r["ratio_b_pct"]) for r in rows]
    max_y = max(max(ra, default=0.0), max(rb, default=0.0))
    y_top = max(5.0, max_y * 1.42)
    x_min = max(4.0, math.floor(min(hrs) - 0.5))
    x_max = min(21.0, math.ceil(max(hrs) + 0.5))

    col_a = "#059669"
    col_b = "#ea580c"
    lbl_a = _ascii_safe_label("A 구역 (하부)", has_korean_font)
    lbl_b = _ascii_safe_label("B 구역 (상부)", has_korean_font)
    ax.fill_between(hrs, ra, color=col_a, alpha=0.14, zorder=2)
    ax.fill_between(hrs, rb, color=col_b, alpha=0.11, zorder=2)
    ax.plot(hrs, ra, color=col_a, linewidth=2.5, label=lbl_a, zorder=3)
    ax.plot(hrs, rb, color=col_b, linewidth=2.4, linestyle="--", label=lbl_b, zorder=3)

    ax.text(
        12.0,
        y_top * 0.94,
        _ascii_safe_label("핵심 일조 구간 (09:00 ~ 15:00)", has_korean_font),
        ha="center",
        va="top",
        fontsize=8.0,
        color="#0369a1",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ffffff", edgecolor="#bae6fd", linewidth=0.9, alpha=0.96),
    )

    annotated_xs: list[float] = []

    def _place_callout(
        x_pt: float,
        y_pt: float,
        txt: str,
        col: str,
        y_off_pts: float,
        x_off_pts: float = 0.0,
        ha_align: str = "center",
        bg_col: str = "#ffffff",
    ) -> None:
        ax.scatter(
            [x_pt], [y_pt],
            color=col, s=46, zorder=5,
            edgecolors="#ffffff", linewidths=1.6,
        )
        ax.annotate(
            txt,
            xy=(x_pt, y_pt),
            xytext=(x_off_pts, y_off_pts),
            textcoords="offset points",
            ha=ha_align,
            va="bottom" if y_off_pts >= 0 else "top",
            fontsize=7.4,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=bg_col, edgecolor=col, linewidth=1.0, alpha=0.97),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, mutation_scale=8, shrinkA=0, shrinkB=4),
            zorder=6,
        )

    def _edge_x_offset(x_pt: float) -> tuple[float, str]:
        if x_pt - x_min < 2.2:
            return (12.0, "left")
        if x_max - x_pt < 2.2:
            return (-12.0, "right")
        return (0.0, "center")

    if max_y > 1e-3:
        idx_pa = max(range(len(rows)), key=lambda i: ra[i])
        idx_pb = max(range(len(rows)), key=lambda i: rb[i])
        same_peak_x = abs(hrs[idx_pa] - hrs[idx_pb]) < 1.2
        if ra[idx_pa] > 1e-3:
            xa_off, xa_ha = _edge_x_offset(hrs[idx_pa])
            ya_off = 16.0 if (not same_peak_x or ra[idx_pa] >= rb[idx_pb]) else 4.0
            if same_peak_x and ra[idx_pa] < rb[idx_pb]:
                xa_off = 24.0 if hrs[idx_pa] < 12.0 else -24.0
                xa_ha = "left" if xa_off > 0 else "right"
            _place_callout(
                hrs[idx_pa],
                ra[idx_pa],
                f"{_ascii_safe_label('A 최대', has_korean_font)} {rows[idx_pa]['time_str']} · {ra[idx_pa]:.1f}%",
                col_a,
                ya_off,
                x_off_pts=xa_off,
                ha_align=xa_ha,
                bg_col="#ecfdf5",
            )
            annotated_xs.append(hrs[idx_pa])
        if rb[idx_pb] > 1e-3:
            xb_off, xb_ha = _edge_x_offset(hrs[idx_pb])
            yb_off = 16.0
            if same_peak_x and ra[idx_pa] > 1e-3:
                if rb[idx_pb] >= ra[idx_pa]:
                    yb_off = 18.0
                else:
                    yb_off = 2.0
                    xb_off = 24.0 if hrs[idx_pb] < 12.0 else -24.0
                    xb_ha = "left" if xb_off > 0 else "right"
            _place_callout(
                hrs[idx_pb],
                rb[idx_pb],
                f"{_ascii_safe_label('B 최대', has_korean_font)} {rows[idx_pb]['time_str']} · {rb[idx_pb]:.1f}%",
                col_b,
                yb_off,
                x_off_pts=xb_off,
                ha_align=xb_ha,
                bg_col="#fff7ed",
            )
            annotated_xs.append(hrs[idx_pb])

        for ref_h, ref_lbl in ((6.0, "06:00"), (9.0, "09:00"), (12.0, "12:00"), (15.0, "15:00")):
            nearest_i = min(range(len(rows)), key=lambda i: abs(hrs[i] - ref_h))
            if abs(hrs[nearest_i] - ref_h) > 0.35:
                continue
            if any(abs(hrs[nearest_i] - ax_x) < 0.85 for ax_x in annotated_xs):
                continue
            va, vb = ra[nearest_i], rb[nearest_i]
            top_v = max(va, vb)
            if ref_h in (6.0, 9.0, 12.0) or top_v >= 0.5:
                xr_off, xr_ha = _edge_x_offset(hrs[nearest_i])
                y_off = 16.0 if top_v < y_top * 0.65 else 10.0
                _place_callout(
                    hrs[nearest_i],
                    top_v,
                    f"{ref_lbl}\nA {va:.1f}% · B {vb:.1f}%",
                    "#0f172a",
                    y_off,
                    x_off_pts=xr_off,
                    ha_align=xr_ha,
                    bg_col="#f8fafc",
                )
                annotated_xs.append(hrs[nearest_i])
    else:
        ax.text(
            0.5,
            0.48,
            _ascii_safe_label("선택일 전 시간대 재배구역 음영 미발생 (0.0%)", has_korean_font),
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#059669",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.0, y_top)
    tick_hours = [h for h in range(int(x_min), int(x_max) + 1) if h % 2 == 0 or h in (6, 9, 12, 15, 18)]
    ax.set_xticks(sorted(set(tick_hours)))
    ax.set_xticklabels([f"{h:02d}:00" for h in sorted(set(tick_hours))], fontsize=8.0)
    ax.set_ylabel(_ascii_safe_label("음영률 (%)", has_korean_font), fontsize=8.6, fontweight="bold", color="#334155")
    ax.set_xlabel(_ascii_safe_label("현지 시각", has_korean_font), fontsize=8.4, fontweight="bold", color="#334155")
    ax.set_title(
        f"{_ascii_safe_label(target_label, has_korean_font)} ({target_date.isoformat()}) — {_ascii_safe_label('시간대별 A·B 구역 음영률 변화 (%)', has_korean_font)}",
        fontsize=10.0,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax.grid(True, linestyle="--", alpha=0.32, color="#cbd5e1")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.015, 1.0),
        ncol=1,
        fontsize=8.3,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        borderaxespad=0.0,
    )
    ax.tick_params(labelsize=8.0, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    return _fig_to_b64_png(fig, dpi=155)


def build_solar_html_report_bytes(
    cfg: SolarSiteConfig,
    report_title: str,
    source_name: str,
    seasonal_data: dict[str, Any],
    annual_data: dict[str, Any],
    has_korean_font: bool = True,
    selected_date: date | None = None,
    selected_time_str: str | None = None,
    plan_meta: dict[str, Any] | None = None,
) -> bytes:
    """
    브라우저 전용 인터랙티브 3D 뷰어(.no-print) + A4 세로 3쪽 인쇄/PDF 대응 리포트 HTML 바이트를 생성합니다.
    - 화면 전용: Plotly 3D 온실·관리동·태양 궤적·실시간 그림자 뷰어 (마우스 회전·확대·호버·태양 드래그·시각 슬라이더)
    - Page 1 (01/03): 온실 배치와 재배면적 요약 (A-000 DXF 연동 3D 입체 배치도 N↑ + 면적 KPI 카드 + 구역 비교표 + 배치 요약)
    - Page 2 (02/03): 절기별 누적 음영과 최대 음영 시각 (공통 0~180분+ 범례 + 2×2 0.5m 히트맵 + A/B 최대 음영 + 90% 시간대 요약)
    - Page 3 (03/03): 시간대별 음영률 그래프(A/B 구분·핵심 라벨) + 연간 비교(09~15시) + 입력 기준과 계산 방법 2열 그리드
    """
    geom = compute_site_rectangles(cfg)
    kst = timezone(timedelta(hours=9))
    generated_at = datetime.now(kst).strftime("%Y-%m-%d %H:%M (KST)")
    title_clean = str(report_title or "").strip() or cfg.project_name or "3D 일영 분석 리포트"
    tz_sign = "+" if cfg.tz_offset >= 0 else ""

    summer_dt = date(cfg.analysis_year, 6, 21)
    chart_date = selected_date if isinstance(selected_date, date) else summer_dt
    season_label_by_md = {(mo, dy): s_lbl for _k, s_lbl, mo, dy in SEASON_PRESETS}
    chart_date_label = season_label_by_md.get((chart_date.month, chart_date.day), f"선택일 {chart_date.strftime('%m.%d')}")

    init_min = 600.0
    if selected_time_str and ":" in str(selected_time_str):
        try:
            hh_v, mm_v = map(int, str(selected_time_str).strip().split(":"))
            init_min = float(hh_v * 60 + mm_v)
        except Exception:
            init_min = 600.0

    # 0) 브라우저 전용 3D 인터랙티브 뷰어 페이로드 (4대 절기 춘분·하지·추분·동지 + 선택일 즉시 전환 지원)
    viewer_day_datasets: dict[str, Any] = {}
    viewer_day_buttons: list[tuple[str, str]] = []
    init_day_key: str | None = None
    viewer_payload: dict[str, Any] | None = None

    for s_key, s_lbl, mo, dy in SEASON_PRESETS:
        dt_s = date(cfg.analysis_year, mo, dy)
        p_s = compute_cached_solar_3d_day_payload(
            cfg.cache_key(), cfg, dt_s.isoformat(), step_min=10, height_px=520
        )
        viewer_day_datasets[s_key] = {
            "key": s_key,
            "label": s_lbl,
            "date_iso": dt_s.isoformat(),
            "sunrise_str": p_s["sunrise_str"],
            "noon_str": p_s["noon_str"],
            "sunset_str": p_s["sunset_str"],
            "solar_arc": p_s["solar_arc"],
            "snapshots": p_s["snapshots"],
        }
        viewer_day_buttons.append((s_key, s_lbl))
        if dt_s == chart_date:
            init_day_key = s_key
            viewer_payload = p_s

    if init_day_key is None or viewer_payload is None:
        init_day_key = "custom"
        viewer_payload = compute_cached_solar_3d_day_payload(
            cfg.cache_key(), cfg, chart_date.isoformat(), step_min=10, height_px=520
        )
        custom_lbl = f"선택일 ({chart_date.strftime('%m-%d')})"
        viewer_day_datasets[init_day_key] = {
            "key": init_day_key,
            "label": custom_lbl,
            "date_iso": chart_date.isoformat(),
            "sunrise_str": viewer_payload["sunrise_str"],
            "noon_str": viewer_payload["noon_str"],
            "sunset_str": viewer_payload["sunset_str"],
            "solar_arc": viewer_payload["solar_arc"],
            "snapshots": viewer_payload["snapshots"],
        }
        viewer_day_buttons.append((init_day_key, custom_lbl))

    season_preset_btns_html = "".join(
        f'<button type="button" class="season-preset-btn{" is-active" if dk == init_day_key else ""}" '
        f'data-day-key="{html.escape(dk)}" aria-pressed="{"true" if dk == init_day_key else "false"}">'
        f'{html.escape(dlbl)}</button>'
        for dk, dlbl in viewer_day_buttons
    )

    init_snap_idx = _find_nearest_snapshot_index(viewer_payload["snapshots"], init_min)
    init_snap = viewer_payload["snapshots"][init_snap_idx]
    max_snap_idx = max(0, len(viewer_payload["snapshots"]) - 1)
    viewer_script_js = _build_solar_3d_interactive_script_js(
        viewer_payload,
        init_snap_idx,
        viewer_dom_id="solar-3d-viewer",
        day_datasets=viewer_day_datasets,
        init_day_key=init_day_key,
    )
    viewer_legend_html = _build_solar_3d_legend_html(cfg, chart_date.isoformat())

    # 1) Page 1 A-000 DXF 참조 3D 입체 배치도 PNG & 면적/연간 구역 통계
    layout_b64 = _render_report_layout_png_b64(cfg, geom, has_korean_font, plan_meta=plan_meta)
    layout_badge_txt = "A-000 DXF 연동 3D 조감" if isinstance(plan_meta, dict) and bool(plan_meta) else "3D 입체 조감"
    ak = annual_data["annual_kpis"]
    gh_total_m2 = float(cfg.w_site * cfg.l_site)
    area_a_m2 = float(geom["area_a"])
    area_b_m2 = float(geom["area_b"])
    net_crop_m2 = float(geom["area_total"])
    corridor_m2 = max(0.0, gh_total_m2 - net_crop_m2)
    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    mgmt_w_actual = abs(mx1 - mx0)
    mgmt_l_actual = abs(my1 - my0)
    mgmt_area_m2 = mgmt_w_actual * mgmt_l_actual
    site_total_m2 = gh_total_m2 + mgmt_area_m2

    # 면적 비중(%) 및 표 인라인 데이터 바 비율 산출
    denom_site = max(site_total_m2, 1.0)
    gh_share_pct = min(100.0, (gh_total_m2 / denom_site) * 100.0)
    net_share_pct = min(100.0, (net_crop_m2 / denom_site) * 100.0)
    mgmt_share_pct = min(100.0, (mgmt_area_m2 / denom_site) * 100.0)
    corr_share_pct = max(0.0, min(100.0, (corridor_m2 / denom_site) * 100.0))
    za_share_pct = min(100.0, (area_a_m2 / denom_site) * 100.0)
    zb_share_pct = min(100.0, (area_b_m2 / denom_site) * 100.0)

    za_x0, za_y0, za_x1, za_y1 = geom["zone_a"]
    zb_x0, zb_y0, zb_x1, zb_y1 = geom["zone_b"]
    za_w, za_l = za_x1 - za_x0, za_y1 - za_y0
    zb_w, zb_l = zb_x1 - zb_x0, zb_y1 - zb_y0

    ann_min_a = float(ak.get("annual_avg_shadow_min_a", ak["annual_avg_shadow_min_per_day"]))
    ann_min_b = float(ak.get("annual_avg_shadow_min_b", ak["annual_avg_shadow_min_per_day"]))
    ann_min_tot = float(ak["annual_avg_shadow_min_per_day"])
    ann_core_a = float(ak.get("annual_core_09_15_avg_ratio_a_pct", ak["annual_core_09_15_avg_ratio_pct"]))
    ann_core_b = float(ak.get("annual_core_09_15_avg_ratio_b_pct", ak["annual_core_09_15_avg_ratio_pct"]))
    ann_core_tot = float(ak["annual_core_09_15_avg_ratio_pct"])

    max_ann_bar = max(ann_min_a, ann_min_b, ann_min_tot, 1.0)
    bar_pct_a = min(100.0, (ann_min_a / max_ann_bar) * 100.0) if ann_min_a > 0 else 0.0
    bar_pct_b = min(100.0, (ann_min_b / max_ann_bar) * 100.0) if ann_min_b > 0 else 0.0
    bar_pct_tot = min(100.0, (ann_min_tot / max_ann_bar) * 100.0) if ann_min_tot > 0 else 0.0

    max_core_bar = max(ann_core_a, ann_core_b, ann_core_tot, 1.0)
    core_bar_a = min(100.0, (ann_core_a / max_core_bar) * 100.0) if ann_core_a > 0 else 0.0
    core_bar_b = min(100.0, (ann_core_b / max_core_bar) * 100.0) if ann_core_b > 0 else 0.0
    core_bar_tot = min(100.0, (ann_core_tot / max_core_bar) * 100.0) if ann_core_tot > 0 else 0.0

    side_kr = MGMT_SIDE_KR.get(cfg.mgmt_side, cfg.mgmt_side)
    align_kr = MGMT_ALIGN_KR.get(cfg.mgmt_align, cfg.mgmt_align)

    diff_min = abs(ann_min_a - ann_min_b)
    if ann_min_tot < 0.5:
        layout_summary_txt = (
            f"관리동이 재배동의 <strong>{html.escape(side_kr)}</strong> ({html.escape(align_kr)})에 배치되어 있어 "
            f"연간 하루 평균 음영 시간이 <strong>{ann_min_tot:.1f}분/일</strong>(09~15시 평균 {ann_core_tot:.2f}%)로 매우 적으며, "
            f"A·B 두 재배구역 모두 일조 간섭이 사실상 없는 유리한 배치입니다."
        )
    elif diff_min < 1.0:
        layout_summary_txt = (
            f"관리동({html.escape(side_kr)} · {html.escape(align_kr)})에 의한 연간 하루 평균 음영 시간은 "
            f"A 구역 <strong>{ann_min_a:.1f}분/일</strong>, B 구역 <strong>{ann_min_b:.1f}분/일</strong>로 "
            f"두 구역 간 음영 편차가 {diff_min:.1f}분 이내로 비교적 균등하게 분포합니다."
        )
    else:
        heavier = "A 구역(하부)" if ann_min_a > ann_min_b else "B 구역(상부)"
        lighter = "B 구역(상부)" if ann_min_a > ann_min_b else "A 구역(하부)"
        h_val = max(ann_min_a, ann_min_b)
        l_val = min(ann_min_a, ann_min_b)
        layout_summary_txt = (
            f"관리동이 <strong>{html.escape(side_kr)}</strong> ({html.escape(align_kr)})에 위치함에 따라 "
            f"관리동 인접 측인 <strong>{heavier}</strong>의 연간 하루 평균 음영 시간이 <strong>{h_val:.1f}분/일</strong>로, "
            f"<strong>{lighter}</strong>({l_val:.1f}분/일) 대비 하루 평균 <strong>{diff_min:.1f}분</strong> 더 많은 음영 영향을 받습니다."
        )

    # 2) Page 2 절기별 4장 0.5m 격자 누적 음영 히트맵 & A/B 최대 음영 컬러 칩·90% 시간대 요약
    season_cards_html: list[str] = []
    peak90_clauses: list[str] = []
    short_season_names = {
        "vernal": "춘분 (03.21)",
        "summer": "하지 (06.21)",
        "autumnal": "추분 (09.23)",
        "winter": "동지 (12.22)",
    }

    for s_key, s_lbl, mo, dy in SEASON_PRESETS:
        dt_s = date(cfg.analysis_year, mo, dy)
        s_title = short_season_names.get(s_key, s_lbl)
        hm = compute_daily_heatmap_grid(cfg.cache_key(), cfg, dt_s.isoformat(), grid_step_m=0.5, time_step_min=5)
        hm_b64 = _render_single_season_heatmap_png_b64(cfg, geom, hm, has_korean_font)

        s_entry = seasonal_data["series_map"][s_key]["result"]
        eph_s = s_entry["ephemeris"]
        pa_t = str(s_entry.get("peak_a_time_str", "-"))
        pa_area = float(s_entry.get("peak_a_area_m2", 0.0))
        pa_ratio = float(s_entry.get("peak_a_ratio_pct", 0.0))
        pb_t = str(s_entry.get("peak_b_time_str", "-"))
        pb_area = float(s_entry.get("peak_b_area_m2", 0.0))
        pb_ratio = float(s_entry.get("peak_b_ratio_pct", 0.0))
        p90_str = str(s_entry.get("peak90_window_str", "음영 없음"))

        if pa_area > 1e-3:
            pa_chip_body = (
                f'<span class="chip-time">{html.escape(pa_t)}</span>'
                f'<span class="chip-area">{pa_area:,.1f} ㎡</span>'
                f'<span class="chip-pct">{pa_ratio:.2f}%</span>'
            )
        else:
            pa_chip_body = '<span class="chip-none">음영 없음 · 0.0 ㎡ (0.00%)</span>'

        if pb_area > 1e-3:
            pb_chip_body = (
                f'<span class="chip-time">{html.escape(pb_t)}</span>'
                f'<span class="chip-area">{pb_area:,.1f} ㎡</span>'
                f'<span class="chip-pct">{pb_ratio:.2f}%</span>'
            )
        else:
            pb_chip_body = '<span class="chip-none">음영 없음 · 0.0 ㎡ (0.00%)</span>'

        peak90_clauses.append(f"<strong>{html.escape(s_title)}</strong> {html.escape(p90_str)}")

        season_cards_html.append(
            f"""
            <div class="season-card">
              <div class="season-head">
                <span class="season-name">{html.escape(s_title)}</span>
                <span class="season-eph">일출 {html.escape(eph_s['sunrise_str'])} · 남중 {html.escape(eph_s['noon_str'])} ({eph_s['max_elev_corr']:.1f}°) · 일몰 {html.escape(eph_s['sunset_str'])}</span>
              </div>
              <div class="season-img-wrap">
                <img src="data:image/png;base64,{hm_b64}" alt="{html.escape(s_title)} 누적 음영 히트맵" />
              </div>
              <div class="season-chips">
                <div class="peak-chip chip-a">
                  <span class="chip-tag tag-a">A 구역 최대</span>
                  <div class="chip-vals">{pa_chip_body}</div>
                </div>
                <div class="peak-chip chip-b">
                  <span class="chip-tag tag-b">B 구역 최대</span>
                  <div class="chip-vals">{pb_chip_body}</div>
                </div>
              </div>
            </div>
            """
        )

    peak90_summary_html = (
        "<strong>최대 음영 면적의 90% 이상 가려지는 집중 음영 시간대:</strong> "
        + " &nbsp;|&nbsp; ".join(peak90_clauses)
        + " &nbsp;(일일 음영 면적이 최대치의 90% 이상 유지되는 구간 기준)"
    )

    # 3) Page 3 선택일(기본 하지) 시간대별 음영률(%) 그래프
    chart_day_series = compute_cached_day_series(cfg.cache_key(), cfg, chart_date.isoformat(), step_min=10)
    hourly_ab_b64 = _render_report_hourly_ab_png_b64(chart_day_series, chart_date, chart_date_label, has_korean_font)
    init_sky_bg = str(init_snap.get("sky_bg") or "#f0f9ff")

    # 간결한 기하 SVG 미니 아이콘 (KPI 카드용)
    ico_site = '<svg class="kpi-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="2" width="12" height="12" rx="2"/><path d="M2 8h12M8 2v12"/></svg>'
    ico_gh = '<svg class="kpi-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M2 13V7l3-3 3 3 3-3 3 3v6H2z"/></svg>'
    ico_leaf = '<svg class="kpi-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M3 13C3 7.5 7 3.5 13 3c-.5 6-4.5 10-10 10z"/><path d="M3 13l5-5"/></svg>'
    ico_mgmt = '<svg class="kpi-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M2.5 13.5V6L8 2.5 13.5 6v7.5h-11z"/><path d="M6.5 13.5v-4h3v4"/></svg>'
    ico_za = '<svg class="kpi-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="8" width="12" height="5.5" rx="1.2"/><rect x="2" y="2.5" width="12" height="3.5" rx="1" stroke-dasharray="2 1.5" opacity="0.55"/></svg>'
    ico_zb = '<svg class="kpi-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="2.5" width="12" height="5.5" rx="1.2"/><rect x="2" y="10" width="12" height="3.5" rx="1" stroke-dasharray="2 1.5" opacity="0.55"/></svg>'

    doc_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title_clean)} — 3D 일영 분석 리포트</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
  <style>
    :root {{
      --navy: #0f172a;
      --navy-mid: #1e293b;
      --emerald: #059669;
      --emerald-dark: #047857;
      --emerald-soft: #ecfdf5;
      --emerald-border: #a7f3d0;
      --orange: #ea580c;
      --orange-dark: #c2410c;
      --orange-soft: #fff7ed;
      --orange-border: #fed7aa;
      --amber: #f59e0b;
      --surface: #ffffff;
      --surface-subtle: #f8fafc;
      --canvas: #eef2f6;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text-main: #0f172a;
      --text-sub: #475569;
      --text-muted: #64748b;
    }}
    @page {{
      size: A4 portrait;
      margin: 10mm 10mm 10mm 10mm;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 0;
      background: var(--canvas);
      color: var(--text-main);
      font-family: "Pretendard", "Plus Jakarta Sans", "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
      font-size: 11.5px;
      line-height: 1.44;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }}

    /* 상단 화면 전용 툴바 */
    .screen-toolbar {{
      position: sticky;
      top: 0;
      z-index: 50;
      background: linear-gradient(90deg, #0f172a 0%, #1e293b 70%, #0f2937 100%);
      color: #f8fafc;
      padding: 11px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
      box-shadow: 0 4px 16px rgba(15, 23, 42, 0.2);
    }}
    .toolbar-left {{
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .toolbar-title {{
      font-size: 13.2px;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: #ffffff;
    }}
    .toolbar-hint {{
      font-size: 11px;
      color: #94a3b8;
    }}
    .print-btn {{
      padding: 8px 18px;
      border: 1px solid rgba(255, 255, 255, 0.14);
      border-radius: 8px;
      background: linear-gradient(135deg, #059669 0%, #047857 100%);
      color: #ffffff;
      font-size: 12.2px;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 2px 8px rgba(5, 150, 105, 0.35);
      transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    .print-btn:hover {{
      transform: translateY(-1px);
      box-shadow: 0 4px 12px rgba(5, 150, 105, 0.45);
    }}

    .doc-container {{
      max-width: 794px;
      margin: 18px auto 38px auto;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 22px;
    }}

    /* 화면 전용 인터랙티브 3D 섹션 */
    .screen-3d-section {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 20px 18px 20px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 10px 28px -10px rgba(15, 23, 42, 0.1);
    }}
    .viewer-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 10px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
    }}
    .viewer-heading {{
      font-size: 15px;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: var(--navy);
    }}
    .viewer-sub {{
      font-size: 11.2px;
      color: var(--text-sub);
      margin-top: 3px;
    }}
    .cam-btns {{
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      align-items: center;
    }}
    .cam-btn {{
      padding: 6px 11px;
      border: 1px solid var(--border-strong);
      border-radius: 8px;
      background: var(--surface-subtle);
      color: var(--navy);
      font-size: 11px;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .cam-btn:hover {{
      background: #f1f5f9;
      border-color: #94a3b8;
    }}
    .cam-btn.sun-btn {{
      background: var(--orange-soft);
      color: var(--orange-dark);
      border-color: #fb923c;
    }}
    .cam-btn.sun-btn:hover {{
      background: #ffedd5;
    }}
    .season-preset-bar {{
      display: grid;
      grid-template-columns: repeat({len(viewer_day_buttons)}, minmax(0, 1fr)) auto;
      gap: 8px;
      align-items: center;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 7px 9px;
      margin-bottom: 10px;
    }}
    .season-preset-btn {{
      padding: 7px 10px;
      border: 1px solid var(--border-strong);
      border-radius: 8px;
      background: #ffffff;
      color: var(--navy);
      font-size: 11.6px;
      font-weight: 700;
      cursor: pointer;
      text-align: center;
      transition: all 0.15s ease;
      white-space: nowrap;
    }}
    .season-preset-btn:hover {{
      background: #f1f5f9;
      border-color: #64748b;
    }}
    .season-preset-btn.is-active {{
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
      color: #ffffff;
      border-color: #0f172a;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.22);
    }}
    .season-date-chip {{
      padding: 7px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      color: var(--text-sub);
      font-size: 11.4px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    .viewer-action-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }}
    .drag-badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      font-weight: 700;
      color: var(--text-sub);
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 5px 11px;
      transition: all 0.15s ease;
    }}
    .slider-panel {{
      flex: 1 1 360px;
      display: flex;
      align-items: center;
      gap: 12px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 7px 14px;
    }}
    .slider-panel label {{
      font-size: 11.8px;
      font-weight: 800;
      color: var(--navy);
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }}
    .slider-panel input[type="range"] {{
      flex: 1;
      accent-color: var(--orange);
      cursor: pointer;
    }}

    /* 실시간 4분할 KPI 미니 카드 */
    .live-kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 9px;
      margin-bottom: 10px;
    }}
    .live-kpi-card {{
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-top: 3px solid var(--navy);
      border-radius: 10px;
      padding: 8px 12px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .live-kpi-card.kpi-sun {{ border-top-color: var(--orange); background: linear-gradient(180deg, #fff7ed 0%, #ffffff 62%); }}
    .live-kpi-card.kpi-tot {{ border-top-color: var(--navy); background: linear-gradient(180deg, #f1f5f9 0%, #ffffff 62%); }}
    .live-kpi-card.kpi-ab {{ border-top-color: var(--emerald); background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 62%); }}
    .live-kpi-card.kpi-reach {{ border-top-color: #0284c7; background: linear-gradient(180deg, #f0f9ff 0%, #ffffff 62%); }}
    .lk-label {{
      font-size: 9.4px;
      font-weight: 700;
      color: var(--text-muted);
      letter-spacing: -0.01em;
    }}
    .lk-value {{
      font-size: 12.1px;
      font-weight: 800;
      color: var(--navy);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .live-kpi-card.kpi-sun .lk-value {{ color: var(--orange-dark); }}
    .live-kpi-card.kpi-ab .lk-value {{ color: var(--emerald-dark); }}

    .viewer-live-title {{
      font-size: 12px;
      font-weight: 700;
      color: var(--navy-mid);
      padding: 2px 2px 6px 2px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    #solar-3d-viewer {{
      width: 100%;
      height: 520px;
      border: 1px solid var(--border-strong);
      border-radius: 10px;
      background: {init_sky_bg};
      transition: background-color 0.25s ease;
      touch-action: none;
    }}
    .solar-legend-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px 14px;
      margin-top: 8px;
      padding: 7px 12px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 10px;
      font-size: 10.6px;
      color: #334155;
      line-height: 1.3;
    }}
    .lg-item {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      white-space: nowrap;
    }}
    .lg-box {{
      width: 11px;
      height: 9px;
      border-radius: 2.5px;
      border: 1px solid rgba(15, 23, 42, 0.2);
      display: inline-block;
      flex-shrink: 0;
    }}
    .lg-line {{
      width: 15px;
      height: 2.5px;
      border-radius: 2px;
      display: inline-block;
      flex-shrink: 0;
    }}
    .lg-dash {{
      width: 15px;
      height: 0;
      border-top: 2px dashed #f59e0b;
      display: inline-block;
      flex-shrink: 0;
    }}
    .lg-dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      border: 2px solid #b45309;
      display: inline-block;
      flex-shrink: 0;
    }}

    /* ================================================================== */
    /* A4 세로(portrait) 3쪽 엔지니어링 보고서 (SMART FARM ENGINEERING)    */
    /* ================================================================== */
    .report-page {{
      width: 100%;
      min-height: 277mm;
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 4px;
      padding: 14px 16px;
      box-sizing: border-box;
      box-shadow: 0 2px 14px rgba(15, 23, 42, 0.08);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}

    /* 공통 화이트 헤더 + 2px #1e3a8a 구분선 */
    .sfe-header {{
      border-bottom: 2px solid #1e3a8a;
      padding-bottom: 6px;
      margin-bottom: 5px;
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
    }}
    .sfe-header-left {{
      flex: 1 1 auto;
      min-width: 0;
    }}
    .sfe-eyebrow {{
      font-size: 9.2px;
      font-weight: 700;
      color: #1e3a8a;
      letter-spacing: 0.01em;
      margin-bottom: 2px;
    }}
    .sfe-title {{
      margin: 0;
      font-size: 18.5px;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: #0f172a;
      line-height: 1.2;
      padding: 1px 4px;
      margin-left: -4px;
      border-radius: 3px;
    }}
    .sfe-title[contenteditable="true"] {{ cursor: text; }}
    .sfe-title[contenteditable="true"]:hover {{ background: #eff6ff; }}
    .sfe-title[contenteditable="true"]:focus {{
      outline: none;
      background: #eff6ff;
      box-shadow: 0 0 0 1.5px #1e3a8a;
    }}
    .sfe-brand {{
      font-size: 12.2px;
      font-weight: 800;
      color: #1e3a8a;
      letter-spacing: 0.04em;
      white-space: nowrap;
      flex: 0 0 auto;
      padding-bottom: 2px;
    }}
    .sfe-meta-line {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 8.6px;
      color: #475569;
      margin-bottom: 8px;
      line-height: 1.35;
    }}
    .sfe-meta-line strong {{
      color: #0f172a;
      font-weight: 700;
    }}

    /* 공통 딥 네이비(#1e3a8a) 가로 섹션 제목 바 */
    .sec-bar {{
      background: #1e3a8a;
      color: #ffffff;
      font-weight: 700;
      font-size: 11.5px;
      padding: 5px 10px;
      border-radius: 3px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      line-height: 1.25;
      margin-bottom: 6px;
    }}
    .sec-meta {{
      font-size: 9px;
      font-weight: 500;
      color: #dbeafe;
      white-space: nowrap;
    }}

    .page-body {{
      flex: 1 1 auto;
      display: flex;
      flex-direction: column;
      gap: 9px;
    }}
    .sec-block {{
      display: flex;
      flex-direction: column;
    }}
    .page-footer {{
      border-top: 1px solid #cbd5e1;
      margin-top: 8px;
      padding-top: 5px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 8.8px;
      color: #64748b;
    }}
    .page-num {{
      font-weight: 800;
      color: #1e3a8a;
      font-size: 9.8px;
      font-variant-numeric: tabular-nums;
    }}

    /* Page 1 — 1. 3D 입체 배치도 (폭 100%, 높이 ~92mm) */
    .plan-box {{
      border: 1px solid #cbd5e1;
      border-radius: 3px;
      padding: 5px 8px;
      background: #ffffff;
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }}
    .plan-box img {{
      width: 100%;
      height: auto;
      max-height: 92mm;
      object-fit: contain;
      display: block;
      margin: 0 auto;
    }}

    /* Page 1 — 2. 시설 면적 및 구역 요약 (3열 × 2행 KPI 카드) */
    .kpi-stack {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 7px;
      align-content: stretch;
    }}
    .kpi-card {{
      border: 1px solid #bfdbfe;
      border-top: 2.5px solid #1e3a8a;
      border-radius: 3px;
      padding: 7px 9px;
      background: #ffffff;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 3px;
    }}
    .kpi-card.tone-navy {{ border-top-color: #1e3a8a; background: #f8fafc; }}
    .kpi-card.tone-teal {{ border-top-color: #0d9488; background: #ffffff; }}
    .kpi-card.tone-emerald {{ border-top-color: #059669; background: #ffffff; }}
    .kpi-card.tone-orange {{ border-top-color: #ea580c; background: #ffffff; }}
    .kpi-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 5px;
    }}
    .kpi-k-wrap {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      min-width: 0;
    }}
    .kpi-ico {{
      width: 12px;
      height: 12px;
      flex: 0 0 auto;
      color: #1e3a8a;
    }}
    .tone-teal .kpi-ico {{ color: #0f766e; }}
    .tone-emerald .kpi-ico {{ color: #059669; }}
    .tone-orange .kpi-ico {{ color: #ea580c; }}
    .kpi-k {{
      font-size: 9px;
      color: #334155;
      font-weight: 700;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .kpi-pct {{
      font-size: 8.8px;
      font-weight: 800;
      color: #1e3a8a;
      font-variant-numeric: tabular-nums;
      flex: 0 0 auto;
    }}
    .tone-emerald .kpi-pct {{ color: #047857; }}
    .tone-orange .kpi-pct {{ color: #c2410c; }}
    .tone-teal .kpi-pct {{ color: #0f766e; }}
    .kpi-v {{
      font-size: 14.2px;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: #0f172a;
      line-height: 1.15;
      font-variant-numeric: tabular-nums;
    }}
    .tone-emerald .kpi-v {{ color: #047857; }}
    .tone-orange .kpi-v {{ color: #c2410c; }}
    .kpi-s {{
      font-size: 8.4px;
      color: #64748b;
      line-height: 1.28;
    }}
    .kpi-bar-track {{
      width: 100%;
      height: 4.5px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      display: flex;
      margin-top: 2px;
    }}
    .kpi-bar-fill {{
      height: 100%;
      border-radius: 999px;
    }}
    .kpi-bar-seg {{
      height: 100%;
    }}

    /* Page 1 — 3. 구역별 치수 · 면적 · 음영 비교표 (엔지니어링 border-collapse) */
    table.rep-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 9px;
      border: 1px solid #cbd5e1;
      background: #ffffff;
    }}
    table.rep-table th, table.rep-table td {{
      border: 1px solid #cbd5e1;
      padding: 5px 6.5px;
      text-align: left;
    }}
    table.rep-table th {{
      background: #eef2f9;
      color: #1e3a8a;
      font-weight: 800;
      font-size: 8.9px;
      white-space: nowrap;
    }}
    table.rep-table td.num, table.rep-table th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    table.rep-table tr.total-row td {{
      background: #f8fafc;
      font-weight: 700;
      color: #0f172a;
    }}
    .zone-marker {{
      display: inline-block;
      width: 7px;
      height: 7px;
      border-radius: 2px;
      margin-right: 5px;
      vertical-align: middle;
    }}
    .tbl-bar-cell {{
      display: inline-flex;
      align-items: center;
      justify-content: flex-end;
      gap: 5px;
      width: 100%;
    }}
    .tbl-bar-track {{
      width: 44px;
      height: 5.5px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      flex: 0 0 44px;
    }}
    .tbl-bar-fill {{
      height: 100%;
      border-radius: 999px;
    }}
    .tbl-bar-val {{
      min-width: 46px;
      text-align: right;
      font-weight: 700;
      white-space: nowrap;
    }}

    .summary-strip {{
      margin-top: 6px;
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      border-left: 3px solid #1e3a8a;
      border-radius: 3px;
      padding: 6px 10px;
      font-size: 9.2px;
      color: #1e293b;
      line-height: 1.44;
    }}
    .summary-strip strong {{ color: #1e3a8a; }}

    /* Page 2 — 1. 하루 누적 음영 범례 (가로 1줄) */
    .legend-bar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: nowrap;
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      border-radius: 3px;
      padding: 5px 10px;
      font-size: 9px;
      color: #334155;
    }}
    .legend-chips {{
      display: flex;
      align-items: center;
      gap: 10px;
      flex-shrink: 0;
    }}
    .chip-item {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-weight: 700;
      color: #0f172a;
      white-space: nowrap;
    }}
    .chip-swatch {{
      width: 13px;
      height: 9px;
      border-radius: 2px;
      border: 1px solid #334155;
      display: inline-block;
    }}
    .chip-swatch.mgmt-hatch {{
      background: repeating-linear-gradient(-45deg, #1e293b, #1e293b 3px, #475569 3px, #475569 4.5px);
      border-color: #0f172a;
    }}
    .colorbar-group {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex: 1 1 auto;
      min-width: 0;
    }}
    .colorbar-title {{
      font-weight: 800;
      color: #1e3a8a;
      white-space: nowrap;
    }}
    .colorbar-wrap {{
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .colorbar-grad {{
      height: 8.5px;
      border-radius: 999px;
      border: 1px solid #94a3b8;
      background: linear-gradient(90deg, #f8fafc 0%, #ccfbf1 3%, #5eead4 25%, #0d9488 50%, #0369a1 75%, #0f172a 100%);
    }}
    .colorbar-ticks {{
      display: flex;
      justify-content: space-between;
      font-size: 8.2px;
      font-weight: 700;
      color: #475569;
      font-variant-numeric: tabular-nums;
    }}

    /* Page 2 — 2. 절기별 누적 음영도 (2열 × 2행, max-height 62mm, 2줄 A/B 요약) */
    .season-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }}
    .season-card {{
      border: 1px solid #cbd5e1;
      border-radius: 3px;
      background: #ffffff;
      padding: 6px 8px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 5px;
    }}
    .season-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 4px;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 3px;
    }}
    .season-name {{
      font-size: 10.2px;
      font-weight: 800;
      color: #1e3a8a;
      white-space: nowrap;
    }}
    .season-eph {{
      font-size: 8px;
      color: #64748b;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    .season-img-wrap {{
      text-align: center;
      flex: 1 1 auto;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 0;
    }}
    .season-img-wrap img {{
      width: 100%;
      max-width: 100%;
      max-height: 62mm;
      height: auto;
      object-fit: contain;
      display: block;
      margin: 0 auto;
    }}
    .season-chips {{
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .peak-chip {{
      border-radius: 2px;
      padding: 3px 7px;
      display: flex;
      flex-direction: row;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    .peak-chip.chip-a {{
      background: #ecfdf5;
      border: 1px solid #a7f3d0;
      border-left: 3px solid #059669;
    }}
    .peak-chip.chip-b {{
      background: #fff7ed;
      border: 1px solid #fed7aa;
      border-left: 3px solid #ea580c;
    }}
    .chip-tag {{
      font-size: 8.3px;
      font-weight: 800;
      white-space: nowrap;
      flex: 0 0 auto;
    }}
    .tag-a {{ color: #047857; }}
    .tag-b {{ color: #c2410c; }}
    .chip-vals {{
      display: inline-flex;
      align-items: baseline;
      justify-content: flex-end;
      gap: 7px;
      font-size: 8.6px;
      color: #0f172a;
      white-space: nowrap;
    }}
    .chip-time {{ font-weight: 800; white-space: nowrap; }}
    .chip-area {{ color: #334155; font-size: 8.4px; white-space: nowrap; }}
    .chip-pct {{
      font-weight: 800;
      font-size: 8.5px;
      padding: 0 4px;
      border-radius: 2px;
      background: rgba(255, 255, 255, 0.9);
      white-space: nowrap;
    }}
    .chip-a .chip-pct {{ color: #047857; }}
    .chip-b .chip-pct {{ color: #c2410c; }}
    .chip-none {{ font-size: 8.3px; color: #64748b; white-space: nowrap; }}

    /* Page 3 — 1. 시간대별 음영률 그래프 (max-height: 92mm) */
    .chart-box {{
      border: 1px solid #cbd5e1;
      border-radius: 3px;
      padding: 6px 8px;
      background: #ffffff;
      text-align: center;
    }}
    .chart-box img {{
      width: 100%;
      max-width: 100%;
      max-height: 92mm;
      height: auto;
      object-fit: contain;
      display: block;
      margin: 0 auto;
    }}

    /* Page 3 — 2. 연간 비교 (09:00-15:00 평균) 단정한 요약 카드 바 */
    .annual-summary-box {{
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      border-radius: 3px;
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .ai-tiles {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
    }}
    .ai-tile {{
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-top: 2.5px solid #1e3a8a;
      border-radius: 3px;
      padding: 6px 9px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .ai-tile.tile-a {{ border-top-color: #059669; }}
    .ai-tile.tile-b {{ border-top-color: #ea580c; }}
    .ai-tile.tile-tot {{ border-top-color: #1e3a8a; }}
    .ai-tile-k {{
      font-size: 8.8px;
      font-weight: 700;
      color: #475569;
      white-space: nowrap;
    }}
    .ai-tile-v {{
      font-size: 16.5px;
      font-weight: 800;
      line-height: 1.12;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      color: #0f172a;
    }}
    .ai-tile.tile-a .ai-tile-v {{ color: #059669; }}
    .ai-tile.tile-b .ai-tile-v {{ color: #ea580c; }}
    .ai-tile.tile-tot .ai-tile-v {{ color: #1e3a8a; }}
    .ai-tile-bar {{
      width: 100%;
      height: 4px;
      border-radius: 999px;
      background: #e2e8f0;
      overflow: hidden;
      margin-top: 2px;
    }}
    .ai-tile-fill {{ height: 100%; border-radius: 999px; }}
    .annual-sub-strip {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px;
      font-size: 8.8px;
      color: #475569;
      border-top: 1px solid #e2e8f0;
      padding-top: 5px;
      font-variant-numeric: tabular-nums;
    }}
    .annual-sub-strip strong {{ color: #0f172a; }}

    /* Page 3 — 3. 입력 기준과 계산 방법 2열 엔지니어링 표 (항목 | 적용 기준) */
    table.spec-table {{
      width: 100%;
      border-collapse: collapse;
      border: 1px solid #cbd5e1;
      font-size: 8.9px;
      background: #ffffff;
    }}
    table.spec-table th, table.spec-table td {{
      border: 1px solid #cbd5e1;
      padding: 4.5px 8px;
      text-align: left;
      line-height: 1.38;
      vertical-align: top;
    }}
    table.spec-table thead th {{
      background: #eef2f9;
      color: #1e3a8a;
      font-weight: 800;
      font-size: 8.9px;
    }}
    table.spec-table td.spec-k {{
      width: 23%;
      background: #f8fafc;
      color: #1e3a8a;
      font-weight: 700;
      white-space: nowrap;
    }}
    table.spec-table td.spec-v {{
      width: 77%;
      color: #0f172a;
    }}
    table.spec-table tr.spec-group td {{
      background: #f1f5f9;
      color: #0f172a;
      font-weight: 800;
      font-size: 8.7px;
      padding: 3.5px 8px;
    }}

    @media print {{
      body {{ background: #ffffff; margin: 0; padding: 0; }}
      .no-print {{ display: none !important; }}
      .doc-container {{
        max-width: none;
        margin: 0;
        padding: 0;
        gap: 0;
      }}
      .report-page {{
        width: 100%;
        min-height: 277mm;
        max-height: 277mm;
        height: 277mm;
        background: #ffffff;
        margin: 0;
        padding: 14px 16px;
        box-sizing: border-box;
        border: none;
        border-radius: 0;
        box-shadow: none;
        overflow: hidden;
        page-break-after: always;
        break-after: page;
      }}
      .report-page:last-of-type {{
        page-break-after: auto;
        break-after: auto;
      }}
      .sfe-title[contenteditable="true"] {{
        background: transparent !important;
        box-shadow: none !important;
      }}
      .plan-box img {{ width: 100%; height: auto; max-height: 92mm; object-fit: contain; }}
      .season-img-wrap img {{ width: 100%; height: auto; max-height: 62mm; object-fit: contain; }}
      .chart-box img {{ width: 100%; height: auto; max-height: 92mm; object-fit: contain; }}
    }}
  </style>
</head>
<body>
  <!-- 화면 전용 상단 툴바 -->
  <div class="screen-toolbar no-print">
    <div class="toolbar-left">
      <div class="toolbar-title">스마트팜 온실 3D 일영 분석 리포트 · 인터랙티브 3D + A4 세로 3쪽 인쇄/PDF</div>
      <div class="toolbar-hint">Page 1 제목을 클릭하면 직접 수정할 수 있습니다 · 인쇄(Ctrl+P) 시 3D 뷰어는 자동 제외되고 A4 세로 3쪽 엔지니어링 보고서만 출력됩니다.</div>
    </div>
    <button type="button" class="print-btn" onclick="window.print()">인쇄 / PDF 저장 (Ctrl+P)</button>
  </div>

  <div class="doc-container">
    <!-- 화면(브라우저) 전용: 인터랙티브 3D 일영 뷰어 -->
    <section class="screen-3d-section no-print">
      <div class="viewer-top">
        <div>
          <div class="viewer-heading">인터랙티브 3D 일영 뷰어 (브라우저 전용 · 마우스 회전 · 확대 · 호버 · 태양 드래그)</div>
          <div class="viewer-sub">
            기준일: <strong id="viewer-date-label">{chart_date.isoformat()} ({html.escape(chart_date_label)})</strong> ·
            <span id="viewer-eph-label">일출 {html.escape(viewer_payload['sunrise_str'])} / 남중 {html.escape(viewer_payload['noon_str'])} / 일몰 {html.escape(viewer_payload['sunset_str'])}</span> ·
            관리동 {html.escape(side_kr)} ({cfg.mgmt_width_m:.1f}×{cfg.mgmt_length_m:.1f}m, H={cfg.mgmt_eave_h_m:.1f}~{cfg.mgmt_ridge_h_m:.1f}m)
          </div>
        </div>
        <div class="cam-btns">
          <button type="button" class="cam-btn sun-btn" id="btn-sun-drag-mode">☀ 태양 궤적 드래그 모드</button>
          <button type="button" class="cam-btn" id="btn-sun-play">▶ 재생</button>
          <button type="button" class="cam-btn" onclick="setSolarCam(0.94, -1.00, 0.66, -0.05)">등각 뷰</button>
          <button type="button" class="cam-btn" onclick="setSolarCam(0.01, -0.01, 1.85, 0.0)">상단 평면</button>
          <button type="button" class="cam-btn" onclick="setSolarCam(0.0, -1.38, 0.36, -0.04)">남측 정면</button>
          <button type="button" class="cam-btn" onclick="setSolarCam(1.38, 0.0, 0.36, -0.04)">동측 측면</button>
        </div>
      </div>

      <div class="season-preset-bar" role="group" aria-label="절기별 태양 궤적 선택">
        {season_preset_btns_html}
        <span class="season-date-chip" id="viewer-date-chip">{chart_date.strftime('%Y / %m / %d')}</span>
      </div>

      <div class="viewer-action-row">
        <span class="drag-badge" id="sun-drag-badge">태양(☀)을 잡아 궤적을 따라 드래그하거나 궤적을 클릭하세요</span>
        <div class="slider-panel">
          <label for="solar-time-range">☀ 시각 이동 (<span id="lbl-cur-time">{html.escape(init_snap['time_str'])}</span>)</label>
          <input type="range" id="solar-time-range" min="0" max="{max_snap_idx}" step="1" value="{init_snap_idx}" />
        </div>
      </div>

      <div class="live-kpi-grid" id="solar-live-metrics">
        <div class="live-kpi-card kpi-sun">
          <span class="lk-label">태양 고도 · 방위각</span>
          <strong class="lk-value" id="m-sun">{init_snap['elev_corr']:.1f}° / {init_snap['az_deg']:.1f}°</strong>
        </div>
        <div class="live-kpi-card kpi-tot">
          <span class="lk-label">전체 음영 면적 (음영률)</span>
          <strong class="lk-value" id="m-tot">{init_snap['area_total']:,.1f} ㎡ ({init_snap['ratio_total']:.2f}%)</strong>
        </div>
        <div class="live-kpi-card kpi-ab">
          <span class="lk-label">재배구역 A / B 음영</span>
          <strong class="lk-value" id="m-ab">{init_snap['area_a']:,.1f} / {init_snap['area_b']:,.1f} ㎡</strong>
        </div>
        <div class="live-kpi-card kpi-reach">
          <span class="lk-label">최대 그림자 도달 거리</span>
          <strong class="lk-value" id="m-reach">{init_snap['max_reach']:.1f} m</strong>
        </div>
      </div>

      <div class="viewer-live-title" id="solar-viewer-title">{html.escape(init_snap['title'])}</div>
      <div id="solar-3d-viewer"></div>
      {viewer_legend_html}
    </section>

    <!-- ================================================================== -->
    <!-- PAGE 1 / 03 : 온실 배치와 재배면적 요약 (A4 세로 1열 스택)           -->
    <!-- ================================================================== -->
    <section class="report-page" id="page-1">
      <div>
        <header class="sfe-header">
          <div class="sfe-header-left">
            <div class="sfe-eyebrow">3D 일영 분석 및 배치 검토</div>
            <h1 class="sfe-title" id="solar-report-title" contenteditable="true" spellcheck="false" title="클릭하여 리포트 제목을 직접 수정할 수 있습니다">{html.escape(title_clean)}</h1>
          </div>
          <div class="sfe-brand">SMART FARM ENGINEERING</div>
        </header>
        <div class="sfe-meta-line">
          <span><strong>부지 위치:</strong> 위도 {cfg.lat:.4f}°, 경도 {cfg.lon:.4f}° (UTC{tz_sign}{cfg.tz_offset:g}) · <strong>장축 방위각:</strong> {cfg.axis_deg:.1f}° · <strong>분석 연도:</strong> {cfg.analysis_year}년</span>
          <span>원본: {html.escape(source_name)} · 작성일: {html.escape(generated_at)}</span>
        </div>

        <div class="page-body">
          <div class="sec-block">
            <div class="sec-bar">
              <span>1. 부지 전체 3D 입체 배치도 (SITE LAYOUT)</span>
              <span class="sec-meta">{html.escape(layout_badge_txt)} · 진북 N↑</span>
            </div>
            <div class="plan-box">
              <img src="data:image/png;base64,{layout_b64}" alt="온실 3D 입체 배치도" />
            </div>
          </div>

          <div class="sec-block">
            <div class="sec-bar">
              <span>2. 시설 면적 및 구역 요약 (AREA SUMMARY)</span>
              <span class="sec-meta">총 시설 {site_total_m2:,.0f}㎡ · 순재배 {net_share_pct:.0f}%</span>
            </div>
            <div class="kpi-stack">
              <div class="kpi-card tone-navy">
                <div class="kpi-head">
                  <span class="kpi-k-wrap">{ico_site}<span class="kpi-k">총 시설 면적 (전체)</span></span>
                  <span class="kpi-pct">100%</span>
                </div>
                <div class="kpi-v">{site_total_m2:,.0f} ㎡</div>
                <div class="kpi-s">약 {_m2_to_pyeong(site_total_m2):,.1f} 평 · 순재배 {net_share_pct:.0f}% · 관리동 {mgmt_share_pct:.0f}% · 복도 {corr_share_pct:.0f}%</div>
                <div class="kpi-bar-track">
                  <div class="kpi-bar-seg" style="width:{net_share_pct:.1f}%;background:#059669;"></div>
                  <div class="kpi-bar-seg" style="width:{mgmt_share_pct:.1f}%;background:#1e3a8a;"></div>
                  <div class="kpi-bar-seg" style="width:{corr_share_pct:.1f}%;background:#94a3b8;"></div>
                </div>
              </div>
              <div class="kpi-card tone-teal">
                <div class="kpi-head">
                  <span class="kpi-k-wrap">{ico_gh}<span class="kpi-k">재배동 전체 (W × L)</span></span>
                  <span class="kpi-pct">{gh_share_pct:.1f}%</span>
                </div>
                <div class="kpi-v">{gh_total_m2:,.0f} ㎡</div>
                <div class="kpi-s">약 {_m2_to_pyeong(gh_total_m2):,.1f} 평 · {cfg.w_site:.1f}m × {cfg.l_site:.1f}m · 스팬 {cfg.arch_span_m:.1f}m</div>
                <div class="kpi-bar-track">
                  <div class="kpi-bar-fill" style="width:{gh_share_pct:.1f}%;background:#0d9488;"></div>
                </div>
              </div>
              <div class="kpi-card tone-emerald">
                <div class="kpi-head">
                  <span class="kpi-k-wrap">{ico_leaf}<span class="kpi-k">순재배면적 (복도 제외)</span></span>
                  <span class="kpi-pct">{net_share_pct:.1f}%</span>
                </div>
                <div class="kpi-v">{net_crop_m2:,.0f} ㎡</div>
                <div class="kpi-s">약 {_m2_to_pyeong(net_crop_m2):,.1f} 평 · 중앙 복도 {corridor_m2:,.0f}㎡ ({corr_share_pct:.1f}%) 제외</div>
                <div class="kpi-bar-track">
                  <div class="kpi-bar-fill" style="width:{net_share_pct:.1f}%;background:#059669;"></div>
                </div>
              </div>
              <div class="kpi-card tone-navy">
                <div class="kpi-head">
                  <span class="kpi-k-wrap">{ico_mgmt}<span class="kpi-k">관리동 면적 · 배치</span></span>
                  <span class="kpi-pct">{mgmt_share_pct:.1f}%</span>
                </div>
                <div class="kpi-v">{mgmt_area_m2:,.0f} ㎡</div>
                <div class="kpi-s">약 {_m2_to_pyeong(mgmt_area_m2):,.1f} 평 · {html.escape(side_kr)} ({html.escape(align_kr)})</div>
                <div class="kpi-bar-track">
                  <div class="kpi-bar-fill" style="width:{mgmt_share_pct:.1f}%;background:#1e3a8a;"></div>
                </div>
              </div>
              <div class="kpi-card tone-emerald">
                <div class="kpi-head">
                  <span class="kpi-k-wrap">{ico_za}<span class="kpi-k">재배구역 A (하부)</span></span>
                  <span class="kpi-pct">{za_share_pct:.1f}%</span>
                </div>
                <div class="kpi-v">{area_a_m2:,.0f} ㎡</div>
                <div class="kpi-s">약 {_m2_to_pyeong(area_a_m2):,.1f} 평 · {za_w:.1f}m × {za_l:.1f}m</div>
                <div class="kpi-bar-track">
                  <div class="kpi-bar-fill" style="width:{za_share_pct:.1f}%;background:#059669;"></div>
                </div>
              </div>
              <div class="kpi-card tone-orange">
                <div class="kpi-head">
                  <span class="kpi-k-wrap">{ico_zb}<span class="kpi-k">재배구역 B (상부)</span></span>
                  <span class="kpi-pct">{zb_share_pct:.1f}%</span>
                </div>
                <div class="kpi-v">{area_b_m2:,.0f} ㎡</div>
                <div class="kpi-s">약 {_m2_to_pyeong(area_b_m2):,.1f} 평 · {zb_w:.1f}m × {zb_l:.1f}m</div>
                <div class="kpi-bar-track">
                  <div class="kpi-bar-fill" style="width:{zb_share_pct:.1f}%;background:#ea580c;"></div>
                </div>
              </div>
            </div>
          </div>

          <div class="sec-block">
            <div class="sec-bar">
              <span>3. 구역별 치수 · 면적 · 음영 비교 (SHADOW SUMMARY)</span>
              <span class="sec-meta">연간 {ak['n_days']}일 기준</span>
            </div>
            <table class="rep-table">
              <thead>
                <tr>
                  <th>구분</th>
                  <th>치수 (폭 × 길이)</th>
                  <th class="num">바닥 면적 (㎡ / 평)</th>
                  <th class="num">순재배면적 (㎡)</th>
                  <th class="num">연간 하루 평균 음영 시간</th>
                  <th class="num">연간 09–15시 음영률</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><span class="zone-marker" style="background:#059669;"></span><strong>재배구역 A (하부)</strong></td>
                  <td>{za_w:.1f} m × {za_l:.1f} m</td>
                  <td class="num">{area_a_m2:,.1f} ㎡ ({_m2_to_pyeong(area_a_m2):,.1f} 평)</td>
                  <td class="num">{area_a_m2:,.1f} ㎡</td>
                  <td class="num">
                    <div class="tbl-bar-cell">
                      <div class="tbl-bar-track"><div class="tbl-bar-fill" style="width:{bar_pct_a:.1f}%;background:#059669;"></div></div>
                      <span class="tbl-bar-val" style="color:#047857;">{ann_min_a:.1f} 분/일</span>
                    </div>
                  </td>
                  <td class="num" style="color:#047857;font-weight:700;">{ann_core_a:.2f} %</td>
                </tr>
                <tr>
                  <td><span class="zone-marker" style="background:#ea580c;"></span><strong>재배구역 B (상부)</strong></td>
                  <td>{zb_w:.1f} m × {zb_l:.1f} m</td>
                  <td class="num">{area_b_m2:,.1f} ㎡ ({_m2_to_pyeong(area_b_m2):,.1f} 평)</td>
                  <td class="num">{area_b_m2:,.1f} ㎡</td>
                  <td class="num">
                    <div class="tbl-bar-cell">
                      <div class="tbl-bar-track"><div class="tbl-bar-fill" style="width:{bar_pct_b:.1f}%;background:#ea580c;"></div></div>
                      <span class="tbl-bar-val" style="color:#c2410c;">{ann_min_b:.1f} 분/일</span>
                    </div>
                  </td>
                  <td class="num" style="color:#c2410c;font-weight:700;">{ann_core_b:.2f} %</td>
                </tr>
                <tr>
                  <td><span class="zone-marker" style="background:#cbd5e1;border:1px solid #94a3b8;"></span>중앙 복도 (비재배 구간)</td>
                  <td>{cfg.w_site:.1f} m × {cfg.corridor_w_m:.1f} m</td>
                  <td class="num">{corridor_m2:,.1f} ㎡ ({_m2_to_pyeong(corridor_m2):,.1f} 평)</td>
                  <td class="num">0.0 ㎡ (제외)</td>
                  <td class="num">-</td>
                  <td class="num">-</td>
                </tr>
                <tr class="total-row">
                  <td>재배동 합계 (순재배 기준)</td>
                  <td>{cfg.w_site:.1f} m × {cfg.l_site:.1f} m</td>
                  <td class="num">{gh_total_m2:,.1f} ㎡ ({_m2_to_pyeong(gh_total_m2):,.1f} 평)</td>
                  <td class="num">{net_crop_m2:,.1f} ㎡</td>
                  <td class="num">
                    <div class="tbl-bar-cell">
                      <div class="tbl-bar-track"><div class="tbl-bar-fill" style="width:{bar_pct_tot:.1f}%;background:#1e3a8a;"></div></div>
                      <span class="tbl-bar-val">{ann_min_tot:.1f} 분/일</span>
                    </div>
                  </td>
                  <td class="num">{ann_core_tot:.2f} %</td>
                </tr>
                <tr>
                  <td><span class="zone-marker" style="background:#1e3a8a;"></span>관리동 (음영 유발 구조물)</td>
                  <td>{mgmt_w_actual:.1f} m × {mgmt_l_actual:.1f} m (H={cfg.mgmt_eave_h_m:.1f}~{cfg.mgmt_ridge_h_m:.1f}m)</td>
                  <td class="num">{mgmt_area_m2:,.1f} ㎡ ({_m2_to_pyeong(mgmt_area_m2):,.1f} 평)</td>
                  <td class="num">-</td>
                  <td class="num">-</td>
                  <td class="num">-</td>
                </tr>
              </tbody>
            </table>

            <div class="summary-strip">
              <strong>배치 및 구역별 음영 차이 요약:</strong> {layout_summary_txt}
            </div>
          </div>
        </div>
      </div>

      <footer class="page-footer">
        <span class="running-title-sync">{html.escape(title_clean)} · {html.escape(cfg.project_name)} ({cfg.analysis_year}년)</span>
        <span class="page-num">01 / 03</span>
      </footer>
    </section>

    <!-- ================================================================== -->
    <!-- PAGE 2 / 03 : 절기별 누적 음영과 최대 음영 시각 (2×2 그리드)         -->
    <!-- ================================================================== -->
    <section class="report-page" id="page-2">
      <div>
        <header class="sfe-header">
          <div class="sfe-header-left">
            <div class="sfe-eyebrow">3D 일영 분석 · 절기별 누적 음영</div>
            <h2 class="sfe-title">절기별 누적 음영과 최대 음영 시각 ({cfg.analysis_year}년)</h2>
          </div>
          <div class="sfe-brand">SMART FARM ENGINEERING</div>
        </header>
        <div class="sfe-meta-line">
          <span>춘분(03.21) · 하지(06.21) · 추분(09.23) · 동지(12.22) · 0.5m 격자 5분 간격 누적 음영 분포 및 A·B 구역 최대 음영 시점</span>
          <span>최저 보정고도 필터: ≥ {cfg.limit_deg:.0f}°</span>
        </div>

        <div class="page-body">
          <div class="sec-block">
            <div class="sec-bar">
              <span>1. 하루 누적 음영 범례 (LEGEND)</span>
              <span class="sec-meta">0.5m × 0.5m 격자 · 0 ~ 180분 이상</span>
            </div>
            <div class="legend-bar">
              <div class="legend-chips">
                <span class="chip-item"><span class="chip-swatch mgmt-hatch"></span>관리동</span>
                <span class="chip-item"><span class="chip-swatch" style="background:#e2e8f0;border-color:#64748b;"></span>복도 (제외)</span>
              </div>
              <div class="colorbar-group">
                <span class="colorbar-title">누적 음영 시간</span>
                <div class="colorbar-wrap">
                  <div class="colorbar-grad"></div>
                  <div class="colorbar-ticks">
                    <span>0분</span>
                    <span>45분</span>
                    <span>90분</span>
                    <span>135분</span>
                    <span>180분 이상</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="sec-block">
            <div class="sec-bar">
              <span>2. 절기별 누적 음영도 (SEASONAL HEATMAPS)</span>
              <span class="sec-meta">4대 절기 2×2 비교</span>
            </div>
            <div class="season-grid">
              {''.join(season_cards_html)}
            </div>
          </div>

          <div class="sec-block">
            <div class="sec-bar">
              <span>3. 집중 음영 시간대 요약 (PEAK 90% WINDOW)</span>
              <span class="sec-meta">최대 음영 면적 90% 이상 구간</span>
            </div>
            <div class="summary-strip" style="margin-top:0;">
              {peak90_summary_html}
            </div>
          </div>
        </div>
      </div>

      <footer class="page-footer">
        <span class="running-title-sync">{html.escape(title_clean)} · {html.escape(cfg.project_name)} ({cfg.analysis_year}년)</span>
        <span class="page-num">02 / 03</span>
      </footer>
    </section>

    <!-- ================================================================== -->
    <!-- PAGE 3 / 03 : 시간대별 음영률 그래프와 분석 기준                     -->
    <!-- ================================================================== -->
    <section class="report-page" id="page-3">
      <div>
        <header class="sfe-header">
          <div class="sfe-header-left">
            <div class="sfe-eyebrow">3D 일영 분석 · 시간대별 추이 및 산정 기준</div>
            <h2 class="sfe-title">시간대별 음영률 그래프와 분석 기준</h2>
          </div>
          <div class="sfe-brand">SMART FARM ENGINEERING</div>
        </header>
        <div class="sfe-meta-line">
          <span>기준일 <strong>{chart_date.isoformat()} ({html.escape(chart_date_label)})</strong> 시간대별 A·B 구역 음영률 추이, 연간 09:00–15:00 비교 및 산정 기준</span>
          <span>연간 {ak['n_days']}일 시뮬레이션</span>
        </div>

        <div class="page-body">
          <div class="sec-block">
            <div class="sec-bar">
              <span>1. 시간대별 음영률 추이 (HOURLY SHADOW RATIO)</span>
              <span class="sec-meta">{chart_date.isoformat()} · 10분 간격</span>
            </div>
            <div class="chart-box">
              <img src="data:image/png;base64,{hourly_ab_b64}" alt="시간대별 A·B 구역 음영률 꺾은선 그래프" />
            </div>
          </div>

          <div class="sec-block">
            <div class="sec-bar">
              <span>2. 연간 비교 (09:00–15:00 평균)</span>
              <span class="sec-meta">{cfg.analysis_year}년 {ak['n_days']}일 기준</span>
            </div>
            <div class="annual-summary-box">
              <div class="ai-tiles">
                <div class="ai-tile tile-a">
                  <span class="ai-tile-k">A 구역 (09–15시 평균)</span>
                  <span class="ai-tile-v">{ann_core_a:.2f}%</span>
                  <div class="ai-tile-bar"><div class="ai-tile-fill" style="width:{core_bar_a:.1f}%;background:#059669;"></div></div>
                </div>
                <div class="ai-tile tile-b">
                  <span class="ai-tile-k">B 구역 (09–15시 평균)</span>
                  <span class="ai-tile-v">{ann_core_b:.2f}%</span>
                  <div class="ai-tile-bar"><div class="ai-tile-fill" style="width:{core_bar_b:.1f}%;background:#ea580c;"></div></div>
                </div>
                <div class="ai-tile tile-tot">
                  <span class="ai-tile-k">재배동 전체 (09–15시)</span>
                  <span class="ai-tile-v">{ann_core_tot:.2f}%</span>
                  <div class="ai-tile-bar"><div class="ai-tile-fill" style="width:{core_bar_tot:.1f}%;background:#1e3a8a;"></div></div>
                </div>
              </div>
              <div class="annual-sub-strip">
                <span>연간 전일(일출~일몰) 평균 음영률: <strong>{ak['annual_daylight_avg_ratio_pct']:.2f}%</strong></span>
                <span>최대 음영일: <strong>{html.escape(ak['annual_max_ratio_day'])}</strong></span>
                <span>연간 최대 그림자 도달 거리: <strong>{ak['annual_max_reach_m']:.1f} m</strong></span>
              </div>
            </div>
          </div>

          <div class="sec-block">
            <div class="sec-bar">
              <span>3. 입력 기준과 계산 방법 (METHODOLOGY)</span>
              <span class="sec-meta">NOAA/SPA · 3D 정점 투영 클리핑</span>
            </div>
            <table class="spec-table">
              <thead>
                <tr>
                  <th>항목</th>
                  <th>적용 기준 및 산정 방법</th>
                </tr>
              </thead>
              <tbody>
                <tr class="spec-group"><td colspan="2">부지 · 건축 입력 제원</td></tr>
                <tr>
                  <td class="spec-k">부지 위치 / 표준시</td>
                  <td class="spec-v">위도 {cfg.lat:.4f}°, 경도 {cfg.lon:.4f}° (현지 표준시 UTC{tz_sign}{cfg.tz_offset:g})</td>
                </tr>
                <tr>
                  <td class="spec-k">부지 방위각</td>
                  <td class="spec-v">장축(+X폭 방향) 방위각 {cfg.axis_deg:.1f}° (90° = 동서 배치, 평면 상단 진북 N↑)</td>
                </tr>
                <tr>
                  <td class="spec-k">관리동 제원 · 배치</td>
                  <td class="spec-v">{mgmt_w_actual:.1f}m × {mgmt_l_actual:.1f}m, 처마 {cfg.mgmt_eave_h_m:.2f}m / 최고점(용마루) {cfg.mgmt_ridge_h_m:.2f}m · {html.escape(side_kr)} {html.escape(align_kr)}</td>
                </tr>
                <tr>
                  <td class="spec-k">지붕 및 구조 형상</td>
                  <td class="spec-v">온실 스팬 {cfg.arch_span_m:.1f}m (측고 {cfg.arch_eave_h_m:.2f}m / 지붕고 {cfg.arch_roof_h_m:.2f}m), 관리동 박공지붕 3D 정점 투영</td>
                </tr>
                <tr>
                  <td class="spec-k">재배구역 분할</td>
                  <td class="spec-v">전체 {cfg.w_site:.1f}×{cfg.l_site:.1f}m 중 중앙 복도 {cfg.corridor_w_m:.1f}m 제외 → A({area_a_m2:,.0f}㎡) · B({area_b_m2:,.0f}㎡) 분할</td>
                </tr>
                <tr class="spec-group"><td colspan="2">천문 · 기하 계산 방법 및 적용 범위</td></tr>
                <tr>
                  <td class="spec-k">태양 위치 계산식</td>
                  <td class="spec-v">NOAA/SPA 근사 천문 알고리즘 (율리우스일 · 황도경사 · 균시차 · 대기굴절 보정)</td>
                </tr>
                <tr>
                  <td class="spec-k">시간 · 고도 필터</td>
                  <td class="spec-v">현지 표준시(UTC{tz_sign}{cfg.tz_offset:g}), 일출·일몰 기하고도 -0.833°, 보정고도 ≥ {cfg.limit_deg:.0f}° 유효 음영 집계</td>
                </tr>
                <tr>
                  <td class="spec-k">음영 면적 산정</td>
                  <td class="spec-v">3D 정점 지면 투영 Convex Hull + Sutherland-Hodgman 해석적 클리핑 (히트맵 0.5m 격자 · 5분 누적)</td>
                </tr>
                <tr>
                  <td class="spec-k">연간 · 절기 집계</td>
                  <td class="spec-v">4대 절기 10분 간격, 연간 {ak['n_days']}일 15분 간격 정량 집계 (전일 및 09:00–15:00 핵심 일조 구간)</td>
                </tr>
                <tr>
                  <td class="spec-k">분석 제외 범위</td>
                  <td class="spec-v">중앙 복도(비재배), 온실 골조·피복재 국부 차광, 운량·기상 산란 및 주변 지형/인접 건물 음영 제외</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <footer class="page-footer">
        <span class="running-title-sync">{html.escape(title_clean)} · {html.escape(cfg.project_name)} ({cfg.analysis_year}년)</span>
        <span class="page-num">03 / 03</span>
      </footer>
    </section>
  </div>

  <script>
    (function() {{
      var titleEl = document.getElementById("solar-report-title");
      var suffixProject = {json.dumps(f" · {cfg.project_name} ({cfg.analysis_year}년)", ensure_ascii=False)};
      if (titleEl) {{
        titleEl.addEventListener("keydown", function(ev) {{
          if (ev.key === "Enter") {{ ev.preventDefault(); titleEl.blur(); }}
        }});
        titleEl.addEventListener("input", function() {{
          var t = (titleEl.textContent || "").trim() || "3D 일영 분석 리포트";
          document.title = t + " — 3D 일영 분석 리포트";
          var syncs = document.querySelectorAll(".running-title-sync");
          for (var i = 0; i < syncs.length; i++) {{
            syncs[i].textContent = t + suffixProject;
          }}
        }});
      }}
    }})();
    {viewer_script_js}
  </script>
</body>
</html>
"""
    return doc_html.encode("utf-8")

