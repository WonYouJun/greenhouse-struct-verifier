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
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon
    from matplotlib.patches import Rectangle as MplRectangle

    MPL_SOLAR_AVAILABLE = True
except Exception:
    plt = None  # type: ignore[assignment]
    MplPolygon = None  # type: ignore[assignment]
    MplRectangle = None  # type: ignore[assignment]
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
            "daylight_avg_ratio_pct": 0.0,
            "core_09_15_avg_ratio_pct": 0.0,
            "max_ratio_pct": 0.0,
            "max_area_m2": 0.0,
            "max_reach_m": 0.0,
        }

    # 10분 등간격 (00:00~23:50 중 일출~일몰 구간)
    start_m = math.ceil(sr / step_min) * step_min
    end_m = math.floor(ss / step_min) * step_min
    if end_m < start_m:
        sample_mins = np.array([eph["noon_min"]], dtype=np.float64)
    else:
        sample_mins = np.arange(start_m, end_m + 0.1, float(step_min), dtype=np.float64)

    pos = compute_solar_positions(target_date, sample_mins, cfg.lat, cfg.lon, cfg.tz_offset)
    rows: list[dict[str, Any]] = []
    tot_ratio_sum = 0.0
    tot_steps = 0
    core_ratio_sum = 0.0
    core_steps = 0
    weighted_shadow_min = 0.0
    max_ratio = 0.0
    max_area = 0.0
    max_reach = 0.0

    for idx in range(len(sample_mins)):
        m_val = float(sample_mins[idx])
        el_g = float(pos["elev_geom"][idx])
        el_c = float(pos["elev_corr"][idx])
        az = float(pos["az_deg"][idx])
        sh = compute_instant_shadow(cfg, geom, el_c, az)
        r_tot = float(sh["ratio_total_pct"])
        a_tot = float(sh["area_total_m2"])
        reach = float(sh["max_reach_m"])

        rows.append(
            {
                "minute": m_val,
                "time_str": minutes_to_hhmm(m_val),
                "hour_float": m_val / 60.0,
                "elev_geom_deg": round(el_g, 2),
                "elev_corr_deg": round(el_c, 2),
                "az_deg": round(az, 2),
                "area_a_m2": round(sh["area_a_m2"], 2),
                "area_b_m2": round(sh["area_b_m2"], 2),
                "area_total_m2": round(a_tot, 2),
                "ratio_a_pct": round(sh["ratio_a_pct"], 2),
                "ratio_b_pct": round(sh["ratio_b_pct"], 2),
                "ratio_total_pct": round(r_tot, 2),
                "max_reach_m": round(reach, 2),
            }
        )
        tot_ratio_sum += r_tot
        tot_steps += 1
        weighted_shadow_min += (r_tot / 100.0) * float(step_min)
        if 540.0 <= m_val <= 900.0:  # 09:00 ~ 15:00
            core_ratio_sum += r_tot
            core_steps += 1
        if r_tot > max_ratio:
            max_ratio = r_tot
        if a_tot > max_area:
            max_area = a_tot
        if reach > max_reach:
            max_reach = reach

    return {
        "ephemeris": eph,
        "rows": rows,
        "avg_shadow_min_per_day": weighted_shadow_min,
        "daylight_avg_ratio_pct": (tot_ratio_sum / tot_steps) if tot_steps > 0 else 0.0,
        "core_09_15_avg_ratio_pct": (core_ratio_sum / core_steps) if core_steps > 0 else 0.0,
        "max_ratio_pct": max_ratio,
        "max_area_m2": max_area,
        "max_reach_m": max_reach,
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
    # 연간 365일 해석적 클리핑 (15분 간격 -> 365일 전체 < 0.35초)
    for d_idx in range(n_days):
        cur_dt = start_dt + timedelta(days=d_idx)
        res = _evaluate_day_series(cfg, geom, cur_dt, step_min=15)
        eph = res["ephemeris"]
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

    annual_kpis = {
        "n_days": n_days,
        "annual_daylight_avg_ratio_pct": round(float(daily_df["하루 평균 음영률 (%)"].mean()), 2),
        "annual_core_09_15_avg_ratio_pct": round(float(daily_df["09–15시 평균 음영률 (%)"].mean()), 2),
        "annual_avg_shadow_min_per_day": round(float(daily_df["평균 음영 시간 (분/일)"].mean()), 1),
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

    # 1) 재배구역 A (하부) & B (상부) & 중앙 복도 바닥면
    for z_key, z_name, z_col in (
        ("zone_a", "재배구역 A (하부)", "rgba(187, 247, 208, 0.72)"),
        ("zone_b", "재배구역 B (상부)", "rgba(167, 243, 208, 0.72)"),
    ):
        mx, my, mz, mi, mj, mk = _mesh_rect_xy(geom[z_key], z=0.0)
        fig.add_trace(
            go.Mesh3d(
                x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
                color=z_col, opacity=0.75, flatshading=True,
                name=z_name, hoverinfo="name", showscale=False,
            )
        )
    if geom["corridor"] is not None:
        mx, my, mz, mi, mj, mk = _mesh_rect_xy(geom["corridor"], z=0.01)
        fig.add_trace(
            go.Mesh3d(
                x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
                color="rgba(203, 213, 225, 0.92)", opacity=0.92, flatshading=True,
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
            line=dict(color="rgba(59, 130, 246, 0.42)", width=1.8),
            name=f"유리온실 골조 (측고 {gh_e:.1f}m)", hoverinfo="name",
        )
    )

    # 3) 관리동 3D 솔리드 (벽체 + 박공 지붕 Mesh3d)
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
    fig.add_trace(
        go.Mesh3d(
            x=[v[0] for v in verts],
            y=[v[1] for v in verts],
            z=[v[2] for v in verts],
            i=[f[0] for f in faces],
            j=[f[1] for f in faces],
            k=[f[2] for f in faces],
            color="#1e3a8a",
            opacity=0.88,
            flatshading=True,
            name=f"관리동 (처마 {me:.1f}m / 최고 {mr:.1f}m)",
            hoverinfo="name",
            showscale=False,
        )
    )

    # 4) 실시간 그림자 다각형 (고정 트레이스 슬롯 유지 -> 슬라이더 조작 시 Plotly.react WebGL 인플레이스 갱신)
    has_full_shadow = bool(instant_shadow["active"] and len(instant_shadow["shadow_poly"]) >= 3)
    if has_full_shadow:
        sx_p, sy_p, sz_p, si_p, sj_p, sk_p = _mesh_polygon_xy(instant_shadow["shadow_poly"], z=0.06)
    else:
        sx_p, sy_p, sz_p, si_p, sj_p, sk_p = [], [], [], [], [], []
    fig.add_trace(
        go.Mesh3d(
            x=sx_p, y=sy_p, z=sz_p, i=si_p, j=sj_p, k=sk_p,
            color="rgba(30, 41, 59, 0.45)", opacity=0.45, flatshading=True,
            name="관리동 전체 그림자", hoverinfo="name", showscale=False,
            visible=has_full_shadow, showlegend=has_full_shadow,
        )
    )
    for c_key, c_lbl, c_col in (
        ("clip_a", "재배구역 A 음영", "rgba(220, 38, 38, 0.65)"),
        ("clip_b", "재배구역 B 음영", "rgba(234, 88, 12, 0.65)"),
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
                color=c_col, opacity=0.68, flatshading=True,
                name=c_lbl, hoverinfo="name", showscale=False,
                visible=has_clip, showlegend=has_clip,
            )
        )

    # 5) 태양 궤적 아크 (캐시된 61포인트 일출~일몰 궤적 재사용) & 현재 태양 위치
    cx_site = w * 0.5
    cy_site = l * 0.5
    arc_r = max(w, l) * 0.72 + 12.0
    eph = day_eph if isinstance(day_eph, dict) else compute_cached_day_ephemeris(
        target_date.isoformat(), cfg.lat, cfg.lon, cfg.tz_offset
    )
    arc_pts_raw = eph.get("arc_points")
    ax_pts, ay_pts, az_pts, arc_txt = [], [], [], []
    if arc_pts_raw:
        for m_v, el_c, az_v in arc_pts_raw:
            vx, vy, vz = solar_vector_local(el_c, az_v, cfg.axis_deg)
            ax_pts.append(cx_site + vx * arc_r)
            ay_pts.append(cy_site + vy * arc_r)
            az_pts.append(max(0.0, vz * arc_r))
            arc_txt.append(f"{minutes_to_hhmm(m_v)} · 고도 {el_c:.1f}° · 방위 {az_v:.1f}°")
    has_arc = len(ax_pts) >= 2
    fig.add_trace(
        go.Scatter3d(
            x=ax_pts, y=ay_pts, z=az_pts,
            mode="lines",
            line=dict(color="#f59e0b", width=4.0),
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
            marker=dict(size=10, color="#f59e0b", line=dict(color="#b45309", width=2)),
            text=sun_pt_txt,
            textposition="top center",
            textfont=dict(size=11, color="#b45309"),
            name="현재 태양 위치",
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
        margin=dict(l=0, r=0, t=36, b=0),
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
            orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01,
            bgcolor="rgba(255,255,255,0.86)", bordercolor="#cbd5e1", borderwidth=1,
            font=dict(size=11),
        ),
        scene=dict(
            xaxis_title="X (폭, m)",
            yaxis_title="Y (길이, m)",
            zaxis_title="Z (높이, m)",
            aspectmode="data",
            bgcolor="#f8fafc",
            camera=dict(eye=dict(x=1.45, y=-1.55, z=1.05)),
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
# 6. A4 3쪽 인쇄/PDF 대응 HTML 리포트 생성 (FEED 블루 테마 통일)
# ---------------------------------------------------------------------------


def _fig_to_b64_png(fig: Any, dpi: int = 130) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_report_layout_png_b64(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    has_korean_font: bool,
) -> str:
    if not MPL_SOLAR_AVAILABLE:
        return ""
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    for z_key, lbl, fc, ec in (
        ("zone_a", _ascii_safe_label("재배구역 A (하부)", has_korean_font), "#dcfce7", "#15803d"),
        ("zone_b", _ascii_safe_label("재배구역 B (상부)", has_korean_font), "#d1fae5", "#047857"),
    ):
        x0, y0, x1, y1 = geom[z_key]
        ax.add_patch(MplRectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fc, edgecolor=ec, linewidth=1.2))
        ax.text(
            (x0 + x1) * 0.5, (y0 + y1) * 0.5,
            f"{lbl}\n{geom['area_a' if z_key == 'zone_a' else 'area_b']:,.0f} m²",
            ha="center", va="center", fontsize=8.5, color="#14532d", fontweight="bold",
        )

    if geom["corridor"] is not None:
        cx0, cy0, cx1, cy1 = geom["corridor"]
        ax.add_patch(MplRectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, facecolor="#e2e8f0", edgecolor="#64748b", linewidth=0.9))
        ax.text(
            (cx0 + cx1) * 0.5, (cy0 + cy1) * 0.5,
            f"{_ascii_safe_label('중앙 복도', has_korean_font)} ({cfg.corridor_w_m:.1f}m)",
            ha="center", va="center", fontsize=7.5, color="#334155",
        )

    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    ax.add_patch(MplRectangle((mx0, my0), mx1 - mx0, my1 - my0, facecolor="#1e3a8a", edgecolor="#0f172a", linewidth=1.4, alpha=0.9))
    ax.text(
        (mx0 + mx1) * 0.5, (my0 + my1) * 0.5,
        f"{_ascii_safe_label('관리동', has_korean_font)}\n{cfg.mgmt_width_m:.0f}×{cfg.mgmt_length_m:.0f}m\nH={cfg.mgmt_eave_h_m:.1f}~{cfg.mgmt_ridge_h_m:.1f}m",
        ha="center", va="center", fontsize=7.8, color="#ffffff", fontweight="bold",
    )

    # 진북 화살표
    nx_u, ny_u = _north_unit_local(cfg.axis_deg)
    pad = max(cfg.w_site, cfg.l_site) * 0.12
    all_x0, all_x1 = min(0.0, mx0), max(cfg.w_site, mx1)
    all_y0, all_y1 = min(0.0, my0), max(cfg.l_site, my1)
    nbx, nby = all_x1 + pad * 0.45, all_y1 - pad * 0.45
    ax.annotate(
        "N", xy=(nbx + nx_u * pad * 0.55, nby + ny_u * pad * 0.55), xytext=(nbx, nby),
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.8),
        fontsize=9, fontweight="bold", color="#1e3a8a", ha="center", va="center",
    )

    ax.set_xlim(all_x0 - pad * 0.4, all_x1 + pad * 1.1)
    ax.set_ylim(all_y0 - pad * 0.4, all_y1 + pad * 0.4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(_ascii_safe_label("동서 방향 X (m)", has_korean_font), fontsize=8.5, color="#334155")
    ax.set_ylabel(_ascii_safe_label("남북 방향 Y (m)", has_korean_font), fontsize=8.5, color="#334155")
    ax.set_title(
        f"{_ascii_safe_label('부지 배치 평면 개요', has_korean_font)} (W={cfg.w_site:.1f}m × L={cfg.l_site:.1f}m · Axis {cfg.axis_deg:.0f}°)",
        fontsize=9.5, fontweight="bold", color="#0f172a", pad=8,
    )
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.tick_params(labelsize=7.5)
    return _fig_to_b64_png(fig, dpi=135)


def _render_report_4season_heatmaps_png_b64(
    cfg: SolarSiteConfig,
    geom: dict[str, Any],
    has_korean_font: bool,
) -> str:
    """리포트 2쪽용 절기별(춘분·하지·추분·동지) 누적 음영도 4장 2×2 그리드 PNG를 생성합니다."""
    if not MPL_SOLAR_AVAILABLE:
        return ""
    hmaps: list[tuple[str, dict[str, Any]]] = []
    global_max = 60.0
    for _k, s_lbl, mo, dy in SEASON_PRESETS:
        dt = date(cfg.analysis_year, mo, dy)
        hm = compute_daily_heatmap_grid(cfg.cache_key(), cfg, dt.isoformat(), grid_step_m=0.5, time_step_min=5)
        hmaps.append((s_lbl, hm))
        global_max = max(global_max, float(hm["max_shadow_min"]))

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.6), constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    mx0, my0, mx1, my1 = geom["mgmt_rect"]
    pad = max(cfg.w_site, cfg.l_site) * 0.05
    im_ref = None

    for idx, (s_lbl, hm) in enumerate(hmaps):
        ax = axes[idx // 2][idx % 2]
        ax.set_facecolor("#f8fafc")
        im_ref = ax.imshow(
            hm["z_min"],
            origin="lower",
            extent=[0.0, cfg.w_site, 0.0, cfg.l_site],
            vmin=0.0,
            vmax=global_max,
            cmap="YlOrRd",
            aspect="equal",
        )
        ax.add_patch(MplRectangle((0.0, 0.0), cfg.w_site, cfg.l_site, fill=False, edgecolor="#0f172a", linewidth=1.0))
        if geom["corridor"] is not None:
            cx0, cy0, cx1, cy1 = geom["corridor"]
            ax.add_patch(MplRectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, facecolor="#e2e8f0", edgecolor="#64748b", linewidth=0.6))
        ax.add_patch(MplRectangle((mx0, my0), mx1 - mx0, my1 - my0, facecolor="#1e3a8a", edgecolor="#0f172a", linewidth=1.0, alpha=0.9))
        ax.set_xlim(min(0.0, mx0) - pad, max(cfg.w_site, mx1) + pad)
        ax.set_ylim(min(0.0, my0) - pad, max(cfg.l_site, my1) + pad)
        ax.set_title(
            f"{_ascii_safe_label(s_lbl, has_korean_font)} · max {hm['max_shadow_min']:.0f} {_ascii_safe_label('분/일', has_korean_font)} (avg {hm['mean_shadow_min']:.1f})",
            fontsize=9.0, fontweight="bold", color="#0f172a", pad=5,
        )
        ax.tick_params(labelsize=7.0)

    if im_ref is not None:
        cbar = fig.colorbar(im_ref, ax=axes, orientation="horizontal", fraction=0.035, pad=0.03)
        cbar.set_label(_ascii_safe_label("누적 음영 시간 (분/일)", has_korean_font), fontsize=8.5, color="#1e3a8a")
        cbar.ax.tick_params(labelsize=7.5)

    return _fig_to_b64_png(fig, dpi=135)


def _render_report_curves_png_b64(
    seasonal_data: dict[str, Any],
    annual_data: dict[str, Any],
    has_korean_font: bool,
) -> str:
    """리포트 3쪽용 절기별 시간대 음영률 그래프 + 월별 연간 추이 그래프 2단 PNG를 생성합니다."""
    if not MPL_SOLAR_AVAILABLE:
        return ""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 5.8), constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")

    colors = {
        "vernal": "#16a34a",
        "summer": "#0284c7",
        "autumnal": "#d97706",
        "winter": "#dc2626",
    }
    ax1.axvspan(9.0, 15.0, color="#dbeafe", alpha=0.5)
    for s_key, _lbl, _m, _d in SEASON_PRESETS:
        entry = seasonal_data["series_map"][s_key]
        rows = entry["result"]["rows"]
        if not rows:
            continue
        ax1.plot(
            [r["hour_float"] for r in rows],
            [r["ratio_total_pct"] for r in rows],
            label=_ascii_safe_label(entry["label"], has_korean_font),
            color=colors.get(s_key, "#1e3a8a"),
            linewidth=2.0,
        )
    ax1.set_title(_ascii_safe_label("시간대별 음영률 비교 (%)", has_korean_font), fontsize=10, fontweight="bold", color="#0f172a")
    ax1.set_xlabel(_ascii_safe_label("시각 (시)", has_korean_font), fontsize=8.5)
    ax1.set_ylabel(_ascii_safe_label("음영률 (%)", has_korean_font), fontsize=8.5)
    ax1.set_xlim(4.5, 20.5)
    ax1.set_ylim(bottom=0.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax1.tick_params(labelsize=7.8)

    mdf: pd.DataFrame = annual_data["monthly_df"]
    x_mo = np.arange(len(mdf))
    w_bar = 0.36
    ax2.bar(
        x_mo - w_bar * 0.5, mdf["하루 평균 음영률 (%)"], width=w_bar,
        color="#1e3a8a", alpha=0.88, label=_ascii_safe_label("일출~일몰 평균", has_korean_font),
    )
    ax2.bar(
        x_mo + w_bar * 0.5, mdf["09–15시 평균 음영률 (%)"], width=w_bar,
        color="#38bdf8", alpha=0.92, label=_ascii_safe_label("09–15시 평균", has_korean_font),
    )
    ax2.set_xticks(x_mo)
    ax2.set_xticklabels([f"{m}{_ascii_safe_label('월', has_korean_font)}" for m in mdf["월번호"]], fontsize=8.0)
    ax2.set_title(_ascii_safe_label("월별 평균 음영률 추이 (%)", has_korean_font), fontsize=10, fontweight="bold", color="#0f172a")
    ax2.set_ylabel(_ascii_safe_label("음영률 (%)", has_korean_font), fontsize=8.5)
    ax2.set_ylim(bottom=0.0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.tick_params(labelsize=7.8)

    return _fig_to_b64_png(fig, dpi=135)


def build_solar_html_report_bytes(
    cfg: SolarSiteConfig,
    report_title: str,
    source_name: str,
    seasonal_data: dict[str, Any],
    annual_data: dict[str, Any],
    has_korean_font: bool = True,
) -> bytes:
    """
    A4 3쪽 인쇄/PDF 대응 3D 일영 분석 리포트 HTML 바이트를 생성합니다.
    - 1쪽: 헤더(편집 가능 제목) + 배치 평면 개요 + 면적 제원표 + 4절기·연간 365일 요약표
    - 2쪽: 절기별(춘분·하지·추분·동지) 0.5m 격자 누적 음영도 4장
    - 3쪽: 시간대별 음영률 비교 및 월별 추이 그래프 + 천문·음영 계산 기준
    """
    geom = compute_site_rectangles(cfg)
    kst = timezone(timedelta(hours=9))
    generated_at = datetime.now(kst).strftime("%Y-%m-%d %H:%M:%S (KST)")
    title_clean = str(report_title or "").strip() or cfg.project_name or "3D 일영 분석 리포트"

    layout_b64 = _render_report_layout_png_b64(cfg, geom, has_korean_font)
    hmap4_b64 = _render_report_4season_heatmaps_png_b64(cfg, geom, has_korean_font)
    curves_b64 = _render_report_curves_png_b64(seasonal_data, annual_data, has_korean_font)

    season_df: pd.DataFrame = seasonal_data["table_df"]
    ak = annual_data["annual_kpis"]

    season_rows_html = []
    for _, row in season_df.iterrows():
        season_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(str(row['절기']))}</strong></td>"
            f"<td>{html.escape(str(row['일출']))} / {html.escape(str(row['남중']))} / {html.escape(str(row['일몰']))}</td>"
            f"<td class='num'>{row['남중 보정고도 (°)']:.1f}°</td>"
            f"<td class='num'>{row['평균 음영 시간 (분/일)']:.1f} 분</td>"
            f"<td class='num'>{row['하루 평균 음영률 (%)']:.2f}%</td>"
            f"<td class='num'><strong>{row['09–15시 평균 음영률 (%)']:.2f}%</strong></td>"
            f"<td class='num'>{row['최대 음영 면적 (㎡)']:,.1f} ㎡ ({row['최대 음영률 (%)']:.2f}%)</td>"
            f"<td class='num'>{row['최대 도달 거리 (m)']:.1f} m</td>"
            "</tr>"
        )

    tz_sign = "+" if cfg.tz_offset >= 0 else ""
    doc_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title_clean)} — 3D 일영 분석 리포트</title>
  <style>
    @page {{
      size: A4 portrait;
      margin: 11mm 10mm 11mm 10mm;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 0;
      background: #eef2f7; color: #0f172a;
      font-family: "Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
      font-size: 12.5px; line-height: 1.5;
      -webkit-print-color-adjust: exact; print-color-adjust: exact;
    }}
    .page-shell {{
      max-width: 980px; margin: 18px auto 34px auto; padding: 24px 26px;
      background: #ffffff; border: 1px solid #dbe4f0; border-radius: 10px;
      box-shadow: 0 4px 18px rgba(30, 58, 138, 0.06);
    }}
    .cover-header {{
      border-top: 3.5px solid #1e3a8a; border-bottom: 1.5px solid #1e3a8a;
      padding: 14px 2px 14px 2px; margin-bottom: 14px;
    }}
    .cover-top {{
      display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; flex-wrap: wrap;
    }}
    .cover-eyebrow {{
      font-size: 11px; font-weight: 700; color: #1d4ed8; margin-bottom: 4px;
    }}
    .cover-title {{
      margin: 0; font-size: 21px; font-weight: 800; color: #0f172a;
      border-left: 4px solid #1e3a8a; padding-left: 10px; line-height: 1.25;
      cursor: text; border-radius: 3px;
    }}
    .cover-title:hover {{ background: #f8fbff; }}
    .cover-title:focus {{ outline: none; background: #eff6ff; box-shadow: 0 0 0 2px #93c5fd; }}
    .cover-sub {{ margin: 6px 0 0 0; font-size: 11.5px; color: #475569; }}
    .meta-box {{
      background: #f8fbff; border: 1px solid #cbd5e1; border-radius: 6px;
      padding: 7px 11px; font-size: 11px; color: #334155; text-align: right; line-height: 1.55;
    }}
    .print-btn {{
      margin-top: 7px; width: 100%; padding: 7px 12px; border: none; border-radius: 6px;
      background: #1e3a8a; color: #ffffff; font-size: 11.5px; font-weight: 700; cursor: pointer;
    }}
    .print-btn:hover {{ background: #1d4ed8; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; margin-top: 12px;
    }}
    .kpi-box {{
      border: 1px solid #bfdbfe; border-top: 2.5px solid #1e3a8a; border-radius: 6px;
      padding: 8px 10px; background: #f8fbff;
    }}
    .kpi-k {{ font-size: 10.5px; color: #475569; font-weight: 600; }}
    .kpi-v {{ font-size: 15px; font-weight: 800; color: #1e3a8a; margin: 2px 0; }}
    .kpi-s {{ font-size: 10px; color: #64748b; line-height: 1.35; }}
    .sec-head {{
      background: #1e3a8a; color: #ffffff; padding: 6px 11px; border-radius: 5px;
      font-size: 12.5px; font-weight: 700; display: flex; justify-content: space-between; align-items: center;
      margin: 14px 0 8px 0;
    }}
    .sec-tag {{ font-size: 10px; color: #dbeafe; font-weight: 600; letter-spacing: 0.03em; }}
    .img-box {{
      border: 1px solid #dbe4f0; border-radius: 6px; padding: 6px; background: #ffffff; text-align: center;
    }}
    .img-box img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    table {{
      width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px;
    }}
    th, td {{
      border: 1px solid #cbd5e1; padding: 5px 7px; text-align: left;
    }}
    th {{
      background: #eff6ff; color: #1e3a8a; font-weight: 700;
    }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .note-box {{
      background: #f8fbff; border: 1px solid #bfdbfe; border-left: 3.5px solid #1e3a8a;
      border-radius: 6px; padding: 9px 12px; font-size: 11px; color: #334155; margin-top: 10px; line-height: 1.55;
    }}
    .page-break {{ page-break-before: always; break-before: page; margin-top: 22px; }}
    @media print {{
      body {{ background: #ffffff; font-size: 10.5px; }}
      .page-shell {{
        max-width: none; margin: 0; padding: 0; border: none; border-radius: 0; box-shadow: none;
      }}
      .no-print {{ display: none !important; }}
      .cover-title {{ background: transparent !important; box-shadow: none !important; }}
      .page-break {{ margin-top: 0; }}
    }}
  </style>
</head>
<body>
  <div class="page-shell">
    <!-- 1쪽: 배치·면적·연간 요약 -->
    <header class="cover-header">
      <div class="cover-top">
        <div style="flex:1 1 480px;">
          <div class="cover-eyebrow">스마트팜 온실 3D 일영(태양 음영) 정량 분석 리포트 · NOAA/SPA Astronomical Model</div>
          <h1 class="cover-title" id="solar-report-title" contenteditable="true" spellcheck="false" title="클릭하여 리포트 제목을 직접 수정할 수 있습니다">{html.escape(title_clean)}</h1>
          <p class="cover-sub">
            좌표: 위도 {cfg.lat:.4f}°, 경도 {cfg.lon:.4f}° (UTC{tz_sign}{cfg.tz_offset:g}) &nbsp;·&nbsp;
            장축 방위각: {cfg.axis_deg:.1f}° &nbsp;·&nbsp;
            최저 보정고도: {cfg.limit_deg:.0f}° &nbsp;·&nbsp;
            분석 연도: {cfg.analysis_year}년 &nbsp;·&nbsp;
            원본: {html.escape(source_name)}
          </p>
        </div>
        <div style="min-width:210px;">
          <div class="meta-box">
            <div>검토 항목: <strong>관리동 3D 일영 영향 분석</strong></div>
            <div>격자 해상도: <strong>0.5m × 0.5m</strong></div>
            <div>생성 일시: {html.escape(generated_at)}</div>
          </div>
          <button type="button" class="print-btn no-print" onclick="window.print()">인쇄 / PDF 저장 (Ctrl+P)</button>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-k">재배구역 순면적 (복도 제외)</div>
          <div class="kpi-v">{geom['area_total']:,.0f} ㎡</div>
          <div class="kpi-s">구역 A {geom['area_a']:,.0f}㎡ · 구역 B {geom['area_b']:,.0f}㎡<br/>중앙 복도 폭 {cfg.corridor_w_m:.1f}m 제외</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-k">관리동 배치 및 높이</div>
          <div class="kpi-v">{html.escape(MGMT_SIDE_KR.get(cfg.mgmt_side, cfg.mgmt_side))}</div>
          <div class="kpi-s">규모 {cfg.mgmt_width_m:.1f}×{cfg.mgmt_length_m:.1f}m ({html.escape(MGMT_ALIGN_KR.get(cfg.mgmt_align, cfg.mgmt_align))})<br/>처마 {cfg.mgmt_eave_h_m:.1f}m / 최고 {cfg.mgmt_ridge_h_m:.1f}m</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-k">연간 일출~일몰 평균 음영률</div>
          <div class="kpi-v">{ak['annual_daylight_avg_ratio_pct']:.2f} %</div>
          <div class="kpi-s">연간 평균 음영 시간 {ak['annual_avg_shadow_min_per_day']:.1f} 분/일<br/>최대 음영일: {html.escape(ak['annual_max_ratio_day'])} ({ak['annual_max_daylight_ratio_pct']:.2f}%)</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-k">연간 09–15시 평균 음영률</div>
          <div class="kpi-v">{ak['annual_core_09_15_avg_ratio_pct']:.2f} %</div>
          <div class="kpi-s">핵심 광합성 시간대 기준<br/>연간 최대 도달 거리: {ak['annual_max_reach_m']:.1f} m</div>
        </div>
      </div>
    </header>

    <div class="sec-head">
      <span>1. 부지 배치 평면 개요 (재배구역 A·B 및 관리동)</span>
      <span class="sec-tag">SITE LAYOUT &amp; AREA SUMMARY</span>
    </div>
    <div class="img-box">
      <img src="data:image/png;base64,{layout_b64}" alt="부지 배치 평면 개요" />
    </div>

    <div class="sec-head">
      <span>2. 4절기(춘분·하지·추분·동지) 일영 정량 비교 요약 ({cfg.analysis_year}년)</span>
      <span class="sec-tag">SEASONAL SOLAR SHADOW SUMMARY</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>절기</th>
          <th>일출 / 남중 / 일몰</th>
          <th class="num">남중 고도</th>
          <th class="num">평균 음영 시간</th>
          <th class="num">하루 평균 음영률</th>
          <th class="num">09–15시 음영률</th>
          <th class="num">최대 음영 면적 (음영률)</th>
          <th class="num">최대 도달 거리</th>
        </tr>
      </thead>
      <tbody>
        {''.join(season_rows_html)}
      </tbody>
    </table>

    <!-- 2쪽: 절기별 누적 음영도 4장 -->
    <div class="page-break">
      <div class="sec-head" style="margin-top:0;">
        <span>3. 절기별 하루 누적 음영 히트맵 4종 (0.5m 정밀 격자 · 중앙 복도 제외)</span>
        <span class="sec-tag">SEASONAL CUMULATIVE HEATMAPS · 0.5m GRID</span>
      </div>
      <div class="img-box">
        <img src="data:image/png;base64,{hmap4_b64}" alt="절기별 누적 음영도 4장" />
      </div>
      <div class="note-box">
        <strong>해석 안내:</strong> 각 패널은 0.5m × 0.5m 격자 셀별 하루 누적 음영 지속 시간(분/일)을 동일 컬러 스케일로 비교한 결과입니다.
        중앙 복도(폭 {cfg.corridor_w_m:.1f}m)는 비재배 구간으로 마스킹하여 제외하였으며, 재배구역 A(하부)와 재배구역 B(상부)의 순작물 면적만을 대상으로 집계합니다.
      </div>
    </div>

    <!-- 3쪽: 시간대별 음영률 그래프 및 계산 기준 -->
    <div class="page-break">
      <div class="sec-head" style="margin-top:0;">
        <span>4. 절기별 시간대 음영률 비교 및 연간 월별 추이 ({cfg.analysis_year}년 365일)</span>
        <span class="sec-tag">HOURLY CURVES &amp; ANNUAL TREND</span>
      </div>
      <div class="img-box">
        <img src="data:image/png;base64,{curves_b64}" alt="시간대별 음영률 및 월별 추이 그래프" />
      </div>

      <div class="sec-head">
        <span>5. 천문 궤도 및 음영 계산 기준 (Calculation Basis)</span>
        <span class="sec-tag">NOAA/SPA METHODOLOGY</span>
      </div>
      <div class="note-box">
        <strong>① 태양 위치 계산:</strong> 외부 API 없이 NOAA/SPA 근사 천문 알고리즘(Meeus 율리우스일·황도경사·균시차·진태양시·시간각)으로 분 단위 태양 기하 고도와 방위각을 산출하고, NOAA 표준 구간별 대기 굴절 보정식을 적용합니다.<br/>
        <strong>② 일출·일몰 및 최저 고도 필터:</strong> 일출·일몰은 NOAA 표준 기하 고도 -0.833° 기준으로 산출하며, 극저고도 무한 그림자 왜곡을 방지하기 위해 설정된 최저 보정 고도(<strong>{cfg.limit_deg:.0f}°</strong>) 이상 구간만 유효 음영으로 집계합니다.<br/>
        <strong>③ 3D 투영 및 면적 산정:</strong> 관리동 박공지붕·처마·바닥 3D 정점을 지면(Z=0)으로 평행 투영한 2D 볼록껍질(Convex Hull)을 생성하고, Sutherland-Hodgman 해석적 다각형 클리핑으로 중앙 복도를 제외한 재배구역 A·B의 음영 면적(㎡)·음영률(%)·최대 도달 거리(m)를 계산합니다.<br/>
        <strong>④ 격자 누적 분석 및 유의사항:</strong> 하루 누적 음영 히트맵은 0.5m 격자·5분 간격으로 집계됩니다. 본 결과는 온실 골조 부재 자체의 국부 차광과 구름·주변 지형/인접 건물 음영은 제외한 <strong>관리동 건축물 단독 음영 영향 검토용</strong> 개념설계 자료입니다.
      </div>
    </div>
  </div>
  <script>
    (function() {{
      var el = document.getElementById("solar-report-title");
      if (!el) return;
      el.addEventListener("keydown", function(ev) {{
        if (ev.key === "Enter") {{ ev.preventDefault(); el.blur(); }}
      }});
      el.addEventListener("input", function() {{
        var t = (el.textContent || "").trim();
        document.title = (t || "3D 일영 분석 리포트") + " — 3D 일영 분석 리포트";
      }});
    }})();
  </script>
</body>
</html>
"""
    return doc_html.encode("utf-8")
