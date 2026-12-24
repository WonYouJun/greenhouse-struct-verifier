import hashlib
import json
import math
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from anastruct import SystemElements

st.set_page_config(
    page_title="온실 1D 구조해석 교차 검증기 (anastruct)",
    layout="wide",
)

REQUIRED_TOP_KEYS = ["geometry", "material", "loads_kpa", "nodes", "elements", "supports"]
REQUIRED_GEOM_KEYS = ["span_m", "section_bay_m", "roof_h_m"]
REQUIRED_MAT_KEYS = ["E_mpa"]
REQUIRED_LOAD_KEYS = ["DL", "LL_crop", "LL_maint", "Snow", "Wind_qz"]

LOAD_COMBOS: list[tuple[str, str, tuple[float, float, float, float, float]]] = [
    ("LC1", "1.4D", (1.4, 0.0, 0.0, 0.0, 0.0)),
    ("LC2", "1.2D + 1.6(Lc+Lm) + 0.5S", (1.2, 1.6, 1.6, 0.5, 0.0)),
    ("LC3", "1.2D + 1.6S + 1.0Lc", (1.2, 1.0, 0.0, 1.6, 0.0)),
    ("LC4", "1.2D + 1.3W + 1.0Lc + 0.5S", (1.2, 1.0, 0.0, 0.5, 1.3)),
    ("LC5", "0.9D + 1.3W (양압·전도)", (0.9, 0.0, 0.0, 0.0, 1.3)),
    ("SLS", "1.0D + 1.0Lc + 1.0S + 0.6W", (1.0, 1.0, 0.0, 1.0, 0.6)),
]
COMBO_FORMULA_MAP = {cid: cname for cid, cname, _ in LOAD_COMBOS}
DEFAULT_ERROR_THRESHOLD_PCT = 5.0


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


def solve_combo_anastruct(
    data: dict[str, Any],
    factors: tuple[float, float, float, float, float],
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

    f_d, f_lc, f_lm, f_s, f_w = factors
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

        ni = node_map[el["i"]]
        nj = node_map[el["j"]]
        length = math.hypot(nj[0] - ni[0], nj[1] - ni[1])
        if length <= 1e-9:
            continue

        c = (nj[0] - ni[0]) / length
        s = (nj[1] - ni[1]) / length

        # 전역 분포하중 (qx, qy) -> 부재 직각(element) 및 길이 방향(parallel) 성분 분해
        q_perp = -s * qx + c * qy
        q_para = c * qx + s * qy

        if abs(q_perp) > 1e-6:
            ss.q_load(q=q_perp, element_id=eid, direction="element")
        if abs(q_para) > 1e-6:
            ss.q_load(q=q_para, element_id=eid, direction="parallel")

    ss.solve()
    return ss, support_node_ids


@st.cache_resource(show_spinner="6개 하중 조합에 대해 Python anastruct 해석을 수행하는 중입니다...")
def run_all_combos(
    file_hash: str,
    _data: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, SystemElements]]:
    """6개 하중 조합을 모두 해석하고 교차 검증표와 해석 시스템 객체를 반환합니다."""
    _ = file_hash  # 캐시 키 용도
    js_results = {
        r["id"]: r
        for r in _data.get("results_by_combo", [])
        if isinstance(r, dict) and "id" in r
    }

    comparison_rows: list[dict[str, Any]] = []
    solved_systems: dict[str, SystemElements] = {}

    for cid, cname, factors in LOAD_COMBOS:
        ss, support_node_ids = solve_combo_anastruct(_data, factors)
        solved_systems[cid] = ss

        max_ry, max_rx = extract_max_support_reactions(ss, support_node_ids)
        max_m, max_v = extract_max_member_forces(ss)

        js = js_results.get(cid, {})
        js_ry = js.get("maxRyDown_kN")
        js_rx = js.get("maxRx_kN")
        js_m = js.get("maxM_kNm")
        js_v = js.get("maxV_kN")

        comparison_rows.append(
            {
                "조합": cid,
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

    return pd.DataFrame(comparison_rows), solved_systems


def style_error_dataframe(df: pd.DataFrame, threshold_pct: float) -> Any:
    """오차 기준을 초과하는 M/V 오차 셀을 시각적으로 강조합니다."""

    def highlight_exceed(val: Any) -> str:
        if pd.isna(val):
            return ""
        try:
            if float(val) > threshold_pct:
                return "background-color: rgba(239, 68, 68, 0.16); color: #b91c1c; font-weight: 600;"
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


def render_diagram(title: str, plot_fn: Any) -> None:
    """anastruct 그래프를 안전하게 렌더링하고 Matplotlib 메모리를 해제합니다."""
    st.markdown(f"**{title}**")
    fig = None
    try:
        fig = plot_fn(figsize=(9, 4.5), show=False)
        if fig is None:
            st.info("표시할 다이어그램 데이터가 없습니다.")
        else:
            st.pyplot(fig, use_container_width=True)
    except Exception as exc:
        st.warning(f"{title} 렌더링 중 오류가 발생했습니다: {exc}")
    finally:
        if fig is not None:
            plt.close(fig)


# ---------------------------------------------------------------------------
# 헤더 및 파일 업로드
# ---------------------------------------------------------------------------
st.title("온실 1D 구조해석 교차 검증기")
st.caption(
    "greenhouse_feed_app7.html의 struct_analysis JSON (anastruct_pynite_v1)을 읽어 "
    "Python anastruct로 6개 하중 조합을 재계산·교차 검증합니다. (단위계: kN, m)"
)

uploaded_file = st.file_uploader(
    "struct_analysis JSON 파일 업로드",
    type=["json"],
    help="greenhouse_feed_app7.html → 02. 구조 · 기초 심화 해석 → Python / 3D FEA JSON 내보내기 파일",
)

if uploaded_file is None:
    st.info(
        "상단 영역에 `greenhouse_feed_app7.html` → `02. 구조 · 기초 심화 해석` → "
        "`Python / 3D FEA JSON 내보내기`로 저장한 `struct_analysis` JSON 파일을 업로드해 주세요."
    )
    st.stop()

raw_bytes = uploaded_file.getvalue()
try:
    data = json.loads(raw_bytes.decode("utf-8-sig"))
except Exception as exc:
    st.error(f"JSON 파일을 파싱하는 중 오류가 발생했습니다: {exc}")
    st.stop()

validation_errors = validate_struct_json(data)
if validation_errors:
    st.error(
        "지원하지 않는 JSON 구조입니다. `struct_analysis` 전용 내보내기 파일인지 확인해 주세요.\n\n"
        + "\n".join(f"- {msg}" for msg in validation_errors)
    )
    st.stop()

schema_name = str(data.get("python_solver_schema", "-"))
if schema_name != "anastruct_pynite_v1":
    st.warning(
        f"스키마 버전이 `anastruct_pynite_v1`이 아닙니다 (감지된 값: `{schema_name}`). "
        "필수 키가 존재하여 해석을 계속 진행하지만 결과를 주의 깊게 확인해 주세요."
    )

# ---------------------------------------------------------------------------
# 상단 요약 KPI (4컬럼)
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

m1, m2, m3, m4 = st.columns(4)
m1.metric("스키마 / 엔진 버전", f"{schema_name} / {ver_display}")
m2.metric("대표 골조", f"{span_w} m × {frame_spans}연동, He {eave_h} m")
m3.metric("지점 조건", support_label)
m4.metric("풍압 qz / 적설하중", f"{qz_val:.2f} / {snow_val:.2f} kPa")

st.divider()

# ---------------------------------------------------------------------------
# 6개 하중 조합 해석 실행
# ---------------------------------------------------------------------------
file_hash = hashlib.sha256(raw_bytes).hexdigest()
try:
    df, solved_systems = run_all_combos(file_hash, data)
except Exception as exc:
    st.error(f"Python anastruct 구조해석 중 오류가 발생했습니다: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# 섹션 1: 하중 조합별 교차 검증표
# ---------------------------------------------------------------------------
header_col, tol_col = st.columns([4, 1])
with header_col:
    st.subheader("1. 하중 조합별 교차 검증표 (JS DSM vs Python anastruct)")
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

# 오차 기준 초과 점검 및 안내
exceeded_messages: list[str] = []
has_js_comparison = df["M 오차(%)"].notna().any() or df["V 오차(%)"].notna().any()

for _, row in df.iterrows():
    m_err = row["M 오차(%)"]
    v_err = row["V 오차(%)"]
    issues: list[str] = []
    if pd.notna(m_err) and float(m_err) > error_threshold:
        issues.append(f"M 오차 {float(m_err):.2f}%")
    if pd.notna(v_err) and float(v_err) > error_threshold:
        issues.append(f"V 오차 {float(v_err):.2f}%")
    if issues:
        exceeded_messages.append(f"**{row['조합']}** ({', '.join(issues)})")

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

csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="교차 검증표 CSV 다운로드 (UTF-8 BOM)",
    data=csv_bytes,
    file_name="struct_verification.csv",
    mime="text/csv",
)

st.divider()

# ---------------------------------------------------------------------------
# 섹션 2: 구조해석 다이어그램 (2×2 레이아웃)
# ---------------------------------------------------------------------------
st.subheader("2. 구조해석 다이어그램 (anastruct)")

governing_uls = data.get("governing", {}).get("uls_combo_id", "LC3")
combo_ids = [c[0] for c in LOAD_COMBOS]
default_idx = combo_ids.index(governing_uls) if governing_uls in combo_ids else 2

selected_cid = st.selectbox(
    "표시할 하중 조합 선택",
    options=combo_ids,
    index=default_idx,
    format_func=lambda cid: f"{cid} · {COMBO_FORMULA_MAP[cid]}"
    + (" [지배 ULS]" if cid == governing_uls else ""),
)

ss_plot = solved_systems[selected_cid]

row1_col1, row1_col2 = st.columns(2)
with row1_col1:
    render_diagram(f"BMD · 휨모멘트도 ({selected_cid})", ss_plot.show_bending_moment)
with row1_col2:
    render_diagram(f"SFD · 전단력도 ({selected_cid})", ss_plot.show_shear_force)

row2_col1, row2_col2 = st.columns(2)
with row2_col1:
    render_diagram(f"반력도 · Reaction Force ({selected_cid})", ss_plot.show_reaction_force)
with row2_col2:
    render_diagram(f"변형도 · Displacement ({selected_cid})", ss_plot.show_displacement)
