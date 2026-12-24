import json
import math
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from anastruct import SystemElements

st.set_page_config(
    page_title="온실 1D 구조해석 교차 검증기 (anastruct)",
    layout="wide",
)

st.title("온실 1D 구조해석 교차 검증기")
st.caption("greenhouse_feed_app7.html의 struct_analysis JSON(anastruct_pynite_v1)을 읽어 Python anastruct로 재계산·비교합니다.")

uploaded_file = st.file_uploader("struct_analysis JSON 파일 업로드", type=["json"])

if uploaded_file is None:
    st.info("좌측 또는 위 영역에 `greenhouse_feed_app7.html` → `02. 구조 · 기초 심화 해석` → `Python / 3D FEA JSON 내보내기`로 저장한 파일을 올려주세요.")
    st.stop()

try:
    data = json.load(uploaded_file)
except Exception as e:
    st.error(f"JSON 파일을 읽는 중 오류가 발생했습니다: {e}")
    st.stop()

required_keys = ["geometry", "material", "loads_kpa", "nodes", "elements", "supports"]
if not all(k in data for k in required_keys):
    st.error("지원하지 않는 JSON 구조입니다. `struct_analysis` 전용 내보내기 파일인지 확인해 주세요.")
    st.stop()

geom = data["geometry"]
mat = data["material"]
loads_kpa = data["loads_kpa"]
nodes = data["nodes"]
elements = data["elements"]
supports = data["supports"]

W = geom["span_m"]
S_bay = geom["section_bay_m"]
Hr = geom["roof_h_m"]
E_kpa = mat["E_mpa"] * 1000.0  # MPa -> kN/m^2

roof_slope_len = math.hypot(W / 2.0, Hr)
cos_alpha = (W / 2.0) / roof_slope_len
sin_alpha = Hr / roof_slope_len

dl = loads_kpa["DL"]
lc = loads_kpa["LL_crop"]
lm = loads_kpa["LL_maint"]
snow = loads_kpa["Snow"]
qz = loads_kpa["Wind_qz"]

LOAD_COMBOS = [
    ("LC1", "1.4D",                       (1.4, 0.0, 0.0, 0.0, 0.0)),
    ("LC2", "1.2D + 1.6(Lc+Lm) + 0.5S",   (1.2, 1.6, 1.6, 0.5, 0.0)),
    ("LC3", "1.2D + 1.6S + 1.0Lc",        (1.2, 1.0, 0.0, 1.6, 0.0)),
    ("LC4", "1.2D + 1.3W + 1.0Lc + 0.5S", (1.2, 1.0, 0.0, 0.5, 1.3)),
    ("LC5", "0.9D + 1.3W (양압·전도)",     (0.9, 0.0, 0.0, 0.0, 1.3)),
    ("SLS", "1.0D + 1.0Lc + 1.0S + 0.6W", (1.0, 1.0, 0.0, 1.0, 0.6)),
]


def solve_combo_anastruct(factors):
    fD, fLc, fLm, fS, fW = factors
    grav_kpa = fD * dl + fLc * lc + fLm * lm + fS * snow

    ss = SystemElements()
    node_map = {n["id"]: (n["x_m"], n["y_m"]) for n in nodes}
    elem_id_map = {}

    for idx, el in enumerate(elements):
        p1 = node_map[el["i"]]
        p2 = node_map[el["j"]]
        EA = E_kpa * el["A_m2"]
        EI = E_kpa * el["I_m4"]
        eid = ss.add_element(location=[p1, p2], EA=EA, EI=EI)
        elem_id_map[idx] = eid

    for sup in supports:
        px, py = node_map[sup["node"]]
        nid = ss.find_node_id(vertex=[px, py])
        if sup["rz"]:
            ss.add_support_fixed(node_id=nid)
        else:
            ss.add_support_hinged(node_id=nid)

    for idx, el in enumerate(elements):
        eid = elem_id_map[idx]
        role = el["role"]
        qx, qy = 0.0, 0.0

        if role == "col_windward":
            qx = fW * qz * 0.8 * S_bay
        elif role == "col_leeward":
            qx = fW * qz * 0.5 * S_bay
        elif role in ("rafter_left", "rafter_right"):
            qy = -grav_kpa * S_bay * cos_alpha
            if fW != 0.0:
                cp = 0.65 if role == "rafter_left" else 0.45
                p_norm = fW * qz * cp * S_bay
                if role == "rafter_left":
                    qx += -p_norm * sin_alpha
                    qy += +p_norm * cos_alpha
                else:
                    qx += +p_norm * sin_alpha
                    qy += +p_norm * cos_alpha

        ni = node_map[el["i"]]
        nj = node_map[el["j"]]
        L = math.hypot(nj[0] - ni[0], nj[1] - ni[1])
        c, s = (nj[0] - ni[0]) / L, (nj[1] - ni[1]) / L

        q_perp = -s * qx + c * qy
        q_para = c * qx + s * qy

        if abs(q_perp) > 1e-6:
            ss.q_load(q=q_perp, element_id=eid, direction="element")
        if abs(q_para) > 1e-6:
            ss.q_load(q=q_para, element_id=eid, direction="x" if abs(c) > abs(s) else "y")

    ss.solve()
    return ss


# 상단 모델 요약
m1, m2, m3, m4 = st.columns(4)
m1.metric("스키마 / 엔진", f"{data.get('python_solver_schema', '-')} / v{data.get('engine_version', '-')}")
m2.metric("대표 골조", f"{W}m × {geom.get('frame_spans', '-')}연동 (He {geom.get('eave_h_m', '-')}m)")
m3.metric("지점 조건", "고정 지점" if geom.get("base_support") == "fixed" else "핀 지점")
m4.metric("풍압 qz / 적설", f"{qz} / {snow} kPa")

# 전체 하중조합 해석 및 교차 비교표
js_results = {r["id"]: r for r in data.get("results_by_combo", [])}
comparison_rows = []
solved_systems = {}

for cid, cname, factors in LOAD_COMBOS:
    ss = solve_combo_anastruct(factors)
    solved_systems[cid] = ss

    reactions = ss.get_node_results_system()
    max_ry = max(abs(r["Fy"]) for r in reactions if r.get("Fy") is not None)
    max_rx = max(abs(r["Fx"]) for r in reactions if r.get("Fx") is not None)

    el_res = ss.get_element_results()
    max_m = max(max(abs(e["Mmax"]), abs(e["Mmin"])) for e in el_res)
    max_v = max(max(abs(e["Qmax"]), abs(e["Qmin"])) for e in el_res)

    js = js_results.get(cid, {})
    js_m = js.get("maxM_kNm")
    js_v = js.get("maxV_kN")

    comparison_rows.append({
        "조합": cid,
        "조합식": cname,
        "JS Ry(kN)": js.get("maxRyDown_kN"),
        "Py Ry(kN)": round(max_ry, 2),
        "JS Rx(kN)": js.get("maxRx_kN"),
        "Py Rx(kN)": round(max_rx, 2),
        "JS Mmax(kN·m)": js_m,
        "Py Mmax(kN·m)": round(max_m, 2),
        "M 오차(%)": round(abs(max_m - js_m) / js_m * 100, 2) if js_m else None,
        "JS Vmax(kN)": js_v,
        "Py Vmax(kN)": round(max_v, 2),
        "V 오차(%)": round(abs(max_v - js_v) / js_v * 100, 2) if js_v else None,
    })

df = pd.DataFrame(comparison_rows)

st.subheader("1. 하중 조합별 교차 검증표 (JS DSM vs Python anastruct)")
st.dataframe(df, use_container_width=True, hide_index=True)

csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
st.download_button("교차 검증표 CSV 다운로드", data=csv_bytes, file_name="struct_verification.csv", mime="text/csv")

# 다이어그램 출력
st.subheader("2. 하중 조합별 구조해석 다이어그램 (anastruct)")
default_combo = data.get("governing", {}).get("uls_combo_id", "LC3")
combo_ids = [c[0] for c in LOAD_COMBOS]
selected_cid = st.selectbox(
    "표시할 하중 조합 선택",
    combo_ids,
    index=combo_ids.index(default_combo) if default_combo in combo_ids else 2,
)

ss_plot = solved_systems[selected_cid]

col_a, col_b = st.columns(2)
with col_a:
    st.markdown(f"**BMD · 휨모멘트도 ({selected_cid})**")
    fig_m = ss_plot.show_bending_moment(figsize=(9, 4), show=False)
    st.pyplot(fig_m)
    plt.close(fig_m)

    st.markdown(f"**반력도 · Reaction Force ({selected_cid})**")
    fig_r = ss_plot.show_reaction_force(figsize=(9, 4), show=False)
    st.pyplot(fig_r)
    plt.close(fig_r)

with col_b:
    st.markdown(f"**SFD · 전단력도 ({selected_cid})**")
    fig_q = ss_plot.show_shear_force(figsize=(9, 4), show=False)
    st.pyplot(fig_q)
    plt.close(fig_q)

    st.markdown(f"**변형도 · Displacement ({selected_cid})**")
    fig_d = ss_plot.show_displacement(figsize=(9, 4), show=False)
    st.pyplot(fig_d)
    plt.close(fig_d)