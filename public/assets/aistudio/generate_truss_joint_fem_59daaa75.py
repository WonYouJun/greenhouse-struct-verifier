#!/usr/bin/env python3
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
GOVERNING_COMBO_ID: str = "LC3"
GOVERNING_COMBO_FORMULA: str = "1.2D + 1.6S + 1.0Lc"

# 하중 조건 (PyNite 3D 지배 조합 자동 추출, 단위: kN / kN·m)
P_COL_KN: float = 40.55              # 기둥 최대 축력 (max_Ry_kN 기준, 압축 하향)
V_COL_KN: float = 0.09              # 기둥/지점 최대 수평 전단력 (max_Rx_kN)
V_MAX_FRAME_KN: float = 15.10        # 프레임 최대 전단력 (참고용)
M_MAX_FRAME_KNM: float = 18.43      # 프레임 최대 휨모멘트 (참고용)
MAX_TOP_CHORD_KN: float = 11.92  # 트러스 상현재 단부 최대 축력 (압축)
MAX_BOT_CHORD_KN: float = 13.52  # 트러스 하현재 단부 최대 축력 (인장)
MAX_WEB_KN: float = 6.01              # 트러스 사재 최대 축력 (참고용)

# 단면 규격 및 트러스 기하 (mm)
COL_SPEC: str = "RHS 125x75x3.2t"
RAFTER_SPEC: str = "RHS 75x45x3.2t"
CHORD_SPEC: str = "RHS 75x45x3.2t"
WEB_SPEC: str = "SHS 25x25x2.3t"
TRUSS_HEIGHT_MM: float = 600.0
TRUSS_PANEL_DX_MM: float = 1333.3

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

# 강재 물성 (SS275 기준)
MATERIAL_NAME: str = "SS275 Structural Steel"
MATERIAL_E_MPA: float = 205000.0       # 탄성계수 205,000 MPa
MATERIAL_POISSON: float = 0.30          # 포아송비 0.30
MATERIAL_FY_MPA: float = 275.0     # 항복강도 275 MPa
ALLOWABLE_STRESS_MPA: float = 120.0     # 참고 허용응력 120 MPa (국부 집중응력 비교 기준)
MATERIAL_DENSITY_KG_M3: float = 7850.0

# 기본 FEM 메쉬 설정 (Gmsh)
MESH_MAX_SIZE_MM: float = 24.0
MESH_MIN_SIZE_MM: float = 4.0
MESH_ELEMENT_ORDER: str = "2nd"         # 2차 사면체 요소(C3D10) 권장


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
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]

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

    # 트러스 사재 패널 피치 (서브모델 길이 내 1~2개 사재 배치)
    half_panel = min(max(TRUSS_PANEL_DX_MM * 0.5, truss_h * 0.85), CHORD_LENGTH_MM * 0.44)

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
        "x_col_face": x_col_face,
        "x_ep_outer": x_ep_outer,
        "x_chord_end": x_chord_end,
        "ep_w": ep_w,
        "ep_z_min": ep_z_min,
        "ep_z_max": ep_z_max,
        "bolt_centers": bolt_centers,
        "half_panel": half_panel,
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
    """XZ 평면 내 대각 사재 중공 사각관을 생성하고 상·하현재 내부 침투분을 깔끔히 트리밍합니다."""
    v1 = FreeCAD.Vector(*p1)
    v2 = FreeCAD.Vector(*p2)
    axis = v2.sub(v1)
    L = axis.Length
    if L < 10.0:
        return None
    u = FreeCAD.Vector(axis.x / L, axis.y / L, axis.z / L)
    # XZ 평면 법선 = Y축
    w = FreeCAD.Vector(0.0, 1.0, 0.0)
    v = w.cross(u)
    v.normalize()

    # 양단을 약간 연장해 압출한 뒤 clip_box와 common 연산해 현재 면에 밀착 절단
    ext = max(h, 40.0)
    p_start = v1.sub(u.multiply(ext))
    full_axis = u.multiply(L + 2.0 * ext)

    def _rect_face(hh: float, bb: float) -> Any:
        dh = v.multiply(hh / 2.0)
        db = w.multiply(bb / 2.0)
        c1 = p_start.add(dh).add(db)
        c2 = p_start.add(dh).sub(db)
        c3 = p_start.sub(dh).sub(db)
        c4 = p_start.sub(dh).add(db)
        return Part.Face(Part.makePolygon([c1, c2, c3, c4, c1]))

    outer_f = _rect_face(h, b)
    if h - 2.0 * t > 2.0 and b - 2.0 * t > 2.0:
        profile_f = outer_f.cut(_rect_face(h - 2.0 * t, b - 2.0 * t))
    else:
        profile_f = outer_f

    raw_tube = profile_f.extrude(full_axis)
    return raw_tube.common(clip_box)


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

    # 7) 대각 사재 (Warren 지그재그 2개 사재: 상부 접합점 -> 하부 패널점 -> 상부 2차 패널점)
    clip_box = Part.makeBox(
        CHORD_LENGTH_MM - 20.0,
        max(lay["web_b"], lay["ch_b"]) + 40.0,
        (z_clear_top - z_clear_bot) + 2.0 * overlap,
        FreeCAD.Vector(
            lay["x_ep_outer"] + 1.0,
            -(max(lay["web_b"], lay["ch_b"]) + 40.0) / 2.0,
            z_clear_bot - overlap,
        ),
    )
    x_w0 = lay["x_ep_outer"] + 65.0
    x_w1 = x_w0 + lay["half_panel"]
    x_w2 = min(x_w1 + lay["half_panel"], lay["x_chord_end"] - 80.0)

    w1 = _make_inclined_web_tube(
        Part, FreeCAD, (x_w0, 0.0, lay["z_top"]), (x_w1, 0.0, lay["z_bot"]), lay["web_h"], lay["web_b"], lay["web_t"], clip_box
    )
    if w1 is not None:
        parts.append(w1)

    if x_w2 - x_w1 > 120.0:
        w2 = _make_inclined_web_tube(
            Part, FreeCAD, (x_w1, 0.0, lay["z_bot"]), (x_w2, 0.0, lay["z_top"]), lay["web_h"], lay["web_b"], lay["web_t"], clip_box
        )
        if w2 is not None:
            parts.append(w2)

    # 8) 단일 FEM 솔리드 병합 (multiFuse + removeSplitter -> 안정적인 사면체 메쉬)
    try:
        fused = parts[0].multiFuse(parts[1:])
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
    """FreeCAD 0.20 / 0.21 / 1.0 버전 차이를 흡수해 하중(N)을 안전하게 설정합니다."""
    try:
        force_obj.Force = float(force_n)
    except Exception:
        force_obj.Force = f"{float(force_n):.2f} N"


def generate_truss_joint_fem(out_dir: str = ".", run_mesh: bool = False, run_fem: bool = False) -> None:
    """FreeCAD FEM 해석 문서(truss_joint_fem.FCStd)와 STEP 서브모델을 생성합니다."""
    try:
        import FreeCAD  # type: ignore
        import Part  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "FreeCAD Python 모듈을 찾을 수 없습니다. "
            "PC에 설치된 FreeCAD GUI 또는 `freecadcmd generate_truss_joint_fem.py`로 실행해 주세요."
        ) from exc

    os.makedirs(out_dir, exist_ok=True)
    doc = FreeCAD.newDocument("TrussJoint_FEM_Analysis")
    lay = compute_submodel_layout()

    print(
        f"[INFO] 기둥-트러스 접합부 FEM 서브모델 생성 시작 "
        f"(조합 {GOVERNING_COMBO_ID}: P_col={P_COL_KN:.2f} kN, V_col={V_COL_KN:.2f} kN, "
        f"상현재={MAX_TOP_CHORD_KN:.2f} kN, 하현재={MAX_BOT_CHORD_KN:.2f} kN)"
    )

    # 1) 3D 서브모델 솔리드 생성 및 등록
    joint_solid = build_joint_solid(FreeCAD, Part, lay)
    joint_obj = doc.addObject("Part::Feature", "TrussJoint_FEM_Body")
    joint_obj.Label = f"TrussJoint_FEM_Body ({COL_SPEC} + {CHORD_SPEC})"
    joint_obj.Shape = joint_solid
    if getattr(FreeCAD, "GuiUp", False) and hasattr(joint_obj, "ViewObject") and joint_obj.ViewObject is not None:
        joint_obj.ViewObject.ShapeColor = (0.30, 0.45, 0.62)

    # 참고용 STEP 형상 파일도 함께 저장
    step_path = os.path.join(out_dir, "truss_joint_submodel.step")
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
        doc.saveAs(os.path.join(out_dir, "truss_joint_fem.FCStd"))
        return

    analysis = ObjectsFem.makeAnalysis(doc, "FEM_Analysis_TrussJoint")

    # CalculiX 솔버 객체
    try:
        solver = ObjectsFem.makeSolverCalculiX(doc, "SolverCalculiX")
    except Exception:
        solver = ObjectsFem.makeSolverCalculixCcxTools(doc, "SolverCalculiX")
    if hasattr(solver, "AnalysisType"):
        solver.AnalysisType = "static"
    analysis.addObject(solver)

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
    fcstd_path = os.path.join(out_dir, "truss_joint_fem.FCStd")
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
        default=".",
        help="truss_joint_fem.FCStd / truss_joint_submodel.step 저장 폴더 (기본값: 현재 폴더)",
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
