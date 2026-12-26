export interface StructNode {
  id: number | string;
  x_m: number;
  y_m: number;
}

export interface StructElement {
  id?: number | string;
  i: number | string;
  j: number | string;
  A_m2: number;
  I_m4: number;
  role: 'col_windward' | 'col_leeward' | 'col_interior' | 'rafter_left' | 'rafter_right' | string;
}

export interface StructSupport {
  node: number | string;
  rx?: boolean;
  ry?: boolean;
  rz?: boolean;
}

export interface JsComboResult {
  id: string;
  maxRyDown_kN?: number;
  maxRx_kN?: number;
  maxM_kNm?: number;
  maxV_kN?: number;
}

export interface StructAnalysisJson {
  python_solver_schema?: string;
  engine_version?: string;
  geometry: {
    span_m: number;
    frame_spans?: number;
    eave_h_m?: number;
    roof_h_m: number;
    section_bay_m: number;
    base_support?: 'fixed' | 'pinned' | string;
  };
  material: {
    E_mpa: number;
    Fy_mpa?: number;
  };
  loads_kpa: {
    DL: number;
    LL_crop: number;
    LL_maint: number;
    Snow: number;
    Wind_qz: number;
    seismic_cs?: number;
  };
  seismic?: {
    cs?: number;
    seismic_cs?: number;
  };
  nodes: StructNode[];
  elements: StructElement[];
  supports: StructSupport[];
  governing?: {
    uls_combo_id?: string;
  };
  results_by_combo?: JsComboResult[];
}

export interface LoadComboDef {
  id: string;
  formula: string;
  factors: [number, number, number, number, number, number]; // fD, fLc, fLm, fS, fW, fE
}

export const DEFAULT_SEISMIC_CS = 0.08;

export const LOAD_COMBOS: LoadComboDef[] = [
  { id: 'LC1', formula: '1.4D', factors: [1.4, 0.0, 0.0, 0.0, 0.0, 0.0] },
  { id: 'LC2', formula: '1.2D + 1.6(Lc+Lm) + 0.5S', factors: [1.2, 1.6, 1.6, 0.5, 0.0, 0.0] },
  { id: 'LC3', formula: '1.2D + 1.6S + 1.0Lc', factors: [1.2, 1.0, 0.0, 1.6, 0.0, 0.0] },
  { id: 'LC4', formula: '1.2D + 1.3W + 1.0Lc + 0.5S', factors: [1.2, 1.0, 0.0, 0.5, 1.3, 0.0] },
  { id: 'LC5', formula: '0.9D + 1.3W (양압·전도)', factors: [0.9, 0.0, 0.0, 0.0, 1.3, 0.0] },
  { id: 'LC6', formula: '1.2D + 1.0E + 1.0Lc + 0.2S (지진)', factors: [1.2, 1.0, 0.0, 0.2, 0.0, 1.0] },
  { id: 'SLS', formula: '1.0D + 1.0Lc + 1.0S + 0.6W', factors: [1.0, 1.0, 0.0, 1.0, 0.6, 0.0] },
];

export function extractSeismicCs(data: StructAnalysisJson): number {
  const candidates = [data.loads_kpa?.seismic_cs, data.seismic?.cs, data.seismic?.seismic_cs];
  for (const c of candidates) {
    if (typeof c === 'number' && Number.isFinite(c)) {
      return Math.max(0, Math.min(0.4, c));
    }
  }
  return DEFAULT_SEISMIC_CS;
}

export interface ElementDiagramData {
  index: number;
  role: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  c: number;
  s: number;
  length: number;
  samples: {
    x: number;
    y: number;
    M: number;
    V: number;
    dx: number;
    dy: number;
  }[];
  maxAbsM: number;
  maxAbsV: number;
}

export interface SupportReaction {
  nodeId: number | string;
  x: number;
  y: number;
  rx: number;
  ry: number;
  mz: number;
  fixed: boolean;
}

export interface ComboSolution {
  id: string;
  formula: string;
  maxRy: number;
  maxRx: number;
  maxM: number;
  maxV: number;
  maxDispMm: number;
  elements: ElementDiagramData[];
  reactions: SupportReaction[];
}

export interface ComparisonRow {
  comboId: string;
  formula: string;
  jsRy: number | null;
  pyRy: number;
  jsRx: number | null;
  pyRx: number;
  jsM: number | null;
  pyM: number;
  mErrPct: number | null;
  jsV: number | null;
  pyV: number;
  vErrPct: number | null;
}

export const REQUIRED_TOP_KEYS = [
  'geometry',
  'material',
  'loads_kpa',
  'nodes',
  'elements',
  'supports',
] as const;

export function validateStructJson(data: unknown): string[] {
  const errors: string[] = [];
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    return ['JSON 최상위 구조는 객체(object) 형태여야 합니다.'];
  }
  const obj = data as Record<string, unknown>;
  const missingTop = REQUIRED_TOP_KEYS.filter((k) => !(k in obj));
  if (missingTop.length > 0) {
    errors.push(`필수 최상위 키 누락: ${missingTop.join(', ')}`);
    return errors;
  }

  const geom = obj.geometry as Record<string, unknown>;
  for (const k of ['span_m', 'section_bay_m', 'roof_h_m']) {
    if (!geom || typeof geom[k] !== 'number') {
      errors.push(`geometry.${k} 숫자 항목이 누락되었습니다.`);
    }
  }

  const mat = obj.material as Record<string, unknown>;
  if (!mat || typeof mat.E_mpa !== 'number') {
    errors.push('material.E_mpa 숫자 항목이 누락되었습니다.');
  }

  const loads = obj.loads_kpa as Record<string, unknown>;
  for (const k of ['DL', 'LL_crop', 'LL_maint', 'Snow', 'Wind_qz']) {
    if (!loads || typeof loads[k] !== 'number') {
      errors.push(`loads_kpa.${k} 숫자 항목이 누락되었습니다.`);
    }
  }

  for (const k of ['nodes', 'elements', 'supports'] as const) {
    if (!Array.isArray(obj[k]) || (obj[k] as unknown[]).length === 0) {
      errors.push(`${k} 항목은 비어 있지 않은 배열이어야 합니다.`);
    }
  }

  return errors;
}

function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(M[row][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = row;
      }
    }
    if (maxVal < 1e-12) {
      throw new Error('강성 행렬이 특이(singular)합니다. 지점 구속 조건을 확인해 주세요.');
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      if (Math.abs(factor) < 1e-15) continue;
      for (let j = col; j <= n; j++) {
        M[row][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

function safeRelError(pyVal: number, jsVal?: number | null): number | null {
  if (jsVal === undefined || jsVal === null || Number.isNaN(jsVal)) return null;
  if (Math.abs(jsVal) < 1e-9) {
    return Math.abs(pyVal) < 1e-6 ? 0.0 : null;
  }
  return Number(((Math.abs(pyVal - jsVal) / Math.abs(jsVal)) * 100).toFixed(2));
}

export function solveComboDsm(
  data: StructAnalysisJson,
  combo: LoadComboDef,
  seismicCsOverride?: number,
): ComboSolution {
  const { geometry, material, loads_kpa, nodes, elements, supports } = data;
  const W = geometry.span_m;
  const S_bay = geometry.section_bay_m;
  const Hr = geometry.roof_h_m;
  const E_kpa = material.E_mpa * 1000.0;

  const roofSlopeLen = Math.hypot(W / 2.0, Hr);
  const cosAlpha = (W / 2.0) / roofSlopeLen;
  const sinAlpha = Hr / roofSlopeLen;

  const [fD, fLc, fLm, fS, fW, fE = 0] = combo.factors;
  const csVal = seismicCsOverride !== undefined ? seismicCsOverride : extractSeismicCs(data);
  const gravKpa =
    fD * loads_kpa.DL +
    fLc * loads_kpa.LL_crop +
    fLm * loads_kpa.LL_maint +
    fS * loads_kpa.Snow;

  const nodeIndex = new Map<string, number>();
  nodes.forEach((n, idx) => nodeIndex.set(String(n.id), idx));
  const nDof = nodes.length * 3;

  const K: number[][] = Array.from({ length: nDof }, () => new Array(nDof).fill(0));
  const F: number[] = new Array(nDof).fill(0);

  interface ElemPrepared {
    el: StructElement;
    idx: number;
    ni: number;
    nj: number;
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    L: number;
    c: number;
    s: number;
    EA: number;
    EI: number;
    qPerp: number;
    qPara: number;
    kLoc: number[][];
    fEqLoc: number[];
    T: number[][];
  }

  const prepared: ElemPrepared[] = [];

  elements.forEach((el, idx) => {
    const ni = nodeIndex.get(String(el.i));
    const nj = nodeIndex.get(String(el.j));
    if (ni === undefined || nj === undefined) {
      throw new Error(`부재 ${idx}의 절점 ID(${el.i}, ${el.j})를 찾을 수 없습니다.`);
    }
    const p1 = nodes[ni];
    const p2 = nodes[nj];
    const L = Math.hypot(p2.x_m - p1.x_m, p2.y_m - p1.y_m);
    const c = (p2.x_m - p1.x_m) / L;
    const s = (p2.y_m - p1.y_m) / L;

    const EA = E_kpa * el.A_m2;
    const EI = E_kpa * el.I_m4;

    let qx = 0.0;
    let qy = 0.0;
    if (el.role === 'col_windward') {
      qx = fW * loads_kpa.Wind_qz * 0.8 * S_bay;
    } else if (el.role === 'col_leeward') {
      qx = fW * loads_kpa.Wind_qz * 0.5 * S_bay;
    } else if (el.role === 'rafter_left' || el.role === 'rafter_right') {
      qy = -gravKpa * S_bay * cosAlpha;
      if (fW !== 0.0) {
        const cp = el.role === 'rafter_left' ? 0.65 : 0.45;
        const pNorm = fW * loads_kpa.Wind_qz * cp * S_bay;
        if (el.role === 'rafter_left') {
          qx += -pNorm * sinAlpha;
          qy += pNorm * cosAlpha;
        } else {
          qx += pNorm * sinAlpha;
          qy += pNorm * cosAlpha;
        }
      }
    }

    const qPerp = -s * qx + c * qy;
    const qPara = c * qx + s * qy;

    const a = EA / L;
    const b1 = (12 * EI) / (L * L * L);
    const b2 = (6 * EI) / (L * L);
    const b3 = (4 * EI) / L;
    const b4 = (2 * EI) / L;

    const kLoc: number[][] = [
      [a, 0, 0, -a, 0, 0],
      [0, b1, b2, 0, -b1, b2],
      [0, b2, b3, 0, -b2, b4],
      [-a, 0, 0, a, 0, 0],
      [0, -b1, -b2, 0, b1, -b2],
      [0, b2, b4, 0, -b2, b3],
    ];

    const T: number[][] = [
      [c, s, 0, 0, 0, 0],
      [-s, c, 0, 0, 0, 0],
      [0, 0, 1, 0, 0, 0],
      [0, 0, 0, c, s, 0],
      [0, 0, 0, -s, c, 0],
      [0, 0, 0, 0, 0, 1],
    ];

    const fEqLoc = [
      (qPara * L) / 2,
      (qPerp * L) / 2,
      (qPerp * L * L) / 12,
      (qPara * L) / 2,
      (qPerp * L) / 2,
      -(qPerp * L * L) / 12,
    ];

    // Assemble Ke = T^T * kLoc * T and Fe = T^T * fEqLoc
    const kT: number[][] = Array.from({ length: 6 }, () => new Array(6).fill(0));
    for (let r = 0; r < 6; r++) {
      for (let col = 0; col < 6; col++) {
        let sum = 0;
        for (let m = 0; m < 6; m++) sum += kLoc[r][m] * T[m][col];
        kT[r][col] = sum;
      }
    }

    const dofs = [ni * 3, ni * 3 + 1, ni * 3 + 2, nj * 3, nj * 3 + 1, nj * 3 + 2];
    for (let r = 0; r < 6; r++) {
      let fe = 0;
      for (let m = 0; m < 6; m++) fe += T[m][r] * fEqLoc[m];
      F[dofs[r]] += fe;

      for (let col = 0; col < 6; col++) {
        let ke = 0;
        for (let m = 0; m < 6; m++) ke += T[m][r] * kT[m][col];
        K[dofs[r]][dofs[col]] += ke;
      }
    }

    prepared.push({
      el,
      idx,
      ni,
      nj,
      x1: p1.x_m,
      y1: p1.y_m,
      x2: p2.x_m,
      y2: p2.y_m,
      L,
      c,
      s,
      EA,
      EI,
      qPerp,
      qPara,
      kLoc,
      fEqLoc,
      T,
    });
  });

  // Equivalent static horizontal seismic point loads at eave-level column top nodes
  if (Math.abs(fE) > 1e-9 && csVal > 0) {
    const wEffKpa = loads_kpa.DL + 0.25 * loads_kpa.LL_crop;
    if (wEffKpa > 0) {
      let eaveH = geometry.eave_h_m;
      if (eaveH === undefined) {
        const colTopYs = elements
          .filter((el) => String(el.role).startsWith('col_'))
          .map((el) => {
            const ni = nodeIndex.get(String(el.i));
            const nj = nodeIndex.get(String(el.j));
            return Math.max(ni !== undefined ? nodes[ni].y_m : 0, nj !== undefined ? nodes[nj].y_m : 0);
          });
        eaveH = colTopYs.length > 0 ? Math.max(...colTopYs) : 4.0;
      }

      const eaveEntries = new Map<number, { x: number; role: string }>();
      elements.forEach((el) => {
        if (String(el.role).startsWith('col_')) {
          const ni = nodeIndex.get(String(el.i));
          const nj = nodeIndex.get(String(el.j));
          if (ni === undefined || nj === undefined) return;
          const topIdx = nodes[nj].y_m >= nodes[ni].y_m ? nj : ni;
          if (Math.abs(nodes[topIdx].y_m - eaveH!) <= 1e-2) {
            eaveEntries.set(topIdx, { x: nodes[topIdx].x_m, role: el.role });
          }
        }
      });

      if (eaveEntries.size === 0) {
        nodes.forEach((n, idx) => {
          if (Math.abs(n.y_m - eaveH!) <= 1e-2) {
            eaveEntries.set(idx, { x: n.x_m, role: '' });
          }
        });
      }

      if (eaveEntries.size > 0) {
        const xs = Array.from(eaveEntries.values()).map((e) => e.x);
        const minX = Math.min(...xs);
        const maxX = Math.max(...xs);
        eaveEntries.forEach(({ x, role }, nodeIdx) => {
          const isOuter =
            role === 'col_windward' ||
            role === 'col_leeward' ||
            Math.abs(x - minX) <= 1e-3 ||
            Math.abs(x - maxX) <= 1e-3;
          const tribW = isOuter ? 0.5 * W : W;
          const fxSeis = fE * csVal * wEffKpa * S_bay * tribW;
          F[nodeIdx * 3] += fxSeis;
        });
      }
    }
  }

  const fixedDofs = new Set<number>();
  supports.forEach((sup) => {
    const ni = nodeIndex.get(String(sup.node));
    if (ni === undefined) return;
    if (sup.rx ?? true) fixedDofs.add(ni * 3);
    if (sup.ry ?? true) fixedDofs.add(ni * 3 + 1);
    if (sup.rz) fixedDofs.add(ni * 3 + 2);
  });

  const freeDofs: number[] = [];
  for (let d = 0; d < nDof; d++) {
    if (!fixedDofs.has(d)) freeDofs.push(d);
  }

  const Kff = freeDofs.map((r) => freeDofs.map((c) => K[r][c]));
  const Ff = freeDofs.map((r) => F[r]);
  const uf = freeDofs.length > 0 ? solveLinearSystem(Kff, Ff) : [];

  const u = new Array(nDof).fill(0);
  freeDofs.forEach((d, i) => {
    u[d] = uf[i];
  });

  // Support reactions R = K * u - F
  const R = new Array(nDof).fill(0);
  for (let r = 0; r < nDof; r++) {
    let ku = 0;
    for (let c = 0; c < nDof; c++) ku += K[r][c] * u[c];
    R[r] = ku - F[r];
  }

  const reactions: SupportReaction[] = supports.map((sup) => {
    const ni = nodeIndex.get(String(sup.node)) ?? 0;
    const node = nodes[ni];
    return {
      nodeId: sup.node,
      x: node.x_m,
      y: node.y_m,
      rx: R[ni * 3],
      ry: R[ni * 3 + 1],
      mz: R[ni * 3 + 2],
      fixed: Boolean(sup.rz),
    };
  });

  const maxRy = reactions.reduce((m, r) => Math.max(m, Math.abs(r.ry)), 0);
  const maxRx = reactions.reduce((m, r) => Math.max(m, Math.abs(r.rx)), 0);

  let maxM = 0;
  let maxV = 0;
  let maxDispM = 0;

  const sampleCount = 20;
  const elementDiagrams: ElementDiagramData[] = prepared.map((p) => {
    const dofs = [p.ni * 3, p.ni * 3 + 1, p.ni * 3 + 2, p.nj * 3, p.nj * 3 + 1, p.nj * 3 + 2];
    const uGlob = dofs.map((d) => u[d]);
    const uLoc = p.T.map((row) => row.reduce((acc, v, k) => acc + v * uGlob[k], 0));
    const fEnd = p.kLoc.map(
      (row, r) => row.reduce((acc, v, k) => acc + v * uLoc[k], 0) - p.fEqLoc[r],
    );

    const v1 = fEnd[1];
    const m1 = fEnd[2];
    let elemMaxM = 0;
    let elemMaxV = 0;
    const samples: ElementDiagramData['samples'] = [];

    for (let k = 0; k <= sampleCount; k++) {
      const xi = k / sampleCount;
      const xLocal = xi * p.L;
      const V = v1 + p.qPerp * xLocal;
      const M = -m1 + v1 * xLocal + 0.5 * p.qPerp * xLocal * xLocal;

      elemMaxM = Math.max(elemMaxM, Math.abs(M));
      elemMaxV = Math.max(elemMaxV, Math.abs(V));

      // Hermite shape functions for local deflection + linear axial interpolation
      const uAx = (1 - xi) * uLoc[0] + xi * uLoc[3];
      const h1 = 1 - 3 * xi * xi + 2 * xi * xi * xi;
      const h2 = p.L * (xi - 2 * xi * xi + xi * xi * xi);
      const h3 = 3 * xi * xi - 2 * xi * xi * xi;
      const h4 = p.L * (-xi * xi + xi * xi * xi);
      const vPart = (p.qPerp * Math.pow(p.L, 4) * xi * xi * (1 - xi) * (1 - xi)) / (24 * p.EI);
      const vTrans = h1 * uLoc[1] + h2 * uLoc[2] + h3 * uLoc[4] + h4 * uLoc[5] + vPart;

      const dx = p.c * uAx - p.s * vTrans;
      const dy = p.s * uAx + p.c * vTrans;
      maxDispM = Math.max(maxDispM, Math.hypot(dx, dy));

      samples.push({
        x: p.x1 + (p.x2 - p.x1) * xi,
        y: p.y1 + (p.y2 - p.y1) * xi,
        M,
        V,
        dx,
        dy,
      });
    }

    maxM = Math.max(maxM, elemMaxM);
    maxV = Math.max(maxV, elemMaxV);

    return {
      index: p.idx,
      role: p.el.role,
      x1: p.x1,
      y1: p.y1,
      x2: p.x2,
      y2: p.y2,
      c: p.c,
      s: p.s,
      length: p.L,
      samples,
      maxAbsM: elemMaxM,
      maxAbsV: elemMaxV,
    };
  });

  return {
    id: combo.id,
    formula: combo.formula,
    maxRy: Number(maxRy.toFixed(2)),
    maxRx: Number(maxRx.toFixed(2)),
    maxM: Number(maxM.toFixed(2)),
    maxV: Number(maxV.toFixed(2)),
    maxDispMm: Number((maxDispM * 1000).toFixed(2)),
    elements: elementDiagrams,
    reactions,
  };
}

export function runAllCombosDsm(
  data: StructAnalysisJson,
  seismicCsOverride?: number,
): {
  rows: ComparisonRow[];
  solutions: Record<string, ComboSolution>;
} {
  const jsMap = new Map<string, JsComboResult>();
  (data.results_by_combo ?? []).forEach((r) => {
    if (r && r.id) jsMap.set(r.id, r);
  });

  const rows: ComparisonRow[] = [];
  const solutions: Record<string, ComboSolution> = {};

  for (const combo of LOAD_COMBOS) {
    const sol = solveComboDsm(data, combo, seismicCsOverride);
    solutions[combo.id] = sol;

    const js = jsMap.get(combo.id);
    const jsRy = js?.maxRyDown_kN !== undefined ? Number(js.maxRyDown_kN.toFixed(2)) : null;
    const jsRx = js?.maxRx_kN !== undefined ? Number(js.maxRx_kN.toFixed(2)) : null;
    const jsM = js?.maxM_kNm !== undefined ? Number(js.maxM_kNm.toFixed(2)) : null;
    const jsV = js?.maxV_kN !== undefined ? Number(js.maxV_kN.toFixed(2)) : null;

    rows.push({
      comboId: combo.id,
      formula: combo.formula,
      jsRy,
      pyRy: sol.maxRy,
      jsRx,
      pyRx: sol.maxRx,
      jsM,
      pyM: sol.maxM,
      mErrPct: safeRelError(sol.maxM, jsM),
      jsV,
      pyV: sol.maxV,
      vErrPct: safeRelError(sol.maxV, jsV),
    });
  }

  return { rows, solutions };
}
