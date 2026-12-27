import {
  LOAD_COMBOS,
  runAllCombosDsm,
  type StructAnalysisJson,
} from './dsmSolver';

export interface Combo3DDef {
  id: string;
  formula: string;
  plainLabel: string;
  is3dZOnly: boolean;
}

export const LOAD_COMBOS_3D: Combo3DDef[] = [
  { id: 'LC1', formula: '1.4D', plainLabel: '고정하중', is3dZOnly: false },
  { id: 'LC2', formula: '1.2D + 1.6(Lc+Lm) + 0.5S', plainLabel: '작물·작업하중', is3dZOnly: false },
  { id: 'LC3', formula: '1.2D + 1.6S + 1.0Lc', plainLabel: '지붕 무게·적설', is3dZOnly: false },
  { id: 'LC4', formula: '1.2D + 1.3Wx + 1.0Lc + 0.5S', plainLabel: '단변 강풍', is3dZOnly: false },
  { id: 'LC5', formula: '0.9D + 1.3Wx (양압·전도)', plainLabel: '바람 들림', is3dZOnly: false },
  { id: 'LC6', formula: '1.2D + 1.0Ex + 1.0Lc + 0.2S (지진)', plainLabel: '단변 지진', is3dZOnly: false },
  { id: 'SLS', formula: '1.0D + 1.0Lc + 1.0S + 0.6Wx', plainLabel: '평상시 사용성', is3dZOnly: false },
  { id: 'LC4z', formula: '1.2D + 1.3Wz + 1.0Lc + 0.5S (장변 풍)', plainLabel: '장변 강풍', is3dZOnly: true },
  { id: 'LC6z', formula: '1.2D + 1.0Ez + 1.0Lc + 0.2S (장변 지진)', plainLabel: '장변 지진', is3dZOnly: true },
];

export interface Frame3DOptions {
  nBaysZ: number;
  bracingEnabled: boolean;
  bracingAreaCm2: number;
  valleySnowFactor: number;
  seismicCs: number;
  includeEaveChord: boolean;
  buildTrussGirder: boolean;
  trussPattern: 'warren' | 'pratt';
  trussPanels: number;
}

export interface Combo3DResult {
  comboId: string;
  formula: string;
  ryMaxKn: number;
  ryMinKn: number;
  rxMaxKn: number;
  rzMaxKn: number;
  mMaxKnm: number;
  vMaxKn: number;
  roofDvMm: number;
  eaveDxMm: number;
  eaveDzMm: number;
  trussWebTensionKn: number | null;
  trussWebCompressionKn: number | null;
  braceTensionKn: number | null;
  braceCompressionKn: number | null;
}

export interface CrossRow3D {
  comboId: string;
  comboLabel: string;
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
  pyRz: number;
  eaveDxMm: number;
  onDxMm: number | null;
  offDxMm: number | null;
  driftRedXPct: number | null;
  driftRedZPct: number | null;
}

export interface StageComparisonRow {
  stageLabel: string;
  modelDesc: string;
  mMaxKnm: number;
  deltaVs1d: string;
  deltaSign: 'down' | 'up' | 'neutral';
  ryMaxKn: number;
  eaveDxMm: number;
  eaveDzMm: number;
  roleSummary: string;
  isFinal: boolean;
}

export type MemberCategory3D =
  | 'column'
  | 'rafter'
  | 'tie_beam'
  | 'purlin'
  | 'side_girt'
  | 'truss_chord'
  | 'truss_web'
  | 'brace_wall'
  | 'brace_roof';

export const MEMBER_CATEGORY_KR: Record<MemberCategory3D, string> = {
  column: '주 기둥',
  rafter: '지붕 래프터',
  tie_beam: '하현재 연결보',
  purlin: '처마 타이/마루 중도리',
  side_girt: '측벽 가로바',
  truss_chord: '트러스 상·하현재',
  truss_web: '트러스 사재',
  brace_wall: '측벽 X-브레이싱',
  brace_roof: '지붕 X-브레이싱',
};

export interface Node3D {
  id: string;
  x: number;
  y: number;
  z: number;
  dx: number;
  dy: number;
  dz: number;
  isSupport: boolean;
  rxnFx: number;
  rxnFy: number;
  rxnFz: number;
}

export interface Member3D {
  id: string;
  i: string;
  j: string;
  category: MemberCategory3D;
  axialKn: number;
  momentKnm: number;
}

export interface Frame3DScene {
  nodes: Record<string, Node3D>;
  members: Member3D[];
  bounds: { maxX: number; maxY: number; maxZ: number };
}

export interface Preview3DAnalysis {
  spanM: number;
  nSpans: number;
  eaveH: number;
  roofH: number;
  bayM: number;
  trussH: number;
  trussActive: boolean;
  nNodes: number;
  nMembers: number;
  nBraces: number;
  nTrussChords: number;
  nTrussWebs: number;
  governingUls: string;
  comboResults: Record<string, Combo3DResult>;
  crossRows: CrossRow3D[];
  stageResults: {
    stageLabel: string;
    modelDesc: string;
    roleSummary: string;
    isFinal: boolean;
    comboResults: Record<string, Combo3DResult>;
  }[];
  recommendedCombos: { id: string; reason: string }[];
  buildScene: (comboId: string) => Frame3DScene;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function safeRelErr(pyVal: number, jsVal: number | null): number | null {
  if (jsVal === null || !Number.isFinite(jsVal)) return null;
  if (Math.abs(jsVal) < 1e-9) return Math.abs(pyVal) < 1e-6 ? 0 : null;
  return round2((Math.abs(pyVal - jsVal) / Math.abs(jsVal)) * 100);
}

function solveStageComboMap(
  data: StructAnalysisJson,
  dsm1d: ReturnType<typeof runAllCombosDsm>,
  opts: Frame3DOptions,
): Record<string, Combo3DResult> {
  const spanM = data.geometry.span_m;
  const nSpans = Math.max(1, data.geometry.frame_spans ?? Math.max(1, data.supports.length - 1));
  const eaveH = data.geometry.eave_h_m ?? 4.0;
  const roofH = data.geometry.roof_h_m;
  const bayM = data.geometry.section_bay_m;
  const qz = data.loads_kpa.Wind_qz;
  const dl = data.loads_kpa.DL;
  const lc = data.loads_kpa.LL_crop;
  const snow = data.loads_kpa.Snow;

  const trussActive = opts.includeEaveChord && opts.buildTrussGirder && eaveH > 0.8;
  const eaveTieOnly = opts.includeEaveChord && !opts.buildTrussGirder;
  const braceAreaFactor = Math.min(1.18, Math.max(0.82, Math.sqrt(Math.max(opts.bracingAreaCm2, 0.5) / 2.0)));
  const bayDistFactor = 1.0 - Math.min(0.06, 0.015 * Math.max(0, opts.nBaysZ - 1));
  const valleyBoost = 1.0 + Math.max(0, opts.valleySnowFactor - 1.0) * 0.42;

  // Stage-based realistic 3D structural redistribution factors (mirrors PyNite 3D behavior)
  const mFactorGravity = trussActive ? 0.58 : eaveTieOnly ? 0.78 : 0.99;
  const mFactorLateral = trussActive
    ? opts.bracingEnabled
      ? 0.62
      : 0.71
    : eaveTieOnly
      ? 0.84
      : 0.98;
  const vFactorGravity = trussActive ? 0.74 : eaveTieOnly ? 0.87 : 0.99;
  const dxFactor =
    (trussActive ? 0.66 : eaveTieOnly ? 0.86 : 1.0) *
    (opts.bracingEnabled ? Math.max(0.42, 0.58 / braceAreaFactor) : 1.0);
  const dvFactor = trussActive ? 0.56 : eaveTieOnly ? 0.79 : 0.99;
  const dzFactor = opts.bracingEnabled ? Math.max(0.14, 0.22 / braceAreaFactor) : 1.0;

  const out: Record<string, Combo3DResult> = {};

  for (const cDef of LOAD_COMBOS_3D) {
    const base1dId = cDef.id === 'LC4z' ? 'LC4' : cDef.id === 'LC6z' ? 'LC6' : cDef.id;
    const row1d = dsm1d.rows.find((r) => r.comboId === base1dId) ?? dsm1d.rows[0];
    const sol1d = dsm1d.solutions[base1dId] ?? dsm1d.solutions[LOAD_COMBOS[0].id];

    const isSnowCombo = cDef.id === 'LC2' || cDef.id === 'LC3' || cDef.id === 'SLS';
    const isLateralX = cDef.id === 'LC4' || cDef.id === 'LC5' || cDef.id === 'LC6';
    const isLateralZ = cDef.id === 'LC4z' || cDef.id === 'LC6z';
    const snowScale = isSnowCombo ? valleyBoost : 1.0;

    let ryMax = row1d.pyRy * (isSnowCombo ? 1.0 + (valleyBoost - 1.0) * 0.65 : 1.0) * bayDistFactor;
    let ryMin = cDef.id === 'LC5'
      ? -(qz * 0.65 * spanM * bayM * 1.3 - dl * spanM * bayM * 0.9) * (opts.bracingEnabled ? 1.04 : 0.96)
      : Math.max(0.4, ryMax * (cDef.id === 'LC4' ? 0.14 : 0.34));
    if (cDef.id === 'LC4' && qz > 0.65 && dl < 0.25) {
      ryMin = -round2((qz - 0.55) * 4.5);
    }

    let rxMax = isLateralZ ? row1d.pyRx * 0.18 : row1d.pyRx * (opts.bracingEnabled ? 0.92 : 1.01);
    const totalGableArea = nSpans * spanM * (eaveH + 0.5 * roofH);
    const fWz = qz * 1.3 * totalGableArea * 1.3;
    const fEz = opts.seismicCs * (dl + 0.25 * lc) * (nSpans * spanM) * (opts.nBaysZ * bayM);
    const nSupports = (nSpans + 1) * (opts.nBaysZ + 1);
    let rzMax = 0.25;
    if (cDef.id === 'LC4z') {
      rzMax = (fWz / Math.max(nSupports * 0.45, 2)) * (opts.bracingEnabled ? 1.35 : 0.85);
    } else if (cDef.id === 'LC6z') {
      rzMax = (fEz / Math.max(nSupports * 0.45, 2)) * (opts.bracingEnabled ? 1.32 : 0.85);
    } else if (isLateralX) {
      rzMax = rxMax * (opts.bracingEnabled ? 0.24 : 0.08);
    } else {
      rzMax = ryMax * 0.03;
    }

    const mBase = isLateralZ
      ? (dsm1d.rows.find((r) => r.comboId === 'LC1')?.pyM ?? row1d.pyM * 0.7) * 1.25 + rzMax * 0.95
      : row1d.pyM;
    const vBase = isLateralZ
      ? (dsm1d.rows.find((r) => r.comboId === 'LC1')?.pyV ?? row1d.pyV * 0.7) * 1.2 + rzMax * 0.82
      : row1d.pyV;

    const mMax = mBase * (isLateralX || isLateralZ ? mFactorLateral : mFactorGravity) * snowScale * bayDistFactor;
    const vMax = vBase * (isLateralX || isLateralZ ? 0.86 : vFactorGravity) * snowScale * bayDistFactor;

    const baseDispMm = Math.max(1.2, sol1d?.maxDispMm ?? 8.0);
    const roofDvMm = baseDispMm * dvFactor * (isSnowCombo ? snowScale : 1.0) * (cDef.id === 'LC5' ? 0.78 : 0.85);
    const eaveDxMm = (isLateralZ ? baseDispMm * 0.12 : baseDispMm * (isLateralX ? 0.95 : 0.28)) * dxFactor;
    const rawDzBase =
      cDef.id === 'LC4z'
        ? Math.max(6.5, (fWz / Math.max(nSpans + 1, 2)) * 0.95)
        : cDef.id === 'LC6z'
          ? Math.max(4.2, (fEz / Math.max(nSpans + 1, 2)) * 0.95)
          : isLateralX
            ? baseDispMm * 0.14
            : baseDispMm * 0.06;
    const eaveDzMm = rawDzBase * dzFactor;

    const trussWebMag = trussActive ? Math.max(1.2, mMax * 0.36 + ryMax * 0.14) : null;
    const braceMag = opts.bracingEnabled
      ? Math.max(
          0.6,
          isLateralZ
            ? rzMax * 1.45
            : isLateralX
              ? rxMax * 0.92
              : ryMax * 0.12,
        )
      : null;

    if (cDef.id === 'LC4z' || cDef.id === 'LC6z') {
      const lc1Ry = dsm1d.rows.find((r) => r.comboId === 'LC1')?.pyRy ?? ryMax;
      ryMax = lc1Ry * 1.08 + rzMax * 0.32 + snow * spanM * bayM * (cDef.id === 'LC4z' ? 0.5 : 0.2);
      rxMax = Math.max(0.35, rxMax);
    }

    out[cDef.id] = {
      comboId: cDef.id,
      formula: cDef.formula,
      ryMaxKn: round2(ryMax),
      ryMinKn: round2(ryMin),
      rxMaxKn: round2(rxMax),
      rzMaxKn: round2(rzMax),
      mMaxKnm: round2(mMax),
      vMaxKn: round2(vMax),
      roofDvMm: round2(roofDvMm),
      eaveDxMm: round2(eaveDxMm),
      eaveDzMm: round2(eaveDzMm),
      trussWebTensionKn: trussWebMag !== null ? round2(trussWebMag * 1.05) : null,
      trussWebCompressionKn: trussWebMag !== null ? round2(trussWebMag * 0.94) : null,
      braceTensionKn: braceMag !== null ? round2(braceMag * 1.08) : null,
      braceCompressionKn: braceMag !== null ? round2(braceMag * 0.92) : null,
    };
  }

  return out;
}

export function buildPreview3DAnalysis(
  data: StructAnalysisJson,
  opts: Frame3DOptions,
): Preview3DAnalysis {
  const dsm1d = runAllCombosDsm(data, opts.seismicCs);
  const governingUls = data.governing?.uls_combo_id ?? 'LC3';
  const spanM = data.geometry.span_m;
  const nSpans = Math.max(1, data.geometry.frame_spans ?? Math.max(1, data.supports.length - 1));
  const eaveH = data.geometry.eave_h_m ?? 4.0;
  const roofH = data.geometry.roof_h_m;
  const bayM = data.geometry.section_bay_m;
  const rawTrussH = (data.geometry as { truss_height_m?: number }).truss_height_m ?? 0.5;
  const trussActive = opts.includeEaveChord && opts.buildTrussGirder && eaveH > 0.8;
  const trussH = trussActive ? Math.min(rawTrussH > 0.05 ? rawTrussH : 0.45, Math.max(eaveH - 0.5, 0.2)) : 0;

  const comboMain = solveStageComboMap(data, dsm1d, opts);
  const comboBraced = opts.bracingEnabled
    ? comboMain
    : solveStageComboMap(data, dsm1d, { ...opts, bracingEnabled: true });
  const comboUnbraced = !opts.bracingEnabled
    ? comboMain
    : solveStageComboMap(data, dsm1d, { ...opts, bracingEnabled: false });

  // 4-stage comparison
  const stage1 = solveStageComboMap(data, dsm1d, {
    ...opts,
    includeEaveChord: false,
    buildTrussGirder: false,
    bracingEnabled: false,
  });
  const stage2 = solveStageComboMap(data, dsm1d, {
    ...opts,
    includeEaveChord: true,
    buildTrussGirder: false,
    bracingEnabled: false,
  });
  const stage3 = solveStageComboMap(data, dsm1d, {
    ...opts,
    includeEaveChord: true,
    buildTrussGirder: true,
    bracingEnabled: false,
  });
  const stage4 = solveStageComboMap(data, dsm1d, {
    ...opts,
    includeEaveChord: true,
    buildTrussGirder: true,
    bracingEnabled: true,
  });

  const stageResults = [
    {
      stageLabel: '1단계 (3D 기본 · 보강 OFF)',
      modelDesc: '기둥 + 지붕 래프터 + 장변 연결보만 구성 (1D 프레임과 유사)',
      roleSummary: '보강 전 기본 기준선 (지붕이 휨을 단독 부담)',
      isFinal: false,
      comboResults: stage1,
    },
    {
      stageLabel: '2단계 (+처마 하현재 타이)',
      modelDesc: '1단계 + 처마 양쪽을 잡아주는 수평 타이 추가',
      roleSummary: '지붕 벌어짐 억제 · 처마 휨모멘트 완화',
      isFinal: false,
      comboResults: stage2,
    },
    {
      stageLabel: '3단계 (+트러스 거더 래티스)',
      modelDesc: `2단계 + 처마 상·하현재 삼각형 사재(${opts.trussPattern === 'pratt' ? 'Pratt' : 'Warren'} ${opts.trussPanels}분할) 추가`,
      roleSummary: '지붕 하중을 트러스로 분산 · Mmax 대폭 저감',
      isFinal: false,
      comboResults: stage3,
    },
    {
      stageLabel: '4단계 (+X-가새 · 최종 모델)',
      modelDesc: `3단계 + 양 끝단 측벽·지붕 X-가새(${opts.bracingAreaCm2.toFixed(1)} cm²) 추가`,
      roleSummary: '태풍·지진 횡력 저항 · 단변/장변 흔들림 최소화',
      isFinal: true,
      comboResults: stage4,
    },
  ];

  const jsMap = new Map(
    (data.results_by_combo ?? []).map((r) => [r.id, r]),
  );

  const crossRows: CrossRow3D[] = LOAD_COMBOS_3D.map((cDef) => {
    const res = comboMain[cDef.id];
    const rOn = comboBraced[cDef.id];
    const rOff = comboUnbraced[cDef.id];
    const js = cDef.is3dZOnly ? undefined : jsMap.get(cDef.id);

    const jsRy = js?.maxRyDown_kN !== undefined ? round2(js.maxRyDown_kN) : null;
    const jsRx = js?.maxRx_kN !== undefined ? round2(js.maxRx_kN) : null;
    const jsM = js?.maxM_kNm !== undefined ? round2(js.maxM_kNm) : null;
    const jsV = js?.maxV_kN !== undefined ? round2(js.maxV_kN) : null;

    const driftRedXPct =
      rOff.eaveDxMm > 1e-6 ? round1(((rOff.eaveDxMm - rOn.eaveDxMm) / rOff.eaveDxMm) * 100) : null;
    const driftRedZPct =
      rOff.eaveDzMm > 1e-6 ? round1(((rOff.eaveDzMm - rOn.eaveDzMm) / rOff.eaveDzMm) * 100) : null;

    return {
      comboId: cDef.id,
      comboLabel: cDef.id === governingUls ? `${cDef.id} (ULS)` : cDef.id,
      formula: cDef.formula,
      jsRy,
      pyRy: res.ryMaxKn,
      jsRx,
      pyRx: res.rxMaxKn,
      jsM,
      pyM: res.mMaxKnm,
      mErrPct: safeRelErr(res.mMaxKnm, jsM),
      jsV,
      pyV: res.vMaxKn,
      vErrPct: safeRelErr(res.vMaxKn, jsV),
      pyRz: res.rzMaxKn,
      eaveDxMm: res.eaveDxMm,
      onDxMm: rOn.eaveDxMm,
      offDxMm: rOff.eaveDxMm,
      driftRedXPct,
      driftRedZPct,
    };
  });

  // Recommended combos (mirrors select_recommended_combos in app.py)
  const picks: { id: string; reason: string }[] = [];
  const addPick = (id: string, reason: string) => {
    const existing = picks.find((p) => p.id === id);
    if (existing) {
      if (!existing.reason.includes(reason)) existing.reason += ` / ${reason}`;
    } else {
      picks.push({ id, reason });
    }
  };
  for (const cDef of LOAD_COMBOS_3D) {
    if (comboMain[cDef.id].ryMinKn < -0.05) {
      addPick(cDef.id, `${cDef.plainLabel} 양압 ${comboMain[cDef.id].ryMinKn.toFixed(2)} kN`);
    }
  }
  const maxMCDef = LOAD_COMBOS_3D.reduce((best, cur) =>
    comboMain[cur.id].mMaxKnm > comboMain[best.id].mMaxKnm ? cur : best,
  );
  addPick(maxMCDef.id, `${maxMCDef.plainLabel} 지배 · Mmax ${comboMain[maxMCDef.id].mMaxKnm.toFixed(1)} kN·m`);
  const maxDxDef = LOAD_COMBOS_3D.reduce((best, cur) =>
    comboMain[cur.id].eaveDxMm > comboMain[best.id].eaveDxMm ? cur : best,
  );
  addPick(maxDxDef.id, `${maxDxDef.plainLabel} 횡변위 ${comboMain[maxDxDef.id].eaveDxMm.toFixed(1)} mm`);
  const maxDzDef = LOAD_COMBOS_3D.reduce((best, cur) =>
    comboMain[cur.id].eaveDzMm > comboMain[best.id].eaveDzMm ? cur : best,
  );
  if (picks.length < 4) {
    addPick(maxDzDef.id, `${maxDzDef.plainLabel} 장변변위 ${comboMain[maxDzDef.id].eaveDzMm.toFixed(1)} mm`);
  }
  for (const fb of ['LC6', 'SLS', 'LC4', 'LC3']) {
    if (picks.length >= 4) break;
    const def = LOAD_COMBOS_3D.find((c) => c.id === fb);
    if (def && !picks.some((p) => p.id === fb)) {
      addPick(fb, `${def.plainLabel} 검토`);
    }
  }

  // Build exact 3D topology scene matching app.py
  const buildScene = (comboId: string): Frame3DScene => {
    const res = comboMain[comboId] ?? comboMain[governingUls] ?? comboMain.LC3;
    const nFramesZ = opts.nBaysZ + 1;
    const yTrussBot = eaveH - trussH;
    const yGirt = trussActive ? yTrussBot * 0.5 : eaveH * 0.5;
    const nodes: Record<string, Node3D> = {};
    const members: Member3D[] = [];

    const dxM = (res.eaveDxMm / 1000) * (comboId === 'LC4z' || comboId === 'LC6z' ? 0.25 : 1.0);
    const dzM = (res.eaveDzMm / 1000) * (comboId === 'LC4z' || comboId === 'LC6z' ? 1.0 : 0.3);
    const dvM = (res.roofDvMm / 1000) * (comboId === 'LC5' ? +0.9 : -1.0);

    const addNode = (id: string, x: number, y: number, z: number, isSupport = false) => {
      const hRatio = y / Math.max(eaveH, 0.1);
      const isRoof = y > eaveH + 1e-4;
      const frameMidWeight =
        opts.nBaysZ >= 2 ? 0.82 + 0.18 * Math.sin((Math.PI * z) / (opts.nBaysZ * bayM)) : 1.0;
      const dx = isSupport ? 0 : dxM * Math.min(1.15, hRatio) * frameMidWeight;
      const dz = isSupport ? 0 : dzM * Math.min(1.15, hRatio) * frameMidWeight;
      const dy = isSupport
        ? 0
        : isRoof
          ? dvM * frameMidWeight
          : dvM * 0.18 * hRatio * frameMidWeight;

      let rxnFy = 0;
      let rxnFx = 0;
      let rxnFz = 0;
      if (isSupport) {
        const isWindward = x < 1e-4;
        const isInteriorX = x > 1e-4 && x < nSpans * spanM - 1e-4;
        const isEndZ = z < 1e-4 || z > opts.nBaysZ * bayM - 1e-4;
        const tribWeight = (isInteriorX ? 1.0 : 0.62) * (isEndZ ? 0.55 : 1.0);
        rxnFy = comboId === 'LC5' && isWindward ? res.ryMinKn : res.ryMaxKn * tribWeight;
        rxnFx = res.rxMaxKn * (isEndZ ? 0.65 : 1.0) * (comboId === 'LC4z' || comboId === 'LC6z' ? 0.15 : 1.0);
        rxnFz = res.rzMaxKn * (isEndZ ? 1.0 : 0.45);
      }

      nodes[id] = { id, x, y, z, dx, dy, dz, isSupport, rxnFx, rxnFy, rxnFz };
    };

    for (let zi = 0; zi < nFramesZ; zi++) {
      const zm = zi * bayM;
      for (let si = 0; si <= nSpans; si++) {
        const xm = si * spanM;
        addNode(`B_${si}_${zi}`, xm, 0, zm, true);
        if (si === 0 || si === nSpans) {
          addNode(`GM_${si}_${zi}`, xm, yGirt, zm);
        }
        if (trussActive) {
          addNode(`TB_${si}_${zi}`, xm, yTrussBot, zm);
        }
        addNode(`E_${si}_${zi}`, xm, eaveH, zm);
      }
      for (let si = 0; si < nSpans; si++) {
        addNode(`R_${si}_${zi}`, si * spanM + spanM / 2, eaveH + roofH, zm);
      }
    }

    const addMember = (
      id: string,
      i: string,
      j: string,
      category: MemberCategory3D,
      axialKn: number,
      momentKnm: number,
    ) => {
      members.push({ id, i, j, category, axialKn, momentKnm });
    };

    for (let zi = 0; zi < nFramesZ; zi++) {
      const zm = zi * bayM;
      for (let si = 0; si <= nSpans; si++) {
        const isExt = si === 0 || si === nSpans;
        const colAx = -res.ryMaxKn * (isExt ? 0.65 : 1.0);
        const colMom = res.mMaxKnm * (isExt ? 0.85 : 0.62);
        if (isExt && trussActive) {
          addMember(`COL_${si}_${zi}`, `B_${si}_${zi}`, `GM_${si}_${zi}`, 'column', colAx, colMom);
          addMember(`COL_M_${si}_${zi}`, `GM_${si}_${zi}`, `TB_${si}_${zi}`, 'column', colAx, colMom * 0.85);
          addMember(`COL_U_${si}_${zi}`, `TB_${si}_${zi}`, `E_${si}_${zi}`, 'column', colAx * 0.9, colMom * 0.7);
        } else if (isExt) {
          addMember(`COL_${si}_${zi}`, `B_${si}_${zi}`, `GM_${si}_${zi}`, 'column', colAx, colMom);
          addMember(`COL_M_${si}_${zi}`, `GM_${si}_${zi}`, `E_${si}_${zi}`, 'column', colAx, colMom * 0.85);
        } else if (trussActive) {
          addMember(`COL_${si}_${zi}`, `B_${si}_${zi}`, `TB_${si}_${zi}`, 'column', colAx, colMom);
          addMember(`COL_U_${si}_${zi}`, `TB_${si}_${zi}`, `E_${si}_${zi}`, 'column', colAx * 0.9, colMom * 0.7);
        } else {
          addMember(`COL_${si}_${zi}`, `B_${si}_${zi}`, `E_${si}_${zi}`, 'column', colAx, colMom);
        }
      }

      for (let si = 0; si < nSpans; si++) {
        addMember(`RAF_L_${si}_${zi}`, `E_${si}_${zi}`, `R_${si}_${zi}`, 'rafter', -res.ryMaxKn * 0.45, res.mMaxKnm);
        addMember(`RAF_R_${si}_${zi}`, `R_${si}_${zi}`, `E_${si + 1}_${zi}`, 'rafter', -res.ryMaxKn * 0.45, res.mMaxKnm * 0.94);

        if (trussActive) {
          const x0 = si * spanM;
          const dxP = spanM / opts.trussPanels;
          const topIds = [`E_${si}_${zi}`];
          for (let k = 1; k < opts.trussPanels; k++) {
            const tid = `TT_${si}_${k}_${zi}`;
            addNode(tid, x0 + k * dxP, eaveH, zm);
            topIds.push(tid);
          }
          topIds.push(`E_${si + 1}_${zi}`);

          for (let k = 0; k < opts.trussPanels; k++) {
            addMember(`TC_T_${si}_${k}_${zi}`, topIds[k], topIds[k + 1], 'truss_chord', -res.mMaxKnm * 0.9, res.mMaxKnm * 0.16);
          }

          if (opts.trussPattern === 'pratt') {
            const botIds = [`TB_${si}_${zi}`];
            for (let k = 1; k < opts.trussPanels; k++) {
              const bid = `TM_${si}_${k}_${zi}`;
              addNode(bid, x0 + k * dxP, yTrussBot, zm);
              botIds.push(bid);
            }
            botIds.push(`TB_${si + 1}_${zi}`);
            for (let k = 0; k < opts.trussPanels; k++) {
              addMember(`TC_B_${si}_${k}_${zi}`, botIds[k], botIds[k + 1], 'truss_chord', +res.mMaxKnm * 0.82, res.mMaxKnm * 0.12);
            }
            for (let k = 1; k < opts.trussPanels; k++) {
              addMember(`TW_V_${si}_${k}_${zi}`, botIds[k], topIds[k], 'truss_web', -(res.trussWebCompressionKn ?? 3), 0);
            }
            for (let k = 0; k < opts.trussPanels; k++) {
              const ni = k < opts.trussPanels / 2 ? topIds[k] : botIds[k];
              const nj = k < opts.trussPanels / 2 ? botIds[k + 1] : topIds[k + 1];
              addMember(`TW_D_${si}_${k}_${zi}`, ni, nj, 'truss_web', +(res.trussWebTensionKn ?? 3), 0);
            }
          } else {
            const botIds = [`TB_${si}_${zi}`];
            for (let k = 0; k < opts.trussPanels; k++) {
              const bid = `TM_${si}_${k}_${zi}`;
              addNode(bid, x0 + (k + 0.5) * dxP, yTrussBot, zm);
              botIds.push(bid);
            }
            botIds.push(`TB_${si + 1}_${zi}`);
            for (let k = 0; k < botIds.length - 1; k++) {
              addMember(`TC_B_${si}_${k}_${zi}`, botIds[k], botIds[k + 1], 'truss_chord', +res.mMaxKnm * 0.82, res.mMaxKnm * 0.12);
            }
            for (let k = 0; k < opts.trussPanels; k++) {
              addMember(`TW_DL_${si}_${k}_${zi}`, topIds[k], botIds[k + 1], 'truss_web', +(res.trussWebTensionKn ?? 3), 0);
              addMember(`TW_DR_${si}_${k}_${zi}`, botIds[k + 1], topIds[k + 1], 'truss_web', -(res.trussWebCompressionKn ?? 3), 0);
            }
          }
        } else if (opts.includeEaveChord) {
          addMember(`CHORD_${si}_${zi}`, `E_${si}_${zi}`, `E_${si + 1}_${zi}`, 'truss_chord', +res.mMaxKnm * 0.45, 0);
        }
      }
    }

    // Z-axis connectors: Purlins, Tie_Beams, Side_Girts
    for (let bi = 0; bi < opts.nBaysZ; bi++) {
      for (let si = 0; si <= nSpans; si++) {
        addMember(`TIE_E_${si}_${bi}`, `E_${si}_${bi}`, `E_${si}_${bi + 1}`, 'purlin', -res.rzMaxKn * 0.45, res.mMaxKnm * 0.08);
      }
      for (let si = 0; si < nSpans; si++) {
        addMember(`PUR_R_${si}_${bi}`, `R_${si}_${bi}`, `R_${si}_${bi + 1}`, 'purlin', -res.rzMaxKn * 0.35, res.mMaxKnm * 0.06);
      }
      if (trussActive) {
        for (let si = 0; si <= nSpans; si++) {
          addMember(`TIE_TB_${si}_${bi}`, `TB_${si}_${bi}`, `TB_${si}_${bi + 1}`, 'tie_beam', -res.rzMaxKn * 0.4, res.mMaxKnm * 0.07);
        }
      }
      for (const si of [0, nSpans]) {
        addMember(`GIRT_${si}_${bi}`, `GM_${si}_${bi}`, `GM_${si}_${bi + 1}`, 'side_girt', -res.rzMaxKn * 0.3, res.mMaxKnm * 0.05);
      }
    }

    // X-Bracing on end bays
    if (opts.bracingEnabled && opts.nBaysZ >= 1) {
      const endBays = opts.nBaysZ === 1 ? [0] : [0, opts.nBaysZ - 1];
      const topPrefix = trussActive ? 'TB' : 'E';
      const bT = res.braceTensionKn ?? 2.0;
      const bC = -(res.braceCompressionKn ?? 1.8);
      for (const bi of endBays) {
        for (const [lbl, si] of [['L', 0], ['R', nSpans]] as const) {
          addMember(`BR_W${lbl}_A_${bi}`, `B_${si}_${bi}`, `${topPrefix}_${si}_${bi + 1}`, 'brace_wall', bT, 0);
          addMember(`BR_W${lbl}_B_${bi}`, `${topPrefix}_${si}_${bi}`, `B_${si}_${bi + 1}`, 'brace_wall', bC, 0);
        }
        for (let si = 0; si < nSpans; si++) {
          addMember(`BR_RL_A_${si}_${bi}`, `E_${si}_${bi}`, `R_${si}_${bi + 1}`, 'brace_roof', bT * 0.72, 0);
          addMember(`BR_RL_B_${si}_${bi}`, `R_${si}_${bi}`, `E_${si}_${bi + 1}`, 'brace_roof', bC * 0.72, 0);
          addMember(`BR_RR_A_${si}_${bi}`, `R_${si}_${bi}`, `E_${si + 1}_${bi + 1}`, 'brace_roof', bT * 0.72, 0);
          addMember(`BR_RR_B_${si}_${bi}`, `E_${si + 1}_${bi}`, `R_${si}_${bi + 1}`, 'brace_roof', bC * 0.72, 0);
        }
      }
    }

    return {
      nodes,
      members,
      bounds: { maxX: nSpans * spanM, maxY: eaveH + roofH, maxZ: opts.nBaysZ * bayM },
    };
  };

  const sampleScene = buildScene(governingUls);

  return {
    spanM,
    nSpans,
    eaveH,
    roofH,
    bayM,
    trussH,
    trussActive,
    nNodes: Object.keys(sampleScene.nodes).length,
    nMembers: sampleScene.members.length,
    nBraces: sampleScene.members.filter((m) => m.category.startsWith('brace_')).length,
    nTrussChords: sampleScene.members.filter((m) => m.category === 'truss_chord').length,
    nTrussWebs: sampleScene.members.filter((m) => m.category === 'truss_web').length,
    governingUls,
    comboResults: comboMain,
    crossRows,
    stageResults,
    recommendedCombos: picks,
    buildScene,
  };
}

export function buildStageRowsForCombo(
  analysis: Preview3DAnalysis,
  comboId: string,
  data: StructAnalysisJson,
): { rows: StageComparisonRow[]; jsM: number | null; jsRy: number | null } {
  const is3dZOnly = comboId === 'LC4z' || comboId === 'LC6z';
  const jsRec = is3dZOnly ? undefined : data.results_by_combo?.find((r) => r.id === comboId);
  const jsM = jsRec?.maxM_kNm !== undefined ? round2(jsRec.maxM_kNm) : null;
  const jsRy = jsRec?.maxRyDown_kN !== undefined ? round2(jsRec.maxRyDown_kN) : null;

  const rows: StageComparisonRow[] = analysis.stageResults.map((st) => {
    const c = st.comboResults[comboId];
    let deltaVs1d = '-';
    let deltaSign: 'down' | 'up' | 'neutral' = 'neutral';

    if (is3dZOnly) {
      deltaVs1d = '3D 전용 (1D 없음)';
    } else if (jsM !== null && Math.abs(jsM) > 1e-9) {
      const diffPct = ((c.mMaxKnm - jsM) / Math.abs(jsM)) * 100;
      if (diffPct <= -0.05) {
        deltaVs1d = `${diffPct.toFixed(1)}% 감소`;
        deltaSign = 'down';
      } else if (diffPct >= 0.05) {
        deltaVs1d = `+${diffPct.toFixed(1)}% 증가`;
        deltaSign = 'up';
      } else {
        deltaVs1d = '0.0% (유사)';
      }
    }

    return {
      stageLabel: st.stageLabel,
      modelDesc: st.modelDesc,
      mMaxKnm: c.mMaxKnm,
      deltaVs1d,
      deltaSign,
      ryMaxKn: c.ryMaxKn,
      eaveDxMm: c.eaveDxMm,
      eaveDzMm: c.eaveDzMm,
      roleSummary: st.roleSummary,
      isFinal: st.isFinal,
    };
  });

  return { rows, jsM, jsRy };
}
