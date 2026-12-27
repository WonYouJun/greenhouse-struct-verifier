import { type ChangeEvent, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  FileJson,
  Info,
  Sparkles,
  Upload,
} from 'lucide-react';
import appPySource from '../app.py?raw';
import { DeployCodePanel, downloadTextFile } from './components/DeployCodePanel';
import { DiagramCard } from './components/DiagramCard';
import { Frame3DViewport, type ViewMode3D } from './components/Frame3DViewport';
import {
  extractSeismicCs,
  LOAD_COMBOS,
  runAllCombosDsm,
  type StructAnalysisJson,
  validateStructJson,
} from './lib/dsmSolver';
import {
  buildPreview3DAnalysis,
  buildStageRowsForCombo,
  type CrossRow3D,
  type Frame3DOptions,
  LOAD_COMBOS_3D,
} from './lib/frame3dPreview';
import { SAMPLE_STRUCT_JSON } from './lib/sampleModel';

type ActiveView = 'pynite3d' | 'anastruct1d' | 'deploy';

function formatNum(val: number | null): string {
  if (val === null || Number.isNaN(val)) return '-';
  return val.toFixed(2);
}

function formatPct1(val: number | null): string {
  if (val === null || Number.isNaN(val)) return '-';
  return `${val.toFixed(1)}%`;
}

export default function App() {
  const [activeView, setActiveView] = useState<ActiveView>('pynite3d');
  const [structData, setStructData] = useState<StructAnalysisJson>(SAMPLE_STRUCT_JSON);
  const [sourceLabel, setSourceLabel] = useState<string>('샘플 3연동 온실 모델 (8.0m × 3연동)');
  const [parseErrors, setParseErrors] = useState<string[]>([]);
  const [errorThreshold, setErrorThreshold] = useState<number>(5.0);
  const [seismicCs, setSeismicCs] = useState<number>(() => extractSeismicCs(SAMPLE_STRUCT_JSON));

  // 3D solver options (mirroring app.py sidebar)
  const [nBaysZ, setNBaysZ] = useState<number>(3);
  const [bracingEnabled, setBracingEnabled] = useState<boolean>(true);
  const [bracingAreaCm2, setBracingAreaCm2] = useState<number>(2.0);
  const [valleySnowFactor, setValleySnowFactor] = useState<number>(1.2);
  const [includeEaveChord, setIncludeEaveChord] = useState<boolean>(true);
  const [buildTrussGirder, setBuildTrussGirder] = useState<boolean>(true);
  const [trussPattern, setTrussPattern] = useState<'warren' | 'pratt'>('warren');
  const [trussPanels, setTrussPanels] = useState<number>(6);

  // Section 1 & 2 & 3 interactive states
  const defaultGov = SAMPLE_STRUCT_JSON.governing?.uls_combo_id ?? 'LC3';
  const [stageComboId, setStageComboId] = useState<string>(defaultGov);
  const [crossTableExpanded, setCrossTableExpanded] = useState<boolean>(false);
  const [selectedCombo3D, setSelectedCombo3D] = useState<string>(defaultGov);
  const [viewMode3D, setViewMode3D] = useState<ViewMode3D>('displacement');
  const [scale3D, setScale3D] = useState<number>(18);

  // 1D tab state
  const [selectedCombo1D, setSelectedCombo1D] = useState<string>(defaultGov);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFileUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    try {
      const text = await file.text();
      const parsed = JSON.parse(text.replace(/^\uFEFF/, '')) as unknown;
      const errors = validateStructJson(parsed);
      if (errors.length > 0) {
        setParseErrors(errors);
        return;
      }
      const valid = parsed as StructAnalysisJson;
      setParseErrors([]);
      setStructData(valid);
      setSeismicCs(extractSeismicCs(valid));
      setSourceLabel(file.name);
      const govId = valid.governing?.uls_combo_id;
      const comboIds3d = LOAD_COMBOS_3D.map((c) => c.id);
      const nextCombo = govId && comboIds3d.includes(govId) ? govId : 'LC3';
      setStageComboId(nextCombo);
      setSelectedCombo3D(nextCombo);
      setSelectedCombo1D(LOAD_COMBOS.some((c) => c.id === nextCombo) ? nextCombo : 'LC3');
    } catch (err) {
      setParseErrors([
        `JSON 파일을 파싱하는 중 오류가 발생했습니다: ${
          err instanceof Error ? err.message : String(err)
        }`,
      ]);
    } finally {
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const handleLoadSample = () => {
    setParseErrors([]);
    setStructData(SAMPLE_STRUCT_JSON);
    setSeismicCs(extractSeismicCs(SAMPLE_STRUCT_JSON));
    setSourceLabel('샘플 3연동 온실 모델 (8.0m × 3연동)');
    const gov = SAMPLE_STRUCT_JSON.governing?.uls_combo_id ?? 'LC3';
    setStageComboId(gov);
    setSelectedCombo3D(gov);
    setSelectedCombo1D(gov);
  };

  const opts3D: Frame3DOptions = useMemo(
    () => ({
      nBaysZ,
      bracingEnabled,
      bracingAreaCm2,
      valleySnowFactor,
      seismicCs,
      includeEaveChord,
      buildTrussGirder,
      trussPattern,
      trussPanels,
    }),
    [
      nBaysZ,
      bracingEnabled,
      bracingAreaCm2,
      valleySnowFactor,
      seismicCs,
      includeEaveChord,
      buildTrussGirder,
      trussPattern,
      trussPanels,
    ],
  );

  const solved3D = useMemo(() => {
    try {
      return { data: buildPreview3DAnalysis(structData, opts3D), error: null as string | null };
    } catch (err) {
      return {
        data: null,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }, [structData, opts3D]);

  const solved1D = useMemo(() => {
    try {
      return { result: runAllCombosDsm(structData, seismicCs), error: null as string | null };
    } catch (err) {
      return {
        result: null,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }, [structData, seismicCs]);

  const analysis3D = solved3D.data;
  const stageData = useMemo(() => {
    if (!analysis3D) return { rows: [], jsM: null, jsRy: null };
    return buildStageRowsForCombo(analysis3D, stageComboId, structData);
  }, [analysis3D, stageComboId, structData]);

  const activeScene3D = useMemo(() => {
    if (!analysis3D) return null;
    return analysis3D.buildScene(selectedCombo3D);
  }, [analysis3D, selectedCombo3D]);

  const exceeded3D = useMemo(() => {
    if (!analysis3D) return [];
    return analysis3D.crossRows.filter(
      (r) =>
        (r.mErrPct !== null && r.mErrPct > errorThreshold) ||
        (r.vErrPct !== null && r.vErrPct > errorThreshold),
    );
  }, [analysis3D, errorThreshold]);

  const handleDownloadCsv3D = () => {
    if (!analysis3D) return;
    const headers = [
      '조합',
      '조합식',
      'JS Ry(kN)',
      'Py Ry(kN)',
      'JS Rx(kN)',
      'Py Rx(kN)',
      'JS Mmax(kN·m)',
      'Py Mmax(kN·m)',
      'M 오차(%)',
      'JS Vmax(kN)',
      'Py Vmax(kN)',
      'V 오차(%)',
      'Py Rz(kN)',
    ];
    const lines = [
      headers.join(','),
      ...analysis3D.crossRows.map((r) =>
        [
          r.comboId,
          `"${r.formula}"`,
          r.jsRy ?? '',
          r.pyRy,
          r.jsRx ?? '',
          r.pyRx,
          r.jsM ?? '',
          r.pyM,
          r.mErrPct ?? '',
          r.jsV ?? '',
          r.pyV,
          r.vErrPct ?? '',
          r.pyRz,
        ].join(','),
      ),
    ];
    downloadTextFile('struct_verification.csv', '\uFEFF' + lines.join('\n'), 'text/csv;charset=utf-8');
  };

  const handleDownloadBundle3D = () => {
    if (!analysis3D) return;
    const bundle = {
      schema: 'struct_verification_bundle_v1',
      solver: 'PyNiteFEA_3D_Preview',
      combo_id: selectedCombo3D,
      tolerance_pct: errorThreshold,
      pynite_3d_meta: {
        n_bays_z: nBaysZ,
        bracing_enabled: bracingEnabled,
        bracing_area_cm2: bracingAreaCm2,
        valley_snow_factor: valleySnowFactor,
        seismic_cs: seismicCs,
        include_eave_chord: includeEaveChord,
        build_truss_girder: buildTrussGirder,
        truss_pattern: trussPattern,
        truss_panels: trussPanels,
      },
      rows: analysis3D.crossRows.map((r) => ({
        조합: r.comboId,
        조합식: r.formula,
        'JS Ry(kN)': r.jsRy,
        'Py Ry(kN)': r.pyRy,
        'JS Rx(kN)': r.jsRx,
        'Py Rx(kN)': r.pyRx,
        'JS Mmax(kN·m)': r.jsM,
        'Py Mmax(kN·m)': r.pyM,
        'M 오차(%)': r.mErrPct,
        'JS Vmax(kN)': r.jsV,
        'Py Vmax(kN)': r.pyV,
        'V 오차(%)': r.vErrPct,
        'Py Rz(kN)': r.pyRz,
      })),
    };
    downloadTextFile(
      'struct_verification_bundle.json',
      JSON.stringify(bundle, null, 2),
      'application/json;charset=utf-8',
    );
  };

  const schemaName = structData.python_solver_schema ?? '-';
  const rawVer = (structData.engine_version ?? '-').trim();
  const verDisplay = rawVer.startsWith('v') || rawVer === '-' ? rawVer : `v${rawVer}`;
  const supportLabel =
    structData.geometry.base_support === 'fixed'
      ? '고정 지점 (Fixed)'
      : structData.geometry.base_support === 'pinned'
        ? '핀 지점 (Pinned)'
        : structData.supports.some((s) => s.rz)
          ? '고정 지점 (Fixed)'
          : '핀 지점 (Pinned)';

  const governingUls = structData.governing?.uls_combo_id ?? 'LC3';

  // Transposed metric definitions for Section 1 (Cross-verification)
  const crossMetricRows = useMemo(() => {
    if (!analysis3D) return [];
    const list: {
      label: string;
      kind: 'num' | 'err' | 'pct';
      get: (r: CrossRow3D) => number | null;
    }[] = [
      { label: 'JS Ry(kN)', kind: 'num', get: (r) => r.jsRy },
      { label: 'Py Ry(kN)', kind: 'num', get: (r) => r.pyRy },
      { label: 'JS Rx(kN)', kind: 'num', get: (r) => r.jsRx },
      { label: 'Py Rx(kN)', kind: 'num', get: (r) => r.pyRx },
      { label: 'JS Mmax(kN·m)', kind: 'num', get: (r) => r.jsM },
      { label: 'Py Mmax(kN·m)', kind: 'num', get: (r) => r.pyM },
      { label: 'M 오차(%)', kind: 'err', get: (r) => r.mErrPct },
      { label: 'JS Vmax(kN)', kind: 'num', get: (r) => r.jsV },
      { label: 'Py Vmax(kN)', kind: 'num', get: (r) => r.pyV },
      { label: 'V 오차(%)', kind: 'err', get: (r) => r.vErrPct },
      { label: 'Py Rz(kN)', kind: 'num', get: (r) => r.pyRz },
      { label: '처마 δx(mm)', kind: 'num', get: (r) => r.eaveDxMm },
      { label: 'ON δx(mm)', kind: 'num', get: (r) => r.onDxMm },
      { label: 'OFF δx(mm)', kind: 'num', get: (r) => r.offDxMm },
      { label: '횡변위 감소율(%)', kind: 'pct', get: (r) => r.driftRedXPct },
    ];
    return list;
  }, [analysis3D]);

  // Transposed metric definitions for Section 2 (3D Detailed Results)
  const detail3DMetricRows = useMemo(() => {
    if (!analysis3D) return [];
    return [
      { label: 'Ry(kN)', isUpliftRow: false, get: (cid: string) => analysis3D.comboResults[cid].ryMaxKn },
      { label: 'Ry_min(kN)', isUpliftRow: true, get: (cid: string) => analysis3D.comboResults[cid].ryMinKn },
      { label: 'Rx(kN)', isUpliftRow: false, get: (cid: string) => analysis3D.comboResults[cid].rxMaxKn },
      { label: 'Rz(kN)', isUpliftRow: false, get: (cid: string) => analysis3D.comboResults[cid].rzMaxKn },
      { label: 'Mmax(kN·m)', isUpliftRow: false, get: (cid: string) => analysis3D.comboResults[cid].mMaxKnm },
      { label: 'Vmax(kN)', isUpliftRow: false, get: (cid: string) => analysis3D.comboResults[cid].vMaxKn },
      { label: '지붕 δv(mm)', isUpliftRow: false, get: (cid: string) => analysis3D.comboResults[cid].roofDvMm },
      { label: '처마 δx(mm)', isUpliftRow: false, get: (cid: string) => analysis3D.comboResults[cid].eaveDxMm },
      { label: '처마 δz(mm)', isUpliftRow: false, get: (cid: string) => analysis3D.comboResults[cid].eaveDzMm },
      {
        label: '트러스 사재 인장(kN)',
        isUpliftRow: false,
        get: (cid: string) => analysis3D.comboResults[cid].trussWebTensionKn,
      },
      {
        label: '트러스 사재 압축(kN)',
        isUpliftRow: false,
        get: (cid: string) => analysis3D.comboResults[cid].trussWebCompressionKn,
      },
      {
        label: '가새 인장(kN)',
        isUpliftRow: false,
        get: (cid: string) => analysis3D.comboResults[cid].braceTensionKn,
      },
      {
        label: '가새 압축(kN)',
        isUpliftRow: false,
        get: (cid: string) => analysis3D.comboResults[cid].braceCompressionKn,
      },
    ];
  }, [analysis3D]);

  const rows1D = solved1D.result?.rows ?? [];
  const activeSolution1D = solved1D.result?.solutions[selectedCombo1D];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 bg-white border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-6 h-14 flex items-center justify-between gap-6">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveView('pynite3d');
            }}
            className="inline-flex items-center gap-2 text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            <Box className="w-4 h-4 text-blue-600" />
            온실 3D 입체 프레임 교차 검증기
          </a>

          <nav className="flex items-center gap-5 text-sm font-medium overflow-x-auto">
            <button
              type="button"
              onClick={() => setActiveView('pynite3d')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeView === 'pynite3d'
                  ? 'border-blue-600 text-slate-900 font-semibold'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              3D 입체 프레임 검증 (PyNiteFEA 3D)
            </button>
            <button
              type="button"
              onClick={() => setActiveView('anastruct1d')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeView === 'anastruct1d'
                  ? 'border-blue-600 text-slate-900 font-semibold'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              1D 프레임 검증 (anastruct)
            </button>
            <button
              type="button"
              onClick={() => setActiveView('deploy')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeView === 'deploy'
                  ? 'border-blue-600 text-slate-900 font-semibold'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              Streamlit 배포 코드
            </button>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() =>
                downloadTextFile('app.py', appPySource, 'text/x-python;charset=utf-8')
              }
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              app.py 다운로드
            </button>
          </div>
        </div>
      </header>

      <main id="top" className="max-w-7xl mx-auto px-6 py-7 space-y-7">
        {activeView === 'deploy' ? (
          <DeployCodePanel />
        ) : (
          <>
            {/* File Upload & Model Source Bar */}
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
                <div className="space-y-1">
                  <h1 className="text-xl font-bold tracking-tight text-slate-900">
                    {activeView === 'pynite3d'
                      ? 'struct_analysis JSON → PyNite 3D 입체 프레임 교차 검증 워크벤치'
                      : 'struct_analysis JSON → 1D 프레임 교차 검증 워크벤치 (anastruct)'}
                  </h1>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                    <span>모델: {sourceLabel}</span>
                    {activeView === 'pynite3d' && analysis3D ? (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>
                          3D 외형: {(analysis3D.spanM * analysis3D.nSpans).toFixed(1)}m(X) ×{' '}
                          {(analysis3D.bayM * nBaysZ).toFixed(1)}m(Z) ×{' '}
                          {(analysis3D.eaveH + analysis3D.roofH).toFixed(1)}m(Y)
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>
                          3D 절점 {analysis3D.nNodes}개 / 부재 {analysis3D.nMembers}개 (X-가새{' '}
                          {analysis3D.nBraces}개
                          {analysis3D.trussActive
                            ? `, 트러스 ${analysis3D.nTrussChords}현재+${analysis3D.nTrussWebs}사재`
                            : ''}
                          )
                        </span>
                      </>
                    ) : (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>
                          절점 {structData.nodes.length}개 / 부재 {structData.elements.length}개
                        </span>
                      </>
                    )}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".json,application/json"
                    onChange={handleFileUpload}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    JSON 업로드
                  </button>
                  <button
                    type="button"
                    onClick={handleLoadSample}
                    className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <FileJson className="w-3.5 h-3.5" />
                    샘플 모델
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      downloadTextFile(
                        'sample_struct_analysis.json',
                        JSON.stringify(SAMPLE_STRUCT_JSON, null, 2),
                        'application/json;charset=utf-8',
                      )
                    }
                    className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    샘플 JSON
                  </button>
                </div>
              </div>

              {/* 3D Interactive Options Bar */}
              {activeView === 'pynite3d' && (
                <div className="pt-3.5 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
                  <label className="space-y-1">
                    <span className="text-slate-500 block">장변 베이 수 (Z)</span>
                    <select
                      value={nBaysZ}
                      onChange={(e) => setNBaysZ(Number(e.target.value))}
                      className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded font-mono text-slate-900"
                    >
                      {[1, 2, 3, 4, 5, 6].map((n) => (
                        <option key={n} value={n}>
                          {n}베이 ({(n * structData.geometry.section_bay_m).toFixed(0)}m)
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1">
                    <span className="text-slate-500 block">처마 트러스 거더</span>
                    <select
                      value={
                        !includeEaveChord
                          ? 'off'
                          : !buildTrussGirder
                            ? 'tie'
                            : trussPattern
                      }
                      onChange={(e) => {
                        const v = e.target.value;
                        if (v === 'off') {
                          setIncludeEaveChord(false);
                          setBuildTrussGirder(false);
                        } else if (v === 'tie') {
                          setIncludeEaveChord(true);
                          setBuildTrussGirder(false);
                        } else {
                          setIncludeEaveChord(true);
                          setBuildTrussGirder(true);
                          setTrussPattern(v as 'warren' | 'pratt');
                        }
                      }}
                      className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded text-slate-900"
                    >
                      <option value="warren">Warren 래티스 ({trussPanels}분할)</option>
                      <option value="pratt">Pratt 래티스 ({trussPanels}분할)</option>
                      <option value="tie">단순 하현재 타이</option>
                      <option value="off">트러스 OFF</option>
                    </select>
                  </label>

                  <label className="space-y-1">
                    <span className="text-slate-500 block">트러스 분할 수</span>
                    <select
                      value={trussPanels}
                      disabled={!includeEaveChord || !buildTrussGirder}
                      onChange={(e) => setTrussPanels(Number(e.target.value))}
                      className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded font-mono text-slate-900 disabled:bg-slate-100 disabled:text-slate-400"
                    >
                      {[4, 6, 8, 10].map((p) => (
                        <option key={p} value={p}>
                          {p}분할
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1">
                    <span className="text-slate-500 block">Section X-가새</span>
                    <select
                      value={bracingEnabled ? 'on' : 'off'}
                      onChange={(e) => setBracingEnabled(e.target.value === 'on')}
                      className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded text-slate-900"
                    >
                      <option value="on">ON ({bracingAreaCm2.toFixed(1)} cm²)</option>
                      <option value="off">OFF (미적용)</option>
                    </select>
                  </label>

                  <label className="space-y-1">
                    <span className="text-slate-500 block">골짜기 적설 계수</span>
                    <input
                      type="number"
                      min={1.0}
                      max={2.0}
                      step={0.1}
                      value={valleySnowFactor}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        if (!Number.isNaN(v) && v >= 1 && v <= 2.5) setValleySnowFactor(v);
                      }}
                      className="w-full px-2.5 py-1.5 bg-white border border-slate-300 rounded font-mono text-slate-900"
                    />
                  </label>

                  <label className="space-y-1">
                    <span className="text-slate-500 block">지진계수 Cs / 가새 cm²</span>
                    <div className="flex gap-1.5">
                      <input
                        type="number"
                        min={0}
                        max={0.4}
                        step={0.01}
                        value={seismicCs}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v) && v >= 0 && v <= 0.4) setSeismicCs(v);
                        }}
                        className="w-1/2 px-2 py-1.5 bg-white border border-slate-300 rounded font-mono text-slate-900"
                        title="지진계수 Cs"
                      />
                      <input
                        type="number"
                        min={0.5}
                        max={10}
                        step={0.5}
                        value={bracingAreaCm2}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v) && v >= 0.5 && v <= 10) setBracingAreaCm2(v);
                        }}
                        className="w-1/2 px-2 py-1.5 bg-white border border-slate-300 rounded font-mono text-slate-900"
                        title="X-가새 단면적 (cm²)"
                      />
                    </div>
                  </label>
                </div>
              )}
            </section>

            {/* Validation Errors */}
            {parseErrors.length > 0 && (
              <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-sm text-rose-800 space-y-1">
                <div className="flex items-center gap-2 font-semibold">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>JSON 필수 키 검증 오류</span>
                </div>
                <ul className="list-disc pl-5 text-xs space-y-0.5">
                  {parseErrors.map((err, i) => (
                    <li key={i}>{err}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* ================================================================= */}
            {/* VIEW A: 3D 입체 프레임 검증 (PyNiteFEA 3D) - DEFAULT PREVIEW       */}
            {/* ================================================================= */}
            {activeView === 'pynite3d' && analysis3D && (
              <>
                {/* 4-Column KPI Strip */}
                <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <div className="text-xs text-slate-500">스키마 / 3D 솔버</div>
                    <div className="mt-1.5 text-base font-semibold font-mono tabular-nums text-slate-900 truncate">
                      {schemaName} / {verDisplay}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1">PyNiteFEA 3D 입체 프레임</div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <div className="text-xs text-slate-500">3D 골조 규모</div>
                    <div className="mt-1.5 text-base font-semibold font-mono tabular-nums text-slate-900">
                      {analysis3D.spanM}m × {analysis3D.nSpans}연동 × {nBaysZ}베이
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1">
                      He {analysis3D.eaveH}m ·{' '}
                      {analysis3D.trussActive
                        ? `트러스 ${trussPattern === 'pratt' ? 'Pratt' : 'Warren'} ${trussPanels}분할`
                        : includeEaveChord
                          ? '단순 하현재 타이'
                          : '트러스 OFF'}
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <div className="text-xs text-slate-500">지점 / X-가새</div>
                    <div className="mt-1.5 text-base font-semibold text-slate-900">{supportLabel}</div>
                    <div className="text-[11px] text-slate-500 mt-1">
                      가새 {bracingEnabled ? `ON (${bracingAreaCm2.toFixed(1)} cm²)` : 'OFF'}
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <div className="text-xs text-slate-500">풍압 qz / 적설 / 지진 Cs</div>
                    <div className="mt-1.5 text-base font-semibold font-mono tabular-nums text-slate-900">
                      {structData.loads_kpa.Wind_qz.toFixed(2)} / {structData.loads_kpa.Snow.toFixed(2)} kPa
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1">
                      Cs {seismicCs.toFixed(2)} · 골짜기 ×{valleySnowFactor.toFixed(2)}
                    </div>
                  </div>
                </section>

                {/* SECTION 1: 4-Stage Summary + Expandable Transposed Cross Table */}
                <section className="space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
                    <div>
                      <h2 className="text-lg font-semibold text-slate-900">
                        1. JS 1D DSM vs PyNite 3D 교차 검증표 (KDS 41 12 00)
                      </h2>
                      <p className="text-xs text-slate-500 mt-1">
                        보강 부재 추가에 따른 4단계 구조 성능 변화를 쉽게 확인하고, 하단 펼침 메뉴에서 9개 조합 전체의 엔지니어용 상세 수치를 교차 검증합니다.
                      </p>
                    </div>
                    <div className="flex items-center gap-2 text-xs text-slate-600 shrink-0">
                      <label htmlFor="tol-input-3d" className="whitespace-nowrap">
                        오차 허용 기준 (%)
                      </label>
                      <input
                        id="tol-input-3d"
                        type="number"
                        min={0.5}
                        max={50}
                        step={0.5}
                        value={errorThreshold}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v) && v > 0) setErrorThreshold(v);
                        }}
                        className="w-20 px-2.5 py-1.5 bg-white border border-slate-300 rounded-md font-mono tabular-nums text-slate-900"
                      />
                    </div>
                  </div>

                  {/* 1-1. 4-Stage Reinforcement Comparison */}
                  <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3.5">
                    <div className="text-sm font-bold text-slate-900">
                      1-1. 단계별 구조 보강 효과 비교 (쉬운 요약)
                    </div>

                    <div className="flex items-start gap-2.5 bg-sky-50 border border-sky-200 rounded-md px-3.5 py-2.5 text-xs text-sky-900">
                      <Info className="w-4 h-4 text-sky-600 shrink-0 mt-0.5" />
                      <span>
                        ※ 1D와 3D의 큰 차이는 계산 오류가 아니라, 아래 2~4단계의 보강 부재(하현재·트러스·X-가새)가 힘을 나누어 받기 때문에 발생하는 정상적인 저감 효과입니다.
                      </span>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 items-end">
                      <label className="space-y-1 text-xs">
                        <span className="text-slate-600 font-medium block">비교할 대표 하중 조합 선택</span>
                        <select
                          value={stageComboId}
                          onChange={(e) => setStageComboId(e.target.value)}
                          className="w-full px-3 py-2 bg-white border border-slate-300 rounded-md text-slate-900 cursor-pointer"
                        >
                          {LOAD_COMBOS_3D.map((c) => (
                            <option key={c.id} value={c.id}>
                              {c.id}
                              {c.id === governingUls ? ' (지배 ULS)' : ''} · {c.plainLabel} ({c.formula})
                            </option>
                          ))}
                        </select>
                      </label>

                      <div className="bg-slate-50 border border-slate-200 rounded-md px-3.5 py-2 text-xs text-slate-700">
                        {stageData.jsM !== null ? (
                          <>
                            <span className="font-semibold text-slate-900">{stageComboId} 1D DSM 기준값</span>: 지붕 휨모멘트 Mmax ={' '}
                            <span className="font-mono font-semibold text-slate-900">{stageData.jsM.toFixed(2)} kN·m</span>
                            {stageData.jsRy !== null && (
                              <>
                                {' '}· 1D 기둥 반력 Ry ={' '}
                                <span className="font-mono font-semibold text-slate-900">{stageData.jsRy.toFixed(2)} kN</span>
                              </>
                            )}
                          </>
                        ) : (
                          <>
                            <span className="font-semibold text-slate-900">{stageComboId}</span>: 3D 전용 장변 조합으로 1D DSM 대응값 없음 (1~4단계 3D 변화 비교)
                          </>
                        )}
                      </div>
                    </div>

                    <div className="overflow-x-auto border border-slate-200 rounded-md">
                      <table className="w-full text-xs text-left border-collapse">
                        <thead>
                          <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                            <th className="py-2.5 px-3 font-semibold whitespace-nowrap">단계</th>
                            <th className="py-2.5 px-3 font-semibold whitespace-nowrap">모델 구성 (쉬운 설명)</th>
                            <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">지붕 휨모멘트 Mmax (kN·m)</th>
                            <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">1D 대비 변화</th>
                            <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">기둥 수직반력 Ry (kN)</th>
                            <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">단변 흔들림 δx (mm)</th>
                            <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">장변 흔들림 δz (mm)</th>
                            <th className="py-2.5 px-3 font-semibold whitespace-nowrap">핵심 역할 (요약)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {stageData.rows.map((row) => (
                            <tr
                              key={row.stageLabel}
                              className={row.isFinal ? 'bg-sky-50/70 font-medium' : 'hover:bg-slate-50'}
                            >
                              <td className="py-2.5 px-3 font-semibold text-slate-900 whitespace-nowrap">
                                {row.stageLabel}
                              </td>
                              <td className="py-2.5 px-3 text-slate-700">{row.modelDesc}</td>
                              <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                                {row.mMaxKnm.toFixed(2)}
                              </td>
                              <td
                                className={`py-2.5 px-3 text-right font-mono tabular-nums whitespace-nowrap ${
                                  row.deltaSign === 'down'
                                    ? 'bg-emerald-50 text-emerald-700 font-semibold'
                                    : row.deltaSign === 'up'
                                      ? 'bg-amber-50 text-amber-700 font-semibold'
                                      : 'text-slate-500'
                                }`}
                              >
                                {row.deltaVs1d}
                              </td>
                              <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                                {row.ryMaxKn.toFixed(2)}
                              </td>
                              <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                                {row.eaveDxMm.toFixed(2)}
                              </td>
                              <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                                {row.eaveDzMm.toFixed(2)}
                              </td>
                              <td className="py-2.5 px-3 text-slate-600">{row.roleSummary}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* 1-2. Expandable Transposed Cross-Verification Table (Engineer View) */}
                  <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                    <button
                      type="button"
                      onClick={() => setCrossTableExpanded((v) => !v)}
                      className="w-full px-4 py-3 flex items-center justify-between text-left bg-slate-50 hover:bg-slate-100/80 transition-colors cursor-pointer"
                    >
                      <span className="inline-flex items-center gap-2 text-xs font-semibold text-slate-800">
                        {crossTableExpanded ? (
                          <ChevronDown className="w-4 h-4 text-slate-500" />
                        ) : (
                          <ChevronRight className="w-4 h-4 text-slate-500" />
                        )}
                        상세 수치 교차 검증표 (엔지니어용 · 9개 조합 전체)
                      </span>
                      <span className="text-[11px] text-slate-500">
                        {crossTableExpanded ? '접기' : '펼쳐서 보기 (LC1 ~ LC6z 세로형)'}
                      </span>
                    </button>

                    {crossTableExpanded && (
                      <div className="p-4 space-y-3 border-t border-slate-200">
                        <div className="overflow-x-auto border border-slate-200 rounded-md">
                          <table className="w-full text-xs border-collapse">
                            <thead>
                              <tr className="bg-slate-50 border-b border-slate-200 text-slate-700">
                                <th className="py-2 px-3 text-left font-semibold whitespace-nowrap sticky left-0 bg-slate-50 border-r border-slate-200">
                                  검증 항목
                                </th>
                                {analysis3D.crossRows.map((r) => (
                                  <th
                                    key={r.comboId}
                                    onClick={() => setSelectedCombo3D(r.comboId)}
                                    className={`py-2 px-2.5 text-right font-mono font-semibold whitespace-nowrap cursor-pointer transition-colors ${
                                      selectedCombo3D === r.comboId
                                        ? 'bg-blue-50 text-blue-700'
                                        : 'hover:bg-slate-100'
                                    }`}
                                  >
                                    {r.comboLabel}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100">
                              {crossMetricRows.map((metric) => (
                                <tr key={metric.label} className="hover:bg-slate-50/70">
                                  <td className="py-2 px-3 font-medium text-slate-800 whitespace-nowrap sticky left-0 bg-white border-r border-slate-200">
                                    {metric.label}
                                  </td>
                                  {analysis3D.crossRows.map((r) => {
                                    const val = metric.get(r);
                                    const isErrExceed =
                                      metric.kind === 'err' && val !== null && val > errorThreshold;
                                    const isRedGood = metric.kind === 'pct' && val !== null && val > 5.0;
                                    return (
                                      <td
                                        key={r.comboId}
                                        className={`py-2 px-2.5 text-right font-mono tabular-nums whitespace-nowrap ${
                                          isErrExceed
                                            ? 'bg-rose-50 text-rose-700 font-semibold'
                                            : isRedGood
                                              ? 'bg-emerald-50 text-emerald-700 font-semibold'
                                              : 'text-slate-700'
                                        }`}
                                      >
                                        {metric.kind === 'pct' ? formatPct1(val) : formatNum(val)}
                                      </td>
                                    );
                                  })}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>

                        <div className="bg-slate-50 border border-slate-200 rounded-md px-3.5 py-2.5 text-[11px] text-slate-600 leading-relaxed">
                          <span className="font-semibold text-slate-800 block mb-0.5">조합식 안내</span>
                          {analysis3D.crossRows.map((r, idx) => (
                            <span key={r.comboId}>
                              {idx > 0 && ' · '}
                              <b className="text-slate-800">{r.comboLabel}</b>: {r.formula}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Error Threshold Notice */}
                  {exceeded3D.length > 0 ? (
                    <div className="flex items-start gap-2.5 bg-amber-50 border border-amber-200 rounded-md px-3.5 py-2.5 text-xs text-amber-900">
                      <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                      <span>
                        허용 오차 기준({errorThreshold.toFixed(1)}%) 초과 조합:{' '}
                        {exceeded3D
                          .map((c) => `${c.comboLabel} (M ${formatNum(c.mErrPct)}% / V ${formatNum(c.vErrPct)}%)`)
                          .join(' · ')}{' '}
                        — 3D 공간 강성(처마 트러스·X-가새 하중 분배)에 의한 정상적인 저감 차이인지 확인해 주세요.
                      </span>
                    </div>
                  ) : (
                    <div className="flex items-center gap-2 bg-emerald-50 border border-emerald-200 rounded-md px-3.5 py-2.5 text-xs text-emerald-900">
                      <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                      <span>
                        1D DSM 비교 대상 조합이 모두 허용 오차 기준({errorThreshold.toFixed(1)}%) 이내로 교차 검증되었습니다.
                      </span>
                    </div>
                  )}
                </section>

                {/* SECTION 2: 3D Detailed Result Table (Transposed Report-Ready Layout) */}
                <section className="space-y-3.5">
                  <div>
                    <h2 className="text-lg font-semibold text-slate-900">
                      2. 3D 입체 프레임 하중 조합별 상세 결과 (PyNiteFEA)
                    </h2>
                    <p className="text-xs text-slate-500 mt-1">
                      보고서 활용이 용이하도록 LC1~LC6z 9개 조합을 열(Column)로, 반력·모멘트·전단력·처짐·트러스 사재 및 X-가새 축력을 행(Row)으로 배치했습니다. 조합 열을 클릭하면 하단 3D 뷰어가 전환됩니다.
                    </p>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
                    <div className="overflow-x-auto border border-slate-200 rounded-md">
                      <table className="w-full text-xs border-collapse">
                        <thead>
                          <tr className="bg-slate-50 border-b border-slate-200 text-slate-700">
                            <th className="py-2 px-3 text-left font-semibold whitespace-nowrap sticky left-0 bg-slate-50 border-r border-slate-200">
                              해석 항목
                            </th>
                            {analysis3D.crossRows.map((r) => (
                              <th
                                key={r.comboId}
                                onClick={() => setSelectedCombo3D(r.comboId)}
                                className={`py-2 px-2.5 text-right font-mono font-semibold whitespace-nowrap cursor-pointer transition-colors ${
                                  selectedCombo3D === r.comboId
                                    ? 'bg-blue-50 text-blue-700'
                                    : 'hover:bg-slate-100'
                                }`}
                              >
                                {r.comboLabel}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {detail3DMetricRows.map((metric) => (
                            <tr key={metric.label} className="hover:bg-slate-50/70">
                              <td className="py-2 px-3 font-medium text-slate-800 whitespace-nowrap sticky left-0 bg-white border-r border-slate-200">
                                {metric.label}
                              </td>
                              {analysis3D.crossRows.map((r) => {
                                const val = metric.get(r.comboId);
                                const isUplift = metric.isUpliftRow && val !== null && val < -0.05;
                                return (
                                  <td
                                    key={r.comboId}
                                    onClick={() => setSelectedCombo3D(r.comboId)}
                                    className={`py-2 px-2.5 text-right font-mono tabular-nums whitespace-nowrap cursor-pointer ${
                                      isUplift
                                        ? 'bg-orange-50 text-orange-700 font-semibold'
                                        : selectedCombo3D === r.comboId
                                          ? 'bg-blue-50/35 text-slate-900 font-medium'
                                          : 'text-slate-700'
                                    }`}
                                  >
                                    {formatNum(val)}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <div className="bg-slate-50 border border-slate-200 rounded-md px-3.5 py-2.5 text-[11px] text-slate-600 leading-relaxed">
                      <span className="font-semibold text-slate-800 block mb-0.5">조합식 안내</span>
                      {analysis3D.crossRows.map((r, idx) => (
                        <span key={r.comboId}>
                          {idx > 0 && ' · '}
                          <b className="text-slate-800">{r.comboLabel}</b>: {r.formula}
                        </span>
                      ))}
                    </div>

                    {analysis3D.comboResults.LC5.ryMinKn < -0.05 && (
                      <div className="flex items-start gap-2.5 bg-orange-50 border border-orange-200 rounded-md px-3.5 py-2.5 text-xs text-orange-900">
                        <AlertTriangle className="w-4 h-4 text-orange-600 shrink-0 mt-0.5" />
                        <span>
                          <b className="font-mono">LC5 (0.9D + 1.3Wx)</b>에서 지점 인발력(양압){' '}
                          <b className="font-mono">{analysis3D.comboResults.LC5.ryMinKn.toFixed(2)} kN</b>이 감지되었습니다. 기초 자중 및 앵커볼트 인발 저항력을 반드시 검토해 주세요.
                        </span>
                      </div>
                    )}
                  </div>
                </section>

                {/* SECTION 3: Interactive 3D Visualization */}
                {activeScene3D && (
                  <section className="space-y-3.5">
                    <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-3">
                      <div>
                        <h2 className="text-lg font-semibold text-slate-900">
                          3. 3D 변형 형상 및 지점 반력 시각화 (PyNiteFEA 3D 인터랙티브 프리뷰)
                        </h2>
                        <p className="text-xs text-slate-500 mt-1">
                          기둥·래프터·트러스 거더·하현재 연결보·중도리·측벽 가로바·X-브레이싱의 3D 입체 변형과 반력 벡터를 마우스 드래그로 회전해 확인합니다.
                        </p>
                      </div>

                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <button
                          type="button"
                          onClick={() => {
                            const rec = analysis3D.recommendedCombos[0];
                            if (rec) setSelectedCombo3D(rec.id);
                          }}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 font-medium text-blue-700 bg-blue-50 border border-blue-200 rounded-md hover:bg-blue-100 cursor-pointer"
                        >
                          <Sparkles className="w-3.5 h-3.5" />
                          보강·주의 조합 ({analysis3D.recommendedCombos.map((r) => r.id).join(', ')})
                        </button>
                      </div>
                    </div>

                    <div className="bg-white border border-slate-200 rounded-lg p-3.5 flex flex-col lg:flex-row lg:items-center justify-between gap-3 text-xs">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {LOAD_COMBOS_3D.map((c) => (
                          <button
                            key={c.id}
                            type="button"
                            onClick={() => setSelectedCombo3D(c.id)}
                            className={`px-2.5 py-1 font-mono rounded border transition-colors cursor-pointer ${
                              selectedCombo3D === c.id
                                ? 'bg-slate-900 text-white border-slate-900 font-semibold'
                                : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                            }`}
                          >
                            {c.id}
                          </button>
                        ))}
                      </div>

                      <div className="flex flex-wrap items-center gap-3">
                        <div className="inline-flex rounded-md border border-slate-300 overflow-hidden">
                          {(
                            [
                              ['displacement', '변위 컨투어'],
                              ['moment', '부재력 (M)'],
                              ['reactions', '반력 벡터'],
                            ] as const
                          ).map(([mode, label]) => (
                            <button
                              key={mode}
                              type="button"
                              onClick={() => setViewMode3D(mode)}
                              className={`px-2.5 py-1 text-xs font-medium cursor-pointer transition-colors ${
                                viewMode3D === mode
                                  ? 'bg-blue-600 text-white'
                                  : 'bg-white text-slate-700 hover:bg-slate-50'
                              }`}
                            >
                              {label}
                            </button>
                          ))}
                        </div>

                        <label className="inline-flex items-center gap-2 text-slate-600">
                          <span>배율 ×{scale3D}</span>
                          <input
                            type="range"
                            min={4}
                            max={45}
                            value={scale3D}
                            onChange={(e) => setScale3D(Number(e.target.value))}
                            className="w-24 accent-blue-600"
                          />
                        </label>
                      </div>
                    </div>

                    <Frame3DViewport
                      scene={activeScene3D}
                      comboId={selectedCombo3D}
                      comboResult={analysis3D.comboResults[selectedCombo3D]}
                      viewMode={viewMode3D}
                      scaleFactor={scale3D}
                    />
                  </section>
                )}

                {/* SECTION 4: Export Actions */}
                <section className="space-y-3">
                  <h2 className="text-lg font-semibold text-slate-900">
                    4. greenhouse_feed_app 역연동 파일 내보내기
                  </h2>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <button
                      type="button"
                      onClick={handleDownloadCsv3D}
                      className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      교차 검증표 CSV (9개 조합 · UTF-8 BOM)
                    </button>
                    <button
                      type="button"
                      onClick={handleDownloadBundle3D}
                      className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      통합 번들 JSON ({selectedCombo3D})
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadTextFile('app.py', appPySource, 'text/x-python;charset=utf-8')
                      }
                      className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Streamlit 통합 app.py (FreeCAD/FEM 포함)
                    </button>
                  </div>
                </section>
              </>
            )}

            {/* ================================================================= */}
            {/* VIEW B: 1D 프레임 검증 (anastruct)                                 */}
            {/* ================================================================= */}
            {activeView === 'anastruct1d' && activeSolution1D && (
              <>
                <section className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
                  <table className="w-full text-xs text-left border-collapse">
                    <thead>
                      <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                        <th className="py-2.5 px-3 font-semibold whitespace-nowrap">조합</th>
                        <th className="py-2.5 px-3 font-semibold whitespace-nowrap">조합식</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">JS Ry(kN)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">Py Ry(kN)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">JS Rx(kN)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">Py Rx(kN)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">JS Mmax(kN·m)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">Py Mmax(kN·m)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">M 오차(%)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">JS Vmax(kN)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">Py Vmax(kN)</th>
                        <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">V 오차(%)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {rows1D.map((r) => (
                        <tr
                          key={r.comboId}
                          onClick={() => setSelectedCombo1D(r.comboId)}
                          className={`cursor-pointer ${
                            selectedCombo1D === r.comboId ? 'bg-blue-50/50' : 'hover:bg-slate-50'
                          }`}
                        >
                          <td className="py-2.5 px-3 font-mono font-semibold text-slate-900 whitespace-nowrap">
                            {r.comboId}
                            {r.comboId === governingUls && (
                              <span className="ml-1 text-[11px] text-blue-700 font-sans">ULS</span>
                            )}
                          </td>
                          <td className="py-2.5 px-3 text-slate-700 whitespace-nowrap">{r.formula}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">{formatNum(r.jsRy)}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">{formatNum(r.pyRy)}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">{formatNum(r.jsRx)}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">{formatNum(r.pyRx)}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">{formatNum(r.jsM)}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">{formatNum(r.pyM)}</td>
                          <td
                            className={`py-2.5 px-3 text-right font-mono tabular-nums ${
                              r.mErrPct !== null && r.mErrPct > errorThreshold
                                ? 'bg-rose-50 text-rose-700 font-semibold'
                                : 'text-slate-700'
                            }`}
                          >
                            {formatNum(r.mErrPct)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">{formatNum(r.jsV)}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">{formatNum(r.pyV)}</td>
                          <td
                            className={`py-2.5 px-3 text-right font-mono tabular-nums ${
                              r.vErrPct !== null && r.vErrPct > errorThreshold
                                ? 'bg-rose-50 text-rose-700 font-semibold'
                                : 'text-slate-700'
                            }`}
                          >
                            {formatNum(r.vErrPct)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>

                <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <DiagramCard
                    title={`BMD · 휨모멘트도 (${activeSolution1D.id})`}
                    subtitle={`Mmax ${activeSolution1D.maxM.toFixed(2)} kN·m`}
                    kind="bmd"
                    solution={activeSolution1D}
                  />
                  <DiagramCard
                    title={`SFD · 전단력도 (${activeSolution1D.id})`}
                    subtitle={`Vmax ${activeSolution1D.maxV.toFixed(2)} kN`}
                    kind="sfd"
                    solution={activeSolution1D}
                  />
                  <DiagramCard
                    title={`반력도 · Reaction Force (${activeSolution1D.id})`}
                    subtitle={`Ry max ${activeSolution1D.maxRy.toFixed(2)} kN · Rx max ${activeSolution1D.maxRx.toFixed(2)} kN`}
                    kind="reaction"
                    solution={activeSolution1D}
                  />
                  <DiagramCard
                    title={`변형도 · Displacement (${activeSolution1D.id})`}
                    subtitle={`δmax ${activeSolution1D.maxDispMm.toFixed(2)} mm`}
                    kind="displacement"
                    solution={activeSolution1D}
                  />
                </section>
              </>
            )}
          </>
        )}
      </main>
    </div>
  );
}
