import { type ChangeEvent, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Download, FileJson, Upload } from 'lucide-react';
import appPySource from '../app.py?raw';
import { DeployCodePanel, downloadTextFile } from './components/DeployCodePanel';
import { DiagramCard } from './components/DiagramCard';
import {
  extractSeismicCs,
  LOAD_COMBOS,
  runAllCombosDsm,
  type StructAnalysisJson,
  validateStructJson,
} from './lib/dsmSolver';
import { SAMPLE_STRUCT_JSON } from './lib/sampleModel';

type ActiveView = 'verifier' | 'deploy';

function formatNum(val: number | null): string {
  if (val === null || Number.isNaN(val)) return '-';
  return val.toFixed(2);
}

export default function App() {
  const [activeView, setActiveView] = useState<ActiveView>('verifier');
  const [structData, setStructData] = useState<StructAnalysisJson>(SAMPLE_STRUCT_JSON);
  const [sourceLabel, setSourceLabel] = useState<string>('샘플 3연동 온실 모델 (8.0m × 3연동)');
  const [parseErrors, setParseErrors] = useState<string[]>([]);
  const [errorThreshold, setErrorThreshold] = useState<number>(5.0);
  const [seismicCs, setSeismicCs] = useState<number>(() => extractSeismicCs(SAMPLE_STRUCT_JSON));
  const [selectedComboId, setSelectedComboId] = useState<string>(
    SAMPLE_STRUCT_JSON.governing?.uls_combo_id ?? 'LC3',
  );
  const [multiSelectedCombos, setMultiSelectedCombos] = useState<string[]>([
    SAMPLE_STRUCT_JSON.governing?.uls_combo_id ?? 'LC3',
  ]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const diagramGridRef = useRef<HTMLDivElement | null>(null);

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
      const comboIds = LOAD_COMBOS.map((c) => c.id);
      setSelectedComboId(govId && comboIds.includes(govId) ? govId : 'LC3');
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
    setSelectedComboId(SAMPLE_STRUCT_JSON.governing?.uls_combo_id ?? 'LC3');
  };

  const solved = useMemo(() => {
    try {
      return { result: runAllCombosDsm(structData, seismicCs), error: null as string | null };
    } catch (err) {
      return {
        result: null,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }, [structData, seismicCs]);

  const rows = solved.result?.rows ?? [];
  const activeSolution = solved.result?.solutions[selectedComboId];

  const exceededCombos = useMemo(() => {
    return rows.filter(
      (r) =>
        (r.mErrPct !== null && r.mErrPct > errorThreshold) ||
        (r.vErrPct !== null && r.vErrPct > errorThreshold),
    );
  }, [rows, errorThreshold]);

  useEffect(() => {
    const exceededIds = exceededCombos.map((c) => c.comboId);
    if (exceededIds.length > 0) {
      setMultiSelectedCombos(exceededIds);
    } else {
      setMultiSelectedCombos([selectedComboId]);
    }
  }, [structData, errorThreshold, exceededCombos, selectedComboId]);

  const toggleMultiCombo = (cid: string) => {
    setMultiSelectedCombos((prev) =>
      prev.includes(cid) ? prev.filter((id) => id !== cid) : [...prev, cid],
    );
  };

  const hasJsComparison = rows.some((r) => r.mErrPct !== null || r.vErrPct !== null);

  const handleDownloadCsv = () => {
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
    ];
    const lines = [
      headers.join(','),
      ...rows.map((r) =>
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
        ].join(','),
      ),
    ];
    downloadTextFile('struct_verification.csv', '\uFEFF' + lines.join('\n'), 'text/csv;charset=utf-8');
  };

  const build2x2PngDataUrl = async (): Promise<string | null> => {
    const gridEl = diagramGridRef.current;
    if (!gridEl) return null;
    const svgs = Array.from(gridEl.querySelectorAll('svg'));
    if (svgs.length < 4) return null;

    const panelW = 760;
    const panelH = 380;
    const pad = 28;
    const headerH = 52;
    const titleH = 26;
    const canvasW = pad * 3 + panelW * 2;
    const canvasH = headerH + pad * 3 + (panelH + titleH) * 2;

    const canvas = document.createElement('canvas');
    canvas.width = canvasW;
    canvas.height = canvasH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, canvasW, canvasH);

    ctx.fillStyle = '#0F172A';
    ctx.font = 'bold 20px "IBM Plex Sans KR", sans-serif';
    ctx.fillText(`Greenhouse 1D Structural Analysis Diagrams (${selectedComboId})`, pad, 36);

    const titles = [
      `BMD (${selectedComboId})`,
      `SFD (${selectedComboId})`,
      `Reactions (${selectedComboId})`,
      `Displacement (${selectedComboId})`,
    ];

    const serializer = new XMLSerializer();
    for (let idx = 0; idx < 4; idx++) {
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const x = pad + col * (panelW + pad);
      const y = headerH + pad + row * (panelH + titleH + pad);

      ctx.fillStyle = '#1E293B';
      ctx.font = '600 15px "IBM Plex Sans KR", sans-serif';
      ctx.fillText(titles[idx], x, y + 16);

      const svgClone = svgs[idx].cloneNode(true) as SVGSVGElement;
      svgClone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
      svgClone.setAttribute('width', String(panelW));
      svgClone.setAttribute('height', String(panelH));
      const svgStr = serializer.serializeToString(svgClone);
      const svgBlob = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(svgBlob);

      try {
        await new Promise<void>((resolve, reject) => {
          const img = new Image();
          img.onload = () => {
            ctx.fillStyle = '#F8FAFC';
            ctx.fillRect(x, y + titleH, panelW, panelH);
            ctx.drawImage(img, x, y + titleH, panelW, panelH);
            ctx.strokeStyle = '#E2E8F0';
            ctx.lineWidth = 1;
            ctx.strokeRect(x, y + titleH, panelW, panelH);
            resolve();
          };
          img.onerror = () => reject(new Error('SVG rasterization failed'));
          img.src = url;
        });
      } finally {
        URL.revokeObjectURL(url);
      }
    }

    return canvas.toDataURL('image/png');
  };

  const handleDownloadPng = async () => {
    const dataUrl = await build2x2PngDataUrl();
    if (!dataUrl) return;
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = 'anastruct_diagrams.png';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const buildCombinedMultiPngDataUrl = async (combos: string[]): Promise<string | null> => {
    if (combos.length === 0) return null;
    if (combos.length === 1 && combos[0] === selectedComboId) {
      return build2x2PngDataUrl();
    }
    const baseDataUrl = await build2x2PngDataUrl();
    if (!baseDataUrl) return null;

    const cols = 2;
    const gridRows = Math.ceil(combos.length / cols);
    const cellW = 720;
    const cellH = 420;
    const headerH = 44;
    const topBannerH = 56;
    const pad = 28;
    const gap = 24;

    const canvasW = pad * 2 + cols * cellW + (cols - 1) * gap;
    const canvasH = topBannerH + pad * 2 + gridRows * (cellH + headerH) + (gridRows - 1) * gap;

    const canvas = document.createElement('canvas');
    canvas.width = canvasW;
    canvas.height = canvasH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, canvasW, canvasH);
    ctx.fillStyle = '#0F172A';
    ctx.font = 'bold 20px "IBM Plex Sans KR", sans-serif';
    ctx.fillText(
      `Greenhouse 1D Structural Multi-Combo Diagrams (${combos.join(', ')})`,
      pad,
      36,
    );

    const previewImg = await new Promise<HTMLImageElement | null>((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = baseDataUrl;
    });

    combos.forEach((cid, idx) => {
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const x = pad + c * (cellW + gap);
      const y = topBannerH + pad + r * (cellH + headerH + gap);
      const comboDef = LOAD_COMBOS.find((item) => item.id === cid);
      const sol = solved.result?.solutions[cid];

      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(x, y, cellW, cellH + headerH);
      ctx.fillStyle = '#F8FAFC';
      ctx.fillRect(x, y, cellW, headerH);
      ctx.strokeStyle = '#CBD5E1';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, y, cellW, cellH + headerH);
      ctx.beginPath();
      ctx.moveTo(x, y + headerH);
      ctx.lineTo(x + cellW, y + headerH);
      ctx.stroke();

      ctx.fillStyle = '#0F172A';
      ctx.font = 'bold 16px "IBM Plex Mono", monospace';
      ctx.fillText(`${cid}  |  ${comboDef?.formula ?? ''}`, x + 14, y + 28);

      if (cid === selectedComboId && previewImg) {
        ctx.drawImage(previewImg, x + 8, y + headerH + 8, cellW - 16, cellH - 16);
      } else if (sol) {
        ctx.fillStyle = '#475569';
        ctx.font = '14px "IBM Plex Mono", monospace';
        ctx.fillText(`Ry max: ${sol.maxRy.toFixed(2)} kN   Rx max: ${sol.maxRx.toFixed(2)} kN`, x + 20, y + headerH + 46);
        ctx.fillText(`Mmax:   ${sol.maxM.toFixed(2)} kN·m   Vmax:   ${sol.maxV.toFixed(2)} kN`, x + 20, y + headerH + 74);
        ctx.fillText(`δmax:   ${sol.maxDispMm.toFixed(2)} mm`, x + 20, y + headerH + 102);
      }
    });

    return canvas.toDataURL('image/png');
  };

  const handleDownloadMultiPng = async () => {
    const dataUrl = await buildCombinedMultiPngDataUrl(multiSelectedCombos);
    if (!dataUrl) return;
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = 'anastruct_diagrams_multi.png';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const handleDownloadBundle = async () => {
    const dataUrl = await build2x2PngDataUrl();
    const base64Png = dataUrl ? dataUrl.replace(/^data:image\/png;base64,/, '') : null;
    const multiDataUrl = await buildCombinedMultiPngDataUrl(multiSelectedCombos);
    const combinedBase64Png = multiDataUrl
      ? multiDataUrl.replace(/^data:image\/png;base64,/, '')
      : null;
    const bundle = {
      schema: 'struct_verification_bundle_v1',
      combo_id: selectedComboId,
      selected_combos: multiSelectedCombos,
      tolerance_pct: errorThreshold,
      seismic_cs: seismicCs,
      rows: rows.map((r) => ({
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
      })),
      diagram_png_base64: base64Png,
      combined_diagram_png_base64: combinedBase64Png,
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
      ? '고정 지점'
      : structData.geometry.base_support === 'pinned'
        ? '핀 지점'
        : structData.supports.some((s) => s.rz)
          ? '고정 지점'
          : '핀 지점';

  const governingUls = structData.governing?.uls_combo_id ?? 'LC3';

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="sticky top-0 z-20 bg-white border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-6 h-14 flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveView('verifier');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            온실 1D 구조해석 교차 검증기
          </a>

          <nav className="flex items-center gap-6 text-sm font-medium">
            <button
              type="button"
              onClick={() => setActiveView('verifier')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeView === 'verifier'
                  ? 'border-blue-600 text-slate-900'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              교차 검증 프리뷰
            </button>
            <button
              type="button"
              onClick={() => setActiveView('deploy')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeView === 'deploy'
                  ? 'border-blue-600 text-slate-900'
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

      <main id="top" className="max-w-7xl mx-auto px-6 py-8 space-y-8">
        {activeView === 'deploy' ? (
          <DeployCodePanel />
        ) : (
          <>
            {/* File Upload & Model Source Bar */}
            <section className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
              <div className="space-y-1">
                <h1 className="text-xl font-bold tracking-tight text-slate-900">
                  struct_analysis JSON 교차 검증 워크벤치
                </h1>
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <span>현재 모델: {sourceLabel}</span>
                  <span aria-hidden="true">·</span>
                  <span>단위계: kN, m</span>
                  <span aria-hidden="true">·</span>
                  <span>절점 {structData.nodes.length}개 / 부재 {structData.elements.length}개</span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2.5 shrink-0">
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
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5" />
                  JSON 파일 업로드
                </button>
                <button
                  type="button"
                  onClick={handleLoadSample}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <FileJson className="w-3.5 h-3.5" />
                  샘플 모델 불러오기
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
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  샘플 JSON 저장
                </button>
              </div>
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

            {solved.error && (
              <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-sm text-rose-800">
                구조해석 실행 오류: {solved.error}
              </div>
            )}

            {/* 4-Column Summary KPI Strip */}
            <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">스키마 / 엔진 버전</div>
                <div className="mt-1.5 text-base font-semibold font-mono tabular-nums text-slate-900 truncate">
                  {schemaName} / {verDisplay}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">대표 골조</div>
                <div className="mt-1.5 text-base font-semibold font-mono tabular-nums text-slate-900">
                  {structData.geometry.span_m} m × {structData.geometry.frame_spans ?? '-'}연동
                  <span className="text-xs font-normal text-slate-500 ml-1.5">
                    He {structData.geometry.eave_h_m ?? '-'} m
                  </span>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">지점 조건</div>
                <div className="mt-1.5 text-base font-semibold text-slate-900">{supportLabel}</div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">풍압 qz / 적설 / 지진 Cs</div>
                <div className="mt-1.5 text-base font-semibold font-mono tabular-nums text-slate-900">
                  {structData.loads_kpa.Wind_qz.toFixed(2)} / {structData.loads_kpa.Snow.toFixed(2)} kPa
                  <span className="text-xs font-normal text-slate-500 ml-1.5">
                    Cs {seismicCs.toFixed(2)}
                  </span>
                </div>
              </div>
            </section>

            {/* Section 1: Cross-Verification Table */}
            <section className="space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900">
                    1. 하중 조합별 교차 검증표 (JS DSM vs 1D Frame Solver)
                  </h2>
                  <p className="text-xs text-slate-500 mt-1">
                    7개 하중 조합(LC1~LC6 지진 포함, SLS)에 대해 반력(Ry, Rx), 최대 휨모멘트(Mmax), 최대 전단력(Vmax) 및 상대 오차를 비교합니다.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 shrink-0">
                  <div className="flex items-center gap-2">
                    <label htmlFor="cs-input" className="whitespace-nowrap">
                      지진계수 Cs (LC6)
                    </label>
                    <input
                      id="cs-input"
                      type="number"
                      min={0}
                      max={0.4}
                      step={0.01}
                      value={seismicCs}
                      onChange={(e) => {
                        const val = parseFloat(e.target.value);
                        if (!Number.isNaN(val) && val >= 0 && val <= 0.4) setSeismicCs(val);
                      }}
                      className="w-20 px-2.5 py-1.5 bg-white border border-slate-300 rounded-md font-mono tabular-nums text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600/30 focus:border-blue-600"
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <label htmlFor="tol-input" className="whitespace-nowrap">
                      오차 허용 기준 (%)
                    </label>
                    <input
                      id="tol-input"
                      type="number"
                      min={0.1}
                      max={50}
                      step={0.5}
                      value={errorThreshold}
                      onChange={(e) => {
                        const val = parseFloat(e.target.value);
                        if (!Number.isNaN(val) && val > 0) setErrorThreshold(val);
                      }}
                      className="w-20 px-2.5 py-1.5 bg-white border border-slate-300 rounded-md font-mono tabular-nums text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600/30 focus:border-blue-600"
                    />
                  </div>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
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
                    {rows.map((r) => {
                      const mExceed = r.mErrPct !== null && r.mErrPct > errorThreshold;
                      const vExceed = r.vErrPct !== null && r.vErrPct > errorThreshold;
                      return (
                        <tr
                          key={r.comboId}
                          onClick={() => setSelectedComboId(r.comboId)}
                          className={`cursor-pointer transition-colors ${
                            selectedComboId === r.comboId
                              ? 'bg-blue-50/50'
                              : 'hover:bg-slate-50'
                          }`}
                        >
                          <td className="py-2.5 px-3 font-mono font-semibold text-slate-900 whitespace-nowrap">
                            {r.comboId}
                            {r.comboId === governingUls && (
                              <span className="ml-1.5 text-[11px] font-sans font-medium text-blue-700">
                                ULS
                              </span>
                            )}
                          </td>
                          <td className="py-2.5 px-3 text-slate-700 whitespace-nowrap">{r.formula}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                            {formatNum(r.jsRy)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">
                            {formatNum(r.pyRy)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                            {formatNum(r.jsRx)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">
                            {formatNum(r.pyRx)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                            {formatNum(r.jsM)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">
                            {formatNum(r.pyM)}
                          </td>
                          <td
                            className={`py-2.5 px-3 text-right font-mono tabular-nums ${
                              mExceed
                                ? 'bg-rose-50 text-rose-700 font-semibold'
                                : 'text-slate-700'
                            }`}
                          >
                            {formatNum(r.mErrPct)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                            {formatNum(r.jsV)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">
                            {formatNum(r.pyV)}
                          </td>
                          <td
                            className={`py-2.5 px-3 text-right font-mono tabular-nums ${
                              vExceed
                                ? 'bg-rose-50 text-rose-700 font-semibold'
                                : 'text-slate-700'
                            }`}
                          >
                            {formatNum(r.vErrPct)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Error Threshold Banner + 3-Column Download Row */}
              <div className="space-y-3">
                <div>
                  {exceededCombos.length > 0 ? (
                    <div className="flex items-start gap-2.5 bg-amber-50 border border-amber-200 rounded-md px-3.5 py-2.5 text-xs text-amber-900">
                      <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                      <span>
                        허용 오차 기준({errorThreshold.toFixed(1)}%) 초과 감지:{' '}
                        {exceededCombos
                          .map((c) => `${c.comboId} (M ${formatNum(c.mErrPct)}% / V ${formatNum(c.vErrPct)}%)`)
                          .join(' · ')}
                      </span>
                    </div>
                  ) : hasJsComparison ? (
                    <div className="flex items-center gap-2 bg-emerald-50 border border-emerald-200 rounded-md px-3.5 py-2.5 text-xs text-emerald-900">
                      <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                      <span>
                        모든 하중 조합이 허용 오차 기준({errorThreshold.toFixed(1)}%) 이내로 교차 검증되었습니다.
                      </span>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500">
                      JSON에 JS 비교 결과(results_by_combo)가 없어 재계산 결과만 표시합니다.
                    </p>
                  )}
                </div>

                {/* Multi-combo PNG selector card */}
                <div className="bg-white border border-slate-200 rounded-lg p-3.5 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                  <div className="space-y-1.5">
                    <div className="text-xs font-medium text-slate-700">
                      다중 조합 통합 PNG 내보내기 대상 선택 (2개 이상 비교 가능)
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {LOAD_COMBOS.map((c) => {
                        const active = multiSelectedCombos.includes(c.id);
                        return (
                          <button
                            key={c.id}
                            type="button"
                            onClick={() => toggleMultiCombo(c.id)}
                            className={`px-2.5 py-1 text-xs font-mono rounded border transition-colors whitespace-nowrap cursor-pointer ${
                              active
                                ? 'bg-slate-900 text-white border-slate-900'
                                : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                            }`}
                          >
                            {c.id}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={multiSelectedCombos.length === 0}
                    onClick={() => void handleDownloadMultiPng()}
                    className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-50 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    통합 PNG 다운로드 ({multiSelectedCombos.length}개 조합)
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <button
                    type="button"
                    onClick={handleDownloadCsv}
                    className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    교차 검증표 CSV 다운로드 (UTF-8 BOM)
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDownloadPng()}
                    className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    2×2 다이어그램 PNG 다운로드 ({selectedComboId})
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDownloadBundle()}
                    className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    통합 번들 JSON 다운로드 ({selectedComboId})
                  </button>
                </div>
              </div>
            </section>

            {/* Section 2: 2x2 Structural Diagrams */}
            {activeSolution && (
              <section className="space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                  <div>
                    <h2 className="text-lg font-semibold text-slate-900">
                      2. 구조해석 다이어그램 (2×2 레이아웃)
                    </h2>
                    <p className="text-xs text-slate-500 mt-1">
                      하중 조합을 전환해 BMD·SFD·반력도·변형도를 확인하세요. 표의 행을 클릭해도 조합이 전환됩니다.
                    </p>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <label htmlFor="combo-select" className="text-xs text-slate-600 whitespace-nowrap">
                      하중 조합 선택
                    </label>
                    <select
                      id="combo-select"
                      value={selectedComboId}
                      onChange={(e) => setSelectedComboId(e.target.value)}
                      className="px-3 py-2 text-xs font-medium bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600/30 focus:border-blue-600 cursor-pointer"
                    >
                      {LOAD_COMBOS.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.id} · {c.formula}
                          {c.id === governingUls ? ' [지배 ULS]' : ''}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div ref={diagramGridRef} className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <DiagramCard
                    title={`BMD · 휨모멘트도 (${activeSolution.id})`}
                    subtitle={`Mmax ${activeSolution.maxM.toFixed(2)} kN·m`}
                    kind="bmd"
                    solution={activeSolution}
                  />
                  <DiagramCard
                    title={`SFD · 전단력도 (${activeSolution.id})`}
                    subtitle={`Vmax ${activeSolution.maxV.toFixed(2)} kN`}
                    kind="sfd"
                    solution={activeSolution}
                  />
                  <DiagramCard
                    title={`반력도 · Reaction Force (${activeSolution.id})`}
                    subtitle={`Ry max ${activeSolution.maxRy.toFixed(2)} kN · Rx max ${activeSolution.maxRx.toFixed(2)} kN`}
                    kind="reaction"
                    solution={activeSolution}
                  />
                  <DiagramCard
                    title={`변형도 · Displacement (${activeSolution.id})`}
                    subtitle={`δmax ${activeSolution.maxDispMm.toFixed(2)} mm`}
                    kind="displacement"
                    solution={activeSolution}
                  />
                </div>
              </section>
            )}
          </>
        )}
      </main>
    </div>
  );
}
