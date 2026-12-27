import { type PointerEvent, useMemo, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  type Combo3DResult,
  type Frame3DScene,
  MEMBER_CATEGORY_KR,
  type Member3D,
} from '../lib/frame3dPreview';

export type ViewMode3D = 'displacement' | 'moment' | 'reactions';

interface Frame3DViewportProps {
  scene: Frame3DScene;
  comboId: string;
  comboResult: Combo3DResult;
  viewMode: ViewMode3D;
  scaleFactor: number;
}

function interpolateEngColor(t: number): string {
  const clamped = Math.max(0, Math.min(1, t));
  const stops: [number, [number, number, number]][] = [
    [0.0, [37, 99, 235]],
    [0.25, [6, 182, 212]],
    [0.5, [34, 197, 94]],
    [0.75, [234, 179, 8]],
    [1.0, [220, 38, 38]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (clamped >= t0 && clamped <= t1) {
      const f = (clamped - t0) / (t1 - t0);
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * f);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * f);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * f);
      return `rgb(${r},${g},${b})`;
    }
  }
  return 'rgb(220,38,38)';
}

export function Frame3DViewport({
  scene,
  comboId,
  comboResult,
  viewMode,
  scaleFactor,
}: Frame3DViewportProps) {
  const [azimDeg, setAzimDeg] = useState(-38);
  const [elevDeg, setElevDeg] = useState(22);
  const [hoveredMember, setHoveredMember] = useState<{
    member: Member3D;
    dispMm: number;
    x: number;
    y: number;
  } | null>(null);

  const dragRef = useRef<{ active: boolean; x: number; y: number; az: number; el: number }>({
    active: false,
    x: 0,
    y: 0,
    az: -38,
    el: 22,
  });

  const handlePointerDown = (e: PointerEvent<SVGSVGElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = { active: true, x: e.clientX, y: e.clientY, az: azimDeg, el: elevDeg };
  };

  const handlePointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (!dragRef.current.active) return;
    const dx = e.clientX - dragRef.current.x;
    const dy = e.clientY - dragRef.current.y;
    setAzimDeg(dragRef.current.az + dx * 0.45);
    setElevDeg(Math.max(-10, Math.min(75, dragRef.current.el + dy * 0.35)));
  };

  const handlePointerUp = () => {
    dragRef.current.active = false;
  };

  const projected = useMemo(() => {
    const W = 920;
    const H = 460;
    const cx = scene.bounds.maxX / 2;
    const cy = scene.bounds.maxY / 2;
    const cz = scene.bounds.maxZ / 2;
    const spanDiag = Math.hypot(scene.bounds.maxX, scene.bounds.maxY, scene.bounds.maxZ) || 10;
    const pxPerM = (Math.min(W, H) * 0.78) / spanDiag;

    const az = (azimDeg * Math.PI) / 180;
    const el = (elevDeg * Math.PI) / 180;
    const cosAz = Math.cos(az);
    const sinAz = Math.sin(az);
    const cosEl = Math.cos(el);
    const sinEl = Math.sin(el);

    const projectPt = (x: number, y: number, z: number) => {
      const rx = x - cx;
      const ry = y - cy;
      const rz = z - cz;
      // Rotate around vertical Y axis (azim), then pitch by elev
      const x1 = rx * cosAz - rz * sinAz;
      const z1 = rx * sinAz + rz * cosAz;
      const y2 = ry * cosEl - z1 * sinEl;
      const depth = ry * sinEl + z1 * cosEl;
      return {
        sx: W / 2 + x1 * pxPerM,
        sy: H / 2 - y2 * pxPerM + 14,
        depth,
      };
    };

    const maxDispMm = Math.max(
      0.1,
      ...Object.values(scene.nodes).map(
        (n) => Math.hypot(n.dx, n.dy, n.dz) * 1000,
      ),
    );
    const maxMom = Math.max(0.1, ...scene.members.map((m) => Math.abs(m.momentKnm)));
    const maxRxn = Math.max(
      1.0,
      ...Object.values(scene.nodes)
        .filter((n) => n.isSupport)
        .map((n) => Math.hypot(n.rxnFx, n.rxnFy, n.rxnFz)),
    );

    const origLines = scene.members
      .filter((m) => !m.category.startsWith('brace_') && m.category !== 'truss_web')
      .map((m) => {
        const ni = scene.nodes[m.i];
        const nj = scene.nodes[m.j];
        const p0 = projectPt(ni.x, ni.y, ni.z);
        const p1 = projectPt(nj.x, nj.y, nj.z);
        return { id: m.id, p0, p1 };
      });

    const defLines = scene.members
      .map((m) => {
        const ni = scene.nodes[m.i];
        const nj = scene.nodes[m.j];
        const p0 = projectPt(
          ni.x + ni.dx * scaleFactor,
          ni.y + ni.dy * scaleFactor,
          ni.z + ni.dz * scaleFactor,
        );
        const p1 = projectPt(
          nj.x + nj.dx * scaleFactor,
          nj.y + nj.dy * scaleFactor,
          nj.z + nj.dz * scaleFactor,
        );
        const d0 = Math.hypot(ni.dx, ni.dy, ni.dz) * 1000;
        const d1 = Math.hypot(nj.dx, nj.dy, nj.dz) * 1000;
        const dispMm = 0.5 * (d0 + d1);

        let stroke = '#0f172a';
        let width = 1.6;
        if (m.category === 'column') width = 3.0;
        else if (m.category === 'rafter') width = 2.3;
        else if (m.category === 'truss_chord') width = 1.9;
        else if (m.category === 'tie_beam' || m.category === 'purlin' || m.category === 'side_girt') width = 1.45;
        else width = 1.25;

        if (viewMode === 'displacement') {
          stroke = interpolateEngColor(dispMm / maxDispMm);
        } else if (viewMode === 'moment') {
          stroke = interpolateEngColor(Math.abs(m.momentKnm) / maxMom);
        } else {
          if (m.category === 'column') stroke = '#0f172a';
          else if (m.category === 'rafter') stroke = '#2563eb';
          else if (m.category === 'truss_chord') stroke = '#0d9488';
          else if (m.category === 'truss_web') stroke = '#06b6d4';
          else if (m.category === 'tie_beam') stroke = '#475569';
          else if (m.category === 'purlin') stroke = '#64748b';
          else if (m.category === 'side_girt') stroke = '#65a30d';
          else if (m.category.startsWith('brace_')) stroke = m.axialKn >= 0 ? '#16a34a' : '#ea580c';
        }

        return {
          member: m,
          p0,
          p1,
          dispMm,
          stroke,
          width,
          depth: 0.5 * (p0.depth + p1.depth),
        };
      })
      .sort((a, b) => a.depth - b.depth);

    const supportArrows = Object.values(scene.nodes)
      .filter((n) => n.isSupport)
      .map((n) => {
        const base = projectPt(n.x, n.y, n.z);
        const arrowLenM = (Math.abs(n.rxnFy) / maxRxn) * (scene.bounds.maxY * 0.34);
        const tip = projectPt(n.x, n.y - (n.rxnFy >= 0 ? arrowLenM : -arrowLenM), n.z);
        const hLenX = (n.rxnFx / maxRxn) * (scene.bounds.maxY * 0.25);
        const hLenZ = (n.rxnFz / maxRxn) * (scene.bounds.maxY * 0.25);
        const hTip = projectPt(n.x + hLenX, n.y, n.z + hLenZ);
        return { node: n, base, tip, hTip, isUplift: n.rxnFy < -0.05 };
      });

    return { W, H, origLines, defLines, supportArrows, maxDispMm, maxMom };
  }, [scene, azimDeg, elevDeg, scaleFactor, viewMode]);

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="font-medium text-slate-800">
          3D 입체 프레임 ({comboId}) ·{' '}
          <span className="font-mono text-slate-600">
            Mmax {comboResult.mMaxKnm.toFixed(2)} kN·m · Ry {comboResult.ryMaxKn.toFixed(2)} kN · δx{' '}
            {comboResult.eaveDxMm.toFixed(2)} mm · δz {comboResult.eaveDzMm.toFixed(2)} mm
          </span>
        </div>
        <div className="flex items-center gap-3 text-slate-500">
          <span>드래그하여 3D 회전</span>
          <button
            type="button"
            onClick={() => {
              setAzimDeg(-38);
              setElevDeg(22);
            }}
            className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-slate-700 bg-white border border-slate-300 rounded hover:bg-slate-100 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            시점 초기화
          </button>
        </div>
      </div>

      <div className="relative bg-slate-50/40 select-none">
        <svg
          viewBox={`0 0 ${projected.W} ${projected.H}`}
          className="w-full h-[380px] sm:h-[430px] cursor-grab active:cursor-grabbing"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => {
            handlePointerUp();
            setHoveredMember(null);
          }}
        >
          {/* Undeflected reference frame */}
          <g stroke="#94a3b8" strokeWidth={0.9} strokeDasharray="4 3" opacity={0.45}>
            {projected.origLines.map((ln) => (
              <line key={ln.id} x1={ln.p0.sx} y1={ln.p0.sy} x2={ln.p1.sx} y2={ln.p1.sy} />
            ))}
          </g>

          {/* Deformed / colored 3D members */}
          <g strokeLinecap="round">
            {projected.defLines.map((ln) => (
              <line
                key={ln.member.id}
                x1={ln.p0.sx}
                y1={ln.p0.sy}
                x2={ln.p1.sx}
                y2={ln.p1.sy}
                stroke={ln.stroke}
                strokeWidth={hoveredMember?.member.id === ln.member.id ? ln.width + 1.8 : ln.width}
                opacity={0.94}
                onMouseEnter={() =>
                  setHoveredMember({
                    member: ln.member,
                    dispMm: ln.dispMm,
                    x: (ln.p0.sx + ln.p1.sx) / 2,
                    y: (ln.p0.sy + ln.p1.sy) / 2,
                  })
                }
              />
            ))}
          </g>

          {/* Support markers & optional reaction vectors */}
          <g>
            {projected.supportArrows.map((s) => (
              <g key={s.node.id}>
                <polygon
                  points={`${s.base.sx},${s.base.sy - 4} ${s.base.sx - 4},${s.base.sy + 4} ${s.base.sx + 4},${s.base.sy + 4}`}
                  fill={s.isUplift ? '#dc2626' : '#0f172a'}
                />
                {viewMode === 'reactions' && (
                  <>
                    <line
                      x1={s.tip.sx}
                      y1={s.tip.sy}
                      x2={s.base.sx}
                      y2={s.base.sy}
                      stroke={s.isUplift ? '#dc2626' : '#0284c7'}
                      strokeWidth={2.2}
                    />
                    <line
                      x1={s.base.sx}
                      y1={s.base.sy}
                      x2={s.hTip.sx}
                      y2={s.hTip.sy}
                      stroke="#7c3aed"
                      strokeWidth={1.6}
                    />
                  </>
                )}
              </g>
            ))}
          </g>
        </svg>

        {/* Colorbar / Legend Overlay */}
        <div className="px-4 py-2 bg-white/95 border-t border-slate-200 flex flex-wrap items-center justify-between gap-3 text-[11px] text-slate-600">
          {viewMode === 'reactions' ? (
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-slate-900 inline-block" />주 기둥</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-blue-600 inline-block" />래프터</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-teal-600 inline-block" />트러스 현재/사재</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-slate-500 inline-block" />연결보·중도리</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-lime-600 inline-block" />측벽 가로바</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-green-600 inline-block" />X-가새(+)</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-orange-600 inline-block" />X-가새(-)</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-sky-600 inline-block" />압축 Ry(+)</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-3 h-0.5 bg-red-600 inline-block" />양압 Ry(-)</span>
            </div>
          ) : (
            <div className="flex items-center gap-2.5">
              <span className="font-medium text-slate-700">
                {viewMode === 'displacement' ? '변위 |δ| (mm)' : '휨모멘트 |M| (kN·m)'}
              </span>
              <span className="font-mono">0.00</span>
              <div
                className="w-36 h-2.5 rounded-sm border border-slate-200"
                style={{
                  background:
                    'linear-gradient(90deg, #2563eb 0%, #06b6d4 25%, #22c55e 50%, #eab308 75%, #dc2626 100%)',
                }}
              />
              <span className="font-mono">
                {viewMode === 'displacement'
                  ? projected.maxDispMm.toFixed(2)
                  : projected.maxMom.toFixed(2)}
              </span>
            </div>
          )}

          {hoveredMember && (
            <div className="font-mono text-slate-800">
              <b>{hoveredMember.member.id}</b> ({MEMBER_CATEGORY_KR[hoveredMember.member.category]}) · δ{' '}
              {hoveredMember.dispMm.toFixed(2)} mm · N {hoveredMember.member.axialKn >= 0 ? '+' : ''}
              {hoveredMember.member.axialKn.toFixed(1)} kN · |M| {hoveredMember.member.momentKnm.toFixed(1)} kN·m
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
