import type { ComboSolution } from '../lib/dsmSolver';

export type DiagramKind = 'bmd' | 'sfd' | 'reaction' | 'displacement';

interface DiagramCardProps {
  title: string;
  subtitle: string;
  kind: DiagramKind;
  solution: ComboSolution;
}

export function DiagramCard({ title, subtitle, kind, solution }: DiagramCardProps) {
  const width = 560;
  const height = 260;
  const padX = 52;
  const padTop = 36;
  const padBottom = 46;

  // Compute bounding box of undeformed nodes
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  solution.elements.forEach((el) => {
    minX = Math.min(minX, el.x1, el.x2);
    maxX = Math.max(maxX, el.x1, el.x2);
    minY = Math.min(minY, el.y1, el.y2);
    maxY = Math.max(maxY, el.y1, el.y2);
  });

  const spanX = Math.max(maxX - minX, 1);
  const spanY = Math.max(maxY - minY, 1);

  const availW = width - padX * 2;
  const availH = height - padTop - padBottom;
  const scale = Math.min(availW / spanX, availH / spanY) * 0.86;

  const contentW = spanX * scale;
  const contentH = spanY * scale;
  const offsetX = padX + (availW - contentW) / 2;
  const offsetY = padTop + (availH - contentH) / 2;

  const toSvgX = (x: number) => offsetX + (x - minX) * scale;
  const toSvgY = (y: number) => offsetY + contentH - (y - minY) * scale;

  const maxForceOffsetPx = 30;
  const maxDispPx = 26;

  const maxAbsM = Math.max(solution.maxM, 1e-6);
  const maxAbsV = Math.max(solution.maxV, 1e-6);
  const maxAbsDispM = Math.max(solution.maxDispMm / 1000, 1e-9);

  // Find peak point for BMD or SFD annotation
  let peakLabel: { sx: number; sy: number; text: string } | null = null;
  if (kind === 'bmd' || kind === 'sfd') {
    let bestVal = 0;
    let bestPt = { sx: 0, sy: 0 };
    solution.elements.forEach((el) => {
      const nx = -el.s;
      const ny = el.c;
      el.samples.forEach((pt) => {
        const val = kind === 'bmd' ? pt.M : pt.V;
        if (Math.abs(val) > Math.abs(bestVal)) {
          bestVal = val;
          const norm = Math.abs(val) / (kind === 'bmd' ? maxAbsM : maxAbsV);
          const sign = val >= 0 ? 1 : -1;
          const pxOff = norm * maxForceOffsetPx * sign;
          bestPt = {
            sx: toSvgX(pt.x) + nx * pxOff,
            sy: toSvgY(pt.y) - ny * pxOff,
          };
        }
      });
    });
    peakLabel = {
      sx: bestPt.sx,
      sy: bestPt.sy,
      text:
        kind === 'bmd'
          ? `Mmax ${Math.abs(bestVal).toFixed(2)} kN·m`
          : `Vmax ${Math.abs(bestVal).toFixed(2)} kN`,
    };
  }

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col gap-3">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <span className="text-xs font-mono tabular-nums text-slate-500">{subtitle}</span>
      </div>

      <div className="w-full overflow-hidden rounded border border-slate-100 bg-slate-50/70">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto block"
          role="img"
          aria-label={title}
        >
          {/* Baseline ground reference */}
          <line
            x1={padX - 18}
            y1={toSvgY(minY)}
            x2={width - padX + 18}
            y2={toSvgY(minY)}
            stroke="#CBD5E1"
            strokeWidth={1}
            strokeDasharray="4 4"
          />

          {/* BMD / SFD shaded polygons */}
          {(kind === 'bmd' || kind === 'sfd') &&
            solution.elements.map((el) => {
              const nx = -el.s;
              const ny = el.c;
              const denom = kind === 'bmd' ? maxAbsM : maxAbsV;
              const basePts = el.samples.map((pt) => `${toSvgX(pt.x).toFixed(1)},${toSvgY(pt.y).toFixed(1)}`);
              const curvePts = [...el.samples]
                .reverse()
                .map((pt) => {
                  const val = kind === 'bmd' ? pt.M : pt.V;
                  const off = (val / denom) * maxForceOffsetPx;
                  const sx = toSvgX(pt.x) + nx * off;
                  const sy = toSvgY(pt.y) - ny * off;
                  return `${sx.toFixed(1)},${sy.toFixed(1)}`;
                });
              const polyPoints = [...basePts, ...curvePts].join(' ');
              const fill = kind === 'bmd' ? 'rgba(37, 99, 235, 0.18)' : 'rgba(14, 116, 144, 0.18)';
              const stroke = kind === 'bmd' ? '#2563EB' : '#0E7490';
              return (
                <polygon
                  key={`poly-${el.index}`}
                  points={polyPoints}
                  fill={fill}
                  stroke={stroke}
                  strokeWidth={1.4}
                  strokeLinejoin="round"
                />
              );
            })}

          {/* Undeformed frame */}
          {solution.elements.map((el) => (
            <line
              key={`frame-${el.index}`}
              x1={toSvgX(el.x1)}
              y1={toSvgY(el.y1)}
              x2={toSvgX(el.x2)}
              y2={toSvgY(el.y2)}
              stroke={kind === 'displacement' ? '#94A3B8' : '#1E293B'}
              strokeWidth={kind === 'displacement' ? 1.2 : 2}
              strokeDasharray={kind === 'displacement' ? '4 3' : undefined}
              strokeLinecap="round"
            />
          ))}

          {/* Deformed shape */}
          {kind === 'displacement' &&
            solution.elements.map((el) => {
              const pts = el.samples
                .map((pt) => {
                  const sx = toSvgX(pt.x) + (pt.dx / maxAbsDispM) * maxDispPx;
                  const sy = toSvgY(pt.y) - (pt.dy / maxAbsDispM) * maxDispPx;
                  return `${sx.toFixed(1)},${sy.toFixed(1)}`;
                })
                .join(' ');
              return (
                <polyline
                  key={`disp-${el.index}`}
                  points={pts}
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth={2.2}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              );
            })}

          {/* Support symbols */}
          {solution.reactions.map((sup) => {
            const sx = toSvgX(sup.x);
            const sy = toSvgY(sup.y);
            return (
              <g key={`sup-${sup.nodeId}`}>
                {sup.fixed ? (
                  <rect
                    x={sx - 7}
                    y={sy}
                    width={14}
                    height={6}
                    fill="#334155"
                    rx={1}
                  />
                ) : (
                  <polygon
                    points={`${sx},${sy} ${sx - 6},${sy + 9} ${sx + 6},${sy + 9}`}
                    fill="none"
                    stroke="#334155"
                    strokeWidth={1.6}
                  />
                )}
              </g>
            );
          })}

          {/* Reaction force vectors & labels */}
          {kind === 'reaction' &&
            solution.reactions.map((sup) => {
              const sx = toSvgX(sup.x);
              const sy = toSvgY(sup.y);
              const ryUp = sup.ry >= 0;
              const rxRight = sup.rx >= 0;
              return (
                <g key={`rxn-${sup.nodeId}`}>
                  {/* Vertical Ry vector */}
                  <line
                    x1={sx}
                    y1={sy + 28}
                    x2={sx}
                    y2={sy + 9}
                    stroke="#2563EB"
                    strokeWidth={1.8}
                  />
                  <polygon
                    points={
                      ryUp
                        ? `${sx},${sy + 7} ${sx - 3.5},${sy + 14} ${sx + 3.5},${sy + 14}`
                        : `${sx},${sy + 30} ${sx - 3.5},${sy + 23} ${sx + 3.5},${sy + 23}`
                    }
                    fill="#2563EB"
                  />
                  <text
                    x={sx}
                    y={sy + 40}
                    textAnchor="middle"
                    className="font-mono fill-slate-700"
                    fontSize={9.5}
                  >
                    Ry {sup.ry.toFixed(1)}
                  </text>
                  {Math.abs(sup.rx) > 0.05 && (
                    <text
                      x={sx + (rxRight ? 16 : -16)}
                      y={sy - 6}
                      textAnchor="middle"
                      className="font-mono fill-amber-700"
                      fontSize={9}
                    >
                      Rx {sup.rx.toFixed(1)}
                    </text>
                  )}
                </g>
              );
            })}

          {/* Peak callout for BMD / SFD */}
          {peakLabel && (
            <g>
              <circle cx={peakLabel.sx} cy={peakLabel.sy} r={3.2} fill="#0F172A" />
              <text
                x={Math.min(Math.max(peakLabel.sx, 72), width - 72)}
                y={Math.max(peakLabel.sy - 8, 16)}
                textAnchor="middle"
                className="font-mono fill-slate-900 font-semibold"
                fontSize={10}
              >
                {peakLabel.text}
              </text>
            </g>
          )}

          {/* Peak displacement callout */}
          {kind === 'displacement' && (
            <text
              x={width - 14}
              y={18}
              textAnchor="end"
              className="font-mono fill-blue-700 font-semibold"
              fontSize={10.5}
            >
              δmax {solution.maxDispMm.toFixed(2)} mm
            </text>
          )}
        </svg>
      </div>
    </div>
  );
}
