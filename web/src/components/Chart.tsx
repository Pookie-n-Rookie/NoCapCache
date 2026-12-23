"use client";
import { ReactNode, useState } from "react";
import { useWidth } from "@/lib/hooks";
import { Tip } from "./ui";

export type Series = { name: string; color: string; pts: [number, number][]; dashed?: boolean };
type Props = {
  series: Series[]; height?: number; logX?: boolean; logY?: boolean; xticks?: number[]; fmtX: (v: number) => string; fmtY: (v: number) => string;
  xlabel?: string; tipTitle?: (x: number) => string; marks?: { x: number; label: string }[]; legend?: boolean; yMin?: number; yMax?: number;
};

// Responsive SVG line chart: real pixel width, hover crosshair with every series at the nearest x, direct labels at line ends.
export function LineChart({ series, height = 300, logX, logY, xticks, fmtX, fmtY, xlabel, tipTitle, marks, legend = true, yMin, yMax }: Props) {
  const [ref, w0] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<{ x: number; mx: number; my: number } | null>(null);
  const W = Math.max(300, w0), H = height, L = 64, R = 18, T = 14, B = 44;
  const all = series.flatMap((s) => s.pts);
  if (!all.length) return <div ref={ref} />;
  const tx = logX ? Math.log10 : (v: number) => v, ty = logY ? (v: number) => Math.log10(Math.max(v, 1)) : (v: number) => v;
  const x0 = Math.min(...all.map((p) => tx(p[0]))); let x1 = Math.max(...all.map((p) => tx(p[0]))); if (x1 === x0) x1 = x0 + 1;
  let y0 = logY ? Math.floor(Math.min(...all.map((p) => ty(p[1])))) : (yMin ?? 0), y1 = Math.max(...all.map((p) => ty(p[1])));
  if (yMax) y1 = yMax;
  else if (logY) y1 = Math.ceil(y1);
  else if (yMin !== undefined) y1 = Math.ceil(y1 * 50) / 50;
  else { const p = Math.pow(10, Math.floor(Math.log10(y1 || 1))), f = (y1 || 1) / p; y1 = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p; }
  if (logY && y1 === y0) y1 = y0 + 1;
  const X = (v: number) => +(L + ((tx(v) - x0) / (x1 - x0)) * (W - L - R)).toFixed(1);
  const Y = (v: number) => +(T + (1 - (ty(v) - y0) / (y1 - y0)) * (H - T - B)).toFixed(1);
  const yt = logY ? Array.from({ length: y1 - y0 + 1 }, (_, i) => Math.pow(10, y0 + i)) : Array.from({ length: 5 }, (_, i) => y0 + ((y1 - y0) * i) / 4);
  const xs = [...new Set(all.map((p) => p[0]))].sort((a, b) => a - b);
  const near = (px: number) => xs.reduce((b, v) => (Math.abs(X(v) - px) < Math.abs(X(b) - px) ? v : b), xs[0]);
  let tip: { x: number; y: number; html: ReactNode } | null = null;
  if (hover) tip = { x: hover.mx, y: hover.my, html: (<><b>{tipTitle ? tipTitle(hover.x) : fmtX(hover.x)}</b>{series.map((s) => { const p = s.pts.find((q) => q[0] === hover.x); return p ? <div key={s.name}><span style={{ color: s.color }}>●</span> {s.name}: <b>{fmtY(p[1])}</b></div> : null; })}</>) };
  return (
    <div ref={ref} className="relative">
      {legend && series.length > 1 && (
        <div className="mb-1 flex flex-wrap gap-x-5 gap-y-1 text-[12.5px] text-muted">
          {series.map((s) => <span key={s.name}><i className="mr-1.5 inline-block h-[3px] w-4 rounded align-middle" style={{ background: s.color }} />{s.name}</span>)}
        </div>
      )}
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} className="block overflow-visible"
        onMouseMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); setHover({ x: near(e.clientX - r.left), mx: e.clientX, my: e.clientY }); }} onMouseLeave={() => setHover(null)}>
        {yt.map((v) => <g key={v}><line className="grid-line" x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} /><text x={L - 9} y={Y(v) + 4} textAnchor="end">{fmtY(v)}</text></g>)}
        {(xticks ?? []).map((v) => <g key={v}><line className="axis-line" x1={X(v)} x2={X(v)} y1={H - B} y2={H - B + 5} /><text x={X(v)} y={H - B + 20} textAnchor="middle">{fmtX(v)}</text></g>)}
        <line className="axis-line" x1={L} x2={W - R} y1={H - B} y2={H - B} />
        {xlabel && <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle">{xlabel}</text>}
        {(marks ?? []).map((m) => <g key={m.label}><line x1={X(m.x)} x2={X(m.x)} y1={T} y2={H - B} stroke="var(--muted)" strokeDasharray="4 4" /><text x={X(m.x) - 7} y={T + 12} textAnchor="end">{m.label}</text></g>)}
        {series.map((s) => (
          <g key={s.name}>
            <polyline fill="none" stroke={s.color} strokeWidth={2.4} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.dashed ? "6 5" : undefined} points={s.pts.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ")} />
            {s.pts.length < 40 && s.pts.map((p, i) => <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={3.6} fill={s.color} stroke="var(--card)" strokeWidth={2} />)}
          </g>
        ))}
        {hover && <line className="axis-line" x1={X(hover.x)} x2={X(hover.x)} y1={T} y2={H - B} />}
      </svg>
      <Tip tip={tip} />
    </div>
  );
}
