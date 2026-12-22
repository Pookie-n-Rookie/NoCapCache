"use client";
import { useMemo, useState } from "react";
import { Note, Reveal, Seg, Slider, Tex } from "./ui";

function F({ title, children, tex, widget }: { title: string; children: React.ReactNode; tex: string; widget?: React.ReactNode }) {
  return (
    <Reveal>
      <div className="card flex h-full flex-col p-6">
        <h3 className="text-lg font-semibold tracking-tight">{title}</h3>
        <div className="my-2 rounded-xl bg-card2 px-4 py-1"><Tex display>{tex}</Tex></div>
        <p className="text-[14px] leading-relaxed text-muted">{children}</p>
        {widget && <div className="mt-4">{widget}</div>}
      </div>
    </Reveal>
  );
}

// int8 quantisation demo: 16 numbers, one scale per group. One large value stretches the scale and coarsens the rest.
function Quantiser() {
  const [outlier, setOutlier] = useState(1);
  const [groups, setGroups] = useState<1 | 2>(1);
  const base = useMemo(() => Array.from({ length: 16 }, (_, i) => { const x = Math.sin(i * 12.9898 + 1) * 43758.5453; return ((x - Math.floor(x)) * 2 - 1) * 0.6; }), []);
  const xs = base.map((v, i) => (i === 3 ? v * outlier : v));
  const gs = 16 / groups;
  const out = xs.map((x, i) => {
    const g = Math.floor(i / gs), m = Math.max(...xs.slice(g * gs, (g + 1) * gs).map(Math.abs)), scale = m / 127;
    const q = Math.max(-127, Math.min(127, Math.round(x / scale)));
    return { x, q, d: q * scale, scale };
  });
  const err = Math.max(...out.map((o) => Math.abs(o.x - o.d)));
  const half = Math.max(...out.map((o) => o.scale / 2));
  const mx = Math.max(...xs.map(Math.abs));
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-3"><Seg value={groups} onChange={setGroups} options={[{ v: 1, label: "One scale" }, { v: 2, label: "One per head" }]} /></div>
      <svg viewBox="0 0 320 90" className="w-full">
        <line x1="0" x2="320" y1="45" y2="45" className="axis-line" />
        {out.map((o, i) => (
          <g key={i}>
            <rect x={i * 20 + 3} y={o.x >= 0 ? 45 - (o.x / mx) * 40 : 45} width="6" height={Math.abs(o.x / mx) * 40} fill="var(--s1)" rx="1.5" />
            <rect x={i * 20 + 10} y={o.d >= 0 ? 45 - (o.d / mx) * 40 : 45} width="6" height={Math.abs(o.d / mx) * 40} fill="var(--s2)" rx="1.5" />
          </g>
        ))}
      </svg>
      <div className="mb-2 flex gap-4 text-xs text-muted"><span><i className="mr-1 inline-block h-2 w-2 rounded-sm bg-s1" />original</span><span><i className="mr-1 inline-block h-2 w-2 rounded-sm bg-s2" />after int8</span></div>
      <Slider label="Make one number an outlier (×)" value={outlier} min={1} max={12} step={0.5} onChange={setOutlier} show={`${outlier}×`} />
      <div className="mt-2 grid grid-cols-2 gap-2 text-[13px]">
        <div className="rounded-lg bg-card2 p-2">largest error <span className="float-right font-mono">{err.toExponential(1)}</span></div>
        <div className="rounded-lg bg-card2 p-2">bound: half a step <span className="float-right font-mono">{half.toExponential(1)}</span></div>
      </div>
      <p className="mt-2 text-[12px] text-muted">The error never exceeds half a step. A big outlier makes the step larger for everything sharing its scale, which is why one scale per head is gentler than one per trade.</p>
    </div>
  );
}

function AlibiPlot() {
  const slopes = [0.25, 0.0625, 0.015625, 0.00390625];
  const W = 320, H = 130, D = 128;
  const cols = ["var(--s1)", "var(--s3)", "var(--s4)", "var(--s2)"];
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {[0, 0.5, 1].map((f) => <line key={f} x1="30" x2={W - 6} y1={10 + f * 90} y2={10 + f * 90} className="grid-line" />)}
        <text x="26" y="14" textAnchor="end" style={{ fontSize: 10 }}>0</text><text x="26" y="104" textAnchor="end" style={{ fontSize: 10 }}>−32</text>
        {slopes.map((m, k) => <polyline key={k} fill="none" stroke={cols[k]} strokeWidth="2" points={Array.from({ length: 33 }, (_, i) => { const d = (i / 32) * D; return `${30 + (d / D) * (W - 36)},${10 + (Math.min(m * d, 32) / 32) * 90}`; }).join(" ")} />)}
        <text x="30" y={H - 4} style={{ fontSize: 10 }}>0</text><text x={W - 6} y={H - 4} textAnchor="end" style={{ fontSize: 10 }}>128 trades back</text>
      </svg>
      <div className="flex flex-wrap gap-3 text-xs text-muted">{slopes.map((m, k) => <span key={k}><i className="mr-1 inline-block h-[3px] w-3 align-middle" style={{ background: cols[k] }} />head {k + 1}: {m}</span>)}</div>
    </div>
  );
}

function Gelu() {
  const pts = Array.from({ length: 61 }, (_, i) => { const x = -3 + i * 0.1; return [x, 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))] as const; });
  const X = (x: number) => 10 + ((x + 3) / 6) * 300, Y = (y: number) => 100 - ((y + 0.5) / 3.5) * 90;
  return (
    <svg viewBox="0 0 320 110" className="w-full">
      <line x1="10" x2="310" y1={Y(0)} y2={Y(0)} className="axis-line" /><line x1={X(0)} x2={X(0)} y1="6" y2="104" className="axis-line" />
      <polyline fill="none" stroke="var(--s5)" strokeWidth="2.4" points={pts.map(([x, y]) => `${X(x)},${Y(y)}`).join(" ")} />
      <polyline fill="none" stroke="var(--muted)" strokeWidth="1.4" strokeDasharray="4 4" points={pts.map(([x]) => `${X(x)},${Y(Math.max(0, x))}`).join(" ")} />
      <text x="14" y="16" style={{ fontSize: 10 }}>GELU (solid), ReLU (dashed)</text>
    </svg>
  );
}

export function Formulas() {
  return (
    <>
      <div className="grid gap-5 md:grid-cols-2">
        <F title="Attention with a distance penalty" tex={"\\mathrm{Attn}_i = \\sum_{j=i-127}^{i} \\mathrm{softmax}_j\\!\\Big(\\tfrac{q_i\\cdot k_j}{\\sqrt{d_h}} - m_h\\,(i-j)\\Big)\\, v_j"} widget={<AlibiPlot />}>
          Each trade asks a question (the query) and compares it with the notes (keys) of the last 128 trades. The comparison score is cut by how long ago the trade was, with a different strength for each head, then turned into weights that add to 1 and used to mix the stored values.
        </F>
        <F title="Normalise, then add" tex={"\\begin{gathered}\\mathrm{LN}(x) = \\gamma \\odot \\frac{x-\\mu}{\\sqrt{\\sigma^2+\\varepsilon}} + \\beta \\\\ \\mathrm{GELU}(x)=\\tfrac12 x\\Big(1+\\tanh\\big(\\sqrt{2/\\pi}\\,(x+0.044715\\,x^3)\\big)\\Big)\\end{gathered}"} widget={<Gelu />}>
          Layer norm rescales the 32 numbers of a trade to a steady size before each step, and GELU is the smooth bend inside the small feed-forward network. The C++ engine uses a vectorised approximation of exp and GELU, tested against the exact functions to better than one part in ten million.
        </F>
        <F title="int8 cache: one byte per number" tex={"\\begin{gathered}s=\\frac{\\max_i |x_i|}{127},\\qquad q_i=\\mathrm{round}\\!\\big(x_i/s\\big) \\\\ \\hat x_i = s\\,q_i,\\qquad |x_i-\\hat x_i|\\le \\tfrac{s}{2}\\end{gathered}"} widget={<Quantiser />}>
          Keys and values are stored as small whole numbers between −127 and 127 plus one scale per group, instead of 4-byte decimals. The cache shrinks about 2.7 to 3.6 times and the answers barely move.
        </F>
        <F title="How big is the cache?" tex={"\\text{bytes}= L\\cdot 2\\cdot S\\cdot w\\cdot b\\;+\\;\\underbrace{L\\cdot 2\\cdot S\\cdot g\\cdot 4}_{\\text{int8 scales}}"}>
          L is the number of layers (2), 2 is keys plus values, S the slots (the window rounded up to a multiple of 8), w the width of one key or value (32, or less when heads share), b bytes per number (4 for fp32, 1 for int8) and g the number of scale groups. For the ordinary model: 2 · 2 · 128 · 32 · 4 = 65,536 bytes. Try it in the memory explorer below.
        </F>
        <F title="Shared keys and values (GQA)" tex={"\\text{head } h \\text{ reads key/value set } \\left\\lfloor \\frac{h}{H/G} \\right\\rfloor,\\qquad w = G\\cdot d_h"}>
          With H = 4 query heads and G = 2 key/value sets, heads 0 and 1 share set 0 and heads 2 and 3 share set 1. Each head still asks its own question and has its own distance penalty, but the cache only stores G sets of notes. The model is retrained for this. Measured: no visible quality loss at this size, one training run each.
        </F>
        <F title="How quality is scored" tex={"\\begin{gathered}R^2 = 1-\\frac{\\sum (y-\\hat y)^2}{\\sum (y-\\bar y)^2} \\\\ \\text{95\\% interval: resample chunks, recompute } R^2_a-R^2_b\\end{gathered}"}>
          R² is 1 for perfect predictions and 0 for always guessing the average. Scores come from a held-out test day, positions 127 and later of 256-trade chunks. Differences between two methods use a paired bootstrap over chunks, so the 95% interval says whether a difference is bigger than the sampling noise.
        </F>
      </div>
      <Note>The widgets are small teaching models of the real formulas with made-up inputs. The formulas themselves are the ones the engine and the Python model implement.</Note>
    </>
  );
}
