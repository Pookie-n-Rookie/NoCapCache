"use client";
import { AnimatePresence, motion } from "framer-motion";
import { useMemo, useRef, useState } from "react";
import { results } from "@/lib/data";
import { LineChart } from "./Chart";
import { Btn, Note, Seg, Slider } from "./ui";

type T = { id: number; size: number };
type Policy = "recent" | "size" | "random";

function mulberry(seed: number) { let a = seed; return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// Toy simulator: which trade does each rule throw away when the cache is full? Sizes are made up.
function Toy() {
  const [K, setK] = useState(8);
  const [policy, setPolicy] = useState<Policy>("recent");
  const rng = useRef(mulberry(7));
  const next = useRef(0);
  const mk = (): T => ({ id: next.current++, size: Math.round(1 + rng.current() ** 3 * 9) });
  const [cache, setCache] = useState<T[]>(() => Array.from({ length: 8 }, mk));
  const [last, setLast] = useState<{ in: T; out?: T } | null>(null);
  const protectedN = Math.max(1, Math.floor(K / 4)); // the newest quarter is protected, as in the study
  const step = () => {
    const t = mk();
    let c = [...cache, t], out: T | undefined;
    if (c.length > K) {
      const cand = c.slice(0, c.length - protectedN); // the newest quarter (which includes the arrival) is protected
      const pool = policy === "recent" ? [cand[0]] : policy === "random" ? [cand[Math.floor(rng.current() * cand.length)]] : [cand.reduce((x, y) => (y.size < x.size ? y : x))];
      out = pool[0];
      c = c.filter((x) => x.id !== out!.id);
    }
    setCache(c.slice(-K));
    setLast({ in: t, out });
  };
  return (
    <div className="card p-6">
      <div className="flex flex-wrap items-center gap-4">
        <Seg value={policy} onChange={setPolicy} options={[{ v: "recent", label: "Keep the latest" }, { v: "size", label: "Keep the biggest" }, { v: "random", label: "Random" }]} />
        <div className="w-56"><Slider label="Cache holds" value={K} min={4} max={16} onChange={(v) => { setK(v); setCache((c) => c.slice(-v)); }} show={`${K} trades`} /></div>
        <Btn onClick={step}>A trade arrives →</Btn>
      </div>
      <div className="mt-6 flex h-28 items-end gap-1.5 overflow-hidden">
        <AnimatePresence initial={false}>
          {cache.map((t, i) => (
            <motion.div key={t.id} layout initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -30, scale: 0.6 }} transition={{ type: "spring", stiffness: 260, damping: 24 }}
              className="flex flex-1 items-end justify-center rounded-md pb-1 text-[10px] text-white" style={{ height: 14 + t.size * 9, background: i >= cache.length - protectedN ? "var(--s5)" : "var(--s1)", maxWidth: 54 }}>{t.size}</motion.div>
          ))}
        </AnimatePresence>
      </div>
      <div className="mt-3 min-h-[1.5em] text-sm text-muted">{last ? <>Trade of size <b className="text-fg">{last.in.size}</b> came in{last.out ? <>; the cache threw away a trade of size <b className="text-s2">{last.out.size}</b> (number {last.out.id}).</> : "."}</> : "Press the button to stream trades."}</div>
      <p className="mt-1 text-xs text-muted">Purple: the newest quarter, never thrown away. Numbers are trade sizes (made up for this sketch).</p>
    </div>
  );
}

const POLICIES: [string, string, string][] = [["recent", "keep the latest", "var(--s1)"], ["random", "random", "var(--muted)"], ["size", "biggest trades", "var(--s4)"], ["move", "biggest price moves", "var(--s2)"], ["h2o", "most attended (H2O)", "var(--s5)"]];

export function Eviction() {
  const [target, setTarget] = useState<"r2_vol" | "r2_gap">("r2_vol");
  const budgets = [16, 32, 48, 64, 96, 128];
  const runs = results.eviction.runs;
  const series = useMemo(() => [
    ...POLICIES.map(([k, name, color]) => ({ name, color, pts: budgets.map((b) => [b, runs[`${k} @ ${b}`][target]] as [number, number]) })),
    { name: "persistence baseline", color: "var(--s3)", dashed: true, pts: budgets.map((b) => [b, runs["persistence baseline"][target]] as [number, number]) },
  ], [runs, target]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="space-y-6">
      <Toy />
      <div className="card p-6">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div><h3 className="text-lg font-semibold tracking-tight">Does being clever help? Measured: no.</h3><p className="text-sm text-muted">Prediction quality against cache size on the held-out day ({results.eviction.chunks.toLocaleString("en-US")} chunks).</p></div>
          <Seg value={target} onChange={setTarget} options={[{ v: "r2_vol", label: "Volatility R²" }, { v: "r2_gap", label: "Gap R²" }]} />
        </div>
        <LineChart series={series} height={340} xticks={budgets} fmtX={(v) => String(v)} fmtY={(v) => v.toFixed(2)} xlabel="trades kept in the cache" tipTitle={(x) => `${x} trades kept`} yMin={target === "r2_vol" ? 0.45 : 0.55} />
        <Note>Every importance rule scored below simply keeping the latest trades at every size. At 64 trades, keeping the latest gives R² {runs["recent @ 64"].r2_vol.toFixed(4)} / {runs["recent @ 64"].r2_gap.toFixed(4)} against {runs["recent @ 128"].r2_vol.toFixed(4)} / {runs["recent @ 128"].r2_gap.toFixed(4)} for the full 128. That makes a smaller window a good deal on its own. The y-axis is cut below (it starts at 0.45 or 0.55), so the gaps look bigger than they are at large sizes; the study's intervals show which differences are real.</Note>
      </div>
    </div>
  );
}
