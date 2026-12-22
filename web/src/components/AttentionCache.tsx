"use client";
import { motion } from "framer-motion";
import { useState } from "react";
import { useTicker } from "@/lib/hooks";
import { Btn, Note, Seg, Slider, Tex } from "./ui";

const N = 40; // trades drawn

export function AttentionCache() {
  const [pos, setPos] = useState(24);
  const [W, setW] = useState(12);
  const [mode, setMode] = useState<"cache" | "none">("cache");
  const [head, setHead] = useState(0);
  const [play, setPlay] = useState(false);
  useTicker(play, 500, () => setPos((p) => (p >= N - 1 ? 8 : p + 1)));
  const slope = Math.pow(2, (-8 * (head + 1)) / 4); // ALiBi slope of this head
  const lo = Math.max(0, pos - W + 1);
  // illustrative attention: a pseudo-random content score minus the ALiBi distance penalty, then softmax over the window
  const raw = Array.from({ length: N }, (_, j) => { const x = Math.sin(j * 12.9898 + head * 3.1) * 43758.5453; return (x - Math.floor(x)) * 3 - slope * (pos - j); });
  const ex = raw.map((r, j) => (j >= lo && j <= pos ? Math.exp(r) : 0));
  const sum = ex.reduce((a, b) => a + b, 0);
  const att = ex.map((e) => e / sum);
  const maxA = Math.max(...att);
  const cap = Math.ceil(W / 8) * 8; // slots, a multiple of 8
  const computed = mode === "cache" ? 1 : Math.min(W, pos + 1);
  return (
    <div className="card p-5 sm:p-8">
      <div className="flex flex-wrap items-center gap-4">
        <Seg value={mode} onChange={setMode} options={[{ v: "cache", label: "With KV cache" }, { v: "none", label: "Recompute everything" }]} />
        <Seg value={head} onChange={setHead} options={[0, 1, 2, 3].map((h) => ({ v: h, label: `Head ${h + 1}` }))} />
        <Btn onClick={() => setPlay(!play)} on={play}>{play ? "Pause" : "Play the stream"}</Btn>
      </div>
      <div className="mt-6 overflow-x-auto pb-2">
        <div className="flex min-w-[640px] items-end gap-[3px]" style={{ height: 150 }}>
          {Array.from({ length: N }, (_, j) => {
            const inWin = j >= lo && j <= pos, future = j > pos, isNow = j === pos;
            return (
              <div key={j} className="relative flex flex-1 flex-col items-center justify-end gap-1">
                {inWin && <motion.div className="w-full rounded-sm" style={{ background: "var(--s3)" }} animate={{ height: 8 + (att[j] / maxA) * 90, opacity: 0.35 + 0.65 * (att[j] / maxA) }} transition={{ type: "spring", stiffness: 200, damping: 22 }} />}
                <motion.div layout className="h-9 w-full rounded-md" animate={{ opacity: future ? 0.12 : inWin ? 1 : 0.28 }}
                  style={{ background: isNow ? "var(--s2)" : inWin ? "var(--s1)" : "var(--muted)", outline: isNow ? "2px solid var(--s2)" : "none", outlineOffset: 2 }} />
                <div className="text-[9px] text-muted">{j % 5 === 0 ? j : ""}</div>
              </div>
            );
          })}
        </div>
      </div>
      <div className="mt-1 flex flex-wrap gap-x-6 gap-y-1 text-xs text-muted">
        <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm bg-s2" />the new trade</span><span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm bg-s1" />kept in the window</span>
        <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm bg-s3" />how much this head listens (illustrative)</span>
      </div>
      <div className="mt-6 grid gap-6 md:grid-cols-3">
        <Slider label="Position of the new trade" value={pos} min={0} max={N - 1} onChange={setPos} />
        <Slider label="Window (the real model uses 128)" value={W} min={4} max={32} step={1} onChange={setW} />
        <div className="rounded-2xl bg-card2 p-4">
          <div className="text-xs uppercase tracking-widest text-muted">keys and values computed this step</div>
          <div className="mt-1 text-4xl font-bold tracking-tight" style={{ color: mode === "cache" ? "var(--s3)" : "var(--s2)" }}>{computed} <span className="text-base font-medium text-muted">per layer</span></div>
          <div className="mt-1 text-xs text-muted">{mode === "cache" ? "Only the new trade. The rest were stored when they arrived." : "Every trade still in the window is projected again."}</div>
        </div>
      </div>
      <div className="mt-6 grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl bg-card2 p-4">
          <div className="mb-1 text-sm font-semibold">Where the cache lives: a ring of slots</div>
          <p className="text-[13px] leading-relaxed text-muted">The window of {W} trades is stored in {cap} slots (a multiple of 8). Trade <span className="font-mono text-fg">p</span> goes to slot <span className="font-mono text-fg">p mod {cap}</span>, so the newest trade overwrites the oldest. This trade, number {pos}, goes to slot <span className="font-mono text-fg">{pos % cap}</span>.</p>
          <div className="mt-3 flex flex-wrap gap-1">{Array.from({ length: cap }, (_, s) => <div key={s} className="h-5 w-5 rounded-[5px] text-center text-[9px] leading-5" style={{ background: s === pos % cap ? "var(--s2)" : "var(--card)", border: "1px solid var(--line)", color: s === pos % cap ? "#fff" : "var(--muted)" }}>{s}</div>)}</div>
        </div>
        <div className="rounded-2xl bg-card2 p-4">
          <div className="mb-1 text-sm font-semibold">The distance penalty (ALiBi), head {head + 1}</div>
          <Tex display>{`\\text{score}_{ij} = \\frac{q_i\\cdot k_j}{\\sqrt{8}} - m_h\\,(i-j),\\qquad m_h = 2^{-8h/4} = ${slope.toPrecision(3)}`}</Tex>
          <p className="text-[13px] leading-relaxed text-muted">Head 1 forgets quickly with distance, head 4 barely at all. No position table is needed, so the window can slide.</p>
        </div>
      </div>
      <Note>The bars of attention are illustrative (a made-up content score plus the real distance penalty), not outputs of the trained model. What is exact: the cached answers are bit-for-bit identical to recomputing the whole window, which the tests check, and the speed-up comes from not repeating the key and value work.</Note>
    </div>
  );
}
