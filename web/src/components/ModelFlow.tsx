"use client";
import { motion } from "framer-motion";
import { useState } from "react";
import { useTicker } from "@/lib/hooks";
import { Btn, Note, Tex } from "./ui";

type Stage = { id: string; title: string; shape: string; body: string; tex?: string; color: string };

const stages: Stage[] = [
  { id: "trade", title: "A trade arrives", shape: "4 integers", color: "var(--s1)",
    body: "Each trade is turned into four small integers: a price-move bucket (17 values), a size bucket (16), a time-since-last-trade bucket (12) and the side, buy or sell (2). That is all the model ever sees of a trade." },
  { id: "embed", title: "Embed and add", shape: "4 × 32 numbers → 32 numbers", color: "var(--s5)",
    body: "Each integer picks a row from its own table of 32 numbers. The four rows are added together into one vector x of 32 numbers that stands for this trade.", tex: "x = E_{\\text{price}}[p] + E_{\\text{size}}[s] + E_{\\text{gap}}[g] + E_{\\text{side}}[b]" },
  { id: "block1", title: "Block 1: look back, then think", shape: "32 → 32", color: "var(--s3)",
    body: "Normalise x, build a query, key and value for the trade (4 attention heads of 8 numbers each), and let the trade look at the last 128 trades. Nearer trades count more (the ALiBi penalty). The result is added back to x, then a small two-layer network (32 → 64 → 32, GELU) is added on top.",
    tex: "x \\leftarrow x + \\mathrm{Attn}(\\mathrm{LN}(x)),\\qquad x \\leftarrow x + \\mathrm{MLP}(\\mathrm{LN}(x))" },
  { id: "block2", title: "Block 2: the same again", shape: "32 → 32", color: "var(--s3)",
    body: "A second block with its own weights. Together the two blocks keep one set of keys and values per layer for every cached trade, which is what the cache stores." },
  { id: "head", title: "Final norm and read-out", shape: "32 → 2", color: "var(--s4)",
    body: "One last normalisation, then a single linear layer turns the 32 numbers into 2.", tex: "\\hat y = W\\,\\mathrm{LN}(x) + b" },
  { id: "out", title: "Two predictions", shape: "2 numbers", color: "var(--s2)",
    body: "Over the next 20 trades of this instrument: how large the average price move will be (volatility), and how long the average pause between trades will be (gap). Both are predicted on a log scale. The whole model has 18,722 parameters." },
];

const seeded = (stage: number, i: number) => { const x = Math.sin((stage + 1) * 12.9898 + i * 78.233) * 43758.5453; return x - Math.floor(x); };

export function ModelFlow() {
  const [i, setI] = useState(0);
  const [play, setPlay] = useState(true);
  useTicker(play, 2600, () => setI((v) => (v + 1) % stages.length));
  const s = stages[i];
  const bars = i === 0 ? 4 : i === stages.length - 1 ? 2 : 32;
  return (
    <div className="card grid gap-8 p-5 sm:p-8 lg:grid-cols-[320px_1fr]">
      <div className="relative">
        <svg viewBox="0 0 300 470" className="w-full">
          <line x1="40" y1="30" x2="40" y2="440" stroke="var(--line)" strokeWidth="2" />
          <motion.circle r="7" cx="40" fill={s.color} animate={{ cy: 30 + i * 82 }} transition={{ type: "spring", stiffness: 120, damping: 18 }} />
          {stages.map((st, k) => (
            <g key={st.id} onClick={() => { setI(k); setPlay(false); }} className="cursor-pointer">
              <motion.rect x="70" y={4 + k * 82} width="220" height="52" rx="14" fill="var(--card2)" animate={{ stroke: k === i ? st.color : "var(--line)", strokeWidth: k === i ? 2.5 : 1 }} />
              <text x="86" y={26 + k * 82} style={{ fill: k === i ? "var(--fg)" : "var(--muted)", fontWeight: 600, fontSize: 13 }}>{st.title.length > 24 ? st.title.slice(0, 23) + "…" : st.title}</text>
              <text x="86" y={44 + k * 82} style={{ fontSize: 11 }}>{st.shape}</text>
              <circle cx="40" cy={30 + k * 82} r="4" fill={k <= i ? st.color : "var(--line)"} />
            </g>
          ))}
        </svg>
      </div>
      <div className="flex flex-col">
        <div className="mb-1 font-mono text-xs uppercase tracking-widest" style={{ color: s.color }}>step {i + 1} of {stages.length} · {s.shape}</div>
        <motion.h3 key={s.id + "t"} initial={{ opacity: 0.25, y: 8 }} animate={{ opacity: 1, y: 0 }} className="text-2xl font-bold tracking-tight">{s.title}</motion.h3>
        <motion.p key={s.id + "b"} initial={{ opacity: 0.25 }} animate={{ opacity: 1 }} className="mt-3 max-w-[60ch] leading-relaxed text-muted">{s.body}</motion.p>
        {s.tex && <div className="mt-3 rounded-xl bg-card2 px-4 py-2"><Tex display>{s.tex}</Tex></div>}
        <div className="mt-5">
          <div className="mb-2 text-xs text-muted">the numbers flowing through (illustrative values, real sizes)</div>
          <div className="flex h-20 items-end gap-[3px]">
            {Array.from({ length: bars }, (_, k) => (
              <motion.div key={k} className="flex-1 rounded-sm" style={{ background: s.color, maxWidth: bars < 8 ? 44 : undefined }} animate={{ height: `${14 + seeded(i, k) * 86}%` }} transition={{ type: "spring", stiffness: 140, damping: 18, delay: k * 0.008 }} />
            ))}
          </div>
        </div>
        <div className="mt-auto flex flex-wrap gap-2 pt-6">
          <Btn onClick={() => setPlay(!play)} on={play}>{play ? "Pause" : "Play"}</Btn>
          <Btn onClick={() => { setPlay(false); setI((i + stages.length - 1) % stages.length); }}>Back</Btn>
          <Btn onClick={() => { setPlay(false); setI((i + 1) % stages.length); }}>Next</Btn>
        </div>
      </div>
      <div className="lg:col-span-2"><Note>The vector heights are illustrative, not real activations. The sizes are real: 4 tokens, 32 numbers per trade, 4 heads of 8, 64 hidden units, 2 blocks, 2 outputs, 18,722 parameters.</Note></div>
    </div>
  );
}
