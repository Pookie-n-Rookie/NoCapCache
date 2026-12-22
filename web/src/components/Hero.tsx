"use client";
import { AnimatePresence, animate, motion, useMotionValue, useTransform } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { baseline, fmtNs, results, smallest } from "@/lib/data";
import { useTicker } from "@/lib/hooks";

function Count({ to, fmt }: { to: number; fmt: (v: number) => string }) {
  const mv = useMotionValue(0);
  const text = useTransform(mv, (v) => fmt(v));
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const c = animate(mv, to, { duration: 1.6, ease: "easeOut" });
    return () => c.stop();
  }, [to, mv]);
  useEffect(() => text.on("change", (v) => { if (ref.current) ref.current.textContent = v; }), [text]);
  return <span ref={ref}>{fmt(0)}</span>;
}

let uid = 0;
type Trade = { id: number; side: 0 | 1; size: number };
const newTrade = (): Trade => ({ id: uid++, side: Math.random() < 0.5 ? 0 : 1, size: 10 + Math.round(Math.random() * 26) });

// The cache as a ring of trades: the newest arrives on the right, the oldest falls out on the left.
function Stream() {
  const [trades, setTrades] = useState<Trade[]>(() => Array.from({ length: 14 }, () => newTrade()));
  useTicker(true, 900, () => setTrades((t) => [...t.slice(1), newTrade()]));
  return (
    <div className="card relative overflow-hidden p-6">
      <div className="mb-3 flex items-center justify-between text-xs text-muted"><span className="font-mono uppercase tracking-widest">one instrument's cache</span><span>window of 128 trades, last 14 shown</span></div>
      <div className="flex h-24 items-end gap-1.5">
        <AnimatePresence initial={false}>
          {trades.map((t, i) => (
            <motion.div key={t.id} layout initial={{ opacity: 0, x: 40, scale: 0.6 }} animate={{ opacity: 0.35 + (i / trades.length) * 0.65, x: 0, scale: 1 }} exit={{ opacity: 0, x: -40, scale: 0.6 }}
              transition={{ type: "spring", stiffness: 260, damping: 26 }} className="flex-1 rounded-md"
              style={{ height: t.size * 2.4, background: t.side ? "var(--s2)" : "var(--s1)", minWidth: 8 }} />
          ))}
        </AnimatePresence>
      </div>
      <div className="mt-3 flex gap-5 text-xs text-muted"><span><i className="mr-1.5 inline-block h-2 w-2 rounded-sm bg-s1" />buy</span><span><i className="mr-1.5 inline-block h-2 w-2 rounded-sm bg-s2" />sell</span><span>height = trade size</span></div>
    </div>
  );
}

export function Hero() {
  const jump = results.cliff.filter((r) => r.pattern === "rr" && r.method === "fp32");
  const at = (n: number) => jump.find((r) => r.instruments === n)!.p50;
  const stats = [
    { to: smallest.bytes, fmt: (v: number) => `${Math.round(v).toLocaleString("en-US")} B`, label: `per instrument at the smallest setting, ${(baseline.bytes / smallest.bytes).toFixed(1)}× less than the ordinary fp32 cache`, c: "var(--s1)" },
    { to: Math.floor(1073741824 / smallest.bytes), fmt: (v: number) => Math.round(v).toLocaleString("en-US"), label: "instruments per GiB of memory at that setting", c: "var(--s3)" },
    { to: at(1), fmt: (v: number) => fmtNs(v), label: "median time to answer one trade for one instrument", c: "var(--s5)" },
    { to: at(128), fmt: (v: number) => fmtNs(v), label: "the same with 128 instruments taking turns: the cache cliff", c: "var(--s2)" },
  ];
  return (
    <header id="top" className="relative overflow-hidden">
      <div className="pointer-events-none absolute inset-x-0 -top-40 h-[560px]" style={{ background: "radial-gradient(60% 60% at 50% 0%, var(--glow), transparent 70%)" }} />
      <div className="relative mx-auto max-w-[1180px] px-5 pb-10 pt-16 sm:px-8 sm:pt-24">
        <motion.p initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="mb-4 font-mono text-xs uppercase tracking-[.2em] text-s1">C++20 · streaming transformers · measured</motion.p>
        <motion.h1 initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.08, duration: 0.6 }} className="max-w-[16ch] text-5xl font-bold leading-[1.02] tracking-tight sm:text-7xl">
          How little memory does each <span className="gradient-text">instrument</span> need?
        </motion.h1>
        <motion.p initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2, duration: 0.6 }} className="mt-6 max-w-[62ch] text-lg leading-relaxed text-muted">
          One small transformer per traded instrument, all served from a single C++ engine. The ideas come from AI inference (KV cache, int8, page pools, eviction) and from low-latency trading (lock-free queues, core pinning, conflation). Everything below is measured, including what did not work.
        </motion.p>
        <div className="mt-10 grid gap-4 lg:grid-cols-[1.1fr_1fr]">
          <Stream />
          <div className="grid grid-cols-2 gap-4">
            {stats.map((s) => (
              <div key={s.label} className="card p-5" style={{ borderTop: `3px solid ${s.c}` }}>
                <div className="text-2xl font-bold tracking-tight sm:text-3xl"><Count to={s.to} fmt={s.fmt} /></div>
                <div className="mt-1.5 text-[13px] leading-snug text-muted">{s.label}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </header>
  );
}
