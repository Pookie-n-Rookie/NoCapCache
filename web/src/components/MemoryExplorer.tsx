"use client";
import { motion } from "framer-motion";
import { useState } from "react";
import { baseline, fmtBytes, memoryLabel, results } from "@/lib/data";
import { Note, Seg, Slider, Tex } from "./ui";

type Fmt = "fp32" | "int8 per head" | "int8 per token";

// The engine's own arithmetic (see cache_memory_is_what_the_arithmetic_says in the tests).
export function cacheBytes(layers: number, window: number, kvHeads: number, fmt: Fmt, heads = 4, d = 32) {
  const slots = Math.ceil(window / 8) * 8, hd = d / heads, w = kvHeads * hd;
  if (fmt === "fp32") return layers * 2 * slots * w * 4;
  const g = fmt === "int8 per head" ? kvHeads : 1;
  return layers * (2 * slots * w + 2 * slots * g * 4);
}

export function MemoryExplorer() {
  const [kv, setKv] = useState(4);
  const [fmt, setFmt] = useState<Fmt>("fp32");
  const [win, setWin] = useState(128);
  const [layers, setLayers] = useState(2);
  const bytes = cacheBytes(layers, win, kv, fmt);
  const ref = cacheBytes(layers, win, 4, "fp32");
  const measured = results.memory.find((m) => m.kvHeads === kv && m.format === fmt);
  const check = win === 128 && layers === 2 && measured ? measured.bytes === bytes : null;
  const perGiB = Math.floor(1073741824 / bytes);
  const maxMeasured = baseline.bytes;
  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_1.15fr]">
      <div className="card space-y-6 p-6">
        <div><div className="mb-2 text-sm text-muted">Key/value heads (the model has 4 query heads)</div><Seg value={kv} onChange={setKv} options={[{ v: 4, label: "4 (ordinary)" }, { v: 2, label: "2" }, { v: 1, label: "1" }]} /></div>
        <div><div className="mb-2 text-sm text-muted">Storage format</div><Seg value={fmt} onChange={setFmt} options={[{ v: "fp32", label: "fp32" }, { v: "int8 per head", label: "int8 / head" }, { v: "int8 per token", label: "int8 / trade" }]} /></div>
        <Slider label="Window: trades kept" value={win} min={8} max={256} step={8} onChange={setWin} />
        <Slider label="Layers" value={layers} min={1} max={4} onChange={setLayers} />
        <div className="rounded-xl bg-card2 px-4 py-2 text-[13px]"><Tex>{`${layers}\\cdot 2\\cdot ${Math.ceil(win / 8) * 8}\\cdot ${kv * 8}\\cdot ${fmt === "fp32" ? 4 : 1}${fmt === "fp32" ? "" : `+${layers}\\cdot 2\\cdot ${Math.ceil(win / 8) * 8}\\cdot ${fmt === "int8 per head" ? kv : 1}\\cdot 4`} = ${bytes.toLocaleString("en-US")}`}</Tex></div>
      </div>
      <div className="card p-6">
        <div className="text-xs uppercase tracking-widest text-muted">one instrument needs</div>
        <motion.div key={bytes} initial={{ opacity: 0.4, y: 6 }} animate={{ opacity: 1, y: 0 }} className="mt-1 text-5xl font-bold tracking-tight">{bytes.toLocaleString("en-US")} <span className="text-xl font-medium text-muted">bytes</span></motion.div>
        <div className="mt-1 text-sm text-muted">{fmtBytes(bytes)} · {(ref / bytes).toFixed(1)}× smaller than the ordinary fp32 cache at this window</div>
        <div className="mt-6 h-6 overflow-hidden rounded-lg bg-card2"><motion.div className="h-full rounded-lg" style={{ background: "linear-gradient(90deg, var(--s1), var(--s5))" }} animate={{ width: `${Math.max(1.5, (bytes / Math.max(ref, bytes)) * 100)}%` }} transition={{ type: "spring", stiffness: 120, damping: 20 }} /></div>
        <div className="mt-6 grid grid-cols-2 gap-3">
          <div className="rounded-xl bg-card2 p-4"><div className="text-2xl font-bold">{perGiB.toLocaleString("en-US")}</div><div className="text-xs text-muted">instruments per GiB</div></div>
          <div className="rounded-xl bg-card2 p-4"><div className="text-2xl font-bold">{Math.floor((16 * 1048576) / bytes).toLocaleString("en-US")}</div><div className="text-xs text-muted">fit in the 16 MB L3 cache of the test machine</div></div>
        </div>
        <div className="mt-5 flex items-start gap-2 rounded-xl border border-line p-3 text-[13px]">
          <span className="mt-0.5 text-lg">{check === null ? "ℹ️" : check ? "✅" : "⚠️"}</span>
          <span className="text-muted">{check === null ? "Measured values exist for window 128 and 2 layers. Other settings come from the same formula, not from a run." : <>Matches the engine's own report: <b className="text-fg">{measured!.bytes.toLocaleString("en-US")} bytes</b> ({memoryLabel(measured!)}); quality R² {measured!.r2Vol} volatility / {measured!.r2Gap} gap.</>}</span>
        </div>
        {kv < 4 && <div className="mt-3 text-xs text-muted">Quality at {kv} shared head{kv > 1 ? "s" : ""} was measured once per setting, within about 0.004 R² of the ordinary model (baseline {baseline.r2Vol} / {baseline.r2Gap}); see the Measured section.</div>}
        <div className="mt-2 text-[11px] text-muted">Full-size bar: {fmtBytes(maxMeasured)} ordinary fp32 cache at window 128.</div>
      </div>
      <div className="lg:col-span-2"><Note>Instruments per GiB counts only the cache, not the model weights (shared by all instruments), the engine's scratch space, or the operating system. The L3 figure is the Ryzen 5 5600H the benchmarks ran on.</Note></div>
    </div>
  );
}
