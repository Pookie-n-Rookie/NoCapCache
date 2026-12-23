"use client";
import { AnimatePresence, motion } from "framer-motion";
import { ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { baseline, fmtNs, results, smallest } from "@/lib/data";
import { slope } from "@/lib/model";
import { useTicker } from "@/lib/hooks";
import { Data } from "./Data";
import { Btn, Seg, Slider, Tex } from "./ui";
import { Canvas } from "./world/Canvas";
import type { World } from "./world/chapters";
import { newSim, tickSim, useLiveModel } from "./world/live";

const CHAPTERS = [
  { id: "cache", name: "Cache", title: "How little memory does each instrument need?", line: "One small transformer per market. Each trade leaves notes behind: 65,536 bytes of them." },
  { id: "model", name: "Try the model", title: "The real model, live", line: "Trained weights, made-up trades. Each tower is how much a head looks at one past trade." },
  { id: "shrink", name: "Shrink", title: "Make the notes smaller", line: "Store one byte per number, and let the query heads share one set." },
  { id: "scale", name: "Scale", title: "Then add more instruments", line: "Each tile is one instrument. Orange ones no longer fit in the 16 MB cache." },
  { id: "serve", name: "Serve", title: "Serve them all", line: "One router, lock-free queues, one owner per instrument." },
  { id: "results", name: "Results", title: "What I measured", line: "Longer history helps more than anything about the cache, and a GRU stays ahead." },
];
const STATIONS = [["Trade", "A trade arrives."], ["Router", "Finds the worker that owns this instrument."], ["Queue", "Pushed onto that worker's lock-free queue."], ["Worker", "Popped. In a burst, a newer trade may replace it."], ["Cache", "Only its key and value are computed and stored."], ["Model", "Attention over the stored notes."], ["Answer", "Expected volatility and expected pause."]];
const cacheBytes = (sets: number, int8: boolean) => results.memory.find((m) => m.kvHeads === sets && m.format === (int8 ? "int8 per head" : "fp32"))!;
const n0 = (v: number) => v.toLocaleString("en-US");
const Big = ({ v, unit }: { v: string; unit?: string }) => <div className="font-display text-5xl font-bold leading-none tracking-tighter tabular-nums">{v}{unit && <span className="ml-2 text-lg font-medium tracking-normal text-muted">{unit}</span>}</div>;
const Stat = ({ v, k }: { v: ReactNode; k: string }) => <div className="border-t border-line pt-2"><div className="font-display text-2xl font-bold tabular-nums">{v}</div><div className="text-xs text-muted">{k}</div></div>;

export function App() {
  const [i, setI] = useState(0);
  const [data, setData] = useState(false);
  const chapter = useRef(0);
  const go = useCallback((n: number) => {
    const next = Math.min(CHAPTERS.length - 1, Math.max(0, n));
    chapter.current = next; setI(next);
    history.replaceState(null, "", "#" + CHAPTERS[next].id);
  }, []);

  // shrink, scale
  const [sets, setSets] = useState(4);
  const [int8, setInt8] = useState(false);
  const [log, setLog] = useState(Math.log10(184));
  const [format, setFormat] = useState<"fp32" | "small">("fp32");
  const instruments = Math.round(10 ** log), bytes = format === "fp32" ? baseline.bytes : smallest.bytes;
  // model
  const live = useLiveModel();
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(1);
  const [back, setBack] = useState(5);
  // serve
  const [serve, setServe] = useState<World["serve"]>("workers");
  const [station, setStation] = useState(0);
  const [conflate, setConflate] = useState(false);
  const [load, setLoad] = useState(0.6);
  const sim = useRef(newSim());
  const [simStats, setSimStats] = useState({ waiting: 0, stale: 0, dropped: 0 });
  const [queue, setQueue] = useState({ head: 0, tail: 0 });
  // results
  const [target, setTarget] = useState<"vol" | "gap">("vol");
  const mean = (study: typeof results.context.gru, key: string) => (study ? study.rows.reduce((a, r) => a + (r[key] as number), 0) / study.rows.length : 0);
  const bars = [mean(results.context.transformer, `base_${target}`), mean(results.context.transformer, `context_${target}`), mean(results.context.gru, `base_${target}`), mean(results.context.gru, `context_${target}`)];

  const world = useRef<World>({ sets: 4, shrinkBytes: 65536, heads: null, head: 1, back: 5, instruments: 184, scaleBytes: 65536, serve: "workers", station: 0, qHead: 0, qTail: 0, lanes: sim.current.q, bars: [0, 0, 0, 0] });
  Object.assign(world.current, { sets, shrinkBytes: cacheBytes(sets, int8).bytes, heads: live.step?.attention[layer] ?? null, head, back, instruments, scaleBytes: bytes, serve, station, qHead: queue.head, qTail: queue.tail, bars });

  const serving = i === 4 && !data;
  useTicker(serving && serve === "workers", 45, () => {
    const s = sim.current;
    tickSim(s, load, conflate, true);
    world.current.lanes = s.q;
    if (s.tick % 12 === 0) setSimStats({ waiting: s.q.reduce((a, q) => a + q.length, 0), stale: s.answered ? (100 * s.stale) / s.answered : 0, dropped: (100 * s.dropped) / Math.max(1, s.answered + s.dropped) });
  });
  useTicker(serving && serve === "path", 1400, () => setStation((v) => (v + 1) % STATIONS.length));
  useTicker(serving && serve === "queue", 650, () => setQueue((q) => (Math.random() < 0.55 ? (q.tail - q.head < 8 ? { ...q, tail: q.tail + 1 } : q) : q.tail > q.head ? { ...q, head: q.head + 1 } : q)));
  const resetSim = () => { sim.current = newSim(); world.current.lanes = sim.current.q; setSimStats({ waiting: 0, stale: 0, dropped: 0 }); };

  useEffect(() => {
    const found = CHAPTERS.findIndex((c) => "#" + c.id === location.hash);
    if (found > 0) go(found);
  }, [go]);
  useEffect(() => {
    if (data) return;
    let last = 0, touch = 0;
    const scrollable = (t: EventTarget | null) => { const p = (t as HTMLElement | null)?.closest?.("[data-panel]"); return !!p && p.scrollHeight > p.clientHeight; };
    const step = (d: number) => { const now = Date.now(); if (now - last < 650) return; last = now; go(chapter.current + d); };
    const wheel = (e: WheelEvent) => { if (!scrollable(e.target) && Math.abs(e.deltaY) > 12) step(Math.sign(e.deltaY)); };
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      if (["ArrowRight", "ArrowDown", "PageDown"].includes(e.key)) go(chapter.current + 1);
      if (["ArrowLeft", "ArrowUp", "PageUp"].includes(e.key)) go(chapter.current - 1);
    };
    const start = (e: TouchEvent) => { touch = scrollable(e.target) || (e.target as HTMLElement).tagName === "INPUT" ? NaN : e.touches[0].clientX; };
    const end = (e: TouchEvent) => { const d = e.changedTouches[0].clientX - touch; if (Math.abs(d) > 60) step(d < 0 ? 1 : -1); };
    addEventListener("wheel", wheel, { passive: true }); addEventListener("keydown", key);
    addEventListener("touchstart", start, { passive: true }); addEventListener("touchend", end);
    return () => { removeEventListener("wheel", wheel); removeEventListener("keydown", key); removeEventListener("touchstart", start); removeEventListener("touchend", end); };
  }, [data, go]);

  const c = CHAPTERS[i];
  const att = live.step?.attention[layer][head];
  const n = att?.weight.length ?? 0, j = Math.max(0, n - 1 - back);
  const shrunk = cacheBytes(sets, int8);
  const slots = `2\\cdot 2\\cdot 128\\cdot ${sets * 8}\\cdot ${int8 ? 1 : 4}${int8 ? `+2\\cdot 2\\cdot 128\\cdot ${sets}\\cdot 4` : ""}`;

  const panel: ReactNode[] = [
    <div key="cache" className="grid grid-cols-2 gap-3">
      <Stat v={`${(baseline.bytes / smallest.bytes).toFixed(1)}×`} k="less memory, same quality to 0.002" />
      <Stat v={fmtNs(results.cliff.find((r) => r.pattern === "rr" && r.method === "int8 per trade" && r.instruments === 184)!.p50)} k="per trade, 184 instruments, int8" />
      <button onClick={() => go(1)} className="col-span-2 rounded-lg bg-s1 py-2.5 text-sm font-semibold text-white">Run the model →</button>
    </div>,

    <div key="model" className="space-y-3">
      {live.error && <p className="text-sm text-s2">{live.error}</p>}
      <div className="grid grid-cols-2 gap-3">
        <Stat v={live.step ? `${live.step.volBps.toFixed(2)} bps` : "…"} k="price move expected" />
        <Stat v={live.step ? (live.step.gapMs < 1000 ? `${live.step.gapMs.toFixed(0)} ms` : `${(live.step.gapMs / 1000).toFixed(1)} s`) : "…"} k="pause expected" />
      </div>
      <div className="flex flex-wrap gap-2">
        <Btn onClick={() => live.send(0, 0.3)}>Buy</Btn><Btn onClick={() => live.send(1, 0.3)}>Sell</Btn>
        <Btn onClick={() => live.burst(1)}>20 wild</Btn><Btn onClick={() => live.burst(0)}>20 quiet</Btn>
      </div>
      <div className="flex flex-wrap gap-2">
        <Seg value={layer} onChange={setLayer} options={[{ v: 0, label: "Block 1" }, { v: 1, label: "Block 2" }]} />
        <Seg value={head} onChange={setHead} options={[0, 1, 2, 3].map((h) => ({ v: h, label: `H${h + 1}` }))} />
      </div>
      <Slider label="Trade picked (or point at a tower)" value={127 - back} min={0} max={127} onChange={(v) => setBack(127 - v)} show={`${back} back`} />
      {att && <div className="rounded-lg bg-card2 px-2 py-1 text-[13px]"><Tex display>{`\\underbrace{${att.content[j].toFixed(2)}}_{q\\cdot k/\\sqrt8} - \\underbrace{${slope(head).toPrecision(2)}\\cdot ${n - 1 - j}}_{\\text{age}} \\xrightarrow{\\text{softmax}} ${(att.weight[j] * 100).toFixed(1)}\\%`}</Tex></div>}
    </div>,

    <div key="shrink" className="space-y-3">
      <Big v={n0(shrunk.bytes)} unit="bytes" />
      <div className="text-sm text-s3">{(baseline.bytes / shrunk.bytes).toFixed(1)}× smaller · R² {shrunk.r2Vol.toFixed(4)} / {shrunk.r2Gap.toFixed(4)}</div>
      <div className="flex flex-wrap gap-2">
        <Seg value={int8 ? 1 : 0} onChange={(v) => setInt8(!!v)} options={[{ v: 0, label: "fp32" }, { v: 1, label: "int8" }]} />
        <Seg value={sets} onChange={setSets} options={[{ v: 4, label: "4 sets" }, { v: 2, label: "2 sets" }, { v: 1, label: "1 set" }]} />
      </div>
      <div className="rounded-lg bg-card2 px-2 py-1 text-[13px]"><Tex display>{`${slots} = ${n0(shrunk.bytes).replace(/,/g, "{,}")}`}</Tex></div>
      <p className="text-xs text-muted">layers · keys+values · trades · width · bytes{int8 ? ", plus the int8 scales" : ""}. Fewer than 4 sets needs a retrained model.</p>
    </div>,

    <div key="scale" className="space-y-3">
      <Big v={((instruments * bytes) / 1048576).toFixed(1)} unit={(instruments * bytes) > 16 * 1048576 ? "MiB · overflows" : "MiB · fits"} />
      <Slider label="Instruments" value={log} min={0} max={4} step={0.01} onChange={setLog} show={n0(instruments)} />
      <Seg value={format} onChange={setFormat} options={[{ v: "fp32", label: `fp32, ${n0(baseline.bytes)} B` }, { v: "small", label: `smallest, ${n0(smallest.bytes)} B` }]} />
      {(() => {
        const method = format === "fp32" ? "fp32" : "int8 per head";
        const r = results.cliff.filter((x) => x.pattern === "rr" && x.method === method).reduce((a, b) => (Math.abs(Math.log(b.instruments / instruments)) < Math.abs(Math.log(a.instruments / instruments)) ? b : a));
        return <Stat v={fmtNs(r.p50)} k={`measured median per trade, ${method}, at ${n0(r.instruments)}${format === "small" ? " (shared heads were not timed)" : ""}`} />;
      })()}
      {instruments > 1024 && <p className="text-xs text-muted">Above 1,024, one tile stands for several instruments.</p>}
    </div>,

    <div key="serve" className="space-y-3">
      <Seg value={serve} onChange={setServe} options={[{ v: "path", label: "One trade" }, { v: "queue", label: "Queue" }, { v: "workers", label: "Burst" }]} />
      {serve === "path" && <><Big v={STATIONS[station][0]} /><p className="text-sm text-muted">{STATIONS[station][1]}</p></>}
      {serve === "queue" && <><div className="grid grid-cols-2 gap-3"><Stat v={queue.tail} k="tail: router writes (orange)" /><Stat v={queue.head} k="head: worker reads (green)" /></div><div className="rounded-lg bg-card2 px-2 py-1 text-[13px]"><Tex display>{"\\text{full} \\iff \\text{tail}-\\text{head}=8"}</Tex></div></>}
      {serve === "workers" && <>
        <Seg value={conflate ? 1 : 0} onChange={(v) => { setConflate(!!v); resetSim(); }} options={[{ v: 0, label: "Answer all" }, { v: 1, label: "Keep newest only" }]} />
        <Slider label="Load" value={load} min={0.3} max={1.2} step={0.05} onChange={(v) => { setLoad(v); resetSim(); }} />
        <div className="grid grid-cols-3 gap-2"><Stat v={simStats.waiting} k="waiting" /><Stat v={`${simStats.stale.toFixed(0)}%`} k="stale" /><Stat v={`${simStats.dropped.toFixed(0)}%`} k="skipped" /></div>
        <p className="text-xs text-muted">A sketch with made-up rates. Measured numbers are under Data.</p>
      </>}
    </div>,

    <div key="results" className="space-y-3">
      <Seg value={target} onChange={setTarget} options={[{ v: "vol", label: "Volatility R²" }, { v: "gap", label: "Gap R²" }]} />
      <div className="grid grid-cols-4 gap-2">{["Transformer", "+ history", "GRU", "+ history"].map((k, b) => <Stat key={b} v={bars[b].toFixed(3)} k={k} />)}</div>
      <p className="text-xs text-muted">Bars start at zero. Validation day, 3 training seeds.</p>
      <button onClick={() => setData(true)} className="w-full rounded-lg bg-s1 py-2.5 text-sm font-semibold text-white">See all the measurements</button>
    </div>,
  ];

  return (
    <main className="fixed inset-0 overflow-hidden">
      <Canvas world={world} chapter={chapter} onPick={(p) => { setHead(p.head); setBack(p.back); }} />
      <header className="pointer-events-none absolute inset-x-0 top-0 flex items-center justify-between px-5 py-4 sm:px-8">
        <span className="font-display font-bold tracking-tight">NoCapCache</span>
        <button onClick={() => setData(true)} className="pointer-events-auto rounded-lg border border-line bg-card/70 px-4 py-1.5 text-sm backdrop-blur transition hover:border-s1">Data</button>
      </header>
      <div className="pointer-events-none absolute inset-x-0 bottom-14 flex px-3 lg:inset-y-0 lg:right-auto lg:items-center lg:px-8">
        <AnimatePresence mode="wait">
          <motion.section key={c.id} data-panel initial={{ opacity: 0, x: -30, filter: "blur(8px)" }} animate={{ opacity: 1, x: 0, filter: "blur(0px)" }} exit={{ opacity: 0, x: -20, filter: "blur(6px)" }} transition={{ duration: 0.3 }}
            className="pointer-events-auto max-h-[52vh] w-full overflow-y-auto rounded-xl border-t border-fg/20 bg-bg/80 p-4 backdrop-blur-md sm:p-5 lg:max-h-[80vh] lg:w-[370px]">
            <h1 className="text-2xl font-bold leading-tight tracking-tight sm:text-3xl">{c.title}</h1>
            <p className="mb-4 mt-2 text-sm leading-relaxed text-muted">{c.line}</p>
            {panel[i]}
          </motion.section>
        </AnimatePresence>
      </div>
      <nav className="absolute inset-x-0 bottom-0 flex justify-center gap-1 px-3 pb-3" aria-label="chapters">
        {CHAPTERS.map((x, k) => (
          <button key={x.id} onClick={() => go(k)} aria-current={k === i} className="group flex-1 max-w-[150px] text-center">
            <span className={`block h-[3px] rounded-full transition ${k === i ? "bg-s2" : "bg-fg/15 group-hover:bg-fg/35"}`} />
            <span className={`mt-1.5 block truncate text-[11px] sm:text-xs ${k === i ? "text-fg" : "text-muted"}`}>{x.name}</span>
          </button>
        ))}
      </nav>
      {data && <Data onClose={() => setData(false)} />}
    </main>
  );
}
