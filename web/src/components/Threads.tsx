"use client";
import { useEffect, useRef, useState } from "react";
import { results, type ScaleRow } from "@/lib/data";
import { LineChart } from "./Chart";
import { Btn, Note, Seg, Slider } from "./ui";

const W = 4, INST = 12;
const COL = ["#4a9bf5", "#ff8247", "#2bd3a8", "#f2b52a", "#9d86ff", "#ec5d8f", "#5fd04b", "#8e99ab", "#2bb7d3", "#d46fe0", "#c0b04a", "#ff6b6b"];
type Tr = { inst: number; born: number };

// A toy of the real design: a router sends each trade to the worker that owns its instrument; each worker answers one trade
// per tick. Conflation keeps only the newest waiting trade of each instrument. The rates are made up; the mechanism is the real one.
function Sim() {
  const cv = useRef<HTMLCanvasElement>(null);
  const [load, setLoad] = useState(0.9);
  const [conf, setConf] = useState<"off" | "on">("off");
  const [burst, setBurst] = useState(true);
  const [stats, setStats] = useState({ answered: 0, dropped: 0, stale: 0, q: 0, lat: 0 });
  const st = useRef({ q: Array.from({ length: W }, () => [] as Tr[]), tick: 0, answered: 0, dropped: 0, stale: 0, latSum: 0, newest: new Array(INST).fill(-1), pending: 0 });
  const params = useRef({ load, conf, burst });
  params.current = { load, conf, burst };
  const reset = () => { st.current = { q: Array.from({ length: W }, () => []), tick: 0, answered: 0, dropped: 0, stale: 0, latSum: 0, newest: new Array(INST).fill(-1), pending: 0 }; };
  useEffect(() => {
    const c = cv.current!; const ctx = c.getContext("2d")!;
    let raf = 0, last = performance.now(), acc = 0, rep = 0;
    const loop = (now: number) => {
      acc += Math.min(now - last, 100); last = now;
      const s = st.current, p = params.current;
      while (acc >= 40) { // one tick = 40 ms of the sketch
        acc -= 40; s.tick++;
        const surge = p.burst && Math.floor(s.tick / 60) % 3 === 2 ? 2.6 : 1;
        s.pending += p.load * W * surge;
        while (s.pending >= 1) { s.pending -= 1; const inst = Math.floor(Math.random() ** 1.6 * INST); s.q[inst % W].push({ inst, born: s.tick }); s.newest[inst] = s.tick; }
        for (let w = 0; w < W; w++) {
          const q = s.q[w];
          if (p.conf === "on" && q.length > 1) { const seen = new Set<number>(); const keep: Tr[] = []; for (let i = q.length - 1; i >= 0; i--) { if (!seen.has(q[i].inst)) { seen.add(q[i].inst); keep.unshift(q[i]); } else s.dropped++; } s.q[w] = keep; }
          const t = s.q[w].shift();
          if (t) { s.answered++; s.latSum += s.tick - t.born; if (s.newest[t.inst] > t.born) s.stale++; }
        }
        if (s.tick % 8 === 0 && (rep = (rep + 1) % 3) === 0) setStats({ answered: s.answered, dropped: s.dropped, stale: s.stale, q: s.q.reduce((a, b) => a + b.length, 0), lat: s.answered ? (s.latSum / s.answered) * 40 : 0 });
      }
      // draw
      const dpr = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
      if (c.width !== w * dpr) { c.width = w * dpr; c.height = h * dpr; }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
      const css = getComputedStyle(document.documentElement);
      const line = css.getPropertyValue("--line").trim(), muted = css.getPropertyValue("--muted").trim(), card2 = css.getPropertyValue("--card2").trim();
      ctx.font = "12px system-ui"; ctx.fillStyle = muted; ctx.fillText("router", 8, 16);
      const rowH = h / W;
      for (let k = 0; k < W; k++) {
        const y = rowH * k + rowH / 2;
        ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(70, y); ctx.lineTo(w - 90, y); ctx.stroke();
        ctx.fillStyle = card2; ctx.beginPath(); ctx.roundRect(w - 84, y - 18, 76, 36, 10); ctx.fill();
        ctx.fillStyle = muted; ctx.fillText(`worker ${k}`, w - 76, y + 4);
        const q = s.q[k], maxShow = Math.floor((w - 170) / 12);
        for (let i = 0; i < Math.min(q.length, maxShow); i++) { ctx.fillStyle = COL[q[i].inst]; ctx.beginPath(); ctx.roundRect(w - 96 - (i + 1) * 12, y - 6, 10, 12, 3); ctx.fill(); }
        if (q.length > maxShow) { ctx.fillStyle = muted; ctx.fillText(`+${q.length - maxShow}`, 74, y - 12); }
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
  const n = Math.max(1, stats.answered);
  return (
    <div className="card p-6">
      <div className="flex flex-wrap items-end gap-5">
        <Seg value={conf} onChange={(v) => { setConf(v); reset(); }} options={[{ v: "off", label: "Answer every trade" }, { v: "on", label: "Conflation on" }]} />
        <div className="w-56"><Slider label="Load (1.0 = workers just keep up)" value={load} min={0.3} max={1.2} step={0.05} onChange={(v) => { setLoad(v); reset(); }} /></div>
        <Btn onClick={() => { setBurst(!burst); reset(); }} on={burst}>Bursts {burst ? "on" : "off"}</Btn>
      </div>
      <canvas ref={cv} className="mt-4 h-[220px] w-full rounded-xl bg-bg" />
      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[["waiting now", String(stats.q)], ["answers out of date", `${((stats.stale / n) * 100).toFixed(0)}%`], ["skipped by conflation", `${((stats.dropped / Math.max(1, stats.answered + stats.dropped)) * 100).toFixed(0)}%`], ["average wait", `${stats.lat.toFixed(0)} ms (sketch time)`]].map(([k, v]) => (
          <div key={k} className="rounded-xl bg-card2 p-3"><div className="text-xl font-bold">{v}</div><div className="text-xs text-muted">{k}</div></div>
        ))}
      </div>
      <Note>Each coloured square is a waiting trade, coloured by instrument. A trade is out of date when a newer trade of the same instrument had already arrived when its answer came out. The rates here are made up for the sketch; the measured numbers are in the charts below.</Note>
    </div>
  );
}

export function Threads() {
  const rows = results.scalingAll as ScaleRow[];
  const colors: Record<string, string> = { hash: "var(--s2)", rr: "var(--s4)", balanced: "var(--s3)" };
  const names: Record<string, string> = { hash: "hash", rr: "round robin", balanced: "balanced by load" };
  const series = [
    { name: "ideal", color: "var(--muted)", dashed: true, pts: [1, 2, 3, 4, 5].map((w) => [w, w] as [number, number]) },
    ...Object.keys(names).map((a) => ({ name: names[a], color: colors[a], pts: rows.filter((r) => r.assign === a).map((r) => [r.workers, r.speedup] as [number, number]) })).filter((s) => s.pts.length),
  ];
  return (
    <div className="space-y-6">
      <Sim />
      <div className="card p-6">
        <h3 className="text-lg font-semibold tracking-tight">Measured: more workers, how much faster?</h3>
        <p className="mb-3 text-sm text-muted">Saturated throughput against one worker (one run per point). Balanced assignment places the heaviest instruments first on the least loaded worker.</p>
        <LineChart series={series} height={300} xticks={[1, 2, 3, 4, 5]} fmtX={(v) => String(v)} fmtY={(v) => String(+v.toFixed(1)) + "×"} yMin={0} yMax={6} xlabel="worker threads (each pinned to its own core)" tipTitle={(x) => `${x} worker${x > 1 ? "s" : ""}`} />
        <Note>The busiest instrument holds 15.9% of all trades and its trades must stay in order on one worker, so sharding by instrument alone cannot exceed about 6.3×. Repeated runs of the balanced setting reached 3.5 to 4.5× at 5 workers.</Note>
      </div>
    </div>
  );
}
