"use client";
import { useEffect, useMemo, useState } from "react";
import { fmtN, fmtNs, memoryLabel, results } from "@/lib/data";
import { LineChart, type Series } from "./Chart";
import { Note, Seg } from "./ui";

type Sample = { run?: string; worker: number; t_ms: number; queue: number; handled: number; dropped: number; window: number; step_p50: number; step_p99: number; e2e_p50: number; e2e_p99: number; lost: number };

function bucket(samples: Sample[], nb = 40) {
  const t0 = Math.min(...samples.map((m) => m.t_ms)), t1 = Math.max(...samples.map((m) => m.t_ms)), span = Math.max(t1 - t0, 1e-6);
  const b = Array.from({ length: nb }, () => ({ n: 0, w: 0, e50: 0, s50: 0, e99: 0, s99: 0, q: 0 }));
  for (const m of samples) {
    const x = b[Math.min(nb - 1, Math.floor(((m.t_ms - t0) / span) * nb))];
    x.n++; x.w += m.window; x.e50 += m.e2e_p50 * m.window; x.s50 += m.step_p50 * m.window; x.e99 = Math.max(x.e99, m.e2e_p99); x.s99 = Math.max(x.s99, m.step_p99); x.q = Math.max(x.q, m.queue);
  }
  return { span, pts: b.map((x, i) => (x.n ? { t: ((i + 0.5) / nb) * (span / 1000), e50: x.e50 / x.w, e99: x.e99, s50: x.s50 / x.w, s99: x.s99, q: x.q } : null)).filter((x): x is NonNullable<typeof x> => !!x) };
}

export function LiveStream() {
  const [runs, setRuns] = useState<Record<string, Sample[]>>({});
  const [run, setRun] = useState("");
  const [err, setErr] = useState("");
  const load = (text: string) => {
    const out: Record<string, Sample[]> = {};
    for (const line of text.split("\n")) { if (!line.trim()) continue; try { const m = JSON.parse(line) as Sample; (out[m.run ?? "stream"] ??= []).push(m); } catch {} }
    if (!Object.keys(out).length) { setErr("No metric lines found in that file."); return; }
    setErr(""); setRuns(out); setRun(Object.keys(out)[0]);
  };
  useEffect(() => { fetch("data/metrics_stream.jsonl").then((r) => r.text()).then(load).catch(() => setErr("Could not load the recorded stream.")); }, []);
  const samples = runs[run] ?? [];
  const info = useMemo(() => {
    if (!samples.length) return null;
    const last: Record<number, Sample> = {}; samples.forEach((m) => (last[m.worker] = m));
    const v = Object.values(last), handled = v.reduce((a, m) => a + m.handled, 0), dropped = v.reduce((a, m) => a + m.dropped, 0);
    return { workers: v.length, handled, dropped, lost: v.reduce((a, m) => a + m.lost, 0), ...bucket(samples) };
  }, [samples]);
  const mk = (a: "e50" | "s50", b: "e99" | "s99"): Series[] => [{ name: "median", color: "var(--s1)", pts: info!.pts.map((x) => [x.t, x[a]]) }, { name: "slowest worker, 99th percentile", color: "var(--s2)", pts: info!.pts.map((x) => [x.t, x[b]]) }];
  const xt = info ? [0, 0.25, 0.5, 0.75, 1].map((f) => f * (info.span / 1000)) : [];
  return (
    <div className="card p-6">
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <label className="flex items-center gap-2 text-muted">Run
          <select value={run} onChange={(e) => setRun(e.target.value)} className="rounded-lg border border-line bg-card px-2 py-1.5 text-fg">{Object.keys(runs).map((r) => <option key={r}>{r}</option>)}</select></label>
        <label className="cursor-pointer rounded-lg border border-dashed border-line px-3 py-1.5 text-muted hover:text-fg">Load your own stream
          <input type="file" accept=".jsonl,.json,.txt" className="hidden" onChange={async (e) => { const f = e.target.files?.[0]; if (f) load(await f.text()); }} /></label>
        {info && <span className="rounded-full bg-card2 px-3 py-1 text-xs text-muted">{info.workers} workers · {(info.span / 1000).toFixed(2)} s · {fmtN(info.handled)} trades · {((100 * info.dropped) / Math.max(1, info.handled)).toFixed(1)}% dropped · {info.lost} samples lost</span>}
        {err && <span className="text-s2">{err}</span>}
      </div>
      {info && (
        <div className="mt-5 grid gap-8 lg:grid-cols-3">
          <div><h4 className="text-sm font-semibold">Time to answer a trade</h4><p className="mb-2 text-xs text-muted">From when it was due to its answer being ready.</p>
            <LineChart series={mk("e50", "e99")} height={250} logY xticks={xt} fmtX={(v) => v.toFixed(1) + " s"} fmtY={fmtNs} xlabel="time into the run" tipTitle={(x) => x.toFixed(2) + " s in"} /></div>
          <div><h4 className="text-sm font-semibold">Model step only</h4><p className="mb-2 text-xs text-muted">Time inside the engine for one trade.</p>
            <LineChart series={mk("s50", "s99")} height={250} logY xticks={xt} fmtX={(v) => v.toFixed(1) + " s"} fmtY={fmtNs} xlabel="time into the run" tipTitle={(x) => x.toFixed(2) + " s in"} /></div>
          <div><h4 className="text-sm font-semibold">Longest worker queue</h4><p className="mb-2 text-xs text-muted">Trades waiting for a worker.</p>
            <LineChart series={[{ name: "trades waiting", color: "var(--s3)", pts: info.pts.map((x) => [x.t, x.q]) }]} height={250} xticks={xt} fmtX={(v) => v.toFixed(1) + " s"} fmtY={fmtN} xlabel="time into the run" tipTitle={(x) => x.toFixed(2) + " s in"} /></div>
        </div>
      )}
      <Note>Each worker writes a small sample into its own ring every 4,096 trades; a full ring drops the sample instead of making the worker wait. Each chart cuts the run into 40 time slices. A slice's median is the trade-weighted mean of the workers' window medians; its 99th percentile is the highest of the workers'.</Note>
    </div>
  );
}

export function Cliff() {
  const [pat, setPat] = useState<"rr" | "skew">("rr");
  const [stat, setStat] = useState<"p50" | "p99">("p50");
  const defs: [string, string, string][] = [["fp32", "fp32", "var(--s1)"], ["int8 per head", "int8 per head", "var(--s2)"], ["budget 64, fp32", "64 trades, fp32", "var(--s3)"], ["budget 32, int8 trade", "32 trades, int8", "var(--s4)"]];
  const series: Series[] = defs.map(([m, name, color]) => ({ name, color, pts: results.cliff.filter((r) => r.pattern === pat && r.method === m).map((r) => [r.instruments, r[stat]] as [number, number]).sort((a, b) => a[0] - b[0]) }));
  return (
    <div className="card p-6">
      <div className="mb-3 flex flex-wrap items-center gap-4">
        <Seg value={pat} onChange={setPat} options={[{ v: "rr", label: "Round robin" }, { v: "skew", label: "Skewed (a busy few)" }]} />
        <Seg value={stat} onChange={setStat} options={[{ v: "p50", label: "Median" }, { v: "p99", label: "99th percentile" }]} />
      </div>
      <LineChart series={series} height={340} logX logY xticks={[1, 8, 64, 512, 5000]} fmtX={(v) => (v >= 1000 ? v / 1000 + "k" : String(v))} fmtY={fmtNs} xlabel="instruments" tipTitle={(x) => x.toLocaleString("en-US") + " instruments"} marks={pat === "rr" && stat === "p50" ? [{ x: 128, label: "fp32 jumps at 128" }] : []} />
      <Note>Time per answer as more instruments take turns. Once the caches no longer fit in the processor's fast memory, latency jumps; smaller caches push the jump out. The 1,000 to 10,000 instrument points are a synthetic scale-up, for speed and memory only.</Note>
    </div>
  );
}

export function Bursts() {
  const loads = [...new Set(results.burst.map((r) => r.load))].sort((a, b) => a - b);
  const pick = (c: "off" | "on", k: "p99" | "stale"): [number, number][] => loads.map((l) => [l, results.burst.find((r) => r.load === l && r.conflation === c)![k]]);
  const s = (k: "p99" | "stale"): Series[] => [{ name: "every trade answered", color: "var(--s2)", pts: pick("off", k) }, { name: "conflation on", color: "var(--s1)", pts: pick("on", k) }];
  const g = results.conflation.groups;
  return (
    <div className="card p-6">
      <div className="grid gap-8 lg:grid-cols-2">
        <div><h4 className="text-sm font-semibold">99th percentile time to answer</h4><p className="mb-2 text-xs text-muted">The slowest 1 in 100 answers.</p>
          <LineChart series={s("p99")} height={280} logY xticks={loads} fmtX={(v) => v.toFixed(1)} fmtY={fmtNs} xlabel="load (1.0 = the most 4 workers can answer)" tipTitle={(x) => "load " + x} /></div>
        <div><h4 className="text-sm font-semibold">Answers that were already out of date</h4><p className="mb-2 text-xs text-muted">A newer trade of the same instrument had arrived.</p>
          <LineChart series={s("stale")} height={280} yMax={100} xticks={loads} fmtX={(v) => v.toFixed(1)} fmtY={(v) => v.toFixed(0) + "%"} xlabel="load (1.0 = the most 4 workers can answer)" tipTitle={(x) => "load " + x} /></div>
      </div>
      <h4 className="mt-8 text-sm font-semibold">What conflation costs in accuracy</h4>
      <p className="mb-2 text-xs text-muted">Keeping one trade in every g: share dropped, and R² against using the full history (paired 95% interval of the loss).</p>
      <div className="overflow-x-auto"><table className="w-full min-w-[520px] text-[13px]"><thead><tr className="text-left text-muted">{["Keep 1 in", "Dropped", "R² volatility", "Loss (vol)", "R² gap", "Loss (gap)"].map((h) => <th key={h} className="border-b border-line px-2 py-1.5 font-normal">{h}</th>)}</tr></thead>
        <tbody>{Object.entries(g).map(([k, v]) => <tr key={k}><td className="border-b border-line px-2 py-1.5">{k}</td><td className="border-b border-line px-2 py-1.5">{v.dropped_pct.toFixed(0)}%</td><td className="border-b border-line px-2 py-1.5">{v.r2_vol.toFixed(4)}</td><td className="border-b border-line px-2 py-1.5">{Number(k) === 1 ? "0" : `${v.cost_vol_95[0].toFixed(3)} to ${v.cost_vol_95[1].toFixed(3)}`}</td><td className="border-b border-line px-2 py-1.5">{v.r2_gap.toFixed(4)}</td><td className="border-b border-line px-2 py-1.5">{Number(k) === 1 ? "0" : `${v.cost_gap_95[0].toFixed(3)} to ${v.cost_gap_95[1].toFixed(3)}`}</td></tr>)}</tbody></table></div>
      <Note>Load 0.5 means a market about 360 times busier than the real day. At real speed the load is 0.14% and conflation would never trigger. Median of 5 repetitions. Conflation fixes lag and staleness but costs accuracy, and the gap target suffers more than volatility.</Note>
    </div>
  );
}

export function QualityTable() {
  const rows = results.memory.filter((m, i, a) => !(m.kvHeads === 1 && m.format === "int8 per token" && a.some((x) => x.kvHeads === 1 && x.format === "int8 per head")));
  return (
    <div className="card overflow-x-auto p-6">
      <h4 className="text-sm font-semibold">Memory against quality (held-out test day)</h4>
      <table className="mt-2 w-full min-w-[560px] text-[13px]"><thead><tr className="text-left text-muted">{["Cache", "Bytes per instrument", "R² volatility", "R² gap", "Parameters"].map((h) => <th key={h} className="border-b border-line px-2 py-1.5 font-normal">{h}</th>)}</tr></thead>
        <tbody>{rows.map((m) => <tr key={memoryLabel(m)}><td className="border-b border-line px-2 py-1.5">{memoryLabel(m)}</td><td className="border-b border-line px-2 py-1.5">{m.bytes.toLocaleString("en-US")}</td><td className="border-b border-line px-2 py-1.5">{m.r2Vol}</td><td className="border-b border-line px-2 py-1.5">{m.r2Gap}</td><td className="border-b border-line px-2 py-1.5">{m.params.toLocaleString("en-US")}</td></tr>)}</tbody></table>
      <Note>Each model was trained once, so differences of a few thousandths may be training luck. Int8 on top of sharing changed nothing visible at four decimals.</Note>
    </div>
  );
}
