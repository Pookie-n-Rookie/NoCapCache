"use client";
import { results, type ScaleRow } from "@/lib/data";
import { LineChart } from "./Chart";
import { Note } from "./ui";

export function Scaling() {
  const rows = results.scalingAll as ScaleRow[];
  const colors: Record<string, string> = { hash: "var(--s2)", rr: "var(--s4)", balanced: "var(--s3)" };
  const names: Record<string, string> = { hash: "hash", rr: "round robin", balanced: "balanced by load" };
  const series = [
    { name: "ideal", color: "var(--muted)", dashed: true, pts: [1, 2, 3, 4, 5].map((w) => [w, w] as [number, number]) },
    ...Object.keys(names).map((a) => ({ name: names[a], color: colors[a], pts: rows.filter((r) => r.assign === a).map((r) => [r.workers, r.speedup] as [number, number]) })).filter((s) => s.pts.length),
  ];
  return (
      <div className="card p-6">
        <h3 className="text-lg font-semibold tracking-tight">Measured: more workers, how much faster?</h3>
        <p className="mb-3 text-sm text-muted">Saturated throughput against one worker (one run per point). Balanced assignment places the heaviest instruments first on the least loaded worker.</p>
        <LineChart series={series} height={300} xticks={[1, 2, 3, 4, 5]} fmtX={(v) => String(v)} fmtY={(v) => String(+v.toFixed(1)) + "×"} yMin={0} yMax={6} xlabel="worker threads (each pinned to its own core)" tipTitle={(x) => `${x} worker${x > 1 ? "s" : ""}`} />
        <Note>The busiest instrument holds 15.9% of all trades and its trades must stay in order on one worker, so sharding by instrument alone cannot exceed about 6.3×. Repeated runs of the balanced setting reached 3.5 to 4.5× at 5 workers.</Note>
      </div>
  );
}
