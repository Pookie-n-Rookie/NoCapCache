"use client";
import { useMemo, useState } from "react";
import { results } from "@/lib/data";
import { LineChart } from "./Chart";
import { Note, Seg } from "./ui";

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
