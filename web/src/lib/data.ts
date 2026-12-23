import raw from "@/data/results.json";

export type MemoryRow = { kvHeads: number; format: string; bytes: number; r2Vol: number; r2Gap: number; params: number };
export type CliffRow = { pattern: string; method: string; instruments: number; bytes: number; p50: number; p99: number };
export type BurstRow = { load: number; conflation: "off" | "on"; dropped: number; p50: number; p99: number; stale: number; reps: number };
export type ScaleRow = { assign: string; workers: number; sat_trades_per_s: number; speedup: number; efficiency: number; imbalance: number; step_p50_ns: number };
export type EvictionRun = { r2_vol: number; r2_gap: number };

export type Study = { day: string[]; rows: Record<string, unknown>[] } | null;

export const results = raw as unknown as {
  context: { transformer: Study; gru: Study };
  memory: MemoryRow[];
  burst: BurstRow[];
  cliff: CliffRow[];
  eviction: { chunks: number; runs: Record<string, EvictionRun> };
  conflation: { chunks: number; groups: Record<string, { dropped_pct: number; r2_vol: number; r2_gap: number; cost_vol_95: [number, number]; cost_gap_95: [number, number] }> };
  scaling: Record<string, string | number>[];
  scalingAll: ScaleRow[];
  queue: Record<string, string | number>[];
  falseSharing: Record<string, string | number>[];
  overhead: Record<string, string | number>[];
};

export const fmtNs = (v: number) =>
  v >= 1e9 ? (v / 1e9).toFixed(2) + " s" : v >= 1e6 ? (v / 1e6).toFixed(v >= 1e8 ? 0 : 1) + " ms" : v >= 1e3 ? (v / 1e3).toFixed(v >= 1e5 ? 0 : 1) + " µs" : Math.round(v) + " ns";
export const fmtN = (v: number) => (v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : v >= 1e3 ? (v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + "k" : String(Math.round(v * 10) / 10));
export const fmtBytes = (v: number) => (v >= 1048576 ? (v / 1048576).toFixed(1) + " MiB" : v >= 1024 ? (v / 1024).toFixed(v >= 10240 ? 0 : 1) + " KiB" : Math.round(v) + " B");

// The ordinary fp32 cache and the smallest measured cache, used by the headline numbers.
export const baseline = results.memory.find((m) => m.kvHeads === 4 && m.format === "fp32")!;
export const smallest = results.memory.reduce((a, b) => (b.bytes < a.bytes ? b : a));
export const memoryLabel = (m: MemoryRow) => `${m.kvHeads === 4 ? "Ordinary" : m.kvHeads + " shared key/value head" + (m.kvHeads > 1 ? "s" : "")}, ${m.format}`;
