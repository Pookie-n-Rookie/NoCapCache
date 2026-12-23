// Copies the project's measured results into the site. Nothing is typed in by hand: every number on the page comes from
// these files. Run automatically before dev and build.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, "..", "..");
const C = (...p) => path.join(repo, "concepts", ...p);

function parseCsv(text) {
  const rows = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const cells = [];
    let cur = "", q = false;
    for (const ch of line) {
      if (ch === '"') q = !q;
      else if (ch === "," && !q) cells.push(cur), (cur = "");
      else cur += ch;
    }
    cells.push(cur);
    rows.push(cells);
  }
  const head = rows.shift();
  return rows.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] === "" || isNaN(Number(r[i])) ? r[i] : Number(r[i])])));
}
const csv = (...p) => parseCsv(fs.readFileSync(C(...p), "utf8"));
const json = (...p) => JSON.parse(fs.readFileSync(C(...p), "utf8"));
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };

// cache memory per instrument: the engine's own byte counts
const FORMAT = { fp32: "fp32", int8head: "int8 per head", int8token: "int8 per token" };
const gqa = json("02-cache-methods", "gqa", "gqa_results.json");
const memory = [];
for (const r of gqa.rows) {
  if (!r.method.startsWith("cache ")) continue;
  const bytes = Number(/cache (\d+) bytes per instrument/.exec(r.tool_line)?.[1]);
  if (!bytes) throw new Error("no byte count in " + r.tool_line);
  memory.push({ kvHeads: r.kv_heads, format: FORMAT[r.method.slice(6)], bytes, r2Vol: r2(r.r2_vol), r2Gap: r2(r.r2_gap), params: r.params });
}
function r2(x) { return Math.round(x * 1e4) / 1e4; }

// bursts: median over repetitions
const burstRaw = csv("04-burst-handling", "staleness", "burst_results.csv");
const burst = [];
for (const load of [...new Set(burstRaw.map((r) => r.load))].sort((a, b) => a - b))
  for (const conflation of ["off", "on"]) {
    const sel = burstRaw.filter((r) => r.load === load && r.conflation === conflation);
    const m = (k) => median(sel.map((r) => r[k]));
    burst.push({ load, conflation, dropped: m("dropped_pct"), p50: m("lat_p50_ns"), p99: m("lat_p99_ns"), stale: m("stale_answers_pct"), reps: sel.length });
  }

// longer-history study: absent until that model has been compared
const study = (name) => (fs.existsSync(C("01-model", "training-python", name)) ? json("01-model", "training-python", name) : null);

const out = {
  context: { transformer: study("context_results.json"), gru: study("context_gru_results.json") },
  memory,
  burst,
  cliff: csv("05-benchmarks", "cache-cliff", "cliff_results.csv").map((r) => ({ pattern: r.pattern, method: r.method, instruments: r.instruments, bytes: r.bytes_per_instrument, p50: r.p50_ns, p99: r.p99_ns })),
  eviction: json("02-cache-methods", "eviction", "eviction_results.json"),
  conflation: json("04-burst-handling", "conflation", "conflation_results.json"),
  scaling: csv("05-benchmarks", "core-scaling", "scale_repeats_balanced.csv"),
  scalingAll: [...csv("05-benchmarks", "core-scaling", "scale_fp32.csv")],
  queue: csv("05-benchmarks", "queue-compare", "queue_results.csv"),
  falseSharing: csv("03-concurrency", "false-sharing", "fs_results.csv"),
  overhead: csv("06-showcase", "metrics-stream", "metrics_overhead.csv"),
};

fs.mkdirSync(path.join(here, "..", "src", "data"), { recursive: true });
fs.writeFileSync(path.join(here, "..", "src", "data", "results.json"), JSON.stringify(out));
fs.mkdirSync(path.join(here, "..", "public", "data"), { recursive: true });
fs.copyFileSync(C("06-showcase", "dashboard", "metrics_stream.jsonl"), path.join(here, "..", "public", "data", "metrics_stream.jsonl"));
console.log(`synced: ${memory.length} memory rows, ${burst.length} burst rows, ${out.cliff.length} cliff rows`);
