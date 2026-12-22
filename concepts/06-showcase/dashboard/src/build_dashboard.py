"""Builds dashboard.html: one self-contained page (no server, no network) from measured results kept in the repository.

  python build_dashboard.py [--out dashboard.html] [--metrics metrics_stream.jsonl]

Inputs: the live metrics stream (JSON lines written by the engine), the cache-cliff CSV, the burst CSV and the
grouped-attention results. Every number on the page comes from those files; nothing is typed in here.
The page can also load another metrics stream from disk with its file picker.
"""
import argparse
import csv
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CLIFF = os.path.join(ROOT, "concepts", "05-benchmarks", "cache-cliff", "cliff_results.csv")
BURST = os.path.join(ROOT, "concepts", "04-burst-handling", "staleness", "burst_results.csv")
GQA = os.path.join(ROOT, "concepts", "02-cache-methods", "gqa", "gqa_results.json")

FORMAT_NAMES = {"fp32": "fp32", "int8head": "int8 per head", "int8token": "int8 per token"}


def read_cliff(path=CLIFF):
    with open(path, newline="", encoding="utf-8") as f:
        return [{"pattern": r["pattern"], "method": r["method"], "instruments": int(r["instruments"]),
                 "p50_ns": float(r["p50_ns"]), "p99_ns": float(r["p99_ns"])} for r in csv.DictReader(f)]


def read_burst(path=BURST):
    """Median over repetitions for every (load, conflation)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for load in sorted({float(r["load"]) for r in rows}):
        for conf in ("off", "on"):
            sel = [r for r in rows if float(r["load"]) == load and r["conflation"] == conf]
            if not sel:
                continue
            med = lambda k: statistics.median(float(r[k]) for r in sel)  # noqa: E731
            out.append({"load": load, "conflation": conf, "reps": len(sel), "dropped_pct": med("dropped_pct"), "p50_ns": med("lat_p50_ns"),
                        "p99_ns": med("lat_p99_ns"), "stale_pct": med("stale_answers_pct")})
    return out


def read_memory(path=GQA):
    """One row per (key/value heads, cache format): bytes per instrument from the engine's own report, and the quality score."""
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    out = []
    for r in rows:
        if not r["method"].startswith("cache "):
            continue
        m = re.search(r"cache (\d+) bytes per instrument", r["tool_line"])
        if not m:
            raise ValueError("no byte count in " + r["tool_line"])
        fmt = FORMAT_NAMES[r["method"].split(" ", 1)[1]]
        heads = "ordinary" if r["kv_heads"] == 4 else f"{r['kv_heads']} shared key/value head" + ("s" if r["kv_heads"] > 1 else "")
        out.append({"label": f"{heads}, {fmt}", "bytes": int(m.group(1)), "kv_heads": r["kv_heads"], "format": fmt,
                    "note": f"R² {r['r2_vol']:.4f} / {r['r2_gap']:.4f}"})
    # with one key/value head the two int8 formats are the same cache: show it once
    seen, uniq = set(), []
    for r in out:
        key = (r["kv_heads"], r["bytes"]) if r["kv_heads"] == 1 and r["format"] != "fp32" else (r["label"],)
        if key in seen:
            continue
        seen.add(key)
        if r["kv_heads"] == 1 and r["format"] != "fp32":
            r = dict(r, label="1 shared key/value head, int8")
        uniq.append(r)
    return uniq


def read_metrics(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    for i, line in enumerate(text.splitlines()):
        if line.strip():
            json.loads(line)  # refuse a broken stream rather than ship a page that cannot read it
    return text


def headline_stats(memory, cliff, burst):
    ordinary = next(r for r in memory if r["kv_heads"] == 4 and r["format"] == "fp32")["bytes"]
    smallest = min(memory, key=lambda r: r["bytes"])
    fp = {r["instruments"]: r["p50_ns"] for r in cliff if r["pattern"] == "rr" and r["method"] == "fp32"}
    at = lambda load, conf: next(r for r in burst if r["load"] == load and r["conflation"] == conf)  # noqa: E731
    hi = max(r["load"] for r in burst if r["load"] <= 1.0)
    off, on = at(hi, "off"), at(hi, "on")
    fmt_ns = lambda v: f"{v / 1000:.1f} µs" if v < 1e6 else f"{v / 1e6:.1f} ms"  # noqa: E731
    return [
        [f"{smallest['bytes']:,} B", f"per instrument at the smallest setting, {ordinary / smallest['bytes']:.1f}x less than the ordinary fp32 cache ({ordinary:,} B)"],
        [f"{1073741824 // smallest['bytes']:,}", "instruments per GiB at that setting"],
        [fmt_ns(fp[1]), "median time to answer one trade, one instrument, fp32 cache"],
        [fmt_ns(fp[128]), "the same with 128 instruments taking turns (fast memory overflows)"],
        [f"{fmt_ns(off['p99_ns'])} to {fmt_ns(on['p99_ns'])}", f"99th percentile at load {hi:.1f} with conflation off, then on"],
        [f"{off['stale_pct']:.0f}% to {on['stale_pct']:.0f}%", f"answers already out of date at load {hi:.1f}, conflation off then on"],
    ]


def build(metrics_path, out_path):
    memory, cliff, burst = read_memory(), read_cliff(), read_burst()
    data = {"stats": headline_stats(memory, cliff, burst), "memory": memory, "cliff": cliff, "burst": burst, "metrics": read_metrics(metrics_path)}
    with open(os.path.join(HERE, "template.html"), encoding="utf-8") as f:
        page = f.read()
    if page.count("/*DATA*/null") != 1:
        raise ValueError("template has no single data slot")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*DATA*/null", blob)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "dashboard.html"))
    ap.add_argument("--metrics", default=os.path.join(HERE, "..", "metrics_stream.jsonl"))
    a = ap.parse_args()
    d = build(a.metrics, a.out)
    print(f"wrote {os.path.abspath(a.out)}: {len(d['metrics'].splitlines())} metric lines, {len(d['cliff'])} cliff rows, {len(d['burst'])} burst rows")
    for s in d["stats"]:
        print("  ", s[0], "-", s[1])


if __name__ == "__main__":
    main()
