"""Accuracy of each cache format on the test day: stream the same chunks through the C++ engine and score them.

  python eval_cache.py --tool PATH/nc_eval_stream [--models DIR] [--events DIR] [--chunks 4000]

Uses the same chunks (same seed) as evaluate.py, scores positions 127 and later, and writes cache_results.json.
"""
import argparse
import json
import os
import struct
import subprocess
import tempfile

import numpy as np
import torch

from nc_model import data, events as ev, tokens as tk
from nc_model.metrics import corr, r2
from nc_model.model import build

SEQ_LEN, EVAL_FROM = 256, 127
FORMATS = ["fp32", "int8head", "int8token"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--models", default="/root/nc-models")
    ap.add_argument("--events", default=os.environ.get("NC_EVENTS", "/root/ev_full"))
    ap.add_argument("--chunks", type=int, default=4000)
    a = ap.parse_args()
    with open(os.path.join(a.models, "meta.json")) as f:
        m = json.load(f)
    buckets = tk.Buckets(np.array(m["ret_edges"]), np.array(m["size_edges"]), np.array(m["dt_edges"]))
    y_mean, y_std = np.array(m["y_mean"]), np.array(m["y_std"])
    files = data.usable(ev.list_files(a.events, data.TEST_DAYS), SEQ_LEN)
    toks, y, _, _ = data.sample(files, buckets, a.chunks, SEQ_LEN, np.random.default_rng(2024))
    y = y[:, EVAL_FROM:]

    model = build("transformer")
    model.load_state_dict(torch.load(os.path.join(a.models, "transformer.pt"), map_location="cpu"))
    model.eval()
    with torch.no_grad():
        py = np.concatenate([model(torch.from_numpy(toks[i:i + 250])).numpy() for i in range(0, len(toks), 250)])

    results = {}

    def score(name, pred_std):
        p = pred_std[:, EVAL_FROM:] * y_std + y_mean
        results[name] = {"r2_vol": r2(y[..., 0].ravel(), p[..., 0].ravel()), "r2_gap": r2(y[..., 1].ravel(), p[..., 1].ravel()),
                         "corr_vol": corr(y[..., 0].ravel(), p[..., 0].ravel()), "corr_gap": corr(y[..., 1].ravel(), p[..., 1].ravel())}
        return p

    score("pytorch fp32", py)
    ref_p = None
    with tempfile.TemporaryDirectory() as d:
        tok_path = os.path.join(d, "tokens.bin")
        with open(tok_path, "wb") as f:
            f.write(b"NCTOKENS" + struct.pack("<II", toks.shape[0], toks.shape[1]))
            f.write(np.ascontiguousarray(toks, dtype=np.uint8).tobytes())
        for fmt in FORMATS:
            out_path = os.path.join(d, fmt + ".bin")
            r = subprocess.run([a.tool, os.path.join(a.models, "transformer.ncw"), tok_path, fmt, out_path], capture_output=True, text=True)
            print(r.stdout.strip(), r.stderr.strip())
            out = np.fromfile(out_path, dtype="<f4").reshape(toks.shape[0], toks.shape[1], 2)
            p = score("cache " + fmt, out)
            results["cache " + fmt]["bytes_line"] = r.stdout.strip()
            if fmt == "fp32":
                ref_p = out[:, EVAL_FROM:]
                results[f"cache {fmt}"]["max_abs_diff_vs_pytorch"] = float(np.abs(out - py).max())
            else:
                dd = np.abs(out[:, EVAL_FROM:] - ref_p)
                results["cache " + fmt]["mean_abs_diff_vs_fp32_cache"] = float(dd.mean())
                results["cache " + fmt]["p99_abs_diff_vs_fp32_cache"] = float(np.quantile(dd, 0.99))
                results["cache " + fmt]["max_abs_diff_vs_fp32_cache"] = float(dd.max())
    with open(os.path.join(a.models, "cache_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"\n{'':22s} {'R2 vol':>8s} {'R2 gap':>8s}   drift vs fp32 cache (standardised units): mean / p99 / max")
    for k, v in results.items():
        extra = ""
        if "mean_abs_diff_vs_fp32_cache" in v:
            extra = f"   {v['mean_abs_diff_vs_fp32_cache']:.2e} / {v['p99_abs_diff_vs_fp32_cache']:.2e} / {v['max_abs_diff_vs_fp32_cache']:.2e}"
        print(f"{k:22s} {v['r2_vol']:8.4f} {v['r2_gap']:8.4f}{extra}")


if __name__ == "__main__":
    main()
