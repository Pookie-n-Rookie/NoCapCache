"""Prediction quality and cache size when query heads share keys and values (grouped-query attention).

  python gqa_study.py --tool PATH/nc_eval_stream --variant 4=/root/nc-models --variant 2=/root/nc-models-kv2 \
                      --variant 1=/root/nc-models-kv1 [--chunks 4000] [--out FILE]

Every variant (KV_HEADS=DIR) is scored on the same held-out test-day chunks as the other studies (positions 127 and
later of 256-trade chunks, R-squared of the two targets), three ways: PyTorch with no cache, and the C++ engine
streaming with an fp32, per-head int8 and per-token int8 cache. Each result is compared with the ordinary model
(the variant with the most key/value heads) in fp32, on the same chunks, with a 95% interval from resampling chunks.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "01-model", "training-python"))

from nc_model import data, events as ev, tokens as tk  # noqa: E402
from nc_model.metrics import r2  # noqa: E402
from nc_model.model import build, kv_heads_of_state  # noqa: E402

SEQ_LEN, EVAL_FROM = 256, 127
FORMATS = ["fp32", "int8head", "int8token"]


def paired_boot(y, pa, pb, rng, n_boot=500):
    """95% interval of R2(a) - R2(b) over chunks resampled with replacement. y, pa, pb: (chunks, positions)."""
    sa, sb = ((y - pa) ** 2).sum(1), ((y - pb) ** 2).sum(1)
    s1, s2, cnt = y.sum(1), (y ** 2).sum(1), np.full(len(y), y.shape[1], dtype=float)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        n, t1, t2 = cnt[i].sum(), s1[i].sum(), s2[i].sum()
        sst = t2 - t1 * t1 / n
        out.append((1 - sa[i].sum() / sst) - (1 - sb[i].sum() / sst))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--variant", action="append", required=True, help="KV_HEADS=DIR holding transformer.pt and transformer.ncw")
    ap.add_argument("--events", default=os.environ.get("NC_EVENTS", "/root/ev_full"))
    ap.add_argument("--chunks", type=int, default=4000)
    ap.add_argument("--out", default="gqa_results.json")
    a = ap.parse_args()
    variants = sorted((tuple(v.split("=", 1)) for v in a.variant), key=lambda kv: -int(kv[0]))
    base_dir = variants[0][1]
    with open(os.path.join(base_dir, "meta.json")) as f:
        m = json.load(f)
    buckets = tk.Buckets(np.array(m["ret_edges"]), np.array(m["size_edges"]), np.array(m["dt_edges"]))
    y_mean, y_std = np.array(m["y_mean"]), np.array(m["y_std"])
    files = data.usable(ev.list_files(a.events, data.TEST_DAYS), SEQ_LEN)
    toks, y, _, _ = data.sample(files, buckets, a.chunks, SEQ_LEN, np.random.default_rng(2024))
    y = y[:, EVAL_FROM:]
    rng = np.random.default_rng(5)

    def raw(p_std):
        return p_std[:, EVAL_FROM:] * y_std + y_mean

    preds, results = {}, {}
    with tempfile.TemporaryDirectory() as d:
        tok_path = os.path.join(d, "tokens.bin")
        with open(tok_path, "wb") as f:
            f.write(b"NCTOKENS" + struct.pack("<II", toks.shape[0], toks.shape[1]))
            f.write(np.ascontiguousarray(toks, dtype=np.uint8).tobytes())
        for kv, path in variants:
            state = torch.load(os.path.join(path, "transformer.pt"), map_location="cpu")
            assert kv_heads_of_state(state) == int(kv), f"{path} has {kv_heads_of_state(state)} key/value heads, not {kv}"
            model = build("transformer", kv_heads=int(kv))
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                py = np.concatenate([model(torch.from_numpy(toks[i:i + 250])).numpy() for i in range(0, len(toks), 250)])
            preds[(kv, "pytorch fp32")] = raw(py)
            for fmt in FORMATS:
                out_path = os.path.join(d, f"{kv}_{fmt}.bin")
                r = subprocess.run([a.tool, os.path.join(path, "transformer.ncw"), tok_path, fmt, out_path], capture_output=True, text=True)
                if r.returncode:
                    sys.exit(f"{a.tool} failed on {path}: {r.stderr.strip()}")
                results[(kv, f"cache {fmt}")] = r.stdout.strip()
                preds[(kv, f"cache {fmt}")] = raw(np.fromfile(out_path, dtype="<f4").reshape(toks.shape[0], toks.shape[1], 2))
            n_params = sum(p.numel() for p in model.parameters())
            results[(kv, "params")] = n_params

    base = preds[(variants[0][0], "pytorch fp32")]
    rows = []
    for (kv, name), p in preds.items():
        row = {"kv_heads": int(kv), "method": name, "r2_vol": r2(y[..., 0].ravel(), p[..., 0].ravel()),
               "r2_gap": r2(y[..., 1].ravel(), p[..., 1].ravel()), "tool_line": results.get((kv, name), ""),
               "params": results[(kv, "params")]}
        for t, tn in enumerate(("vol", "gap")):
            lo, hi = paired_boot(y[..., t], p[..., t], base[..., t], rng)
            row[f"diff_{tn}_lo"], row[f"diff_{tn}_hi"] = lo, hi
        rows.append(row)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"chunks": int(len(toks)), "rows": rows}, f, indent=1)
    print(f"{'kv heads':>8s} {'method':14s} {'R2 vol':>8s} {'R2 gap':>8s}  vs ordinary fp32, vol            gap")
    for r in rows:
        print(f"{r['kv_heads']:8d} {r['method']:14s} {r['r2_vol']:8.4f} {r['r2_gap']:8.4f}  "
              f"[{r['diff_vol_lo']:+.4f},{r['diff_vol_hi']:+.4f}]  [{r['diff_gap_lo']:+.4f},{r['diff_gap_hi']:+.4f}]")


if __name__ == "__main__":
    main()
