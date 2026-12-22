"""Evaluate on the held-out test day.

Compares the transformer, the GRU, a persistence baseline (a linear fit on the realised volatility and trade
gap over the previous 20 trades) and a mean-only predictor. Metrics are measured only at positions with a full
128-token window. Usage: python evaluate.py [--models DIR] [--events DIR] [--chunks N]
"""
import argparse
import json
import os

import numpy as np
import torch

from nc_model import data, events as ev, tokens as tk
from nc_model.metrics import corr, r2
from nc_model.model import build

SEQ_LEN = 256
EVAL_FROM = 127
TARGETS = ["volatility (next 20 trades)", "trade gap (next 20 trades)"]


@torch.no_grad()
def predict(model, toks, y_mean, y_std, batch=256):
    model.eval()
    out = np.concatenate([model(torch.from_numpy(toks[i:i + batch])).numpy() for i in range(0, len(toks), batch)])
    return out * y_std + y_mean  # back to the raw log scale of the targets


def bootstrap_diff(y, p_a, p_b, rng, n_boot=400):
    """R2(a) - R2(b) with a bootstrap over chunks. y, p_a, p_b: (chunks, positions)."""
    sa = ((y - p_a) ** 2).sum(1)
    sb = ((y - p_b) ** 2).sum(1)
    s1, s2, cnt = y.sum(1), (y ** 2).sum(1), np.full(len(y), y.shape[1], dtype=float)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        n, t1, t2 = cnt[i].sum(), s1[i].sum(), s2[i].sum()
        sst = t2 - t1 * t1 / n
        diffs.append((1 - sa[i].sum() / sst) - (1 - sb[i].sum() / sst))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="/root/nc-models")
    ap.add_argument("--events", default=os.environ.get("NC_EVENTS", "/root/ev_full"))
    ap.add_argument("--chunks", type=int, default=4000)
    args = ap.parse_args()

    with open(os.path.join(args.models, "meta.json")) as f:
        m = json.load(f)
    buckets = tk.Buckets(np.array(m["ret_edges"]), np.array(m["size_edges"]), np.array(m["dt_edges"]))
    y_mean, y_std = np.array(m["y_mean"]), np.array(m["y_std"])

    train_files = data.usable(ev.list_files(args.events, data.TRAIN_DAYS), SEQ_LEN)
    test_files = data.usable(ev.list_files(args.events, data.TEST_DAYS), SEQ_LEN)
    print(f"test files {len(test_files)} (a different day from every training file)", flush=True)

    # persistence baseline: fit on training data only
    _, ytr, btr, _ = data.sample(train_files, buckets, 4000, SEQ_LEN, np.random.default_rng(7))
    X = np.concatenate([btr[:, EVAL_FROM:].reshape(-1, 2), np.ones((ytr[:, EVAL_FROM:].reshape(-1, 2).shape[0], 1))], axis=1)
    coef = np.linalg.lstsq(X, ytr[:, EVAL_FROM:].reshape(-1, 2), rcond=None)[0]
    train_mean = ytr[:, EVAL_FROM:].reshape(-1, 2).mean(0)

    toks, y, b, which = data.sample(test_files, buckets, args.chunks, SEQ_LEN, np.random.default_rng(2024))
    y = y[:, EVAL_FROM:]
    base = np.concatenate([b[:, EVAL_FROM:], np.ones(b[:, EVAL_FROM:].shape[:2] + (1,))], axis=2) @ coef
    preds = {"persistence baseline": base, "mean only": np.broadcast_to(train_mean, y.shape)}
    for kind in ("transformer", "gru"):
        model = build(kind)
        model.load_state_dict(torch.load(os.path.join(args.models, f"{kind}.pt"), map_location="cpu"))
        preds[kind] = predict(model, toks, y_mean, y_std)[:, EVAL_FROM:]

    counts = np.array([f.count for f in test_files])
    lo, hi = np.quantile(counts, [1 / 3, 2 / 3])
    chunk_counts = counts[which]
    groups = {"all instruments": np.ones(len(which), bool),
              f"quiet (under {int(lo)} trades that day)": chunk_counts < lo,
              "middle": (chunk_counts >= lo) & (chunk_counts < hi),
              f"busy (over {int(hi)} trades that day)": chunk_counts >= hi}

    results = {"chunks": int(args.chunks), "positions_per_chunk": int(y.shape[1]), "targets": TARGETS, "groups": {}}
    for gname, mask in groups.items():
        results["groups"][gname] = {"chunks": int(mask.sum()), "models": {}}
        for pname, p in preds.items():
            r = {TARGETS[k]: {"r2": r2(y[mask][..., k].ravel(), p[mask][..., k].ravel()),
                              "corr": corr(y[mask][..., k].ravel(), p[mask][..., k].ravel())} for k in range(2)}
            results["groups"][gname]["models"][pname] = r
    rng = np.random.default_rng(5)
    results["bootstrap_r2_difference_95pct"] = {}
    for a, bn in (("transformer", "persistence baseline"), ("gru", "persistence baseline"), ("transformer", "gru")):
        results["bootstrap_r2_difference_95pct"][f"{a} minus {bn}"] = {
            TARGETS[k]: bootstrap_diff(y[..., k], preds[a][..., k], preds[bn][..., k], rng) for k in range(2)}

    with open(os.path.join(args.models, "results.json"), "w") as f:
        json.dump(results, f, indent=1)

    print(f"\nR-squared on the test day ({args.chunks} chunks x {y.shape[1]} positions):")
    for gname, g in results["groups"].items():
        print(f"\n  {gname} ({g['chunks']} chunks)")
        print(f"    {'':24s} {'volatility':>12s} {'trade gap':>12s}")
        for pname, r in g["models"].items():
            print(f"    {pname:24s} {r[TARGETS[0]]['r2']:12.4f} {r[TARGETS[1]]['r2']:12.4f}")
    print("\n  95% bootstrap interval of the R-squared difference (volatility, trade gap):")
    for k, v in results["bootstrap_r2_difference_95pct"].items():
        print(f"    {k:38s} vol [{v[TARGETS[0]][0]:+.4f}, {v[TARGETS[0]][1]:+.4f}]   gap [{v[TARGETS[1]][0]:+.4f}, {v[TARGETS[1]][1]:+.4f}]")


if __name__ == "__main__":
    main()
