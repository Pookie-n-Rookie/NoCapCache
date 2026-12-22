"""Prediction quality against cache size, for several eviction policies, on the held-out test day.

  python study.py [--models DIR] [--events DIR] [--chunks N] [--budgets 128,96,...] [--small W=DIR ...] [--out FILE]

Same chunks and scoring as evaluate.py (positions 127 and later of 256-trade chunks, R-squared of the two targets).
For every budget and policy the big model (window 128) is streamed through a cache that holds at most `budget` trades.
`--small 64=/root/nc-models-w64` adds a model trained from scratch with a window of 64, which is what you would do
instead of evicting: it uses the same cache size and plain recency.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "01-model", "training-python"))

import evict_sim as es  # noqa: E402
from nc_model import data, events as ev, tokens as tk  # noqa: E402
from nc_model.metrics import r2  # noqa: E402
from nc_model.model import build  # noqa: E402

SEQ_LEN, EVAL_FROM = 256, 127


def load_model(path, window):
    m = build("transformer", window=window)
    m.load_state_dict(torch.load(os.path.join(path, "transformer.pt"), map_location="cpu"))
    m.eval()
    return m


def sse_parts(y, p):
    """Per-chunk sums for a bootstrap: (sum sq err, sum y, sum y^2, count) for one target. y, p: (chunks, positions)."""
    return ((y - p) ** 2).sum(1), y.sum(1), (y ** 2).sum(1), np.full(len(y), y.shape[1], dtype=float)


def boot_diff(y, pa, pb, rng, n_boot=300):
    """95% interval of R2(a) - R2(b), resampling chunks. y, pa, pb: (chunks, positions)."""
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
    ap.add_argument("--models", default="/root/nc-models")
    ap.add_argument("--events", default=os.environ.get("NC_EVENTS", "/root/ev_full"))
    ap.add_argument("--chunks", type=int, default=2000)
    ap.add_argument("--budgets", default="128,96,64,48,32,16")
    ap.add_argument("--policies", default=",".join(es.POLICIES))
    ap.add_argument("--small", action="append", default=[], help="WINDOW=DIR of a model trained with that window")
    ap.add_argument("--out", default="/root/nc-models/eviction_results.json")
    ap.add_argument("--batch", type=int, default=500)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NC_THREADS", "4")))

    with open(os.path.join(a.models, "meta.json")) as f:
        m = json.load(f)
    buckets = tk.Buckets(np.array(m["ret_edges"]), np.array(m["size_edges"]), np.array(m["dt_edges"]))
    y_mean, y_std = np.array(m["y_mean"]), np.array(m["y_std"])
    files = data.usable(ev.list_files(a.events, data.TEST_DAYS), SEQ_LEN)
    toks, y, b, which = data.sample(files, buckets, a.chunks, SEQ_LEN, np.random.default_rng(2024))
    y = y[:, EVAL_FROM:]
    rng = np.random.default_rng(5)
    model = load_model(a.models, 128)

    def to_raw(p):
        return p[:, EVAL_FROM:] * y_std + y_mean

    results = {"chunks": a.chunks, "positions_per_chunk": int(y.shape[1]), "runs": {}}

    def score(name, pred_raw, ref=None):
        r = {"r2_vol": r2(y[..., 0].ravel(), pred_raw[..., 0].ravel()), "r2_gap": r2(y[..., 1].ravel(), pred_raw[..., 1].ravel())}
        if ref is not None:
            r["vs_recent_vol_95"] = boot_diff(y[..., 0], pred_raw[..., 0], ref[..., 0], rng)
            r["vs_recent_gap_95"] = boot_diff(y[..., 1], pred_raw[..., 1], ref[..., 1], rng)
        results["runs"][name] = r
        return r

    tt = torch.from_numpy(toks)
    with torch.no_grad():
        full = to_raw(np.concatenate([model(tt[i:i + 250]).numpy() for i in range(0, a.chunks, 250)]))
    score("full cache (128)", full)
    print(f"full cache: vol {results['runs']['full cache (128)']['r2_vol']:.4f} gap {results['runs']['full cache (128)']['r2_gap']:.4f}", flush=True)

    # persistence baseline, fitted on training days only, for reference
    train_files = data.usable(ev.list_files(a.events, data.TRAIN_DAYS), SEQ_LEN)
    _, ytr, btr, _ = data.sample(train_files, buckets, 4000, SEQ_LEN, np.random.default_rng(7))
    X = np.concatenate([btr[:, EVAL_FROM:].reshape(-1, 2), np.ones((ytr[:, EVAL_FROM:].reshape(-1, 2).shape[0], 1))], axis=1)
    coef = np.linalg.lstsq(X, ytr[:, EVAL_FROM:].reshape(-1, 2), rcond=None)[0]
    _, _, bte, _ = data.sample(files, buckets, a.chunks, SEQ_LEN, np.random.default_rng(2024))
    base = np.concatenate([bte[:, EVAL_FROM:], np.ones(bte[:, EVAL_FROM:].shape[:2] + (1,))], axis=2) @ coef
    score("persistence baseline", base)

    budgets = [int(x) for x in a.budgets.split(",")]
    policies = a.policies.split(",")
    recent_cache = {}
    for K in budgets:
        for pol in ["recent"] + [p for p in policies if p != "recent"]:
            t0 = time.time()
            outs, ev_n = [], 0
            for i in range(0, a.chunks, a.batch):
                o, st = es.simulate(model, tt[i:i + a.batch], K, pol, seed=1)
                outs.append(o.numpy())
                ev_n += st["evictions"]
            p = to_raw(np.concatenate(outs))
            if pol == "recent":
                recent_cache[K] = p
            r = score(f"{pol} @ {K}", p, None if pol == "recent" else recent_cache[K])
            print(f"budget {K:3d} {pol:10s} vol {r['r2_vol']:.4f} gap {r['r2_gap']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    for spec in a.small:
        w, path = spec.split("=")
        w = int(w)
        small = load_model(path, w)
        with torch.no_grad():
            p = to_raw(np.concatenate([small(tt[i:i + 250]).numpy() for i in range(0, a.chunks, 250)]))
        ref = recent_cache.get(w)
        r = score(f"trained at window {w}", p, ref)
        print(f"trained at window {w}: vol {r['r2_vol']:.4f} gap {r['r2_gap']:.4f}", flush=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
