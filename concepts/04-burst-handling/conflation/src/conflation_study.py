"""What conflation costs in prediction quality.

  python conflation_study.py [--models DIR] [--events DIR] [--chunks N] [--groups 1,2,3,4,8] [--out FILE]

A conflating worker that finds g trades of an instrument waiting processes only the newest of them. Streamed over a
stretch of trades, that means the model sees every g-th trade (the last of each group of g) and never the others. Here
that is simulated exactly: from each long chunk of the test day keep the trades at positions g-1, 2g-1, ..., run the
ordinary model on the kept trades only, and score its answers against the targets of those same trades. g = 1 is no
conflation. All g use the same chunks, so the scores are comparable.

Tokens are fed as they are: the time-gap token of a kept trade still measures the gap since the trade just before it in the
original stream, not since the previous kept trade. A real conflator could merge that; this is the plain version.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "01-model", "training-python"))

from nc_model import data, events as ev, tokens as tk  # noqa: E402
from nc_model.metrics import r2  # noqa: E402
from nc_model.model import build  # noqa: E402

WINDOW = 128
SCORE_FROM = 127  # position in the kept sequence from which the full window is in use


def scored_positions(seq_len, g):
    """Original positions of the trades whose answers are scored when every g-th trade is kept."""
    return np.arange(g - 1, seq_len, g)[SCORE_FROM:]


def keep_every(toks, y, g):
    """Last trade of each group of g. toks (n, L, 4), y (n, L, 2) -> tokens and targets of the kept trades."""
    idx = np.arange(g - 1, toks.shape[1], g)
    return toks[:, idx], y[:, idx]


def score_after_conflation(model, toks, y, g, batch):
    kt, ky = keep_every(toks, y, g)
    out = []
    with torch.no_grad():
        for i in range(0, len(kt), batch):
            out.append(model(torch.from_numpy(kt[i:i + batch])).numpy())
    p = np.concatenate(out)
    return p[:, SCORE_FROM:], ky[:, SCORE_FROM:]


def boot_r2_diff(y, pa, pb, rng, n_boot=300):
    """95% interval of R2(a) - R2(b) on one target, resampling chunks. Arrays are (chunks, positions)."""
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
    ap.add_argument("--chunks", type=int, default=800)
    ap.add_argument("--groups", default="1,2,3,4,8")
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--out", default="/root/nc-models/conflation_results.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NC_THREADS", "4")))
    groups = [int(x) for x in a.groups.split(",")]
    seq_len = WINDOW * max(groups) + WINDOW  # long enough that even the largest g leaves a full window to score

    with open(os.path.join(a.models, "meta.json")) as f:
        m = json.load(f)
    buckets = tk.Buckets(np.array(m["ret_edges"]), np.array(m["size_edges"]), np.array(m["dt_edges"]))
    y_mean, y_std = np.array(m["y_mean"]), np.array(m["y_std"])
    model = build("transformer", window=WINDOW)
    model.load_state_dict(torch.load(os.path.join(a.models, "transformer.pt"), map_location="cpu"))
    model.eval()
    files = data.usable(ev.list_files(a.events, data.TEST_DAYS), seq_len)
    toks, y, _, _ = data.sample(files, buckets, a.chunks, seq_len, np.random.default_rng(2024))
    rng = np.random.default_rng(5)

    res = {"chunks": a.chunks, "chunk_length": seq_len, "groups": {}}
    # The reference: the ordinary model on every trade (no conflation), answers for all positions.
    with torch.no_grad():
        full = np.concatenate([model(torch.from_numpy(toks[i:i + a.batch])).numpy() for i in range(0, a.chunks, a.batch)]) * y_std + y_mean
    for g in groups:
        p, _ = score_after_conflation(model, toks, y, g, a.batch)
        p = p * y_std + y_mean
        sel = scored_positions(seq_len, g)  # original positions of the trades scored
        ky, pf = y[:, sel], full[:, sel]                    # same trades, same targets, answered from the full history
        r = {
            "dropped_pct": 100.0 * (1 - 1.0 / g),
            "positions": int(len(sel)),
            "r2_vol": r2(ky[..., 0].ravel(), p[..., 0].ravel()),
            "r2_gap": r2(ky[..., 1].ravel(), p[..., 1].ravel()),
            "full_history_r2_vol": r2(ky[..., 0].ravel(), pf[..., 0].ravel()),
            "full_history_r2_gap": r2(ky[..., 1].ravel(), pf[..., 1].ravel()),
        }
        r["cost_vol_95"] = boot_r2_diff(ky[..., 0], p[..., 0], pf[..., 0], rng)  # conflated minus full history, paired
        r["cost_gap_95"] = boot_r2_diff(ky[..., 1], p[..., 1], pf[..., 1], rng)
        res["groups"][str(g)] = r
        print(f"g={g}  dropped {r['dropped_pct']:5.1f}%  scored {r['positions']:3d}/chunk  conflated vol {r['r2_vol']:.4f} gap {r['r2_gap']:.4f}  | "
              f"full history on the same trades vol {r['full_history_r2_vol']:.4f} gap {r['full_history_r2_gap']:.4f}  | cost vol [{r['cost_vol_95'][0]:+.4f},{r['cost_vol_95'][1]:+.4f}] "
              f"gap [{r['cost_gap_95'][0]:+.4f},{r['cost_gap_95'][1]:+.4f}]", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
