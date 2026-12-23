"""Does longer history help? Adds running averages and each instrument's usual level as extra model inputs.

  python context_study.py prepare                 # precompute the features once
  python context_study.py train base|context --seed 0
  python context_study.py compare --seeds 0 1 2   # validation day only; the test day is never read

Six inputs per trade, all from that trade and earlier ones: exponentially weighted averages of the absolute return
and of the time between trades over two spans, and the instrument's mean of both over the training days.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from nc_model import data, events as ev, tokens as tk
from nc_model.metrics import r2
from nc_model.model import TinyTransformer, count_params

SEQ_LEN, EVAL_FROM, LOSS_FROM = 256, 127, 16
SPANS = (100, 1000)
N_FEATURES = 2 * len(SPANS) + 2


def ewma(x, span, start):
    """y[i] = (1 - a) * y[i-1] + a * x[i] with a = 1 / span and y[-1] = start. Done in blocks so numpy can do it."""
    if span < 2:
        raise ValueError("span must be at least 2")
    a = 1.0 / span
    block = 5 * span
    powers = (1.0 - a) ** np.arange(1, block + 1)
    out = np.empty(len(x))
    prev = start
    for i in range(0, len(x), block):
        part = x[i:i + block]
        p = powers[:len(part)]
        out[i:i + len(part)] = p * (prev + a * np.cumsum(part / p))
        prev = out[i + len(part) - 1]
    return out


def event_features(ts_ms, price_e8, qty_e8, level):
    """(n, N_FEATURES) for one instrument-day. level = (usual |return| in bps, usual gap in ms).
    The first trade of a day has no return or gap, so it takes the usual level."""
    ret, _, dt = tk.features(ts_ms, price_e8, qty_e8)
    absret = np.abs(ret)
    gap = dt.astype(np.float64)
    absret[0], gap[0] = level
    cols = [np.log1p(ewma(x, span, lv)) for x, lv in ((absret, level[0]), (gap, level[1])) for span in SPANS]
    cols += [np.full(len(ts_ms), np.log1p(level[0])), np.full(len(ts_ms), np.log1p(level[1]))]
    return np.stack(cols, axis=1).astype(np.float32)


def usual_levels(files):
    """symbol -> (mean |return|, mean gap) over the given files, plus the pooled value under None."""
    sums = {}
    for f in files:
        a = ev.read_chunk(f.path, 0, f.count)
        ret, _, dt = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        s = sums.setdefault(f.symbol, np.zeros(3))
        s += (np.abs(ret[1:]).sum(), dt[1:].sum(), f.count - 1)
    total = sum(sums.values())
    out = {k: (v[0] / v[2], v[1] / v[2]) for k, v in sums.items() if v[2] > 0}
    out[None] = (total[0] / total[2], total[1] / total[2])
    return out


def feature_path(root, f):
    return os.path.join(root, f"{f.symbol}-{f.day}.f32")


def load_features(root, f):
    return np.memmap(feature_path(root, f), dtype=np.float32, mode="r", shape=(f.count, N_FEATURES))


def sample(files, buckets, feat_dir, n, rng):
    """The same chunks as data.sample for the same rng, plus the features of every token."""
    need = SEQ_LEN + tk.H + 1
    toks = np.empty((n, SEQ_LEN, 4), dtype=np.int64)
    ys = np.empty((n, SEQ_LEN, 2))
    feats = np.empty((n, SEQ_LEN, N_FEATURES), dtype=np.float32)
    which = rng.integers(0, len(files), size=n)
    for k, i in enumerate(which):
        f = files[i]
        start = int(rng.integers(0, f.count - need + 1))
        toks[k], ys[k], _ = data.chunk_arrays(ev.read_chunk(f.path, start, need), buckets)
        if feat_dir:  # token j is event j + 1 of the chunk
            feats[k] = load_features(feat_dir, f)[start + 1:start + 1 + SEQ_LEN]
    return toks, ys, feats


class ContextTransformer(TinyTransformer):
    """The ordinary transformer with one extra linear layer that adds the features to each token's embedding."""

    def __init__(self):
        super().__init__()
        self.context = nn.Linear(N_FEATURES, self.d)

    def forward(self, tok, feats):
        x = self.embed(tok) + self.context(feats)
        bias = self.bias(tok.shape[1], tok.device)
        for blk in self.blocks:
            x = blk(x, bias)
        return self.head(self.ln_f(x))


def run(model, toks, feats):
    if isinstance(model, ContextTransformer):
        return model(torch.from_numpy(toks), torch.from_numpy(feats))
    return model(torch.from_numpy(toks))


@torch.no_grad()
def predict(model, toks, feats, batch=256):
    model.eval()
    return np.concatenate([run(model, toks[i:i + batch], feats[i:i + batch]).numpy() for i in range(0, len(toks), batch)])


def build(arm, seed):
    """Both arms start from the same transformer weights for a given seed."""
    torch.manual_seed(seed)
    model = TinyTransformer()
    if arm == "context":
        extra = ContextTransformer()
        extra.load_state_dict(model.state_dict(), strict=False)
        return extra
    return model


def prepare(args):
    train_files = ev.list_files(args.events, data.TRAIN_DAYS)
    val_files = ev.list_files(args.events, data.VAL_DAYS)
    os.makedirs(args.features, exist_ok=True)
    levels = usual_levels(train_files)
    for n, f in enumerate(train_files + val_files):
        a = ev.read_chunk(f.path, 0, f.count)
        event_features(a["ts_ms"], a["price_e8"], a["qty_e8"], levels.get(f.symbol, levels[None])).tofile(feature_path(args.features, f))
        if n % 200 == 0:
            print(f"{n} files", flush=True)
    files = data.usable(train_files, SEQ_LEN)
    rng = np.random.default_rng(123)
    buckets = data.fit_buckets_from_files(files, rng)
    _, y, feats = sample(files, buckets, args.features, 3000, rng)
    y = y[:, LOSS_FROM:].reshape(-1, 2)
    x = feats[:, LOSS_FROM:].reshape(-1, N_FEATURES)
    meta = {"ret_edges": buckets.ret_edges.tolist(), "size_edges": buckets.size_edges.tolist(), "dt_edges": buckets.dt_edges.tolist(),
            "y_mean": y.mean(0).tolist(), "y_std": y.std(0).tolist(),
            "x_mean": x.mean(0, dtype=np.float64).tolist(), "x_std": x.std(0, dtype=np.float64).tolist()}
    with open(os.path.join(args.features, "meta.json"), "w") as f:
        json.dump(meta, f)
    print("prepared", flush=True)


def load_meta(feat_dir):
    with open(os.path.join(feat_dir, "meta.json")) as f:
        m = json.load(f)
    buckets = tk.Buckets(np.array(m["ret_edges"]), np.array(m["size_edges"]), np.array(m["dt_edges"]))
    return buckets, {k: np.array(m[k]) for k in ("y_mean", "y_std", "x_mean", "x_std")}


def standardise(toks, y, feats, s):
    return toks, ((y - s["y_mean"]) / s["y_std"]).astype(np.float32), ((feats - s["x_mean"]) / s["x_std"]).astype(np.float32)


def train(args):
    buckets, s = load_meta(args.features)
    train_files = data.usable(ev.list_files(args.events, data.TRAIN_DAYS), SEQ_LEN)
    val_files = data.usable(ev.list_files(args.events, data.VAL_DAYS), SEQ_LEN)
    vt, vy, vx = standardise(*sample(val_files, buckets, args.features, 600, np.random.default_rng(999)), s)
    model = build(args.arm, args.seed)
    print(f"{args.arm} seed {args.seed}: {count_params(model)} parameters", flush=True)
    rng = np.random.default_rng(args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps, pct_start=0.05)
    best, t0 = -1e9, time.time()
    out = os.path.join(args.features, f"{args.arm}-{args.seed}.pt")
    for step in range(1, args.steps + 1):
        model.train()
        tok, y, x = standardise(*sample(train_files, buckets, args.features, 64, rng), s)
        loss = torch.mean((run(model, tok, x)[:, LOSS_FROM:] - torch.from_numpy(y)[:, LOSS_FROM:]) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            p = predict(model, vt, vx)[:, EVAL_FROM:].reshape(-1, 2)
            r = [r2(vy[:, EVAL_FROM:].reshape(-1, 2)[:, k], p[:, k]) for k in range(2)]
            flag = ""
            if float(np.mean(r)) > best:
                best, flag = float(np.mean(r)), " *"
                torch.save(model.state_dict(), out)
            print(f"step {step:5d} loss {loss.item():.4f} val R2 vol {r[0]:.4f} gap {r[1]:.4f} ({time.time() - t0:.0f}s){flag}", flush=True)


def paired_interval(y, p_a, p_b, rng, n_boot=400):
    """95% interval of R2(a) - R2(b), resampling whole chunks. y, p_a, p_b: (chunks, positions)."""
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(r2(y[i].ravel(), p_a[i].ravel()) - r2(y[i].ravel(), p_b[i].ravel()))
    return [float(np.percentile(diffs, q)) for q in (2.5, 97.5)]


def compare(args):
    buckets, s = load_meta(args.features)
    val_files = data.usable(ev.list_files(args.events, data.VAL_DAYS), SEQ_LEN)
    # a different, larger draw than the one that picked the checkpoints
    tok, y, x = standardise(*sample(val_files, buckets, args.features, args.chunks, np.random.default_rng(31337)), s)
    y = y[:, EVAL_FROM:]
    rows = []
    for seed in args.seeds:
        preds = {}
        for arm in ("base", "context"):
            model = build(arm, seed)
            model.load_state_dict(torch.load(os.path.join(args.features, f"{arm}-{seed}.pt"), map_location="cpu"))
            preds[arm] = predict(model, tok, x)[:, EVAL_FROM:]
        row = {"seed": seed}
        for k, name in enumerate(("vol", "gap")):
            for arm in preds:
                row[f"{arm}_{name}"] = r2(y[..., k].ravel(), preds[arm][..., k].ravel())
            row[f"interval_{name}"] = paired_interval(y[..., k], preds["context"][..., k], preds["base"][..., k], np.random.default_rng(5))
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"day": data.VAL_DAYS, "chunks": args.chunks, "steps": args.steps, "rows": rows}, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "train", "compare"])
    ap.add_argument("arm", nargs="?", choices=["base", "context"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--chunks", type=int, default=4000)
    ap.add_argument("--events", default=os.environ.get("NC_EVENTS", "/root/ev_full"))
    ap.add_argument("--features", default="/root/nc-context")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "context_results.json"))
    args = ap.parse_args()
    torch.set_num_threads(6)
    if args.command == "train" and not args.arm:
        ap.error("train needs base or context")
    {"prepare": prepare, "train": train, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
