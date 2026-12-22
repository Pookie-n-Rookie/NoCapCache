"""Train one model. Usage: python train.py transformer|gru [--steps N] [--events DIR] [--out DIR]"""
import argparse
import json
import os
import time

import numpy as np
import torch

from nc_model import data, events as ev, tokens as tk
from nc_model.metrics import r2
from nc_model.model import build, count_params

SEQ_LEN = 256
EVAL_FROM = 127   # positions with a full 128-token window
LOSS_FROM = 16    # skip the first few positions, which have almost no context


def load_or_fit_meta(files, out_dir, rng):
    path = os.path.join(out_dir, "meta.json")
    if os.path.exists(path):
        with open(path) as f:
            m = json.load(f)
        b = tk.Buckets(np.array(m["ret_edges"]), np.array(m["size_edges"]), np.array(m["dt_edges"]))
        return b, np.array(m["y_mean"]), np.array(m["y_std"])
    b = data.fit_buckets_from_files(files, rng)
    _, y, _, _ = data.sample(files, b, 3000, SEQ_LEN, rng)
    y = y[:, LOSS_FROM:].reshape(-1, 2)
    mean, std = y.mean(0), y.std(0)
    with open(path, "w") as f:
        json.dump({"ret_edges": b.ret_edges.tolist(), "size_edges": b.size_edges.tolist(),
                   "dt_edges": b.dt_edges.tolist(), "y_mean": mean.tolist(), "y_std": std.tolist()}, f)
    return b, mean, std


@torch.no_grad()
def predict(model, toks, batch=256):
    model.eval()
    out = []
    for i in range(0, len(toks), batch):
        out.append(model(torch.from_numpy(toks[i:i + batch])).numpy())
    return np.concatenate(out)


def val_r2(model, toks, ys):
    p = predict(model, toks)[:, EVAL_FROM:].reshape(-1, 2)
    y = ys[:, EVAL_FROM:].reshape(-1, 2)
    return [r2(y[:, k], p[:, k]) for k in range(2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["transformer", "gru"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=128, help="attention window (the cache-size baselines train a smaller one)")
    ap.add_argument("--kv-heads", type=int, default=None, help="key/value heads (default: one per query head); fewer means a smaller cache")
    ap.add_argument("--events", default=os.environ.get("NC_EVENTS", "/root/ev_full"))
    ap.add_argument("--out", default="/root/nc-models")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train_files = data.usable(ev.list_files(args.events, data.TRAIN_DAYS), SEQ_LEN)
    val_files = data.usable(ev.list_files(args.events, data.VAL_DAYS), SEQ_LEN)
    print(f"train files {len(train_files)}, validation files {len(val_files)}", flush=True)
    buckets, y_mean, y_std = load_or_fit_meta(train_files, args.out, np.random.default_rng(123))

    # a fixed validation set, standardized
    vt, vy, _, _ = data.sample(val_files, buckets, 600, SEQ_LEN, np.random.default_rng(999))
    vy = (vy - y_mean) / y_std

    model = build(args.kind, window=args.window, kv_heads=args.kv_heads) if args.kind == "transformer" else build(args.kind)
    print(f"{args.kind}: {count_params(model)} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)

    best, log = -1e9, []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        tok, y, _, _ = data.sample(train_files, buckets, args.batch, SEQ_LEN, rng)
        y = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32))
        pred = model(torch.from_numpy(tok))
        loss = torch.mean((pred[:, LOSS_FROM:] - y[:, LOSS_FROM:]) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            r = val_r2(model, vt, vy)
            score = float(np.mean(r))
            log.append({"step": step, "loss": loss.item(), "val_r2_vol": r[0], "val_r2_gap": r[1]})
            flag = ""
            if score > best:
                best = score
                torch.save(model.state_dict(), os.path.join(args.out, f"{args.kind}.pt"))
                flag = " *"
            print(f"step {step:5d} loss {loss.item():.4f} val R2 vol {r[0]:.4f} gap {r[1]:.4f} "
                  f"({time.time() - t0:.0f}s){flag}", flush=True)
    with open(os.path.join(args.out, f"{args.kind}_log.json"), "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
