"""Streaming simulation of the transformer with a cache that holds at most `budget` trades per instrument.

The model sees one trade at a time. Every layer keeps the keys and values of the trades that are still in the cache.
Before a new trade is added, if the cache is full, one old trade is evicted according to a policy. The new trade is
then attended together with what is left, with the same ALiBi distance penalty as in training (distance is always
measured in real trade numbers, never in cache slots). Keys and values are computed when a trade arrives and are not
recomputed later, exactly as a real streaming cache works, so what a layer-2 key remembers depends on what the cache
held when that trade arrived.

All instruments of a batch are simulated at the same time (one tensor per layer), which only changes speed.
With policy "recent" and budget = window this equals the ordinary model; with policy "recent" and budget < window it
equals the ordinary model trained-style with a smaller window mask (both are tested).
"""
import math

import torch
import torch.nn.functional as F

POLICIES = ("recent", "random", "size", "move", "size+move", "gap", "h2o")


def static_importance(toks, policy):
    """Importance of every trade known at arrival time, from its own token only. toks: (B, T, 4) int. Higher = keep."""
    price, size, dt = toks[..., 0].float(), toks[..., 1].float(), toks[..., 2].float()
    move = (price - 8.0).abs() / 8.0       # 0 for a zero return, 1 for the largest bucket
    sz = size / 15.0                       # 0 smallest trade, 1 largest
    if policy == "size":
        return sz
    if policy == "move":
        return move
    if policy == "size+move":
        return sz + move
    if policy == "gap":
        return dt / 11.0                   # long pause before the trade
    raise ValueError(policy)


def choose_victim(score, alive, protect):
    """Index of the alive trade with the lowest score, never one of the `protect` most recent alive trades.
    score, alive: (B, T). Rows with nothing evictable return -1. Lowest index wins a tie (the oldest trade)."""
    from_end = torch.flip(torch.cumsum(torch.flip(alive.long(), [1]), 1), [1])   # 1 for the newest alive, 2 for the next...
    evictable = alive & (from_end > protect)
    s = score.masked_fill(~evictable, float("inf"))
    v = torch.argmin(s, dim=1)
    ok = evictable.any(dim=1)
    return torch.where(ok, v, torch.full_like(v, -1))


@torch.no_grad()
def simulate(model, toks, budget, policy="recent", protect=None, seed=0):
    """Model output (standardised units) at every position, for a cache of at most `budget` trades.
    toks: (B, T, 4) int64 tensor. Returns (B, T, n_targets) float tensor and a dict of statistics."""
    assert policy in POLICIES
    B, T, _ = toks.shape
    H, d, window = model.heads, model.d, model.window
    hd = d // H
    if protect is None:
        protect = min(max(1, budget // 4), budget - 1)   # keep the newest quarter, but always leave something evictable
    gen = torch.Generator().manual_seed(seed)
    static = static_importance(toks, policy) if policy in ("size", "move", "size+move", "gap") else None
    rnd = torch.rand(B, T, generator=gen) if policy == "random" else None
    Ks = [torch.zeros(B, T, H, hd) for _ in model.blocks]
    Vs = [torch.zeros(B, T, H, hd) for _ in model.blocks]
    alive = torch.zeros(B, T, dtype=torch.bool)
    acc = torch.zeros(B, T)                                   # attention each cached trade has received so far
    pos = torch.arange(T, dtype=torch.float32)
    slopes = model.slopes
    outs = []
    evictions = 0
    for t in range(T):
        full = alive.sum(1) >= budget
        if full.any():
            if policy == "recent":
                score = pos.expand(B, T)                      # lowest position = oldest
                v = choose_victim(score, alive, 0)
            elif policy == "random":
                v = choose_victim(rnd, alive, protect)
            elif policy == "h2o":
                v = choose_victim(acc, alive, protect)          # exact ties: the older trade (lowest index) goes first
            else:
                v = choose_victim(static, alive, protect)       # exact ties: the older trade goes first
            rows = torch.nonzero(full & (v >= 0)).squeeze(1)
            alive[rows, v[rows]] = False
            evictions += int(rows.numel())
        alive[:, t] = True
        x = model.embed(toks[:, t])
        age = (t - pos[:t + 1])
        step_w = torch.zeros(B, t + 1)
        for l, blk in enumerate(model.blocks):
            q, k, v = blk.qkv(blk.ln1(x)).chunk(3, dim=-1)
            q, k, v = (a.reshape(B, H, hd) for a in (q, k, v))
            Ks[l][:, t], Vs[l][:, t] = k, v
            sc = torch.einsum("bhd,bthd->bht", q, Ks[l][:, :t + 1]) / math.sqrt(hd) - slopes[None, :, None] * age[None, None, :]
            ok = alive[:, :t + 1] & (age[None, :] < window)
            sc = sc.masked_fill(~ok[:, None, :], float("-inf"))
            w = torch.softmax(sc, dim=-1)
            step_w += w.mean(1) / len(model.blocks)
            a = torch.einsum("bht,bthd->bhd", w, Vs[l][:, :t + 1]).reshape(B, d)
            x = x + blk.proj(a)
            x = x + blk.fc2(F.gelu(blk.fc1(blk.ln2(x)), approximate="tanh"))
        acc[:, :t + 1] += step_w
        outs.append(model.head(model.ln_f(x)))
    return torch.stack(outs, dim=1), {"evictions": evictions, "alive": alive.clone()}
