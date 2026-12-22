"""Sampling training and evaluation chunks from the event files."""
import numpy as np

from . import events as ev
from . import tokens as tk

TRAIN_DAYS = ["2023-06-01", "2023-06-02", "2023-06-03", "2023-06-04", "2023-06-05"]
VAL_DAYS = ["2023-06-06"]
TEST_DAYS = ["2023-06-07"]


def usable(files, seq_len):
    """Files with enough events for one chunk (the previous event, seq_len tokens, H future events)."""
    need = seq_len + tk.H + 1
    return [f for f in files if f.count >= need]


def fit_buckets_from_files(files, rng, n_chunks=3000, chunk_len=1000):
    """Fit bucket edges from random contiguous chunks pooled across instruments."""
    rets, notionals, dts = [], [], []
    which = rng.integers(0, len(files), size=n_chunks)
    for i in which:
        f = files[i]
        if f.count < chunk_len:
            continue
        a = ev.read_chunk(f.path, int(rng.integers(0, f.count - chunk_len + 1)), chunk_len)
        r, nt, dt = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        rets.append(r[1:])
        notionals.append(nt[1:])
        dts.append(dt[1:])
    return tk.fit_buckets(np.concatenate(rets), np.concatenate(notionals), np.concatenate(dts))


def chunk_arrays(a, buckets):
    """Tokens (L, 4), targets y (L, 2) and persistence features b (L, 2) for one raw chunk of L+H+1 events."""
    ret, notional, dt = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
    L = len(a) - tk.H - 1
    tok = buckets.tokenize(ret[1:L + 1], notional[1:L + 1], dt[1:L + 1], a["is_buyer_maker"][1:L + 1])
    y, b = tk.targets_and_baseline(ret, a["ts_ms"])
    return tok, y, b


def sample(files, buckets, n, seq_len, rng):
    """n random chunks (file picked uniformly, then a random start).
    Returns tokens (n, L, 4) int64, y (n, L, 2), b (n, L, 2), and the file index of every chunk."""
    need = seq_len + tk.H + 1
    toks = np.empty((n, seq_len, 4), dtype=np.int64)
    ys = np.empty((n, seq_len, 2), dtype=np.float64)
    bs = np.empty((n, seq_len, 2), dtype=np.float64)
    which = rng.integers(0, len(files), size=n)
    for k, i in enumerate(which):
        f = files[i]
        a = ev.read_chunk(f.path, int(rng.integers(0, f.count - need + 1)), need)
        toks[k], ys[k], bs[k] = chunk_arrays(a, buckets)
    return toks, ys, bs, which
