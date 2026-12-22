"""Token definition, bucket edges and prediction targets.

A trade event becomes a token made of four small categories, all computed from the event and the
previous event of the same instrument:
  price  : trade-to-trade return in basis points, 17 buckets (8 negative, zero, 8 positive)
  size   : trade value in quote currency, 16 quantile buckets
  dt     : milliseconds since the previous trade, 12 buckets (0 = same millisecond, then 11 quantile buckets)
  side   : 1 if the buyer was the resting side (the aggressor sold), else 0

Targets for the token at event e (H = 20 trades):
  vol : log(1 + mean absolute return in bps over the next H trades)
  gap : log(1 + mean milliseconds between trades over the next H trades)
Baseline inputs use the same quantities over the previous H trades (persistence).
"""
from dataclasses import dataclass

import numpy as np

H = 20
N_RET_MAG = 8
N_SIZE = 16
N_DT = 12
VOCAB = (2 * N_RET_MAG + 1, N_SIZE, N_DT, 2)  # price, size, dt, side


def features(ts_ms, price_e8, qty_e8):
    """Return (ret_bps, notional, dt_ms). Index 0 has no previous event: ret is nan, dt is -1."""
    n = len(ts_ms)
    p = price_e8.astype(np.float64)
    ret = np.full(n, np.nan)
    ret[1:] = (p[1:] - p[:-1]) / p[:-1] * 1e4
    notional = p * qty_e8.astype(np.float64) / 1e16
    dt = np.full(n, -1, dtype=np.int64)
    dt[1:] = ts_ms[1:].astype(np.int64) - ts_ms[:-1].astype(np.int64)
    return ret, notional, dt


@dataclass
class Buckets:
    ret_edges: np.ndarray   # N_RET_MAG - 1 edges over |return| of nonzero returns
    size_edges: np.ndarray  # N_SIZE - 1
    dt_edges: np.ndarray    # N_DT - 2 over dt > 0

    def tokenize(self, ret, notional, dt, side):
        """Tokens for events whose ret/dt are defined (not index 0). Returns int64 array (n, 4)."""
        mag = np.searchsorted(self.ret_edges, np.abs(ret), side="right")
        price = np.where(ret == 0, N_RET_MAG, np.where(ret > 0, N_RET_MAG + 1 + mag, N_RET_MAG - 1 - mag))
        size = np.searchsorted(self.size_edges, notional, side="right")
        dtt = np.where(dt == 0, 0, 1 + np.searchsorted(self.dt_edges, dt, side="right"))
        return np.stack([price, size, dtt, side.astype(np.int64)], axis=1).astype(np.int64)


def fit_buckets(ret, notional, dt):
    """Quantile edges from pooled samples (arrays without the undefined first event)."""
    nz = np.abs(ret[ret != 0])
    ret_edges = np.quantile(nz, np.arange(1, N_RET_MAG) / N_RET_MAG)
    size_edges = np.quantile(notional, np.arange(1, N_SIZE) / N_SIZE)
    pos = dt[dt > 0].astype(np.float64)
    dt_edges = np.quantile(pos, np.arange(1, N_DT - 1) / (N_DT - 1))
    return Buckets(ret_edges, size_edges, dt_edges)


def targets_and_baseline(ret, ts_ms):
    """For a raw chunk of n = L + H + 1 events, return for tokens j = 0..L-1 (token j <-> event j+1):
    y (L, 2) future targets, b (L, 2) persistence features (nan where fewer than H past trades)."""
    n = len(ts_ms)
    L = n - H - 1
    absret = np.nan_to_num(np.abs(ret))
    cs = np.cumsum(absret)
    ts = ts_ms.astype(np.float64)
    e = np.arange(1, L + 1)                 # event index of each token
    fut_vol = (cs[e + H] - cs[e]) / H
    fut_gap = (ts[e + H] - ts[e]) / H
    y = np.stack([np.log1p(fut_vol), np.log1p(fut_gap)], axis=1)
    b = np.full((L, 2), np.nan)
    ok = e >= H
    ee = e[ok]
    b[ok, 0] = np.log1p((cs[ee] - cs[ee - H]) / H)
    b[ok, 1] = np.log1p((ts[ee] - ts[ee - H]) / H)
    return y, b
