import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nc_model import data, events as ev, tokens as tk  # noqa: E402

EVENTS_ROOT = os.environ.get("NC_EVENTS", "")


def make_events(n, rng, tick=0.5):
    """Synthetic raw events with the real record layout."""
    a = np.zeros(n, dtype=ev.EVENT_DTYPE)
    a["ts_ms"] = 1_000_000 + np.cumsum(rng.integers(0, 4, size=n))
    a["agg_id"] = np.arange(n) + 10
    steps = rng.integers(-2, 3, size=n)
    a["price_e8"] = (100.0 + np.cumsum(steps) * tick).clip(5.0) * 1e8
    a["qty_e8"] = rng.integers(1, 5000, size=n) * 10_000
    a["is_buyer_maker"] = rng.integers(0, 2, size=n)
    return a


# --- slow, obviously-correct reference versions ------------------------------------------

def oracle_tokens(buckets, ret, notional, dt, side):
    out = []
    for r, nt, d, s in zip(ret, notional, dt, side):
        mag = sum(1 for e in buckets.ret_edges if abs(r) >= e)  # bucket = number of edges at or below
        if r == 0:
            price = tk.N_RET_MAG
        elif r > 0:
            price = tk.N_RET_MAG + 1 + mag
        else:
            price = tk.N_RET_MAG - 1 - mag
        size = sum(1 for e in buckets.size_edges if nt >= e)
        dtt = 0 if d == 0 else 1 + sum(1 for e in buckets.dt_edges if d >= e)
        out.append([price, size, dtt, int(s)])
    return np.array(out, dtype=np.int64)


def oracle_targets(ret, ts, L):
    """Loop version of the targets: token j is event e = j + 1."""
    y = np.zeros((L, 2))
    b = np.full((L, 2), np.nan)
    for j in range(L):
        e = j + 1
        fut = [abs(ret[e + k]) for k in range(1, tk.H + 1)]
        y[j, 0] = np.log1p(sum(fut) / tk.H)
        y[j, 1] = np.log1p((ts[e + tk.H] - ts[e]) / tk.H)
        if e >= tk.H:
            past = [abs(ret[e - k]) for k in range(0, tk.H)]
            b[j, 0] = np.log1p(sum(past) / tk.H)
            b[j, 1] = np.log1p((ts[e] - ts[e - tk.H]) / tk.H)
    return y, b


class FeatureTests(unittest.TestCase):
    def test_features_hand_case(self):
        a = np.zeros(3, dtype=ev.EVENT_DTYPE)
        a["ts_ms"] = [1000, 1000, 1007]
        a["price_e8"] = [100_00000000, 101_00000000, 100_00000000]
        a["qty_e8"] = [2_00000000, 1_50000000, 1_00000000]
        ret, notional, dt = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        self.assertTrue(np.isnan(ret[0]))
        self.assertAlmostEqual(ret[1], 100.0)            # +1 percent = 100 bps
        self.assertAlmostEqual(ret[2], -99.00990099, 6)  # 101 -> 100
        self.assertEqual(list(notional), [200.0, 151.5, 100.0])
        self.assertEqual(list(dt), [-1, 0, 7])


class TokenizeTests(unittest.TestCase):
    def setUp(self):
        self.b = tk.Buckets(
            ret_edges=np.array([1, 2, 3, 4, 5, 6, 7], dtype=float),
            size_edges=np.arange(1, 16, dtype=float),
            dt_edges=np.arange(1, 11, dtype=float) * 10,
        )

    def test_price_buckets(self):
        ret = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 7.0, -7.0, 100.0, -100.0])
        n = len(ret)
        t = self.b.tokenize(ret, np.ones(n), np.ones(n, dtype=np.int64), np.zeros(n))
        self.assertEqual(list(t[:, 0]), [8, 9, 7, 10, 6, 16, 0, 16, 0])

    def test_size_and_dt_buckets(self):
        notional = np.array([0.5, 1.0, 15.0, 99.0])
        dt = np.array([0, 5, 10, 1000], dtype=np.int64)
        t = self.b.tokenize(np.ones(4), notional, dt, np.array([0, 1, 0, 1]))
        self.assertEqual(list(t[:, 1]), [0, 1, 15, 15])
        self.assertEqual(list(t[:, 2]), [0, 1, 2, 11])
        self.assertEqual(list(t[:, 3]), [0, 1, 0, 1])

    def test_vocabulary_is_respected_on_random_data(self):
        rng = np.random.default_rng(1)
        a = make_events(5000, rng)
        ret, notional, dt = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        b = tk.fit_buckets(ret[1:], notional[1:], dt[1:])
        t = b.tokenize(ret[1:], notional[1:], dt[1:], a["is_buyer_maker"][1:])
        for k, v in enumerate(tk.VOCAB):
            self.assertGreaterEqual(t[:, k].min(), 0)
            self.assertLess(t[:, k].max(), v)

    def test_matches_loop_oracle(self):
        rng = np.random.default_rng(2)
        a = make_events(4000, rng)
        ret, notional, dt = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        b = tk.fit_buckets(ret[1:], notional[1:], dt[1:])
        fast = b.tokenize(ret[1:], notional[1:], dt[1:], a["is_buyer_maker"][1:])
        slow = oracle_tokens(b, ret[1:], notional[1:], dt[1:], a["is_buyer_maker"][1:])
        np.testing.assert_array_equal(fast, slow)

    def test_fit_gives_sorted_edges_of_the_right_length(self):
        rng = np.random.default_rng(3)
        a = make_events(20000, rng)
        ret, notional, dt = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        b = tk.fit_buckets(ret[1:], notional[1:], dt[1:])
        self.assertEqual(len(b.ret_edges), tk.N_RET_MAG - 1)
        self.assertEqual(len(b.size_edges), tk.N_SIZE - 1)
        self.assertEqual(len(b.dt_edges), tk.N_DT - 2)
        for e in (b.ret_edges, b.size_edges, b.dt_edges):
            self.assertTrue(np.all(np.diff(e) >= 0))


class TargetTests(unittest.TestCase):
    def test_targets_match_loop_oracle(self):
        rng = np.random.default_rng(4)
        L = 60
        a = make_events(L + tk.H + 1, rng)
        ret, _, _ = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        y, b = tk.targets_and_baseline(ret, a["ts_ms"])
        y0, b0 = oracle_targets(ret, a["ts_ms"].astype(float), L)
        np.testing.assert_allclose(y, y0, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(b, b0, rtol=1e-9, atol=1e-9, equal_nan=True)

    def test_baseline_is_nan_until_h_past_trades(self):
        rng = np.random.default_rng(5)
        a = make_events(80 + tk.H + 1, rng)
        ret, _, _ = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        _, b = tk.targets_and_baseline(ret, a["ts_ms"])
        self.assertTrue(np.all(np.isnan(b[: tk.H - 1])))
        self.assertFalse(np.any(np.isnan(b[tk.H - 1:])))

    def test_hand_case_constant_market(self):
        n = 10 + tk.H + 1
        ts = np.arange(n, dtype=np.uint64) * 5            # one trade every 5 ms
        ret = np.full(n, np.nan)
        ret[1:] = 0.0
        y, b = tk.targets_and_baseline(ret, ts)
        np.testing.assert_allclose(y[:, 0], 0.0)
        np.testing.assert_allclose(y[:, 1], np.log1p(5.0))
        np.testing.assert_allclose(b[tk.H - 1:, 1], np.log1p(5.0))

    def test_future_target_uses_only_future_events(self):
        """Changing an event at or before the token must not change that token's future target."""
        rng = np.random.default_rng(6)
        L = 50
        a = make_events(L + tk.H + 1, rng)
        ret, _, _ = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        y1, _ = tk.targets_and_baseline(ret, a["ts_ms"])
        ret2 = ret.copy()
        ret2[10] += 500.0  # event 10 is token 9
        y2, _ = tk.targets_and_baseline(ret2, a["ts_ms"])
        np.testing.assert_allclose(y1[9:], y2[9:])          # tokens 9.. have event 10 at or before them
        self.assertTrue(np.any(y1[:9, 0] != y2[:9, 0]))     # earlier tokens do see it as future


class ChunkTests(unittest.TestCase):
    def test_token_j_is_event_j_plus_1(self):
        rng = np.random.default_rng(7)
        L = 40
        a = make_events(L + tk.H + 1, rng)
        a["is_buyer_maker"] = (np.arange(len(a)) % 2).astype(np.uint8)  # side marks the event index parity
        ret, notional, dt = tk.features(a["ts_ms"], a["price_e8"], a["qty_e8"])
        b = tk.fit_buckets(ret[1:], notional[1:], dt[1:])
        tok, y, bb = data.chunk_arrays(a, b)
        self.assertEqual(tok.shape, (L, 4))
        for j in range(L):
            self.assertEqual(tok[j, 3], (j + 1) % 2)


@unittest.skipUnless(EVENTS_ROOT, "set NC_EVENTS to the converted data directory")
class RealDataTests(unittest.TestCase):
    def test_first_record_of_a_real_file_matches_the_csv_row(self):
        # CSV row: 1419901,0.99911,311.0,2060689,2060689,1685923206358,true
        p = os.path.join(EVENTS_ROOT, "USDCUSDT", "USDCUSDT-2023-06-05.nce")
        count = ev.read_header(p)
        self.assertEqual(count, 9310)  # the csv has 9311 lines including its header
        a = ev.read_chunk(p, 0, 1)[0]
        self.assertEqual(int(a["agg_id"]), 1419901)
        self.assertEqual(int(a["price_e8"]), 99911000)
        self.assertEqual(int(a["qty_e8"]), 31100000000)
        self.assertEqual(int(a["ts_ms"]), 1685923206358)
        self.assertEqual(int(a["is_buyer_maker"]), 1)

    def test_list_files_splits_by_day(self):
        train = data.usable(ev.list_files(EVENTS_ROOT, data.TRAIN_DAYS), 256)
        test = ev.list_files(EVENTS_ROOT, data.TEST_DAYS)
        self.assertEqual(len(ev.list_files(EVENTS_ROOT, data.TRAIN_DAYS)), 184 * 5)
        self.assertEqual(len(test), 184)
        self.assertTrue({f.day for f in train}.isdisjoint({f.day for f in test}))


class ReaderErrorTests(unittest.TestCase):
    def test_rejects_wrong_size_and_magic(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "X-2023-06-01.nce")
            hdr = bytearray(48)
            hdr[:8] = b"NCEVENT1"
            hdr[8:12] = (1).to_bytes(4, "little")
            hdr[12:16] = (40).to_bytes(4, "little")
            hdr[32:40] = (2).to_bytes(8, "little")  # says 2 records
            with open(p, "wb") as f:
                f.write(hdr + bytes(40))              # but only 1 is present
            with self.assertRaises(ValueError):
                ev.read_header(p)
            with open(p, "wb") as f:
                f.write(b"XXXXXXXX" + bytes(40))
            with self.assertRaises(ValueError):
                ev.read_header(p)


if __name__ == "__main__":
    unittest.main()
