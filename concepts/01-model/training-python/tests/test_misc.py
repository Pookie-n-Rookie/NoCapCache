import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nc_model import data, tokens as tk  # noqa: E402
from nc_model.metrics import corr, r2  # noqa: E402


class MetricTests(unittest.TestCase):
    def test_r2_known_values(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(r2(y, y), 1.0)
        self.assertAlmostEqual(r2(y, np.full(4, y.mean())), 0.0)
        self.assertAlmostEqual(r2(y, np.array([2.0, 2.0, 2.0, 2.0])), 1.0 - 6.0 / 5.0)   # sse 1+0+1+4 = 6, sst 5
        self.assertAlmostEqual(r2(y, y + 1.0), 1.0 - 4.0 / 5.0)           # sse 4, sst 5
        self.assertLess(r2(y, -y), 0.0)                                      # worse than the mean predictor

    def test_corr_known_values(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(corr(y, 2 * y + 7), 1.0)
        self.assertAlmostEqual(corr(y, -y), -1.0)
        self.assertEqual(corr(y, np.ones(4)), 0.0)   # constant prediction: defined as 0, not nan
        self.assertEqual(corr(np.ones(4), y), 0.0)


class FitTests(unittest.TestCase):
    def test_edges_are_the_exact_quantiles_of_the_right_population(self):
        rng = np.random.default_rng(3)
        # returns: 800 distinct nonzero magnitudes (random signs) plus plenty of zeros that must NOT count
        mags = np.arange(1, 801, dtype=float)
        ret = np.concatenate([mags * rng.choice([-1.0, 1.0], size=800), np.zeros(1000)])
        notional = np.concatenate([np.arange(1, 1601, dtype=float)])
        # gaps: 1100 positive values plus many zero gaps that must NOT count
        dt = np.concatenate([np.arange(1, 1101), np.zeros(700, dtype=np.int64)])
        b = tk.fit_buckets(ret, notional, dt)
        np.testing.assert_allclose(b.ret_edges, [1 + 799 * k / 8 for k in range(1, 8)])
        np.testing.assert_allclose(b.size_edges, [1 + 1599 * k / 16 for k in range(1, 16)])
        np.testing.assert_allclose(b.dt_edges, [1 + 1099 * k / 11 for k in range(1, 11)])


class SplitTests(unittest.TestCase):
    def test_days_are_disjoint_and_in_time_order(self):
        tr, va, te = set(data.TRAIN_DAYS), set(data.VAL_DAYS), set(data.TEST_DAYS)
        self.assertFalse(tr & va)
        self.assertFalse(tr & te)
        self.assertFalse(va & te)
        self.assertLess(max(tr), min(va))   # training strictly before validation
        self.assertLess(max(va), min(te))   # validation strictly before test
        self.assertEqual(len(data.TRAIN_DAYS), len(tr))

    def test_usable_needs_room_for_the_previous_event_and_the_future(self):
        class F:
            def __init__(self, c):
                self.count = c
        need = 256 + tk.H + 1
        got = data.usable([F(need - 1), F(need), F(need + 5)], 256)
        self.assertEqual([f.count for f in got], [need, need + 5])


class ReaderTests(unittest.TestCase):
    def write(self, d, name, magic=b"NCEVENT1", version=1, rec=40, count=2, records=2):
        from nc_model import events as ev
        p = os.path.join(d, name)
        hdr = bytearray(48)
        hdr[:8] = magic
        hdr[8:12] = version.to_bytes(4, "little")
        hdr[12:16] = rec.to_bytes(4, "little")
        hdr[32:40] = count.to_bytes(8, "little")
        with open(p, "wb") as f:
            f.write(bytes(hdr) + bytes(40 * records))
        return p

    def test_each_header_field_is_checked_on_its_own(self):
        import tempfile
        from nc_model import events as ev
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(ev.read_header(self.write(d, "ok.nce")), 2)
            with self.assertRaises(ValueError):          # only the magic is wrong
                ev.read_header(self.write(d, "m.nce", magic=b"NCEVENT2"))
            with self.assertRaises(ValueError):          # only the version is wrong
                ev.read_header(self.write(d, "v.nce", version=2))
            with self.assertRaises(ValueError):          # only the record size is wrong (file size still matches count*40)
                ev.read_header(self.write(d, "r.nce", rec=48))

    def test_short_reads_are_errors(self):
        import tempfile
        from nc_model import events as ev
        with tempfile.TemporaryDirectory() as d:
            p = self.write(d, "ok.nce")
            self.assertEqual(len(ev.read_chunk(p, 0, 2)), 2)
            self.assertEqual(len(ev.read_chunk(p, 1, 1)), 1)
            with self.assertRaises(ValueError):
                ev.read_chunk(p, 1, 2)                   # one record short
            with self.assertRaises(ValueError):
                ev.read_chunk(p, 5, 1)                   # entirely past the end


class SampleTests(unittest.TestCase):
    def test_every_valid_start_including_the_last_can_be_sampled(self):
        from unittest import mock

        from nc_model import events as ev
        need = 40 + tk.H + 1
        n = need + 3                              # four possible start positions: 0..3
        rec = np.zeros(n, dtype=ev.EVENT_DTYPE)
        rec["ts_ms"] = np.arange(n) * 7 + 1000
        rec["price_e8"] = 10_000_000_000 + np.arange(n) * 1000
        rec["qty_e8"] = 100_000_000
        starts = []

        def fake_read(path, start, count):
            starts.append(start)
            self.assertEqual(count, need)
            self.assertLessEqual(start + count, n)   # never reads past the end of the file
            return rec[start:start + count]

        files = [ev.EventFile("X", "2023-06-01", "unused", n)]
        buckets = tk.Buckets(np.array([0.1]), np.array([1.0]), np.array([5.0]))
        with mock.patch.object(data.ev, "read_chunk", fake_read):
            toks, *_ = data.sample(files, buckets, 300, 40, np.random.default_rng(0))
        self.assertEqual(toks.shape, (300, 40, 4))
        self.assertEqual(set(starts), {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
