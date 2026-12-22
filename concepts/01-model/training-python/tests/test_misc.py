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
