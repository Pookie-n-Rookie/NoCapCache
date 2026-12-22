import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "01-model", "training-python"))

import conflation_study as cs  # noqa: E402
from nc_model.model import build  # noqa: E402


def model(window=16):
    torch.manual_seed(0)
    m = build("transformer", window=window)
    m.eval()
    return m


def toks(n, L, seed=0):
    r = np.random.default_rng(seed)
    return np.stack([r.integers(0, 17, (n, L)), r.integers(0, 16, (n, L)), r.integers(0, 12, (n, L)), r.integers(0, 2, (n, L))], axis=2).astype(np.int64)


class KeepEveryTests(unittest.TestCase):
    def test_keeps_the_last_trade_of_each_group(self):
        t = toks(2, 12)
        y = np.arange(24, dtype=float).reshape(2, 12, 1).repeat(2, axis=2)
        kt, ky = cs.keep_every(t, y, 4)
        self.assertEqual(kt.shape, (2, 3, 4))
        self.assertTrue((kt == t[:, [3, 7, 11]]).all())
        self.assertTrue((ky == y[:, [3, 7, 11]]).all())

    def test_group_of_one_keeps_everything(self):
        t = toks(1, 9)
        y = np.zeros((1, 9, 2))
        kt, ky = cs.keep_every(t, y, 1)
        self.assertTrue((kt == t).all())

    def test_a_partial_last_group_is_not_kept(self):
        t = toks(1, 10)
        kt, _ = cs.keep_every(t, np.zeros((1, 10, 2)), 4)
        self.assertEqual(kt.shape[1], 2)  # trades 3 and 7; 8 and 9 do not complete a group


class ScoreTests(unittest.TestCase):
    def test_no_conflation_is_the_plain_model(self):
        cs.SCORE_FROM, old = 5, cs.SCORE_FROM
        try:
            m, t = model(), toks(3, 30)
            y = np.random.default_rng(1).normal(size=(3, 30, 2))
            p, ky = cs.score_after_conflation(m, t, y, 1, 2)
            with torch.no_grad():
                want = m(torch.from_numpy(t)).numpy()[:, 5:]
            self.assertTrue(np.allclose(p, want, atol=1e-5))
            self.assertTrue((ky == y[:, 5:]).all())
        finally:
            cs.SCORE_FROM = old

    def test_conflated_answers_come_from_the_kept_trades_only(self):
        # Changing a dropped trade must not change any answer; changing a kept trade must.
        cs.SCORE_FROM, old = 2, cs.SCORE_FROM
        try:
            m, t = model(), toks(1, 24, 3)
            y = np.zeros((1, 24, 2))
            base, _ = cs.score_after_conflation(m, t, y, 3, 1)
            t2 = t.copy()
            t2[0, 4, 0] = (t2[0, 4, 0] + 5) % 17  # position 4 is dropped for g = 3 (kept: 2, 5, 8, ...)
            same, _ = cs.score_after_conflation(m, t2, y, 3, 1)
            self.assertTrue(np.array_equal(base, same))
            t3 = t.copy()
            t3[0, 5, 0] = (t3[0, 5, 0] + 5) % 17  # position 5 is kept
            diff, _ = cs.score_after_conflation(m, t3, y, 3, 1)
            self.assertFalse(np.allclose(base, diff))
        finally:
            cs.SCORE_FROM = old

    def test_targets_returned_belong_to_the_kept_trades(self):
        cs.SCORE_FROM, old = 1, cs.SCORE_FROM
        try:
            m, t = model(), toks(1, 20)
            y = np.arange(40, dtype=float).reshape(1, 20, 2)
            _, ky = cs.score_after_conflation(m, t, y, 4, 1)
            self.assertTrue(np.array_equal(ky, y[:, [7, 11, 15, 19]]))  # kept 3, 7, 11, 15, 19 ; scored from the second
        finally:
            cs.SCORE_FROM = old


class PositionTests(unittest.TestCase):
    def test_scored_positions_are_the_kept_trades_after_the_first_full_window(self):
        cs.SCORE_FROM, old = 3, cs.SCORE_FROM
        try:
            self.assertEqual(cs.scored_positions(20, 4).tolist(), [15, 19])       # kept 3, 7, 11, 15, 19: from the fourth on
            self.assertEqual(cs.scored_positions(20, 1).tolist(), list(range(3, 20)))
            self.assertEqual(cs.scored_positions(23, 5).tolist(), [19])           # kept 4, 9, 14, 19
        finally:
            cs.SCORE_FROM = old

    def test_positions_agree_with_the_targets_the_scorer_returns(self):
        cs.SCORE_FROM, old = 2, cs.SCORE_FROM
        try:
            m, t = model(), toks(2, 30)
            y = np.random.default_rng(4).normal(size=(2, 30, 2))
            for g in (1, 2, 3, 5):
                _, ky = cs.score_after_conflation(m, t, y, g, 2)
                self.assertTrue(np.array_equal(ky, y[:, cs.scored_positions(30, g)]), g)
        finally:
            cs.SCORE_FROM = old


class BootstrapTests(unittest.TestCase):
    def test_identical_predictions_have_zero_difference(self):
        r = np.random.default_rng(0)
        y = r.normal(size=(50, 20))
        p = y + r.normal(size=y.shape)
        lo, hi = cs.boot_r2_diff(y, p, p, np.random.default_rng(1))
        self.assertEqual((lo, hi), (0.0, 0.0))

    def test_a_worse_prediction_gives_a_negative_interval(self):
        r = np.random.default_rng(0)
        y = r.normal(size=(200, 20))
        good = y + 0.1 * r.normal(size=y.shape)
        bad = y + 1.0 * r.normal(size=y.shape)
        lo, hi = cs.boot_r2_diff(y, bad, good, np.random.default_rng(1))
        self.assertTrue(hi < 0)


if __name__ == "__main__":
    unittest.main()
