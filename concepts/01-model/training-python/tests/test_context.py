import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import context_study as cs  # noqa: E402
import gru_context as gc  # noqa: E402
from nc_model import data, events as ev, tokens as tk  # noqa: E402


def make_events(n, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros(n, dtype=ev.EVENT_DTYPE)
    a["ts_ms"] = 1_000_000 + np.cumsum(rng.integers(0, 50, n))
    a["price_e8"] = 10_000_000_000 + np.cumsum(rng.integers(-2000, 2001, n)) * 1000
    a["qty_e8"] = rng.integers(1, 10_000, n) * 1000
    a["is_buyer_maker"] = rng.integers(0, 2, n)
    return a


def feats(a, level=(0.5, 20.0)):
    return cs.event_features(a["ts_ms"], a["price_e8"], a["qty_e8"], level)


class EwmaTests(unittest.TestCase):
    def test_matches_a_plain_loop_across_block_edges(self):
        x = np.random.default_rng(1).random(1234)
        for span in (2, 7, 100):
            y, prev = [], 3.0
            for v in x:
                prev = (1 - 1 / span) * prev + v / span
                y.append(prev)
            np.testing.assert_allclose(cs.ewma(x, span, 3.0), y, rtol=1e-12)

    def test_a_span_of_one_is_refused(self):
        with self.assertRaises(ValueError):
            cs.ewma(np.ones(3), 1, 0.0)


class FeatureTests(unittest.TestCase):
    def test_no_future_trade_changes_an_earlier_feature(self):
        a = make_events(600, 2)
        b = a.copy()
        b["price_e8"][400:] += 5_000_000
        b["ts_ms"][400:] += 9999
        np.testing.assert_array_equal(feats(a)[:400], feats(b)[:400])
        self.assertFalse(np.array_equal(feats(a)[400], feats(b)[400]))

    def test_columns_against_a_loop(self):
        a = make_events(300, 3)
        level = (0.7, 13.0)
        got = feats(a, level)
        r, g = level
        for i in range(1, 300):
            p0, p1 = float(a["price_e8"][i - 1]), float(a["price_e8"][i])
            x_r, x_g = abs(p1 - p0) / p0 * 1e4, float(int(a["ts_ms"][i]) - int(a["ts_ms"][i - 1]))
            r = r + (x_r - r) / cs.SPANS[0]
            g = g + (x_g - g) / cs.SPANS[0]
            self.assertAlmostEqual(float(got[i, 0]), np.log1p(r), places=5)
            self.assertAlmostEqual(float(got[i, 2]), np.log1p(g), places=5)
        np.testing.assert_allclose(got[:, 4], np.log1p(level[0]), rtol=1e-6)
        np.testing.assert_allclose(got[:, 5], np.log1p(level[1]), rtol=1e-6)


class SampleTests(unittest.TestCase):
    def test_same_chunks_as_data_sample_and_features_line_up(self):
        with tempfile.TemporaryDirectory() as d:
            files, arrays = [], []
            for k in range(3):
                a = make_events(700, 10 + k)
                header = b"NCEVENT1" + np.array([1, 40], "<u4").tobytes() + bytes(16) + np.array([len(a)], "<u8").tobytes() + bytes(8)
                path = os.path.join(d, f"S{k}-2023-06-01.nce")
                with open(path, "wb") as f:
                    f.write(header + a.tobytes())
                files.append(ev.EventFile(f"S{k}", "2023-06-01", path, len(a)))
                feats(a).tofile(cs.feature_path(d, files[-1]))
                arrays.append(a)
            buckets = data.fit_buckets_from_files(files, np.random.default_rng(0), n_chunks=20, chunk_len=500)
            tok, y, x = cs.sample(files, buckets, d, 5, np.random.default_rng(4))
            tok0, y0, _, which = data.sample(files, buckets, 5, cs.SEQ_LEN, np.random.default_rng(4))
            np.testing.assert_array_equal(tok, tok0)
            np.testing.assert_array_equal(y, y0)
            rng = np.random.default_rng(4)
            rng.integers(0, 3, size=5)
            for k, i in enumerate(which):
                start = int(rng.integers(0, 700 - (cs.SEQ_LEN + tk.H + 1) + 1))
                np.testing.assert_array_equal(x[k], feats(arrays[i])[start + 1:start + 1 + cs.SEQ_LEN])


class ModelTests(unittest.TestCase):
    def test_arms_start_equal_and_differ_only_through_the_features(self):
        base, extra = cs.build("base", 7), cs.build("context", 7)
        tok = np.zeros((2, 16, 4), dtype=np.int64)
        x = np.ones((2, 16, cs.N_FEATURES), dtype=np.float32)
        with torch.no_grad():
            extra.context.weight.zero_()
            extra.context.bias.zero_()
            torch.testing.assert_close(cs.run(extra, tok, x), cs.run(base, tok, x))
            extra.context.weight.fill_(0.1)
            self.assertFalse(torch.equal(cs.run(extra, tok, x), cs.run(base, tok, x)))

    def test_gru_arms_start_equal_and_differ_only_through_the_features(self):
        base, extra = gc.build("base", 7), gc.build("context", 7)
        tok = np.zeros((2, 16, 4), dtype=np.int64)
        x = np.ones((2, 16, cs.N_FEATURES), dtype=np.float32)
        with torch.no_grad():
            extra.context.weight.zero_()
            extra.context.bias.zero_()
            torch.testing.assert_close(gc.run(extra, tok, x), gc.run(base, tok, x))
            extra.context.weight.fill_(0.1)
            self.assertFalse(torch.equal(gc.run(extra, tok, x), gc.run(base, tok, x)))


if __name__ == "__main__":
    unittest.main()
