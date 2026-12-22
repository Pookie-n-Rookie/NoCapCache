import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nc_model import tokens as tk  # noqa: E402
from nc_model.model import GRUModel, TinyTransformer, alibi_slopes, count_params  # noqa: E402
from nc_model import weights_io as wio  # noqa: E402


def random_tokens(B, L, seed):
    g = torch.Generator().manual_seed(seed)
    cols = [torch.randint(0, v, (B, L), generator=g) for v in tk.VOCAB]
    return torch.stack(cols, dim=-1)


class ModelShapeTests(unittest.TestCase):
    def test_parameter_counts_are_matched(self):
        self.assertEqual(count_params(TinyTransformer()), 18722)
        self.assertEqual(count_params(GRUModel()), 20450)

    def test_output_shapes(self):
        tok = random_tokens(3, 40, 1)
        self.assertEqual(tuple(TinyTransformer()(tok).shape), (3, 40, 2))
        self.assertEqual(tuple(GRUModel()(tok).shape), (3, 40, 2))

    def test_alibi_slopes(self):
        self.assertEqual(alibi_slopes(4), [0.25, 0.0625, 0.015625, 0.00390625])

    def test_attention_bias_values(self):
        m = TinyTransformer(window=4)
        b = m.bias(6, torch.device("cpu"))[0]           # (heads, 6, 6)
        slopes = alibi_slopes(4)
        for h in range(4):
            for i in range(6):
                for j in range(6):
                    dist = i - j
                    v = b[h, i, j].item()
                    if dist < 0 or dist >= 4:
                        self.assertEqual(v, float("-inf"))            # future, or outside the window
                    else:
                        self.assertAlmostEqual(v, -slopes[h] * dist, places=7)  # nearer tokens are favoured


class CausalityTests(unittest.TestCase):
    def check_causal(self, model):
        model.eval()
        tok = random_tokens(2, 30, 2)
        with torch.no_grad():
            base = model(tok)
            t2 = tok.clone()
            t2[:, 20] = (t2[:, 20] + 1) % 2  # change the side of token 20
            out = model(t2)
        torch.testing.assert_close(base[:, :20], out[:, :20])        # earlier outputs unchanged
        self.assertFalse(torch.allclose(base[:, 20:], out[:, 20:]))  # later ones can change

    def test_transformer_is_causal(self):
        self.check_causal(TinyTransformer())

    def test_gru_is_causal(self):
        self.check_causal(GRUModel())

    def test_window_limits_the_reach(self):
        torch.manual_seed(0)
        m = TinyTransformer(layers=1, window=8).eval()
        tok = random_tokens(1, 40, 3)
        with torch.no_grad():
            base = m(tok)[0, 20]
            far = tok.clone()
            far[0, 5, 3] = 1 - far[0, 5, 3]    # distance 15: outside the 8-token window
            near = tok.clone()
            near[0, 15, 3] = 1 - near[0, 15, 3]  # distance 5: inside the window
            far_out = m(far)[0, 20]
            near_out = m(near)[0, 20]
        torch.testing.assert_close(base, far_out)
        self.assertFalse(torch.allclose(base, near_out))

    def test_window_edge_is_exact(self):
        """Token at distance window-1 is visible, token at distance window is not."""
        torch.manual_seed(0)
        m = TinyTransformer(layers=1, window=8).eval()
        tok = random_tokens(1, 40, 4)
        with torch.no_grad():
            base = m(tok)[0, 20]
            inside = tok.clone()
            inside[0, 13, 3] = 1 - inside[0, 13, 3]   # distance 7
            outside = tok.clone()
            outside[0, 12, 3] = 1 - outside[0, 12, 3]  # distance 8
            self.assertFalse(torch.allclose(base, m(inside)[0, 20]))
            torch.testing.assert_close(base, m(outside)[0, 20])


EXPECTED_TRANSFORMER = {"embed.emb_price.weight", "embed.emb_size.weight", "embed.emb_dt.weight",
                        "embed.emb_side.weight", "ln_f.weight", "ln_f.bias", "head.weight", "head.bias"} | {
    f"blocks.{i}.{n}" for i in range(2)
    for n in ("ln1.weight", "ln1.bias", "qkv.weight", "qkv.bias", "proj.weight", "proj.bias",
              "ln2.weight", "ln2.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")}
EXPECTED_GRU = {"embed.emb_price.weight", "embed.emb_size.weight", "embed.emb_dt.weight", "embed.emb_side.weight",
                "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "head.weight", "head.bias"}


class ExportNameTests(unittest.TestCase):
    def test_state_dict_names_match_what_the_cpp_loader_expects(self):
        self.assertEqual(set(TinyTransformer().state_dict()), EXPECTED_TRANSFORMER)
        self.assertEqual(set(GRUModel().state_dict()), EXPECTED_GRU)
        for n in EXPECTED_TRANSFORMER | EXPECTED_GRU:
            self.assertLess(len(n), 32)


def sample_meta():
    return {"model_type": 1, "d_model": 4, "n_layers": 1, "n_heads": 2, "d_ff": 8, "window": 16, "gru_hidden": 0,
            "vocab": [17, 16, 12, 2], "y_mean": [0.5, 2.0], "y_std": [1.0, 2.0],
            "ret_edges": [0.1, 0.2], "size_edges": [1.0], "dt_edges": [5.0, 10.0, 20.0]}


class WeightsIOTests(unittest.TestCase):
    def test_fnv_known_vectors(self):
        self.assertEqual(wio.fnv1a64(b""), 0xcbf29ce484222325)
        self.assertEqual(wio.fnv1a64(b"a"), 0xaf63dc4c8601ec8c)
        self.assertEqual(wio.fnv1a64(b"foobar"), 0x85944171f73967e8)

    def test_round_trip_is_exact(self):
        rng = np.random.default_rng(0)
        tensors = {"a.weight": rng.standard_normal((3, 5)).astype(np.float32),
                   "b.bias": rng.standard_normal(7).astype(np.float32)}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.ncw")
            wio.write_weights(p, sample_meta(), tensors)
            meta, back = wio.read_weights(p)
        self.assertEqual(set(back), set(tensors))
        for k in tensors:
            np.testing.assert_array_equal(back[k], tensors[k])
        self.assertEqual(meta["d_model"], 4)
        np.testing.assert_array_equal(meta["dt_edges"], [5.0, 10.0, 20.0])

    def test_detects_corruption_and_truncation(self):
        tensors = {"a.weight": np.ones((4, 4), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.ncw")
            wio.write_weights(p, sample_meta(), tensors)
            with open(p, "rb") as f:
                raw = bytearray(f.read())
            raw[-100] ^= 1
            with open(p, "wb") as f:
                f.write(raw)
            with self.assertRaises(ValueError):
                wio.read_weights(p)
            with open(p, "wb") as f:
                f.write(raw[:-64])
            with self.assertRaises(ValueError):
                wio.read_weights(p)

    def test_long_names_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                wio.write_weights(os.path.join(d, "w.ncw"), sample_meta(), {"x" * 40: np.ones(2, dtype=np.float32)})

    def test_file_is_aligned_and_sorted(self):
        tensors = {"z": np.ones(3, dtype=np.float32), "a": np.ones((2, 2), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.ncw")
            wio.write_weights(p, sample_meta(), tensors)
            with open(p, "rb") as f:
                raw = f.read()
        self.assertEqual((len(raw) - 8) % 64, 0)
        table = 76 + 8 * (2 * 2 + 2 + 1 + 3)       # header, then 2 targets x2, then 2+1+3 edges
        self.assertEqual(raw[table:table + 2], b"a\0")        # entries are sorted by name
        self.assertEqual(raw[table + 68:table + 70], b"z\0")


if __name__ == "__main__":
    unittest.main()
