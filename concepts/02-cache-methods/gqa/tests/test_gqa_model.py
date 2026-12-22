import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "01-model", "training-python"))

from nc_model.model import build, kv_heads_of_state  # noqa: E402


def tokens(n, L, seed=0):
    r = np.random.default_rng(seed)
    t = np.stack([r.integers(0, 17, (n, L)), r.integers(0, 16, (n, L)), r.integers(0, 12, (n, L)), r.integers(0, 2, (n, L))], axis=2)
    return torch.from_numpy(t.astype(np.int64))


def make(kv, window=16, seed=0):
    torch.manual_seed(seed)
    m = build("transformer", window=window, kv_heads=kv)
    m.eval()
    # break the default symmetry of the biases so a wrong mapping cannot hide
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m


def expand_to_full(g, d=32, heads=4):
    """An ordinary 4-head model whose key/value weights are the grouped model's, copied to every query head of the group."""
    full = build("transformer", window=g.window)
    full.eval()
    kv, hd = g.kv_heads, d // heads
    sd = {k: v.clone() for k, v in g.state_dict().items()}
    for l in range(g.layers):
        w, b = sd[f"blocks.{l}.qkv.weight"], sd[f"blocks.{l}.qkv.bias"]
        rows, brow = [w[:d]], [b[:d]]
        for part in (0, 1):  # keys, then values
            base = d + part * kv * hd
            for h in range(heads):
                src = base + (h // (heads // kv)) * hd
                rows.append(w[src:src + hd]), brow.append(b[src:src + hd])
        sd[f"blocks.{l}.qkv.weight"], sd[f"blocks.{l}.qkv.bias"] = torch.cat(rows), torch.cat(brow)
    full.load_state_dict(sd)
    return full


class ShapeTests(unittest.TestCase):
    def test_the_ordinary_model_keeps_its_original_weights(self):
        m = build("transformer")
        self.assertEqual(tuple(m.state_dict()["blocks.0.qkv.weight"].shape), (96, 32))
        self.assertEqual(sum(p.numel() for p in m.parameters()), 18722)

    def test_grouped_models_have_narrower_key_value_projections(self):
        for kv, rows in ((4, 96), (2, 64), (1, 48)):
            m = build("transformer", kv_heads=kv)
            self.assertEqual(tuple(m.state_dict()["blocks.0.qkv.weight"].shape), (rows, 32))
            self.assertEqual(tuple(m.state_dict()["blocks.1.qkv.bias"].shape), (rows,))
            self.assertEqual(kv_heads_of_state(m.state_dict()), kv)

    def test_parameter_count_drops_by_the_removed_projection_rows(self):
        full = sum(p.numel() for p in build("transformer").parameters())
        for kv in (2, 1):
            removed = 2 * (4 - kv) * 8 * (32 + 1) * 2  # rows removed (keys and values) x (weights + bias) x layers
            self.assertEqual(full - sum(p.numel() for p in build("transformer", kv_heads=kv).parameters()), removed)

    def test_a_head_count_that_does_not_divide_is_refused(self):
        with self.assertRaises(ValueError):
            build("transformer", kv_heads=3)


class OracleTests(unittest.TestCase):
    def test_grouped_attention_equals_an_ordinary_model_with_copied_key_value_weights(self):
        t = tokens(3, 40)
        for kv in (2, 1):
            g = make(kv, seed=kv)
            full = expand_to_full(g)
            with torch.no_grad():
                self.assertTrue(torch.allclose(g(t), full(t), atol=1e-5), f"kv_heads={kv}")

    def test_the_mapping_matters(self):
        # Swapping which group a query head reads must change the answer, or the oracle above could not tell.
        t = tokens(2, 30)
        g = make(2, seed=5)
        full = expand_to_full(g)
        sd = full.state_dict()
        w = sd["blocks.0.qkv.weight"].clone()
        w[32 + 0:32 + 8], w[32 + 24:32 + 32] = w[32 + 24:32 + 32].clone(), w[32 + 0:32 + 8].clone()  # swap key rows of head 0 and head 3
        sd["blocks.0.qkv.weight"] = w
        full.load_state_dict(sd)
        with torch.no_grad():
            self.assertFalse(torch.allclose(g(t), full(t), atol=1e-4))

    def test_the_ordinary_model_is_unchanged_by_the_rewrite(self):
        # kv_heads == heads follows the original code path: same outputs as a manual 4-head attention.
        m = make(None, window=12, seed=3)
        t = tokens(2, 20)
        with torch.no_grad():
            x = m.embed(t)
            bias = m.bias(20, x.device)
            for blk in m.blocks:
                B, L, D = x.shape
                q, k, v = blk.qkv(blk.ln1(x)).chunk(3, dim=-1)
                q, k, v = (a.reshape(B, L, 4, 8).transpose(1, 2) for a in (q, k, v))
                a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
                x = x + blk.proj(a.transpose(1, 2).reshape(B, L, D))
                x = x + blk.fc2(torch.nn.functional.gelu(blk.fc1(blk.ln2(x)), approximate="tanh"))
            want = m.head(m.ln_f(x))
            self.assertTrue(torch.allclose(m(t), want, atol=1e-6))


class BehaviourTests(unittest.TestCase):
    def test_causal_and_windowed_with_grouping(self):
        g = make(2, window=8, seed=2)
        t = tokens(1, 44)
        t2 = t.clone()
        t2[0, 20, 0] = (t2[0, 20, 0] + 3) % 17
        with torch.no_grad():
            a, b = g(t), g(t2)
        self.assertTrue(torch.equal(a[:, :20], b[:, :20]))  # nothing before the change moves
        # two layers, each looking 8 back, reach 2 * 8 - 1 = 15 positions: 20 can still matter up to position 35 but not after
        self.assertTrue(torch.equal(a[:, 36:], b[:, 36:]))
        self.assertFalse(torch.allclose(a[:, 20:28], b[:, 20:28]))


if __name__ == "__main__":
    unittest.main()
