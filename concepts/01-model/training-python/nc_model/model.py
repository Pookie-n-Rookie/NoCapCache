"""The two models: a tiny causal transformer with ALiBi and a window mask, and a parameter-matched GRU."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tokens as tk

WINDOW = 128


class Embed(nn.Module):
    """Sum of four small embeddings, one per token category."""

    def __init__(self, d):
        super().__init__()
        self.emb_price = nn.Embedding(tk.VOCAB[0], d)
        self.emb_size = nn.Embedding(tk.VOCAB[1], d)
        self.emb_dt = nn.Embedding(tk.VOCAB[2], d)
        self.emb_side = nn.Embedding(tk.VOCAB[3], d)

    def forward(self, tok):
        return self.emb_price(tok[..., 0]) + self.emb_size(tok[..., 1]) + self.emb_dt(tok[..., 2]) + self.emb_side(tok[..., 3])


class Block(nn.Module):
    """Pre-LN block. kv_heads < heads shares each key/value head among heads // kv_heads query heads (grouped-query
    attention); kv_heads == heads is the ordinary model and has exactly the original weights."""

    def __init__(self, d, heads, ff, kv_heads=None):
        super().__init__()
        kv_heads = kv_heads or heads
        if heads % kv_heads:
            raise ValueError("heads must be a multiple of kv_heads")
        self.h, self.kvh = heads, kv_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d + 2 * kv_heads * (d // heads))
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)

    def forward(self, x, bias):
        B, L, D = x.shape
        hd = D // self.h
        q, k, v = self.qkv(self.ln1(x)).split([D, self.kvh * hd, self.kvh * hd], dim=-1)
        q = q.reshape(B, L, self.h, hd).transpose(1, 2)
        k, v = (t.reshape(B, L, self.kvh, hd).transpose(1, 2) for t in (k, v))
        if self.kvh != self.h:  # query head h reads key/value head h // (heads / kv_heads)
            k, v = k.repeat_interleave(self.h // self.kvh, dim=1), v.repeat_interleave(self.h // self.kvh, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))


def alibi_slopes(heads):
    return [2.0 ** (-8.0 * (i + 1) / heads) for i in range(heads)]


class TinyTransformer(nn.Module):
    def __init__(self, d=32, layers=2, heads=4, ff=64, window=WINDOW, n_targets=2, kv_heads=None):
        super().__init__()
        self.d, self.layers, self.heads, self.ff, self.window = d, layers, heads, ff, window
        self.kv_heads = kv_heads or heads
        self.embed = Embed(d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, self.kv_heads) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_targets)
        self.register_buffer("slopes", torch.tensor(alibi_slopes(heads)), persistent=False)

    def bias(self, L, device):
        i = torch.arange(L, device=device)[:, None]
        j = torch.arange(L, device=device)[None, :]
        dist = (i - j).float()
        b = -self.slopes[:, None, None] * dist[None]           # ALiBi: a penalty that grows with distance
        masked = (dist < 0) | (dist >= self.window)             # causal, and only the last `window` tokens
        return b.masked_fill(masked[None], float("-inf"))[None]

    def forward(self, tok):
        x = self.embed(tok)
        bias = self.bias(tok.shape[1], tok.device)
        for blk in self.blocks:
            x = blk(x, bias)
        return self.head(self.ln_f(x))


class GRUModel(nn.Module):
    def __init__(self, d=32, hidden=64, n_targets=2):
        super().__init__()
        self.hidden = hidden
        self.embed = Embed(d)
        self.gru = nn.GRU(d, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, n_targets)

    def forward(self, tok):
        out, _ = self.gru(self.embed(tok))
        return self.head(out)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def kv_heads_of_state(state, d=32, heads=4):
    """Key/value heads of a saved transformer, read from the shape of its first qkv matrix (rows = d + 2 * kv_heads * head size)."""
    return (state["blocks.0.qkv.weight"].shape[0] - d) // 2 // (d // heads)


def build(kind, window=WINDOW, kv_heads=None):
    if kind == "transformer":
        return TinyTransformer(window=window, kv_heads=kv_heads)
    if kind == "gru":
        return GRUModel()
    raise ValueError(kind)
