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
    def __init__(self, d, heads, ff):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)

    def forward(self, x, bias):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q, k, v = (t.reshape(B, L, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))


def alibi_slopes(heads):
    return [2.0 ** (-8.0 * (i + 1) / heads) for i in range(heads)]


class TinyTransformer(nn.Module):
    def __init__(self, d=32, layers=2, heads=4, ff=64, window=WINDOW, n_targets=2):
        super().__init__()
        self.d, self.layers, self.heads, self.ff, self.window = d, layers, heads, ff, window
        self.embed = Embed(d)
        self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))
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


def build(kind, window=WINDOW):
    if kind == "transformer":
        return TinyTransformer(window=window)
    if kind == "gru":
        return GRUModel()
    raise ValueError(kind)
