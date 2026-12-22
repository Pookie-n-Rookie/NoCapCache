"""Export a trained checkpoint to the weight file. Usage: python export_weights.py transformer|gru [--models DIR] [--out FILE]"""
import argparse
import json
import os

import torch

from nc_model import tokens as tk
from nc_model.model import build, kv_heads_of_state
from nc_model.weights_io import GRU, TRANSFORMER, write_weights


def export(kind, models_dir, out, window=128):
    with open(os.path.join(models_dir, "meta.json")) as f:
        m = json.load(f)
    state = torch.load(os.path.join(models_dir, f"{kind}.pt"), map_location="cpu")
    model = build(kind, window=window, kv_heads=kv_heads_of_state(state) if kind == "transformer" else None)
    model.load_state_dict(state)
    tensors = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    meta = {
        "model_type": TRANSFORMER if kind == "transformer" else GRU,
        "d_model": model.embed.emb_price.embedding_dim,
        "n_layers": getattr(model, "layers", 0), "n_heads": getattr(model, "heads", 0),
        "d_ff": getattr(model, "ff", 0), "window": getattr(model, "window", 0),
        "gru_hidden": getattr(model, "hidden", 0),
        "vocab": list(tk.VOCAB),
        "y_mean": m["y_mean"], "y_std": m["y_std"],
        "ret_edges": m["ret_edges"], "size_edges": m["size_edges"], "dt_edges": m["dt_edges"],
    }
    write_weights(out, meta, tensors)
    return meta, tensors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["transformer", "gru"])
    ap.add_argument("--models", default="/root/nc-models")
    ap.add_argument("--out", default=None)
    ap.add_argument("--window", type=int, default=128, help="attention window the model was trained with")
    a = ap.parse_args()
    out = a.out or os.path.join(a.models, f"{a.kind}.ncw")
    export(a.kind, a.models, out, a.window)
    print("wrote", out, os.path.getsize(out), "bytes")
