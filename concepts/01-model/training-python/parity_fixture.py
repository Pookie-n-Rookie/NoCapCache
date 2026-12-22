"""Record the PyTorch model's outputs for the C++ parity check.

  python parity_fixture.py random OUT_DIR      small random-weight models of several shapes (no data needed)
  python parity_fixture.py trained OUT_DIR     the trained transformer on real test-day chunks
                                               (NC_MODELS picks the model folder; NC_WINDOW its window, default 128;
                                               grouped key/value heads are read from the weights)

Writes NAME.ncw (weights) and NAME.ncp (fixture) for each case; then run nc_parity WEIGHTS FIXTURE.
"""
import json
import os
import struct
import sys

import numpy as np
import torch

from nc_model import tokens as tk
from nc_model.model import TinyTransformer, kv_heads_of_state
from nc_model.weights_io import TRANSFORMER, write_weights


def meta_for(model, extra=None):
    m = {"model_type": TRANSFORMER, "d_model": model.d, "n_layers": model.layers, "n_heads": model.heads,
         "d_ff": model.ff, "window": model.window, "gru_hidden": 0, "vocab": list(tk.VOCAB),
         "y_mean": [0.9, 2.1], "y_std": [0.5, 1.5], "ret_edges": [0.1, 0.2], "size_edges": [1.0, 2.0], "dt_edges": [5.0]}
    m.update(extra or {})
    return m


def write_case(out_dir, name, model, toks):
    model.eval()
    with torch.no_grad():
        y = model(torch.from_numpy(toks.astype(np.int64))).numpy().astype("<f4")
    tensors = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    write_weights(os.path.join(out_dir, name + ".ncw"), meta_for(model), tensors)
    with open(os.path.join(out_dir, name + ".ncp"), "wb") as f:
        f.write(b"NCPARITY" + struct.pack("<II", toks.shape[0], toks.shape[1]))
        f.write(np.ascontiguousarray(toks, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(y).tobytes())
    print("wrote", name, toks.shape, "max |y| =", float(np.abs(y).max()))


def random_tokens(rng, n, L):
    return np.stack([rng.integers(0, v, size=(n, L)) for v in tk.VOCAB], axis=-1)


def main():
    kind, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    if kind == "random":
        # shapes chosen to hit: window shorter than the context, window longer, odd lengths, several head counts
        cases = [("r_default", dict(), 6, 40), ("r_smallwin", dict(window=10), 6, 37),
                 ("r_wide", dict(d=64, heads=4, ff=96, layers=3, window=20), 4, 45),
                 ("r_onehead", dict(d=16, heads=2, ff=24, layers=1, window=5), 6, 13),
                 ("r_len1", dict(window=128), 4, 1), ("r_long", dict(window=128), 2, 300),
                 # grouped-query attention: two shared key/value heads, one shared head, and 8 query heads over 2 groups
                 ("r_gqa2", dict(kv_heads=2), 6, 40), ("r_gqa1", dict(kv_heads=1, window=10), 6, 37),
                 ("r_gqa_wide", dict(d=64, heads=8, ff=96, layers=3, window=20, kv_heads=2), 4, 45)]
        for name, kw, n, L in cases:
            torch.manual_seed(len(name))
            model = TinyTransformer(**kw)
            for n_, p in model.named_parameters():   # larger than default init so the layers do real work
                if n_.endswith(("ln1.weight", "ln2.weight", "ln_f.weight")):
                    torch.nn.init.normal_(p, 1.0, 0.2)
                else:
                    torch.nn.init.normal_(p, 0.0, 0.5 if p.dim() > 1 else 0.2)
            write_case(out_dir, name, model, random_tokens(rng, n, L))
    else:
        from nc_model import data, events as ev
        models = os.environ.get("NC_MODELS", "/root/nc-models")
        events = os.environ.get("NC_EVENTS", "/root/ev_full")
        with open(os.path.join(models, "meta.json")) as f:
            m = json.load(f)
        buckets = tk.Buckets(np.array(m["ret_edges"]), np.array(m["size_edges"]), np.array(m["dt_edges"]))
        files = data.usable(ev.list_files(events, data.TEST_DAYS), 256)
        toks, *_ = data.sample(files, buckets, 40, 256, np.random.default_rng(99))
        state = torch.load(os.path.join(models, "transformer.pt"), map_location="cpu")
        model = TinyTransformer(window=int(os.environ.get("NC_WINDOW", 128)), kv_heads=kv_heads_of_state(state))
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            y = model(torch.from_numpy(toks.astype(np.int64))).numpy().astype("<f4")
        tensors = {k: v.detach().numpy() for k, v in model.state_dict().items()}
        write_weights(os.path.join(out_dir, "trained.ncw"), meta_for(model, {
            "y_mean": m["y_mean"], "y_std": m["y_std"], "ret_edges": m["ret_edges"], "size_edges": m["size_edges"], "dt_edges": m["dt_edges"]}), tensors)
        with open(os.path.join(out_dir, "trained.ncp"), "wb") as f:
            f.write(b"NCPARITY" + struct.pack("<II", toks.shape[0], toks.shape[1]))
            f.write(np.ascontiguousarray(toks, dtype=np.uint8).tobytes())
            f.write(np.ascontiguousarray(y).tobytes())
        print("wrote trained", toks.shape)


if __name__ == "__main__":
    main()
