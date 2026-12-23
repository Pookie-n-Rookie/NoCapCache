"""Records PyTorch outputs that scripts/check-model.mjs compares the browser model with.
Run in the training environment: python web/scripts/make-model-fixture.py /root/nc-models"""
import json
import os
import sys

import numpy as np
import torch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", "concepts", "01-model", "training-python"))
from nc_model import tokens as tk  # noqa: E402
from nc_model.model import build  # noqa: E402

models = sys.argv[1]
model = build("transformer")
model.load_state_dict(torch.load(os.path.join(models, "transformer.pt"), map_location="cpu"))
model.eval()
with open(os.path.join(models, "meta.json")) as f:
    meta = json.load(f)
buckets = tk.Buckets(*(np.array(meta[k]) for k in ("ret_edges", "size_edges", "dt_edges")))
rng = np.random.default_rng(7)
sequences = []
for _ in range(3):  # 200 trades each, so the 128-trade window slides
    tok = np.stack([rng.integers(0, v, 200) for v in tk.VOCAB], axis=1)
    with torch.no_grad():
        out = model(torch.from_numpy(tok[None]))[0].numpy()
    sequences.append({"tokens": tok.tolist(), "outputs": out.tolist()})
# made-up trades and the tokens the training code gives them
ret = np.array([0.0, 0.01, -0.01, 0.5, -0.5, 3.0, -3.0, 40.0, -40.0, meta["ret_edges"][2]])
notional = np.array([1.0, 50.0, 200.0, 1e3, 5e3, 2e4, 1e5, 1e6, meta["size_edges"][4], 10.0])
dt = np.array([0, 1, 2, 5, 20, 100, 500, 2000, 60000, 0])
side = np.arange(10) % 2
trades = [{"retBps": float(r), "notional": float(n), "dtMs": int(d), "side": int(s)} for r, n, d, s in zip(ret, notional, dt, side)]
with open(os.path.join(here, "model-fixture.json"), "w") as f:
    json.dump({"sequences": sequences, "trades": trades, "tokens": buckets.tokenize(ret, notional, dt, side).tolist()}, f)
print("written")
