"""The same experiment as context_study.py with the GRU, so that the transformer is not the only model given the
extra inputs. Same features, chunks, steps and seeds.

  python gru_context.py train base|context --seed 0 --features DIR
  python gru_context.py compare --seeds 0 1 2 --features DIR --out context_gru_results.json

DIR must hold the prepared features and meta.json. Use a different DIR from the transformer runs, because the
checkpoints are named the same.
"""
import torch
import torch.nn as nn

import context_study as cs
from nc_model.model import GRUModel


class ContextGRU(GRUModel):
    def __init__(self):
        super().__init__()
        self.context = nn.Linear(cs.N_FEATURES, self.embed.emb_price.embedding_dim)

    def forward(self, tok, feats):
        out, _ = self.gru(self.embed(tok) + self.context(feats))
        return self.head(out)


def build(arm, seed):
    """Both arms start from the same GRU weights for a given seed."""
    torch.manual_seed(seed)
    model = GRUModel()
    if arm == "context":
        extra = ContextGRU()
        extra.load_state_dict(model.state_dict(), strict=False)
        return extra
    return model


def run(model, toks, feats):
    if isinstance(model, ContextGRU):
        return model(torch.from_numpy(toks), torch.from_numpy(feats))
    return model(torch.from_numpy(toks))


if __name__ == "__main__":
    cs.build, cs.run = build, run
    cs.main()
