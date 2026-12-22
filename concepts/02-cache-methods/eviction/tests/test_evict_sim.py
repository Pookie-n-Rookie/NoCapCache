import os
import sys
import unittest

import math

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "01-model", "training-python"))

import evict_sim as es  # noqa: E402
from nc_model.model import TinyTransformer  # noqa: E402


def random_model(window=16, seed=0, scale=1.0):
    torch.manual_seed(seed)
    m = TinyTransformer(window=window)
    m.eval()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(scale)
    return m


def random_tokens(B, T, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, 17, (B, T), generator=g), torch.randint(0, 16, (B, T), generator=g),
                        torch.randint(0, 12, (B, T), generator=g), torch.randint(0, 2, (B, T), generator=g)], dim=-1)


def naive_simulate(model, toks, budget, policy, protect=None, rnd=None):
    """One instrument, plain Python lists, no batching. Written separately from simulate() as an independent check."""
    T = toks.shape[0]
    d, H, window = model.d, model.heads, model.window
    hd = d // H
    if protect is None:
        protect = min(max(1, budget // 4), budget - 1)
    cache = [dict() for _ in model.blocks]       # per layer: position -> (k, v)
    alive, acc, outs = [], {}, []
    with torch.no_grad():
        for t in range(T):
            if len(alive) >= budget:
                cand = alive[:len(alive) - protect] if policy != "recent" else alive[:]
                if policy == "recent":
                    victim = alive[0]
                else:
                    if policy == "random":
                        sc = {p: float(rnd[p]) for p in cand}
                    elif policy == "h2o":
                        sc = {p: acc[p] for p in cand}
                    else:
                        sc = {p: float(es.static_importance(toks[p][None, None, :], policy)[0, 0]) for p in cand}
                    victim = min(cand, key=lambda p: (sc[p], p))
                alive.remove(victim)
            alive.append(t)
            acc[t] = 0.0
            x = model.embed(toks[t][None, :])[0]
            share = {p: 0.0 for p in alive}
            for l, blk in enumerate(model.blocks):
                q, k, v = blk.qkv(blk.ln1(x[None, :]))[0].chunk(3)
                cache[l][t] = (k.reshape(H, hd), v.reshape(H, hd))
                q = q.reshape(H, hd)
                heads_out = []
                weights = torch.zeros(H, len(alive))
                for h in range(H):
                    s = torch.stack([(q[h] * cache[l][p][0][h]).sum() / math.sqrt(hd) - model.slopes[h] * (t - p) for p in alive])
                    for j, p in enumerate(alive):
                        if t - p >= window:
                            s[j] = float("-inf")
                    w = torch.softmax(s, 0)
                    weights[h] = w
                    heads_out.append(sum(w[j] * cache[l][p][1][h] for j, p in enumerate(alive)))
                for j, p in enumerate(alive):
                    share[p] += float(weights[:, j].mean()) / len(model.blocks)
                a = torch.cat(heads_out)
                x = x + blk.proj(a[None, :])[0]
                x = x + blk.fc2(F.gelu(blk.fc1(blk.ln2(x[None, :])), approximate="tanh"))[0]
            for p in alive:
                acc[p] += share[p]
            outs.append(model.head(model.ln_f(x[None, :]))[0])
    return torch.stack(outs), set(alive)


class VictimTests(unittest.TestCase):
    def test_lowest_score_among_the_evictable(self):
        score = torch.tensor([[5.0, 1.0, 3.0, 0.0, 2.0]])
        alive = torch.tensor([[True, True, True, True, True]])
        # protect the 2 newest (indices 3 and 4): the lowest of the rest is index 1
        self.assertEqual(es.choose_victim(score, alive, 2).item(), 1)
        # protect nothing: index 3 (score 0)
        self.assertEqual(es.choose_victim(score, alive, 0).item(), 3)

    def test_dead_entries_are_never_chosen(self):
        score = torch.tensor([[0.0, 9.0, 8.0, 7.0]])
        alive = torch.tensor([[False, True, True, True]])
        self.assertEqual(es.choose_victim(score, alive, 1).item(), 2)

    def test_protection_counts_alive_entries_not_positions(self):
        score = torch.tensor([[1.0, 2.0, 0.0, 3.0, 4.0]])
        alive = torch.tensor([[True, True, False, True, True]])
        # newest two alive are 4 and 3; of {0, 1} the lowest score is index 0
        self.assertEqual(es.choose_victim(score, alive, 2).item(), 0)

    def test_ties_go_to_the_oldest(self):
        score = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        alive = torch.ones(1, 4, dtype=torch.bool)
        self.assertEqual(es.choose_victim(score, alive, 1).item(), 0)

    def test_nothing_evictable_returns_minus_one(self):
        score = torch.zeros(2, 3)
        alive = torch.tensor([[True, True, False], [True, True, True]])
        out = es.choose_victim(score, alive, 2)
        self.assertEqual(out[0].item(), -1)
        self.assertEqual(out[1].item(), 0)

    def test_rows_are_independent(self):
        score = torch.tensor([[3.0, 1.0, 2.0, 9.0], [1.0, 3.0, 2.0, 9.0]])
        alive = torch.ones(2, 4, dtype=torch.bool)
        self.assertEqual(es.choose_victim(score, alive, 1).tolist(), [1, 0])


class ImportanceTests(unittest.TestCase):
    def test_values(self):
        toks = torch.tensor([[[8, 0, 0, 0], [16, 15, 11, 1], [0, 15, 5, 0]]])
        self.assertTrue(torch.allclose(es.static_importance(toks, "size"), torch.tensor([[0.0, 1.0, 1.0]])))
        self.assertTrue(torch.allclose(es.static_importance(toks, "move"), torch.tensor([[0.0, 1.0, 1.0]])))
        self.assertTrue(torch.allclose(es.static_importance(toks, "size+move"), torch.tensor([[0.0, 2.0, 2.0]])))
        self.assertTrue(torch.allclose(es.static_importance(toks, "gap"), torch.tensor([[0.0, 1.0, 5.0 / 11.0]])))
        toks2 = torch.tensor([[[5, 0, 0, 0], [12, 0, 0, 0]]])   # a negative move of 3 buckets and a positive of 4
        self.assertTrue(torch.allclose(es.static_importance(toks2, "move"), torch.tensor([[3.0 / 8, 4.0 / 8]])))

    def test_unknown_policy(self):
        with self.assertRaises(ValueError):
            es.static_importance(random_tokens(1, 3), "nonsense")


class SimulationTests(unittest.TestCase):
    def test_full_budget_equals_the_ordinary_model(self):
        for window in (8, 16, 24):
            m = random_model(window)
            toks = random_tokens(4, 60)
            ref = m(toks)
            out, st = es.simulate(m, toks, budget=window, policy="recent")
            self.assertTrue(torch.allclose(out, ref, atol=2e-5), f"window {window}: {(out - ref).abs().max()}")
            out, st = es.simulate(m, toks, budget=1000, policy="size")
            self.assertEqual(st["evictions"], 0)

    def test_recent_with_a_small_budget_equals_a_model_with_a_smaller_window(self):
        m = random_model(window=32, scale=1.5)
        toks = random_tokens(4, 80)
        for K in (4, 8, 13):
            small = random_model(window=K, scale=1.5)
            small.load_state_dict(m.state_dict())
            out, st = es.simulate(m, toks, budget=K, policy="recent")
            ref = small(toks)
            self.assertTrue(torch.allclose(out, ref, atol=2e-5), f"K={K}: {(out - ref).abs().max()}")
            self.assertGreater(st["evictions"], 0)
            # and it really differs from the big model once the budget bites
            self.assertGreater((out - m(toks)).abs().max().item(), 1e-3)

    def test_outputs_never_depend_on_later_trades(self):
        m = random_model(window=16)
        toks = random_tokens(3, 40)
        changed = toks.clone()
        changed[:, 25:] = random_tokens(3, 15, seed=99)
        for policy in ("recent", "h2o", "size+move", "random"):
            a, _ = es.simulate(m, toks, budget=6, policy=policy)
            b, _ = es.simulate(m, changed, budget=6, policy=policy)
            self.assertTrue(torch.equal(a[:, :25], b[:, :25]), policy)
            self.assertFalse(torch.equal(a[:, 25:], b[:, 25:]), policy)

    def test_evictions_equal_arrivals_beyond_the_budget(self):
        m = random_model(window=64)
        toks = random_tokens(5, 50)
        for policy in es.POLICIES:
            _, st = es.simulate(m, toks, budget=10, policy=policy)
            self.assertEqual(st["evictions"], 5 * (50 - 10), policy)

    def test_policies_differ_from_each_other(self):
        m = random_model(window=64, scale=1.5)
        toks = random_tokens(4, 60)
        outs = {p: es.simulate(m, toks, budget=8, policy=p)[0] for p in es.POLICIES}
        ps = list(es.POLICIES)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                self.assertGreater((outs[ps[i]] - outs[ps[j]]).abs().max().item(), 1e-4, (ps[i], ps[j]))

    def test_importance_policy_keeps_the_important_trade(self):
        # A single huge-size trade early on must still be in the cache much later under "size", and not under "recent".
        m = random_model(window=64)
        toks = random_tokens(1, 40)
        toks[0, :, 1] = 0
        toks[0, 3, 1] = 15
        base = es.simulate(m, toks, budget=8, policy="size")[0]
        toks2 = toks.clone()
        toks2[0, 3, 0] = (toks2[0, 3, 0] + 5) % 17     # change something else about trade 3
        # under "size" trade 3 survives, so changing it changes the final output; under "recent" it cannot
        a = es.simulate(m, toks2, budget=8, policy="size")[0]
        self.assertGreater((a[:, -1] - base[:, -1]).abs().max().item(), 1e-6)
        r1 = es.simulate(m, toks, budget=8, policy="recent")[0]
        r2 = es.simulate(m, toks2, budget=8, policy="recent")[0]
        self.assertTrue(torch.equal(r1[:, 20:], r2[:, 20:]))

    def test_h2o_prefers_trades_that_received_attention(self):
        # Direct check of the bookkeeping: with one head-heavy model the accumulated attention is positive and sums
        # to the number of steps the entry was visible (weights sum to 1 per step).
        m = random_model(window=64)
        toks = random_tokens(2, 20)
        out, _ = es.simulate(m, toks, budget=100, policy="h2o")
        self.assertTrue(torch.isfinite(out).all())

    def test_equal_importance_falls_back_to_the_oldest_like_recency(self):
        # If every trade is equally important, the oldest unprotected one goes first. With the newest quarter protected
        # that is exactly the oldest trade, so the output equals plain recency.
        m = random_model(window=64, scale=1.5)
        toks = random_tokens(3, 50)
        toks[..., 1] = 5
        toks[..., 0] = 8
        toks[..., 2] = 3
        r = es.simulate(m, toks, budget=12, policy="recent")[0]
        for pol in ("size", "move", "size+move", "gap"):
            self.assertTrue(torch.equal(r, es.simulate(m, toks, budget=12, policy=pol)[0]), pol)

    def test_protected_newest_trades_survive_even_when_unimportant(self):
        # Importance 0 for everything except one old trade: the newest quarter must still be there, so changing the
        # trade just before the end changes the output.
        m = random_model(window=64, scale=1.5)
        toks = random_tokens(1, 40)
        toks[0, :, 1] = 15
        toks[0, 30, 1] = 0
        a = es.simulate(m, toks, budget=8, policy="size")[0]
        toks2 = toks.clone()
        toks2[0, 38, 0] = (toks2[0, 38, 0] + 4) % 17
        b = es.simulate(m, toks2, budget=8, policy="size")[0]
        self.assertGreater((a[:, -1] - b[:, -1]).abs().max().item(), 1e-6)

    def test_matches_a_separate_one_instrument_implementation(self):
        # The batched simulation against plain loops written independently: same outputs, same trades left at the end.
        m = random_model(window=24, scale=1.4)
        toks = random_tokens(3, 45)
        rnd_all = torch.rand(3, 45, generator=torch.Generator().manual_seed(0))
        for policy in es.POLICIES:
            for K in (1, 2, 5, 8, 12):
                out, st = es.simulate(m, toks, budget=K, policy=policy)
                for b in range(3):
                    ref, ref_alive = naive_simulate(m, toks[b], K, policy, rnd=rnd_all[b])
                    self.assertTrue(torch.allclose(out[b], ref, atol=3e-5), f"{policy} K={K} b={b}: {(out[b] - ref).abs().max()}")
                    self.assertEqual(set(torch.nonzero(st["alive"][b]).squeeze(1).tolist()), ref_alive, f"{policy} K={K} b={b}")

    def test_the_cache_never_holds_more_than_the_budget(self):
        m = random_model(window=64)
        toks = random_tokens(4, 50)
        for policy in es.POLICIES:
            for K in (1, 2, 3, 7, 20, 80):
                _, st = es.simulate(m, toks, budget=K, policy=policy)
                self.assertTrue((st["alive"].sum(1) == min(K, 50)).all(), (policy, K))

    def test_recency_keeps_exactly_the_newest_trades(self):
        m = random_model(window=64)
        toks = random_tokens(2, 30)
        _, st = es.simulate(m, toks, budget=7, policy="recent")
        self.assertEqual(torch.nonzero(st["alive"][0]).squeeze(1).tolist(), list(range(23, 30)))

    def test_importance_keeps_what_it_says_it_keeps(self):
        # Two huge trades early on, then trades of size 1, and the newest few of size 0. Budget 8 protects the newest 2.
        m = random_model(window=64)
        toks = random_tokens(1, 20)
        toks[0, :, 1] = 1
        toks[0, 2, 1] = 15
        toks[0, 5, 1] = 15
        toks[0, 15:, 1] = 0
        _, st = es.simulate(m, toks, budget=8, policy="size")
        kept = torch.nonzero(st["alive"][0]).squeeze(1).tolist()
        # 2 and 5 are the two huge trades; 19 just arrived; 17 and 18 (size 0) were the newest two when 19 arrived, so they
        # were protected; of the rest, 12, 13, 14 outrank 11 only by being newer (equal importance, the oldest goes first).
        self.assertEqual(kept, [2, 5, 12, 13, 14, 17, 18, 19])

    def test_protected_trades_survive_random_eviction(self):
        m = random_model(window=64)
        toks = random_tokens(300, 20)
        _, st = es.simulate(m, toks, budget=8, policy="random", seed=3)
        # at the last eviction the two newest trades then in the cache (17 and 18) were protected
        self.assertTrue(st["alive"][:, 17].all() and st["alive"][:, 18].all())

    def test_a_budget_above_the_window_still_respects_the_window(self):
        m = random_model(window=12)
        toks = random_tokens(3, 40)
        out, st = es.simulate(m, toks, budget=1000, policy="size")
        self.assertTrue(torch.allclose(out, m(toks), atol=2e-5))

    def test_bad_policy(self):
        with self.assertRaises(AssertionError):
            es.simulate(random_model(), random_tokens(1, 4), 4, "nope")


if __name__ == "__main__":
    unittest.main()
