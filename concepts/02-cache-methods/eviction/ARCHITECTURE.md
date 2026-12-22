# Market-aware eviction

## In plain words

When the cache is smaller than the full 128 trades, which trades should it keep? The obvious answer is "the latest ones". The market-aware idea is to keep the trades that mattered, such as large trades or ones that moved the price. This phase tests that idea against the obvious answer, honestly. Result: the obvious answer wins everywhere, and a smaller cache that just keeps the latest trades is a good deal on its own.

Connects to: Decides what stays in the kv cache.

Status: done. Code: the simulator and study in `concepts/02-cache-methods/eviction` (`src/evict_sim.py`, `src/study.py`, 24 tests), and the engine's cache budget option (`make_cache(cache, format, budget)`) in `concepts/01-model/transformer`.

## Purpose

Answer: at the same cache size, does choosing which trades to keep by importance beat keeping the latest ones? Compare on prediction quality (R-squared on the held-out day), against a model trained from scratch for the smaller window, and against random eviction as a control. A null or negative result is a valid outcome and would be reported as such.

## Diagram

```mermaid
flowchart TD
  N["New trade arrives"] --> W{"Cache full?"}
  W -->|"no"| KEEP["Add it"]
  W -->|"yes"| SCORE["Score every cached trade<br/>except the newest quarter, which is protected"]
  SCORE --> POL{"Policy"}
  POL -->|"recent"| R["Drop the oldest"]
  POL -->|"random"| RA["Drop a random one"]
  POL -->|"size, move, size+move, gap"| IM["Drop the least important<br/>by the trade's own size, price move or pause"]
  POL -->|"h2o"| H["Drop the one the model has<br/>looked at least so far"]
  R --> ADD["Add the new trade in the freed slot"]
  RA --> ADD
  IM --> ADD
  H --> ADD
  ADD --> ATT["Attend over what is left<br/>distances measured in real trade numbers"]
  ATT --> CMP["Compare prediction quality<br/>at equal cache size"]
```

Keys and values are computed when a trade arrives and never recomputed, as in a real streaming cache. So what a second-layer key remembers depends on what the cache held when that trade arrived.

## Interfaces

Python (`src/evict_sim.py`): `simulate(model, tokens, budget, policy)` streams a batch of instruments through the model with a cache of at most `budget` trades and returns the model outputs and statistics (evictions, which trades are left). `choose_victim` is the pure rule that picks which trade goes. Policies: `recent`, `random`, `size`, `move` (size of the price change), `size+move`, `gap` (long pause before the trade), `h2o` (the trade that has received the least attention so far, summed over layers and heads). The newest quarter of the budget is always protected for every policy except `recent`. `src/study.py` runs the whole comparison on the test day.

C++: `Engine::make_cache(cache, format, budget)` and `make_paged_cache(..., policy, budget)`. A budget keeps only the latest `min(budget, window)` trades, which is plain recency. Only recency is implemented in C++, because it is the only policy that held up (below). It composes with int8 and with the page pool.

## Data layout and memory

A budget of K trades shrinks the cache in proportion. At fp32, 2 layers and 32 values per key or value: 64 trades are 32,768 bytes, 32 trades 16,384 bytes (full window: 65,536). With int8 per head, 64 trades are 12,288 bytes; with int8 per trade, 32 trades are 4,608 bytes. A paged budget cache holds `ceil(budget / page size)` pages.

## Threading model

Not applicable. One instrument's cache belongs to one thread.

## How it is tested (oracle, differential checks, mutation checks)

Python (`tests/test_evict_sim.py`, 24 tests):
- With policy `recent` and budget equal to the window, the simulation equals the ordinary model on random models; with a smaller budget it equals the ordinary model run with that smaller window (the training-style mask). A budget above the window still respects the window.
- A separate plain-Python, one-instrument implementation (no batching, written independently) must give the same outputs and leave exactly the same trades in the cache for all seven policies and budgets 1, 2, 5, 8, 12.
- The cache never holds more than its budget; recency keeps exactly the newest trades; an importance example with hand-computed survivors; protected trades survive random eviction; outputs never depend on later trades; the eviction rule itself (lowest score, protection counts living entries, ties go to the oldest, rows independent, nothing evictable).

C++ (3 cases in the engine tests): a cache with budget K gives bit for bit the same output as an engine whose model window is K, for K from 1 to 64 and all three formats; a budget changes the answer and the memory as arithmetic says, and a budget above the window changes nothing; a paged budget cache equals the flat budget cache and holds `ceil(K / page size)` pages.

Mutation check on the Python code: deliberate bugs in the importance values, victim rule, protection, cache bookkeeping and attention. The first run (36 bugs) had 10 survivors, which exposed a real problem (the tie-break nudge in the h2o score pointed the wrong way, and was big enough to disturb small attention values) and a missing edge case (a one-trade budget could never evict). I removed the nudge, capped protection so something is always evictable, and added the independent implementation and the survivor checks. Final run: 33 applicable bugs, 32 caught (three more no longer apply because the code they touched is gone); the survivor changes which rows get evicted when nothing is evictable, which can no longer happen, so it is equivalent.

## Expected result and what would count as a surprise

Expected: importance should help a little at small cache sizes, since a large trade is surely worth remembering. A surprise would be the opposite. It happened.

## Measured result

Test day 2023-06-07, 2,000 random chunks of 256 trades from the 184 instruments, scored at positions 127 and later (R-squared of volatility and trade gap over the next 20 trades). The full 128-trade cache scores 0.7269 and 0.7794; the persistence baseline on the same chunks scores 0.6736 and 0.7186. (These differ slightly from the Phase 1 numbers, which used 4,000 chunks.) Each cell is volatility / gap.

| cache size (trades) | recent | random | size | move | size+move | gap | h2o |
|---|---|---|---|---|---|---|---|
| 128 | 0.7269 / 0.7794 | 0.7260 / 0.7779 | 0.7254 / 0.7781 | 0.7257 / 0.7788 | 0.7255 / 0.7782 | 0.7246 / 0.7750 | 0.7261 / 0.7745 |
| 96 | 0.7258 / 0.7780 | 0.7239 / 0.7759 | 0.7228 / 0.7756 | 0.7192 / 0.7771 | 0.7193 / 0.7757 | 0.7205 / 0.7680 | 0.7227 / 0.7692 |
| 64 | 0.7223 / 0.7750 | 0.7188 / 0.7704 | 0.7121 / 0.7689 | 0.6946 / 0.7722 | 0.7073 / 0.7688 | 0.7114 / 0.7517 | 0.7130 / 0.7600 |
| 48 | 0.7187 / 0.7709 | 0.7128 / 0.7630 | 0.7009 / 0.7607 | 0.6675 / 0.7665 | 0.6996 / 0.7602 | 0.7027 / 0.7352 | 0.7013 / 0.7510 |
| 32 | 0.7094 / 0.7605 | 0.6974 / 0.7438 | 0.6805 / 0.7405 | 0.6158 / 0.7524 | 0.6835 / 0.7400 | 0.6869 / 0.7038 | 0.6736 / 0.7272 |
| 16 | 0.6749 / 0.7253 | 0.6488 / 0.6711 | 0.6299 / 0.6681 | 0.4905 / 0.7078 | 0.6304 / 0.6726 | 0.6414 / 0.6316 | 0.5479 / 0.5758 |

At 128, `recent` is the unmodified model; the other policies throw away a trade that is still inside the window, so they only show the cost of that choice.

What the table says:
- Recency is the best policy at every cache size. For every budget from 96 down to 16, the 95% bootstrap interval of each importance policy's R-squared minus recency's is entirely below zero, for both targets. The closest call is the `move` gap interval at budget 96, [-0.0018, -0.0000]. Even random eviction beats the importance policies at 64, 48 and 32 for volatility, and at 16 trades `move` (volatility 0.4905) and `h2o` (gap 0.5758) fall below the persistence baseline.
- Why, as far as I can tell (a hypothesis, not tested): the model was trained with a penalty that grows with distance, so it relies on recent trades and expects them to be there. Keeping old large trades in place of recent ones removes the information it uses most. Training the model with a particular eviction policy in the loop might change this; I did not try.
- A cache of half the size costs little. 64 trades with plain recency: 0.7223 / 0.7750, which is 0.0047 and 0.0044 below the full cache and still far above persistence. At 32 trades the loss is 0.0175 and 0.0188 (0.7094 / 0.7605, still above persistence). At 16 trades the model is about as good as persistence (0.6749 / 0.7253).
- Training for the small cache beats evicting from the big model. A model trained from scratch with a window of 64 scores 0.7247 / 0.7777 (0.0022 and 0.0017 below the full cache). Against recency on the big model at the same cache size its gain is +0.0008 to +0.0041 for volatility and +0.0019 to +0.0035 for the gap (95% interval). A window of 32 scores 0.7160 / 0.7721, a gain over recency at 32 of +0.0043 to +0.0092 and +0.0085 to +0.0142. If the cache size is fixed in advance, retrain; if it has to be changed on the fly, recency on the existing model is the fallback.

Limits: one trained model, one test day, 2,000 chunks; six hand-written importance rules and H2O only; evaluation is in a Python simulation, with the C++ engine checked against the same ordinary-model oracle rather than run through this study; no policy-aware training. The conclusion is "importance as I defined it does not beat recency for this model", not "importance can never help".
