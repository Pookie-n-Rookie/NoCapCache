# NoCapCache

A C++20 engine that serves one small attention model to many trading instruments at once.

**The question:** how little memory does each instrument need, and what does shrinking it cost?

## Headline numbers

| Result | Number | Read it with |
|---|---|---|
| Less cache memory per instrument | **10.7x** (65,536 to 6,144 bytes) | R-squared 0.725 / 0.785 to 0.723 / 0.785; needs retraining; one test day |
| Faster per trade with the KV cache | **about 45x** (135 to 3 us, median) | One instrument, against recomputing 128 trades |
| Median time at 184 instruments | **11.7 to 3.5 us** with int8 | Part of the gain may be memory layout |
| C++ engine against PyTorch | **within 0.000001** | Trained model, 40 test chunks |

## The short answer

![Cache memory per instrument next to prediction quality](concepts/06-showcase/headline.png)

The saved notes (the KV cache) for one instrument fall from 65,536 bytes to 6,144 bytes, 10.7 times less, and prediction quality stays within about 0.002 R-squared.

**Read this next to it:** a GRU that keeps only 256 bytes per instrument predicts slightly better than this model (0.728 / 0.792 against 0.725 / 0.785). So on this task attention is not the best choice. What this project shows is how to make an attention cache small and fast to serve, and what each step costs.

## In plain words

Something watches many coins at once. For each one, a small model reads the recent trades and guesses how busy and how jumpy the next few will be. The model keeps notes on past trades so it does not reread them. Across hundreds of coins the notes no longer fit in the processor's fast memory, and everything slows down. This project makes the notes smaller and measures what happens.

## How it works

```mermaid
flowchart LR
  T["Trade"] --> R["Router thread"]
  R -->|"lock-free queue"| W["Worker that owns<br/>this instrument"]
  W --> C["Write this trade's key and value<br/>into the instrument's cache"]
  C --> A["Attention over the<br/>last 128 trades"]
  A --> P["Two numbers: volatility and<br/>trade gap over the next 20 trades"]
```

**Attention with a distance penalty.** Older trades count less, with a different slope $m_h$ for each head, so no position table is needed and the window can slide:

$$\mathrm{score}_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_h}} - m_h\,(i-j)$$

**int8 cache.** One byte per number plus one scale per group, with an error of at most half a step:

$$s = \frac{\max_i |x_i|}{127},\qquad \hat x_i = s \cdot \mathrm{round}(x_i / s),\qquad |x_i - \hat x_i| \le \frac{s}{2}$$

**Cache size.** $L$ layers, $S$ slots, $w$ numbers per key or value, $b$ bytes per number, $g$ int8 scale groups (the second term is for int8 only):

$$\mathrm{bytes} = 2LSwb + 8LSg$$

## What each step does

Quality is R-squared for volatility / trade gap over the next 20 trades, on one held-out day (higher is better).

| Cache | Bytes per instrument | Quality | Median time per trade, 184 instruments |
|---|---|---|---|
| Full, 32-bit floats | 65,536 | 0.7246 / 0.7847 | 11.7 us |
| int8, one scale per head | 24,576 | 0.7246 / 0.7847 | 4.0 us |
| int8, one scale per trade | 18,432 | 0.7246 / 0.7847 | 3.5 us |
| int8 and one shared key/value head (retrained) | 6,144 | 0.7232 / 0.7854 | not measured |

**About the speed column:** smaller is not the whole story. A full-size float cache stored in pages took 4.0 us at 184 instruments, against 11.7 us for the same bytes in one block, so much of that gap looks like memory layout rather than size. The likely cause has not been tested ([details](concepts/05-benchmarks/cache-cliff/ARCHITECTURE.md)).

Keeping fewer trades is a second lever. It was scored on a different sample, where the full cache gets 0.7269 / 0.7794:

| Trades kept | Bytes per instrument (floats) | Quality |
|---|---|---|
| latest 64 | 32,768 | 0.7223 / 0.7750 |
| latest 32 | 16,384 | 0.7094 / 0.7605 |

For comparison, a straight-line fit on the last 20 trades scores 0.681 / 0.728.

## What is in the engine

**Core, answers the question**
- [The model](concepts/01-model/transformer/ARCHITECTURE.md), [KV cache](concepts/02-cache-methods/kv/ARCHITECTURE.md), [int8](concepts/02-cache-methods/int8-quant/ARCHITECTURE.md), [shared keys and values](concepts/02-cache-methods/gqa/ARCHITECTURE.md)
- [Which trades to keep](concepts/02-cache-methods/eviction/ARCHITECTURE.md) and [latency against instrument count](concepts/05-benchmarks/cache-cliff/ARCHITECTURE.md)

**Needed to serve it**
- [Sharding across cores](concepts/03-concurrency/sharding-pinning/ARCHITECTURE.md) through a [lock-free queue](concepts/03-concurrency/spsc-queue/ARCHITECTURE.md)
- [Skipping stale trades](concepts/04-burst-handling/conflation/ARCHITECTURE.md) when a worker falls behind

**Side experiments, not needed for the main result**
- [Page pool](concepts/02-cache-methods/page-pool/ARCHITECTURE.md): saves no memory once every instrument has a full window
- [False sharing](concepts/03-concurrency/false-sharing/ARCHITECTURE.md) and [queue comparison](concepts/05-benchmarks/queue-compare/ARCHITECTURE.md): checks on engineering choices

## Does longer history help?

The models were also given running averages of price-move size and time between trades (over about 100 and 1,000 trades), plus each instrument's usual level. Average of 3 training seeds, R-squared for volatility / trade gap, on the **validation day**, so not comparable with the test-day numbers above:

| Model | Recent trades only | Plus longer history |
|---|---|---|
| Transformer | 0.715 / 0.774 | 0.783 / 0.784 |
| GRU | 0.729 / 0.782 | 0.786 / 0.790 |

Both models gain in every seed (each 95% interval is above zero), mostly on volatility. So the gain comes from the extra inputs, not from attention, and the GRU stays slightly ahead with or without them.

## How this compares with public work

These ideas come from large language model serving and are applied here to a very small model on a CPU. The numbers are not comparable across projects; only the ideas are.

| Idea here | Public work | What is different here |
|---|---|---|
| One shared key/value head | [Multi-query attention](https://arxiv.org/abs/1911.02150) and [grouped-query attention](https://arxiv.org/abs/2305.13245) | Retrained from scratch, on a model with 4 heads |
| Fixed-size pages from a pool | [PagedAttention, vLLM](https://arxiv.org/abs/2309.06180), which reports near-zero cache memory waste | Every instrument soon fills its whole window, so no memory is saved at steady state |
| int8 keys and values | [KIVI](https://arxiv.org/abs/2402.02750) goes down to 2 bits | Only 8 bits were tried |
| Keeping important trades | [H2O](https://arxiv.org/abs/2306.14048) keeps recent tokens plus heavily attended ones | Here plain recency did better, for this one small model |

For market data, the [STAC-ML Markets inference benchmark](https://developer.nvidia.com/blog/achieving-single-digit-microsecond-latency-inference-for-capital-markets/) measures LSTM models, which keep a small fixed state like the GRU here. NVIDIA reports 4.70 us at the 99th percentile for its smallest model on a GH200. That is a different model on different hardware, so it says nothing about how fast this engine is by comparison.

## Layout
- `concepts/` one folder per idea, each with an ARCHITECTURE.md: a plain-language intro, a diagram, the design and the measured result
- `web/` the showcase site (Next.js, static export): one 3D stage with six chapters (cache, the live model, shrinking, scale, serving, results) and a Data button for the measured charts and tables. Run it with `cd web && npm install && npm run dev`, or `npm run build` for a static `out/` folder. `npm run sync` copies the measured result files into the site. The site also runs the trained transformer in the browser on made-up trades, using `web/public/model/transformer.ncw`; `npm run check:model` compares it with PyTorch
- `concepts/06-showcase/dashboard/dashboard.html` a self-contained dashboard, open it in a browser (no server)
- `docs/` [system design](docs/ARCHITECTURE.md), [glossary](docs/glossary.md), [progress](docs/progress.md)
- `tools/` data download and conversion scripts
- `data/` local only, never committed

Measured on one laptop (Ryzen 5 5600H) under WSL2, with one week of data.

## Data
Binance public market data from data.binance.vision: USD-M futures aggregated trades for 184 instruments, 2023-06-01 to 2023-06-07. It is downloaded locally by the scripts in `tools/`. Raw and converted data files are never committed or redistributed.

The data is provided by Binance under CC BY-NC-SA 4.0 and the Binance Vision dataset terms. Results, charts and anything derived from it are shared here with attribution to Binance Vision, under the same non-commercial licence. This project is for learning and is not affiliated with or endorsed by Binance.
