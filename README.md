<h1 align="center">NoCapCache</h1>

<p align="center">
  <b>Many small transformers, one cache budget.</b><br>
  A C++ engine that serves one attention model to many trading instruments, and measures what it costs<br>
  to shrink its memory: 65,536 bytes per instrument down to 6,144, with R-squared within 0.002.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=for-the-badge&labelColor=555555&logo=cplusplus&logoColor=white" alt="C++ 20">
  <img src="https://img.shields.io/badge/SIMD-AVX2-7952B3?style=for-the-badge&labelColor=555555" alt="SIMD AVX2">
  <img src="https://img.shields.io/badge/Python-offline_training-3776AB?style=for-the-badge&labelColor=555555&logo=python&logoColor=white" alt="Python offline training">
  <img src="https://img.shields.io/badge/Next.js-3D_visualizer-000000?style=for-the-badge&labelColor=555555&logo=nextdotjs&logoColor=white" alt="Next.js 3D visualizer">
  <img src="https://img.shields.io/badge/Data-public_market_data-64748B?style=for-the-badge&labelColor=555555" alt="Data public market data">
</p>

**Status:** the engine runs: KV cache, int8, shared key/value heads, page pool, sharding across cores and burst handling, measured on one laptop with one week of public trade data. A 3D site in [`web/`](web/) shows it and runs the trained model in the browser. Not production software, and not a trading system.

![Cache memory per instrument next to prediction quality](concepts/06-showcase/headline.png)

## Architecture

An arrow means **passes to**.

```mermaid
flowchart TD
    T(["Trade"]) --> R["1. Router<br/>finds the owner of the instrument"]
    R -->|"2. lock-free queue"| W["3. Worker<br/>skips stale trades in a burst"]
    W -->|"one token"| M["4. Model<br/>attention, distance penalty"]
    M <-->|"read, append"| C["5. Cache<br/>keys and values per instrument"]
    M --> P(["Volatility and trade gap,<br/>next 20 trades"])
    W -.->|metrics ring| D["6. Dashboard<br/>never blocks the worker"]
```

### One trade

1. The **Router** hands it to the worker that owns this instrument.
2. It waits in that worker's **queue**. Nothing is shared between workers, so no locks are needed.
3. The **Worker** takes it. With conflation on, a newer trade of the same instrument may replace it.
4. The **Model** turns it into one small token and computes only that token's query, key and value.
5. The **Cache** stores the new key and value. Attention reads the last 128 trades from it.
6. Two numbers come out, and the worker records how long it took.

### Parts and their formulas

| Part | What it does | Main formula |
|---|---|---|
| [Model](concepts/01-model/transformer/ARCHITECTURE.md) | older trades count less, slope $m_h$ per head | $\frac{q_i \cdot k_j}{\sqrt{d_h}} - m_h (i-j)$ |
| [KV cache](concepts/02-cache-methods/kv/ARCHITECTURE.md) | never rereads old trades | $2LSwb$ bytes per instrument |
| [int8](concepts/02-cache-methods/int8-quant/ARCHITECTURE.md) | one byte per number, one scale per group | $s = \max_i \lvert x_i \rvert / 127$ |
| [Shared heads](concepts/02-cache-methods/gqa/ARCHITECTURE.md) | 4 query heads read 4, 2 or 1 sets | head $h$ reads set $\lfloor h / (H/G) \rfloor$ |
| [Eviction](concepts/02-cache-methods/eviction/ARCHITECTURE.md) | chooses which trades to keep | keep the latest $N$ |
| [Sharding](concepts/03-concurrency/sharding-pinning/ARCHITECTURE.md) and [queue](concepts/03-concurrency/spsc-queue/ARCHITECTURE.md) | one owner per instrument, pinned to a core | full when $\mathrm{tail} - \mathrm{head} = \mathrm{capacity}$ |
| [Conflation](concepts/04-burst-handling/conflation/ARCHITECTURE.md) | skips stale trades in a burst | newest per instrument |

$L$ layers, $S$ slots, $w$ numbers per key or value, $b$ bytes per number, $H$ query heads, $G$ stored sets. The full design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), the words in [docs/glossary.md](docs/glossary.md).

## What it covers

| Area | In this repository |
|---|---|
| LLM inference ideas, at small scale | KV cache, int8 cache, grouped-query attention, paged cache, eviction |
| Low-latency C++ | AVX2 engine, lock-free single-producer queue, core pinning, false sharing |
| Checked correctness | C++ output within 0.000001 of PyTorch on the trained model |
| Measurement | Latency percentiles, cache cliff, core scaling, staleness under bursts |

## Results

One laptop (Ryzen 5 5600H) under WSL2.

**Memory against quality.** R-squared for volatility / trade gap over the next 20 trades, one held-out day, higher is better.

| Cache | Bytes per instrument | Quality | Median time per trade, 184 instruments |
|---|---|---|---|
| Full, 32-bit floats | 65,536 | 0.7246 / 0.7847 | 11.7 us |
| int8, one scale per head | 24,576 | 0.7246 / 0.7847 | 4.0 us |
| int8, one scale per trade | 18,432 | 0.7246 / 0.7847 | 3.5 us |
| int8 and one shared key/value head (retrained, one run) | 6,144 | 0.7232 / 0.7854 | not measured |

The times are for round-robin traffic. A full-size float cache stored in pages took 4.0 us, so much of the gap to 11.7 us looks like memory layout rather than size; the cause has not been tested ([details](concepts/05-benchmarks/cache-cliff/ARCHITECTURE.md)). Against recomputing all 128 trades, the KV cache is about 45 times faster for one instrument (135 to 3 us).

**Against simpler models.** A [GRU](concepts/01-model/gru-baseline/ARCHITECTURE.md) that keeps only 256 bytes per instrument predicts slightly better (0.728 / 0.792 against 0.725 / 0.785), so attention is not the best choice for this task. The subject here is how to serve an attention cache cheaply. A straight-line fit on the last 20 trades scores 0.681 / 0.728.

**With longer history.** Both models were also given running averages of price-move size and time between trades. Mean of 3 training seeds on the validation day, so not comparable with the tables above.

| Model | Recent trades only | Plus longer history |
|---|---|---|
| Transformer | 0.715 / 0.774 | 0.783 / 0.784 |
| GRU | 0.729 / 0.782 | 0.786 / 0.790 |

## Compared with public work

The ideas come from large language model serving. Numbers are not comparable across projects; only the ideas are.

| Idea here | Public work | What is different here |
|---|---|---|
| One shared key/value head | [Multi-query](https://arxiv.org/abs/1911.02150) and [grouped-query attention](https://arxiv.org/abs/2305.13245) | Retrained from scratch, 4 heads |
| Pages from a pool | [PagedAttention, vLLM](https://arxiv.org/abs/2309.06180) | Full windows leave no memory to save at steady state |
| int8 keys and values | [KIVI](https://arxiv.org/abs/2402.02750), down to 2 bits | Only 8 bits were tried |
| Keeping important trades | [H2O](https://arxiv.org/abs/2306.14048) | Plain recency did better for this small model |

## Layout

| Path | Contents |
|---|---|
| `concepts/00-foundations/` | Data pipeline, reference oracle, timing harness |
| `concepts/01-model/` | Transformer engine, weight format, Python training, GRU baseline |
| `concepts/02-cache-methods/` | KV cache, int8, shared heads, page pool, eviction |
| `concepts/03-concurrency/` | Queue, sharding and pinning, false sharing |
| `concepts/04-burst-handling/` | Conflation, staleness |
| `concepts/05-benchmarks/` | Cache cliff, core scaling, queue comparison |
| `concepts/06-showcase/` | Metrics stream and a one-file [dashboard](concepts/06-showcase/dashboard/dashboard.html) |
| `web/` | 3D site (Next.js, static export) |
| `tools/` | Data download and conversion |
| `docs/` | System design, glossary, progress |

Each folder under `concepts/` has an `ARCHITECTURE.md` with a plain introduction, a diagram, the design and the result.

## Build

Engine: Linux or WSL2, an x86 processor with AVX2, CMake 3.20 or newer. Tested with GCC 13.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Site: Node.js.

```sh
cd web
npm install
npm run dev          # http://localhost:3000
npm run check:model  # browser model against PyTorch
```

## Data

Binance public market data from data.binance.vision: USD-M futures aggregated trades for 184 instruments, 2023-06-01 to 2023-06-07. `tools/download_data.py` downloads it locally. Raw and converted data files are never committed or redistributed.

The data is provided by Binance under CC BY-NC-SA 4.0 and the Binance Vision dataset terms. Results, charts, model weights and anything else derived from it are shared here with attribution to Binance Vision, under the same non-commercial licence. This project is for learning and is not affiliated with or endorsed by Binance.
