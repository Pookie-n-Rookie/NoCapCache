# Market-aware eviction

## In plain words

Instead of always keeping the most recent trades, keep the ones that matter most, such as large trades that moved the price. Tests whether a smaller cache can do the same job.

Connects to: Decides what stays in the kv cache.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart TD
  W{"Window full?"} -->|"no"| KEEP["Just append the new trade"]
  W -->|"yes"| SCORE["Score every cached trade"]
  SCORE --> POL{"Policy"}
  POL -->|"recent only"| R["Drop the oldest<br/>the baseline"]
  POL -->|"importance"| IM["Drop the lowest score<br/>from size and price impact"]
  R --> FREE["Slot is reused for the new trade"]
  IM --> FREE
  FREE --> CMP["Compare prediction quality<br/>at equal cache size"]
```

The scoring rule is an experiment. A null result, where importance does not beat recency, is a valid outcome.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
