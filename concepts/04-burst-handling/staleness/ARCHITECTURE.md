# Staleness

## In plain words

Measures how old the data is by the time a signal comes out. The honest score for how well bursts are handled.

Connects to: Reports on conflation results.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  A["Trade happens<br/>exchange time"] --> B["Router reads it<br/>t0"]
  B --> C["Waits in queue"]
  C --> D["Worker finishes the step<br/>t2"]
  D --> E["Signal reaches collector<br/>t3"]
  A -. "staleness = signal time minus<br/>time of the newest trade it contains" .-> E
```

Latency says how long a step took. Staleness says how old the information is when the answer arrives, which is what matters when old news is worthless.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
