# Data pipeline

## In plain words

The tools that turn public Binance trade files into a clean stream of trades, one after another in time order, across many coins, without loading everything into memory.

The model needs real trades to learn from, and the engine needs a realistic stream to be tested on. Real files are large and messy, so they are checked, converted to a compact format, and merged carefully.

Connects to: Feeds the model training and every replay test and benchmark.

Status: not built.

Written before the code. Updated afterwards with measured numbers only.

## Purpose
Turn public Binance trade files into a clean, time-ordered stream of events across many instruments, using little memory.

## Source
- Binance public data files: futures aggregated trades, one zip per instrument per day, with a published checksum for each.
- The exact columns are verified against a downloaded file before the converter is written. Expected: trade id, price, quantity, first and last trade id, time in milliseconds, and the buyer-is-maker flag.
- Time resolution is milliseconds, so events inside one millisecond are ordered by trade id.
- The data licence is non-commercial. Raw files stay local and are never committed.

## Stages
1. **Download** (script in tools/): fetch zip and checksum, verify, skip if already present.
2. **Convert:** read the CSV from the zip as a stream and write a compact binary file per instrument per day: fixed-size records, a small header with a version, an instrument id, and a record count.
3. **Merge:** a k-way merge over the per-instrument files produces one global time-ordered stream, holding only one record per file in memory.
4. **Split:** earlier days train the model, later days test it. No instrument-day appears in both.
5. **Scale-up (benchmark only):** replay real streams under extra fake instrument ids, shifted in time with a fixed seed so they do not tick in lockstep. Never used for prediction results.

## Diagrams

```mermaid
flowchart LR
  D["Download zip<br/>and checksum"] --> V{"Checksum ok?"}
  V -->|"no"| X["Reject and refetch"]
  V -->|"yes"| CV["Stream-convert to a compact<br/>binary file per instrument per day"]
  CV --> MG["K-way merge by time"]
  MG --> SP{"Split by day"}
  SP --> TR["Earlier days:<br/>model training"]
  SP --> TE["Later days:<br/>testing and replay"]
  MG --> SC["Scale-up: fake instrument ids<br/>and time shifts<br/>benchmark only"]
```

How the merge keeps memory low (only one record per file is held at a time):

```mermaid
flowchart LR
  F1["File: instrument A"] --> H["Min-heap<br/>one pending record<br/>per file"]
  F2["File: instrument B"] --> H
  F3["File: instrument C"] --> H
  H --> OUT["Next record in time order"]
  OUT -->|"refill from the same file"| H
```

## Binary record
Fixed width, no padding surprises, little endian. Fields: time, price as an integer number of ticks, quantity as an integer count of the smallest unit, side flag. The exact layout is fixed with a static check on size.

## Memory rule
Never load a whole day or a whole week. The Windows machine has little free RAM, so everything streams.

## Testing
- Oracle: read the same file with a plain simple parser and compare records one by one.
- Merge test: compare the heap merge against sorting everything in memory on small inputs.
- Round trip: convert, read back, compare.
- Corrupt input: truncated file, bad checksum, zero rows, out-of-order rows.
- Mutation checks on the merge and the ordering rule.

## Known risks
- Number of instruments and file sizes are not yet checked.
- Millisecond timestamps limit how fine the timing tests can be; synthetic load covers that.

## Measured result
(empty until built)
