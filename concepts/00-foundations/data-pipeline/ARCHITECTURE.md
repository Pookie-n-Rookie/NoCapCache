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
- Instrument count and file sizes are now known (184 instruments, 1,288 files); see the measured result.
- Millisecond timestamps limit how fine the timing tests can be; synthetic load covers that.

## Measured result
Data: 184 USD-M futures instruments x 7 days (2023-06-01 to 2023-06-07) of aggregated trades. 1,288 files, 1.6 GB zipped, every checksum verified, 0 failed downloads. Converted to 4.2 GB of binary event files with 0 failed conversions: 112,087,292 events.

Tests: 24 cases pass with GCC, Clang and ASan + UBSan. 16 mutants of the data code were killed, 2 survived and both are equivalent (an 8-field row is also rejected by the later true/false check, and the zero-value early return is only a shortcut).

Real-data findings:
- Binance writes small prices in scientific notation (for example 8.68E-4). The first parser rejected them and 26 of the first 515 files failed. The parser now accepts an exponent, but only when the value is exactly representable at 1e-8 resolution.
- Merge, full week: 1,288 files merged in 29.2 s (3.8 million events/s) with 0 ordering violations, 112,087,292 events, on WSL's own disk.
- Merge needs one open file per input, so the default open-file limit of 1,024 fails with 1,288 files. `ulimit -n 4096` fixes it.
- Same merge on a 40-instrument subset (280 files, 23.4 million events): 16.3 million events/s on WSL's own disk against 0.4 million/s when the files sit on the Windows drive mounted under /mnt/d. Keep replay data on WSL's native disk or in memory.
- Memory: reading buffers of 64 KB per file keep the merge's working memory around 10 MB. The first design used 1 MB per file, which would have been 1.3 GB for this data.
