# Weight format

## In plain words

A simple binary file layout for the model's numbers, so Python can save them and C++ can load them exactly.

Connects to: Bridge between training and the engine.

Status: done: C++ loader and writer, dump tool and Python reader and writer, round trip verified in both directions.

## Purpose

One file that carries everything the engine needs: the numbers, the config, the bucket edges and the target scaling, with a checksum so a damaged file is refused instead of used.

## Diagram

```mermaid
flowchart LR
  PY["Python training<br/>writes the file"] --> F
  subgraph F["Weight file, fixed layout"]
    H["Header<br/>magic number, version,<br/>sizes of every layer"] --> BK["Bucket edges<br/>for the 4 token categories"] --> TS["Tensors in a fixed order,<br/>aligned for fast loading"] --> CK["Checksum"]
  end
  F --> CP["C++ loader<br/>checks version and checksum,<br/>then maps the numbers"]
  F --> OR["Python reader<br/>used by tests to confirm<br/>the round trip is exact"]
```

## Interfaces

C++ (`include/nc/weights.hpp`): `load_weights`, `write_weights`, `check_shapes`, `fnv1a64`. The loader validates strictly before returning anything. `nc_weights_dump FILE [--rewrite OUT]` prints the header and a hash per tensor. Python: `nc_model/weights_io.py`.

## Data layout and memory

Little endian. Header (magic `NCWEIGHT`, version, model type, d, layers, heads, ff, window, GRU size, four vocab sizes, counts), target mean and std (f64), the bucket edges (f64), a table of tensors (name, up to 4 dims, absolute offset, byte count), then float32 data with every tensor on a 64-byte boundary, then an FNV-1a 64-bit checksum of everything before it. Tensor names are the PyTorch state-dict keys. Files: transformer 77,512 bytes (32 tensors), GRU 82,952 bytes (10 tensors).

## Threading model

Loaded once at start-up, then read-only; workers share it without locks.

## How it is tested (oracle, differential checks, mutation checks)

`weights_tests` (14 cases): known FNV vectors, bit-exact round trip, 64-byte alignment, shape checks for both models, a missing file, a flipped bit, truncation, bad header fields, bad statistics and edges, a bad tensor table (misaligned, wrong size, out of range, overlapping, duplicate or unterminated names, bad ndim), non-finite weights, and a writer that refuses bad input.

Mutation check: 34 deliberate bugs in `weights.cpp`; 30 are caught by a test, and the 4 survivors are checks that another check also covers (table truncation, ndim 0, ndim 5, a zero dimension: each bad file is still rejected, by the byte-size or other test). Two kinds of survivor from the first round were real gaps and were closed with new tests.

Cross-language round trip on the trained files: Python reads the file, the C++ tool reads the same file, and the header and the FNV hash of every tensor match line by line; the C++ tool rewrites the file and the result is byte-identical to the Python original and reads back equal in Python. Both models passed (32 and 10 tensors).

## Expected result and what would count as a surprise

Expected: exact round trip. Any hash difference would be a bug in one of the two writers.

## Measured result

Round trip exact for both trained models (see above). Python and C++ writers produce byte-identical files for the same content.
