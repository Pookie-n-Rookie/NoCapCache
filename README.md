# NoCapCache

A serving engine for many small streaming models at once, one per trading instrument, built in C++20.

The question it asks: how little memory does each instrument need, and which past trades deserve to be remembered? Along the way it measures speed honestly, including the slowest cases, and reports negative results as plainly as good ones.

## Layout
- `concepts/` one folder per idea, grouped by category, each with one ARCHITECTURE.md: a plain-language intro, a diagram and the design
- `docs/` overview, system design, glossary and results
- `tools/` data download and chart scripts
- `data/` local only, never committed

## Status
Directory structure only. No code yet.

## Data
Public Binance trade files, downloaded locally by the scripts in `tools/`. Raw files are never redistributed.
