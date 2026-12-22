# Data pipeline

## What it is
The tools that turn public Binance trade files into a clean stream of trades, one after another in time order, across many coins, without loading everything into memory.

## Why it exists
The model needs real trades to learn from, and the engine needs a realistic stream to be tested on. Real files are large and messy, so they are checked, converted to a compact format, and merged carefully.

## How it connects
Feeds the model training and every replay test and benchmark.

## Status
Design written. Not built.
