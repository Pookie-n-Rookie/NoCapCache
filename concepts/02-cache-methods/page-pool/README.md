# Page pool

## What it is
Memory is handed out in fixed-size pages from one shared pool. Busy instruments get more pages and quiet ones fewer, with no waste and no allocation on the hot path.

## Why it exists
(To be written when this concept is built.)

## How it connects
Holds the kv cache memory.

## Status
Not started.
