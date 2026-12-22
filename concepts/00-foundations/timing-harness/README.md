# Timing harness

## What it is
A stopwatch that is accurate to a few nanoseconds, plus a way to summarise thousands of timings. It reports the slowest cases, not just the average.

## Why it exists
Averages hide the problems that matter in trading software. A system that is fast 999 times and very slow once can still be useless. Every speed claim in this project comes from this one tool, so the numbers are comparable.

## How it connects
Every benchmark and every latency chart uses it.

## Status
Design written. Not built.
