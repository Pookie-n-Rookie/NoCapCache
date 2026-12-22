# NoCapCache in plain words

A trading firm watches hundreds of things at once, such as many different coins. For each one, a small AI watches the recent trades and makes a quick guess about what comes next.

Each AI keeps notes on recent trades, and across hundreds of instruments those notes add up to more than the CPU's fast memory can hold. This project builds the engine that serves all of them quickly and reliably.

The ideas explored:
- keeping notes so new trades need only a quick update (KV cache)
- writing notes with smaller numbers (int8)
- handing out memory in pages from a shared pool
- keeping the trades that matter and dropping the rest (eviction)
- giving each CPU core its own group of instruments
- passing trades between cores on a conveyor belt that never blocks
- skipping stale updates during a rush

Everything is measured, including the slowest cases, and the results are reported as found.
