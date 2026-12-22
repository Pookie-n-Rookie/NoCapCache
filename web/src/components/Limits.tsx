"use client";
import { Reveal } from "./ui";

const items: [string, string][] = [
  ["Smarter eviction did not beat “keep the latest”", "Every importance rule (by size, price move, pause, or what the model attended to) scored below plain recency at every cache size."],
  ["Shared keys and values did not improve quality", "Memory fell 2× and 4×, and quality stayed within about 0.004 R² of the ordinary model. Each variant was trained once, so differences of a few thousandths may be training luck. Only a tiny model on one test day was tried."],
  ["Dropping stale trades costs accuracy", "Conflation cuts tail latency and staleness, but keeping one trade in two lost 0.006 to 0.010 R² on volatility. The burst replay compresses real timestamps, so its drop rates describe a market about 360× busier than the real day."],
  ["Threads scale less than the core count", "5 workers gave 2.3 to 2.9× with hash or round robin and 3.5 to 4.5× balanced. The busiest instrument holds 15.9% of trades, which caps sharding at about 6.3×. Per-trade time also rose from 3.5 to 4.6 µs at 5 workers; the cause was not tested."],
  ["The lock-free queue did not improve latency here", "It moved 8× more items per second than a mutex queue when there was no work, but with 3 µs of model work per item the median and tail latencies were the same."],
  ["False sharing in the queue was small", "Padding the queue's indices gained 15%. The 24× gain (45.1 against 1.91 ns per increment) was in the isolated counter test."],
  ["Tail latency is noisy", "The 99th percentile swung from 0.06 to 137 ms across identical runs, on a laptop under WSL2. Treat tails as machine noise and compare medians and repeated runs."],
  ["Not done yet", "Several training seeds, more test days, a faster int8 kernel, live rebalancing between workers, the cache-cliff benchmark with the grouped models, and a native Windows build."],
];

export function Limits() {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      {items.map(([t, b], i) => (
        <Reveal key={t} delay={(i % 2) * 0.06}>
          <div className="card h-full p-6"><h3 className="text-base font-semibold tracking-tight"><span className="mr-2 text-s2">✕</span>{t}</h3><p className="mt-2 text-[14px] leading-relaxed text-muted">{b}</p></div>
        </Reveal>
      ))}
    </div>
  );
}
