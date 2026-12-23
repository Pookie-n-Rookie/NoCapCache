"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { Model, parseWeights, Step, Stream, tokenize, Trade } from "@/lib/model";

function mulberry(seed: number) { let a = seed; return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// A made-up trade. `wild` 0 is a quiet market, 1 a violent one.
function invent(rand: () => number, wild: number): Trade {
  const side = rand() < 0.5 ? 0 : 1;
  const move = rand() < 0.55 - 0.45 * wild ? 0 : (side ? -1 : 1) * (0.05 + rand() ** 3 * (1 + 14 * wild));
  return { retBps: +move.toFixed(2), notional: Math.round(10 ** (1.3 + rand() * 2.5 + wild)), dtMs: rand() < 0.2 + 0.5 * wild ? 0 : Math.round(rand() ** 2 * (1200 - 1150 * wild) + 1), side };
}

// The trained model, fed made-up trades. It starts with a full window.
export function useLiveModel() {
  const [model, setModel] = useState<Model | null>(null);
  const [error, setError] = useState("");
  const [step, setStep] = useState<Step | null>(null);
  const stream = useRef<Stream | null>(null), rand = useRef(mulberry(11));
  const feed = useCallback((m: Model, trades: Trade[]) => {
    let last: Step | null = null;
    for (const t of trades) last = stream.current!.push(tokenize(m, t));
    setStep(last);
  }, []);
  useEffect(() => {
    fetch("model/transformer.ncw")
      .then((r) => { if (!r.ok) throw new Error(); return r.arrayBuffer(); })
      .then((buf) => {
        const m = parseWeights(buf);
        stream.current = new Stream(m);
        setModel(m);
        feed(m, Array.from({ length: m.window }, () => invent(rand.current, 0.25)));
      })
      .catch(() => setError("Could not load the model weights."));
  }, [feed]);
  return {
    model, error, step,
    send: (side: 0 | 1, wild: number) => model && feed(model, [{ ...invent(rand.current, wild), side }]),
    burst: (wild: number) => model && feed(model, Array.from({ length: 20 }, () => invent(rand.current, wild))),
  };
}

// A sketch of the server: a router, four workers answering one trade per tick each. The rates are made up,
// the mechanism (one owner per instrument, keep only the newest waiting trade) is the real one.
export type Waiting = { inst: number; born: number };
export function newSim() {
  return { q: [[], [], [], []] as Waiting[][], tick: 0, pending: 0, answered: 0, dropped: 0, stale: 0, newest: new Array(12).fill(-1) as number[] };
}
export function tickSim(s: ReturnType<typeof newSim>, load: number, conflate: boolean, bursts: boolean) {
  s.tick++;
  s.pending += load * 4 * (bursts && Math.floor(s.tick / 60) % 3 === 2 ? 2.6 : 1);
  while (s.pending >= 1) {
    s.pending -= 1;
    const inst = Math.floor(Math.random() ** 1.6 * 12);
    s.q[inst % 4].push({ inst, born: s.tick });
    s.newest[inst] = s.tick;
  }
  for (let w = 0; w < 4; w++) {
    if (conflate && s.q[w].length > 1) {
      const seen = new Set<number>(), keep: Waiting[] = [];
      for (let i = s.q[w].length - 1; i >= 0; i--) {
        if (!seen.has(s.q[w][i].inst)) { seen.add(s.q[w][i].inst); keep.unshift(s.q[w][i]); } else s.dropped++;
      }
      s.q[w] = keep;
    }
    const t = s.q[w].shift();
    if (t) { s.answered++; if (s.newest[t.inst] > t.born) s.stale++; }
  }
}
