// The project's trained transformer, run in the browser with its real weights (public/model/transformer.ncw).
// It streams like the C++ engine: each new trade computes only its own key and value and attends over the cached ones.
// Checked against PyTorch by scripts/check-model.mjs.

export type Trade = { retBps: number; notional: number; dtMs: number; side: 0 | 1 };
export type Token = [number, number, number, number];
type Tensor = { shape: number[]; data: Float32Array };

export type Model = {
  d: number; layers: number; heads: number; ff: number; window: number; kvHeads: number; params: number;
  yMean: number[]; yStd: number[]; retEdges: number[]; sizeEdges: number[]; dtEdges: number[];
  t: Record<string, Tensor>;
};

export function parseWeights(buf: ArrayBuffer): Model {
  const v = new DataView(buf), bytes = new Uint8Array(buf);
  const text = (a: number, b: number) => new TextDecoder().decode(bytes.subarray(a, b)).replace(/\0+$/, "");
  if (text(0, 8) !== "NCWEIGHT") throw new Error("not a weight file");
  const u = (o: number) => v.getUint32(o, true);
  const [d, layers, heads, ff, window] = [u(16), u(20), u(24), u(28), u(32)];
  const [nt, nr, ns, nd, ntens] = [u(56), u(60), u(64), u(68), u(72)];
  let pos = 76;
  const f64 = (n: number) => Array.from({ length: n }, () => { const x = v.getFloat64(pos, true); pos += 8; return x; });
  const yMean = f64(nt), yStd = f64(nt), retEdges = f64(nr), sizeEdges = f64(ns), dtEdges = f64(nd);
  const t: Record<string, Tensor> = {};
  let params = 0;
  for (let i = 0; i < ntens; i++, pos += 68) {
    const name = text(pos, pos + 32);
    const shape = Array.from({ length: u(pos + 32) }, (_, k) => u(pos + 36 + 4 * k));
    const off = Number(v.getBigUint64(pos + 52, true)), n = Number(v.getBigUint64(pos + 60, true)) / 4;
    t[name] = { shape, data: new Float32Array(buf.slice(off, off + 4 * n)) };
    params += n;
  }
  const kvHeads = (t["blocks.0.qkv.weight"].shape[0] - d) / 2 / (d / heads);
  return { d, layers, heads, ff, window, kvHeads, params, yMean, yStd, retEdges, sizeEdges, dtEdges, t };
}

const above = (edges: number[], x: number) => edges.reduce((n, e) => n + (e <= x ? 1 : 0), 0);

export function tokenize(m: Model, tr: Trade): Token {
  const mag = above(m.retEdges, Math.abs(tr.retBps));
  const price = tr.retBps === 0 ? 8 : tr.retBps > 0 ? 9 + mag : 7 - mag;
  const gap = tr.dtMs === 0 ? 0 : 1 + above(m.dtEdges, tr.dtMs);
  return [price, above(m.sizeEdges, tr.notional), gap, tr.side];
}

function linear(m: Model, name: string, x: ArrayLike<number>): Float64Array {
  const w = m.t[name + ".weight"], b = m.t[name + ".bias"].data, [out, inp] = w.shape;
  const y = new Float64Array(out);
  for (let i = 0; i < out; i++) {
    let s = b[i];
    for (let j = 0; j < inp; j++) s += w.data[i * inp + j] * x[j];
    y[i] = s;
  }
  return y;
}

function layerNorm(m: Model, name: string, x: ArrayLike<number>): Float64Array {
  const g = m.t[name + ".weight"].data, b = m.t[name + ".bias"].data, n = x.length;
  let mean = 0, variance = 0;
  for (let i = 0; i < n; i++) mean += x[i] / n;
  for (let i = 0; i < n; i++) variance += (x[i] - mean) ** 2 / n;
  return Float64Array.from({ length: n }, (_, i) => (g[i] * (x[i] - mean)) / Math.sqrt(variance + 1e-5) + b[i]);
}

const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)));

export const slope = (head: number, heads = 4) => 2 ** ((-8 * (head + 1)) / heads);

/** One head looking back: every list is ordered oldest first, the newest trade last. */
export type Attention = { content: number[]; penalty: number[]; weight: number[] };
export type Step = {
  token: Token;
  embedding: number[];
  attention: Attention[][]; // [layer][head]
  standardised: number[];
  volBps: number; // expected mean absolute price move over the next 20 trades
  gapMs: number; // expected mean pause over the next 20 trades
};

export class Stream {
  m: Model;
  cache: { k: Float64Array; v: Float64Array }[][];
  constructor(m: Model) {
    this.m = m;
    this.cache = Array.from({ length: m.layers }, () => []);
  }

  push(token: Token): Step {
    const m = this.m, { d, heads } = m, hd = d / heads, kvw = m.kvHeads * hd;
    const names = ["embed.emb_price", "embed.emb_size", "embed.emb_dt", "embed.emb_side"];
    const x = new Float64Array(d);
    names.forEach((name, c) => {
      const w = m.t[name + ".weight"].data;
      for (let i = 0; i < d; i++) x[i] += w[token[c] * d + i];
    });
    const embedding = Array.from(x);
    const attention: Attention[][] = [];
    for (let l = 0; l < m.layers; l++) {
      const p = `blocks.${l}.`;
      const qkv = linear(m, p + "qkv", layerNorm(m, p + "ln1", x));
      const notes = this.cache[l];
      notes.push({ k: qkv.slice(d, d + kvw), v: qkv.slice(d + kvw, d + 2 * kvw) });
      if (notes.length > m.window) notes.shift();
      const out = new Float64Array(d);
      const perHead: Attention[] = [];
      for (let h = 0; h < heads; h++) {
        const kvh = Math.floor(h / (heads / m.kvHeads));
        const content = notes.map((n) => {
          let s = 0;
          for (let i = 0; i < hd; i++) s += qkv[h * hd + i] * n.k[kvh * hd + i];
          return s / Math.sqrt(hd);
        });
        const penalty = notes.map((_, j) => slope(h, heads) * (notes.length - 1 - j));
        const score = content.map((c, j) => c - penalty[j]);
        const top = Math.max(...score);
        const e = score.map((s) => Math.exp(s - top));
        const sum = e.reduce((a, b) => a + b, 0);
        const weight = e.map((a) => a / sum);
        notes.forEach((n, j) => { for (let i = 0; i < hd; i++) out[h * hd + i] += weight[j] * n.v[kvh * hd + i]; });
        perHead.push({ content, penalty, weight });
      }
      attention.push(perHead);
      const a = linear(m, p + "proj", out);
      for (let i = 0; i < d; i++) x[i] += a[i];
      const f = linear(m, p + "fc2", linear(m, p + "fc1", layerNorm(m, p + "ln2", x)).map(gelu));
      for (let i = 0; i < d; i++) x[i] += f[i];
    }
    const standardised = Array.from(linear(m, "head", layerNorm(m, "ln_f", x)));
    const [vol, gap] = standardised.map((s, i) => Math.expm1(s * m.yStd[i] + m.yMean[i]));
    return { token, embedding, attention, standardised, volBps: vol, gapMs: gap };
  }
}
