// Compares the browser model with PyTorch on the recorded sequences. Usage: npm run check:model
import fs from "node:fs";
import { parseWeights, Stream, tokenize } from "../src/lib/model.ts";

const read = (p) => fs.readFileSync(new URL(p, import.meta.url));
const file = read("../public/model/transformer.ncw");
const model = parseWeights(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
const fx = JSON.parse(read("model-fixture.json"));
let worst = 0, n = 0;
for (const seq of fx.sequences) {
  const s = new Stream(model);
  seq.tokens.forEach((tok, i) => s.push(tok).standardised.forEach((y, k) => { worst = Math.max(worst, Math.abs(y - seq.outputs[i][k])); n++; }));
}
const bad = fx.trades.filter((t, i) => tokenize(model, t).join() !== fx.tokens[i].join()).length;
console.log(`parameters ${model.params}; ${n} outputs, max difference from PyTorch ${worst.toExponential(2)}; ${bad} of ${fx.trades.length} tokens differ`);
if (worst > 1e-4 || bad || !n) process.exit(1);
