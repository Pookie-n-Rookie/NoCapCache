// The six 3D chapters. All share one renderer: each builds into its own group, far enough apart that only one is
// in view, and says where the camera should stand. Each reads the live controls from `world` every frame.
import * as THREE from "three";
import type { Attention } from "@/lib/model";
import type { Waiting } from "./live";

export type World = {
  sets: number; shrinkBytes: number; // shrink
  heads: Attention[] | null; head: number; back: number; // model
  instruments: number; scaleBytes: number; // scale
  serve: "path" | "queue" | "workers"; station: number; qHead: number; qTail: number; lanes: Waiting[][];
  bars: number[]; // results: transformer without, with, GRU without, with
};
export type View = { look: [number, number, number]; dir: [number, number, number]; width: number; height: number };
export type Chapter = { group: THREE.Group; frame: (t: number, dt: number) => void; view: () => View; pick?: (ray: THREE.Raycaster) => { head: number; back: number } | null };

const C = { blue: 0x3987e5, orange: 0xd95926, green: 0x199e70, gold: 0xc98500, violet: 0x9085e9, dim: 0x232838, grey: 0x6b7388 };
const HEAD = [C.blue, C.orange, C.green, C.violet];
const INSTRUMENT = [0x4a9bf5, 0xff8247, 0x2bd3a8, 0xf2b52a, 0x9d86ff, 0xec5d8f, 0x5fd04b, 0x8e99ab, 0x2bb7d3, 0xd46fe0, 0xc0b04a, 0xff6b6b];
const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), P = new THREE.Vector3(), S = new THREE.Vector3(), COL = new THREE.Color();
const ease = (dt: number, speed = 6) => 1 - Math.exp(-dt * speed);
const mat = (color: number) => new THREE.MeshStandardMaterial({ color, roughness: 0.32, metalness: 0.35, emissive: color, emissiveIntensity: 0.12 });
const cube = (w: number, h: number, d: number, color: number) => new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat(color));
// many identical blocks standing on their base, each with its own place, size and colour
function blocks(n: number) {
  const g = new THREE.BoxGeometry(1, 1, 1); g.translate(0, 0.5, 0);
  const mesh = new THREE.InstancedMesh(g, new THREE.MeshStandardMaterial({ roughness: 0.3, metalness: 0.35 }), n);
  mesh.frustumCulled = false;
  return mesh;
}
const put = (mesh: THREE.InstancedMesh, i: number, x: number, y: number, z: number, sx: number, sy: number, sz: number, color: number) => {
  mesh.setMatrixAt(i, M.compose(P.set(x, y, z), Q, S.set(sx, sy, sz)));
  mesh.setColorAt(i, COL.set(color));
};
const commit = (mesh: THREE.InstancedMesh) => { mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true; };

// one instrument's cache as blocks of 512 bytes
function slab(group: THREE.Group, lit: () => number) {
  const mesh = blocks(128);
  group.add(mesh);
  const now = Array.from({ length: 128 }, (_, i) => ({ x: (i % 16) - 7.5, y: 0, z: Math.floor(i / 16) - 3.5, s: 1 }));
  return (t: number, dt: number) => {
    const n = lit(), cols = n > 16 ? 16 : 4, rows = Math.ceil(n / cols);
    now.forEach((b, i) => {
      const on = i < n;
      const k = ease(dt, 2.4 + (i % 9) * 0.45);
      b.x += ((on ? (i % cols) - (cols - 1) / 2 : b.x) - b.x) * k;
      b.z += ((on ? Math.floor(i / cols) - (rows - 1) / 2 : b.z) - b.z) * k;
      b.y += ((on ? Math.sin(t * 1.6 + i * 0.21) * 0.12 + 0.12 : -7) - b.y) * k;
      b.s += ((on ? 1 : 0) - b.s) * k;
      const s = Math.max(b.s, 0.001) * 0.82;
      put(mesh, i, b.x, b.y, b.z, s, s, s, C.blue);
    });
    commit(mesh);
  };
}

function cacheChapter(): Chapter {
  const group = new THREE.Group();
  const frame = slab(group, () => 128);
  return { group, frame, view: () => ({ look: [0, 0, 0], dir: [0.45, 0.55, 0.7], width: 20, height: 12 }) };
}

function modelChapter(world: World): Chapter {
  const group = new THREE.Group(), mesh = blocks(512), h = new Float32Array(512);
  group.add(mesh);
  return {
    group,
    pick: (ray) => { mesh.computeBoundingSphere(); const hit = ray.intersectObject(mesh)[0]; return hit?.instanceId === undefined ? null : { head: Math.floor(hit.instanceId / 128), back: 127 - (hit.instanceId % 128) }; },
    frame: (_t, dt) => {
      world.heads?.forEach((a, hd) => {
        for (let j = 0; j < 128; j++) {
          const k = j - (128 - a.weight.length), i = hd * 128 + j, on = hd === world.head;
          // square root, so that small weights can still be seen next to large ones
          h[i] += ((k >= 0 ? Math.sqrt(a.weight[k]) * 16 : 0) + 0.12 - h[i]) * ease(dt);
          const picked = on && 127 - j === world.back;
          COL.set(picked ? C.gold : HEAD[hd]); if (!on) COL.multiplyScalar(0.35);
          put(mesh, i, (j - 63.5) * 0.3, 0, (hd - 1.5) * 2.6, picked ? 0.42 : 0.22, h[i], 1.2, COL.getHex());
        }
      });
      commit(mesh);
    },
    view: () => ({ look: [0, 2, 0], dir: [-0.22, 0.42, 0.9], width: 41, height: 17 }),
  };
}

// the cache on the left, the four query heads and the sets of notes they read on the right
function shrinkChapter(world: World): Chapter {
  const group = new THREE.Group(), left = new THREE.Group();
  left.position.x = -9; group.add(left);
  const cache = slab(left, () => world.shrinkBytes / 512); // the same 512-byte blocks as the first chapter
  const z = (h: number) => (h - 1.5) * 2.4;
  const queries = [0, 1, 2, 3].map((h) => { const m = cube(1.4, 1.1, 1.4, C.grey); m.position.set(2.5, 0.5, z(h)); group.add(m); return m; });
  const notes = [0, 1, 2, 3].map((h) => { const m = cube(3, 1.1, 1.8, C.blue); m.position.set(10, 0.5, z(h)); group.add(m); return m; });
  const links = [0, 1, 2, 3].map(() => { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 1, 8), mat(C.blue)); group.add(m); return m; });
  const from = new THREE.Vector3(), to = new THREE.Vector3(), dir = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
  return {
    group,
    frame: (t, dt) => {
      cache(t, dt);
      const per = 4 / world.sets;
      notes.forEach((m, h) => {
        const set = Math.floor(h / per), keeps = h % per === 0;
        m.position.z += (z(set * per + (per - 1) / 2) - m.position.z) * ease(dt);
        m.scale.setScalar(m.scale.x + ((keeps ? 1 : 0.001) - m.scale.x) * ease(dt));
        (m.material as THREE.MeshStandardMaterial).color.set(HEAD[set]);
        (m.material as THREE.MeshStandardMaterial).emissive.set(HEAD[set]);
      });
      links.forEach((m, h) => {
        const owner = Math.floor(h / per) * per;
        from.copy(queries[h].position).x += 0.7; to.copy(notes[owner].position).x -= 1.5;
        dir.subVectors(to, from);
        m.position.copy(from).addScaledVector(dir, 0.5);
        m.scale.set(1, dir.length(), 1);
        m.quaternion.setFromUnitVectors(up, dir.normalize());
        (m.material as THREE.MeshStandardMaterial).color.set(HEAD[Math.floor(h / per)]);
      });
    },
    view: () => ({ look: [-2.7, 0, 0], dir: [0, 0.75, 0.66], width: 31, height: 14 }),
  };
}

// every instrument as a tile; tiles past what fits in the processor's 16 MB turn orange
function scaleChapter(world: World): Chapter {
  const MAX = 1024, group = new THREE.Group(), mesh = blocks(MAX), h = new Float32Array(MAX);
  group.add(mesh);
  const cells: [number, number][] = [];
  for (let z = -18; z <= 18; z++) for (let x = -18; x <= 18; x++) cells.push([x, z]);
  cells.sort((a, b) => Math.hypot(...a) - Math.hypot(...b));
  return {
    group,
    frame: (_t, dt) => {
      // past 1,024 one tile stands for several instruments
      const per = Math.max(1, world.instruments / MAX), shown = Math.min(MAX, world.instruments);
      const fits = (16 * 1048576) / world.scaleBytes / per;
      for (let i = 0; i < MAX; i++) {
        h[i] += ((i < shown ? (i < fits ? 0.5 : 1.6) : 0.001) - h[i]) * ease(dt, 5);
        put(mesh, i, cells[i][0] * 1.25, 0, cells[i][1] * 1.25, h[i] > 0.01 ? 0.95 : 0.001, h[i], h[i] > 0.01 ? 0.95 : 0.001, i < fits ? C.green : C.orange);
      }
      commit(mesh);
    },
    view: () => { const side = Math.max(10, Math.sqrt(Math.min(MAX, world.instruments)) * 1.45); return { look: [0, 0, 0], dir: [0, 0.78, 0.62], width: side + 6, height: side * 0.8 }; },
  };
}

function serveChapter(world: World): Chapter {
  const group = new THREE.Group(), path = new THREE.Group(), ring = new THREE.Group(), lanes = new THREE.Group();
  group.add(path, ring, lanes);
  // the path of one trade
  const px = (i: number) => (i - 3) * 3.6;
  const pads = Array.from({ length: 7 }, (_, i) => { const m = cube(2.5, 0.5, 2.5, C.dim); m.position.x = px(i); path.add(m); return m; });
  const trade = cube(1.2, 1.2, 1.2, C.orange); path.add(trade);
  let at = px(0), from = at, to = at, u = 1;
  // the ring queue
  const slots = blocks(8), sh = new Array(8).fill(0.3), pos = [0, 0];
  ring.add(slots);
  const marks = [C.green, C.orange].map((c) => { const m = new THREE.Mesh(new THREE.ConeGeometry(0.42, 1, 20), mat(c)); m.rotation.x = Math.PI; ring.add(m); return m; });
  // router and four workers
  const SHOW = 28, waiting = blocks(4 * SHOW), wx = new Float32Array(4 * SHOW).fill(-12), lz = (w: number) => (w - 1.5) * 2.5;
  lanes.add(waiting);
  const workers = [0, 1, 2, 3].map((w) => { const track = cube(24, 0.08, 1.5, C.dim); track.position.set(-0.5, -0.05, lz(w)); lanes.add(track); const m = cube(2, 1.6, 1.6, C.dim); m.position.set(12.8, 0.8, lz(w)); lanes.add(m); return m; });
  const router = cube(1.6, 1.2, 10, C.blue); router.position.set(-13.5, 0.6, 0); lanes.add(router);
  return {
    group,
    frame: (t, dt) => {
      path.visible = world.serve === "path"; ring.visible = world.serve === "queue"; lanes.visible = world.serve === "workers";
      const target = px(world.station);
      if (target !== to) { from = at; to = target; u = 0; }
      u = Math.min(1, u + dt * 1.8);
      const e = u * u * (3 - 2 * u);
      at = from + (to - from) * e;
      trade.position.set(at, 1.25 + Math.sin(u * Math.PI) * 2.4, 0);
      trade.rotation.set(e * Math.PI, t * 0.6, 0);
      pads.forEach((m, i) => { const on = i === world.station; m.position.y += ((on ? 0.3 : 0) - m.position.y) * ease(dt, 8); (m.material as THREE.MeshStandardMaterial).color.set(on ? C.blue : C.dim); });

      const used = world.qTail - world.qHead, angle = (s: number) => (s / 8) * Math.PI * 2 + t * 0.18;
      for (let s = 0; s < 8; s++) {
        const full = (s - (world.qHead % 8) + 8) % 8 < used;
        sh[s] += ((full ? 2.2 : 0.3) - sh[s]) * ease(dt, 8);
        put(slots, s, Math.sin(angle(s)) * 4.2, 0, Math.cos(angle(s)) * 4.2, 1.7, sh[s], 1.7, full ? C.blue : C.dim);
      }
      commit(slots);
      [world.qHead, world.qTail].forEach((v, i) => { pos[i] += (v - pos[i]) * ease(dt, 8); const r = i ? 2.4 : 6; marks[i].position.set(Math.sin(angle(pos[i])) * r, 2.9, Math.cos(angle(pos[i])) * r); });

      world.lanes.forEach((q, w) => {
        for (let k = 0; k < SHOW; k++) {
          const i = w * SHOW + k, tr = q[k];
          wx[i] = tr ? wx[i] + (10.8 - k * 0.8 - wx[i]) * ease(dt, 10) : -12;
          put(waiting, i, wx[i], 0, lz(w), tr ? 0.62 : 0.001, tr ? 0.9 : 0.001, tr ? 1 : 0.001, tr ? INSTRUMENT[tr.inst] : C.dim);
        }
        workers[w].scale.y = 1 + (q.length ? Math.abs(Math.sin(t * 9 + w)) * 0.25 : 0);
        (workers[w].material as THREE.MeshStandardMaterial).color.set(q.length ? C.green : C.dim);
      });
      commit(waiting);
    },
    view: () => world.serve === "path" ? { look: [0, 1, 0], dir: [0, 0.42, 0.92], width: 27, height: 9 }
      : world.serve === "queue" ? { look: [0, 0.4, 0], dir: [0, 0.62, 0.8], width: 15, height: 11 }
      : { look: [0, -0.5, 0], dir: [-0.22, 0.6, 0.76], width: 31, height: 13 },
  };
}

// prediction quality with and without the longer history: bar height is R squared, from zero
function resultsChapter(world: World): Chapter {
  const group = new THREE.Group(), bars = blocks(4), h = [0, 0, 0, 0], x = [-7, -3.6, 3.6, 7];
  group.add(bars);
  const floor = cube(19, 0.15, 5, C.dim); floor.position.y = -0.1; group.add(floor);
  return {
    group,
    frame: (_t, dt) => {
      world.bars.forEach((v, i) => { h[i] += (v * 10 - h[i]) * ease(dt, 4); put(bars, i, x[i], 0, 0, 2.8, Math.max(h[i], 0.001), 2.8, i % 2 ? C.green : C.grey); });
      commit(bars);
    },
    view: () => ({ look: [0, 3.5, 0], dir: [0.18, 0.28, 0.94], width: 22, height: 13 }),
  };
}

export const GAP = 160; // distance between chapters
export function buildChapters(scene: THREE.Scene, world: World): Chapter[] {
  return [cacheChapter(), modelChapter(world), shrinkChapter(world), scaleChapter(world), serveChapter(world), resultsChapter(world)].map((c, i) => {
    c.group.position.x = i * GAP;
    scene.add(c.group);
    return c;
  });
}
