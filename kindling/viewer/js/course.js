// Where rivers and roads run between two cells, for layers that come closer than the globe's baked texture.
// The formulas (thread nodes, the Hermite curve, the meander) are those of shaders/globe-bake.js, in doubles, so a
// cart rolls along the very thread the globe has painted. Also route finding, since a recording says which sites
// trade but not the way the loads take. No allocation in the hot paths.
import { RADIUS_KM } from './grid.js';

/** Towns, trees and carts are drawn larger than life from far away, and at true size below about 700 m.
 *  One shared factor keeps everything in proportion. dist_km: camera distance to the focus. */
export const larger = dist_km => Math.pow(1 + Math.pow(dist_km / .8, 4), .25);

export const hash = (a, b = 0, c = 0) => {
  let h = Math.imul(a | 0, 0x27d4eb2d) ^ Math.imul((b | 0) + 0x165667b1, 0x9e3779b1) ^ Math.imul((c | 0) + 0x3c6ef372, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d); h = Math.imul(h ^ (h >>> 12), 0x297a2d39); h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
};
/** A small seeded generator: () => 0..1 */
export function seeded(seed) { let i = 0; return () => hash(seed, ++i, 77); }

export class Course {
  /** noiseTexture: the 64^3 volume from shaders/globe-common.js */
  constructor(grid, noiseTexture) {
    this.grid = grid; this.vol = noiseTexture.image.data; this.cell = Math.PI / 2 / grid.n;
    this.p = new Float64Array(3); this.q = new Float64Array(3);
    this.open = new Float64Array(0);
    const C = grid.C;
    this.g = new Float32Array(C); this.from = new Int32Array(C); this.seen = new Int32Array(C); this.run = 0;
    this.heapK = new Float32Array(4096); this.heapC = new Int32Array(4096); this.size = 0;
  }

  /** Value of the globe's noise volume at lattice position x, y, z: -1..1. */
  noise(x, y, z) {
    const f = v => { v = v * 4 - .5; const i = Math.floor(v); return [i & 63, (i + 1) & 63, v - i]; };
    const [x0, x1, u] = f(x), [y0, y1, v] = f(y), [z0, z1, w] = f(z), t = this.vol;
    const at = (a, b, c) => t[((c * 64 + b) * 64 + a) * 4 + 3];
    const l = (a, b, s) => a + (b - a) * s;
    return l(l(l(at(x0, y0, z0), at(x1, y0, z0), u), l(at(x0, y1, z0), at(x1, y1, z0), u), v),
      l(l(at(x0, y0, z1), at(x1, y0, z1), u), l(at(x0, y1, z1), at(x1, y1, z1), u), v), w) / 127.5 - 1;
  }

  /** Point of a thread through cell c: roads leave the middle of an empty cell, but meet in the middle of a town. */
  node(c, town, out, o) {
    const x = this.grid.xyz, j = town ? 0 : this.cell * .62;
    for (let d = 0; d < 3; d++) { const r = Math.sin((c * 3 + d + 1) * 12.9898) * 43758.5453; out[o + d] = x[c * 3 + d] + (r - Math.floor(r) - .5) * j; }
  }

  /** `n` points (t = 0 .. (n-1)/n, or to 1 if `end`) of the thread from A to B with tangents OA, IB, into out from
   *  `o`, as unit vectors. `quietA`, `quietB`: keep it straight close to that end, because a town stands there. */
  thread(A, a, B, b, OA, oa, IB, ib, meander, n, end, out, o, quietA = false, quietB = false) {
    const cell = this.cell, p = this.p;
    for (let i = 0; i < n; i++) {
      const t = i / (end ? n - 1 : n), t2 = t * t, t3 = t2 * t;
      const h0 = 2 * t3 - 3 * t2 + 1, h1 = t3 - 2 * t2 + t, h2 = 3 * t2 - 2 * t3, h3 = t3 - t2;
      const k0 = 6 * t2 - 6 * t, k1 = 3 * t2 - 4 * t + 1, k2 = -k0, k3 = 3 * t2 - 2 * t;
      let l = 0, sa = 0, sb = 0;                      // near a town the thread follows its tangent
      if (quietA && t < .4) { sa = t < .1 ? 1 : (.4 - t) / .3; sa *= sa * (3 - 2 * sa); }
      if (quietB && t > .6) { sb = t > .9 ? 1 : (t - .6) / .3; sb *= sb * (3 - 2 * sb); }
      for (let d = 0; d < 3; d++) {
        let v = A[a + d] * h0 + OA[oa + d] * h1 + B[b + d] * h2 + IB[ib + d] * h3;
        if (sa) v += (A[a + d] + OA[oa + d] * t - v) * sa;
        if (sb) v += (B[b + d] - IB[ib + d] * (1 - t) - v) * sb;
        p[d] = v; l += v * v;
      }
      l = 1 / Math.sqrt(l); p[0] *= l; p[1] *= l; p[2] *= l;
      const ax = A[a] * k0 + OA[oa] * k1 + B[b] * k2 + IB[ib] * k3, ay = A[a + 1] * k0 + OA[oa + 1] * k1 + B[b + 1] * k2 + IB[ib + 1] * k3,
        az = A[a + 2] * k0 + OA[oa + 2] * k1 + B[b + 2] * k2 + IB[ib + 2] * k3;
      let cx = p[1] * az - p[2] * ay, cy = p[2] * ax - p[0] * az, cz = p[0] * ay - p[1] * ax;
      const cl = 1 / (Math.hypot(cx, cy, cz) || 1); cx *= cl; cy *= cl; cz *= cl;
      let hold = Math.sin(t * Math.PI);
      if (quietA && t < .5 || quietB && t > .5) hold *= hold * hold;
      const f = .62 / cell, g = 1.9 / cell;
      const w = hold <= 0 ? 0 : (this.noise(p[0] * f + 11, p[1] * f + 11, p[2] * f + 11) * 1.1 + this.noise(p[0] * g + 4, p[1] * g + 4, p[2] * g + 4) * .45) * hold * cell * meander;
      const x = p[0] + cx * w, y = p[1] + cy * w, z = p[2] + cz * w, s = 1 / Math.sqrt(x * x + y * y + z * z);
      out[o++] = x * s; out[o++] = y * s; out[o++] = z * s;
    }
    return o;
  }

  // ---- rivers, as TerrainBake.riverLines draws them -----------------------------------------------------------
  /** Where each river cell drains and which feeds it, for one land. */
  rivers(land) {
    if (this.riverKey === land.key) return this.riverMap;
    const { nbr, C } = this.grid, { height: h, river } = land, least = 60;
    const next = new Int32Array(C).fill(-1), from = new Int32Array(C).fill(-1);
    for (let i = 0; i < C; i++) {
      if (river[i] < least || h[i] <= 0) continue;
      let to = -1, best = -Infinity;
      for (let q = 0; q < 4; q++) {
        const m = nbr[i * 4 + q], sea = h[m] <= 0;
        if (!sea && river[m] < river[i]) continue;
        const s = (sea ? 300 : river[m]) - (h[m] - h[i]) * .02;
        if (s > best) { best = s; to = m; }
      }
      if (to < 0) continue;
      next[i] = to;
      if (from[to] < 0 || river[i] > river[from[to]]) from[to] = i;
    }
    this.riverKey = land.key;
    return this.riverMap = { next, from };
  }
  /** Tangent of the river at cell c (towards the sea), not normalised. */
  riverRun(map, c, out, o) {
    const x = this.grid.xyz, up = map.from[c] < 0 ? c : map.from[c], on = map.next[c] < 0 ? c : map.next[c], k = up === c || on === c ? 1 : .5;
    for (let d = 0; d < 3; d++) out[o + d] = (x[on * 3 + d] - x[up * 3 + d]) * k;
    return up !== c || on !== c;
  }
  /** Half width in metres of a river of recorded size 0..255: a brook of 3 m up to a stream half a kilometre wide,
   *  where the globe itself paints the greatest rivers. */
  static halfWidth(size) { const v = Math.max(0, (size - 60) / 195); return 3 + 26 * v + 420 * Math.pow(Math.max(0, v - .5) * 2, 2.2); }

  // ---- routes ----------------------------------------------------------------------------------------------------
  /** Cheapest way over land from cell a to cell b along the four neighbours, favouring roads. Returns the cell list, or null when
   *  it would need more than `limit` steps of searching. */
  route(a, b, land, road, limit = 6000) {
    const { nbr, xyz } = this.grid, { g, from, seen } = this, run = ++this.run, h = land.height, river = land.river, cell = this.cell;
    const far = c => { const o = c * 3, e = b * 3; return Math.hypot(xyz[o] - xyz[e], xyz[o + 1] - xyz[e + 1], xyz[o + 2] - xyz[e + 2]) / cell * .3; };
    this.size = 0; seen[a] = run; g[a] = 0; from[a] = -1; this.push(far(a), a);
    for (let steps = 0; this.size && steps < limit; steps++) {
      const c = this.pop();
      if (c === b) {
        let n = 1; for (let x = c; from[x] >= 0; x = from[x]) n++;
        const out = new Int32Array(n); for (let x = c, i = n - 1; i >= 0; x = from[x]) out[i--] = x;
        return out;
      }
      for (let q = 0; q < 4; q++) {
        const m = nbr[c * 4 + q], wet = h[m] <= 0 && m !== b;
        const climb = Math.abs(Math.max(0, h[m]) - Math.max(0, h[c])) / 420, r = road ? road[m] / 255 : 0;
        const w = g[c] + (wet ? 3.2 : (1 + climb + (river[m] > 150 ? .5 : 0)) * (1 - .7 * Math.min(1, r * 1.6)));
        if (seen[m] !== run || w < g[m] - 1e-6) { seen[m] = run; g[m] = w; from[m] = c; this.push(w + far(m), m); }
      }
    }
    return null;
  }
  push(k, c) {
    if (this.size === this.heapK.length) { const K = new Float32Array(this.size * 2), N = new Int32Array(this.size * 2); K.set(this.heapK); N.set(this.heapC); this.heapK = K; this.heapC = N; }
    const K = this.heapK, N = this.heapC; let i = this.size++;
    while (i > 0) { const p = (i - 1) >> 1; if (K[p] <= k) break; K[i] = K[p]; N[i] = N[p]; i = p; }
    K[i] = k; N[i] = c;
  }
  pop() {
    const K = this.heapK, N = this.heapC, top = N[0], k = K[--this.size], c = N[this.size]; let i = 0;
    for (;;) { let j = i * 2 + 1; if (j >= this.size) break; if (j + 1 < this.size && K[j + 1] < K[j]) j++; if (K[j] >= k) break; K[i] = K[j]; N[i] = N[j]; i = j; }
    K[i] = k; N[i] = c; return top;
  }

  /** Unit vectors, evenly spaced along the way, for a list of cells. {points: Float64Array, n, km}. */
  way(cells, perCell = 9) {
    const n = cells.length, N = new Float64Array(n * 3), T = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) this.node(cells[i], i === 0 || i === n - 1, N, i * 3);
    for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) { const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1); T[i * 3 + d] = (N[b * 3 + d] - N[a * 3 + d]) * (b - a === 2 ? .5 : 1); }
    const raw = new Float64Array(((n - 1) * perCell + 1) * 3); let o = 0;
    for (let i = 0; i < n - 1; i++) { const last = i === n - 2; o = this.thread(N, i * 3, N, i * 3 + 3, T, i * 3, T, i * 3 + 3, .2, last ? perCell + 1 : perCell, last, raw, o, i === 0, last); }
    // even spacing, so a load's position is one multiplication away
    const m = o / 3, s = new Float64Array(m);
    for (let i = 1; i < m; i++) s[i] = s[i - 1] + Math.hypot(raw[i * 3] - raw[i * 3 - 3], raw[i * 3 + 1] - raw[i * 3 - 2], raw[i * 3 + 2] - raw[i * 3 - 1]);
    const out = new Float64Array(m * 3), L = s[m - 1];
    for (let i = 0, j = 0; i < m; i++) {
      const want = L * i / (m - 1); while (j < m - 2 && s[j + 1] < want) j++;
      const f = Math.min(1, Math.max(0, (want - s[j]) / (s[j + 1] - s[j] || 1)));
      for (let d = 0; d < 3; d++) out[i * 3 + d] = raw[j * 3 + d] + (raw[j * 3 + 3 + d] - raw[j * 3 + d]) * f;
    }
    return { points: out, n: m, km: L * RADIUS_KM, cells };
  }
}

/** The one Course both layers use, so routes are found once. */
export function courses(ctx, noise) { return ctx.app.course ||= new Course(ctx.grid, noise); }
