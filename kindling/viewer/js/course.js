// Where rivers and roads run between two cells, for layers that come closer than the globe's baked texture.
// The formulas (thread nodes, the Hermite curve, the meander) are those of shaders/globe-bake.js, in doubles, so a
// cart rolls along the very thread the globe has painted. Also route finding, since a recording says which sites
// trade but not the way the loads take. No allocation in the hot paths.
import { RADIUS_KM } from './grid.js';
import { remap } from './shaders/globe-common.js';

/** Math.hypot, but quick and without leaving anything behind for the garbage collector. */
const span3 = (x, y, z = 0) => Math.sqrt(x * x + y * y + z * z);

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
    this.g = new Float32Array(C); this.from = new Int32Array(C); this.seen = new Int32Array(C); this.run_ = 0; this.flowMap = [1, 0]; this.scale = 1; this.busyVersion = -1;         // how recorded bytes of `flowgoods` become 0..1
    this.heapK = new Float32Array(4096); this.heapC = new Int32Array(4096); this.size = 0;
  }

  /** Value of the globe's noise volume at lattice position x, y, z: -1..1. */
  noise(x, y, z) {
    x = x * 4 - .5; y = y * 4 - .5; z = z * 4 - .5; const t = this.vol, i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), u = x - i, v = y - j, w = z - k;
    const x0 = (i & 63) * 4 + 3, x1 = (i + 1 & 63) * 4 + 3, y0 = (j & 63) * 256, y1 = (j + 1 & 63) * 256, z0 = (k & 63) * 16384, z1 = (k + 1 & 63) * 16384;
    const a = t[z0 + y0 + x0], b = t[z0 + y0 + x1], c = t[z0 + y1 + x0], d = t[z0 + y1 + x1], e = t[z1 + y0 + x0], f = t[z1 + y0 + x1], g = t[z1 + y1 + x0], h = t[z1 + y1 + x1];
    const p = a + (b - a) * u, q = c + (d - c) * u, r = e + (f - e) * u, s = g + (h - g) * u, m = p + (q - p) * v, n = r + (s - r) * v;
    return (m + (n - m) * w) / 127.5 - 1;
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
      const cl = 1 / (span3(cx, cy, cz) || 1); cx *= cl; cy *= cl; cz *= cl;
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
    // cells still to go to the sea, so that ripples run on from one cell into the next
    const down = new Float32Array(C).fill(-1), way = [];
    for (let i = 0; i < C; i++) {
      if (next[i] < 0 || down[i] >= 0) continue;
      let c = i; way.length = 0;
      while (next[c] >= 0 && down[c] < 0 && way.length < 4000) { way.push(c); down[c] = 0; c = next[c]; }
      let d = Math.max(0, down[c]); while (way.length) down[way.pop()] = ++d;
    }
    this.riverKey = land.key;
    return this.riverMap = { next, from, down };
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

  // ---- roads, which DyeBake.threads paints from here ---------------------------------------------------------------
  /** The web of roads the globe paints for one recorded frame: {frame, node (C*3, where roads meet in a cell), best
   *  (C*2, the two cells each is tied to, or -1), v (how much road)}. Three frames are kept; about a millisecond each. shaders/globe-bake.js paints from the same. */
  static LEAST = .07;                    // the smallest amount of road that is drawn
  /** Set what the traffic is measured against: the busiest road of the whole recording. Poor worlds move kilograms where rich
   *  ones move hundreds of tonnes, and in either the roads that matter are those that are busy for their own time.
   *  goods, road: greatest bytes; trade: greatest t/week between two towns; decades: natural logs from least to greatest byte. */
  measure({ goods, road, trade, version }, decades) {
    if (version === this.busyVersion) return; this.busyVersion = version;
    const [fs, fo] = this.flowMap, B = this.busy = { goods, slope: decades / 255 / 5.7, top: goods ? Math.min(1, .40 + .60 * Math.max(0, goods / 255 * fs + fo)) : 0, road: road ? .35 * Math.min(1, road / 8) / road : 0 };
    B.flow = Float32Array.from({ length: 256 }, (_, b) => b ? Math.max(Math.max(0, b / 255 * fs + fo - .12) * .75, B.top * Math.max(0, 1 + (b - goods) * B.slope)) : 0);
    B.tread = Float32Array.from({ length: 256 }, (_, b) => Math.max(b / 255 * .55, b * B.road));
    this.scale = Math.min(1, Math.max(1e-3, trade ? trade / 12 : 1));                    // t/week that count as one where little is traded
    for (const g of this.graphs || []) g.frame = null;
  }
  graph(frame, siteCell) {
    const G = this.graphs ||= [0, 1, 2].map(() => ({ frame: null, used: 0, node: new Float32Array(this.grid.C * 3), best: new Int32Array(this.grid.C * 2), v: new Float32Array(this.grid.C), mark: new Uint8Array(this.grid.C) }));
    this.tick = (this.tick || 0) + 1;
    for (const g of G) if (g.frame === frame) { g.used = this.tick; return g; }
    const g = G.reduce((a, b) => b.used < a.used ? b : a), { nbr, C, xyz } = this.grid, { node, best, v, mark } = g, near = this.near ||= new Int32Array(8), soft = this.soft ||= new Float32Array(C * 3), size = this.cell, least = Course.LEAST;
    g.frame = frame; g.used = this.tick;
    const road = frame.field('road'), flow = frame.field('flowgoods'), { flow: F, tread: R } = this.busy;
    for (let i = 0; i < C; i++) v[i] = road[i] || flow[i] ? Math.min(1, R[road[i]] + F[flow[i]]) : 0;
    mark.fill(0); for (let r = 0; r < frame.sites.n; r++) mark[frame.sites.at(r, siteCell)] = 1;
    const stray = this.stray ||= Float32Array.from({ length: C * 3 }, (_, d) => { const r = Math.sin((d + 1) * 12.9898) * 43758.5453; return xyz[d] + (r - Math.floor(r) - .5) * size * .62; });
    node.set(stray); best.fill(-1); for (let i = 0; i < C; i++) if (mark[i]) for (let d = i * 3; d < i * 3 + 3; d++) node[d] = xyz[d];
    for (let i = 0; i < C; i++) {
      if (v[i] < least) continue;
      this.around(i, near); let b1 = -1, b2 = -1, s1 = 0, s2 = 0;
      for (let q = 0; q < 8; q++) {
        const m = near[q], s = v[m] * (q < 4 ? 1 : .93); if (m === i || v[m] < least) continue;
        if (s > s1) { s2 = s1; b2 = b1; s1 = s; b1 = m; } else if (s > s2 && m !== b1) { s2 = s; b2 = m; }
      }
      best[i * 2] = b1; best[i * 2 + 1] = b2;
    }
    for (let round = 0; round < 2; round++) {
      for (let i = 0; i < C; i++) if (v[i] >= least && !mark[i]) { const p = best[i * 2], q = best[i * 2 + 1]; for (let d = 0; d < 3; d++) soft[i * 3 + d] = p < 0 || q < 0 ? node[i * 3 + d] : node[i * 3 + d] * .5 + (node[p * 3 + d] + node[q * 3 + d]) * .25; }
      for (let i = 0; i < C; i++) if (v[i] >= least && !mark[i]) for (let d = i * 3; d < i * 3 + 3; d++) node[d] = soft[d];
    }
    return g;
  }
  around(i, near) { const { nbr } = this.grid, o = i * 4, a = nbr[o] * 4, b = nbr[o + 1] * 4; near[0] = nbr[o]; near[1] = nbr[o + 1]; near[2] = nbr[o + 2]; near[3] = nbr[o + 3]; near[4] = nbr[a + 2]; near[5] = nbr[a + 3]; near[6] = nbr[b + 2]; near[7] = nbr[b + 3]; }
  /** The way a road runs through cell c on its way from f to t. */
  run(g, c, f, t, out, e) {
    const { node, best } = g; let p = best[c * 2 + 1], q = best[c * 2], s = 0, l = 0, L = 0; if (p < 0) p = c; if (q < 0) q = c;
    for (let d = 0; d < 3; d++) { const x = node[q * 3 + d] - node[p * 3 + d], y = node[t * 3 + d] - node[f * 3 + d]; out[e + d] = x; s += x * y; l += x * x; L += y * y; }
    if (Math.abs(s) < .12 * Math.sqrt(l * L) || l === 0) { for (let d = 0; d < 3; d++) out[e + d] = node[t * 3 + d] - node[f * 3 + d]; return; }
    const k = Math.sign(s) * Math.sqrt(L / l) * 1.15; for (let d = 0; d < 3; d++) out[e + d] *= k;
  }
  /** n points of the road between neighbouring cells a and b, from a to b, into out at o. */
  edge(g, a, b, n, out, o = 0) {
    const { best, node } = g, tied = (x, y) => best[x * 2] === y || best[x * 2 + 1] === y, lo = Math.min(a, b), hi = Math.max(a, b), i = tied(lo, hi) || !tied(hi, lo) ? lo : hi, m = i === lo ? hi : lo, R = this.ends ||= new Float64Array(6);
    this.run(g, i, i, m, R, 0); this.run(g, m, i, m, R, 3); this.thread(node, i * 3, node, m * 3, R, 0, R, 3, .2, n, true, out, o);
    if (i !== a) for (let x = 0, y = n - 1; x < y; x++, y--) for (let d = 0; d < 3; d++) { const s = out[o + x * 3 + d]; out[o + x * 3 + d] = out[o + y * 3 + d]; out[o + y * 3 + d] = s; }
    return o + n * 3;
  }

  // ---- routes ----------------------------------------------------------------------------------------------------
  /** Cheapest way over land from cell a to cell b, along the painted roads where there are any. Returns the cell list,
   *  or null when it would need more than `limit` steps of searching. */
  route(a, b, land, G, limit = 6000) {
    const { xyz } = this.grid, { g, from, seen } = this, run = ++this.run_, h = land.height, river = land.river, cell = this.cell, near = this.near2 ||= new Int32Array(8), best = G.best;
    const far = c => { const o = c * 3, e = b * 3; return span3(xyz[o] - xyz[e], xyz[o + 1] - xyz[e + 1], xyz[o + 2] - xyz[e + 2]) / cell * .3; };
    this.size = 0; seen[a] = run; g[a] = 0; from[a] = -1; this.push(far(a), a);
    for (let steps = 0; this.size && steps < limit; steps++) {
      const c = this.pop();
      if (c === b) {
        let n = 1; for (let x = c; from[x] >= 0; x = from[x]) n++;
        const out = new Int32Array(n); for (let x = c, i = n - 1; i >= 0; x = from[x]) out[i--] = x;
        return out;
      }
      this.around(c, near);
      for (let q = 0; q < 8; q++) {
        const m = near[q], tied = best[c * 2] === m || best[c * 2 + 1] === m || best[m * 2] === c || best[m * 2 + 1] === c, wet = h[m] <= 0 && m !== b;
        if (q > 3 && !tied) continue;
        const climb = Math.abs(Math.max(0, h[m]) - Math.max(0, h[c])) / 420;
        const w = g[c] + (tied ? .3 : wet ? 3.2 : 1.1 + climb + (river[m] > 150 ? .5 : 0)) * (q > 3 ? 1.41 : 1);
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

  /** Unit vectors, evenly spaced along the roads through a list of cells. `points` of them for drawing from afar, and
   *  `fine` (20 to a cell) for what rolls on the road itself. at: where the nodes were, to notice when they move. */
  way(cells, G, points) {
    const per = 20, n = cells.length, raw = this.raw && this.raw.length >= n * per * 3 + 3 ? this.raw : this.raw = new Float64Array(n * per * 3 + 300), at = new Float32Array(n * 3); let o = 0;
    for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) at[i * 3 + d] = G.node[cells[i] * 3 + d];
    for (let i = 0; i < n - 1; i++) { this.edge(G, cells[i], cells[i + 1], per + 1, raw, o); o += per * 3; }
    const m = (n - 1) * per + 1, s = new Float64Array(m);
    for (let i = 1; i < m; i++) s[i] = s[i - 1] + span3(raw[i * 3] - raw[i * 3 - 3], raw[i * 3 + 1] - raw[i * 3 - 2], raw[i * 3 + 2] - raw[i * 3 - 1]);
    const L = s[m - 1], even = M => {
      const out = new Float64Array(M * 3);
      for (let i = 0, j = 0; i < M; i++) {
        const want = L * i / (M - 1); while (j < m - 2 && s[j + 1] < want) j++;
        const f = Math.min(1, Math.max(0, (want - s[j]) / (s[j + 1] - s[j] || 1)));
        const q = j * 3, a = j > 0 ? q - 3 : q, c = q + 3, e = j < m - 2 ? q + 6 : c;
        for (let d = 0; d < 3; d++) { const A = raw[a + d], B = raw[q + d], C = raw[c + d], D = raw[e + d]; out[i * 3 + d] = B + .5 * f * (C - A + f * (2 * A - 5 * B + 4 * C - D + f * (3 * (B - C) + D - A))); }
      }
      return out;
    };
    return { points: even(points), n: points, fine: even(m), m, km: L * RADIUS_KM, cells, at };
  }
  /** Have the roads under a way moved since it was made? */
  moved(way, G) { const c = way.cells, a = way.at, eps = this.cell * .02; for (let i = 0; i < c.length; i++) { const o = c[i] * 3; if (Math.abs(G.node[o] - a[i * 3]) + Math.abs(G.node[o + 1] - a[i * 3 + 1]) + Math.abs(G.node[o + 2] - a[i * 3 + 2]) > eps) return true; } return false; }
}

/** The one Course both layers use, so routes are found once. */
export function courses(ctx, noise) {
  const { data } = ctx, c = ctx.app.course ||= new Course(ctx.grid, noise), f = data.manifest.fields.find(x => x.name === 'flowgoods');
  if (c.busyVersion < 0) try { c.flowMap = remap(data, 'flowgoods'); } catch { /* a recording without goods still has roads */ }
  c.measure(data.busiest, f?.log ? Math.log(f.hi / f.lo) : 14);
  return c;
}
