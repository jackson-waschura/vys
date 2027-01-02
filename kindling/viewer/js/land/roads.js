// Roads. There is one net of them for the whole planet, which knows nothing of towns: from every cell's first place to
// those of the cells around it. A way between two towns follows that net, so ways that go the same way are the same road,
// and a road stays where it is for ever. Nothing of it is worked out before somebody asks.
//   way    over cells, some 10 km a step: quick even across an ocean
//   leg    one such step, over a net of places about a kilometre apart, that knows rivers, cliffs and coasts
//   trail  between two such places: straight where the ground is easy, else sought over points 50 m apart, winding up a slope
// It keeps out of water, crosses rivers square and seldom, and where it must cross the sea it says so.
import * as exact from '../exact.js';
import { dirs, faceCoords } from '../grid.js';
import { M, PER, PATCH, METRE, patchAt, cut } from './rivers.js';
import { cellAt } from './shape.js';
import { hash, noise, clamp, smooth } from './noise.js';
import { newWater } from './land.js';

const WORN = .7;                                     // how much dearer some ground is than other for no visible reason: so ways that go nearly the same way choose the very same one
const K = 8, FINE = 16, R_M = 1 / METRE, v = new Float64Array(3), q8 = new Float64Array(8), wat = newWater(), wat2 = newWater();
const ROOM = Object.entries({ trails: 1600, stems: 2000, fans: 500, pieces: 1500, legs: 700, detours: 1000, ways: 150, spots: 12000, ups: 30000, harbours: 1000, edges: 4000, nextTo: 4000, places: 2000, kins: 4000 });          // how much of each is remembered: some 60 MB in all when every one is full, half of it `ways`. One job may find more than that on the way; it is cut back when the job is done (`trim`; worker.js)
export const LAND = 0, DECK = 1, SEA = 2;
/** Metres from the middle of a river to where the road over it leaves the ground: for a bridge the foot of the bank, a good step from the water; to a ferry it runs down to the water. */
const across = G => G.kind === 'bridge' ? G.span : G.half + 1.7;
const PLANK = 3, BRIDGE = 26;                        // half widths in metres up to which a bridge is a few planks, or can be built at all. Nobody wades: a road seen through water looks like a drowned one
const EASY = .075;                                   // a rise of 7.5 in 100 doubles the price of a stretch
const dist = (a, b) => Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2) * R_M;
const unit = (x, y, z) => { const l = 1 / Math.sqrt(x * x + y * y + z * z); return { x: x * l, y: y * l, z: z * l }; };
const mid = (a, b) => unit(a.x + b.x, a.y + b.y, a.z + b.z), part = (a, b, t) => unit(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
/** 1 straight on .. -1 straight back, on the way a - b - c. */
const onward = (a, b, c) => { const x = b.x - a.x, y = b.y - a.y, z = b.z - a.z, u = c.x - b.x, v = c.y - b.y, w = c.z - b.z; return (x * u + y * v + z * w) / (Math.sqrt((x * x + y * y + z * z) * (u * u + v * v + w * w)) || 1); };
const steep = g => (g = Math.abs(g), Math.min(40, (g / EASY) ** 2) + (g > .16 ? (g - .16) * 600 : 0));        // a cliff only where there is truly nothing else
/** Metres from e to the line from a to b. */
const beside = (e, a, b) => { const x = b.x - a.x, y = b.y - a.y, z = b.z - a.z; return dist(e, part(a, b, clamp(((e.x - a.x) * x + (e.y - a.y) * y + (e.z - a.z) * z) / (x * x + y * y + z * z || 1), 0, 1))); };
const long = l => { let s = 0; for (let i = 1; i < l.length; i++) s += dist(l[i - 1], l[i]); return s; };
/** Price of a turn, 0 straight on .. 2 straight back. */
const bend = t => 120 * t * t + (t > .8 ? 4000 * (t - .8) : 0) + (t > 1.4 ? 12000 : 0);
class Heap {                                         // least first; ties in the order they came
  constructor() { this.k = []; this.v = []; } get size() { return this.k.length; }
  push(k, x) { const { k: H, v: V } = this; let i = H.length; H.push(k); V.push(x); while (i) { const p = i - 1 >> 1; if (H[p] <= k) break; H[i] = H[p]; V[i] = V[p]; i = p; } H[i] = k; V[i] = x; }
  pop() { const { k: H, v: V } = this, top = V[0], k = H.pop(), x = V.pop(), n = H.length; if (n) { let i = 0; for (;;) { let j = i * 2 + 1; if (j >= n) break; if (j + 1 < n && H[j + 1] < H[j]) j++; if (H[j] >= k) break; H[i] = H[j]; V[i] = V[j]; i = j; } H[i] = k; V[i] = x; } return top; }
}

/** Where the bridge of a piece has its middle, or the piece itself: metres from its start. */
const middle = P => P.gate ? (P.s[P.kind.indexOf(DECK)] + P.s[P.kind.lastIndexOf(DECK)]) / 2 : P.len / 2;
/** A short name for a long one. */
const sign = t => { let a = 0x811c9dc5, b = 0x9e3779b1; for (let i = 0; i < t.length; i++) { const c = t.charCodeAt(i); a = Math.imul(a ^ c, 0x01000193); b = Math.imul(b ^ c + (a >>> 9), 0x85ebca6b); } return (a >>> 0).toString(36) + '.' + (b >>> 0).toString(36); };
export class Roads {
  /** old, changed: the roads of the land before, and which squares look different now (Land.changed): what lies elsewhere is kept. */
  constructor(land, old = null, changed = null) {
    this.land = land; this.room = ROOM; this.N = land.grid.n * K; this.S = 6 * this.N * this.N; this.T = this.S + land.grid.C * 4; this.nodes = new Map(); this.links = new Map(); this.legs = new Map(); this.detours = new Map(); this.trails = new Map(); this.stems = new Map(); this.fans = new Map(); this.pieces = new Map(); this.ways = new Map(); this.P = new Float64Array(12); this.seen = null; this.spots = new Map(); this.ups = new Map(); this.harbours = new Map(); this.places = new Map(); this.kins = new Map(); this.book = null; this.number = -1;
    if (old && changed && old.land.grid === land.grid) { const same = l => { if (!l.seen) return false; for (const p of l.seen) if (changed[p]) return false; return true; }; for (const k of ['legs', 'detours', 'trails', 'pieces']) for (const [id, l] of old[k]) if (same(l)) this[k].set(id, l); }
  }

  /** From now on look into a book of roads first (book.js), if it knows this land. */
  consult(book, name) { this.number = book.number(name, this.land); if (this.number >= 0) this.book = book; return this.number; }
  /** What was found before, here or by whoever wrote the book. A thing found with the help of the book is not carried over to another land: nobody knows all it rests on. */
  told(kind, key) { let l = this.book?.find(kind, key, this.number); if (l) { if (this.seen) this.seen.blind = true; return l; } l = this[kind].get(key); if (l && this.seen) if (l.seen) for (const s of l.seen) this.seen.add(s); else this.seen.blind = true; return l; }

  // ---- places about a kilometre apart. Numbers: of the net, then towns' places, then the middles of the cells at sea ----
  node(id) {
    let p = this.nodes.get(id); if (p) return p; const { land, N, S } = this, R = land.rivers, C3 = land.grid.C * 3;
    if (id >= S + C3) { const o = (id - S - C3) * 3, X = land.grid.xyz; p = { x: X[o], y: X[o + 1], z: X[o + 2] }; }
    else if (id >= S) { const o = (id - S) * 3; p = { x: R.spot[o], y: R.spot[o + 1], z: R.spot[o + 2] }; }
    else {
      // of a few spots the gentlest, but not in the bends of a river: there aside, on the side where it is
      const f = Math.floor(id / (N * N)), j = Math.floor(id / N) % N, i = id % N; let best = 1e9;
      for (let t = 0; t < 3; t++) {
        dirs(f, -1 + (i + .5 + (hash(id, 1, t) - .5) * .72) * 2 / N, -1 + (j + .5 + (hash(id, 2, t) - .5) * .72) * 2 / N, v); let q = { x: v[0], y: v[1], z: v[2] }; const h = land.height(q.x, q.y, q.z, 150), e = 80 * METRE, a = { x: q.y, y: -q.x, z: 0 }, l = e / (Math.sqrt(a.x * a.x + a.y * a.y) || 1); let rough = 0;
        if (h > 0) { const g = land.height(q.x + a.x * l, q.y + a.y * l, q.z, 150), u = land.height(q.x, q.y, q.z + (Math.abs(q.z) > .7 ? 0 : e), 150), w = Math.abs(q.z) > .7 ? land.height(q.x + e, q.y, q.z, 150) : u; rough = Math.abs(g - h) + Math.abs(w - h); }
        q = this.aside(q); rough += q.shut ? 1000 : 0; if (rough < best) { best = rough; p = q; }
      }
    }
    p.id = id; const e = {}; p.h = land.look(p.x, p.y, p.z, 100, null, e); p.sea = e.coast <= 0; p.valley = e.valley; if (id >= S + C3 && !p.sea) p.shut = true; p.free ??= id >= S && id < S + C3 ? 0 : 1e9; p.patch = patchAt(land.grid, p.x, p.y, p.z); p.lake = !p.sea && this.inLake(p); this.nodes.set(id, p); return p;
  }
  aside(p) {
    const { land } = this, R = land.rivers;
    for (let t = 0; t < 4; t++) {
      const s = patchAt(land.grid, p.x, p.y, p.z); let free = 1e9, worst = 0, bx = 0, by = 0, bz = 0, bd = 1;
      for (let i = R.start[s]; i < R.start[s + 1]; i++) { const j = R.list[i], r = Math.floor(j / (M + 1)), k = j % (M + 1); if (k >= R.mouth[r]) continue; const o = (r * PER + k + 1) * 3, P = R.pts, ax = P[o] - p.x, ay = P[o + 1] - p.y, az = P[o + 2] - p.z, ex = P[o + 3] - P[o], ey = P[o + 4] - P[o + 1], ez = P[o + 5] - P[o + 2], u = clamp(-(ax * ex + ay * ey + az * ez) / (ex * ex + ey * ey + ez * ez), 0, 1), dx = ax + ex * u, dy = ay + ey * u, dz = az + ez * u, d = Math.sqrt(dx * dx + dy * dy + dz * dz) * R_M, off = d - Math.max(R.amp[j], R.amp[j + 1]) * 1.6 + R.half[j] * 1.5 - 45; if (off < free) free = off; if (-off > worst) { worst = -off; bx = dx; by = dy; bz = dz; bd = d; } }
      p.free = Math.min(free, 1400); if (!worst) break; if (t === 3) p.shut = true; const k = (worst + 6) / Math.max(bd, .5); p = { ...unit(p.x - bx * k, p.y - by * k, p.z - bz * k), shut: p.shut };
    }
    return p;
  }
  inLake(p) { const L = this.land.rivers.lakeNear, s = p.patch; if (L.start[s] === L.start[s + 1]) return false; return this.land.water(p.x, p.y, p.z, wat).kind === 'lake'; }
  /** The places next to one, at most eight; and for any that is not of the net all those around it. */
  around(p) {
    if (p.next) return p.next; const N = this.N, out = []; const { f, a, b } = faceCoords(p.x, p.y, p.z); let i, j, F = f;
    if (p.id < this.S) { F = Math.floor(p.id / (N * N)); i = p.id % N; j = Math.floor(p.id / N) % N; } else { i = clamp(Math.floor((a + 1) * N / 2), 0, N - 1); j = clamp(Math.floor((b + 1) * N / 2), 0, N - 1); }
    for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) { if (!di && !dj && p.id < this.S) continue; const id = this.at(F, i + di, j + dj, N); if (id !== p.id && !out.includes(id)) out.push(id); }
    if (p.id < this.S) return p.next = out;
    // from a town not past one place to another behind it, nor to one that is hardly farther, or dearer, by way of a nearer one: two such roads would run side by side
    const cost = (a, b) => this.trail(a, b, a.id, b.id).cost, l = out.map(id => this.node(id)).filter(q => !q.shut).map(q => ({ q, d: dist(p, q) })).sort((a, b) => a.d - b.d); return p.next = l.filter(({ q, d: far }, i) => !l.some(({ q: r, d }, j) => j < i && d > 60 && q.sea === r.sea && (onward(p, r, { x: r.x + q.x - p.x, y: r.y + q.y - p.y, z: r.z + q.z - p.z }) > .82 || !q.sea && d + dist(r, q) < far * 1.1 && cost(p, r) + cost(r, q) < cost(p, q) * 1.2))).map(e => e.q.id);
  }
  /** Number of the square (i, j) on a face cut into N x N, also when that lies over the edge. */
  at(F, I, J, N) { if (I >= 0 && J >= 0 && I < N && J < N) return (F * N + J) * N + I; dirs(F, -1 + (I + .5) * 2 / N, -1 + (J + .5) * 2 / N, v); const g = faceCoords(v[0], v[1], v[2]); return (g.f * N + clamp(Math.floor((g.b + 1) * N / 2), 0, N - 1)) * N + clamp(Math.floor((g.a + 1) * N / 2), 0, N - 1); }

  /** What it costs at least to go from one place to the next, in metres of good level road; and what lies between. */
  link(a, b) {
    const lo = a.id < b.id ? a : b, hi = lo === a ? b : a, at = lo.id * this.T + hi.id; let l = this.links.get(at); if (l) return l;
    const { land } = this, R = land.rivers, len = dist(lo, hi), g = mid(lo, hi); l = { at, a: lo, b: hi, cost: Infinity, gate: null }; this.links.set(at, l); if (lo.shut || hi.shut || lo.lake || hi.lake) return l;
    if (lo.sea && hi.sea) { l.cost = len * 1.15; return l; } if (lo.sea !== hi.sea) { const h = Math.max(lo.h, hi.h); l.cost = len * 1.3 + 5000 + 20 * h; l.shore = true; if (h > 260) l.cost = Infinity; l.low = h <= 260; return l; }
    const P = this.P, s = patchAt(land.grid, g.x, g.y, g.z); P[0] = lo.x; P[1] = lo.y; P[2] = lo.z; P[3] = hi.x; P[4] = hi.y; P[5] = hi.z; let hits = 0, hr = 0, hk = 0;
    if (!(lo.free > len || hi.free > len)) for (let i = R.start[s]; i < R.start[s + 1]; i++) { const j = R.list[i], r = Math.floor(j / (M + 1)), k = j % (M + 1); if (k >= R.mouth[r]) continue; const o = (r * PER + k + 1) * 3; for (let e = 0; e < 6; e++) P[6 + e] = R.pts[o + e]; if (cut(P, 0, 6)) { hits++; hr = r; hk = k; } }
    if (hits > 1) return l; let c = len * (1.02 + .5 * hash(lo.id, hi.id) + .35 * (1 - (lo.valley + hi.valley) / 2)), h0 = lo.h;
    for (let i = 1; i <= 4; i++) { const t = i / 4, h = i === 4 ? hi.h : land.height(lo.x + (hi.x - lo.x) * t, lo.y + (hi.y - lo.y) * t, lo.z + (hi.z - lo.z) * t, 100); c += len / 4 * Math.min(16, steep((h - h0) / (len / 4)) * .8); h0 = h; }
    if (hits) { l.river = [hr, hk]; l.bare = c; this.cross(l, false); return l; }
    l.cost = c; return l;
  }
  /** Gives a link over a river its crossing, and its cost: the crossing all share there, or its own if that one will not do. */
  cross(l, own) {
    const { a: lo, b: hi } = l, G = l.gate = this.gate(lo, hi, ...l.river, own); l.cost = Infinity; let c = l.bare; const no = () => own ? l : this.cross(l, true);
    if (!G) return no(); const [p0, p1] = G.over ? [G.p0, G.p1] : [G.p1, G.p0], t = Math.min(onward(lo, p0, G.c), onward(G.c, p1, hi)); if (t < -.1) return no();
    for (const [T, o, e] of [[lo, hi, G.over ? G.p0 : G.p1], [hi, lo, G.over ? G.p1 : G.p0]]) if (T.id >= this.S) for (const id of this.around(T)) { const r = this.node(id); if (r !== o && !r.shut && !r.sea && dist(r, e) < 220 && dist(r, T) > 220) return l; }          // by way of that place, not close past it
    l.cost = c + (G.kind !== 'bridge' ? 9000 : G.half <= PLANK ? 2200 : 3500 + 90 * G.half) + 900 * (1 - t); return l;
  }
  /** Cells whose places for towns a link comes by within `BY` metres, or null. A leg keeps off those of all cells but the two it joins (and their `kin`): who goes there goes by way of that town. So a town knows all roads
   *  that come near it from the legs of its own cell, and none of some other leg that makes a long way round can run through its houses. */
  past(l) {
    if (l.past !== undefined) return l.past; const { a, b } = l, { grid, rivers: R } = this.land, g = mid(a, b), c = cellAt(grid, g.x, g.y, g.z), X = (b.x - a.x), Y = (b.y - a.y), Z = (b.z - a.z), m = X * X + Y * Y + Z * Z || 1e-30; let near = this.places.get(c), out = null;
    if (!near) { const cells = new Set([c]); for (let q = 0; q < 4; q++) { const e = grid.nbr[c * 4 + q]; cells.add(e); for (let w = 0; w < 4; w++) cells.add(grid.nbr[e * 4 + w]); } near = []; for (const e of cells) for (let o = e * 9; o < e * 9 + 9; o += 3) if (R.spot[o] || R.spot[o + 1] || R.spot[o + 2]) near.push(o); this.places.set(c, near); }
    for (const o of near) { const x = R.spot[o] - a.x, y = R.spot[o + 1] - a.y, z = R.spot[o + 2] - a.z, t = clamp((x * X + y * Y + z * Z) / m, 0, 1), e = (x - X * t) ** 2 + (y - Y * t) ** 2 + (z - Z * t) ** 2; if (e < (BY * METRE) ** 2) { const e = Math.floor(o / 9); if (!out) out = [e]; else if (!out.includes(e)) out.push(e); } }
    return l.past = out;
  }
  /** Cells with a place so close to one of cell c that each would bar the other's ways out (twice `BY`): their legs may pass each other, and a town knows those of its kin as well. */
  kin(c) {
    let l = this.kins.get(c); if (l) return l; const { grid, rivers: R } = this.land, P = R.spot, cells = new Set(); for (let q = 0; q < 4; q++) { const e = grid.nbr[c * 4 + q]; cells.add(e); for (let w = 0; w < 4; w++) cells.add(grid.nbr[e * 4 + w]); } cells.delete(c); l = [];
    for (const e of cells) next: for (let i = c * 9; i < c * 9 + 9; i += 3) { if (!P[i] && !P[i + 1] && !P[i + 2]) continue; for (let j = e * 9; j < e * 9 + 9; j += 3) if ((P[j] || P[j + 1] || P[j + 2]) && (P[i] - P[j]) ** 2 + (P[i + 1] - P[j + 1]) ** 2 + (P[i + 2] - P[j + 2]) ** 2 < (2 * BY * METRE) ** 2) { l.push(e); break next; } }
    this.kins.set(c, l); return l;
  }
  /** Cells whose places lie within `BY` metres of a place of the net. */
  zone(id) { const p = this.node(id); return this.past({ a: p, b: p }) || []; }
  /** Where a road from a to b crosses reach r near its point k: at the head of a bend, where both banks lie open, or straight over a straight river. */
  gate(a, b, r, k, own = false) {
    const { land } = this, R = land.rivers, P = this.P, o = (r * PER + k + 1) * 3, s = (x0, x1, x2) => (a.y * b.z - a.z * b.y) * x0 + (a.z * b.x - a.x * b.z) * x1 + (a.x * b.y - a.y * b.x) * x2, s0 = s(R.pts[o], R.pts[o + 1], R.pts[o + 2]), s1 = s(R.pts[o + 3], R.pts[o + 4], R.pts[o + 5]), du = M / R.waves[r], room = Math.max(Math.min(2, du * 1.5), 450 * M / R.len[r]) /* one crossing to each so long a stretch of the river, the same for all who cross it there: where each road had its own, two bridges stood side by side */, last = R.end[r] >= 2 ? R.mouth[r] - 1 : M - .8; const u0 = k + s0 / (s0 - s1); let best = 1e9, bu = -1;          // own: where this way comes to the river, for one that cannot use the common crossing
    // a place for a town has one crossing beside it, for all its roads and for those that only come by
    const c0 = cellAt(land.grid, R.pts[o], R.pts[o + 1], R.pts[o + 2]), nbr = land.grid.nbr, town = (u, X, Y, Z) => {
      let near = 1.3, at = -1; for (let q = -1; q < 4; q++) for (let e = (q < 0 ? c0 : nbr[c0 * 4 + q]) * 9, n = 0; n < 3; n++, e += 3) if (R.spotOn[e] === r) { const d = Math.min(Math.abs(u - R.spotOn[e + 1]), 1.3 * Math.sqrt((R.spot[e] - X) ** 2 + (R.spot[e + 1] - Y) ** 2 + (R.spot[e + 2] - Z) ** 2) * R_M / BY /* or as near across a bend of the river */); if (d < near) { near = d; at = R.spotOn[e + 1]; } } return at; };
    const head = m => { const amp = R.amp[r * (M + 1) + clamp(Math.floor(m), 0, M)]; best = 1e9; bu = -1; for (let i = -16; i <= 16; i++) { const u = m + i / 16 * Math.min(1, du * .75, room / 2); if (u < .8 || u > last) continue; const c = Math.abs(i) / 16 * 20 + (1 - Math.abs(exact.sin(land.phase(r, u)))) * amp; if (c < best) { best = c; bu = u; } } };
    { const t = clamp(u0 - k, 0, 1); let at = town(u0, R.pts[o] + (R.pts[o + 3] - R.pts[o]) * t, R.pts[o + 1] + (R.pts[o + 4] - R.pts[o + 1]) * t, R.pts[o + 2] + (R.pts[o + 5] - R.pts[o + 2]) * t); if (at < 0) { head(own ? u0 : (Math.floor(u0 / room) + .5) * room); if (bu < 0) return null; land.along(r, bu, q8); at = town(bu, q8[0], q8[1], q8[2]); } if (at >= 0) head(at + 90 / R.len[r] * M); if (bu < 0) return null; }
    const swing = R.amp[r * (M + 1) + Math.floor(bu)]; land.along(r, bu, q8); const half = q8[7], level = q8[6], C = { x: q8[0], y: q8[1], z: q8[2] }; land.along(r, Math.min(M, bu + .003), q8); let tx = q8[0], ty = q8[1], tz = q8[2]; land.along(r, Math.max(0, bu - .003), q8); tx -= q8[0]; ty -= q8[1]; tz -= q8[2]; const l = 1 / Math.sqrt(tx * tx + ty * ty + tz * tz); tx *= l; ty *= l; tz *= l;
    const nx = C.y * tz - C.z * ty, ny = C.z * tx - C.x * tz, nz = C.x * ty - C.y * tx, over = (b.x - a.x) * nx + (b.y - a.y) * ny + (b.z - a.z) * nz >= 0;       // always from the right bank to the left; over: so is the way from a to b
    const kind = half <= BRIDGE ? 'bridge' : 'ferry', span = half * 1.1 + 2.2 /* a bridge spans the water and rests on the foot of its banks: over the whole width of the banks, a brook of 3 m had one of 26 */, E = clamp(2 * (swing * 1.5 + half + 8), 2 * (span + 27), Math.max(260, 2 * (span + 27))) * METRE, go = s => unit(C.x + nx * s, C.y + ny * s, C.z + nz * s);
    // a deck lies over the ground in its whole width, or the slope beside it would cover a corner
    const high = (e, w) => { const p = unit(C.x + (nx * e + tx * w) * METRE, C.y + (ny * e + ty * w) * METRE, C.z + (nz * e + tz * w) * METRE); return land.height(p.x, p.y, p.z); }, bank = kind === 'bridge' && Math.max(...[-span, span].map(e => { const m = high(e, 0); return Math.min(m + 1.5, Math.max(m, high(e, 4), high(e, -4))); })), deck = kind === 'ferry' ? level + .25 : Math.max(bank + .15, level + 1.22 + Math.min(half, 9) * .08);
    return { id: 'g' + R.cellOf[r] + '/' + Math.round(bu * 1e6), reach: r, cell: R.cellOf[r], u: bu, kind, half, level, deck, span, c: C, n: [nx, ny, nz], p0: { ...go(-E), toward: C }, p1: { ...go(E), toward: C }, over };
  }
  /** A close look at a link that a road would really use: finds its trails, and what it truly costs. Is it any good? */
  sound(l) {
    if (l.sound !== undefined) return l.sound; const G = l.gate; let more = 0, ok = true; const go = (a, b, ida, idb) => { if (!ok) return; const t = this.trail(a, b, ida, idb); if (!t.p) ok = false; else more += t.cost; };
    if (l.shore) { const S = l.a.sea ? l.a : l.b, L = S === l.a ? l.b : l.a, q = this.landing(l); if (!q) ok = false; else { go(L, q, L.id, q.id); if (ok) more += 5000 + dist(q, S) * 1.15 + 20 * L.h; } }
    else if (l.a.sea) { ok = this.open(l.a, l.b); more = l.cost; }
    else if (G) { const [p, q, i, j] = G.over ? [G.p0, G.p1, 'a', 'b'] : [G.p1, G.p0, 'b', 'a'], s = (G.span + 1) * METRE, to = e => unit(G.c.x + G.n[0] * e, G.c.y + G.n[1] * e, G.c.z + G.n[2] * e); ok = this.dry(G.p0, to(-s), 1, 1) && this.dry(to(s), G.p1, 1, 1); go(l.a, p, l.a.id, G.id + i); go(q, l.b, G.id + j, l.b.id); more += l.cost - dist(l.a, p) - dist(q, l.b); }
    else go(l.a, l.b, l.a.id, l.b.id);
    l.sound = ok; if (!ok) l.cost = Infinity; else if (more > l.cost * 1.15) { l.cost = more; return l.sound = 'dearer'; } return ok;
  }
  open(a, b) { const n = Math.ceil(dist(a, b) / 250), e = {}; for (let i = 0; i <= n; i++) { const p = part(a, b, i / n); this.see(p); this.land.look(p.x, p.y, p.z, 100, null, e); if (e.coast > -.004) return false; } return true; }
  /** Is it dry all the way from a to b, `least` metres from the sea and `off` from any river? */
  dry(a, b, least = 3, off = 3) { const far = dist(a, b); for (let m = 0; ; ) { const p = part(a, b, Math.min(1, m / (far || 1))); this.land.wet(p.x, p.y, p.z, wat2); const m0 = wat2.reach >= 0 ? off : least; if (wat2.kind || wat2.bank < m0) return false; if (m >= far) return true; m += clamp(wat2.bank - m0, 2.5, 30); } }
  see(p) { this.seen?.add(patchAt(this.land.grid, p.x, p.y, p.z)); }
  /** Where a link to the sea meets the water: coming in from the sea, at the lowest shore a little to the left or right. */
  shoreAt(l) {
    if (l.land !== undefined) return l.land; const { land } = this, L = l.a.sea ? l.b : l.a, S = l.a.sea ? l.a : l.b, e = {}, sx = L.y * S.z - L.z * S.y, sy = L.z * S.x - L.x * S.z, sz = L.x * S.y - L.y * S.x, sl = METRE / Math.sqrt(sx * sx + sy * sy + sz * sz); let best = 1e9; l.land = null;
    for (const k of [0, -1, 1, -2, 2, -3, 3, -4, 4]) {
      const off = k * 130 * sl, T = unit(L.x + sx * off, L.y + sy * off, L.z + sz * off), far = dist(S, T), n = Math.ceil(far / 25), dry = t => { const p = part(S, T, t); land.look(p.x, p.y, p.z, 0, null, e); return e.coast > 0; }; let i = 1; while (i <= n && !dry(i / n)) i++; if (i > n || i === 1) continue;
      let lo = (i - 1) / n, hi = i / n; for (let j = 0; j < 12; j++) { const t = (lo + hi) / 2; if (dry(t)) hi = t; else lo = t; } let up = 0; for (const m of [25, 60, 120]) { const p = part(S, T, hi + m / far); up = Math.max(up, land.height(p.x, p.y, p.z, 20) / m); } const s = up * 900 + Math.abs(k) * 40; if (s < best) { best = s; l.land = part(S, T, hi); l.land.toward = { x: S.x, y: S.y, z: S.z }; l.land.id = 's' + l.at; } if (up < .1) break;
    }
    return l.land;
  }
  /** The same, but one harbour for all who land within `HARBOUR` metres of each other, whatever place they come from and go to: that of the link with the least number, and never by its cost, which changes while roads are sought. Else two landing stages stood in each other. */
  landing(l) {
    if (l.port !== undefined) return l.port; const { land } = this, was = this.seen; let H = this.harbours.get(l.at);
    if (!H) {
      this.seen = new Set(); let q = this.shoreAt(l); if (q) {
        const S = l.a.sea ? l.a : l.b, e = {}, near = new Set(this.around({ ...q, id: Infinity }).map(n => n.id ?? n)), all = []; this.see(q); for (const n of [...near]) for (const m of this.around(this.node(n))) near.add(m); for (let c = cellAt(land.grid, q.x, q.y, q.z), i = -1; i < 4; i++) for (let k = 0, d = i < 0 ? c : land.grid.nbr[c * 4 + i]; k < 3; k++) { const n = d * 3 + k, R = land.rivers.spot; if (R[n * 3] || R[n * 3 + 1] || R[n * 3 + 2]) { const N = this.node(this.S + n); if (dist(N, q) < 3000) near.add(N.id); } }
        const by = new Set(); for (const n of near) { const N = this.node(n); if (N.sea || N.shut || dist(N, q) > 3000) continue; for (const m of this.around(N)) { const B = this.node(m); if (!B.sea || dist(B, q) > 4000) continue; const o = this.link(N, B); if (o.at < l.at && o.low && !by.has(o.at)) { by.add(o.at); all.push(o); } } }
        for (const o of all.sort((a, b) => a.at - b.at)) { const t = this.shoreAt(o); if (!t || dist(t, q) > HARBOUR || this.landing(o)?.id !== t.id) continue; const far = dist(S, t), n = Math.ceil(far / 25); let open = true; for (let i = 1; i < n && open; i++) if (far * (1 - i / n) > 12) { const p = part(S, t, i / n); land.look(p.x, p.y, p.z, 0, null, e); open = e.coast <= 0; } if (open) { q = t; break; }          // with the direction to sea of its own: what leads to it is remembered under its name, whoever asked first
 }
      }
      this.harbours.set(l.at, H = { q, seen: [...this.seen] });
    }
    if (was) for (const s of H.seen) was.add(s); this.seen = was; return l.port = H.q;
  }

  // ---- a trail: points some 50 m apart from one place to the next ----------------------------------------------------
  /** {p: [{x, y, z}..] from the place with the lesser name, or null, cost, straight, seen}. ida, idb: names of the ends. */
  trail(a, b, ida, idb) {
    if (String(ida) > String(idb)) [a, b, ida, idb] = [b, a, idb, ida]; const key = ida + '~' + idb; let T = this.told('trails', key); if (T) return T;
    const keep = this.seen; this.seen = new Set(); T = { p: null, cost: Infinity, straight: false, seen: null }; const shore = String(ida)[0] === 's' || String(idb)[0] === 's', far = dist(a, b), n = Math.max(1, Math.round(far / 40)); let cost = 0, worst = 0, h0 = 0, ok = true;
    const p = []; for (let i = 0; i <= n; i++) { const q = part(a, b, i / n), h = this.land.height(q.x, q.y, q.z); p.push(q); this.see(q); if (i) { const g = Math.abs(h - h0) / (far / n); worst = Math.max(worst, g); cost += far / n * (1 + steep(g)); } h0 = h; }
    ok = far < 2 || this.dry(a, b, shore ? .02 : 3); const back = a.toward && onward(a.toward, a, b) < .1 || b.toward && onward(a, b, b.toward) < .1;            // off a bridge one goes on, not straight back along the bank
    if (ok && (worst < .11 && !back || far < 12)) { T.p = p; T.cost = cost; T.straight = true; } else { const w = this.wind(a, b, far, shore); if (w && !(ok && !back && w.cost > cost * .8 && worst < .16)) { T.p = w.p; T.cost = w.cost; } else if (ok && worst < .3) { T.p = p; T.cost = cost; T.straight = true; } }
    if (T.straight && !shore && far > 350) T.p = this.wander(a, b, far, Math.max(worst + .02, .09)) || T.p;
    T.seen = [...this.seen]; this.seen = keep; if (keep) for (const s of T.seen) keep.add(s); this.trails.set(key, T); return T;
  }
  /** Nobody walks two kilometres along a ruler: a straight trail over easy ground sways a little to either side, dry and no steeper than `most`. It leaves both ends in the old direction, so all who go this way still share one road. */
  wander(a, b, far, most) {
    const n = Math.max(8, Math.round(far / 40)), nx = a.y * b.z - a.z * b.y, ny = a.z * b.x - a.x * b.z, nz = a.x * b.y - a.y * b.x, l = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz), f = 260;
    for (const w of [.16, .08]) {
      const p = []; let h0 = 0, ok = true; for (let i = 0; i <= n && ok; i++) { const t = i / n, q = part(a, b, t), e = exact.sin(Math.PI * t), o = Math.min(far, 1800) * w * e * e * clamp(noise(q.x * f + 5, q.y * f, q.z * f) * 1.6, -1, 1) * METRE * l, x = i && i < n ? unit(q.x + nx * o, q.y + ny * o, q.z + nz * o) : q, h = this.land.height(x.x, x.y, x.z); this.see(x); if (i && (Math.abs(h - h0) / dist(x, p[i - 1]) > most || !this.dry(p[i - 1], x))) ok = false; h0 = h; p.push(x); }
      if (ok) return p;
    }
    return null;
  }
  /** The cheapest winding way inside an ellipse round both ends. */
  wind(a, b, far, shore) {
    const { land } = this, N = this.N * FINE * Math.max(1, Math.floor(36 / land.grid.n)) /* some 80 to 150 m apart on a coarser planet too */, room = far * 1.35 + 500, pts = new Map(), heap = new Heap(), { f, a: fa, b: fb } = faceCoords(a.x, a.y, a.z), i0 = clamp(Math.floor((fa + 1) * N / 2), 0, N - 1), j0 = clamp(Math.floor((fb + 1) * N / 2), 0, N - 1), g = 2 / N;
    // what is known of a point stays for the next trails, which mostly run over the same ground: `spots`, `ups`
    const known = this.spots; if (known.size > 30000) known.clear(); if (this.ups.size > 90000) this.ups.clear();
    const point = id => {
      let p = pts.get(id); if (p !== undefined) return p; const F = Math.floor(id / (N * N)), i = id % N, j = Math.floor(id / N) % N; let s = known.get(id); if (!s) { dirs(F, -1 + (i + .5) * g, -1 + (j + .5) * g, v); s = { x: v[0], y: v[1], z: v[2], h: 0, bank: 0, wet: null, reach: -1, side: false, worn: 0 }; }
      if (dist(a, s) + dist(s, b) > room) p = null; else { if (s.wet === null) { fill(s); known.set(id, s); } else this.see(s); p = s.wet ? null : { x: s.x, y: s.y, z: s.z, h: s.h, bank: s.bank, reach: s.reach, side: s.side, worn: s.worn, F, i, j, id, g: Infinity, back: null, done: false }; } pts.set(id, p); return p; };
    const fill = p => { this.see(p); land.water(p.x, p.y, p.z, wat); p.h = wat.height; p.bank = wat.bank; p.wet = wat.kind !== '' || wat.bank < 6; p.reach = wat.reach; p.worn = 1 + WORN * clamp(noise(p.x * 1900, p.y * 1900, p.z * 1900) + .5, 0, 1.2); if (wat.reach >= 0 && wat.bank < 160) { land.along(wat.reach, wat.u, q8); p.side = (p.x - q8[0]) * (p.y * wat.dir[2] - p.z * wat.dir[1]) + (p.y - q8[1]) * (p.z * wat.dir[0] - p.x * wat.dir[2]) + (p.z - q8[2]) * (p.x * wat.dir[1] - p.y * wat.dir[0]) > 0; } };
    // may one step from p to q? Not over a brook that lies between them
    const free = (p, q, l) => { if (p.bank + q.bank > l + 4) return true; if (p.reach >= 0 && p.reach === q.reach && p.side !== q.side) return false; return p.bank > l || q.bank > l || this.dry(p, q, shore ? .02 : 3); };
    // heights between the points, each looked up once: on the same net twice as fine
    const N2 = N * 2, g2 = 1 / N, fine = this.ups, up = (F, i, j) => { if (i < 0 || j < 0 || i >= N2 || j >= N2) return null; const id = (F * N2 + j) * N2 + i; let h = fine.get(id); if (h === undefined) { dirs(F, -1 + (i + 1) * g2, -1 + (j + 1) * g2, v); h = land.height(v[0], v[1], v[2], 30); fine.set(id, h); } return h; };
    const climb = (p, q, l) => {
      if (p.id < 0 || q.id < 0 || p.F !== q.F) { const n = Math.max(2, Math.round(l / 40)); let h0 = p.h, k = 0; for (let i = 1; i <= n; i++) { const m = i < n && part(p, q, i / n), h = m ? land.height(m.x, m.y, m.z, 30) : q.h; k += steep((h - h0) / (l / n)); h0 = h; } return l * (1 + k / n); }
      const i = p.i * 2, j = p.j * 2, a = q.i - p.i, b = q.j - p.j, m = up(p.F, i + a, j + b); if (m === null) return l * (1 + steep((q.h - p.h) / l)); if (Math.abs(a) < 3 && Math.abs(b) < 3) return l * (1 + (steep(2 * (m - p.h) / l) + steep(2 * (q.h - m) / l)) / 2);
      const mean = (x, y) => { const X = Math.floor(x), Y = Math.floor(y); return ((up(p.F, X, Y) ?? m) + (up(p.F, X + 1, Y) ?? m) + (up(p.F, X, Y + 1) ?? m) + (up(p.F, X + 1, Y + 1) ?? m)) / 4; }, u = mean(i + a / 2, j + b / 2), w = mean(i + a * 1.5, j + b * 1.5); return l * (1 + (steep(4 * (u - p.h) / l) + steep(4 * (m - u) / l) + steep(4 * (w - m) / l) + steep(4 * (q.h - w) / l)) / 4);
    };
    const least = p => { const d = dist(p, B), e = Math.abs(p.h - B.h) / EASY; return e > d ? 2 * e : d + e * e / (d || 1); };       // no way can cost less: so steep a climb, or a longer way round
    const A = { ...a, g: 0, back: a.toward, F: f, i: i0, j: j0, id: -1 }, B = { ...b, g: Infinity, id: -2 }; fill(A); fill(B); heap.push(far, A); let count = 0;
    while (heap.size) {
      const p = heap.pop(); if (p.done) continue; p.done = true; if (p === B) { const out = []; for (let q = B; ; q = q.back) { out.push({ x: q.x, y: q.y, z: q.z }); if (q === A) break; } const cost = B.g; return { p: this.ease(out.reverse(), shore), cost }; } if (++count > 7000) return null;
      const go = (q, l) => { if (!q || q.done) return; let c = p.g + l * (1 + steep((q.h - p.h) / l)); if (c >= q.g) return; if (l > 30) c = p.g + climb(p, q, l) * (p.worn + q.worn) / 2; if (p.back) { const t = 1 - onward(p.back, p, q); c += 14 * t + 45 * t * t + (t > .6 ? (p === A ? 2500 : 500) * (t - .6) : 0); } if (q === B && b.toward) { const t = 1 - onward(p, B, b.toward); c += 14 * t + 45 * t * t + (t > .6 ? 2500 * (t - .6) : 0); } if (c < q.g && free(p, q, l)) { q.g = c; q.back = p; heap.push(c + 1.4 * least(q), q); } };
      for (const [di, dj] of p === A ? START : STEPS) { const q = point(this.at(p.F, p.i + di, p.j + dj, N)); if (q) go(q, dist(p, q)); } const l = dist(p, B); if (l < 130) go(B, l);
    }
    return null;
  }
  /** Rounds the corners of a found trail, as long as it stays dry. */
  ease(p, shore) {
    // a road along a slope is not to be smoothed up and down it
    const up = e => e.up ??= this.land.height(e.x, e.y, e.z, 30), rise = (a, x, b) => { const s = (u, v) => { const d = dist(u, v); return d < 1 ? 0 : Math.abs(up(u) - up(v)) / d; }; return Math.max(s(a, x), s(x, b)); };
    for (let round = 0; round < 6; round++) { const q = p.map((e, i) => i && i < p.length - 1 ? unit(p[i - 1].x + 2 * e.x + p[i + 1].x, p[i - 1].y + 2 * e.y + p[i + 1].y, p[i - 1].z + 2 * e.z + p[i + 1].z) : e); for (let i = 1; i < p.length - 1; i++) { this.land.water(q[i].x, q[i].y, q[i].z, wat); if (wat.kind || wat.bank < (shore ? 1.5 : 7)) q[i] = p[i]; else if (rise(q[i - 1], q[i], p[i + 1]) > Math.max(.16, rise(p[i - 1], p[i], p[i + 1]))) q[i] = p[i]; } for (let again = 0, wet = true; wet; again++) { wet = false; for (let i = 1; i < p.length; i++) if ((q[i] !== p[i] || q[i - 1] !== p[i - 1]) && !this.dry(q[i - 1], q[i], shore ? .02 : 3)) { q[i - 1] = p[i - 1]; q[i] = p[i]; wet = true; } if (again > 8) { q.splice(0, q.length, ...p); break; } } p = q; }
    for (let i = 1; i < p.length - 1; i++) if (onward(p[i - 1], p[i], p[i + 1]) < .6 && this.dry(p[i - 1], p[i + 1], shore ? .02 : 3)) { p.splice(i, 1); i = Math.max(0, i - 2); } return p; }

  /** Where the road over a link leaves p: at the near end of its crossing, if it has one, else the place it leads to. */
  beyond(l, p, q) { if (l.shore && !p.sea) return this.landing(l) || q; const G = l.gate; return G ? (l.a.id === p.id) === G.over ? G.p0 : G.p1 : q; }

  // ---- a leg: over the net from one number to another ------------------------------------------------------------------
  /** Least costly path of places. before, after: places it comes from and goes on to, so that it does not turn round there. */
  search(from, to, before = null, after = null, by = []) {
    const mine = new Set(by); for (const id of [from, to]) if (id >= this.S) mine.add(id >= this.S + this.land.grid.C * 3 ? id - this.S - this.land.grid.C * 3 : Math.floor((id - this.S) / 3)); else for (const c of this.zone(id)) mine.add(c); for (const c of [...mine]) if (c >= 0 && c < this.land.grid.C) for (const k of this.kin(c)) mine.add(k);
    const A = this.node(from), B = this.node(to), far = dist(A, B), most = far * 6 + 600000; if (A.shut || B.shut) return null; const near = new Set(this.around(B)), room = far * 1.5 + 9000;
    for (let round = 0; round < 40; round++) {
      const g = new Map([[from, 0]]), back = new Map([[from, before]]), done = new Set(), heap = new Heap(); heap.push(far, A); let path = null;
      while (heap.size) {
        const p = heap.pop(); if (done.has(p.id)) continue; done.add(p.id); if (p.id === to) { path = [p]; for (let q = p; q.id !== from; ) { q = back.get(q.id); path.push(q); } path.reverse(); break; }
        const c = g.get(p.id), prev = back.get(p.id), next = this.around(p); if (c > most) break; for (let i = 0; i <= next.length; i++) { const id = i < next.length ? next[i] : near.has(p.id) ? to : -1; if (id < 0 || done.has(id)) continue; const q = this.node(id); if (dist(A, q) + dist(q, B) > room) continue; this.seen?.add(q.patch); const l = this.link(p, q); if (l.cost === Infinity || this.past(l)?.some(e => !mine.has(e))) continue; let d = c + l.cost; if (prev) d += bend(1 - onward(this.beyond(this.link(prev, p), p, prev), p, this.beyond(l, p, q))); if (l.gate) for (let z = p, y = prev, n = 0; y && n < 6 && z.id !== from; z = y, y = back.get(y.id), n++) if (this.link(y, z).gate?.reach === l.gate.reach) { d += 9000; break; } if (id === to && after) d += bend(1 - onward(this.beyond(l, q, p), q, after)); if (d < (g.get(id) ?? Infinity)) { g.set(id, d); back.set(id, p); heap.push(d + dist(q, B), q); } }
      }
      if (!path) return null; let fine = true; for (let i = 1; i < path.length; i++) if (this.sound(this.link(path[i - 1], path[i])) !== true) { const l = this.link(path[i - 1], path[i]); if (l.sound === 'dearer') l.sound = true; fine = false; } if (fine) return { path: path.map(p => p.id), cost: g.get(to) };
    }
    return null;
  }
  /** Something found with `search` and kept, without all the places looked at on the way. */
  kept(where, key, find) { const was = this.seen; this.seen = null; let l = this.told(where, key); if (l) { this.seen = was; return l; } this.seen = new Set(); this.nodes.clear(); this.links.clear(); const r = find(); l = { path: r?.path || null, cost: r?.cost ?? Infinity, seen: this.seen.blind ? null : [...this.seen] }; this.seen = was; this[where].set(key, l); return l; }
  leg(a, b) { if (a > b) [a, b] = [b, a]; return this.kept('legs', a + '-' + b, () => { const sea = this.S + this.land.grid.C * 3; if (a >= sea && b >= sea) { const A = this.node(a), B = this.node(b); if (!A.shut && !B.shut && this.open(A, B)) return { path: [a, b], cost: dist(A, B) * 1.15 }; } return this.search(a, b); }); }

  // ---- a way -------------------------------------------------------------------------------------------------------------
  /** The road between two town places (numbers from `seats`), or null. The same both ways round, whatever was asked before. */
  way(s0, s1) { const g = this.walk(s0, s1); let r; do r = g.next(); while (!r.done); return r.value; }
  /** What was found on the way is kept, but not for ever: round every town of a long history it would be hundreds of megabytes. Only between two ways, and nothing hangs on it: whatever is missing is found again, the same. */
  trim() { this.book?.trim(); for (const [k, most] of this.room) { const M = this[k]; if (M?.size > most) { let n = M.size - most * .7; for (const key of M.keys()) { if (n-- <= 0) break; M.delete(key); } } } }
  /** The same in pieces of some 10 to 100 ms, for a worker that has other things to do as well. */
  *walk(s0, s1) {
    if (s0 === s1 || !(s0 >= 0) || !(s1 >= 0)) return null; const a = Math.min(s0, s1), b = Math.max(s0, s1), key = a + '-' + b; if (this.ways.has(key)) return this.ways.get(key); this.trim();
    const { S } = this, on = this.land.rivers.spot; let path = null; if (!on[a * 3] && !on[a * 3 + 1] && !on[a * 3 + 2] || !on[b * 3] && !on[b * 3 + 1] && !on[b * 3 + 2]) { this.ways.set(key, null); return null; }
    if (Math.floor(a / 3) === Math.floor(b / 3)) path = this.leg(S + a, S + b).path;
    else for (let t = 0, learnt = new Map(); t < 60; t++) {       // what one way learns about dear steps stays its own: else the answer would hang on what was asked before
      const hops = this.hops(a, b, learnt); if (!hops) break; let fine = true; for (let i = 1; i < hops.length; i++) { const l = this.leg(hops[i - 1], hops[i]), e = this.edge(hops[i - 1], hops[i]), was = learnt.get(e) ?? e.cost; if (!l.path) { learnt.set(e, Infinity); fine = false; } else if (l.cost > was * 1.2) { learnt.set(e, l.cost); fine = false; } yield; } if (!fine) continue;
      // over the middle places without stopping there: a road goes on past a town's place, and never over the river to it and back
      path = [hops[0]]; let ends = [];
      for (let i = 1; i < hops.length; i++) { const l = this.leg(hops[i - 1], hops[i]).path, p = l[0] === hops[i - 1] ? l : [...l].reverse(); ends.push(p); }
      let line = [...ends[0]]; for (let i = 1; i < ends.length; i++) { line = this.join(line, ends[i]); yield; } path = this.unloop(line); break;
    }
    this.nodes.clear(); this.links.clear(); const w = path && path.length > 1 && this.lay(path, a, b); this.ways.set(key, w || null); return w || null;
  }
  /** How far back from its end p may be changed when it goes on there: the number of the first place that may not stay. */
  turns(p) { const sea = this.S + this.land.grid.C * 3; if (p[p.length - 1] >= sea) return p.length; this.nodes.clear(); this.links.clear(); let i = Math.max(0, p.length - 4); for (let n = 0, k = p.length - 1; n < 8 && k > 0; n++, k--) { if (p[k] >= sea || p[k - 1] >= sea) break; if (this.link(this.node(p[k]), this.node(p[k - 1])).gate) i = Math.min(i, k - 1); } return i; }
  /** Two legs that meet at a place become one line past it. */
  join(p, q) {
    const H = p[p.length - 1], sea = this.S + this.land.grid.C * 3; if (H >= sea) return [...p, ...q.slice(1)]; let i = p.length - 1, j = 0; const back = (l, k, by) => { let n = 0; for (; n < 3 && k + by >= 0 && k + by < l.length; n++) { k += by; if (l[k] >= this.S || this.node(l[k]).sea) { k -= by; break; } } return k; };
    this.nodes.clear(); this.links.clear();
    // over a river to the middle place and straight back again? Then from before the one crossing to behind the other
    const over = (l, k, by) => { const out = []; for (let n = 0; n < 8 && k + by >= 0 && k + by < l.length; n++, k += by) { if (l[k] >= sea || l[k + by] >= sea) break; const G = this.link(this.node(l[k]), this.node(l[k + by])).gate; if (G) out.push([G.reach, k + by]); } return out; }, P = over(p, i, -1), Q = over(q, j, 1); i = back(p, i, -1); j = back(q, j, 1); for (const [r, k] of P) for (const [t, m] of Q) if (r === t) { i = Math.min(i, k); j = Math.max(j, m); }
    const x = p[i], y = q[j]; if (x === y) return [...p.slice(0, i), ...q.slice(j)]; if (i === p.length - 1 || j === 0) return [...p, ...q.slice(1)];
    const b = p[i - 1] ?? -1, e = q[j + 1] ?? -1, turn = x > y, key = turn ? y + '/' + e + '/' + x + '/' + b : x + '/' + b + '/' + y + '/' + e, d = this.kept('detours', key, () => { const N = n => n >= 0 ? { ...this.node(n) } : null;
      const by = [Math.floor((H - this.S) / 3)]; return turn ? this.search(y, x, N(e), N(b), by) : this.search(x, y, N(b), N(e), by); });
    if (!d.path) return [...p, ...q.slice(1)]; const m = turn ? [...d.path].reverse() : d.path; return [...p.slice(0, i), ...m, ...q.slice(j + 1)];
  }
  unloop(p) { const out = [], at = new Map(); for (const n of p) { if (at.has(n)) { const k = at.get(n); for (const m of out.splice(k + 1)) at.delete(m); continue; } at.set(n, out.length); out.push(n); } return out; }
  // over cells: what a step costs at least, by their heights and the lie of the land
  hub(c) { const { land } = this, R = land.rivers, o = c * 9; if (R.spot[o] || R.spot[o + 1] || R.spot[o + 2]) return this.S + c * 3; return this.S + land.grid.C * 3 + c; }
  edge(a, b) {
    if (a > b) [a, b] = [b, a]; const E = this.edges ||= new Map(), key = a * this.T + b; let e = E.get(key); if (e) return e; const { land } = this, C3 = land.grid.C * 3, sea = this.S + C3, A = this.spotOf(a), B = this.spotOf(b), len = dist(A, B), sa = a >= sea, sb = b >= sea; let cost;
    if (sa && sb) cost = len * 1.15; else if (sa || sb) cost = len * 1.2 + 5000; else { const r = land.shape.rough, q = (r[A.c] + r[B.c]) / 2, h = Math.abs(land.shape.up[A.c] - land.shape.up[B.c]) / len; cost = len * (1.5 + .3 * hash(a, b, 4) + Math.min(5, steep(h) * .6) + 1.6 * smooth(20, 700, q)); }
    e = { cost }; E.set(key, e); return e;
  }
  spotOf(id) { const { S } = this, { grid, rivers: R } = this.land, C3 = grid.C * 3; if (id >= S + C3) { const c = id - S - C3, o = c * 3; return { c, x: grid.xyz[o], y: grid.xyz[o + 1], z: grid.xyz[o + 2] }; } const o = (id - S) * 3; return { c: Math.floor((id - S) / 3), x: R.spot[o], y: R.spot[o + 1], z: R.spot[o + 2] }; }
  /** The cells next to one, and over one corner of each square of four that one of the two which is easier. */
  beside(c) {
    const B = this.nextTo ||= new Map(); let l = B.get(c); if (l) return l; const { nbr } = this.land.grid, n = [0, 1, 2, 3].map(q => nbr[c * 4 + q]); l = [...new Set(n)];
    for (const [i, j] of [[0, 2], [0, 3], [1, 2], [1, 3]]) { let d = -1; for (let q = 0; q < 4 && d < 0; q++) { const m = nbr[n[i] * 4 + q]; if (m !== c && m !== n[j]) for (let w = 0; w < 4; w++) if (nbr[n[j] * 4 + w] === m) d = m; } if (d < 0 || l.includes(d)) continue; const u = this.edge(this.hub(c), this.hub(d)).cost, w = this.edge(this.hub(n[i]), this.hub(n[j])).cost; if (u < w || u === w && Math.min(c, d) < Math.min(n[i], n[j])) l.push(d); }
    B.set(c, l); return l;
  }
  hops(a, b, learnt) {
    const { S } = this, ca = Math.floor(a / 3), cb = Math.floor(b / 3), A = this.hub(ca), B = this.hub(cb), T = this.spotOf(B), g = new Map([[ca, 0]]), from = new Map(), done = new Set(), heap = new Heap(); heap.push(0, ca);
    while (heap.size) {
      const c = heap.pop(); if (done.has(c)) continue; done.add(c); if (c === cb) { const out = [B]; for (let q = c; q !== ca; ) { q = from.get(q); out.push(this.hub(q)); } out.reverse(); if (S + a !== A) out.unshift(S + a); if (S + b !== B) out.push(S + b); return out; }
      const d = g.get(c), h = this.hub(c); for (const m of this.beside(c)) { if (done.has(m)) continue; const k = this.hub(m), E = this.edge(h, k), e = d + (learnt.get(E) ?? E.cost); if (e < (g.get(m) ?? Infinity)) { g.set(m, e); from.set(m, c); heap.push(e + dist(this.spotOf(k), T), m); } }
    }
    return null;
  }

  // ---- the line itself, from a found path: pieces that other roads through the same places share -------------------------
  lay(path, s0, s1) {
    const sea = this.S + this.land.grid.C * 3, C = [this.node(path[0])]; for (let i = 1; i < path.length; i++) { const a = this.node(path[i - 1]), b = this.node(path[i]); if (a.id >= sea && b.id >= sea) { C.push(b); continue; } const l = this.link(a, b); if (l.gate) { const G = l.gate, f = (l.a === a) === G.over; C.push({ ...(f ? G.p0 : G.p1), id: G.id + (f ? 'a' : 'b') }, { ...G.c, id: G.id, gate: G, turn: !f }, { ...(f ? G.p1 : G.p0), id: G.id + (f ? 'b' : 'a') }); } else if (l.shore) { const q = this.landing(l); if (!q) return null; C.push({ ...q, shore: true, sea: true }); } C.push(b); }
    // no turning round at a place of the net, when one can go there directly
    for (let i = 1; i < C.length - 1; i++) { const a = C[i - 1], c = C[i], b = C[i + 1]; if (!(c.id < this.S) || c.sea || a.sea || b.sea || a.gate || b.gate || onward(a, c, b) > -.5) continue; const t = this.trail(a, b, a.id, b.id); if (t.p && t.cost < (dist(a, c) + dist(c, b)) * 2.5 + 4000) C.splice(i--, 1), i = Math.max(0, i - 1); }
    // nor by way of one so close to a crossing that there is no room to turn towards it (nor through a town's place there, when one only comes by)
    for (let i = 1; i < C.length - 1; i++) { const a = C[i - 1], c = C[i], b = C[i + 1]; if (!(c.id < this.S || c.id < sea && (a.toward && dist(a, c) < 130 || b.toward && dist(b, c) < 130)) || a.sea || b.sea || c.sea || a.gate || b.gate || !(a.toward && dist(a, c) < 330 || b.toward && dist(b, c) < 330) || onward(a, c, b) > .93) continue; const t = this.trail(a, b, a.id, b.id); if (t.p && t.cost < Math.max((dist(a, c) + dist(c, b)) * 1.6, this.trail(a, c, a.id, c.id).cost + this.trail(c, b, c.id, b.id).cost) + 500) C.splice(i--, 1), i = Math.max(0, i - 1); }
    // nor at one a few steps from the town one comes to: there was no room left to turn, and the road bent sharply by the first houses
    for (const far of [false, true]) {
      if (C.length < 4) break; const k = far ? C.length - 1 : 0, i = far ? k - 1 : 1, T = C[k], c = C[i], b = C[far ? k - 2 : 2]; if (!(T.id >= this.S && T.id < sea && c.id < this.S) || c.sea || c.gate || b.sea || b.gate || dist(T, c) > 60) continue;
      const t = this.trail(T, b, T.id, b.id), u = this.trail(c, b, c.id, b.id); if (t.p && u.p && t.cost < u.cost * 1.15 + dist(T, c) + 300) C.splice(i, 1);
    }
    // and of the town's own neighbours the last is the one with the best way in, by what the ways cost as they lie: the search only guessed it, and two guesses gave two roads beside each other
    for (const far of [false, true]) {
      if (C.length < 4) break; const k = far ? C.length - 1 : 0, i = far ? k - 1 : 1, T = C[k], c = C[i], b = C[far ? k - 2 : 2]; if (!(T.id >= this.S && T.id < sea && c.id < this.S) || c.sea || c.gate || b.sea || b.gate) continue;
      const cost = (p, q) => this.trail(p, q, p.id, q.id).cost, past = (p, q) => this.past({ a: p, b: q }) || [], ok = [...past(T, c), ...past(c, b)]; let best = (cost(T, c) + cost(c, b)) * .9, to = null;
      for (const { to: q } of this.fan(T)) if (q.id < this.S && q.id !== c.id && !q.sea && dist(T, q) + dist(q, b) < best) { const all = q.id === b.id ? cost(T, b) : cost(T, q) + cost(q, b); if (all < best && past(q, b).every(e => ok.includes(e)) && (q.id === b.id || this.hook(T, q, b) > .75 * NEAR)) { best = all; to = q; } }
      if (to) C.splice(i, 1, ...to.id === b.id ? [] : [to]);
    }
    // nor at one close behind a bridge, where the winding ways to it and from it come back on each other. (Not from a town: other roads leave it towards that place)
    for (let i = 1; i < C.length - 1; i++) {
      const a = C[i - 1], c = C[i], b = C[i + 1]; if (!(c.id < this.S) || a.id >= this.S || b.id >= this.S || a.sea || b.sea || c.sea || a.gate || b.gate || !(a.toward && dist(a, c) < 260 || b.toward && dist(b, c) < 260)) continue;
      const out = q => { const t = this.trail(c, q, c.id, q.id); if (!t.p) return null; const l = String(c.id) > String(q.id) ? [...t.p].reverse() : t.p; let go = 0, i = 1; for (; i < l.length - 1 && go < 90; i++) go += dist(l[i - 1], l[i]); return { q: l[i], cost: t.cost }; }, x = out(a), y = out(b); if (!x || !y || onward(x.q, c, y.q) > .1) continue;
      const t = this.trail(a, b, a.id, b.id); if (t.p && t.cost < (x.cost + y.cost) * 1.05) C.splice(i--, 1), i = Math.max(0, i - 1);
    }
    // a road from a town along its river goes by the head of the town's bridge, where the road of all who only come by runs: else two lie side by side
    for (let i = 0; i < C.length; i++) for (const w of [-1, 1]) {
      const T = C[i], X = C[i + w], Z = C[i - w]; if (!X || T.sea || X.sea || X.toward || X.gate || !(T.id >= this.S && T.id < sea && (X.id < this.S || X.toward && !X.shore))) continue; const R = this.land.rivers, o = (T.id - this.S) * 3, r = R.spotOn[o]; if (r < 0) continue;
      const G = this.gate(T, X, r, Math.min(M - 1, Math.floor(R.spotOn[o + 1]))); if (!G) continue; const [e, side] = dist(G.p0, T) < dist(G.p1, T) ? [G.p0, 'a'] : [G.p1, 'b'], E = { ...e, id: G.id + side }; if (X.toward && X.id.startsWith(G.id)) continue; if (dist(E, T) > 130 || dist(E, X) < 260 || onward(T, E, X) < .55 || !this.dry(T, E, 3, 3)) continue;
      const t = this.trail(E, X, E.id, X.id), was = this.trail(T, X, T.id, X.id); if (!t.p || !was.p || !this.trail(T, E, T.id, E.id).p || t.cost > was.cost * 1.1 + 400) continue; if (Z && Z.id === E.id) { C.splice(i, 1); i--; break; } C.splice(w > 0 ? i + 1 : i, 0, E); if (w < 0) i++;
    }
    // nor at one from which the way on is the way one came, up to its middle: there one would go out and back on one road
    for (let i = 1; i < C.length - 1; i++) {
      const a = C[i - 1], c = C[i], b = C[i + 1]; if (!(c.id < this.S) || a.sea || b.sea || c.sea || a.gate || b.gate || onward(a, c, b) > .3) continue; const d = this.hook(a, c, b); if (d > .75 * NEAR) continue;
      const t = this.trail(a, b, a.id, b.id); if (t.p && t.cost < (this.trail(a, c, a.id, c.id).cost + this.trail(c, b, c.id, b.id).cost) * (d > 12 ? .5 : 1)) C.splice(i--, 1), i = Math.max(0, i - 1);
    }
    // on the open sea straight on where there is nothing in the way
    for (let i = 1; i < C.length - 1; i++) if (C[i].sea && !C[i].shore && (C[i].id < this.S || onward(C[i - 1], C[i], C[i + 1]) < .5) && C[i - 1].sea && C[i + 1].sea && this.open(C[i - 1].shore ? part(C[i - 1], C[i + 1], .02) : C[i - 1], C[i + 1].shore ? part(C[i - 1], C[i + 1], .98) : C[i + 1])) C.splice(i--, 1);
    const parts = [], n = C.length; for (let i = 0; i < n; i++) parts.push(this.piece(i ? C[i - 1] : null, C[i], i < n - 1 ? C[i + 1] : null)); this.meet(parts);
    let total = 0, count = 1; for (const { p } of parts) count += p.n - 1; const dir = new Float64Array(count * 3), up = new Float32Array(count), s = new Float64Array(count), kind = new Uint8Array(count), crossings = []; let o = 0; const at = [];
    for (const { p, turn } of parts) {
      for (let k = o ? 1 : 0; k < p.n; k++) { const i = turn ? p.n - 1 - k : k; dir.set(p.dir.subarray(i * 3, i * 3 + 3), o * 3); up[o] = p.up[i]; kind[o] = p.kind[i]; s[o] = total + (turn ? p.len - p.s[i] : p.s[i]); o++; }
      if (p.gate) { const G = p.gate; crossings.push({ kind: G.kind, place: Float64Array.of(G.c.x, G.c.y, G.c.z), dir: Float64Array.from(turn ? G.n.map(e => -e) : G.n), length: across(G) * 2, deck: G.deck, level: G.level, half: G.half, reach: this.land.rivers.reachOf[G.cell], u: G.u, s: total + (turn ? p.len - p.mid : p.mid), id: G.id }); } at.push({ key: p.key, s: total, len: p.len, turn }); total += p.len;
    }
    for (let i = 0; i < count; i++) if (kind[i] === SEA && (!i || kind[i - 1] !== SEA)) { let e = i; while (e + 1 < count && kind[e + 1] === SEA) e++; const x = dir[e * 3] - dir[i * 3], y = dir[e * 3 + 1] - dir[i * 3 + 1], z = dir[e * 3 + 2] - dir[i * 3 + 2], l = 1 / (Math.sqrt(x * x + y * y + z * z) || 1); crossings.push({ kind: 'ferry', sea: true, place: dir.slice(i * 3, i * 3 + 3), to: dir.slice(e * 3, e * 3 + 3), dir: Float64Array.of(x * l, y * l, z * l), length: s[e] - s[i], deck: .25, level: 0, half: 0, reach: -1, u: 0, s: s[i], id: 'sea' + s0 + '-' + s1 + '-' + i }); i = e; }
    crossings.sort((a, b) => a.s - b.s); return { from: s0, to: s1, length: total, n: count, dir, up, s, kind, crossings, pieces: at };
  }
  /** Two pieces meet in the middle of a trail, and each was drawn round without knowing the other: where the way turns there by more than 14 degrees within 16 m it is drawn round over both. Hangs on those two pieces alone, and is remembered as pieces are, in the book of roads too. */
  meet(parts) {
    const list = ({ p, turn }) => { const l = Array.from({ length: p.n }, (_, i) => [{ x: p.dir[i * 3], y: p.dir[i * 3 + 1], z: p.dir[i * 3 + 2] }, p.kind[i]]); return turn ? l.reverse() : l; };
    const other = o => ({ get p() { return o.p; }, set p(P) { o.p = P; }, turn: !o.turn }), J = parts.slice(1).map((_, i) => [[parts[i].p.key, parts[i + 1].p.key].sort().join('&'), i + 1]).sort((a, b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0).map(e => e[1]);          // in an order of their own, or one and the same road lay otherwise by a town for each place it goes to
    for (const i of J) {
      const back = parts[i].p.key < parts[i - 1].p.key, a = back ? other(parts[i]) : parts[i - 1], b = back ? other(parts[i - 1]) : parts[i], A = list(a), B = list(b); let x = A.length - 1, y = 0, sa = 0, sb = 0; while (x > 0 && A[x][1] === LAND && A[x - 1][1] === LAND && sa < 150) { sa += dist(A[x][0], A[x - 1][0]); x--; } while (y < B.length - 1 && B[y][1] === LAND && B[y + 1][1] === LAND && sb < 150) { sb += dist(B[y][0], B[y + 1][0]); y++; } if (sa < 12 || sb < 12) continue;
      const name = 'm' + sign(a.p.key + '&' + b.p.key), names = [name + 'a', name + 'b'], was = this.seen; this.seen = null; const known = names.map(k => this.told('pieces', k)); this.seen = was;
      if (known[0] && known[1]) { if (known[0].n) [a, b].forEach((o, k) => { const P = known[k], old = o.p; if (!P.seen) P.gate = old.gate; P.shore = old.shore; P.mid ??= middle(P); o.p = P; }); continue; }
      const l = [...A.slice(x), ...B.slice(1, y + 1)].map(e => e[0]), s = [0]; for (let j = 1; j < l.length; j++) s.push(s[j - 1] + dist(l[j - 1], l[j])); const at = m => { let j = 1; while (j < l.length - 1 && s[j] < m) j++; return part(l[j - 1], l[j], clamp((m - s[j - 1]) / (s[j] - s[j - 1] || 1), 0, 1)); }; let sharp = 1; for (let m = Math.max(8, sa - 16); m <= Math.min(s[s.length - 1] - 8, sa + 16); m += 2) sharp = Math.min(sharp, onward(at(m - 8), at(m), at(m + 8))); if (sharp > (a.p.seen || b.p.seen ? .97 : .96)) continue;          // from the book, where points are rounded: what was drawn round then was found above
      const R = Math.min(sa, sb, 110) - 1, from = sa - R, to = sa + R, n = Math.max(6, Math.round(2 * R / 5)); let q = Array.from({ length: n + 1 }, (_, j) => at(from + (to - from) * j / n)), best = null;
      const dry = e => { this.land.water(e.x, e.y, e.z, wat); return wat.kind ? -1 : wat.bank; }, bank = q.map(dry), hill = l => { let g = 0; for (let j = 4; j < l.length; j += 2) g = Math.max(g, Math.abs(this.land.height(l[j].x, l[j].y, l[j].z, 30) - this.land.height(l[j - 4].x, l[j - 4].y, l[j - 4].z, 30)) / (dist(l[j], l[j - 4]) || 1)); return g; }, most = Math.max(.2, hill(q) + .05), turnOf = l => { let w = 1; for (let j = 2; j < l.length - 2; j++) w = Math.min(w, onward(l[j - 2], l[j], l[j + 2])); return w; };
      for (let turn = 1; turn <= 400; turn++) { q = q.map((e, j) => { if (j < 2 || j > n - 2) return e; const u = q[j - 1], w = q[j + 1], g = unit(u.x + 2 * e.x + w.x, u.y + 2 * e.y + w.y, u.z + 2 * e.z + w.z); return dry(g) >= Math.min(5, bank[j]) ? g : e; }); if (turn % 50 === 0 && turnOf(q) > (best?.w ?? Math.max(sharp, -1) + .01) + .002 && hill(q) <= most && this.drier(q.map(e => [e, LAND]), 1)) best = { w: turnOf(q), q }; if (best?.w > .985) break; }
      if (!best) { for (const k of names) this.pieces.set(k, { key: k + '#0', n: 0, len: 0, dir: new Float64Array(0), up: new Float32Array(0), s: new Float64Array(0), kind: new Uint8Array(0), gate: null, seen: a.p.seen && b.p.seen ? [...new Set([...a.p.seen, ...b.p.seen])] : null }); continue; }          // nothing better was found: that is remembered too
      const cut = best.q[n >> 1], keepA = [], keepB = []; { let m = 0; for (let j = x; j < A.length && m < from - .5; j++) { keepA.push(A[j]); if (j + 1 < A.length) m += dist(A[j][0], A[j + 1][0]); } m = 0; for (let j = y; j >= 0 && m < s[s.length - 1] - to - .5; j--) { keepB.unshift(B[j]); if (j) m += dist(B[j][0], B[j - 1][0]); } }
      const h = n >> 1, NA = [...A.slice(0, x), ...keepA, ...best.q.slice(0, h + 1).map(e => [e, LAND])], NB = [...best.q.slice(h).map(e => [e, LAND]), ...keepB, ...B.slice(y + 1)];
      const all = a.p.seen && b.p.seen ? new Set([...a.p.seen, ...b.p.seen]) : null; this.seen = all; for (const e of best.q) this.see(e);
      [[a, NA], [b, NB]].forEach(([o, l], k) => { const { gate, shore } = o.p; o.p = this.grounded(names[k], o.turn ? [...l].reverse() : l, gate, shore); o.p.shore = shore; this.pieces.set(names[k], o.p); }); for (const o of [a, b]) o.p.seen = all && [...all]; this.seen = was;
    }
  }
  /** The stretch around control point c, between the middles of the trails to its neighbours. */
  piece(p, c, q) {
    const name = e => e ? e.id : '', turn = p && q ? String(p.id) > String(q.id) : !p; if (turn) [p, q] = [q, p]; const key = name(p) + '|' + c.id + '|' + name(q);
    const was = this.seen; this.seen = null; let P = this.told('pieces', key); if (P) { if (!P.seen) P.gate = c.gate || null; } else { this.seen = new Set(); P = this.make(key, p, c, q); P.seen = this.seen.blind ? null : [...this.seen]; this.pieces.set(key, P); } P.shore = !!c.shore; P.mid ??= middle(P); this.seen = was; return { p: P, turn };
  }
  /** The trail between two places as wheels have worn it: pulled into long easy bends once and for all, whoever comes along. Worked out for each road that passes, the same half kilometre lay some ten
   *  metres aside for each of them, and two roads ran side by side where people would have trodden one. */
  arm(a, b) {
    const t = this.trail(a, b, a.id, b.id); if (!t.p || t.arm) return t; const was = this.seen, by = String(a.id)[0] === 's' || String(b.id)[0] === 's'; this.seen = new Set();
    let l = this.supple(t.p.map(e => [e, LAND]), by ? .5 : 5); if (!by) l = this.eased(l, [0, 0], 5); if (!this.drier(l, by ? .02 : 1)) l = t.p.map(e => [e, LAND]); const q = this.soften(l, by ? 1 : 5); if (q !== l && this.drier(q, by ? .02 : 1)) l = q; if (!by) l = this.swing(l, 5);
    t.arm = l.map(e => e[0]); if (t.seen) for (const s of t.seen) this.seen.add(s); if (t.seen) t.seen = [...this.seen]; if (was) for (const s of this.seen) was.add(s); this.seen = was; return t;
  }
  drier(l, least) { for (let i = 1; i < l.length; i++) if (l[i][1] === LAND && l[i - 1][1] === LAND && !this.dry(l[i - 1][0], l[i][0], least, 1)) return false; return true; }
  /** The roads of the net that leave e: [{to, far}], to: the next place, or the near end of the bridge on the way there. Hangs on the net alone, never on who walks there or what was asked before. */
  fan(e) {
    let out = this.fans.get(e.id); if (out) return out; out = []; if (String(e.id)[0] === 's') return out;
    if (typeof e.id !== 'number') {          // the head of a bridge: all places of the net whose way over the river leads there. (Towns come after them, as they do at a place of the net)
      const { N } = this, { f, a, b } = faceCoords(e.x, e.y, e.z), i = Math.floor((a + 1) * N / 2), j = Math.floor((b + 1) * N / 2), all = []; for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) { const id = this.at(f, i + x, j + y, N); if (!all.includes(id)) all.push(id); }
      for (const id of all) { const q = this.node(id), far = dist(e, q); if (!q.shut && !q.sea && far < 3000 && this.fan(q).some(o => o.to.id === e.id)) out.push({ to: q, far }); } this.fans.set(e.id, out); return out;
    }
    const E = this.node(e.id);
    for (const id of this.around(E)) {
      const q = this.node(id); if (q.shut || q.sea && e.id < this.S) continue; const l = this.link(E, q); if (l.cost === Infinity && l.sound !== false) continue;
      if (l.shore) { const H = e.id >= this.S && this.landing(l); if (H && !out.some(x => x.to.id === H.id)) out.push({ to: { ...H, shore: true, sea: true }, far: dist(e, H) }); continue; }          // from a town to its landing places too: the ways to two of them ran side by side
      const G = l.gate, to = G ? (l.a === E) === G.over ? { ...G.p0, id: G.id + 'a' } : { ...G.p1, id: G.id + 'b' } : q; if (!out.some(x => x.to.id === to.id)) out.push({ to, far: dist(e, to) });
    }
    this.fans.set(e.id, out); return out;
  }
  /** Those of them that come before the one to o, and might run beside it: of two the shorter comes first, and before all that are not of the net. */
  before(e, o) { const all = this.fan(e), mine = all.find(q => q.to.id === o.id)?.far ?? Infinity; return all.filter(q => q.to.id !== o.id && (q.far < mine || q.far === mine && String(q.to.id) < String(o.id)) && (e.id >= this.S || onward(o, e, q.to) < -.18)); }          // at a place of the net only those that leave on the same side: most, and dear. From a town the first steps may go any way round its hill or water
  /** `line` from e to o; where it would run beside a road that comes before it, no farther off than `NEAR` metres, people walk on that one until the two part. */
  joined(line, e, o, other) {
    let best = null; const at = q => String(q.id)[0] === 's', some = []; for (let i = 1, go = 0; i < line.length && go < 260; i++) { const d = dist(line[i - 1], line[i]); for (let m = (Math.floor(go / 30) + 1) * 30; m <= go + d; m += 30) if (m > 60 && m < 260) some.push(part(line[i - 1], line[i], (m - go) / d)); go += d; }          // (a landing place lies on the shore itself)
    for (const { to } of this.before(e, o)) {
      const t = this.trail(e, to, e.id, to.id).p; if (!t || some.length && !some.some(x => { for (let i = 1; i < t.length; i++) if (beside(x, t[i - 1], t[i]) < 1.6 * NEAR) return true; return false; })) continue;          // nowhere near: most are, and the rest is dear
      const l = this.arm(e, to).p && other(to); if (!l) continue; const f = this.besides(line, l); if (f && (!best || f.far > best.far + 40)) best = f;
    } if (best && !(best.line = best.go(at(e), at(o)))) best = null;
    return best ? best.line.map(q => q[0]) : line;
  }
  /** The trail between two places, as worn (`arm`) and as it gives way at either end to those that come before it there, over its whole length: from the one whose name comes first. {l}, or l: null where there is no way. */
  whole(e, o) {
    if (String(e.id) > String(o.id)) [e, o] = [o, e]; const key = e.id + '>' + o.id; let S = this.stems.get(key); if (S) { if (this.seen) if (S.seen) for (const s of S.seen) this.seen.add(s); else this.seen.blind = true; return S; }
    const was = this.seen; this.seen = new Set(); let l = this.arm(e, o).arm || null;
    if (l && long(l) > 200) for (const [x, y] of [[e, o], [o, e]]) { l = this.joined(l, x, y, to => { const k = this.whole(x, to).l; return k && (String(x.id) > String(to.id) ? [...k].reverse() : k); }); l = [...l].reverse(); }
    S = { l, seen: this.seen.blind ? null : [...this.seen] }; if (was) { for (const s of this.seen) was.add(s); if (this.seen.blind) was.blind = true; } this.seen = was; this.stems.set(key, S); return S;
  }
  /** The way from e to o up to its middle. */
  stem(e, o) {
    const w = this.whole(e, o).l; if (!w) return [e, part(e, o, .5)].map(q => part(q, q, 0)); const l = String(e.id) > String(o.id) ? [...w].reverse() : w, m = long(l) / 2, out = [l[0]]; for (let i = 1, go = 0; i < l.length; i++) { const d = dist(l[i - 1], l[i]); if (go + d >= m) { out.push(part(l[i - 1], l[i], (m - go) / (d || 1))); break; } go += d; out.push(l[i]); } return out;
  }
  /** How near the shorter of the ways from c to a and to b comes to the other once it is half gone: next to nothing where one would go out to c and back again, or round a loop there. */
  hook(a, c, b) {
    const way = q => { const l = this.whole(c, q).l || [c, q]; return String(c.id) > String(q.id) ? [...l].reverse() : l; }, x = way(a), y = way(b), [k, l] = long(x) < long(y) ? [x, y] : [y, x], m = long(k); let d = 1e9, go = 0, to = 0;
    for (let i = 1; i < k.length; i++) { const s = dist(k[i - 1], k[i]); for (; to <= go + s; to += 10) if (to >= m / 2) { const e = part(k[i - 1], k[i], (to - go) / (s || 1)); for (let j = 1; j < l.length; j++) d = Math.min(d, beside(e, l[j - 1], l[j])); } go += s; } return d;
  }
  /** How far does l run beside k, both from the same place? And l as it is when it goes with k so far and then to its own end. null: they part soon, or were one already. */
  besides(l, k) {
    const at = q => { const s = [0]; for (let i = 1; i < q.length; i++) s.push(s[i - 1] + dist(q[i - 1], q[i])); return s; }, sl = at(l), sk = at(k), end = Math.min(sl[sl.length - 1] - 60, sk[sk.length - 1]), on = (q, s, m) => { let i = 1; while (i < q.length - 1 && s[i] < m) i++; return part(q[i - 1], q[i], clamp((m - s[i - 1]) / (s[i] - s[i - 1] || 1), 0, 1)); };
    let j = 1, far = 0, gone = 0, apart = 0; for (let m = 15; m <= end; m += 15) {
      const p = on(l, sl, m); let d = 1e9, g = 0; for (let i = Math.max(1, j - 1); i < k.length && sk[i - 1] < m * 1.5 + 90; i++) { const a = k[i - 1], b = k[i], L = sk[i] - sk[i - 1] || 1, u = clamp(((p.x - a.x) * (b.x - a.x) + (p.y - a.y) * (b.y - a.y) + (p.z - a.z) * (b.z - a.z)) * R_M * R_M / (L * L), 0, 1), e = dist(p, part(a, b, u)); if (e < d) { d = e; g = sk[i - 1] + u * L; } }
      apart = Math.max(apart, d); if (d > NEAR * 3 || m - far > 260) break; if (d > NEAR) continue; far = m; gone = Math.max(gone, g); while (j < k.length - 1 && sk[j] < gone) j++;
    }
    if (far < 100 || apart < 1.5) return null; return { far, go: (first, last) => {          // null: it would stand in water where it turns off. first, last: l begins, or ends, on the shore
      const from = Math.max(20, gone - 40), to = Math.min(sl[sl.length - 1] - 20, far + 70), out = [], put = e => { if (!out.length || dist(e, out[out.length - 1]) > .5) out.push(e); };
    for (let i = 0; i < k.length && sk[i] < from; i++) put(k[i]); const x = out.length; put(on(k, sk, from)); put(on(l, sl, to)); const y = out.length; for (let i = 0; i < l.length; i++) if (sl[i] > to + .5) put(l[i]);
    // the place where it turns off, drawn round: some 80 m before and after
    let a = x, b = y - 1, s = 0; while (a > 0 && s < 80) { s += dist(out[a], out[a - 1]); a--; } s = 0; while (b < out.length - 1 && s < 80) { s += dist(out[b], out[b + 1]); b++; }
    const q = this.supple(out.slice(a, b + 1).map(e => [e, LAND]), 5); return this.drier(q.slice(+(first && !a), q.length - (last && b === out.length - 1)), 1) && [...out.slice(0, a).map(e => [e, LAND]), ...q, ...out.slice(b + 1).map(e => [e, LAND])]; } };
  }
  /** Half of the way between two control points: from its middle to c. */
  half(p, c) {
    const wet = p.sea && c.sea, far = dist(p, c), gate = p.gate || c.gate; if (wet || gate) { const n = wet ? clamp(Math.ceil(far / 2 / 300), 1, 40) : 2; return { p: Array.from({ length: n + 1 }, (_, i) => part(p, c, .5 + i / n / 2)), gate, sea: wet }; }
    return { p: this.stem(c, p).reverse(), sea: false };
  }
  /** Two stems of one place as one line. All the stems of a place are one tree (`joined`), and this is the way through it: from one to the other at the fork where they part, with a corner drawn round so closely that whoever
   *  turns off there leaves the same spot as all others (`APART` metres between them at most). Each pair of them drawn round on its own, over hundreds of metres, lay some ten to thirty metres from the next: two roads side by side, that
   *  crossed here and there and had long thin eyes between them. keep: metres that stay at the far ends. null: one would turn right round there, or stands in water. */
  forked(a, b, keep) {
    const A = [...a].reverse(), run = l => { const s = [0]; for (let i = 1; i < l.length; i++) s.push(s[i - 1] + dist(l[i - 1], l[i])); return s; }, sa = run(A), sb = run(b), la = sa[sa.length - 1], lb = sb[sb.length - 1], on = (l, s, m) => { let i = 1; while (i < l.length - 1 && s[i] < m) i++; return part(l[i - 1], l[i], clamp((m - s[i - 1]) / (s[i] - s[i - 1] || 1), 0, 1)); };
    let f = 0; while (f + 5 < Math.min(la, lb) && dist(on(A, sa, f + 5), on(b, sb, f + 5)) < 1.5) f += 5;
    // two that cross once more further out part there, and only there: else the road would run round a loop to come back to itself
    let fa = f, fb = f; for (let m = f + 20; m < Math.min(la, f + 600); m += 5) { const p = on(A, sa, m); for (let i = 1; i < b.length && sb[i - 1] < f + 600; i++) { if (sb[i] < f + 20) continue; const d = beside(p, b[i - 1], b[i]); if (d < 3) { const g = Math.min(sb[i], sb[i - 1] + Math.sqrt(Math.max(0, dist(p, b[i - 1]) ** 2 - d * d))); if (m - fa + g - fb > 0) { fa = m; fb = g; } } } }
    const ra = la - fa - keep[0], rb = lb - fb - keep[1]; if (ra < 12 || rb < 12) return null; const c = on(b, sb, fb), turn = onward(on(A, sa, fa + Math.min(30, ra)), c, on(b, sb, fb + Math.min(30, rb))); if (turn < (fa > f ? -.85 : -.5)) return null; const half = Math.sqrt(Math.max(0, (1 - turn) / 2)), want = clamp(2 * APART / (half + .01), 26, 130), tail = (l, s, m) => [on(l, s, m), ...l.filter((_, i) => s[i] > m + .5)];
    for (const k of [1, .6, .35]) {
      const x = fa + Math.min(want * k, ra), y = fb + Math.min(want * k, rb), p = on(A, sa, x), q = on(b, sb, y), ta = on(A, sa, x - 4), tb = on(b, sb, y - 4), g = (x - fa) * .62 / (dist(p, ta) || 1), h = (y - fb) * .62 / (dist(q, tb) || 1), n = Math.max(4, Math.ceil((x + y - fa - fb) / 7)), l = [];
      const P = { x: p.x + (ta.x - p.x) * g, y: p.y + (ta.y - p.y) * g, z: p.z + (ta.z - p.z) * g }, Q = { x: q.x + (tb.x - q.x) * h, y: q.y + (tb.y - q.y) * h, z: q.z + (tb.z - q.z) * h };
      for (let i = 0; i <= n; i++) { const t = i / n, u = 1 - t, w0 = u * u * u, w1 = 3 * u * u * t, w2 = 3 * u * t * t, w3 = t * t * t; l.push(unit(p.x * w0 + P.x * w1 + Q.x * w2 + q.x * w3, p.y * w0 + P.y * w1 + Q.y * w2 + q.y * w3, p.z * w0 + P.z * w1 + Q.z * w2 + q.z * w3)); }
      const whole = [...tail(A, sa, x).slice(1).reverse(), ...l, ...tail(b, sb, y).slice(1)].map(e => [e, LAND]); if (this.drier(whole, 1)) return whole;
    }
    return null;
  }
  /** Two arms that meet become one line, which need not go to the very place where they meet: no spur, no hairpin there. Only the last `BEND` metres of each are changed, less towards a bridge (keep: metres that stay as they
   *  are at either end), so that all who come along one arm walk in the same ruts until they part. */
  cornered(a, b, keep, bend = BEND) {
    const { land } = this, fine = l => l.flatMap((e, i) => { if (!i) return [e]; const m = Math.ceil(dist(l[i - 1], e) / 30); return Array.from({ length: m }, (_, k) => k < m - 1 ? part(l[i - 1], e, (k + 1) / m) : e); }); a = fine(a); b = fine(b); const l = [...a, ...b.slice(1)], c = a.length - 1, n = l.length, at = [0], hs = l.map(e => { this.see(e); return land.height(e.x, e.y, e.z, 30); }), price = [0]; for (let i = 1; i < n; i++) { const d = dist(l[i - 1], l[i]); at.push(at[i - 1] + d); price.push(price[i - 1] + d * (1 + steep((hs[i] - hs[i - 1]) / Math.max(d, 4)))); }
    const turn = (i, x, y, z) => i > 0 && i < n - 1 ? 1 - onward(x, y, z) : 0, sharp = t => 60 * t + 200 * t * t + (t > .5 ? 3000 * (t - .5) : 0); const far = onward(l[Math.max(0, c - 4)], l[c], l[Math.min(n - 1, c + 4)]) < .2 ? 420 : 100; let best = 1e9, I = c, J = c;       // far: how much of both may be left out; more only where one would come back the way one went, for two roads that part here are one road up to the corner
    const end = at[n - 1]; for (let i = c; i >= Math.min(c, 1) && at[c] - at[i] < far && at[i] >= keep[0]; i--) for (let j = c; j <= Math.max(c, n - 2) && at[j] - at[c] < far && end - at[j] >= keep[1]; j++) {
      const p = l[i], q = l[j], d = i === j ? 0 : dist(p, q); if (i !== j && d < 4) continue; let w = price[i] + price[n - 1] - price[j] + (i === j ? sharp(turn(i, l[i - 1], p, l[i + 1])) : sharp(turn(i, l[i - 1], p, q)) + sharp(turn(j, p, q, l[j + 1]))) + d; if (w >= best) continue;
      if (j > i + 1) { const m = Math.max(1, Math.round(d / 30)); let h0 = hs[i]; for (let k = 1; k <= m; k++) { const e = k < m && part(p, q, k / m), h = e ? land.height(e.x, e.y, e.z, 30) : hs[j]; w += d / m * steep((h - h0) / (d / m)); h0 = h; } } else w += price[j] - price[i] - (at[j] - at[i]); if (w < best && (j <= i + 1 || this.dry(p, q))) { best = w; I = i; J = j; }
    }
    const out = l.slice(0, I + 1); if (J > I + 1) { const m = Math.max(1, Math.round(dist(l[I], l[J]) / 45)); for (let k = 1; k < m; k++) out.push(part(l[I], l[J], k / m)); } if (J > I) out.push(l[J]); const J1 = out.length - 1; out.push(...l.slice(J + 1));
    // from where to where it is bent, in points of `out`
    let x = I, y = J1; while (x > 0 && at[I] - at[x] < bend && at[x - 1] >= keep[0]) x--; while (y < out.length - 1 && at[J + y - J1] - at[J] < bend && end - at[J + y - J1 + 1] >= keep[1]) y++;
    return [...out.slice(0, x).map(e => [e, LAND]), ...this.supple(out.slice(x, y + 1).map(e => [e, LAND]), 5), ...out.slice(y + 1).map(e => [e, LAND])];
  }
  /** No cart turns on the spot: where the line turns by more than 25 degrees within 16 m, that corner is drawn round over some 40 m to each side, if it stays at least .6 of `off` metres from water. */
  soften(pts, off, shore = null) {
    const dry = ([e, k]) => k === LAND || e === shore;          // shore: where the sea line lands; up to there it is road
    for (let round = 0; round < 5; round++) {
      const n = pts.length, s = [0]; for (let i = 1; i < n; i++) s.push(s[i - 1] + dist(pts[i - 1][0], pts[i][0])); const at = (m, i) => { while (i > 0 && s[i] > m) i--; while (i < n - 2 && s[i + 1] < m) i++; return part(pts[i][0], pts[i + 1][0], clamp((m - s[i]) / (s[i + 1] - s[i] || 1), 0, 1)); };
      const sharp = []; for (let i = 1; i < n - 1; i++) if (pts[i][1] === LAND && s[i] > 8 && s[i] < s[n - 1] - 8 && dry(pts[i - 1]) && dry(pts[i + 1]) && onward(at(s[i] - 8, i), pts[i][0], at(s[i] + 8, i)) < .906) sharp.push(s[i]); if (!sharp.length) return pts;
      const near = m => sharp.some(e => Math.abs(e - m) < 44), out = [pts[0]]; for (let i = 1; i < n; i++) { const m = dry(pts[i]) && dry(pts[i - 1]) && (near(s[i]) || near(s[i - 1])) ? Math.ceil((s[i] - s[i - 1]) / 6) : 1; for (let k = 1; k < m; k++) out.push([part(pts[i - 1][0], pts[i][0], k / m), LAND]); out.push(pts[i]); }
      const N = out.length, t = [0]; for (let i = 1; i < N; i++) t.push(t[i - 1] + dist(out[i - 1][0], out[i][0])); const free = out.map(([, k], i) => i > 0 && i < N - 1 && k === LAND && dry(out[i - 1]) && dry(out[i + 1]) && near(t[i]));
      for (let turn = 0; turn < 60; turn++) { const was = out.map(e => e[0]); for (let i = 1; i < N - 1; i++) if (free[i]) { const a = was[i - 1], b = was[i], c = was[i + 1], q = unit(a.x + 2 * b.x + c.x, a.y + 2 * b.y + c.y, a.z + 2 * b.z + c.z); this.land.water(q.x, q.y, q.z, wat); if (!wat.kind && wat.bank >= off * .6) out[i] = [q, LAND]; } }
      pts = out;
    }
    return pts;
  }
  /** Where the line still turns by more than 32 degrees over 40 m it is pulled once more, some 170 m to either side, as far as the ends of the piece (keep: metres that stay) let it. */
  eased(pts, keep, off) {
    for (let again = 0; again < 3; again++) {
      const n = pts.length, s = [0]; for (let i = 1; i < n; i++) s.push(s[i - 1] + dist(pts[i - 1][0], pts[i][0])); const end = s[n - 1], at = m => { let i = 1; while (i < n - 1 && s[i] < m) i++; return part(pts[i - 1][0], pts[i][0], clamp((m - s[i - 1]) / (s[i] - s[i - 1] || 1), 0, 1)); };
      let o = .848, m = 0; for (let k = 40; k <= end - 40; k += 10) { const e = onward(at(k - 40), at(k), at(k + 40)); if (e < o) { o = e; m = k; } } if (!m) return pts;
      let a = 0, b = n - 1; while (a < n && (s[a] < keep[0] || s[a] < m - 170)) a++; while (b > 0 && (end - s[b] < keep[1] || s[b] > m + 170)) b--; for (let i = a; i <= b; i++) if (pts[i][1] !== LAND) return pts; if (b - a < 2) return pts;
      const l = [...pts.slice(0, a), ...this.supple(pts.slice(a, b + 1), off), ...pts.slice(b + 1)]; if (!this.drier(l, 1)) return pts; pts = l;
    }
    return pts;
  }
  /** A corner that is sharp still, for round the inside of it lies water, as round a spring: there the road swings out, and turns in a wide bow. */
  swing(pts, off) {
    const tried = new Set();
    for (let again = 0; again < 4; again++) {
      const n = pts.length, s = [0]; for (let i = 1; i < n; i++) s.push(s[i - 1] + dist(pts[i - 1][0], pts[i][0])); const look = (q, t, m) => { let i = 1; while (i < q.length - 1 && t[i] < m) i++; return part(q[i - 1], q[i], clamp((m - t[i - 1]) / (t[i] - t[i - 1] || 1), 0, 1)); }, L = pts.map(e => e[0]);
      const worst = (q, t, from, to) => { let w = 1, at = 0; for (let m = from; m <= to; m += 4) { const o = onward(look(q, t, m - 8), look(q, t, m), look(q, t, m + 8)); if (o < w) { w = o; at = m; } } return [w, at]; };
      let c = null; for (let i = 1; i < n - 1; i++) if (pts[i][1] === LAND && pts[i - 1][1] === LAND && pts[i + 1][1] === LAND && s[i] > 20 && s[n - 1] - s[i] > 20) { const o = onward(look(L, s, s[i] - 8), L[i], look(L, s, s[i] + 8)); if (o < .88 && (!c || o < c.o) && !tried.has(L[i].x)) c = { o, m: s[i], i }; } if (!c) return pts; tried.add(L[c.i].x);
      const W = Math.min(90, c.m - 8, s[n - 1] - c.m - 8); let a = c.i, b = c.i; while (a > 0 && c.m - s[a] < W && pts[a - 1][1] === LAND) a--; while (b < n - 1 && s[b] - c.m < W && pts[b + 1][1] === LAND) b++; const w = Math.min(W, c.m - s[a], s[b] - c.m), N = Math.max(4, Math.round(w / 6)); if (w < 18) continue;
      const p = look(L, s, c.m - Math.min(w, 24)), q = look(L, s, c.m + Math.min(w, 24)), x = L[c.i], ox = x.x - (p.x + q.x) / 2, oy = x.y - (p.y + q.y) / 2, oz = x.z - (p.z + q.z) / 2, ol = METRE / (Math.sqrt(ox * ox + oy * oy + oz * oz) || 1), hill = l => { let g = 0; for (let i = 2; i < l.length; i++) g = Math.max(g, Math.abs(this.land.height(l[i].x, l[i].y, l[i].z, 30) - this.land.height(l[i - 2].x, l[i - 2].y, l[i - 2].z, 30)) / (dist(l[i], l[i - 2]) || 1)); return g; };
      const plain = Array.from({ length: 2 * N + 1 }, (_, i) => look(L, s, c.m + (i / N - 1) * w)), most = Math.max(.2, hill(plain) + .04); let best = null;
      for (const P of [8, 16, 26, 38]) {
        let l = plain.map((e, i) => { const u = exact.cos((i / N - 1) * Math.PI / 2) ** 2 * P * ol; return unit(e.x + ox * u, e.y + oy * u, e.z + oz * u); });
        for (let turn = 0; turn < 24; turn++) l = l.map((e, i) => { if (!i || i === 2 * N) return e; const y = l[i - 1], z = l[i + 1], g = unit(y.x + 2 * e.x + z.x, y.y + 2 * e.y + z.y, y.z + 2 * e.z + z.z); this.land.water(g.x, g.y, g.z, wat); return wat.kind || wat.bank < off ? e : g; });
        const whole = [...L.slice(0, a), ...l, ...L.slice(b + 1)], t = [0]; for (let i = 1; i < whole.length; i++) t.push(t[i - 1] + dist(whole[i - 1], whole[i])); const from = t[a], to = t[a + 2 * N], [o] = worst(whole, t, Math.max(8, from - 4), Math.min(t[t.length - 1] - 8, to + 4));
        if (o > (best?.o ?? c.o + .02) && this.drier(l.map(e => [e, LAND]), 1) && hill(l) <= most) best = { o, l }; if (best?.o > .93) break;
      }
      if (best) { for (const e of best.l) this.see(e); pts = [...pts.slice(0, a), ...best.l.map(e => [e, LAND]), ...pts.slice(b + 1)]; }
    }
    return pts;
  }
  /** The line as wheels have worn it: stretches of land between fixed ends pulled into long easy bends, first over 40 m at a time and then over 14, giving way sideways where the ground is steep, and never nearer to water than `off`
   *  (or than it was). pts: [place, kind]; the first and the last two points of a stretch stay, for the pieces before and after. */
  supple(pts, off) {
    const { land } = this, out = [];
    for (let i = 0; i < pts.length; ) {
      if (pts[i][1] !== LAND) { out.push(pts[i++]); continue; } let j = i; while (j + 1 < pts.length && pts[j + 1][1] === LAND) j++; let l = pts.slice(i, j + 1).map(e => e[0]); i = j + 1;
      for (const g of [40, 14]) {
        const s = [0]; for (let k = 1; k < l.length; k++) s.push(s[k - 1] + dist(l[k - 1], l[k])); const len = s[s.length - 1], n = Math.round(len / g); if (n < 5) continue; const d = len / n, q = []; for (let k = 0, a = 0; k <= n; k++) { const m = k * d; while (a < l.length - 2 && s[a + 1] < m) a++; q.push(k === n ? l[l.length - 1] : part(l[a], l[a + 1], clamp((m - s[a]) / (s[a + 1] - s[a] || 1), 0, 1))); }
        const H = q.map(e => { this.see(e); return land.height(e.x, e.y, e.z, 30); }), far = (a, b, c) => { const x = a.x + c.x - 2 * b.x, y = a.y + c.y - 2 * b.y, z = a.z + c.z - 2 * b.z, t = Math.sqrt(x * x + y * y + z * z) * R_M / d; return t * t * STIFF * d; }, fits = e => { land.water(e.x, e.y, e.z, wat); return !wat.kind && wat.bank >= off + d * .35; };
        const price = (k, e, h) => { let c = far(q[k - 1], e, q[k + 1]) + d * (steep((h - H[k - 1]) / d) + steep((H[k + 1] - h) / d)); if (k > 1) c += far(q[k - 2], q[k - 1], e); if (k < n - 1) c += far(e, q[k + 1], q[k + 2]); return c; };
        for (let turn = 0; turn < (g > 20 ? 20 : 14); turn++) { let moved = 0;
          for (let w = 2; w < n - 1; w++) { const k = turn & 1 ? n - w : w, a = q[k - 1], b = q[k], c = q[k + 1], m = mid(a, c), nx = b.y * (c.z - a.z) - b.z * (c.y - a.y), ny = b.z * (c.x - a.x) - b.x * (c.z - a.z), nz = b.x * (c.y - a.y) - b.y * (c.x - a.x), nl = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1); let best = price(k, b, H[k]) * .995, pick = null, ph = 0;
            const ask = e => { const bound = price(k, e, H[k]); if (bound > best && bound > 1e5) return; const h = land.height(e.x, e.y, e.z, 30), v = price(k, e, h); if (v < best && fits(e)) { best = v; pick = e; ph = h; } }; ask(m); if (Math.abs(H[k] - H[k - 1]) + Math.abs(H[k + 1] - H[k]) > d * .15 || turn < 4) { const go = d * (turn % 3 ? .5 : .2) * METRE * nl; for (const t of [-go, go]) ask(unit(b.x + nx * t, b.y + ny * t, b.z + nz * t)); }
            if (pick) { q[k] = pick; H[k] = ph; this.see(pick); moved++; } } if (!moved) break; }
        l = q;
      }
      for (const e of l) out.push([e, LAND]);
    }
    return out;
  }
  make(key, p, c, q) {
    const { land } = this, G = c.gate, A = p && this.half(p, c), B = q && this.half(q, c); let pts = [];
    if (G) { const a = A.p[0], b = B.p[0], s = dist(a, c) * METRE, f = ((b.x - a.x) * G.n[0] + (b.y - a.y) * G.n[1] + (b.z - a.z) * G.n[2]) < 0 ? -1 : 1, wide = across(G), e = wide * METRE, go = t => unit(c.x + G.n[0] * t * f, c.y + G.n[1] * t * f, c.z + G.n[2] * t * f), n = Math.max(2, Math.ceil((s - e) * R_M / 8)), m = Math.max(2, Math.ceil(wide / 5)); for (let i = 0; i < n; i++) pts.push([go(-s + (s - e) * i / n), LAND]); for (let i = -m; i <= m; i++) pts.push([go(e * i / m), DECK]); for (let i = 1; i <= n; i++) pts.push([go(e + (s - e) * i / n), LAND]); }
    else if (!A || !B) { const l = A || B; for (const e of A ? l.p : [...l.p].reverse()) pts.push([e, l.sea ? SEA : LAND]); }
    else if (c.shore) { A.p.forEach(e => pts.push([e, A.sea ? SEA : LAND])); pts[pts.length - 1][1] = SEA; [...B.p].reverse().slice(1).forEach(e => pts.push([e, B.sea ? SEA : LAND])); }
    else if (!A.sea) { const keep = H => { const l = long(H.p); return H.gate ? Math.min(8, l * .3) : Math.min(60, l * .3); }, b = [...B.p].reverse(); pts = this.forked(A.p, b, [keep(A), keep(B)]) || this.eased(this.cornered(A.p, b, [keep(A), keep(B)], A.gate || B.gate ? 240 : BEND), [keep(A), keep(B)], 5); if (!this.drier(pts, 1)) pts = [...A.p, ...b.slice(1)].map(e => [e, LAND]); }
    else {
      // at sea a round corner, as wide as there is room for
      const a = A.p, b = [...B.p].reverse(), la = dist(a[0], c), lb = dist(b[b.length - 1], c);
      for (const r of [1, .4, .1]) {
        const R = Math.min(la, lb) * r, take = l => { let k = l.length - 1, go = 0; while (k > 0 && go + dist(l[k], l[k - 1]) < R * .999) { go += dist(l[k], l[k - 1]); k--; } const d = k ? dist(l[k], l[k - 1]) : 1; return [l.slice(0, k), k ? part(l[k], l[k - 1], clamp((R - go) / d, 0, 1)) : l[0]]; }, [x, s] = take(a), [y, e] = take(B.p), n = Math.max(6, Math.ceil(R / 200)), arc = []; for (let i = 0; i <= n; i++) { const t = i / n, u = (1 - t) * (1 - t), w = 2 * t * (1 - t), z = t * t; arc.push(unit(s.x * u + c.x * w + e.x * z, s.y * u + c.y * w + e.y * z, s.z * u + c.z * w + e.z * z)); }
        let ok = true; for (let i = 1; i < arc.length && ok; i++) ok = this.open(arc[i - 1], arc[i]);
        if (ok || r === .1) { const all = [...x, ...arc, ...y.reverse()].filter((e, i, l) => !i || dist(e, l[i - 1]) > .4); pts = all.map(e => [e, SEA]); break; }
      }
    }
    const drier = l => this.drier(l, c.shore ? .02 : 1);
    // what is still a sharp corner on land is cut off, and the corners of that again
    for (let turn = 0; turn < 4; turn++) for (let i = pts.length - 2; i > 0; i--) { const [x, k] = pts[i], [a, ka] = pts[i - 1], [b, kb] = pts[i + 1]; if (k !== LAND || ka !== LAND || kb !== LAND || onward(a, x, b) > .88) continue; const y = part(x, a, Math.min(.35, 24 / dist(a, x))), z = part(x, b, Math.min(.35, 24 / dist(b, x))); if (this.dry(y, z, c.shore ? .02 : .6, 2)) pts.splice(i, 1, [y, LAND], [z, LAND]); }
    { const l = this.soften(pts, c.shore ? 1 : 5, c.shore ? A.p[A.p.length - 1] : null); if (l !== pts && drier(l)) pts = l; if (!c.shore) pts = this.swing(pts, 5); }
    return this.grounded(key, pts, G, c.shore);
  }
  /** A road lies on the ground: a point wherever the ground bends. */
  grounded(key, pts, G, shore) {
    const { land } = this;
    const rise = e => { this.see(e); return land.height(e.x, e.y, e.z); }, out = []; const put = (a, ha, b, hb, d, deep) => { if (d < 5 || deep > 7) return; const m = mid(a, b), h = rise(m), q1 = part(a, b, .25), q3 = part(a, b, .75); if (d > 30 || Math.abs(h - (ha + hb) / 2) > .1 || Math.abs(rise(q1) - (ha * .75 + hb * .25)) > .12 || Math.abs(rise(q3) - (ha * .25 + hb * .75)) > .12) { put(a, ha, m, h, d / 2, deep + 1); out.push([m, LAND, h]); put(m, h, b, hb, d / 2, deep + 1); } };
    pts.forEach(([x, k], i) => { const h = k === SEA ? 0 : k === DECK ? G.deck : rise(x); if (i && k === LAND && dist(x, out[out.length - 1][0]) < .3 && i < pts.length - 1 && out[out.length - 1][1] === LAND) return; if (i === pts.length - 1 && k === LAND && out.length > 2 && out[out.length - 1][1] === LAND && dist(x, out[out.length - 1][0]) < .3) out.pop(); if (i && k !== DECK && pts[i - 1][1] !== DECK && (k === LAND && pts[i - 1][1] === LAND || shore && k !== pts[i - 1][1])) { const [a, , ha] = out[out.length - 1]; put(a, ha, x, h, dist(a, x), 0); } out.push([x, k, h]); });
    const n = out.length, P = { key, n, len: 0, dir: new Float64Array(n * 3), up: new Float32Array(n), s: new Float64Array(n), kind: new Uint8Array(n), gate: G || null, seen: null };
    out.forEach(([x, k, h], i) => { P.dir[i * 3] = x.x; P.dir[i * 3 + 1] = x.y; P.dir[i * 3 + 2] = x.z; P.kind[i] = k; if (i) P.len += dist(x, out[i - 1][0]); P.s[i] = P.len; P.up[i] = h; });
    P.mid = middle(P);
    if (G) for (let i = 0; i < n; i++) if (P.kind[i] === LAND) { const off = Math.abs(P.s[i] - P.mid) - across(G); if (G.kind === 'bridge') P.up[i] = Math.max(P.up[i], G.deck - off * .10); else P.up[i] += (G.deck - P.up[i]) * clamp(1 - off / 3, 0, 1); }
    let sum = 0; for (let i = 0; i < n; i++) sum = Math.imul(sum ^ Math.round(P.dir[i * 3] * 3e7) ^ Math.round(P.dir[i * 3 + 1] * 3e7) << 1 ^ Math.round(P.dir[i * 3 + 2] * 3e7) << 2 ^ Math.round(P.up[i] * 50) << 3, 0x9e3779b1) ^ sum >>> 15; P.key = key + '#' + (sum >>> 0).toString(36); return P;                 // another line or height, another name
  }
}
const BY = 900, HARBOUR = 350, BEND = 120, NEAR = 60, STIFF = 10, APART = 7;                                    // what a bend costs against a slope: metres of level road for a turn of one, a metre
const STEPS = [], START = []; for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) { const a = Math.abs(i), b = Math.abs(j); if (a + b && (Math.max(a, b) === 1 || a + b === 3 && a * b || a + b === 4 && a !== b && a * b)) STEPS.push([i, j]); if (a < 3 && b < 3) START.push([i, j]); }

/** Where one is after s metres of a way: fills out.dir, out.ahead (unit vectors), out.up (metres), out.kind. One turns by and by, not at the corners. */
export function wayAt(w, s, out) {
  s = clamp(s, 0, w.length); let a = 0, b = w.n - 1; while (b - a > 1) { const m = a + b >> 1; if (w.s[m] <= s) a = m; else b = m; } const l0 = w.s[b] - w.s[a] || 1, t = (s - w.s[a]) / l0, D = w.dir, d = out.dir, h = out.ahead; let l = 0, k = 0;
  const p = Math.max(0, a - 1), q = Math.min(w.n - 1, b + 1), u = t < .5 ? .5 - t : 0, y = t > .5 ? t - .5 : 0, lp = w.s[a] - w.s[p] || 1, lq = w.s[q] - w.s[b] || 1;
  for (let e = 0; e < 3; e++) { const x = D[a * 3 + e], z = D[b * 3 + e], go = (z - x) / l0; d[e] = x + (z - x) * t; l += d[e] * d[e]; h[e] = go * (1 - u - y) + (p < a ? (x - D[p * 3 + e]) / lp : go) * u + (q > b ? (D[q * 3 + e] - z) / lq : go) * y; k += h[e] * h[e]; } l = 1 / Math.sqrt(l); k = 1 / (Math.sqrt(k) || 1); for (let e = 0; e < 3; e++) { d[e] *= l; h[e] *= k; }
  out.up = w.up[a] + (w.up[b] - w.up[a]) * t; out.kind = w.kind[a] && w.kind[b] ? w.kind[a] : 0; return out;
}
