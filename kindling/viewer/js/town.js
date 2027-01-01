// A town's plan, laid on the real land at true size: which streets, houses, works, yards and fields there can be, and from
// how many people or machines on each is there. It is worked out once from the land, the roads that can reach the place and the
// town's uid; never from the camera, the hour, or how large the town is. Every thing has a category and an index and is
// there while the count of its category exceeds the index, so a town grows outwards from its hearth by raising numbers.
//
// Runs in the land's worker (`source.town`). No three.js, no drawing. docs/CONTRACTS.md, "Town plans", says how to use it.
// Metres round the seat: x east, z south; yaw about y, 0 looks to +z; `up`: metres above the sea, as Land.height gives it.
import * as exact from './exact.js';
import { hash, noise, smooth } from './land/noise.js';
import { newWater } from './land/land.js';
import { grove } from './land/wood.js';
import { docks, berth } from './machine/site.js';

export const CAT = { home: 0, store: 1, water: 2, wind: 3, fire: 4, crew: 5, field: 6, pit: 7 };
export const MAX = { home: 260, store: 20, water: 8, wind: 7, fire: 8, crew: 6, field: 260, pit: 3 };
export const KIND = ['hut', 'gable', 'hip', 'store', 'hall', 'shed', 'mill', 'windmill', 'furnace', 'headframe', 'well', 'stall', 'stack', 'pile', 'boat', 'bridge', 'weir', 'jetty', 'heap', 'bush'];
export const PAINT = { street: 0, yard: 1, field: 2, pit: 3, green: 4 };
/** What a thing covers on the ground at size 1: least x, least z, most x, most z, before it is turned. The shapes of props.js keep within. */
export const FOOT = { hut: [-3.5, -3.5, 3.5, 3.5], gable: [-5.4, -4.8, 3.6, 4.8], hip: [-4.6, -5.5, 7.2, 5.5], store: [-3.8, -4.5, 3.8, 5.8], hall: [-6.5, -9.7, 11.2, 9.7], shed: [-4, -3.2, 5.9, 3.2], mill: [-7.1, -4.6, 3.8, 4.6], windmill: [-3.4, -3.2, 3.4, 3.5], furnace: [-5.2, -3.3, 5.7, 4], headframe: [-2.6, -3, 7.7, 3], well: [-1.4, -1.1, 1.4, 1.1], stall: [-1.8, -1.2, 1.8, 1.5], stack: [-1.7, -1.7, 1.7, 1.7], pile: [-1.4, -.8, 1.4, .8], heap: [-4.4, -4.4, 4.4, 4.4], bush: [-1.1, -1.1, 1.1, 1.1] };
const WIDTH = { road: 5.2, lane: 3.6, path: 1.6 }, YARD = 8, R_M = 300000, Q = 10, HALF = 66, SIDE = HALF * 2 + 1, EDGE = 640;       // Q: metres between the points of the survey
const { abs, min, max, floor, round, sqrt, PI } = Math, { sin, cos, atan2 } = exact, hypot = (a, b, c = 0) => sqrt(a * a + b * b + c * c), turnTo = a => a - 2 * PI * round(a / (2 * PI));

/** How many homes stand for `pop` people: about one for every five or six in a village, fewer drawn in a city. */
export const homes = pop => { const h = pop / 5.5; return pop <= 0 ? 0 : min(MAX.home, max(1, h / sqrt(1 + exact.pow(h / 330, 1.3)))); };

// ---- places --------------------------------------------------------------------------------------------------------------
/** The axes of the frame at a place: east and south, and something steady at the very poles. */
export function axes(d) { let x = -d[1], y = d[0], l = hypot(x, y); if (l < 1e-6) { x = 1; y = 0; l = 1; } x /= l; y /= l; const e = x * d[0] + y * d[1], X = [x - e * d[0], y - e * d[1], -e * d[2]], m = hypot(...X); X[0] /= m; X[1] /= m; X[2] /= m; return { X, Z: [X[1] * d[2] - X[2] * d[1], X[2] * d[0] - X[0] * d[2], X[0] * d[1] - X[1] * d[0]] }; }
/** Unit vector of a spot x, z of a plan. */
export function at(plan, x, z, out = [0, 0, 0]) { const { dir: d, X, Z } = plan; x /= R_M; z /= R_M; const a = d[0] + X[0] * x + Z[0] * z, b = d[1] + X[1] * x + Z[1] * z, c = d[2] + X[2] * x + Z[2] * z, l = 1 / sqrt(a * a + b * b + c * c); out[0] = a * l; out[1] = b * l; out[2] = c * l; return out; }
/** The other way round: [x, z] of a unit vector near the town. */
export function foot(plan, d, out = [0, 0]) { const { dir: o, X, Z } = plan, k = R_M / (d[0] * o[0] + d[1] * o[1] + d[2] * o[2]); out[0] = (d[0] * X[0] + d[1] * X[1] + d[2] * X[2]) * k; out[1] = (d[0] * Z[0] + d[1] * Z[1] + d[2] * Z[2]) * k; return out; }

/** Turned rectangles on the ground, to ask quickly what is in the way. A box: x z of its middle, c s of its yaw, half sizes u (local x) and v (local z). */
export const box = (x, z, yaw, u, v, o = {}) => ({ x, z, c: cos(yaw), s: sin(yaw), u, v, ...o });
const boxOf = (kind, x, z, yaw, size, o) => { const f = FOOT[kind], c = cos(yaw), s = sin(yaw), a = (f[0] + f[2]) / 2 * size, b = (f[1] + f[3]) / 2 * size; return { x: x + c * a + s * b, z: z - s * a + c * b, c, s, u: (f[2] - f[0]) / 2 * size, v: (f[3] - f[1]) / 2 * size, ...o }; };
const along = (ax, az, bx, bz, half, o) => { const l = hypot(bx - ax, bz - az) || 1e-6; return { x: (ax + bx) / 2, z: (az + bz) / 2, c: (bx - ax) / l, s: -(bz - az) / l, u: l / 2, v: half, ...o }; };
export function meets(a, b, gap = 0) {
  const x = b.x - a.x, z = b.z - a.z, k = abs(a.c * b.c + a.s * b.s), m = abs(a.c * b.s - a.s * b.c);          // k, m: how the axes of one lie to those of the other
  return abs(a.c * x - a.s * z) < a.u + b.u * k + b.v * m + gap && abs(a.s * x + a.c * z) < a.v + b.u * m + b.v * k + gap && abs(b.c * x - b.s * z) < b.u + a.u * k + a.v * m + gap && abs(b.s * x + b.c * z) < b.v + a.u * m + a.v * k + gap;
}
class Boxes {
  constructor() { this.map = new Map(); this.tick = 0; }
  each(b, gap, f) { const c = abs(b.c), s = abs(b.s), w = b.u * c + b.v * s + gap, h = b.u * s + b.v * c + gap; for (let i = floor((b.x - w) / 16); i <= (b.x + w) / 16; i++) for (let j = floor((b.z - h) / 16); j <= (b.z + h) / 16; j++) if (f((i + 512) * 1024 + j + 512)) return true; return false; }
  add(b) { this.each(b, 0, k => { const l = this.map.get(k); if (l) l.push(b); else this.map.set(k, [b]); }); return b; }
  /** The first box that comes nearer than `gap` and of which `what` says yes. */
  hit(b, gap = 0, what = null) { let r = null; const t = ++this.tick; this.each(b, gap, k => { for (const o of this.map.get(k) || []) if (o.t !== t) { o.t = t; if ((!what || what(o)) && meets(b, o, gap)) { r = o; return true; } } return false; }); return r; }
  all(b, gap, f) { const t = ++this.tick; this.each(b, gap, k => { for (const o of this.map.get(k) || []) if (o.t !== t) { o.t = t; if (meets(b, o, gap)) f(o); } return false; }); }
}

// ---- the lie of the land round the seat ------------------------------------------------------------------------------------
class Survey {
  constructor(land, seat, others) {
    this.land = land; this.dir = [...seat.dir]; Object.assign(this, axes(this.dir)); this.window = { x: this.dir[0], y: this.dir[1], z: this.dir[2], r: (EDGE + 60) / R_M, lists: new Map() }; this.w = newWater(); this.v = [0, 0, 0];
    this.up = new Float32Array(SIDE * SIDE).fill(NaN); this.bank = new Float32Array(SIDE * SIDE); this.open = new Uint8Array(SIDE * SIDE); this.others = others.map(d => foot(this, d));
  }
  /** Which water is at a spot or nearest, and the height there. */
  water(x, z) { const { land, v } = this, was = land.window; at(this, x, z, v); land.window = this.window; land.water(v[0], v[1], v[2], this.w); land.window = was; return this.w; }
  spot(i, j) { const k = j * SIDE + i; if (this.up[k] !== this.up[k]) { const w = this.water((i - HALF) * Q, (j - HALF) * Q); this.up[k] = w.height; this.bank[k] = w.kind ? -abs(w.bank) : w.bank; if (w.kind === 'lake') { this.lake ||= new Uint8Array(SIDE * SIDE); this.lake[k] = 1; } } return k; }
  grid(a, x, z) { const u = min(SIDE - 1.001, max(0, x / Q + HALF)), v = min(SIDE - 1.001, max(0, z / Q + HALF)), i = floor(u), j = floor(v), s = u - i, t = v - j, p = this.spot(i, j), q = this.spot(i + 1, j), r = this.spot(i, j + 1), o = this.spot(i + 1, j + 1); return (a[p] * (1 - s) + a[q] * s) * (1 - t) + (a[r] * (1 - s) + a[o] * s) * t; }
  /** Metres to the water, roughly; and the height, roughly. */
  off(x, z) { return this.grid(this.bank, x, z); }
  high(x, z) { return this.grid(this.up, x, z); }
  /** Steepness and which way is up. */
  slope(x, z, d = 12) { const a = (this.high(x + d, z) - this.high(x - d, z)) / (2 * d), b = (this.high(x, z + d) - this.high(x, z - d)) / (2 * d); return { a, b, g: hypot(a, b) }; }
  /** Which ground can be walked to from the seat without crossing water, or going far round its spring. */
  *flood() { const line = [HALF * SIDE + HALF], steps = [0]; this.spot(HALF, HALF); this.open[line[0]] = 1; for (let n = 0; n < line.length; n++) { const k = line[n], i = k % SIDE, j = (k - i) / SIDE; for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const x = i + a, y = j + b; if (x < 0 || y < 0 || x >= SIDE || y >= SIDE || hypot(x - HALF, y - HALF) * Q > EDGE + 10 || this.open[y * SIDE + x]) continue; const o = this.spot(x, y); if (this.bank[o] < 5 || (steps[n] + 1) * Q > 1.5 * hypot(x - HALF, y - HALF) * Q + 80) continue; this.open[o] = 1; line.push(o); steps.push(steps[n] + 1); } if (n % 40 === 39) yield; } }
  /** Is it this town's own dry ground, on this side of the water, at least `m` metres from it? */
  dry(x, z, m) { const i = round(x / Q + HALF), j = round(z / Q + HALF); if (i < 1 || j < 1 || i > SIDE - 2 || j > SIDE - 2 || !this.open[j * SIDE + i] && !this.edge(x, z) || !this.mine(x, z)) return false; const b = this.off(x, z), far = b > m + 24; if (b < m - 12) return false; if (!far) { const w = this.water(x, z); if (w.kind || w.bank < m) return false; } return !this.pond(x, z) || this.ring(x, z, min(m, 9)); }
  /** At a small lake the land may tell the distance to the river only: is a point of the survey near by in water, */
  pond(x, z) { if (!this.lake) return false; const i = floor(x / Q + HALF), j = floor(z / Q + HALF); for (let b = max(0, j - 1); b <= min(SIDE - 1, j + 2); b++) for (let a = max(0, i - 1); a <= min(SIDE - 1, i + 2); a++) if (this.lake[b * SIDE + a]) return true; return false; }
  /** and is it dry all round here? */
  ring(x, z, r) { for (let k = 0; k < 8; k++) if (this.water(x + cos(k * PI / 4) * r, z + sin(k * PI / 4) * r).kind) return false; return true; }
  /** Close to the water no point of the survey may be both near and on dry land: is one of the four around? */
  edge(x, z) { const o = this.open, k = floor(z / Q + HALF) * SIDE + floor(x / Q + HALF); return o[k] || o[k + 1] || o[k + SIDE] || o[k + SIDE + 1]; }
  mine(x, z) { const d = x * x + z * z; for (const [a, b] of this.others) if ((x - a) ** 2 + (z - b) ** 2 < d) return false; return true; }
  /** Would a thing with this outline stand well there? Its floor in metres, or NaN. The land is drawn twice as steep as it is, and a house has a metre of wall below its floor. */
  floor(b, m, most = 1.15) {
    let lo = 1e9, hi = -1e9; for (const [p, q] of CORNERS) { const X = b.x + b.c * b.u * p + b.s * b.v * q, Z = b.z - b.s * b.u * p + b.c * b.v * q; if (!this.dry(X, Z, m)) return NaN; const h = this.high(X, Z); lo = min(lo, h); hi = max(hi, h); } if (m >= 7 && hi - lo > most + .4) return NaN;              // close to a river the survey's points lie on its bed
    lo = 1e9; hi = -1e9; for (const [p, q] of CORNERS) { const h = this.water(b.x + b.c * b.u * p + b.s * b.v * q, b.z - b.s * b.u * p + b.c * b.v * q).height; lo = min(lo, h); hi = max(hi, h); } return hi - lo > most ? NaN : lo + min(hi - lo, .45);
  }
  /** Does the ground at a thing's own middle lie above its floor? The middle of a winding tower is the tower, at one end of its outline: on a slope it stood a metre deep in the ground. */
  sunk(x, z, floor) { return this.water(x, z).height - floor > .14; }
}
const CORNERS = [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]];

// ---- streets: places joined by stretches ------------------------------------------------------------------------------------
class Net {
  constructor(S) { this.S = S; this.x = []; this.z = []; this.up = []; this.deck = []; this.next = []; this.near = new Map(); this.streets = []; }
  add(x, z, up = null, deck = 0) { const n = this.x.length; this.x.push(x); this.z.push(z); this.up.push(up ?? this.S.water(x, z).height); this.deck.push(deck); this.next.push([]); const k = floor(x / 16) * 4096 + floor(z / 16), l = this.near.get(k); if (l) l.push(n); else this.near.set(k, [n]); return n; }
  /** Places within r of a spot: f(place, distance). */
  around(x, z, r, f) { for (let i = floor((x - r) / 16); i <= (x + r) / 16; i++) for (let j = floor((z - r) / 16); j <= (z + r) / 16; j++) for (const n of this.near.get(i * 4096 + j) || []) { const d = hypot(this.x[n] - x, this.z[n] - z); if (d < r && !this.gone?.has(n)) f(n, d); } }
  street(at, kind, o = {}) { const s = { at, kind, half: WIDTH[kind] / 2, order: 0, cat: CAT.home, ...o }; this.streets.push(s); for (let i = 1; i < at.length; i++) { const a = at[i - 1], b = at[i], d = hypot(this.x[a] - this.x[b], this.z[a] - this.z[b]); if (a !== b && !this.next[a].some(e => e[0] === b)) { this.next[a].push([b, d]); this.next[b].push([a, d]); } } return s; }
  /** Metres along the streets from place 0, and by which place. */
  measure() { const n = this.x.length, d = new Float64Array(n).fill(1e9), from = new Int32Array(n).fill(-1), done = new Uint8Array(n), h = new Heap(); d[0] = 0; h.push(0, 0); while (h.size) { const a = h.pop(); if (done[a]) continue; done[a] = 1; for (const [b, l] of this.next[a]) if (d[a] + l < d[b]) { d[b] = d[a] + l; from[b] = a; h.push(d[b], b); } } this.d = Array.from(d); this.from = Array.from(from); return this.d; }
  /** Places added since then, from the hearth's end outwards. */
  trace(at) { for (let i = 1; i < at.length; i++) { const a = at[i - 1], b = at[i]; this.from[b] = a; this.d[b] = this.d[a] + hypot(this.x[a] - this.x[b], this.z[a] - this.z[b]); } }
}
class Heap {                                         // least first
  constructor() { this.k = []; this.v = []; } get size() { return this.k.length; }
  push(k, x) { const { k: H, v: V } = this; let i = H.length; H.push(k); V.push(x); while (i) { const p = i - 1 >> 1; if (H[p] <= k) break; H[i] = H[p]; V[i] = V[p]; i = p; } H[i] = k; V[i] = x; }
  pop() { const { k: H, v: V } = this, top = V[0], k = H.pop(), x = V.pop(), n = H.length; if (n) { let i = 0; for (;;) { let j = i * 2 + 1; if (j >= n) break; if (j + 1 < n && H[j + 1] < H[j]) j++; if (H[j] >= k) break; H[i] = H[j]; V[i] = V[j]; i = j; } H[i] = k; V[i] = x; } return top; }
}

/** Every road that can ever run by a town's place, whoever trades with whom: those from it to the cells around, and those past it from one
 *  of them to another. So a plan need not know which towns there are. roads: land/roads.js. -> [{way, by}], by: does it only pass? */
export function* roadsBy(roads, number) {
  roads.trim();
  const { S, land } = roads, c = floor(number / 3), hub = roads.hub(c), me = S + number, out = [], legs = [], A = roads.spotOf(me), far = n => { const p = roads.node(n); return hypot(p.x - A.x, p.y - A.y, p.z - A.z) * R_M; };
  const line = p => p && (p[0] === me ? p : [...p].reverse()), lay = (p, by) => { roads.nodes.clear(); roads.links.clear(); const near = p.map(n => far(n) < 2500), a = near.indexOf(true), b = near.lastIndexOf(true); if (a < 0) return; const q = p.slice(max(0, a - 2), b + 3), way = q.length > 1 && roads.lay(q, number, number); if (way) out.push({ way, by }); };
  if (me !== hub) { const l = line(roads.leg(me, hub).path); yield; if (l) lay(l, false); yield; }          // a second town in a cell has its road from the first
  for (const q of roads.beside(c)) { const l = roads.leg(hub, roads.hub(q)).path; if (l) legs.push(l[0] === hub ? l : [...l].reverse()); yield; }
  for (const l of legs) { lay(l, me !== hub); yield; }
  for (let k = 1; k < 3; k++) if (me === hub) { const o = (hub - S + k) * 3, P = land.rivers.spot; if (P[o] || P[o + 1] || P[o + 2]) { const s = hub + k; if (hypot(P[o] - A.x, P[o + 1] - A.y, P[o + 2] - A.z) * R_M < 2500) { const l = line(roads.leg(hub, s).path); yield; if (l) lay(l, false); yield; } } }
  for (let i = 0; i < legs.length; i++) for (let j = i + 1; j < legs.length; j++) { const l = roads.unloop(roads.join([...legs[i]].reverse(), legs[j])); yield; lay(l, true); /* also if it comes through the very place: who only passes cuts the corner there */ yield; }
  // those that go on from here, or through the first place, to another town of this cell
  for (let k = 0; k < 3; k++) { const o = (floor(number / 3) * 3 + k) * 3, P = land.rivers.spot, s = S + c * 3 + k; if (s === hub || me !== hub && s !== me || !P[o] && !P[o + 1] && !P[o + 2] || hypot(P[o] - A.x, P[o + 1] - A.y, P[o + 2] - A.z) * R_M > 5500) continue; const p = roads.leg(hub, s).path; yield; if (!p) continue; const l = p[0] === hub ? p : [...p].reverse(); for (const k of legs) { const q = roads.unloop(roads.join([...k].reverse(), l)); yield; lay(q, true); yield; } }
  // a road from a cell beside this to another may come by without ever going for the middle of this one; and one that goes on past a place close by, from here or through here, runs otherwise than one that ends there
  const ring = roads.beside(c), from = (q, w) => { const a = roads.hub(q), l = roads.leg(a, roads.hub(w)).path; return l && (l[0] === a ? l : [...l].reverse()); }, seen = new Set(), both = (k, l) => roads.unloop(roads.join([...k].reverse(), l));
  for (const q of ring) for (const w of roads.beside(q)) { const k = min(q, w) + '-' + max(q, w), a = roads.spotOf(roads.hub(q)), b = roads.spotOf(roads.hub(w)); if (w === c || seen.has(k) || hypot(a.x - A.x, a.y - A.y, a.z - A.z) + hypot(b.x - A.x, b.y - A.y, b.z - A.z) > 1.8 * hypot(a.x - b.x, a.y - b.y, a.z - b.z)) continue; seen.add(k); const l = from(q, w); yield; if (l) lay(l, true); yield; }
  for (const q of ring) {
    if (far(roads.hub(q)) > 5500) continue; const on = [], here = from(q, c); for (const w of roads.beside(q)) { const l = w !== c && from(q, w); if (l) on.push(l); yield; } const into = here ? [here] : [];
    if (here) for (const l of legs) if (l[l.length - 1] !== here[0]) { into.push(both([...here].reverse(), l)); yield; }          // from there through here and on
    for (const k of into) for (const l of on) { const p = both(k, l); yield; lay(p, true); yield; } for (let i = 0; i < on.length; i++) for (let j = i + 1; j < on.length; j++) { const p = both(on[i], on[j]); yield; lay(p, true); yield; }
  }
  return out;
}

/** The other places for towns round one: where this town's ground ends. */
const neighbours = (land, number) => { const { nbr } = land.grid, c = floor(number / 3), P = land.rivers.spot, cells = new Set([c]); for (let q = 0; q < 4; q++) { const m = nbr[c * 4 + q]; cells.add(m); for (let r = 0; r < 4; r++) cells.add(nbr[m * 4 + r]); } const me = land.seat(number).dir, out = []; for (const m of cells) for (let k = 0; k < 3; k++) { const o = (m * 3 + k) * 3; if (m * 3 + k !== number && (P[o] || P[o + 1] || P[o + 2]) && hypot(P[o] - me[0], P[o + 1] - me[1], P[o + 2] - me[2]) * R_M < 1500) out.push(P.subarray(o, o + 3)); } return out; };

/** Is there a street that runs beside others for more than 31 m, 4 to 9.5 m off, as the town is with some number of homes? The number of the youngest lane that has a part in it, or 0; two roads stay where they are. */
function* strip(streets, born) {
  const near = new Map(), COUNTS = [3, 8, 14, 25, 40, 60, 90, 120, 180, 260], run = COUNTS.map(() => 0), who = COUNTS.map(() => 0), key = (x, z) => floor(x / 16) * 4096 + floor(z / 16);
  streets.forEach((s, k) => { for (let i = 1; i < s.pts.length; i++) { const a = s.pts[i - 1], b = s.pts[i]; for (let x = floor((min(a[0], b[0]) - 10) / 16); x <= (max(a[0], b[0]) + 10) / 16; x++) for (let z = floor((min(a[1], b[1]) - 10) / 16); z <= (max(a[1], b[1]) + 10) / 16; z++) { const q = x * 4096 + z, l = near.get(q); if (l) l.push([k, a, b]); else near.set(q, [[k, a, b]]); } } });
  for (let k = 0; k < streets.length; k++) {
    yield; run.fill(0); const { pts } = streets[k]; for (let i = 1; i < pts.length; i++) {
      const [ax, az] = pts[i - 1], [bx, bz, , on] = pts[i], m = hypot(bx - ax, bz - az), n = Math.ceil(m / 3); for (let j = 1; j <= n; j++) {
        const x = ax + (bx - ax) * j / n, z = az + (bz - az) * j / n, by = []; if (hypot(x, z) >= 16) for (const [o, a, b] of near.get(key(x, z)) || []) if (o !== k) { const dx = b[0] - a[0], dz = b[1] - a[1], t = max(0, min(1, ((x - a[0]) * dx + (z - a[1]) * dz) / (dx * dx + dz * dz || 1))), d = hypot(a[0] + dx * t - x, a[1] + dz * t - z); if (d < 9.5) by.push([d, b[3], born[o]]); } if (!by.length) { run.fill(0); continue; }
        for (let c = 0; c < COUNTS.length; c++) { let e = 99, w = 0; if (on < COUNTS[c]) for (const [d, from, b] of by) if (from < COUNTS[c] && d < e) { e = d; w = b; } if (e > 4 && e < 9.5) { if (!run[c]) who[c] = born[k]; run[c] += m / n; who[c] = max(who[c], w); if (run[c] > 31 && who[c]) return who[c]; } else run[c] = 0; }
      }
    }
  } return 0;
}

/** The whole at once, in Node. */
export function plan(land, number, uid, ways) { const g = layTown(land, number, uid, ways); for (;;) { const r = g.next(); if (r.done) return r.value; } }
/** The same in small steps of well under a millisecond. ways: from `roadsBy`. null for a drowned town. without: lanes to leave out, by their number; only for itself, see `strip`. */
export function* layTown(land, number, uid, ways, without = new Set()) {
  const seat = land.seat(number); if (!seat || seat.drowned) return null;
  const S = new Survey(land, seat, neighbours(land, number)), N = new Net(S), B = new Boxes(); let dice = 0; const R = () => hash(uid, dice++, 71), items = [], paint = [];
  yield* S.flood();
  const river = seat.reach >= 0, C = new Float64Array(8), bankHere = max(8, S.water(0, 0).bank);
  const put = (kind, x, z, yaw, size, height, cat, index, up = null) => { items.push([kind, x, z, yaw, size, height, cat, index, R(), up ?? S.water(x, z).height]); };
  const lay = (type, x, z, yaw, l, w, cat, index, until = 1e9) => paint.push([type, x, z, yaw, l, w, cat, index, R(), S.water(x, z).height, until]);

  // ---- the roads as they come in, the square where they meet ------------------------------------------------------------
  N.add(0, 0); const p2 = [0, 0], local = way => { const o = []; for (let i = 0; i < way.n; i++) { foot(S, way.dir.subarray(i * 3, i * 3 + 3), p2); o.push([p2[0], p2[1], way.up[i], way.kind[i]]); } return o; };
  const legs = ways.filter(w => !w.by).map(w => { const l = local(w.way); return hypot(l[0][0], l[0][1]) < 3 ? l : l.reverse(); }).filter(l => hypot(l[0][0], l[0][1]) < 3);
  /** The nearest place of the streets there are, and how far the nearest street runs from a spot. */
  const beside = (x, z) => { let q = -1, qd = 1e9, by = 1e9; N.around(x, z, 26, (n, d) => { if (!N.next[n].length) return; if (d < qd) { q = n; qd = d; } for (const [m] of N.next[n]) { const dx = N.x[m] - N.x[n], dz = N.z[m] - N.z[n], t = max(0, min(1, ((x - N.x[n]) * dx + (z - N.z[n]) * dz) / (dx * dx + dz * dz || 1))); by = min(by, hypot(N.x[n] + dx * t - x, N.z[n] + dz * t - z)); } }); return [q, by]; };
  for (const l of legs) {
    // every nine metres a place, as far as the town goes: over its own bridge, not over a second
    const w = []; let last = l[0], over = false; walk: for (let i = 1; i < l.length; i++) {
      const [bx, bz, bu, bk] = l[i], [ax, az, au, ak] = last, far = hypot(bx - ax, bz - az), deck = ak === 1 && bk === 1, m = deck ? 1 : max(1, Math.ceil(far / 9));
      for (let k = 1; k <= m; k++) { const t = k / m, x = ax + (bx - ax) * t, z = az + (bz - az) * t; if (bk === 2 || hypot(x, z) > 380) break walk; w.push([x, z, m === 1 || k === m ? bu : null, deck ? 1 : 0]); if (deck) over = true; else if (over && k === m && !deck && ak !== 1) break walk; } last = l[i];
    }
    // two roads side by side are one street till they part for good, and again where they meet
    const off = w.map(([x, z]) => beside(x, z)[1]); let part = 0, from = -1; if (N.streets.length) { part = off.findIndex((d, i) => d > 15 || w[i][3] && d > 3); if (part < 0) { yield; continue; } while (part > 0 && off[part - 1] > 9) part--; if (part) { from = beside(...w[part - 1])[0]; if (part > 1) from = beside(...w[part - 2])[0]; } } if (from < 0) from = 0;
    const at = [from]; let gone = false; for (let i = part; i < w.length; i++) { const [x, z, up, deck] = w[i]; if (gone && off[i] < 5) { at.push(beside(x, z)[0]); break; } gone ||= off[i] > 15; at.push(N.add(x, z, up, deck)); }
    if (at.length > 1) N.street(at, 'road'); yield;
  }
  const hard = (o, gap = 0) => B.hit(o, gap), decks = []; for (const { way } of ways) for (const c of way.crossings) if (!c.sea) { const p = foot(S, c.place); if (hypot(...p) < 500) decks.push(p); }
  for (const { way, by } of ways) { const l = local(way); for (let i = 1; i < l.length; i++) if (min(hypot(l[i][0], l[i][1]), hypot(l[i - 1][0], l[i - 1][1])) < 700 && l[i][3] !== 2) B.add(along(l[i - 1][0], l[i - 1][1], l[i][0], l[i][1], 2.8, { by: true, road: !by })); yield; }

  // ---- lanes that feel their way: along the water, round the hill, to the next street ----------------------------------------
  const limit = 290; let lanes = 0;
  function* grow(from, dir, length, o) {
    const at = [from], x0 = N.x[from], z0 = N.z[from], own = new Set([from]), bend = (R() - .5) * .16, wave = R() * 90; let x = x0, z = z0, joined = false, s = 0;
    for (; s < length; s += 8) {
      yield; dir += bend * .5 + noise(wave + s * .021, uid * .37, 3.3) * .16; const w = o.shore ? S.water(x, z) : null;
      if (w && w.reach >= 0) { const { v } = S; let a = w.dir[0] * S.X[0] + w.dir[1] * S.X[1] + w.dir[2] * S.X[2], b = w.dir[0] * S.Z[0] + w.dir[1] * S.Z[1] + w.dir[2] * S.Z[2]; if (a * cos(dir) + b * sin(dir) < 0) { a = -a; b = -b; } const e = max(-.7, min(.7, (w.bank - 27) / 24)); const g0 = S.off(x + b * 6, z - a * 6) < S.off(x - b * 6, z + a * 6) ? 1 : -1, want = atan2(b - a * g0 * e, a + b * g0 * e); dir += max(-.34, min(.34, turnTo(want - dir))); }
      else { let best = 1e9, turn = 0; for (const t of [0, -.22, .22, -.45, .45]) { const X = x + cos(dir + t) * 14, Z = z + sin(dir + t) * 14, g = abs(S.high(X, Z) - S.high(x, z)) / 14, e = S.off(X, Z), c = abs(t) * 1.1 + max(0, g - .05) * 9 + max(0, 22 - e) * .12; if (c < best) { best = c; turn = t; } } dir += turn * .8; }
      let q = -1, qd = 1e9, aim = -1, ad = 1e9, tight = false; N.around(x, z, 32, (n, d) => { if (own.has(n) || s < 34 && hypot(N.x[n] - x0, N.z[n] - z0) < 34) return; const a = abs(turnTo(atan2(N.z[n] - z, N.x[n] - x) - dir)); if (d < 13 && a < 1.9 && d < qd) { q = n; qd = d; } if (a < .9 && d < ad) { ad = d; aim = n; } if (d < 19 && a >= .9 && a < 2.2) tight = true; });
      if (q >= 0) { if (s >= 16) { at.push(q); joined = true; } break; } if (tight && s > 24 && aim < 0) break; if (aim >= 0) dir += max(-.4, min(.4, turnTo(atan2(N.z[aim] - z, N.x[aim] - x) - dir)));
      const X = x + cos(dir) * 8, Z = z + sin(dir) * 8; if (hypot(X, Z) > limit || !S.dry(X, Z, 11) || abs(S.high(X, Z) - S.high(x, z)) > 1.6) break;
      x = X; z = Z; const n = N.add(x, z); own.add(n); at.push(n);
    }
    let l = 0; for (let i = 1; i < at.length; i++) l += hypot(N.x[at[i]] - N.x[at[i - 1]], N.z[at[i]] - N.z[at[i - 1]]); if (l < (joined ? 20 : 30)) { for (const n of own) if (n !== from) (N.gone ||= new Set()).add(n); return null; }
    for (let t = 0; t < 4; t++) { const p = at.map(n => [N.x[n], N.z[n]]); for (let i = 1; i < at.length - 1; i++) { N.x[at[i]] = (p[i - 1][0] + 2 * p[i][0] + p[i + 1][0]) / 4; N.z[at[i]] = (p[i - 1][1] + 2 * p[i][1] + p[i + 1][1]) / 4; } } yield; for (let i = 1; i < at.length - 1; i++) N.up[at[i]] = S.water(N.x[at[i]], N.z[at[i]]).height;
    // one that runs along beside another street with a strip of grass between the two is no use to anybody
    for (let i = 1, run = 0; i < at.length; i++) { const ax = N.x[at[i - 1]], az = N.z[at[i - 1]], dx = N.x[at[i]] - ax, dz = N.z[at[i]] - az, m = hypot(dx, dz), k = Math.ceil(m / 3); yield; for (let j = 1; j <= k; j++) { const X = ax + dx * j / k, Z = az + dz * j / k, e = hypot(X, Z) < 16 ? 0 : beside(X, Z)[1]; run = e > 4 && e < 9.5 ? run + m / k : 0; if (run > 31) { for (const n of own) if (n !== from) (N.gone ||= new Set()).add(n); return null; } } }
    if (without.has(++lanes)) { for (const n of own) if (n !== from) (N.gone ||= new Set()).add(n); return null; }
    return N.street(at, 'lane', { ...o, born: lanes });
  }
  const leaves = [...N.next[0].map(([n]) => n)], heads = () => N.streets.filter(s => s.at[0] === 0).map(s => { const n = s.at[min(3, s.at.length - 1)]; return atan2(N.z[n], N.x[n]); });
  if (river) { land.along(seat.reach, seat.u, C); const a = atan2(C[3] * S.Z[0] + C[4] * S.Z[1] + C[5] * S.Z[2], C[3] * S.X[0] + C[4] * S.X[1] + C[5] * S.X[2]); for (const t of [a, a + PI]) if (heads().every(h => abs(turnTo(h - t)) > .75)) yield* grow(0, t, 250, { shore: true, order: 1 }); }
  for (let n = 0, a = R() * 6.3; n < 12 && heads().length < 3; n++, a += 1.9 + R() * .4) if (S.off(cos(a) * 45, sin(a) * 45) > 24 && heads().every(h => abs(turnTo(h - a)) > .95)) yield* grow(0, a, 200, { order: 1 });
  // where water and slopes left too little street for a great town, side streets are tried again, and off the side streets too
  const metres = () => { let m = 0; for (const s of N.streets) for (let i = 1; i < s.at.length; i++) m += hypot(N.x[s.at[i]] - N.x[s.at[i - 1]], N.z[s.at[i]] - N.z[s.at[i - 1]]); return m; };
  for (let round = 0; round < 4 && (!round || metres() < 2600); round++) for (let k = 0; k < N.streets.length && N.streets.length < 60; k++) {
    const s = N.streets[k]; if (s.order > 2 + round) continue; let go = 0, next = s.at[0] === 0 ? 30 + R() * 12 : 34 + R() * 12, side = R() < .5 ? 1 : -1;
    for (let i = 1; i < s.at.length - 2; i++) {
      const a = s.at[i - 1], b = s.at[i], c = s.at[i + 1]; go += hypot(N.x[b] - N.x[a], N.z[b] - N.z[a]); if (go < next || N.deck[b] || N.deck[c] || !S.dry(N.x[b], N.z[b], 9) || hypot(N.x[b], N.z[b]) > 235) continue; next = go + 27 + R() * 16;
      const h = atan2(N.z[c] - N.z[a], N.x[c] - N.x[a]); for (const f of R() < .3 ? [1, -1] : [side]) yield* grow(b, h + f * (PI / 2 + (R() - .5) * .4), 55 + R() * 100, { order: s.order + 1 }); side = -side;
    }
  }
  yield; N.measure(); yield;
  const segments = s => { for (let i = 1; i < s.at.length; i++) { const a = s.at[i - 1], b = s.at[i]; B.add(along(N.x[a], N.z[a], N.x[b], N.z[b], s.half, { street: s, a, b })); } };
  for (const s of N.streets) { segments(s); yield; }

  // ---- fronts: every three metres of every street, on both sides ----------------------------------------------------------------
  const fronts = []; let id = 0;
  for (const s of N.streets) {
    id++; let go = 0; for (let i = 1; i < s.at.length; i++) { const a = s.at[i - 1], b = s.at[i], ax = N.x[a], az = N.z[a], dx = N.x[b] - ax, dz = N.z[b] - az, l = hypot(dx, dz); if (N.deck[a] || N.deck[b] || l < .5) { go += l; continue; } const p = s.at[max(0, i - 2)], q = s.at[min(s.at.length - 1, i + 1)], tl = hypot(N.x[q] - N.x[p], N.z[q] - N.z[p]) || 1, tx = (N.x[q] - N.x[p]) / tl, tz = (N.z[q] - N.z[p]) / tl;
      for (let k = 3 - go % 3; k < l; k += 3) { const t = k / l, x = ax + dx * t, z = az + dz * t, d = N.d[a] + (N.d[b] - N.d[a]) * t; for (const f of [1, -1]) fronts.push({ x, z, nx: -tz * f, nz: tx * f, d, half: s.half, place: t < .5 ? a : b, a, b, t, order: s.order, lie: noise(id * 7.3 + f * 3.1, (go + k) * .045, uid * .61) }); } go += l; } yield;
  }
  const facing = (nx, nz) => atan2(-nx, -nz);            // the front (+z) looks against n

  // ---- the square, and the way down to the water ------------------------------------------------------------------------------------
  const SQ = 14.5; for (let k = 0; k < 4; k++) B.add(box(0, 0, k * PI / 4, (SQ - .3) * .92, (SQ - .3) * .38, { square: true })); lay('yard', 0, 0, R() * PI, SQ * 2 + 3, SQ * 2, CAT.home, 0);
  const works = [[], [], [], [], [], [], [], []], doors = []; let shore = null;
  { // straight down the nearest way to the water
    let x = 0, z = 0; for (let i = 0; i < 60 && !shore; i++) { yield; const b = S.off(x, z); if (b > 200) break; const a = S.off(x + 5, z) - S.off(x - 5, z), c = S.off(x, z + 5) - S.off(x, z - 5), l = hypot(a, c); if (l < .5) break; const w = S.water(x, z); if (w.kind) break; if (w.bank < 6) { const u = -a / l, v = -c / l; let k = 0, w; while (k < 12 && !(w = S.water(x + u * k, z + v * k)).kind) k += .5; if (w.kind) shore = { x: x + u * (k - .5), z: z + v * (k - .5), u, v, half: w.kind === 'river' ? w.half : 60, level: w.level, kind: w.kind }; break; } x -= a / l * 5; z -= c / l * 5; }
    if (shore && hypot(shore.x, shore.z) < 190) {
      const l = hypot(shore.x, shore.z), n = max(2, round(l / 8)), at = [0]; for (let i = 1; i <= n; i++) { const t = (i / n) * (1 - 2 / l), w = sin(t * PI) * 2.5; at.push(N.add(shore.x * t - shore.z / l * w, shore.z * t + shore.x / l * w)); } const s = N.street(at, 'path', { landing: true }); N.trace(at); segments(s); lay('yard', shore.x - shore.u * 5, shore.z - shore.v * 5, atan2(shore.u, shore.v), 15, 8, CAT.home, 5);
      B.add(box(shore.x - shore.u * 4, shore.z - shore.v * 4, atan2(shore.u, shore.v), 7, 6, { square: true }));
      const yaw = atan2(-shore.v, shore.u), size = min(1, shore.half * .85 / 8.5); if (size > .5) { put('jetty', shore.x, shore.z, yaw, size, 1, CAT.home, 9, shore.level + .3); for (const f of [1, -1]) { const bx = shore.x + shore.u * 5 * size - shore.v * f * 2.6, bz = shore.z + shore.v * 5 * size + shore.u * f * 2.6, w = S.water(bx, bz); if (w.kind && w.bank < -1.2) put('boat', bx, bz, yaw + (R() - .5) * .16, .8 + R() * .2, 1, CAT.home, f > 0 ? 8 : 24, w.level); } }
      let laid = size > .5; for (const [k, a, b] of [['pile', 4.4, 4.6], ['stack', -4.7, 5.2]]) { const x = shore.x - shore.u * b - shore.v * a, z = shore.z - shore.v * b + shore.u * a, y = yaw + (R() - .5) * .6, size = .75 + R() * .15, q = boxOf(k, x, z, y, size); if (S.dry(x, z, 2.5) && !B.hit(q, .3, o => !o.square)) { B.add(q); put(k, x, z, y, size, 1, CAT.home, 5); laid = true; } }      // washing and wood lie where the path meets the water
      for (const b of [5.5, 7, 8.4]) for (const a of [3, -3, 2.4, -2.4]) if (!laid) { const x = shore.x - shore.u * b - shore.v * a, z = shore.z - shore.v * b + shore.u * a, y = atan2(shore.u, shore.v) + PI / 2, q = boxOf('pile', x, z, y, .75); if (S.dry(x, z, 2) && !B.hit(q, .1, o => !o.square)) { B.add(q); put('pile', x, z, y, .75, 1, CAT.home, 5); laid = true; } }          // on an awkward bank something at least: no path ends at nothing
    }
  }

  // ---- places for houses: round the square, then along the streets. The hall has the first of them
  const lots = []; for (let i = 0; i < 40; i++) { const a = i / 40 * 2 * PI + .05, nx = cos(a), nz = sin(a); lots.push({ x: nx * (SQ - 1), z: nz * (SQ - 1), nx, nz, half: 0, place: 0, s: 6 + 16 * hash(uid, i, 8), round: true }); }
  for (let i = 0; i < fronts.length; i++) { const p = fronts[i]; if (i % 400 === 399) yield; if (p.d > SQ - 2) lots.push({ x: p.x, z: p.z, nx: p.nx, nz: p.nz, half: p.half, place: p.place, a: p.a, b: p.b, t: p.t, s: p.d + 26 * p.lie + p.order * 9 + 4 }); } yield; lots.sort((a, b) => a.s - b.s); yield;
  const stand = (l, kind, size, gap, cat, index) => {
    const f = FOOT[kind], back = l.half + 1.3 + gap * .4 + f[3] * size, yaw = facing(l.nx, l.nz) + (R() - .5) * .10, x = l.x + l.nx * back, z = l.z + l.nz * back; if (!S.dry(x, z, 9)) return false; const b = boxOf(kind, x, z, yaw, size); if (hard({ ...b, u: b.u + gap }, .2)) return false; const up = S.floor(b, 7); if (up !== up) return false;
    B.add({ ...b, house: index, home: cat === CAT.home }); put(kind, x, z, yaw, size, .92 + R() * .2, cat, index, up); const n = cat === CAT.home ? index : homesFor; if (l.a === undefined) need(0, n); else { const t = N.from[l.b] === l.a || N.from[l.a] !== l.b && N.d[l.a] < N.d[l.b] ? l.t : 1 - l.t, a = t === l.t ? l.a : l.b, b = a === l.a ? l.b : l.a, k = edge(a, b); need(a, n); used.set(k, min(n, used.get(k) ?? 1e9)); let e = feet.get(k); if (!e) feet.set(k, e = []); e.push({ a, t, n, cat, index, x, z, yaw, door: f[3] * size }); }
    const dx = x + sin(yaw) * (f[3] * size + .8), dz = z + cos(yaw) * (f[3] * size + .8); doors.push([dx, dz, l.place, cat, index]); if (l.a === undefined) { const u = hypot(dx, dz), k = (SQ - 6) / u; step(cat, index, [[dx * k, dz * k], [dx, dz], [dx - sin(yaw), dz - cos(yaw)]]); } return { x, z, yaw, b, size };
  };
  // used: from how many homes on a stretch of street is trodden at all; feet: the houses along it; steps: the ways from their doors
  const edge = (a, b) => min(a, b) * 65536 + max(a, b), used = new Map(), feet = new Map(), steps = [], step = (cat, index, l) => { steps.push({ kind: 'path', cat, width: 1.4, door: true, pts: l.map(p => [p[0], p[1], S.water(p[0], p[1]).height, index]) }); for (let i = 1; i < l.length; i++) B.add(along(...l[i - 1], ...l[i], .7, { house: index, home: cat === CAT.home, step: true })); };
  const needs = new Map(), need = (p, n) => { if (n < (needs.get(p) ?? 1e9)) needs.set(p, n); }; let home = 0, store = 0, homesFor = 3, reach = 18, hall = false; const far = new Float32Array(MAX.home + 1).fill(18), gardens = [];
  for (const l of lots) { yield; if (l.round && stand(l, 'hall', .8, 1, CAT.home, 3)) { hall = true; break; } }

  // ---- works: a clear round yard for the machine itself, its building beside it --------------------------------------------------------
  const ring = (x, z, r) => [0, 1, 2, 3].map(k => box(x, z, k * PI / 4, r * .92, r * .38)), flat = (x, z) => box(x, z, 0, YARD * .7, YARD * .7);
  /** Yard at x, z with the front to yaw; the building `kind` to its left or right. */
  const site = (cat, x, z, yaw, kind, m, o = {}) => {
    const yard = ring(x, z, YARD + .6).map(b => ({ ...b, yard: true })), c = cos(yaw), s = sin(yaw), f = FOOT[kind]; if (yard.some(b => hard(b)) || hypot(x, z) < SQ + YARD + 2) return null; const up = S.floor(flat(x, z), m, 2.2); if (up !== up) return null;
    for (const side of R() < .5 ? [1, -1] : [-1, 1]) {
      const size = .94 + R() * .12, e = side > 0 ? YARD + 1.2 - f[0] * size : -YARD - 1.2 - f[2] * size, back = o.fore === undefined ? YARD - 1 - f[3] * size - 1 : o.fore, a = o.turn ? yaw + o.turn : yaw, X = x + c * e + s * back, Z = z - s * e + c * back, b = boxOf(kind, X, Z, a, size), h = S.floor(b, m); if (h !== h || hard(b, .5) || S.sunk(X, Z, h)) continue;
      const i = works[cat].length, w = { x, z, yaw, up: S.water(x, z).height, r: YARD, i, gate: [x + s * (YARD + 1), z + c * (YARD + 1)] }; works[cat].push(w); for (const q of yard) B.add({ ...q, work: w }); B.add({ ...b, work: w }); put(kind, X, Z, a, size, .94 + R() * .14, cat, i, h); lay('yard', x, z, yaw, 18, 17, cat, i); return w;
    } return null;
  };
  if (river) {
    const len = land.rivers.len[seat.reach], M = land.rivers.half.length / land.rivers.n - 1, side = seat.side;
    for (let j = 0; j < 120 && works[2].length < (j < 60 ? MAX.water : 5); j++) {                // the second time round a machine may do without a mill house
      yield; const i = j % 60, s = (i & 1 ? 1 : -1) * (15 + (i >> 1) * 7), u = seat.u + s / len * M; if (u < .1 || u > M - .1) continue; land.along(seat.reach, u, C); foot(S, C, p2); const x = p2[0], z = p2[1]; let tx = C[3] * S.X[0] + C[4] * S.X[1] + C[5] * S.X[2], tz = C[3] * S.Z[0] + C[4] * S.Z[1] + C[5] * S.Z[2]; const l = hypot(tx, tz); tx /= l; tz /= l;
      // n: from the water to the town. Left of the flow, seen from above, for side 1
      let nx = tz, nz = -tx; { const h = C[7] + 12, a = at(S, x + nx * h, z + nz * h, []), q = [C[1] * C[5] - C[2] * C[4], C[2] * C[3] - C[0] * C[5], C[0] * C[4] - C[1] * C[3]]; if (((a[0] - C[0]) * q[0] + (a[1] - C[1]) * q[1] + (a[2] - C[2]) * q[2]) * side < 0) { nx = -nx; nz = -nz; } }
      const half = C[7], level = C[6], px = x + nx * (half + 10), pz = z + nz * (half + 10), w = S.water(px, pz); if (w.kind || abs(w.bank - 10) > 1.2 || !S.dry(px, pz, 8) || hypot(px, pz) > 205 || decks.some(d => hypot(d[0] - x, d[1] - z) < 24 + half)) continue;
      const yaw = atan2(nz, -nx), yard = ring(px, pz, YARD).map(b => ({ ...b, yard: true })), strip = box(x + nx * (half + 4), z + nz * (half + 4), yaw, 9, 9); if (yard.some(b => hard(b)) || hard(strip) || hypot(px, pz) < SQ + YARD + 1) continue; const up = S.floor(box(px, pz, yaw, YARD * .7, YARD * .7), 3, 2.4); if (up !== up) continue;
      // the mill: its wheel (local +x) over the water, up or down the river from the machine
      let mill = null; for (const f of R() < .5 ? [1, -1] : [-1, 1]) {
        land.along(seat.reach, min(M, max(0, u + f * 14.4 / len * M)), C); foot(S, C, p2); let ex = C[3] * S.X[0] + C[4] * S.X[1] + C[5] * S.X[2], ez = C[3] * S.Z[0] + C[4] * S.Z[1] + C[5] * S.Z[2]; const e = hypot(ex, ez); ex /= e; ez /= e; let mx = ez, mz = -ex; if (mx * nx + mz * nz < 0) { mx = -mx; mz = -mz; } const X = p2[0] + mx * (C[7] + 1.3), Z = p2[1] + mz * (C[7] + 1.3), a = atan2(mz, -mx), b = boxOf('mill', X, Z, a, 1), wheel = S.water(X - mx * 2.1, Z - mz * 2.1); if (!wheel.kind || wheel.bank > -.3) continue;
        const wall = box(X + mx * 3.2, Z + mz * 3.2, a, 3.6, 4.2), h = S.floor(wall, -.6, 2.4); if (h !== h || hard(b, .3) || yard.some(y => meets(y, b)) || meets(strip, b)) continue; mill = { X, Z, a, b, up: C[6] + .62 }; break;
      } if (!mill && j < 60) continue;
      const k = works[2].length, wk = { x: px, z: pz, yaw, up: S.water(px, pz).height, r: YARD, i: k, level, half, gate: [px + nx * (YARD + 1), pz + nz * (YARD + 1)] }; works[2].push(wk); for (const q of yard) B.add({ ...q, work: wk }); B.add({ ...strip, work: wk, dock: true }); if (mill) { B.add({ ...mill.b, work: wk }); put('mill', mill.X, mill.Z, mill.a, 1, .96 + R() * .1, 2, k, mill.up); } lay('yard', px + nx, pz + nz, yaw, 17, 18, 2, k);
    }
    // a weir below the lowest mill, where the river can be spanned
    for (let i = 0; i < 12; i++) { const u = seat.u + (150 + i * 12) / len * M; if (u > M - .5) break; land.along(seat.reach, u, C); if (C[7] > 14) break; foot(S, C, p2); if (hypot(...p2) > 330 || hard(box(p2[0], p2[1], 0, C[7] + 6, C[7] + 6))) continue; put('weir', p2[0], p2[1], atan2(-(-(C[3] * S.X[0] + C[4] * S.X[1] + C[5] * S.X[2])), C[3] * S.Z[0] + C[4] * S.Z[1] + C[5] * S.Z[2]), C[7] * 2 + 2, 1, 2, 2, C[6]); break; }
  }
  // ---- a footpath from every work to the hearth ----------------------------------------------------------------------------------------------
  // It is laid the way people walk: the shortest to the hearth, across the open or on by what is trodden already. The yards that may come later are
  // chosen after it and keep off it. It begins well inside the yard, where the earth is bare.
  const IN = 6.2, TROD = .75, first = N.x.length, closed = new Set(), mine = w => o => !o.by && !o.street && !(o.work === w && o.yard);           // TROD: a metre on a street against one through the grass; first: places from here on are of paths, too narrow for a cart road; closed: places in a yard, for nobody else's path
  const KING = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]], KNIGHT = [...KING, [-2, -1], [-2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, -1], [2, 1]];          // to where a step goes: a wagon takes a slope aslant
  /** Cheapest way over the survey's points from a spot to the hearth: list of [x, z] and the place of the streets where it comes out. */
  function* seek(x, z, me, half, from, how) {
    const g = new Map(), back = new Map(), h = new Heap(), done = new Set(), { trod, hill, wagon } = how, key = (i, j) => j * SIDE + i, i0 = round(x / Q + HALF), j0 = round(z / Q + HALF), shut = mine(me), END = -1; let end = null, best = 1e9;
    const join = (k, X, Z, c, r) => { N.around(X, Z, r, (m, d) => { const all = c + d + trod(m); if (all < best && !closed.has(m) && (half < 1.5 || m < first) && !N.deck[m] && N.next[m].length && N.d[m] < 1e8 && !B.hit(along(X, Z, N.x[m], N.z[m], half), 0, shut) && dry(X, Z, N.x[m], N.z[m], d)) { best = all; end = [k, m]; } }); };
    const dry = (a, b, c, d, l) => { const n = Math.ceil(l / 5); for (let i = 1; i < n; i++) if (!S.dry(a + (c - a) * i / n, b + (d - b) * i / n, 7)) return false; return true; };
    const step = (k, X, Z, c, I, J) => { const e = key(I, J), U = (I - HALF) * Q, V = (J - HALF) * Q; if (done.has(e) || I < 1 || J < 1 || I > SIDE - 2 || J > SIDE - 2 || hypot(U - me.x, V - me.z) < me.r + 1.6 || !S.dry(U, V, 8)) return; const l = hypot(U - X, V - Z), s = abs(S.high(U, V) - S.high(X, Z)) / l, d = c + l * (1 + (s / hill) ** 2 + .1 * hash(I, J, uid) + (wagon ? tooSteep(s) : 0)); if (d < (g.get(e) ?? 1e9) && !B.hit(along(X, Z, U, V, half), 0, shut)) { g.set(e, d); back.set(e, k); h.push(d + hypot(U, V) * TROD, e); } };
    join(END, x, z, 0, from ? 14 : 34); yield; for (let a = -3; a <= 3; a++, yield) for (let b = -3; b <= 3; b++) if (hypot(a, b) < 3.2) step(END, x, z, 0, i0 + a, j0 + b);
    for (let n = 0; h.size && n < 5000; n++) { if (n % 24 === 23) yield; const k = h.pop(); if (done.has(k)) continue; done.add(k); const i = k % SIDE, j = (k - i) / SIDE, X = (i - HALF) * Q, Z = (j - HALF) * Q, c = g.get(k); if (c + hypot(X, Z) * TROD > best) break; join(k, X, Z, c, 13); for (const [a, b] of wagon ? KNIGHT : KING) step(k, X, Z, c, i + a, j + b); }
    if (!end) return null; const out = [[N.x[end[1]], N.z[end[1]]]]; for (let k = end[0]; k !== END; k = back.get(k)) { const i = k % SIDE; out.push([(i - HALF) * Q, ((k - i) / SIDE - HALF) * Q]); } out.push([x, z]); return { line: out.reverse(), place: end[1] };
  }
  // How a way is looked for. trod: what it costs to go on to the hearth from a place of the streets; hill: the slope at which a metre through the grass counts double.
  // Usually a street is a street, however it runs. But one that climbs the wall of the valley is no way for a wagon, and one that swings round half the town is none for anybody: where that is
  // what comes out, the slope of the streets counts as that of the grass does, or a metre on them as much as any other, and a steeper meadow is taken for a shorter way.
  const tooSteep = s => 400 * max(0, s - .22), climb = new Map([[0, 0]]), climbing = m => { let c = climb.get(m); if (c === undefined) { const a = N.from[m], l = hypot(N.x[m] - N.x[a], N.z[m] - N.z[a]) || 1e-6; climb.set(m, c = climbing(a) + l * TROD * (1 + ((N.up[m] - N.up[a]) / l / .08) ** 2 + tooSteep(abs(N.up[m] - N.up[a]) / l))); } return c; };
  const usual = { trod: m => TROD * N.d[m], hill: .08 }, OTHERS = [{ trod: climbing, hill: .08 }, { trod: climbing, hill: .13 }, { trod: m => N.d[m], hill: .2 }];
  const soften = (l, most) => { const o = [l[0]]; for (let i = 1; i < l.length; i++) { const [a, b] = l[i - 1], [c, d] = l[i], k = min(.3, most / (hypot(c - a, d - b) || 1)); if (i > 1) o.push([a + (c - a) * k, b + (d - b) * k]); if (i < l.length - 1) o.push([c - (c - a) * k, d - (d - b) * k]); } o.push(l.at(-1)); return o; };
  /** Straight where one can walk straight. */
  const taut = function* (l, me, half, { hill, wagon }) {
    const shut = mine(me), cost = (a, b) => { const d = hypot(b[0] - a[0], b[1] - a[1]), n = max(1, Math.ceil(d / 7)); let h = S.high(...a), c = 0; if (B.hit(along(...a, ...b, half), 0, shut)) return 1e6; for (let i = 1; i <= n; i++) { const x = a[0] + (b[0] - a[0]) * i / n, z = a[1] + (b[1] - a[1]) * i / n; if (!S.dry(x, z, 7)) return 1e6; const u = S.high(x, z); const s = abs(u - h) / (d / n); c += d / n * (1 + (s / hill) ** 2 + (wagon ? tooSteep(s) : 0)); h = u; } return c; };
    const best = [0], from = [0]; for (let j = 1; j < l.length; j++) { best[j] = best[j - 1] + cost(l[j - 1], l[j]) + 4; from[j] = j - 1; yield; for (let i = max(0, j - 14); i < j - 1; i++) { const c = best[i] + cost(l[i], l[j]) + 4; if (c < best[j]) { best[j] = c; from[j] = i; } if (i % 4 === 3) yield; } }
    const o = []; for (let j = l.length - 1; ; j = from[j]) { o.push(l[j]); if (!j) break; } o.reverse();
    // its corners wide and round, where there is room
    for (const cut of [26, 12, 5]) { let q = o; for (let t = 0; t < 3; t++) q = soften(q, cut / (1 + t)); q = q.flatMap((p, i) => { if (!i) return [p]; const a = q[i - 1], n = max(1, round(hypot(p[0] - a[0], p[1] - a[1]) / 9)); return Array.from({ length: n }, (_, k) => [a[0] + (p[0] - a[0]) * (k + 1) / n, a[1] + (p[1] - a[1]) * (k + 1) / n]); }); let ok = true; for (let i = 1; i < q.length && ok; i++) { ok = S.dry(...q[i], 6) && !B.hit(along(...q[i - 1], ...q[i], half - .2), 0, shut); if (i % 6 === 5) yield; } if (ok) return q; } return wagon ? o.flatMap((p, i) => { if (!i) return [p]; const a = o[i - 1], n = max(1, round(hypot(p[0] - a[0], p[1] - a[1]) / 9)); return Array.from({ length: n }, (_, k) => [a[0] + (p[0] - a[0]) * (k + 1) / n, a[1] + (p[1] - a[1]) * (k + 1) / n]); }) : o;          // a wagon's corners stay where they are when the line is smoothed
  };
  /** Where the line from a yard's middle outwards passes the distance r. */
  const leave = (l, w, r) => { for (let i = 1; i < l.length; i++) { const [a, b] = l[i - 1], [c, d] = l[i], p = hypot(a - w.x, b - w.z), q = hypot(c - w.x, d - w.z); if (q >= r) { const t = (r - p) / (q - p || 1); return [i, [a + (c - a) * t, b + (d - b) * t]]; } } return null; };
  const find = function* (w, half, deep, how = usual) { const r = yield* seek(...(deep ? w.gate : w.level === undefined ? [w.x, w.z] : [w.x + (w.gate[0] - w.x) * .56, w.z + (w.gate[1] - w.z) * .56]), w, half, deep, how); if (r && r.line.length > 2) r.line = yield* taut(r.line, w, half, how); return r; };
  /** How steep a line is at its steepest, over some eight metres. */
  const steepest = l => { let h = null, m = 0, go = 0; for (let i = 0; i < l.length; i++) { const [x, z] = l[i], u = S.water(x, z).height, d = i ? hypot(x - l[i - 1][0], z - l[i - 1][1]) : 0, n = Math.ceil(d / 8); if (i) { let v = h; for (let k = 1; k <= n; k++) { const t = k / n, y = k === n ? u : S.water(l[i - 1][0] + (x - l[i - 1][0]) * t, l[i - 1][1] + (z - l[i - 1][1]) * t).height; go += d / n; if (go >= 5) { m = max(m, abs(y - v) / go); v = y; go = 0; } } } h = u; go = 0; } return m; };
  /** What is wrong with a way, as it will be drawn: on over the streets to the hearth, its corners smoothed. 0 for nothing. It goes far round, from wherever it can be seen; or, for a wagon, it is steep somewhere or turns back at a point. */
  const fault = ({ line, place }, wagon) => {
    let p = [line[0]]; for (let i = 1; i < line.length - 1; i++) if (hypot(line[i][0] - p.at(-1)[0], line[i][1] - p.at(-1)[1]) > 4 && hypot(line[i][0] - line.at(-1)[0], line[i][1] - line.at(-1)[1]) > 3) p.push(line[i]); const own = p.length; for (let m = place; m >= 0; m = N.from[m]) p.push([N.x[m], N.z[m]]);
    for (let t = 0; t < 3; t++) p = p.map((q, i) => i && i < p.length - 1 ? [(p[i - 1][0] + 2 * q[0] + p[i + 1][0]) / 4, (p[i - 1][1] + 2 * q[1] + p[i + 1][1]) / 4] : q);
    const [x, z] = p[0]; let l = 0, far = 0, steep = 0, sharp = 0, u = wagon ? S.water(x, z).height : 0;
    for (let i = 1; i < p.length; i++) {
      const [a, b] = p[i - 1], [c, d] = p[i], k = hypot(c - a, d - b); l += k; if (l > 45 && i >= own && hypot(c, d) > 14) far = max(far, l / hypot(c - x, d - z));
      if (wagon) { const v = S.water(c, d).height; if (k > 3) steep = max(steep, abs(v - u) / k); u = v; if (i <= own && i < p.length - 1) { const [e, f] = p[i + 1]; sharp = max(sharp, abs(turnTo(atan2(f - d, e - c) - atan2(d - b, c - a)))); } }
    } return max(0, far - 1.7) + 4 * max(0, steep - .3) + max(0, sharp - 1.55);
  };
  /** The usual way, or where that is a bad one the best of the others. */
  const good = function* (w, half, deep) { const k = deep && 1 - 16 / hypot(w.x - w.gate[0], w.z - w.gate[1]), inside = r => { if (deep) r.line.unshift([w.gate[0] + (w.x - w.gate[0]) * k, w.gate[1] + (w.z - w.gate[1]) * k]); return r; }; let r = yield* find(w, half, deep); if (!r) return r; let bad = fault(inside(r), deep); yield; for (const how of OTHERS) { if (!bad) break; const q = yield* find(w, half, deep, { ...how, wagon: deep }), b = q ? fault(inside(q), deep) : 1e9; yield; if (b < bad) { r = q; bad = b; } } r.bad = bad; return r; };
  /** From a yard to the streets. At the water it leaves by the land side: the bank is the dock's. Where a street runs right by the yard, the way ends on it before it is out of the yard. */
  const link = function* (w, cat, index, kind, found = null) {
    const half = WIDTH[kind] / 2 + .6, deep = cat === CAT.pit, r = found || (yield* good(w, half, deep)); if (!r) return; const { place } = r; let line = r.line;
    if (!deep) { const a = leave(line, w, IN), out = leave(line, w, YARD + 1) || [line.length, line.at(-1)]; if (!a) return; w.gate = out[1]; line = [a[1], out[1], ...line.slice(out[0])]; }
    const shut = mine(w), at = [N.add(...line[0])]; for (let i = 1; i < line.length - 1; i++) if (i === 1 || hypot(line[i][0] - N.x[at.at(-1)], line[i][1] - N.z[at.at(-1)]) > 4 && hypot(line[i][0] - line.at(-1)[0], line[i][1] - line.at(-1)[1]) > 3 || B.hit(along(N.x[at.at(-1)], N.z[at.at(-1)], ...line[i + 1], half - .3), 0, shut)) at.push(N.add(...line[i])); at.push(place);
    at.reverse(); N.trace(at); if (!deep) closed.add(at.at(-1)).add(at.at(-2)); const s = N.street(at, kind, { cat, index, trail: true, work: w }); segments(s); yield;
  };
  const linkAll = function* (c) { for (const w of works[c]) yield* link(w, c, w.i, 'path'); };
  yield* linkAll(2);
  // sheds and furnaces stand by the streets; what smokes keeps farther from the hearth, and to one side
  const smoke = R() * 2 * PI, wish = function* (cat, kind, first, step, most, side) {
    if (side) for (let i = 0; i < fronts.length; i++) { const p = fronts[i]; p.lee = side * (1 - cos(atan2(p.z, p.x) - smoke)); if (i % 400 === 399) yield; }
    const cost = (p, i) => abs(p.d - first - i * step) + 14 * p.lie + (side && p.lee) + (p.order === 0 ? 8 : 0), off = new Set();
    for (let i = 0, tries = 0; i < most && tries < 260; tries++) { yield; let best = null, bs = 1e9; for (const p of fronts) if (!off.has(p)) { const c = cost(p, i); if (c < bs) { bs = c; best = p; } } if (!best) break; off.add(best); yield; const e = best.half + 1.2 + YARD, w = site(cat, best.x + best.nx * e, best.z + best.nz * e, facing(best.nx, best.nz), kind, 9); if (w) i++; }
  };
  yield* wish(CAT.crew, 'shed', 44, 26, MAX.crew, 0); yield* wish(CAT.fire, 'furnace', 82, 22, MAX.fire, 40); if (!works[2].length) { yield* wish(CAT.water, 'shed', 60, 26, 3, 0); yield* linkAll(2); } yield* linkAll(5); yield* linkAll(4);
  { // windmills on the open heights
    const spots = []; for (let i = 0; i < 90; i++) { const a = R() * 2 * PI, d = 105 + 190 * sqrt(R()), x = cos(a) * d, z = sin(a) * d; if (i % 20 === 19) yield; if (!S.dry(x, z, 24)) continue; spots.push([S.high(x, z) - S.high(0, 0) - d * .02 + 2 * hash(uid, i, 5), x, z]); } spots.sort((a, b) => b[0] - a[0]);
    for (const [, x, z] of spots) { if (works[3].length >= MAX.wind) break; yield; if (works[3].some(w => hypot(w.x - x, w.z - z) < 42)) continue; site(CAT.wind, x, z, atan2(-x, -z) + (R() - .5) * .8, 'windmill', 16, { fore: 0 }); }
    yield* linkAll(3);
  }
  // the pit, up the slope and well away from the hearth
  // the ore wagon must get there: of the good places the first with level ground for the winding gear and a way that is not steep
  let pit = null, pits = []; const spotAt = (a, d, luck) => { const x = cos(a) * d, z = sin(a) * d; if (!S.dry(x, z, 55) || ![0, 1, 2, 3, 4, 5].every(k => S.dry(x + cos(k * PI / 3) * 44, z + sin(k * PI / 3) * 44, 16))) return; const g = S.slope(x, z, 30).g, s = S.high(x, z) - g * 60 - 400 * max(0, g - .1) + 3 * luck(); if (!hard(box(x, z, 0, 46, 46)) && !hard(box(x, z, PI / 4, 46, 46))) { const l = hypot(x, z); pits.push({ s, x, z, r: 42, gate: [x * (1 - 40 / l), z * (1 - 40 / l)] }); } }; for (let i = 0; i < 64; i++) { yield; const a = R() * 2 * PI; spotAt(a, 255 + R() * 110, R); }
  let way = null, worst = 1e9; for (const least of [2, 1, 0]) {
    // no good way to any of them: all round once more, at other spots, and there two of the winding gear or one
    if (least ? pit : !pit || !way.bad) continue; if (!least) { pits = []; for (let i = 0; i < 128; i++) { yield; spotAt(hash(uid, i, 96) * 2 * PI, 240 + 135 * hash(uid, i, 97), () => hash(uid, i, 98)); } } pits.sort((a, b) => b.s - a.s);
    for (let i = 0; i < pits.length && (i < 20 || way?.bad); i++) {
      const p = pits[i]; if (!least && !way.bad) break;
      const h = atan2(-p.z, -p.x), gear = []; let bg = 1e9; for (const a of [0, .5, -.5, 1, -1]) { const u = cos(h + a), v = sin(h + a), g = abs(S.high(p.x + u * 42, p.z + v * 42) - S.high(p.x + u * 16, p.z + v * 16)) + abs(a) * 1.5; if (g < bg) { bg = g; p.gate = [p.x + u * 40, p.z + v * 40]; } } const lane = p.lane = along(p.x, p.z, ...p.gate, 2);          // in by the side where it climbs least
      for (const [size, turn, r, a0] of [[1, 0, 30, .7], [.85, 1, 33, -1.6]]) for (const a of [0, .25, -.25, .5, -.5, .8, -.8, 1.1, .12, -.12, .38, -.38, .65, -.65, .95, -.95, 1.25]) { const x = p.x + cos(h + a0 + a) * r, z = p.z + sin(h + a0 + a) * r, up = S.floor(boxOf('headframe', x, z, h + turn, size), 7, 1.5); if (up === up && !S.sunk(x, z, up) && !meets(boxOf('headframe', x, z, h + turn, size), lane, .5) && !gear.some(g => hypot(g[0] - x, g[1] - z) < 16)) { gear.push([x, z, h + turn, size, up]); break; } } yield;
      if (gear.length < (least || 1)) continue; const boxes = [0, PI / 4].map(t => box(p.x, p.z, t, 40, 40, { work: p, yard: true })), r = yield* good(p, WIDTH.lane / 2 + .6, true); if (!r) continue; const g = r.bad + steepest(r.line); yield;
      if (g < worst) { worst = g; pit = p; way = r; pit.gear = gear; pit.boxes = boxes; } if (g < .2) break;
    }
  }
  if (pit) {
    const { gear, lane } = pit; delete pit.lane; for (const b of pit.boxes) B.add(b); delete pit.gear; delete pit.boxes; delete pit.s; for (let i = 0; i < 3; i++) lay('pit', pit.x + (R() - .5) * 5 * i, pit.z + (R() - .5) * 5 * i, R() * PI, 42 + i * 14, 36 + i * 11, CAT.pit, i);
    const h = atan2(-pit.z, -pit.x); gear.forEach(([x, z, yaw, size, up], i) => put('headframe', x, z, yaw, size, size, CAT.pit, i * 1.5, up)); for (let i = 0; i < 6; i++) { const a = h + 1.5 + i * .62, x = pit.x + cos(a) * 37, z = pit.z + sin(a) * 37, y = R() * PI, size = .7 + R() * .5; if (!meets(boxOf('heap', x, z, y, size), lane, .3)) put('heap', x, z, y, size, .7 + R() * .5, CAT.pit, i * .45); }
    yield* link(pit, CAT.pit, 0, 'lane', way);
  }
  // ---- houses: round the square first, then along the streets, near before far --------------------------------------------------------------------
  // where so many find no room, small ones are fitted in between at last
  for (const tight of [0, 1, 2]) for (const l of lots) {
    if (home >= (tight ? 150 : MAX.home)) break; yield; if (home === 3 && hall) home++; const isStore = store < MAX.store && home >= store * 12 + 6, r = R(), close = smooth(170, 30, l.s), gap = tight ? .5 : .7 + (1 - close) * 3.4 * R(), kind = isStore ? 'store' : tight ? 'hut' : r < .34 - .2 * close + home / 900 ? 'hut' : r < .80 ? 'gable' : 'hip', size = isStore ? .9 + R() * .14 : tight ? .92 - tight * .06 : .84 + R() * .22; homesFor = isStore ? min(home - 1, store * 12 + 5) : home;
    const h = stand(l, kind, size, gap, isStore ? CAT.store : CAT.home, isStore ? store : home); if (!h) continue; reach = max(reach, hypot(h.x, h.z)); if (isStore) { store++; continue; }
    far[home] = reach; gardens.push([h, home]); home++;
  }
  for (let i = 1; i <= MAX.home; i++) far[i] = max(far[i], far[i - 1]);
  // ---- from how many homes on each stretch of street is there -------------------------------------------------------------------------------------
  // A street goes as far as the last house needs it. There it narrows and turns to the door as a path: no street ends in the grass. want: homes a place needs;
  // `on` of a stretch: the first house beyond it; `go`, the fifth number of a point: from how many homes on another street goes on from there, so that it need not narrow.
  yield; const D = N.d, order = Array.from(D.keys()).sort((a, b) => D[b] - D[a]), want = new Float64Array(D.length).fill(1e9); for (const [p, n] of needs) want[p] = min(want[p], n); for (const a of order) if (N.from[a] >= 0) want[N.from[a]] = min(want[N.from[a]], want[a]); yield;
  const through = (a, b) => N.from[b] === a ? want[b] : N.from[a] === b ? want[a] : max(want[a], want[b]) + 8, on = (a, b) => { const v = min(through(a, b), used.get(edge(a, b)) ?? 1e9); return v > 1e8 ? 1e9 : v; }, streets = [], born = [];
  const pt = (n, o) => [N.x[n], N.z[n], N.up[n], o], APART = 6;
  /** One piece of street, its places from the hearth's end outwards. */
  const runOut = function* (s, at) {
    const go = [0]; for (let i = 1; i < at.length; i++) go.push(go[i - 1] + hypot(N.x[at[i]] - N.x[at[i - 1]], N.z[at[i]] - N.z[at[i - 1]])); const l = at.map((n, i) => ({ s: go[i], n, o: i ? through(at[i - 1], n) : 0 })), ends = [], houses = [];
    const spot = (d, o = [0, 0, 0, 0, 0]) => { let i = 1; while (i < at.length - 1 && go[i] < d) i++; const a = at[i - 1], b = at[i], len = go[i] - go[i - 1], t = max(0, min(1, (d - go[i - 1]) / (len || 1))); o[0] = N.x[a] + (N.x[b] - N.x[a]) * t; o[1] = N.z[a] + (N.z[b] - N.z[a]) * t; o[2] = N.up[a] + (N.up[b] - N.up[a]) * t; o[3] = (N.x[b] - N.x[a]) / (len || 1); o[4] = (N.z[b] - N.z[a]) / (len || 1); return o; };
    for (let i = 1; i < at.length; i++) for (const h of feet.get(edge(at[i - 1], at[i])) || []) houses.push({ h, s: go[i - 1] + max(0, h.t * (go[i] - go[i - 1]) - 4.5) });
    houses.sort((a, b) => a.h.n - b.h.n); yield; for (const { h, s: d } of houses) {
      let reach = 0; for (const p of l) if (p.o <= h.n) reach = max(reach, p.s); for (const p of ends) reach = max(reach, p.s); let e = d; if (d > reach) { if (d - reach < APART) e = reach; else ends.push({ s: d, o: h.n }); }
      const [x, z, , tx, tz] = spot(e), u = sin(h.yaw), v = cos(h.yaw), X = h.x + u * (h.door + .3), Z = h.z + v * (h.door + .3), f = hypot(X - x, Z - z), k = min(f * .45, 5), q = min(f * .4, 2.2), n = max(3, Math.ceil(f / 2)), c = []; for (let i = 0; i <= n; i++) { const t = i / n, w = 1 - t, A = w * w * w, F = 3 * w * w * t, C = 3 * w * t * t, E = t * t * t; c.push([A * x + F * (x + tx * k) + C * (X + u * q) + E * X, A * z + F * (z + tz * k) + C * (Z + v * q) + E * Z]); } c.push([X - u, Z - v]); step(h.cat, h.index, c); yield;
    }
    // where it can end, and the places between, but none so near before an end that it had no room to narrow
    const m = [...l.filter((p, i) => !i || i === l.length - 1 || !ends.some(e => p.s < e.s && e.s - p.s < APART - .5 || p.s >= e.s && p.s - e.s < 3) || others(p.n, at[i - 1], at[i + 1]) < 1e8), ...ends].sort((a, b) => a.s - b.s); for (let i = m.length - 2; i > 0; i--) m[i].o = min(m[i].o, m[i + 1].o); while (m.length && m.at(-1).o > 1e8) m.pop(); if (m.length < 2) return;
    born.push(s.born ?? 0); streets.push({ kind: s.kind, cat: s.cat, width: WIDTH[s.kind], pts: m.map((p, i) => { const q = spot(p.s); return [q[0], q[1], p.n === undefined ? S.water(q[0], q[1]).height : q[2], p.o, p.n === undefined ? 1e9 : others(p.n, i ? at[at.indexOf(p.n) - 1] : -1, at[at.indexOf(p.n) + 1])]; }) });
  };
  /** From how many homes on some other street than the one from a to b leaves this place. */
  const others = (p, a, b) => { let v = 1e9; for (const [c] of N.next[p]) if (c !== a && c !== b && c < first) v = min(v, N.from[p] === c ? want[p] : N.from[c] === p || D[p] <= D[c] ? on(p, c) : through(p, c)); return v; };
  for (const s of N.streets) { if (s.trail || s.landing) continue; let run = null, way = 0; const flush = function* () { if (run) yield* runOut(s, way < 0 ? run.reverse() : run); run = null; }; for (let i = 1; i < s.at.length; i++) { const a = s.at[i - 1], b = s.at[i], w = N.from[b] === a ? 1 : N.from[a] === b ? -1 : D[a] < D[b] ? 2 : -2; if (on(a, b) > 1e8) { yield* flush(); continue; } if (run && (w !== way || abs(w) === 2)) yield* flush(); way = w; (run ||= [a]).push(b); } yield* flush(); }
  // Only now is it known which streets are seen together, and so where two run side by side with a strip of grass between: a third that came between or across may not be there until later, and one that has a new
  // neighbour on each stretch had none for long when they were laid. Then the youngest lane of them was one too many, and the town is laid without it. Rare: one town in forty.
  const spare = yield* strip(streets, born); if (spare && without.size < 8) return yield* layTown(land, number, uid, ways, new Set([...without, spare]));
  for (const [h, i] of gardens) {
    yield; const c = cos(h.yaw), s = sin(h.yaw), deep = 9 + R() * 7, wide = h.b.u * 2 + 1.5 + R() * 2.5; for (const d of [deep, 6]) { const o = -(h.b.v + .9 + d / 2), x = h.b.x + s * o, z = h.b.z + c * o, b = box(x, z, h.yaw, wide / 2, d / 2); if (hard(b, .3) || !S.dry(x, z, 9)) continue; B.add({ ...b, house: i, home: true, green: true }); lay('green', x, z, h.yaw, wide, d, CAT.home, i); break; }
    const u = R(), k = u < .22 ? 'pile' : u < .4 ? 'stack' : u < .7 ? 'bush' : null, e = (R() < .5 ? 1 : -1) * (h.b.u + 2.2), g = (R() - .5) * 3, x = h.b.x + c * e + s * g, z = h.b.z - s * e + c * g; if (k) { const y = R() * 6, z1 = .75 + R() * .3, b = boxOf(k, x, z, y, z1); if (!hard(b, .5) && S.dry(x, z, 6)) { B.add({ ...b, house: i + 2, home: true }); put(k, x, z, y, z1, .85 + R() * .3, CAT.home, i + 2); } }
  }
  // ---- what lies about in the yards: a little at the side always, and in the middle what is drawn there while no machine is ---------------------------
  const idle = [], STUFF = { 2: ['pile', 'stack', 'pile'], 3: ['stack', 'pile', 'stack'], 4: ['heap', 'pile', 'heap'], 5: ['pile', 'heap', 'stack'] }, big = k => k === 'heap' ? .30 + R() * .1 : k === 'pile' ? .95 + R() * .25 : .8 + R() * .2;
  for (const c of [2, 3, 4, 5]) for (const w of works[c]) {
    yield; const C = cos(w.yaw), Z = sin(w.yaw), spot = (a, b) => [w.x + C * a + Z * b, w.z - Z * a + C * b], wet = w.level !== undefined; let n = 0;
    const side = (wet ? [[-7.3, 6.4], [-7.3, -6.4], [-7.6, 3], [-7.6, -3], [-7.6, 0], [-3.4, 8], [-3.4, -8], [-5.9, 7.4], [-5.9, -7.4], [-6.9, 1.6], [-6.9, -1.6], [-6.7, 4.6], [-6.7, -4.6]] : [[7.2, 6.4], [-7.2, 6.4], [7.2, -6.4], [-7.2, -6.4], [7.8, 1], [-7.8, -1], [1, -7.6]]).map(p => [hash(uid, dice++, 72), ...p]).sort((a, b) => a[0] - b[0]);
    for (const tight of [0, 1]) for (const [, a, b] of side) { if (n >= 2 - tight) break; if (!tight && hypot(a, b) < 7.8) continue; const k = tight ? 'pile' : STUFF[c][n], [x, z] = spot(a, b), y = w.yaw + (R() - .5) * .7 + (abs(a) > 6.2 ? PI / 2 : 0), size = big(k) - tight * .15, q = boxOf(k, x, z, y, size); if (B.hit(q, .35 - tight * .3, o => o.work !== w || !o.yard) || !S.dry(x, z, 4)) continue; B.add({ ...q, work: w, aside: true }); put(k, x, z, y, size, k === 'heap' ? size * 1.1 : .85 + R() * .3, c, w.i); n++; }
    n = 0; for (let t = 0, a = R() * 6.3; t < 40 && n < 3; t++, a += 2.1) { const k = STUFF[c][n], size = big(k) * 1.12, [x, z] = spot(cos(a) * (2.7 + t * .05) - (wet ? 2.6 : 0), sin(a) * (2.7 + t * .05)), y = R() * 6.3, q = boxOf(k, x, z, y, size); if (B.hit(q, .3, o => o.work !== w || !o.yard && !o.dock) || idle.some(o => o[6] === c && o[7] === w.i && meets(o[10], q, .3))) continue; idle.push([k, x, z, y, size, k === 'heap' ? size * 1.15 : .9 + R() * .3, c, w.i, R(), S.water(x, z).height, q]); n++; }
  } for (const i of idle) i.length = 10;
  // the well and the stalls, off the ways over the square
  const open = b => !B.hit(b, .25, o => !o.square);
  { let n = 0; const got = []; for (let i = 0; i < 80 && n < 9; i++) { if (i % 8 === 7) yield; const a = i * 2.39996 + uid, d = n ? 9.4 + R() * 1.6 : 4.5 + i * .12, x = cos(a) * d, z = sin(a) * d; const yaw = n ? atan2(-x, -z) : i; if (!open(boxOf(n ? 'stall' : 'well', x, z, yaw, 1)) || got.some(g => hypot(g[0] - x, g[1] - z) < 4.6)) continue; got.push([x, z]); B.add(boxOf(n ? 'stall' : 'well', x, z, yaw, 1, { thing: true })); if (n) put('stall', x, z, yaw, 1, 1, CAT.home, 10 + n * 8); else put('well', x, z, yaw, 1, 1, CAT.home, 1); n++; } }

  // ---- the paths of works and to the water ------------------------------------------------------------------------------------------------------------
  for (const s of N.streets) {
    yield; if (!s.trail && !s.landing) continue;
      let at = s.at; if (s.trail) { const more = []; for (let a = at[0]; a > 0; a = N.from[a]) more.push(a); if (more.length) { const e = N.from[more.at(-1)], l = e >= 0 ? [e, ...more] : more; for (let i = 1; i < l.length; i++) B.add(along(N.x[l[i - 1]], N.z[l[i - 1]], N.x[l[i]], N.z[l[i]], WIDTH[s.kind] / 2, { early: true })); at = [...(e >= 0 ? [e] : []), ...more.reverse(), ...at.slice(1)]; } }          // on along the street, all the way to the hearth: how much of that is there hangs on the houses, and one may stand alone with its works
      let l = at.map(n => pt(n, s.landing ? 2 : s.index)); if (s.trail) for (let t = 0; t < 3; t++) for (let i = 1; i < l.length - 1; i++) { if (i % 12 === 11) yield; if (N.deck[at[i]]) continue; const p = l[i], x = (l[i - 1][0] + 2 * p[0] + l[i + 1][0]) / 4, z = (l[i - 1][1] + 2 * p[1] + l[i + 1][1]) / 4; if (hypot(x - p[0], z - p[1]) > .15 && S.dry(x, z, 5) && !B.hit(along(l[i - 1][0], l[i - 1][1], x, z, s.half), 0, o => !o.street && !o.by && !o.square && !o.early && !o.step && !(o.work === s.work && o.yard)) && !B.hit(along(x, z, l[i + 1][0], l[i + 1][1], s.half), 0, o => !o.street && !o.by && !o.square && !o.early && !o.step && !(o.work === s.work && o.yard))) l[i] = [x, z, S.water(x, z).height, p[3]]; }
      if (s.trail) for (let i = 1; i < l.length; i++) B.add(along(l[i - 1][0], l[i - 1][1], l[i][0], l[i][1], s.half, { early: true }));
      streets.push({ kind: s.kind, cat: s.cat, width: WIDTH[s.kind], pts: l });
  }
  // the narrow ones first: a street lies over the paths that come out on it
  streets.push(...steps); streets.sort((a, b) => a.width - b.width);

  // ---- fields: blocks of strips along the water or round the hill, each strip by itself on good ground ------------------------------------------------------------
  const shut = (ax, az, bx, bz) => { const m = max(1, Math.ceil(hypot(bx - ax, bz - az) / 5)); for (let i = 0; i <= m; i++) if (!S.open[round((az + (bz - az) * i / m) / Q + HALF) * SIDE + round((ax + (bx - ax) * i / m) / Q + HALF)]) return true; return false; };
  /** Can one walk straight there, dry-shod, from some street? Not where the only way is round a spring. */
  const near = (x, z) => { for (let i = 0; i < N.x.length; i++) if (N.next[i].length && !N.deck[i] && hypot(N.x[i] - x, N.z[i] - z) < 330 && !shut(x, z, N.x[i], N.z[i])) return true; return false; };
  const blocks = [], strips = [], SP = 96; let tilt = R() * PI; if (river) { land.along(seat.reach, seat.u, C); tilt = atan2(C[3] * S.Z[0] + C[4] * S.Z[1] + C[5] * S.Z[2], C[3] * S.X[0] + C[4] * S.X[1] + C[5] * S.X[2]); }
  for (let j = -7; j <= 7; j++) for (let i = -7; i <= 7; i++) { const sh = noise(j * 1.7, uid * .3, 1.5) * 40, u = i * SP + sh, w = (j + .3) * SP, x = u * cos(tilt) - w * sin(tilt), z = u * sin(tilt) + w * cos(tilt), d = hypot(x, z); if (d > 55 && d < EDGE - 50) blocks.push([d * (1 + .2 * hash(uid, i, j + 90)), x, z, i, j, 91]); for (const [p, q] of [[0, 0], [.5, 0], [0, .5], [.5, .5]]) { const u = (i + p) * SP + sh, w = (j + .3 + q) * SP, x = u * cos(tilt) - w * sin(tilt), z = u * sin(tilt) + w * cos(tilt), d = hypot(x, z); if (d > 50 && d < 420) blocks.push([d * 1.1 + 60, x, z, i * 2 + p * 2, j * 2 + q * 2, 46]); } }
  for (const b of blocks) { yield; at(S, b[1], b[2], S.v); b[0] += 70 * max(0, -grove(S.v[0], S.v[1], S.v[2], 60)) + 900 * S.slope(b[1], b[2], 25).g; } blocks.sort((a, b) => a[0] - b[0]);
  for (const [, x, z, i, j, size] of blocks) {
    if (strips.length >= MAX.field) break; const a = tilt + noise(x * .004, z * .004, uid * .7) * .16 + (hash(uid, floor(i), floor(j * 7)) < .42 ? PI / 2 : 0);
    const yaw = -a, c = cos(yaw), s = sin(yaw), n = size < 50 ? 2 : 3 + floor(R() * 2.4), wid = size / n, len = size < 50 ? 60 : size;
    for (let k = 0; k < n; k++) {
      yield; const o = (k - (n - 1) / 2) * wid, sh = (R() - .5) * 3; for (const [l, m] of [[len, 0], [len * .7, len * .15], [len * .7, -len * .15], [len * .45, len * .27], [len * .45, -len * .27]]) {
        const e = sh + m, fx = x + c * e + s * o, fz = z - s * e + c * o, b = box(fx, fz, yaw, l / 2, wid / 2 - 1); if (!FIELD.every(([p, q]) => S.dry(fx + c * b.u * p + s * b.v * q, fz - s * b.u * p + c * b.v * q, 7)) || S.slope(fx, fz, 20).g > .17) continue;
        let stream = false; for (let p = 3; p < l && !stream; p += 6) for (const q of [-.8, 0, .8]) { const X = fx + c * (p - l / 2) + s * b.v * q, Z = fz - s * (p - l / 2) + c * b.v * q, o = S.off(X, Z); if (o < 9 || o < 18 && !S.dry(X, Z, 5)) { stream = true; break; } } if (stream) continue;           // a brook may run between the points looked at
        let until = 1e9, bad = false; B.all(b, 1, o => { if (o.house !== undefined) until = min(until, o.home ? o.house : o.house * 12 + 6); else if (o.street && !o.street.trail && !o.street.landing && o.street.kind === 'lane') until = min(until, on(o.a, o.b)); else bad = true; }); if (bad || until < 8 || !near(fx, fz)) continue;
        B.add({ ...b, field: strips.length }); strips.push([fx, fz, yaw, l, wid - 2, until > 1e8 ? 1e9 : floor(until)]); break;
      } if (strips.length >= MAX.field) break;
    }
  }
  const eaten = new Int16Array(MAX.home + 1); strips.forEach(([x, z, yaw, l, w, until], i) => { lay('field', x, z, yaw, l, w, CAT.field, i, until); for (let h = until + 1; h <= MAX.home; h++) eaten[h]++; }); yield;

  // ---- what others need of it ---------------------------------------------------------------------------------------------------------------------------------------------------------
  const n = N.x.length, walk = { x: Float32Array.from(N.x), z: Float32Array.from(N.z), up: Float32Array.from(N.up), deck: Uint8Array.from(N.deck), start: new Int32Array(n + 1), next: null }, next = []; for (let i = 0; i < n; i++) { if (i % 500 === 499) yield; walk.start[i] = next.length; for (const [b] of N.next[i]) next.push(b); } yield; walk.start[n] = next.length; walk.next = Int32Array.from(next);
  yield; const wet = new Uint8Array(SIDE * SIDE); for (let k = 0; k < wet.length; k++) wet[k] = S.open[k] ? 0 : 1; yield; let wide = 40; for (const p of paint) wide = max(wide, hypot(p[1], p[2]) + hypot(p[4], p[5]) / 2); for (const s of streets) for (const p of s.pts) wide = max(wide, hypot(p[0], p[1])); yield;
  const plan = { uid, seat: number, dir: S.dir, X: S.X, Z: S.Z, up: N.up[0], items, idle, paint, streets, works, pit, doors, walk, wet, far, eaten, homes: home, stores: store, fields: strips.length, wide, shore, hearth: { x: 0, z: 0 }, square: SQ };
  plan.docks = yield* docks(land, uid, seat, plan, FOOT); return plan;                     // where the water machines will stand: {x, z, ..} or null each
}
const FIELD = [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0], [0, 1], [0, -1], [-.5, 1], [.5, 1], [-.5, -1], [.5, -1]];

/** What stands where, for trees and grass that must keep off, and for who walks about. Made in the page from a plan; quick to ask. */
export class Cleared {
  constructor(plan) {
    this.b = new Boxes(); this.p = { x: 0, z: 0, c: 1, s: 0, u: 0, v: 0 }; const B = this.b;
    for (const [k, x, z, yaw, size, , cat, index] of plan.items) if (FOOT[k]) B.add(boxOf(k, x, z, yaw, size, { is: cat === CAT.home || cat === CAT.store ? 'house' : 'works', cat, index, thing: k }));
    for (const [t, x, z, yaw, l, w, cat, index, , , until] of plan.paint) B.add(box(x, z, yaw, l / 2, w / 2, { is: t === 'field' ? 'field' : t === 'green' ? 'garden' : t === 'yard' && cat === CAT.home ? 'street' : 'works', cat, index, until, flat: true }));
    // nothing ever grows where a machine can stand in the bank, nor in a weir
    for (const e of plan.docks || []) if (e) B.add({ ...berth(e), is: 'works', cat: CAT.water, index: -1, flat: true });
    for (const [k, x, z, yaw, size, , cat, index] of plan.items) if (k === 'weir') B.add(box(x, z, yaw, size / 2, 2, { is: 'works', cat, index, flat: true }));
    for (const s of plan.streets) for (let i = 1; i < s.pts.length; i++) { const a = s.pts[i - 1], b = s.pts[i]; B.add(along(a[0], a[1], b[0], b[1], s.width / 2, { is: 'street', cat: s.cat, index: b[3], flat: true })); }
  }
  /** '' where nothing is, else 'house' | 'works' | 'street' | 'garden' | 'field'. counts: how many of each category stand; none: whatever may ever be there. r: metres to keep off.
   *  homes: how many are lived in, where counts has the empty ones too: a field is built over by those only, and fades while the next house comes. */
  at(x, z, counts = null, r = 0, homes = counts ? counts[0] : 0) { const { p } = this; p.x = x; p.z = z; const h = this.b.hit(p, r, o => !counts || counts[o.cat] > o.index && !(homes > o.until + 1)); return h ? h.is : ''; }
  /** Is there a wall on the straight line from a to b? */
  blocked(ax, az, bx, bz, counts = null, r = .3) { return !!this.b.hit(along(ax, az, bx, bz, r), 0, o => !o.flat && (!counts || counts[o.cat] > o.index)); }
}
/** A walk from one spot to another, [x, z] each: over the streets and their bridges, never through water or a house. -> [[x, z, up or null]..]; null: beside the
 *  streets, take the ground's height. counts: which houses stand now. Some tenths of a millisecond: ask once for a walk, not in every picture. */
/** Which places of the net hang together: the number of the largest such part, and of every place its part. */
function parts(W) { if (W.part) return W; const n = W.x.length, of = new Int32Array(n).fill(-1); let big = 0; for (let i = 0, k = 0; i < n; i++) { if (of[i] >= 0) continue; const l = [i]; of[i] = k; for (let a = 0; a < l.length; a++) for (let e = W.start[l[a]]; e < W.start[l[a] + 1]; e++) if (of[W.next[e]] < 0) { of[W.next[e]] = k; l.push(W.next[e]); } if (l.length > big) { big = l.length; W.main = k; } k++; } W.part = of; return W; }
export function route(plan, from, to, counts = null, main = false) {
  const W = main ? parts(plan.walk) : plan.walk, C = plan.cleared ||= new Cleared(plan), n = W.x.length, wet = (ax, az, bx, bz) => { const m = max(1, Math.ceil(hypot(bx - ax, bz - az) / 5)); for (let i = 0; i <= m; i++) { const x = round((ax + (bx - ax) * i / m) / Q + HALF), z = round((az + (bz - az) * i / m) / Q + HALF); if (x < 0 || z < 0 || x >= SIDE || z >= SIDE || plan.wet[z * SIDE + x]) return true; } return false; };
  const free = (ax, az, bx, bz) => !C.blocked(ax, az, bx, bz, counts) && !wet(ax, az, bx, bz), start = [from[0], from[1], null], end = [to[0], to[1], null], far = hypot(to[0] - from[0], to[1] - from[1]); if (far < 30 && free(from[0], from[1], to[0], to[1])) return [start, end];
  const doorway = p => { let l = []; for (const reach of [60, 400]) { l = []; for (let i = 0; i < n; i++) { const x = W.x[i] - p[0], z = W.z[i] - p[1]; if (x < reach && x > -reach && z < reach && z > -reach && !W.deck[i] && W.start[i + 1] > W.start[i] && (!main || W.part[i] === W.main)) { const d = hypot(x, z); if (d <= reach) l.push([d, i]); } } const o = doors(l.sort((a, b) => a[0] - b[0]), p, reach < 400); if (o) return o; } let d0 = 1e9, i0 = -1; for (let i = 0; i < n; i++) { const d = hypot(W.x[i] - p[0], W.z[i] - p[1]); if (d < d0 && !W.deck[i] && W.start[i + 1] > W.start[i] && (!main || W.part[i] === W.main)) { d0 = d; i0 = i; } } return i0 < 0 ? [] : [[i0, d0]]; };
  const doors = (l, p, more) => { for (const strict of [true, false]) { const o = []; for (const [d, i] of l) { if (o.length >= 3 || o.length && d > o[0][1] * 1.6 + 10) { more = false; break; } if (d < 2.5 || !C.blocked(p[0], p[1], W.x[i], W.z[i], counts) && !(strict && wet(p[0], p[1], W.x[i], W.z[i]))) o.push([i, d]); } if (more) return null; if (o.length) return o; } return null; };
  const A = doorway(from), Z = new Map(doorway(to)), g = new Float64Array(n).fill(1e9), back = new Int32Array(n).fill(-1), h = new Heap(), least = i => hypot(W.x[i] - to[0], W.z[i] - to[1]); for (const [i, d] of A) { g[i] = d * 1.3; h.push(g[i] + least(i), i); } let best = 1e9, last = -1;
  while (h.size) { const i = h.pop(); if (g[i] + least(i) > best) break; if (Z.has(i) && g[i] + Z.get(i) * 1.3 < best) { best = g[i] + Z.get(i) * 1.3; last = i; } for (let k = W.start[i]; k < W.start[i + 1]; k++) { const j = W.next[k], d = g[i] + hypot(W.x[j] - W.x[i], W.z[j] - W.z[i]); if (d < g[j] - 1e-9) { g[j] = d; back[j] = i; h.push(d + least(j), j); } } }
  if (best > far * 2 + 60) {                                      // nobody goes that far round for a field over the meadow: straight across, or past one corner
    if (free(from[0], from[1], to[0], to[1])) return [start, end]; const ux = (to[0] - from[0]) / far, uz = (to[1] - from[1]) / far;
    for (const t of [.5, .25, .75]) for (const s of [8, -8, 16, -16, 28, -28]) { const x = from[0] + ux * far * t - uz * s, z = from[1] + uz * far * t + ux * s; if (free(from[0], from[1], x, z) && free(x, z, to[0], to[1])) return [start, [x, z, null], end]; }
  }
  if (last < 0 && !main) return route(plan, from, to, counts, true);          // a stub that leads nowhere lay nearest to a door: over the streets that hang together
  const o = []; for (let i = last; i >= 0; i = back[i]) o.push([W.x[i], W.z[i], W.up[i]]); return [start, ...o.reverse(), end];
}

