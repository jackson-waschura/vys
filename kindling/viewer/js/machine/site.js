// Where machines and people of one town may be: a frame in metres round the town's seat, laid on the land module's ground.
// No three.js and no camera in here: the same land and the same town give the same places, whoever looks from wherever.
//
//   x along plan.X (east), z along plan.Z (south), y up, in metres as drawn (heights of the ground are drawn RELIEF times as high)
import * as exact from '../exact.js';
import { M, RELIEF, groundRadius } from '../grid.js';
import { newWater } from '../land/land.js';

/** Rough radius of the things a town is made of, at size 1 (town.js), for keeping out of their way. */
export const GIRTH = { hut: 3, gable: 4.1, hip: 4.9, store: 3.9, hall: 8, shed: 3.8, mill: 4.8, windmill: 3.2, furnace: 2.8, headframe: 2.6, well: 1.2, stall: 1.7, stack: 1.5, pile: 1.3, heap: 3.6 };
export const PLACE = { water: 2, wind: 3, fire: 4, crew: 5 };       // the works of town.js
/** The most machines and copies of one design shown of a town, on every device: what stands in a place is no matter of how fast the picture is. */
export const MANY = 12, COPIES = 3;
/** Thrown by `y` and `bank` when they have to look at new ground after the time `site.until`. */
export const LATER = new Error('later');
const HALF = 512, SIDE = 32, ROW = 2 * HALF / SIDE, SPAN = 9, BACK = 11;
const len = (a, b, c = 0) => Math.sqrt(a * a + b * b + c * c), cl = (x, a, b) => x < a ? a : x > b ? b : x;

/** What stands in a town, in an order that hardly changes from year to year: by design, first ones before seconds. kinds: [{d: design, k: how many, sort}]; river: is there one? */
export function wanted(kinds, river) {
  const out = [], n = {}; kinds.sort((a, b) => a.d.id - b.d.id);
  for (let c = 0; c < COPIES; c++) for (const q of kinds) if (c < copies(q.k)) { const sort = q.sort === 'water' && !river ? 'crew' : q.sort; n[sort] ??= 0; out.push({ design: q.d, copy: c, kind: sort, n: n[sort]++ }); }
  return out.slice(0, MANY);
}
/** Do two plans of a town say the same? What was only worked out from them is left out. */
export function alike(a, b) {
  if (a === b || a !== a && b !== b) return true; if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false; if (ArrayBuffer.isView(a) || Array.isArray(a)) { if (a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (!alike(a[i], b[i])) return false; return true; }
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) if (k !== 'cleared' && !alike(a[k], b[k])) return false; return true;
}
export const copies = k => Math.min(COPIES, Math.ceil(exact.log2(k + 1)));

/** All the docks a town can ever have, worked out with its plan (town.js) in the land worker, so that trees and grass keep off them too: plan.docks. foot: FOOT of town.js. */
export function* docks(land, uid, seat, plan, foot) { Site.foot ||= foot; const s = new Site(land, uid, seat, plan); for (let n = 0; n < DOCKS; n++) { yield* s.docking(n); yield; } return s.docks; }
/** The ground a dock takes, whichever machine comes: a box as in town.js. In the river nothing grows anyway. */
export const berth = e => ({ x: e.x - e.nx * 4, z: e.z - e.nz * 4, c: e.fx, s: -e.fz, u: 10, v: 5 });
const DOCKS = 8;

/** Axes for a place on the sphere, east and south; right at a pole too. */
function axes(d) { let x = -d[1], y = d[0]; const l = len(x, y); if (l < 1e-6) { x = 0; y = 1; } else { x /= l; y /= l; } const X = [x, y, 0]; return [X, [X[1] * d[2] - X[2] * d[1], X[2] * d[0] - X[0] * d[2], X[0] * d[1] - X[1] * d[0]]]; }
const arr = v => v.x === undefined ? [v[0], v[1], v[2]] : [v.x, v.y, v.z];

export class Site {
  static route = null; static foot = null; static crossings = null;                    // `route` and `FOOT` of town.js, handed in by the layer
  /** land: source.now. seat: land.seat(..). plan: the town's, or null while there is none; counts: how many of each category stand. */
  constructor(land, uid, seat, plan = null, counts = null) {
    this.land = land; this.uid = uid; this.seat = seat; this.up = seat.up; this.counts = counts;
    this.plan = plan && plan.X && plan.walk ? plan : null;                                      // a plan of the older sort is in another place
    this.Y = arr(seat.dir); [this.X, this.Z] = this.plan ? [arr(this.plan.X), arr(this.plan.Z)] : axes(this.Y);
    this.R0 = groundRadius(this.up); this.w = newWater(); this.p = [0, 0, 0]; this.squares = new Map(); this.until = Infinity; this.fresh = 0; this.known = new Map(); if (this.plan?.docks) this.docks = this.plan.docks;
  }
  /** -> unit vector, in `out` */
  at(x, z, out = this.p) { const { X, Y, Z } = this, a = x * M, b = z * M; let p = X[0] * a + Y[0] + Z[0] * b, q = X[1] * a + Y[1] + Z[1] * b, r = X[2] * a + Y[2] + Z[2] * b; const l = 1 / Math.sqrt(p * p + q * q + r * r); out[0] = p * l; out[1] = q * l; out[2] = r * l; return out; }
  /** Height in this frame of something `up` metres above the sea at (x, z). */
  rise(up, x, z) { const c = 1 / Math.sqrt(1 + (x * x + z * z) * M * M); return (groundRadius(up) * c - this.R0) / M; }
  exact(x, z) { const p = this.at(x, z); return this.rise(this.land.height(p[0], p[1], p[2]), x, z); }
  water(x, z) { const p = this.at(x, z); return this.land.water(p[0], p[1], p[2], this.w); }
  // Asked for thousands of times: remembered at every metre, and straight in between
  square(i, j) {
    const k = i * ROW + j; let q = this.squares.get(k); if (!q) this.squares.set(k, q = new Float32Array((SIDE + 1) * (SIDE + 1) * 2).fill(NaN)); return q;
  }
  look(x, z, what) {
    if (!(x > -HALF && z > -HALF && x < HALF && z < HALF)) return what ? this.water(x, z).bank : this.exact(x, z);
    const a = x + HALF, b = z + HALF, fa = Math.floor(a), fb = Math.floor(b), i = fa / SIDE | 0, j = fb / SIDE | 0, u = fa - i * SIDE, v = fb - j * SIDE, q = this.square(i, j), s = a - fa, t = b - fb, W = SIDE + 1;
    const get = (e, f) => { const o = (f * W + e) * 2; if (q[o] !== q[o]) { if (this.until < Infinity && ++this.fresh > 4 && performance.now() > this.until) throw LATER; const X = i * SIDE + e - HALF, Z = j * SIDE + f - HALF, w = this.water(X, Z); q[o] = this.rise(w.height, X, Z); q[o + 1] = cl(w.bank, -99, 999); } return q[o + what]; };
    return (get(u, v) * (1 - s) + get(u + 1, v) * s) * (1 - t) + (get(u, v + 1) * (1 - s) + get(u + 1, v + 1) * s) * t;
  }
  /** The bare ground. */
  y(x, z) { return this.look(x, z, 0); }
  /** Metres to the nearest water, below 0 in it. */
  bank(x, z) { return this.look(x, z, 1); }

  /** What every solid thing of the plan covers, whether it stands by now or not: turned boxes {x, z, c, s, u, v, cat, index, kind}. */
  solid() {
    if (this.things) return this.things; const L = this.things = [], F = Site.foot; if (this.plan) for (const [kind, x, z, yaw, size, , cat, index] of this.plan.items) {
      const f = F?.[kind], g = GIRTH[kind]; if (!f && !g || kind === 'boat' || kind === 'jetty' || kind === 'weir') continue; const [a, b, c, d] = f || [-g, -g, g, g], C = exact.cos(yaw), S = exact.sin(yaw), k = size || 1, mx = (a + c) / 2 * k, mz = (b + d) / 2 * k; L.push({ x: x + C * mx + S * mz, z: z - S * mx + C * mz, c: C, s: S, u: (c - a) / 2 * k, v: (d - b) / 2 * k, cat, index, kind, door: d * k + .7, ox: x, oz: z });
    } return L;
  }
  /** Those that stand while so many of each category do, with whatever `more` there is in the way. */
  walls(more = []) { return this.solid().filter(b => !this.counts || this.counts[b.cat] > b.index).concat(more); }

  // ---- docks: places on the bank, chosen before anybody knows which machine comes -------------------------------------
  /** The nth stretch of bank fit for a water machine: {x, z on the water's edge, fx, fz downstream, nx, nz to the river, level, grade, half} or null. */
  dock(n) { for (const it of this.docking(n)); return this.docks[n] || null; }
  /** The same in steps of a millisecond or so. */
  *docking(n) { if (this.plan?.docks) return; const D = this.docks ||= []; while (D.length <= n) { const k = D.length, e = yield* this.seek(k, D); if (D.length === k) D.push(e); } }
  *seek(n, had) {
    const w = this.plan?.works?.[2]?.filter(q => q.level !== undefined), own = w?.[n], step = this.seat.reach >= 0; if (!own && (w?.length || !step)) return null;      // no mill of the plan at the river: look for a bank oneself
    let e = own ? this.edge(own.x, own.z) : null; if (!own) { const o = this.home ||= this.edge(0, 0); if (!o) return null; const s = (n & 1 ? -1 : 1) * (28 + (n >> 1) * 24); e = this.along(o, s); }
    if (!e) return null; let best = null, bs = 1e9;
    for (let i = 0; i < 25; i++) { if (i) yield; const s = (i & 1 ? -1 : 1) * Math.ceil(i / 2) * 3, q = s ? this.along(e, s) : e; if (!q) continue; const bad = this.unfit(q, had) + Math.abs(s) * .02; if (bad < bs) { bs = bad; best = q; } if (bad < .3) break; }
    return bs < (own ? 4 : 1.5) ? best : null;
  }
  /** From (x, z) straight to the edge of the river there. */
  edge(x, z) {
    let o = null; for (let i = 0; i < 6; i++) {
      const w = this.water(x, z); if (w.reach < 0 || !(w.bank < 200)) return null; const X = this.X, Z = this.Z, d = w.dir, b = w.bank, half = w.half, level = w.level; let fx = d[0] * X[0] + d[1] * X[1] + d[2] * X[2], fz = d[0] * Z[0] + d[1] * Z[1] + d[2] * Z[2]; const l = len(fx, fz) || 1; fx /= l; fz /= l;
      let nx = -fz, nz = fx; const side = this.water(x + nx * .5, z + nz * .5).bank, other = this.water(x - nx * .5, z - nz * .5).bank; if (o ? nx * o.nx + nz * o.nz < 0 : side > other) { nx = -nx; nz = -nz; }
      x += nx * b; z += nz * b; o = { x, z, fx, fz, nx, nz, half, level }; if (Math.abs(b) < .02) break;
    }
    const a = this.water(o.x + o.fx * 8, o.z + o.fz * 8).level, b = this.water(o.x - o.fx * 8, o.z - o.fz * 8).level; o.grade = cl((a - b) * RELIEF / 16, -.04, 0); return o;
  }
  /** The same, s metres further downstream on the same bank. */
  along(e, s) { const n = Math.ceil(Math.abs(s) / 12), d = s / n; for (let i = 0; i < n && e; i++) { const q = this.edge(e.x + e.fx * d - e.nx * 3, e.z + e.fz * d - e.nz * 3); if (!q || q.nx * e.nx + q.nz * e.nz < .5 || Math.abs(len(q.x - e.x, q.z - e.z) - Math.abs(d)) > 6) return null; e = q; } return e; }
  /** 0: a straight clear bank; more: worse. */
  unfit(e, had) {
    let bad = 0; const P = (a, b) => [e.x + e.fx * a - e.nx * b, e.z + e.fz * a - e.nz * b];
    for (const a of [-SPAN, -SPAN / 2, SPAN / 2, SPAN]) { bad += Math.max(0, Math.abs(this.water(...P(a, 0)).bank) - .5) * 1.2; }
    for (const a of [-5, 0, 5]) for (const b of [6, BACK]) { const q = P(a, b); bad += Math.max(0, b - 1.5 - this.water(...q).bank) * .5 + Math.max(0, this.exact(...q) - this.rise(e.level, ...q) - 5) * .6; }
    for (const h of had) if (h) { const d = len(h.x - e.x, h.z - e.z); if (d < 2 * SPAN + 1) bad += 2 * SPAN + 1 - d; }
    const near = (x, z, r) => { const dx = x - e.x, dz = z - e.z, a = Math.abs(dx * e.fx + dz * e.fz) - SPAN * .8, b = -(dx * e.nx + dz * e.nz), c = Math.max(0, b - BACK, -2 - b); return len(Math.max(0, a), c) - r; };
    const m = { x: e.x - e.nx * (BACK / 2 - .5), z: e.z - e.nz * (BACK / 2 - .5), c: e.fx, s: -e.fz, u: SPAN * .8, v: BACK / 2 + .5 }; for (const b of this.solid()) if (b.kind !== 'pile' && b.kind !== 'stack' && b.kind !== 'bush' && meet(m, b, .4)) bad += meet(m, b, -1) ? 3 : 1.2;
    if (this.plan) for (const s of this.plan.streets) for (let i = 1; i < s.pts.length; i++) { const [ax, az] = s.pts[i - 1], [bx, bz] = s.pts[i], m = Math.max(1, Math.ceil(len(bx - ax, bz - az) / 3)); if (len(ax - e.x, az - e.z) > 60 && len(bx - e.x, bz - e.z) > 60) continue; for (let k = 0; k <= m; k++) if (near(ax + (bx - ax) * k / m, az + (bz - az) * k / m, s.width / 2) < .5) { bad += 1.5; break; } }
    return bad;
  }
  // ---- dry places ---------------------------------------------------------------------------------------------------------
  /** The nth place for a machine that needs no river: {x, z, yaw}. */
  yard(cat, n) {
    const w = this.plan?.works; if (w) { const l = w[cat]?.length > n && w[cat][n].level === undefined ? w[cat] : w[5], q = l?.[l === w[cat] ? n : n + (w[5].length >> 1)]; return q ? { x: q.x, z: q.z, yaw: q.yaw } : null; }
    const Y = this.yards ||= []; for (let i = Y.length, tries = 0; Y.length < 24 && tries < 200; i++, tries++) { const a = i * 2.39996 + this.uid, r = 16 + 7 * Math.sqrt(i * 3), x = exact.cos(a) * r, z = exact.sin(a) * r, lo = this.bank(x, z); if (lo < 17 || Y.some(q => len(q.x - x, q.z - z) < 17)) continue; Y.push({ x, z, yaw: exact.atan2(-x, -z) }); }
    return Y[(cat - 3) + n * 3] || null;
  }

  // ---- going from place to place ------------------------------------------------------------------------------------------
  /** Is there dry ground all the way from a to b? */
  dry(ax, az, bx, bz, spare = .7) { const l = len(bx - ax, bz - az); for (let d = 0; ;) { const b = this.bank(ax + (bx - ax) * d / (l || 1), az + (bz - az) * d / (l || 1)); if (b < spare && d > 0) return false; if (d >= l) return true; d = Math.min(l, d + Math.max(1, (b - spare) * .6)); } }
  /** Push a point out of every wall and out of the water. o: [x, z], changed in place. */
  clear(o, walls, r = .45) {
    for (let n = 0; n < 4; n++) { let hit = false; for (const b of walls) { const dx = o[0] - b.x, dz = o[1] - b.z, p = b.c * dx - b.s * dz, q = b.s * dx + b.c * dz, ou = b.u + r - Math.abs(p), ov = b.v + r - Math.abs(q); if (ou <= 0 || ov <= 0) continue; hit = true; const e = ou < ov ? (p < 0 ? -1 : 1) * (ou + .02) : 0, f = ou < ov ? 0 : (q < 0 ? -1 : 1) * (ov + .02); o[0] += b.c * e + b.s * f; o[1] += b.c * f - b.s * e; } if (!hit) break; }
    for (let n = 0; n < 5; n++) { const b = this.bank(o[0], o[1]); if (b > 1) break; const gx = this.bank(o[0] + 1, o[1]) - this.bank(o[0] - 1, o[1]), gz = this.bank(o[0], o[1] + 1) - this.bank(o[0], o[1] - 1), l = len(gx, gz) || 1; o[0] += gx / l * (1.2 - b); o[1] += gz / l * (1.2 - b); } return o;
  }
  free(ax, az, bx, bz, walls) { for (const b of walls) if (cuts(b, ax, az, bx, bz, .3)) return false; return this.dry(ax, az, bx, bz); }
  /** The shortest way round the walls near by, corner to corner; null if there is none. */
  round(ax, az, bx, bz, walls) {
    if (this.free(ax, az, bx, bz, walls)) return [[bx, bz, null]]; const d = len(bx - ax, bz - az), by = walls.filter(b => len(b.x - ax, b.z - az) + len(b.x - bx, b.z - bz) < d + 16 + b.u + b.v), at = [[ax, az], [bx, bz]]; if (d > 70) return null;
    for (const b of by) for (const i of [-1, 1]) for (const j of [-1, 1]) { const u = i * (b.u + .75), v = j * (b.v + .75), x = b.x + b.c * u + b.s * v, z = b.z - b.s * u + b.c * v; if (at.length < 60 && this.bank(x, z) > .8 && !by.some(o => cuts(o, x, z, x, z, .35))) at.push([x, z]); }
    const n = at.length, g = new Float64Array(n).fill(1e9), from = new Int32Array(n).fill(-1), done = new Uint8Array(n), left = i => len(at[i][0] - bx, at[i][1] - bz); g[0] = 0;
    for (;;) { let k = -1; for (let i = 0; i < n; i++) if (!done[i] && g[i] < 1e9 && (k < 0 || g[i] + left(i) < g[k] + left(k))) k = i; if (k < 0 || g[k] > d * 3 + 40) return null; if (k === 1) break; done[k] = 1; for (let i = 1; i < n; i++) if (!done[i]) { const q = g[k] + len(at[i][0] - at[k][0], at[i][1] - at[k][1]); if (q < g[i] && this.free(at[k][0], at[k][1], at[i][0], at[i][1], by)) { g[i] = q; from[i] = k; } } }
    const o = []; for (let i = 1; i > 0; i = from[i]) o.push([at[i][0], at[i][1], null]); return o.reverse();
  }
  /** Does a bridge stand here? The plan knows every way there might ever be; built are only those of ctx.roads.crossings that are in use. */
  spanned(x, z) {
    const all = Site.crossings?.(); if (!all) return false; const p = this.at(x, z);
    for (const c of all.values()) if (c.kind !== 'ferry' && (c.show ?? 1) > .5 && len(c.place[0] - p[0], c.place[1] - p[1], c.place[2] - p[2]) / M < c.length / 2 + 6) return true; return false;
  }
  /** Points [x, z, y or null for the ground] from a to b, a itself left out, or null: no way that somebody could walk. walls: from walls(). */
  way(ax, az, bx, bz, walls) {
    const key = [ax, az, bx, bz].map(v => Math.round(v * 100)).join(), had = this.known.get(key); if (had) return had.map(p => [...p]);
    const w = this.seekWay(ax, az, bx, bz, walls, key); if (!w) return null; this.keep(key, w); return w.map(p => [...p]);
  }
  /** Remember what took long, and leave the rest for the next picture if it is time. Whoever changes walls or `counts` clears `known`. */
  keep(key, what) { if (this.known.size > 300) this.known.clear(); this.known.set(key, what); if (this.until < Infinity && performance.now() > this.until) throw LATER; return what; }
  seekWay(ax, az, bx, bz, walls, key) {
    const near = len(bx - ax, bz - az) < 45 && this.round(ax, az, bx, bz, walls); if (near) return near; if (!this.plan || !Site.route) return this.round(ax, az, bx, bz, walls);
    const r = this.known.get('r' + key) || this.keep('r' + key, Site.route(this.plan, [ax, az], [bx, bz], this.counts) || []); if (!(r?.length > 2)) return null;
    for (let i = 1; i < r.length - 1; i++) if (r[i][2] != null && this.bank(r[i][0], r[i][1]) < 0 && !this.spanned(r[i][0], r[i][1])) return null;
    const out = []; let px = ax, pz = az, left = false;               // left: a point that could not be reached was passed over
    for (let i = 1; i < r.length; i++) {
      const [x, z, up] = r[i], end = i === r.length - 1; if (!end && (len(x - px, z - pz) < .3 || walls.some(b => cuts(b, x, z, x, z, .32)))) continue; const y = up === undefined || up === null ? null : this.rise(up, x, z), deck = y !== null && (y - this.y(x, z) > .3 || this.bank(x, z) < .5);
      const wet = deck || out.at(-1)?.[2] != null; if (!wet && !this.free(px, pz, x, z, walls)) { const o = this.round(px, pz, x, z, walls); if (o) out.push(...o); else if (end) return null; else { left = true; continue; } } else { if (wet && walls.some(b => cuts(b, px, pz, x, z, .1)) || wet && left && !this.dry(px, pz, x, z, 0)) return null; out.push([x, z, deck ? y : null]); } px = x; pz = z; left = false;
    }
    return out;
  }
}
/** Do two turned boxes come nearer than gap? */
function meet(a, b, gap) { const x = b.x - a.x, z = b.z - a.z, k = Math.abs(a.c * b.c + a.s * b.s), m = Math.abs(a.c * b.s - a.s * b.c); return Math.abs(a.c * x - a.s * z) < a.u + b.u * k + b.v * m + gap && Math.abs(a.s * x + a.c * z) < a.v + b.u * m + b.v * k + gap && Math.abs(b.c * x - b.s * z) < b.u + a.u * k + a.v * m + gap && Math.abs(b.s * x + b.c * z) < b.v + a.u * m + a.v * k + gap; }
/** Does the line from a to b come within r of box o? */
function cuts(o, ax, az, bx, bz, r) {
  const p = o.c * (ax - o.x) - o.s * (az - o.z), q = o.s * (ax - o.x) + o.c * (az - o.z), P = o.c * (bx - o.x) - o.s * (bz - o.z), Q = o.s * (bx - o.x) + o.c * (bz - o.z), u = o.u + r, v = o.v + r; let lo = 0, hi = 1;
  for (const [a, b, w] of [[p, P, u], [q, Q, v]]) { const d = b - a; if (Math.abs(d) < 1e-9) { if (Math.abs(a) >= w) return false; continue; } let s = (-w - a) / d, t = (w - a) / d; if (s > t) [s, t] = [t, s]; if (s > lo) lo = s; if (t < hi) hi = t; if (lo >= hi) return false; } return true;
}
