// The squares of ground on the graphics chip: which ones a picture needs, fetched from the land (land/index.js), kept in
// two texture arrays (one layer a square) and a table of rivers. layers/globe.js draws them.
//
// Every square knows the next coarser one it is a quarter of. With growing distance it turns into just that quarter, point by
// point, before the coarser square takes over, and a square that has just come does the same in time. So nothing pops,
// and while a square is still on its way its place is drawn from the coarser one, which looks the same.
import * as THREE from 'three';
import { M, RELIEF, FACES, faceCoords } from '../grid.js';
import { shoreOf, M as LAST } from '../land/rivers.js';

export const N = 32, G = N + 1, BASE = 2, DEEPEST = 15;           // cells along a square; the coarsest level; the finest
export const INFO = 6, PTS = 512, PT = 4;                        // texels: of a row about a drawn square; points in a layer of the table of rivers; of a point
const m = N + 3, H = THREE.DataUtils.toHalfFloat, QUARTER = Math.PI / 4, EARLY = 128;
const span3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z), clamp = (x, a, b) => x < a ? a : x > b ? b : x;
const OFF = 7;                                                   // the land's `coast` can be three times as steep as from the middle of a cell to its shore: cut off sooner, the points beside the shore pull it out of line and it gets teeth
/** Two numbers in one that the chip keeps exactly: which side of the shore a point is on and how many points off it (+ in the water, up to OFF), and the logarithm of the water's depth. */
export const wetPack = (off, depth) => { const q = Math.round((clamp(off, -OFF, OFF) + OFF) * 292); return Math.round(Math.min(9, depth) * 400) * 4096 + (off > 0 ? Math.max(2045, q) : Math.min(2043, q)); };
const wetOff = p => p % 4096 / 292 - OFF, wetDeep = p => Math.floor(p / 4096) / 400;
const HALF = 1.30;                                               // half the angle across a square, times 2^level: 1.11 in the middle of a face, but near a corner of the cube a square is a lozenge
const TOWN = 14;                                                 // metres: a river with a town on it is put on the map as early as one this wide from its middle to its bank
const keyOf = (f, l, i, j) => ((f * 16 + l) * 32768 + i) * 32768 + j;
/** Metres between the points of a square of a level: what the land calls its scale. */
export const spacing = level => Math.PI / 2 / 2 ** level / N / M;

export class Squares {
  constructor(source, { slots = 512, rows = 900, points = 128, towns = () => [] } = {}) {
    this.source = source; this.towns = towns; this.map = new Map(); this.slots = slots; this.rows = rows; this.tick = 0; this.version = 0; this.come = []; this.wanted = new Map(); this.easing = new Set(); this.fresh = 0;
    this.P = new Float32Array(slots * G * G * 4); this.A = new Uint16Array(slots * G * G * 4); this.free = Array.from({ length: slots }, (_, i) => slots - 1 - i);
    this.pos = this.array(this.P, G, G, slots, THREE.FloatType); this.att = this.array(this.A, G, G, slots, THREE.HalfFloatType);
    // rivers: runs of points in one long table
    this.R = new Float32Array(points * PTS * PT * 4); this.river = this.array(this.R, PTS * PT, 1, points, THREE.FloatType); this.room = [[0, points * PTS]];
    this.info = new Float32Array(rows * INFO * 4); this.table = new THREE.DataTexture(this.info, INFO, rows, THREE.RGBAFormat, THREE.FloatType); this.table.minFilter = this.table.magFilter = THREE.NearestFilter; this.table.needsUpdate = true;
    this.list = new Array(rows); this.quad = new Int8Array(rows); this.count = 0;                  // what is drawn: a square, and which quarter of it (-1: all)
    this.seg = new Float32Array(120000); this.segs = 0; this.sum = -1; this.segVersion = 0; this.tight = 1;
    this.off = source.on((land, changed) => this.changed(changed)); this.t0 = null; this.missing = 0; this.lowest = this.lending = 99;
    // the squares of an opening (land/opening.js) are what the land will give; without one, or while it is long in coming, those cut from the outlines
    const opening = source.opening || Promise.resolve(null); opening.then(o => { if (o) this.open(o); });
    Promise.race([opening, new Promise(done => setTimeout(done, 2500))]).then(o => { if (!o) source.early.then(six => { if (six && !this.gone && !source.opened) this.early(six); }); });
  }
  array(data, w, h, layers, type) {
    const t = new THREE.DataArrayTexture(data, w, h, layers); Object.assign(t, { type, format: THREE.RGBAFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false, unpackAlignment: 4, colorSpace: THREE.NoColorSpace, needsUpdate: true }); return t;
  }
  /** The whole planet, cut out of the six coarse squares that come before the first land. */
  early(six) {
    const k = EARLY / N, M0 = EARLY + 3;
    for (const q of six) for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) {
      if (this.map.has(keyOf(q.face, BASE, i, j))) continue; const h = new Float32Array(m * m), coast = new Float32Array(m * m), rgba = new Uint8Array(m * m * 4), c = new Uint32Array(rgba.buffer), C = new Uint32Array(q.rgba.buffer, q.rgba.byteOffset, M0 * M0); let lo = 1e9, hi = -1e9;
      for (let v = 0, o = 0; v < m; v++) for (let u = 0; u < m; u++, o++) { const s = (j * N + v) * M0 + i * N + u; h[o] = q.h[s]; coast[o] = q.coast[s]; c[o] = C[s]; lo = Math.min(lo, h[o]); hi = Math.max(hi, h[o]); }
      this.put({ face: q.face, level: BASE, i, j, h, coast, rgba, lo, hi, scale: spacing(BASE), rivers: null }, true);
    }
  }
  /** The finished coarse squares of an opening, some at a time: more as long as the globe waits for them, few once it is on show. */
  async open(o) {
    const most = this.map.size < 96 ? 24 : 6; for (let k = 0, t = performance.now(); k < o.count; k++) { if (this.gone || this.based) return; this.put(o.tile(k)); if (performance.now() - t > most) { await new Promise(next => setTimeout(next)); t = performance.now(); } }
  }
  /** Is what an opening said true of the land? Three of its squares made again by the land's own worker; if one is different, all are asked for anew. */
  prove() {
    const its = this.source.shown, open = [...this.map.values()].filter(t => t.open); if (!open.length) return;
    for (const t of [open[0], open[open.length >> 1], open[open.length - 1]]) this.source.tile(t.face, t.level, t.i, t.j, N, 30).then(q => {
      if (!q || this.gone || this.source.shown !== its || !t.open || t.stale || q.h.every((v, i) => v === t.h[i])) return; console.warn('the opening does not fit this land: its squares are made anew'); this.stir = true;
      for (const o of this.map.values()) if (o.open && !o.stale) { o.stale = true; this.want(o.face, BASE, o.i, o.j, 1); }
    });
  }
  changed(changed) {
    this.stir = true; this.shores = null; // what has come but not been taken in yet is of the land before: away with it, where that looked different, and asked for again
    this.come = this.come.filter(e => { if (!this.source.touched(changed, e.q)) return true; this.wanted.delete(e.k); if (e.keep) this.want(e.q.face, BASE, e.q.i, e.q.j, 1); return false; });
    for (const t of this.map.values()) if ((this.based || !t.open) && this.source.touched(changed, t)) {          // at the first land the squares of an opening are right already
      t.stale = true; if (t.level === BASE) this.want(t.face, BASE, t.i, t.j, 1); }
    if (!this.based) { this.based = true; for (let f = 0; f < 6; f++) for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) if (!this.map.get(keyOf(f, BASE, i, j))?.open) this.want(f, BASE, i, j, 1); this.prove(); }
  }

  // ---- fetching ------------------------------------------------------------------------------------------------------
  want(f, l, i, j, urgency) {
    const k = keyOf(f, l, i, j), w = this.wanted.get(k); if (w) { w.tick = this.tick; if (!w.q && Math.abs(w.urgency - urgency) > 1) { w.urgency = urgency; this.source.tile(f, l, i, j, N, urgency); } return; }
    if (!this.source.now) return; const p = this.source.tile(f, l, i, j, N, urgency), e = { p, tick: this.tick, urgency, keep: l === BASE }; this.wanted.set(k, e);
    p.then(q => { if (this.gone || this.wanted.get(k) !== e) return; if (q) { e.q = q; e.k = k; this.come.push(e); } else { this.wanted.delete(k); this.stir = true; } });
  }
  /** Take in what has come, at most `most` squares, and none more after `ms`; the coarse ones first. */
  take(most, ms = Infinity) {
    const until = performance.now() + ms; this.old = 0; for (const [k, w] of this.wanted) if (!w.keep && !w.q && w.tick < this.tick - 1) { if (this.tick - w.tick > 40) { this.wanted.delete(k); this.source.forget(w.p); } else this.old++; }
    if (this.come.length > 1) this.come.sort((a, b) => a.q.level - b.q.level); let n = 0;
    for (let i = 0; i < this.come.length && n < most && (!n || performance.now() < until);) { const e = this.come[i], q = e.q; if (q.level > BASE && !this.map.has(keyOf(q.face, q.level - 1, q.i >> 1, q.j >> 1)) && this.tick - e.tick <= 40) { i++; continue; }          // it waits for its coarser one
      this.come.splice(i, 1); this.wanted.delete(e.k); this.stir = true; if (this.put(q)) n++; }
    return n;
  }
  slot() {
    if (this.free.length) return this.free.pop(); let old = null; for (const t of this.map.values()) if (t.level > BASE && t.used < this.tick - 2 && (!old || t.used < old.used || t.used === old.used && t.level > old.level)) old = t;
    if (!old) return -1; this.drop(old); return this.free.pop();
  }
  drop(t) { this.map.delete(t.key); this.free.push(t.slot); this.give(t); this.easing.delete(t); t.slot = -1; t.up?.kids && (t.up.kids[t.q] = null); if (t.kids) for (const c of t.kids) if (c) c.up = null; }
  /** One square into its layer. bare: no rivers known yet. */
  put(q, bare = false) {
    const key = keyOf(q.face, q.level, q.i, q.j); let t = this.map.get(key); const first = !t;
    const up = q.level > BASE ? this.map.get(keyOf(q.face, q.level - 1, q.i >> 1, q.j >> 1)) : null; if (q.level > BASE && !up) return false;       // its coarser square has gone meanwhile: it will be asked for again
    if (first) { const slot = this.slot(); if (slot < 0) return false; t = { key, face: q.face, level: q.level, i: q.i, j: q.j, slot, used: this.tick, drawn: -9, born: null, c: new Float64Array(3), kids: [null, null, null, null], up: null, q: (q.i & 1) + 2 * (q.j & 1), at: -1, n: 0, segs: null, joins: 0, wide: 0, wetAt: 0 }; this.map.set(key, t); }
    t.up = up; if (up) up.kids[t.q] = t; if (first) for (let k = 0; k < 4; k++) { const c = this.map.get(keyOf(t.face, t.level + 1, t.i * 2 + (k & 1), t.j * 2 + (k >> 1))); if (c) { c.up = t; t.kids[k] = c; } } const o = t.slot * G * G * 4, size = G * G * 4, ease = !first && !this.still && !t.bare && t.drawn > this.tick - 3;
    if (ease) t.from = { P: this.P.slice(o, o + size), A: Float32Array.from(this.A.subarray(o, o + size), THREE.DataUtils.fromHalfFloat) };
    // lo goes down to its rivers: a coarse square stands high above a deep valley that it can not show, and with the eye down there it was held to be out of sight, and all the ground went
    this.fill(t, q); t.stale = false; t.bare = bare; t.open = !!q.laid; t.lo = q.lo; t.hi = q.hi; if (q.rivers) { const A = q.rivers.data; for (let p = 2; p < A.length; p += 4) if (A[p] - 9 < t.lo) t.lo = A[p] - 9; } t.h = q.h; t.scale = spacing(t.level); t.err = up ? this.apart(t, up) : 0;
    if (ease) { t.to = { P: this.P.slice(o, o + size), A: Float32Array.from(this.A.subarray(o, o + size), THREE.DataUtils.fromHalfFloat) }; t.since = 0; this.easing.add(t); this.blend(t, 0); } else { t.from = t.to = null; this.easing.delete(t); }
    this.pos.addLayerUpdate(t.slot); this.att.addLayerUpdate(t.slot); this.pos.needsUpdate = this.att.needsUpdate = true;
    this.give(t); if (q.laid) this.lay(t, q.laid); else if (q.rivers) this.streams(t, q.rivers); t.wetAt = first ? 1 : t.wetAt && t.n ? .0 : 0; this.version++; this.fresh++; this.sum = -1; this.stir = true; return true;
  }
  /** By how many metres the edge of a square lies off the coarser one there: so far down its skirt must hang, or a steep slope tears open. */
  apart(t, up) { let e = 0; const I = (t.i & 1) * N / 2, J = (t.j & 1) * N / 2; for (let k = 0; k <= N; k++) for (const [u, v] of [[k, 0], [k, N], [0, k], [N, k]]) { const d = Math.abs(Math.max(0, t.h[(v + 1) * m + u + 1]) - Math.max(0, this.on(up, I + u / 2, J + v / 2))); if (d > e) e = d; } return e; }
  blend(t, k) { const o = t.slot * G * G * 4, { from: a, to: b, slot } = t, P = this.P, A = this.A; for (let i = 0; i < G * G * 4; i++) { P[o + i] = (i & 3) === 3 ? wetPack(wetOff(a.P[i]) * (1 - k) + wetOff(b.P[i]) * k, wetDeep(a.P[i]) * (1 - k) + wetDeep(b.P[i]) * k) : a.P[i] + (b.P[i] - a.P[i]) * k; A[o + i] = H((i & 3) === 3 ? k < .5 ? a.A[i] : b.A[i] : a.A[i] + (b.A[i] - a.A[i]) * k); } this.pos.addLayerUpdate(slot); this.att.addLayerUpdate(slot); this.pos.needsUpdate = this.att.needsUpdate = true; }
  /** Ground that a god or a volcano changed rises or sinks into its new shape. */
  ease(dt) { let n = 0; for (const t of this.easing) { t.since += dt / 1.4; if (t.since >= 1) { this.blend(t, 1); t.from = t.to = null; this.easing.delete(t); } else if (n++ < 40) this.blend(t, t.since * t.since * (3 - 2 * t.since)); } }

  /** Where every point lies, from the middle of the square, with its slopes and what grows there. */
  fill(t, q) {
    const { h, rgba } = q, F = t.face * 9, L = 2 ** t.level, a0 = -1 + t.i * 2 / L, b0 = -1 + t.j * 2 / L, step = 2 / L / N, D = this.D ||= new Float64Array(m * m * 3), X = this.X ||= new Float64Array(m), Y = this.Y ||= new Float64Array(m);
    for (let u = 0; u < m; u++) { X[u] = Math.tan((a0 + (u - 1) * step) * QUARTER); Y[u] = Math.tan((b0 + (u - 1) * step) * QUARTER); }
    const f0 = FACES[F], f1 = FACES[F + 1], f2 = FACES[F + 2], u0 = FACES[F + 3], u1 = FACES[F + 4], u2 = FACES[F + 5], v0 = FACES[F + 6], v1 = FACES[F + 7], v2 = FACES[F + 8];
    for (let v = 0, o = 0; v < m; v++) for (let u = 0; u < m; u++, o += 3) { const s = X[u], w = Y[v], x = f0 + u0 * s + v0 * w, y = f1 + u1 * s + v1 * w, z = f2 + u2 * s + v2 * w, l = 1 / Math.sqrt(x * x + y * y + z * z); D[o] = x * l; D[o + 1] = y * l; D[o + 2] = z * l; }
    const mid = ((1 + N / 2) * m + 1 + N / 2) * 3, cx = t.c[0] = D[mid], cy = t.c[1] = D[mid + 1], cz = t.c[2] = D[mid + 2], P = this.P, A = this.A, S = 1 / spacing(t.level), inland = 2 * this.source.grid.n / L / N; let p = t.slot * G * G * 4;
    // lakes that reach into this square: their water stands above the bed that the land gives
    const lakes = this.lakes, near = []; if (lakes) for (let i = 0; i < lakes.length; i += 5) if (span3(lakes[i] - cx, lakes[i + 1] - cy, lakes[i + 2] - cz) < lakes[i + 3] * 1.5 + 1.2 / L) near.push(i); t.lakes = near; t.shore = near.length > 0;
    for (let v = 1; v <= G; v++) for (let u = 1; u <= G; u++, p += 4) {
      const o = v * m + u, k = o * 3, x = D[k], y = D[k + 1], z = D[k + 2], e = h[o], dry = e > 0 || q.coast[o] > .3; let wet = -e, lake = 0; for (const i of near) { const s = shoreOf(lakes, i, x, y, z, q.scale), off = s * lakes[i + 3] / M / q.scale; if (s < .3) wet = lakes[i + 4] - e; if (Math.abs(off) < OFF && off < 0 === wet > 0 && dry) lake = -off || -1e-5; }
      const r = 1 + Math.max(0, e + Math.max(0, wet)) * RELIEF * M; P[p] = x * r - cx; P[p + 1] = y * r - cy; P[p + 2] = z * r - cz; const off = lake ? lake : near.length && wet > 0 && dry && (e > 0 || wet > -e) ? OFF : e < 0 && q.bank?.[o] > 0 && open(h, o) ? Math.max(shoreline(h, q.coast, o, inland), Math.min(OFF, q.bank[o] / q.scale)) : shoreline(h, q.coast, o, inland); if (off > -OFF + .5 || e < 0) t.shore = true;          // a bed below the sea: its river may be the sea's already
      P[p + 3] = wetPack(off, wet > 0 ? Math.log1p((e < 0 && wet === -e && q.deep ? q.deep[o] : wet) * .5) : e < 400 * q.scale / 100 ? beside(h, o, q.deep) : 0);
      // rise per run towards higher ground, over all eight neighbours, or sharp ridges get teeth; along the two tangents of the face (`faceTangents` in the shaders)
      // At a shore only what lies on land counts, also for the points in the water beside it: with the bottom of the sea in it every point there would be a cliff of its own, and the shore a saw
      const mixed = shore(h, o), e1 = h[o + 1], e2 = h[o - 1], e3 = h[o + m], e4 = h[o - m], c1 = h[o + 1 + m], c2 = h[o - 1 + m], c3 = h[o + 1 - m], c4_ = h[o - 1 - m],
        hu = mixed ? RISE[0] * 2 * M : ((e1 - e2) * 2 + c1 - c2 + c3 - c4_) * M / 4, hv = mixed ? RISE[1] * 2 * M : ((e3 - e4) * 2 + c1 + c2 - c3 - c4_) * M / 4, i = k + 3, j = k - 3, g = k + m * 3, n = k - m * 3;
      const ax = D[i] - D[j], ay = D[i + 1] - D[j + 1], az = D[i + 2] - D[j + 2], bx = D[g] - D[n], by = D[g + 1] - D[n + 1], bz = D[g + 2] - D[n + 2], px = by * z - bz * y, py = bz * x - bx * z, pz = bx * y - by * x, qx = y * az - z * ay, qy = z * ax - x * az, qz = x * ay - y * ax, w = 1 / (x * (ay * bz - az * by) + y * (az * bx - ax * bz) + z * (ax * by - ay * bx));
      const gx = (hu * px + hv * qx) * w, gy = (hu * py + hv * qy) * w, gz = (hu * pz + hv * qz) * w, ud = u0 * x + u1 * y + u2 * z; let t1x = u0 - x * ud, t1y = u1 - y * ud, t1z = u2 - z * ud; const tl = 1 / Math.sqrt(t1x * t1x + t1y * t1y + t1z * t1z); t1x *= tl; t1y *= tl; t1z *= tl;
      const c = mixed ? 0 : ((e1 + e2 + e3 + e4) * 2 + c1 + c2 + c3 + c4_ - 12 * e) * S / 6, bend = .5 + .47 * c / (.06 + Math.abs(c)), c4 = o * 4;
      A[p] = H(gx * t1x + gy * t1y + gz * t1z); A[p + 1] = H(gx * (y * t1z - z * t1y) + gy * (z * t1x - x * t1z) + gz * (x * t1y - y * t1x)); A[p + 2] = H((rgba[c4 + 2] - 128) / 42); A[p + 3] = H(Math.floor(rgba[c4 + 3] / 255 * 31) + bend);
    }
  }

  // ---- rivers -----------------------------------------------------------------------------------------------------------
  alloc(n) { for (let i = 0; i < this.room.length; i++) { const r = this.room[i]; if (r[1] < n) continue; const at = r[0]; r[0] += n; r[1] -= n; if (!r[1]) this.room.splice(i, 1); return at; } return -1; }
  give(t) {
    if (t.at < 0) return; let i = 0; const r = this.room, a = t.at, n = t.n; while (i < r.length && r[i][0] < a) i++; r.splice(i, 0, [a, n]); if (r[i + 1] && a + n === r[i + 1][0]) { r[i][1] += r[i + 1][1]; r.splice(i + 1, 1); } if (i && r[i - 1][0] + r[i - 1][1] === a) { r[i - 1][1] += r[i][1]; r.splice(i, 1); } t.at = -1; t.n = 0; t.segs = null; t.wide = 0;
  }
  /** x y z radius level of every lake, as far as anything is known of the land yet. */
  get lakes() { return this.source.now ? this.source.now.rivers.lakes : this.source.opened?.lakes; }
  /** Rivers that `streams` laid out before, into the table. */
  lay(t, { R, segs, joins, wide, shore }) {
    t.wide = wide; if (shore) t.shore = true; const n = R.length / PT / 4, at = n ? this.alloc(n) : -1; if (at < 0) return; t.at = at; t.n = n; t.joins = joins; t.segs = segs; this.R.set(R, at * PT * 4);
    for (let l = Math.floor(at / PTS); l <= Math.floor((at + n - 1) / PTS); l++) this.river.addLayerUpdate(l); this.river.needsUpdate = true;
  }
  /** The height drawn at (u, v), in points, of a square: on its triangles. */
  on(t, u, v) { const h = t.h, i = clamp(Math.floor(u), 0, N - 1), j = clamp(Math.floor(v), 0, N - 1), s = clamp(u - i, 0, 1), w = clamp(v - j, 0, 1), o = (j + 1) * m + i + 1; return s + w <= 1 ? h[o] + (h[o + 1] - h[o]) * s + (h[o + m] - h[o]) * w : h[o + m + 1] + (h[o + m] - h[o + m + 1]) * (1 - s) + (h[o + 1] - h[o + m + 1]) * (1 - w); }
  /** How open the sea stands beside a river at its two edges, near its mouth: 0 a bank, 1 open water; whole steps of 1/255 for the side that a points away from and, behind the point, the side it points to.
   *  Asked at places every half of its half width, counted from the sea and so the same for every level and every square, and averaged along the river: asked only where a level has its points it
   *  jumped with every new level. half: of the river at the sea; left: metres to the sea. */
  beside(land, id, sea, half, left) {
    if (left > half * 12 || left < -half * 2.5 - 14) return 0; const len = land.rivers.len[id], known = land.opened ||= new Map(), step = half * .5, at = left / step; let one = 0, two = 0, all = 0;
    for (let j = Math.ceil(at - 3); j <= at + 3; j++) { const w = (1 - ((j - at) / 3) ** 2) ** 2, key = id * 1024 + j + 512; let o = known.get(key); if (o === undefined) known.set(key, o = this.edges(land, id, clamp(sea - j * step / len * 24, 0, LAST))); one += o[0] * w; two += o[1] * w; all += w; }
    return Math.round(one / all * 255) + two / all * .99;
  }
  /** The two edges of river id at u: is there open water beyond them? */
  edges(land, id, u) {
    land.along(id, u, Q); const [x, y, z, tx, ty, tz, half] = [Q[0], Q[1], Q[2], Q[3], Q[4], Q[5], Q[7]], ax = y * tz - z * ty, ay = z * tx - x * tz, az = x * ty - y * tx, d = half * 1.04 * M / (span3(ax, ay, az) || 1), e = {};
    return [-1, 1].map(k => { const px = x + ax * d * k, py = y + ay * d * k, pz = z + az * d * k, l = 1 / span3(px, py, pz); land.look(px * l, py * l, pz * l, 0, null, e); const g = clamp(-e.coast * land.shape.cellM * .5 / (half * .04), 0, 1); return g * g * (3 - 2 * g); });
  }
  /** How far along its last reach a river meets the sea: the land knows it to some hundred metres, this to one. */
  shore(land, r) {
    if (this.shores?.land !== land) this.shores = { land, at: new Map() }; let u = this.shores.at.get(r); if (u !== undefined) return u; const R = land.rivers, e = {}; let a = Math.max(0, R.mouth[r] - 1), b = R.meets[r] || R.mouth[r];
    for (let k = 0; k < 9; k++) { const c = (a + b) / 2; land.along(r, c, Q); land.look(Q[0], Q[1], Q[2], 0, null, e); if (e.coast < 0) b = c; else a = c; } this.shores.at.set(r, b); return b;
  }
  /** How much each reach counts on a map, at its two ends: the half width of its water, and more where a town of this recording lies on it: then all
   *  the way down to the sea, and tapering off upstream, so that the river people live by does not begin or end in the middle of a country. */
  ranks(land) {
    const R = land.rivers, n = R.n, L = LAST + 1, live = new Float32Array(n), a = new Float32Array(n), b = new Float32Array(n);
    for (const i of this.towns()) { const r = R.spotOn[i * 3]; if (i >= 0) for (let q = r, k = 0; q >= 0 && !live[q] && k < n; k++) { live[q] = TOWN; q = R.next[q]; } }          // all the way down
    for (let r = 0; r < n; r++) a[r] = R.half[r * L]; for (let r = 0; r < n; r++) if (R.end[r] === 0 && R.next[r] >= 0) a[R.next[r]] = Math.max(a[R.next[r]], R.half[r * L + LAST]);          // a stretch begins no thinner than what flows into it
    for (let more = true, k = 0; more && k < 40; k++) { more = false; for (let r = 0; r < n; r++) { const A = a[r], B = b[r]; b[r] = Math.max(R.half[r * L + LAST], live[r], R.end[r] === 0 && R.next[r] >= 0 ? a[R.next[r]] : 0); a[r] = Math.max(a[r], live[r], b[r] * .6); if (a[r] !== A || b[r] !== B) more = true; } }          // the list is not everywhere in the order of the water
    this.rank = { land, a, b };
  }
  rankAt(land, id, u) { if (this.rank?.land !== land) this.ranks(land); const { a, b } = this.rank, k = u / LAST; return a[id] + (b[id] - a[id]) * k; }
  /** Other towns are known now: the ink of the rivers, not their course. */
  rerank() {
    const land = this.source.now; if (!land) return; this.ranks(land); const R = this.R, L = PT * 4;
    for (const t of this.map.values()) if (t.at >= 0) { for (let p = t.at; p < t.at + t.n; p++) { const o = p * L, id = land.rivers.reachOf[R[o + 11]]; if (id >= 0) R[o + 12] = this.rankAt(land, id, R[o + 7] / land.rivers.len[id] * LAST); } for (let l = Math.floor(t.at / PTS); l <= Math.floor((t.at + t.n - 1) / PTS); l++) this.river.addLayerUpdate(l); } this.river.needsUpdate = true;
  }
  /** A step along a river from (r, u), over the end of a reach where the next goes on in the same bed: both squares then say the same. */
  onward(land, r, u, out) { const R = land.rivers; if (u > LAST) { if (R.end[r] === 0 && R.next[r] >= 0) { const l = R.len[r]; r = R.next[r]; u = Math.min((u - LAST) * l / R.len[r], LAST); } else u = LAST; } else if (u < 0) { if (R.main[r] >= 0) { const l = R.len[r]; r = R.main[r]; u = Math.max(0, LAST + u * l / R.len[r]); } else u = 0; } land.along(r, u, out); }
  /** Does a reach begin in a lake? Otherwise where nothing flows into it there is a spring. */
  fromLake(land, r) { const l = land.rivers.lakes; if (!l?.length) return false; land.along(r, 0, Q); for (let i = 0; i < l.length; i += 5) if (span3(l[i] - Q[0], l[i + 1] - Q[1], l[i + 2] - Q[2]) < l[i + 3] * 1.6 && shoreOf(l, i, Q[0], Q[1], Q[2], 0) < .25) return true; return false; }
  streams(t, r) {
    const out = [], seg = [], late = [], land = this.source.now, { dir: D, data: A, start, reach } = r, L = 2 ** t.level, sc = t.scale, side = (sc * .16) ** 2, high = sc * (t.level < 9 ? .07 : .01), least = sc * .0032, uv = [], F = t.face; let total = 0, broad = 0;
    const X = (p, o) => D[p * 3 + o];
    for (let k = 0; k < reach.length; k++) {
      const a = start[k], b = start[k + 1]; if (b - a < 2) continue; let most = 0; for (let p = a; p < b; p++) if (A[p * 4 + 1] > most) most = A[p * 4 + 1]; if (Math.max(most, this.rankAt(land, reach[k], A[a * 4 + 3]), this.rankAt(land, reach[k], A[b * 4 - 1])) < least) continue; if (most > broad) broad = most;
      uv.length = 0; for (let p = a; p < b; p++) { const c = faceOn(F, X(p, 0), X(p, 1), X(p, 2)); uv.push(((c[0] + 1) / 2 * L - t.i) * N, ((c[1] + 1) / 2 * L - t.j) * N); }
      const quad = p => { const u = (uv[(p - a) * 2] + uv[(p - a) * 2 + 2]) / 2, v = (uv[(p - a) * 2 + 1] + uv[(p - a) * 2 + 3]) / 2; return (u >= N / 2 ? 1 : 0) + (v >= N / 2 ? 2 : 0); };
      // a side stream ends inside the greater one and the two waters are one: near its end every point knows how far it is from the middle of the greater one
      const into = land.rivers.end[reach[k]] === 1 ? land.rivers.next[reach[k]] : -1, cut = new Map();
      if (into >= 0 && land.rivers.half[into * (LAST + 1) + Math.floor(land.rivers.join[reach[k]])] > sc * .1) { let side_ = 1; for (let p = b - 1; p >= a && A[p * 4 + 3] > LAST - 6; p--) {
        let d = 9, w = 1, off = 0; const c = land.rivers.join[reach[k]], e = [0, 0, 0]; for (let g = -32; g <= 24; g++) { land.along(into, clamp(c + g / 32, 0, LAST), Q); const n = span3(X(p, 0) - Q[0], X(p, 1) - Q[1], X(p, 2) - Q[2]); if (n >= d) continue; d = n; w = Q[7]; let nx = Q[1] * Q[5] - Q[2] * Q[4], ny = Q[2] * Q[3] - Q[0] * Q[5], nz = Q[0] * Q[4] - Q[1] * Q[3]; const l = 1 / (span3(nx, ny, nz) || 1); e[0] = nx * l; e[1] = ny * l; e[2] = nz * l; off = ((X(p, 0) - Q[0]) * e[0] + (X(p, 1) - Q[1]) * e[1] + (X(p, 2) - Q[2]) * e[2]) / M / w; }
        if (Math.abs(off) > .2) side_ = Math.sign(off); const far = d / M / w > 6; cut.set(p, far ? [9 * side_, 0, 0, 0] : [off, e[0] / w, e[1] / w, e[2] / w]); if (far) break;
      } if (cut.size) { const from = Math.min(...cut.keys()); for (let p = from - 1; p >= a; p--) cut.set(p, [9 * side_, 0, 0, 0]); } }
      const R = land.rivers, id = reach[k], len = R.len[id], spring = R.main[id] < 0 && !this.fromLake(land, id), sea = R.end[id] === 2 ? this.shore(land, id) : 1e9, atSea = sea > 1e8 ? 0 : (land.along(id, Math.min(sea, LAST), Q), Q[7]);
      // leave out points that hardly bend the line, sideways or up and down; near the sea none further apart than a quarter of the river's width (its banks open there, see `beside`, and with fewer points each level saw them open elsewhere), and never across the middle of the square
      const keep = [a]; for (let from = a; from < b - 1;) {
        let to = from + 1; const q0 = quad(from);
        far: while (to < b - 1 && quad(to) === q0 && to - from < 40 && !((sea - A[to * 4 + 3]) * len / 24 < most * 13 && (A[to * 4 + 7] - A[from * 4 + 3]) * len / 24 > most * .5) && !(Math.abs(cut.get(to + 1)?.[0] ?? 9) < 9)) { const e = to + 1, ex = X(e, 0) - X(from, 0), ey = X(e, 1) - X(from, 1), ez = X(e, 2) - X(from, 2), l2 = ex * ex + ey * ey + ez * ez; for (let p = from + 1; p < e; p++) { const px = X(p, 0) - X(from, 0), py = X(p, 1) - X(from, 1), pz = X(p, 2) - X(from, 2), s = clamp((px * ex + py * ey + pz * ez) / l2, 0, 1), dx = px - ex * s, dy = py - ey * s, dz = pz - ez * s; if ((dx * dx + dy * dy + dz * dz) / M / M > side || Math.abs(A[p * 4] - A[from * 4] - (A[e * 4] - A[from * 4]) * s) > high) break far; } to = e; }
        keep.push(to); from = to;
      }
      const step = Math.max(8, sc) * 24 / len;
      for (let i = 0; i < keep.length; i++) {
        const p = keep[i], x = X(p, 0), y = X(p, 1), z = X(p, 2), e = keep[Math.min(keep.length - 1, i + 1)], up = A[p * 4], u = A[p * 4 + 3], run = spring ? u * len / 24 : 1e5, half = A[p * 4 + 1] * (run < 900 ? .2 + .8 * run / 900 * (2 - run / 900) : 1), rr = 1 + Math.max(0, up) * RELIEF * M;
        this.onward(land, id, u + step, Q); let tx = Q[0], ty = Q[1], tz = Q[2]; this.onward(land, id, u - step, Q); tx -= Q[0]; ty -= Q[1]; tz -= Q[2];         // the way it runs, the same number of metres up and down the stream: taken from the points beside it, two points a hand apart faced different ways and the bands between them folded over each other, a dark hair across the river
        let ax = y * tz - z * ty, ay = z * tx - x * tz, az = x * ty - y * tx; const l = 1 / (span3(ax, ay, az) || 1);
        if ((sea - u) * len / 24 < half * 12.5 + 70) t.shore = true;          // the water takes on the colour of the sea from here down (`salt` in WATER_FRAG): so in every square, or it changed in one line across the river where a square without a shore ends
        const sides = half > sc * .1 ? this.beside(land, id, sea, atSea, (sea - u) * len / 24) : 0;
        const above = t.up ? Math.max(A[p * 4 + 2], this.on(t.up, (t.i & 1) * N / 2 + uv[(p - a) * 2] / 2, (t.j & 1) * N / 2 + uv[(p - a) * 2 + 1] / 2)) : up; const j = cut.get(p) || FREE;
        out.push(x * rr - t.c[0], y * rr - t.c[1], z * rr - t.c[2], half, ax * l, ay * l, az * l, u * len / 24, above - up, sides, sea > 1e8 ? 1e5 : u <= sea ? (sea - u) * len / 24 : -(half * 2.5 + 14) * (u - sea) / Math.max(1e-6, Math.min((R.meets[id] || R.mouth[id]) - sea, (half * 2.5 + 14) / len * 24)), R.cellOf[id], this.rankAt(land, id, u), j[0], j[1] * ax * l + j[2] * ay * l + j[3] * az * l, run);
        if (i < keep.length - 1) (Math.abs((cut.get(e) || FREE)[0]) < 9 ? late : seg).push(total + i, quad(p));
      }
      total += keep.length;
    }
    t.wide = (broad * 1.3 + 5) * M; if (!total) return; let at = this.alloc(total); if (at < 0) { for (const o of [...this.map.values()].filter(o => o.at >= 0 && o.level > BASE && o.used < this.tick - 2).sort((a, b) => a.used - b.used)) { this.drop(o); at = this.alloc(total); if (at >= 0) break; } } if (at < 0) return;
    t.at = at; t.n = total; t.joins = seg.length; t.segs = Int32Array.from(seg.concat(late)); this.R.set(out, at * PT * 4); for (let l = Math.floor(at / PTS); l <= Math.floor((at + total - 1) / PTS); l++) this.river.addLayerUpdate(l); this.river.needsUpdate = true;
  }

  // ---- what this picture is made of ---------------------------------------------------------------------------------------
  /** eye: camera in planet radii; see(x, y, z, r, middle, half its angle, top, corners, slack): may a ball around a point relative to the eye be seen?; near: distances
   *  below which a level is split. still: everything at once, for pictures of tests. */
  choose(eye, see, near, dt, still) {
    this.tick++; this.still = still; this.eye = eye; this.see = see; this.near = near; this.dt = dt; this.count = 0; this.held = 0; this.lowest = this.lending; this.lending = 99; this.missing = 0; this.fading = this.wetting = 0; this.L = 1 / Math.sqrt(eye.x * eye.x + eye.y * eye.y + eye.z * eye.z);
    // From which share of its distance a square goes over to the coarser one. Its finer neighbour ends on this square's own shape, so along their edge, at most the finer
    // distance (half of this one) and a square's breadth away, it must still have that shape: earlier, and the ground tears open there
    this.from = clamp(.51 + .53 * 2 * HALF / 2 ** 6 / (near[6] * this.tight), .52, .95);
    for (const t of this.map.values()) { if (t.level !== BASE) continue; t.used = this.tick; if (this.seen(t.face, BASE, t.i, t.j, t.c, t.lo, t.hi, t)) this.visit(t); }
    // room for all of them, always: with too many wanted the far ones are drawn coarser
    const full = (this.held + 96) / this.slots; if (full > .94) this.tight *= .94; else if (full < .8 && this.tight < 1) this.tight = Math.min(1, this.tight * 1.004);
    if (this.count) { this.table.needsUpdate = true; }
    this.lines(); this.stir = false;
  }
  /** Would `choose` find for the same view what it found last? Nothing came, went or changed since, and nothing is on its way into the picture. What is asked for stays asked for: `tick` counts choices, not pictures. */
  get steady() { return !this.stir && !this.old && !this.easing.size && !this.fading && !this.wetting && !(this.tight < 1 && this.held + 96 < this.slots * .8) && (this.held + 96) / this.slots <= .94; }
  /** Could any of it be in the picture? Its rivers count too: they are wider than the squares their middle runs through. a: its bottom, or the eye if that is lower yet, in a hollow the square is too coarse to know of. */
  seen(f, level, i, j, c, lo, hi, t = null, q = -1) { const pad = t ? t.wide : 0, half = HALF / 2 ** level, b = 1 + Math.max(0, hi) * RELIEF * M, a = Math.min(1 + Math.max(0, lo) * RELIEF * M, Math.max(1, 1 / this.L)), mid = (a + b) / 2, E = this.eye, x = c[0] * mid - E.x, y = c[1] * mid - E.y, z = c[2] * mid - E.z, r = span3(half * mid, (b - a) / 2, 0); this.dist = Math.max(0, span3(x, y, z) - r); return this.see(x, y, z, r + pad, c, half + pad, b, t ? this.corners(t, q) : null, r * half * .5 + (b - a) + pad); }
  /** Its four corners, or those of a quarter of it, from the eye. */
  corners(t, q) { const K = this.K ||= new Float64Array(12), P = this.P, o = t.slot * G * G * 4, E = this.eye; for (let k = 0; k < 4; k++) { const p = o + (q < 0 ? (k & 1) * N + (k >> 1) * N * G : ((k & 1) + (q & 1)) * N / 2 + ((k >> 1) + (q >> 1)) * N / 2 * G) * 4; K[k * 3] = P[p] + t.c[0] - E.x; K[k * 3 + 1] = P[p + 1] + t.c[1] - E.y; K[k * 3 + 2] = P[p + 2] + t.c[2] - E.z; } return K; }
  visit(t) {
    t.used = this.tick; this.held++; const d = this.dist, l = t.level; if (t.stale) this.want(t.face, l, t.i, t.j, l + Math.min(9, d * 20));
    // a square that comes while its place is on screen grows out of the coarser one
    if (t.born === null || t.drawn < this.tick - 2 && !(t.up?.lent > this.tick - 3)) t.born = this.still || !(t.up?.lent > this.tick - 3) ? 1 : 0; else if (t.born < 1) t.born = Math.min(1, t.born + this.dt / .24); t.drawn = this.tick; if (t.born < 1) this.fading++;
    if (l < DEEPEST && d < this.near[l] * this.tight && t.born >= 1 && !t.bare && this.count < this.rows - 60) {
      const c = kid, s = 1 / 2 ** (l + 1);
      for (let q = 0; q < 4; q++) {
        const k = t.kids[q], moved = k?.stale && !t.stale, seen = k && this.seen(k.face, k.level, k.i, k.j, k.c, k.lo, k.hi, k);
        // moved: the land there has changed. By its old shape it is out of the picture, by the new one of this square it may well be in it: then that is drawn until the new one is here
        if (seen) { this.visit(k); continue; } if (k && !moved) { this.held++; continue; }
        const i = t.i * 2 + (q & 1), j = t.j * 2 + (q >> 1); middle(t.face, -1 + (2 * i + 1) * s, -1 + (2 * j + 1) * s, c); if (!this.seen(t.face, l + 1, i, j, c, t.lo - (t.hi - t.lo) * .2, t.hi + (t.hi - t.lo) * .2, t, q)) continue; this.held++;
        this.want(t.face, l + 1, i, j, l + Math.min(9, this.dist * 20)); this.missing++; t.lent = this.tick; if (l < this.lending) this.lending = l; this.row(t, q, c, i, j);
      }
    } else this.row(t, -1, t.c, t.i, t.j);
  }
  row(t, q, c, i, j) {
    if (this.count >= this.rows) return; const o = this.count * INFO * 4, I = this.info, E = this.eye, level = q < 0 ? t.level : t.level + 1, up = q < 0 ? t.up : t, L = 2 ** level, near = this.near[level - 1] * this.tight;
    I[o] = c[0] - E.x; I[o + 1] = c[1] - E.y; I[o + 2] = c[2] - E.z; I[o + 3] = t.slot;
    if (up) { I[o + 4] = up.c[0] - E.x; I[o + 5] = up.c[1] - E.y; I[o + 6] = up.c[2] - E.z; I[o + 7] = up.slot; I[o + 8] = near * this.from; I[o + 9] = near * .985; I[o + 10] = q < 0 ? t.born * t.born * (3 - 2 * t.born) : -1; I[o + 11] = q < 0 ? t.q : q; }
    else { I[o + 4] = I[o]; I[o + 5] = I[o + 1]; I[o + 6] = I[o + 2]; I[o + 7] = t.slot; I[o + 8] = 1e6; I[o + 9] = 2e6; I[o + 10] = 1; I[o + 11] = -1; }
    if (q < 0 && t.wetAt < 1) this.wetting++, t.wetAt = this.still ? 1 : Math.min(1, t.wetAt + this.dt / .9);
    I[o + 12] = -1 + i * 2 / L; I[o + 13] = -1 + j * 2 / L; I[o + 14] = 2 / L; I[o + 15] = t.face; for (let k = 0; k < 3; k++) I[o + 16 + k] = (c[k] / M) % 1024; I[o + 19] = Math.max(Math.PI / 2 / L / N * .8, this.hem(t) * 1.3 * RELIEF * M); I[o + 20] = c[0]; I[o + 21] = c[1]; I[o + 22] = c[2]; I[o + 23] = t.wetAt + (t.shore ? 2 : 0);
    this.list[this.count] = t; this.quad[this.count++] = q;
  }
  /** Two coarser shapes may meet at its edge, and as many as there are to the coarsest square that stands in for others now. */
  hem(t) { let e = 0, n = 0; for (let a = t; a && (n < 2 || a.level > this.lowest); a = a.up, n++) e += a.err || 0; return e; }
  /** The squares under a few places in the middle of the picture, down to the finest that will be needed there: asked for at once, all levels together. One after the other each had to come, and to fade in, before the next was sent for. */
  scout(places) {
    if (!this.source.now || !this.based) return; const E = this.eye; for (const p of places) {
      const c = faceCoords(p.x, p.y, p.z), f = c.f, a = (c.a + 1) / 2, b = (c.b + 1) / 2, r = this.up(p.x, p.y, p.z), g = 1 + (r === r ? r : 0) * RELIEF * M, d = span3(p.x * g - E.x, p.y * g - E.y, p.z * g - E.z);
      for (let l = BASE + 1; l <= DEEPEST && d < this.near[l - 1] * this.tight * .96; l++) { const L = 1 << l, i = clamp(Math.floor(a * L), 0, L - 1), j = clamp(Math.floor(b * L), 0, L - 1), t = this.map.get(keyOf(f, l, i, j)); if (!t) this.want(f, l, i, j, l * .5); else if (t.used < this.tick - 1) t.used = this.tick - 1; }
    }
  }
  /** Stretches of river of the squares drawn: [point, row] each. Only when the squares changed. The ends of side streams after everything: they lie on the greater river. */
  lines() {
    let s = this.count; for (let k = 0; k < this.count; k++) s = (s * 31 + this.list[k].slot * 5 + this.quad[k] + 1) % 9007199254; if (s === this.sum) return; this.sum = s; const out = this.seg; let n = 0;
    for (let last = 0; last < 2; last++) for (let k = 0; k < this.count; k++) { const t = this.list[k], q = this.quad[k], g = t.segs; if (!g) continue; for (let i = last ? t.joins : 0, e = last ? g.length : t.joins; i < e && n < out.length; i += 2) { if (q >= 0 && g[i + 1] !== q) continue; out[n++] = t.at + g[i]; out[n++] = k; } }
    this.segs = n / 2; this.segVersion++;
  }
  /** Nothing missing, nothing on its way, nothing fading? */
  get calm() { return !this.missing && !this.come.length && !this.easing.size && !this.fading && ![...this.wanted.values()].some(w => w.keep || w.tick >= this.tick - 2) && this.based && this.map.size >= 96; }

  /** Metres above the sea of what is drawn at a direction (the water where it is lake or sea); NaN before the first square. */
  up(x, y, z) {
    const { f, a, b } = faceCoords(x, y, z), l = 1 << BASE, u = (a + 1) / 2, v = (b + 1) / 2; let t = this.map.get(keyOf(f, BASE, clamp(Math.floor(u * l), 0, l - 1), clamp(Math.floor(v * l), 0, l - 1))); if (!t) return NaN;
    for (;;) { const L = 2 ** (t.level + 1), q = (clamp(Math.floor(u * L), 0, L - 1) & 1) + 2 * (clamp(Math.floor(v * L), 0, L - 1) & 1), k = t.kids[q]; if (!k || k.drawn < this.tick - 1) break; t = k; }
    const L = 2 ** t.level, U = (u * L - t.i) * N, V = (v * L - t.j) * N, lakes = this.lakes; let h = this.on(t, U, V);
    if (t.up && t.lent !== this.tick && this.near) {                          // half way over to the coarser square, as VERT in shaders/globe-surface.js has it (`turning`)
      const E = this.eye, r = 1 + h * RELIEF * M, n = this.near[t.level - 1] * this.tight, k = Math.max(clamp((Math.hypot(x * r - E.x, y * r - E.y, z * r - E.z) / n - this.from) / (.985 - this.from), 0, 1), 1 - t.born * t.born * (3 - 2 * t.born));
      if (k > 0) h += (this.on(t.up, (U + (t.i & 1) * N) / 2, (V + (t.j & 1) * N) / 2) - h) * k;
    }
    for (const i of t.lakes) if (lakes && shoreOf(lakes, i, x, y, z, t.scale) < 0 && lakes[i + 4] > h) return lakes[i + 4]; return Math.max(0, h);
  }
  dispose() { this.gone = true; this.off(); for (const w of this.wanted.values()) this.source.forget(w.p); for (const t of [this.pos, this.att, this.river, this.table]) t.dispose(); this.map.clear(); }
}
/** On which side of the shore a point is and how many points off it: + in the water, 2 and more is 2. Told by the land's own `coast`, which is even
 *  on both sides: heights would make steps where a cliff stands by a shallow, and lines beside the shore where a flat beach ends.
 *  A place well inland whose ground lies below the sea is the bed of a river, and its water is drawn as a river: called sea, a river had green shallows between banks like stairs. Only its last stretch is sea.
 *  inland: what `coast` grows by from one point to the next, going straight inland. */
export function shoreline(h, coast, o, inland) { const e = h[o], c = coast[o], sea = clamp(e * -.5, -2, 2), k = clamp((c - .3) / .15, 0, 1); return (c < 0 === e < 0 ? -clamp(c / inland, -OFF, OFF) : k ? sea * (1 - k) - k * clamp(c / inland, 1, OFF) : sea) || -1e-5; }
/** Are there both land and sea among a point and its eight neighbours? Then RISE is how the land there rises from one point to the next, along the two sides of the square. */
const RISE = [0, 0];
function shore(h, o) {
  let n = 0; for (let v = -m; v <= m; v += m) for (let u = -1; u <= 1; u++) if (h[o + v + u] >= 0) n++; if (!n || n === 9) return false;
  let a = 0, b = 0, na = 0, nb = 0; for (let k = -1; k <= 1; k++) for (let d = -1; d < 1; d++) { let p = h[o + k * m + d], q = h[o + k * m + d + 1]; if (p >= 0 && q >= 0) { a += q - p; na++; } p = h[o + d * m + k]; q = h[o + d * m + m + k]; if (p >= 0 && q >= 0) { b += q - p; nb++; } }
  RISE[0] = na ? a / na : 0; RISE[1] = nb ? b / nb : 0; return true;
}
/** Is there nothing but water round a point? */
function open(h, o) { for (let v = -m; v <= m; v += m) for (let u = -1; u <= 1; u++) if (h[o + v + u] >= 0) return false; return true; }
/** How deep the sea is beside a point on land, on its logarithm: so the shallows end along the shore and not along the triangles. */
function beside(h, o, deep) { let s = 0, n = 0; for (let v = -m; v <= m; v += m) for (let u = -1; u <= 1; u++) { const e = h[o + v + u]; if (e < 0) { s += Math.log1p((deep ? deep[o + v + u] : -e) * .5); n++; } } return n ? s / n : 0; }
const FREE = [9, 0, 0, 0], kid = new Float64Array(3), ab = [0, 0], Q = new Float64Array(8);
function middle(f, a, b, out) { const F = f * 9, s = Math.tan(a * QUARTER), w = Math.tan(b * QUARTER), x = FACES[F] + FACES[F + 3] * s + FACES[F + 6] * w, y = FACES[F + 1] + FACES[F + 4] * s + FACES[F + 7] * w, z = FACES[F + 2] + FACES[F + 5] * s + FACES[F + 8] * w, l = 1 / Math.sqrt(x * x + y * y + z * z); out[0] = x * l; out[1] = y * l; out[2] = z * l; }
function faceOn(f, x, y, z) { const F = f * 9, w = x * FACES[F] + y * FACES[F + 1] + z * FACES[F + 2]; ab[0] = Math.atan((x * FACES[F + 3] + y * FACES[F + 4] + z * FACES[F + 5]) / w) / QUARTER; ab[1] = Math.atan((x * FACES[F + 6] + y * FACES[F + 7] + z * FACES[F + 8]) / w) / QUARTER; return ab; }
