// Which roads there are now, who uses them, and their lines, for layers/flows.js and, as `ctx.roads`, for everybody else.
//
// A road is trodden: every season in which loads go between two towns wears it in, a year and a half makes it whole, and it takes some
// ten years to grow over afterwards. That is read from every recorded moment of the twelve years before the one shown (class Past), so
// the same year has the same roads, whichever way one came to it, and none comes or goes from one moment to the next.
// The lines are the land's (land/roads.js); nothing here invents one.
// No three.js, so that Node can test it (tests/viewer_flows.mjs).
import { seats, SEA } from './land/index.js';
import { bankWide } from './land/rivers.js';
import { RELIEF, M } from './grid.js';

const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const BIG = 1 << 21, STAYS = 5, GONE = 12;            // years after a load when what it trod begins to grow over, and when that is gone
/** Tonnes a week that make an ordinary road: about the middle one of all loads between two towns in every recording there is. The same for all planets and all
 *  years: measured against the busiest trade of a history, the roads of a past year changed whenever the history went on to a busier one. */
const LOAD = .006;
const TREAD = 1.5, FLOW = 1.5;                          // years of loads that make a road; years over which what goes on it is taken together

/** What went from town to town in the recorded moments, and what that makes of the roads. Moments not read yet count as the nearest one
 *  that is known, so there is something true to see at once; `lack` says what is still to be read. */
class Past {
  constructor(data) { this.data = data; this.clear(); }
  clear() { this.epoch = this.data.epoch; this.recs = new Map(); this.known = []; this.asked = new Map(); this.states = new Map(); this.learnt = (this.learnt || 0) + 1; }
  add(i, sites, pair) {
    if (this.recs.has(i)) return; const S = this.data.S, R = sites.rows, id = [], w = [], at = new Map();
    for (let r = 0; r < sites.n; r++) { const o = r * sites.stride, a = R[o]; for (let k = 0; k < 6; k++) { const b = R[o + S.l0 + k * 2], t = R[o + S.t0 + k * 2]; if (!(b >= 0 && t > 0) || b === a) continue; const n = pair(a, b).n; let j = at.get(n); if (j === undefined) { at.set(n, j = id.length); id.push(n); w.push(0, 0); } w[j * 2 + (a > b ? 1 : 0)] += t; } }
    this.recs.set(i, { id: Int32Array.from(id), w: Float32Array.from(w), tread: null, use: null });
    let k = this.known.length; while (k && this.known[k - 1] > i) k--; this.known.splice(k, 0, i); this.learnt++;
  }
  nearest(i) { const K = this.known; let a = 0, b = K.length - 1; if (b < 0) return null; while (b - a > 1) { const m = a + b >> 1; if (K[m] <= i) a = m; else b = m; } return this.recs.get(Math.abs(K[a] - i) <= Math.abs(K[b] - i) ? K[a] : K[b]); }
  /** For the recorded moment f: five numbers for each pair, how far there is a road 0..1, how trodden, t/week there and back, and how steadily 0..1. */
  state(f, ways, count) {
    const key = this.states.get(f); if (key && key.learnt === this.learnt) return key.v; if (this.states.size > 3) this.states.clear();
    const Y = ways.year, stays = STAYS * Y, gone = Math.ceil(GONE * Y), flow = Math.max(6, FLOW * Y), whole = Math.max(6, TREAD * Y), v = new Float32Array(count * 5), sum = new Float32Array(count); let all = 0;
    for (let ago = 0; ago < gone; ago++) {
      const q = this.nearest(Math.max(0, f - ago)); if (!q) break; const k = 1 - smooth(stays, gone, ago), h = Math.max(0, 1 - ago / flow), { id, w } = q; all += h;
      if (!q.tread) { q.tread = Float32Array.from(id, (_, j) => ways.tread(w[j * 2] + w[j * 2 + 1])); q.use = Float32Array.from(id, (_, j) => ways.use(w[j * 2] + w[j * 2 + 1])); }
      for (let j = 0; j < id.length; j++) { const n = id[j], o = n * 5, t = q.tread[j] * k; v[o] += t; v[o + 1] += q.use[j] * t; sum[n] += t; if (h) { v[o + 2] += w[j * 2] * h; v[o + 3] += w[j * 2 + 1] * h; v[o + 4] += q.tread[j] * h; } }
    }
    for (let n = 0; n < count; n++) { const o = n * 5; v[o + 1] /= sum[n] || 1; v[o] = smooth(.05, 1, v[o] / whole); v[o + 2] /= all || 1; v[o + 3] /= all || 1; v[o + 4] /= all || 1; }
    this.states.set(f, { v, learnt: this.learnt }); return v;
  }
  /** Read what is in memory. */
  look(view, pair) {
    const { data } = this, P = data.perChunk; if (this.epoch !== data.epoch) this.clear();
    for (const f of [view.a, view.b]) if (f) this.add(f.i, f.sites, pair); if (this.keysRead !== data.keys.size || this.keysOf !== this.epoch) { this.keysRead = data.keys.size; this.keysOf = this.epoch; for (const f of data.keys.values()) this.add(f.i, f.sites, pair); }
    if (data.chunks) for (const [k, c] of data.chunks) { const n = c.frames.length; if (!n || this.recs.has(k * P + n - 1) && this.recs.has(k * P + (n >> 1))) continue; for (const f of c.frames) this.add(f.i, f.sites, pair); }
  }
  /** Is anything of the years before t still to be read? Fetches it, the nearest first, when the page has nothing more urgent to load. */
  lack(t, year, pair) {
    const { data } = this, P = data.perChunk, m = data.manifest; if (!data.chunks || !m?.chunks) return false; const last = Math.min(data.frames - 1, Math.ceil(t)), from = Math.max(0, last - Math.ceil(GONE * year)); let miss = false;
    for (let k = Math.floor(last / P); k >= Math.floor(from / P); k--) {
      const end = Math.min(last, (k + 1) * P - 1), a = Math.max(from, k * P); let whole = true; for (let i = a; i <= end; i++) if (!this.recs.has(i)) { whole = false; break; } if (whole) continue; const tries = this.asked.get(k) || 0; if (tries > 3) continue; miss = true;
      if (this.busy || data.rush || data.jobs?.size || !data.chunks.size && !data.keys.size) break; const path = m.chunks[k], epoch = this.epoch; if (!path) continue; this.asked.set(k, tries + 1); this.busy = true;
      data.call({ type: 'chunk', path, F: m.fields.length, C: data.C, nSite: m.site_fields.length, nPerson: m.person_fields.length, fresh: data.live }, {}).then(d => { if (d && epoch === data.epoch && epoch === this.epoch) for (let j = 0; j + 1 < d.siteAt.length; j++) { const s = m.site_fields.length; this.add(k * P + j, { rows: d.sites.subarray(d.siteAt[j] * s, d.siteAt[j + 1] * s), stride: s, n: d.siteAt[j + 1] - d.siteAt[j] }, pair); } }).catch(() => {}).finally(() => { this.busy = false; }); break;
    }
    return miss;
  }
}

/** A line on the planet with every point it has, and how much it would be missed: far off, only what one could see is drawn. */
export class Line {
  /** dir: unit vectors, up: metres above the sea, s: metres along. */
  constructor(dir, up, s, kind, n) {
    this.n = n; this.dir = dir; this.up = up; this.s = s; this.kind = kind; const p = this.p = new Float64Array(n * 3), w = this.worth = new Float32Array(n);
    for (let i = 0; i < n; i++) { const r = 1 + Math.max(up[i], 0) * RELIEF * M; p[i * 3] = dir[i * 3] * r; p[i * 3 + 1] = dir[i * 3 + 1] * r; p[i * 3 + 2] = dir[i * 3 + 2] * r; }
    // the farthest point from the chord is worth its distance in metres, and never more than the one that split the line before it
    w[0] = w[n - 1] = Infinity; const todo = [0, n - 1, Infinity];
    while (todo.length) {
      const most = todo.pop(), b = todo.pop(), a = todo.pop(); if (b - a < 2) continue; const ax = p[a * 3], ay = p[a * 3 + 1], az = p[a * 3 + 2], ux = p[b * 3] - ax, uy = p[b * 3 + 1] - ay, uz = p[b * 3 + 2] - az, uu = ux * ux + uy * uy + uz * uz || 1e-30; let far = -1, at = a + 1;
      for (let i = a + 1; i < b; i++) { const x = p[i * 3] - ax, y = p[i * 3 + 1] - ay, z = p[i * 3 + 2] - az, t = clamp((x * ux + y * uy + z * uz) / uu, 0, 1), d = (x - ux * t) ** 2 + (y - uy * t) ** 2 + (z - uz * t) ** 2; if (d > far) { far = d; at = i; } }
      const d = w[at] = Math.min(most, Math.sqrt(far) / M); todo.push(a, at, d, at, b, d);
    }
    // where a road goes over to a deck or the sea, the point stays: something changes there
    for (let i = 1; i < n; i++) if (!kind[i] !== !kind[i - 1]) { w[i] = Math.max(w[i], 40); w[i - 1] = Math.max(w[i - 1], 40); }
    this.levels = [Uint32Array.from({ length: n }, (_, i) => i)]; for (let least = 1; ; least *= 4) { const l = this.levels[this.levels.length - 1].filter(i => w[i] > least); this.levels.push(l); if (l.length < 4 || least > 4096) break; }
    const m = (n >> 1) * 3; this.mid = p.slice(m, m + 3); let r = 0; for (let i = 0; i < n; i++) r = Math.max(r, (p[i * 3] - p[m]) ** 2 + (p[i * 3 + 1] - p[m + 1]) ** 2 + (p[i * 3 + 2] - p[m + 2]) ** 2); this.r = Math.sqrt(r);
  }
  /** Numbers of points among which are all that are worth more than `least` metres. */
  points(least) { let k = 0; while (k + 1 < this.levels.length && 4 ** k <= least) k++; return this.levels[k]; }
}

/** Nobody wades here: where the land has a ford, a small bridge is built from bank to bank. A road seen through water looks like one that was drowned, and
 *  one that dips into a cut bank is hidden by the ground as soon as that is drawn coarser. The line stays the land's; only its height changes near the brook. */
export function bridged(W, L) {
  if (!W || !L || !W.crossings.some(c => c.kind === 'ford')) return W;
  let P = Array.from({ length: W.n }, (_, i) => ({ s: W.s[i], x: W.dir[i * 3], y: W.dir[i * 3 + 1], z: W.dir[i * 3 + 2], up: W.up[i], kind: W.kind[i] }));
  const crossings = W.crossings.map(c => {
    if (c.kind !== 'ford') return c; const span = c.half + bankWide(c.half) + 1.5, a = Math.max(.5, c.s - span), b = Math.min(W.length - .5, c.s + span);
    // the height comes from the crossing alone, so that it is the very same for every way that goes over it, there or back
    const [px, py, pz] = c.place, [dx, dy, dz] = c.dir, side = [py * dz - pz * dy, pz * dx - px * dz, px * dy - py * dx], high = (e, w) => { const [x, y, z] = [0, 1, 2].map(d => c.place[d] + (c.dir[d] * e * span + side[d] * w) * M), l = 1 / Math.sqrt(x * x + y * y + z * z); return L.height(x * l, y * l, z * l); };
    const bank = e => { const mid = high(e, 0); return Math.min(mid + 1.5, Math.max(mid, high(e, 4), high(e, -4))); }, deck = Math.max(bank(-1) + .15, bank(1) + .15, c.level + 1.5 + c.half * .04);
    const at = s => { let i = 1; while (i < P.length - 1 && P[i].s < s) i++; const p = P[i - 1], q = P[i], t = (s - p.s) / (q.s - p.s || 1), x = p.x + (q.x - p.x) * t, y = p.y + (q.y - p.y) * t, z = p.z + (q.z - p.z) * t, l = 1 / Math.hypot(x, y, z); return { s, x: x * l, y: y * l, z: z * l, up: 0, kind: 1 }; };
    const n = Math.max(2, Math.ceil((b - a) / 5)), over = Array.from({ length: n + 1 }, (_, i) => at(a + (b - a) * i / n)); for (const p of over) p.up = deck;
    P = [...P.filter(p => p.s < a - .05), ...over, ...P.filter(p => p.s > b + .05)]; for (const p of P) { const off = Math.max(a - p.s, p.s - b); if (!p.kind && off < 60) p.up = Math.max(p.up, deck - off * .10); } return { ...c, kind: 'bridge', length: span * 2, deck };
  });
  const n = P.length, dir = new Float64Array(n * 3); P.forEach((p, i) => { dir[i * 3] = p.x; dir[i * 3 + 1] = p.y; dir[i * 3 + 2] = p.z; });
  return { ...W, n, dir, up: Float32Array.from(P, p => p.up), s: Float64Array.from(P, p => p.s), kind: Uint8Array.from(P, p => p.kind), crossings };
}

export class Ways {
  /** now: do not ease anything in (for pictures that are waited for). */
  constructor(data, source, { now = false } = {}) {
    this.data = data; this.source = source; this.hurry = now; this.version = 0; this.pairs = new Map(); this.list = []; this.pieces = new Map(); this.crossings = new Map(); this.byNumber = []; this.past = new Past(data); this.numbered = (a, b) => this.pair(a, b); this.asking = 0; this.land = 0;
    this.off = source.on(() => { this.land++; this.stirred = true; }); this.sites();
  }
  /** New towns have been founded, or the list of them has arrived. */
  sites() { this.seat = seats(this.data.sites); this.stirred = true; }
  pair(a, b) {
    const lo = Math.min(a, b), hi = Math.max(a, b), k = lo * BIG + hi; let p = this.pairs.get(k); if (p) return p;
    this.pairs.set(k, p = { key: lo + '-' + hi, a: lo, b: hi, n: this.byNumber.length, show: 0, use: 0, busy: 0, way: null, line: null, land: -1, wait: null, from: lo, to: hi, go: 0, back: 0, there: 0, here: 0, alive: 0 }); this.byNumber.push(p); return p;
  }
  /** 0..1: is this enough to tread a path? A kilogram a week is a gift, not a road. */
  tread(w) { return smooth(.15, .6, w / LOAD); }
  /** 0..1, how much goes here: .25 for LOAD, .6 for twelve times as much, .85 where thousands of people trade in earnest. */
  use(w) { const l = Math.log2(1 + w / LOAD); return Math.min(1, 1.25 * l / (l + 3.8)); }

  /** What the moment t shows. a, b: recorded frames either side, mix between them. */
  tell(view, dt) {
    const { data, past } = this; this.year = 52 * (data.manifest.causes?.year_scale || 1) / data.stepsPerFrame; past.look(view, this.numbered);
    if (this.at !== view.t || this.mix !== view.mix || this.learnt !== past.learnt) {
      this.at = view.t; this.mix = view.mix; this.learnt = past.learnt; const N = this.byNumber.length, a = past.state(view.a.i, this, N), b = view.b === view.a || !view.mix ? a : past.state(view.b.i, this, N), m = view.mix; this.list.length = 0;
      for (const p of this.byNumber) { const o = p.n * 5; p.show = a[o] + (b[o] - a[o]) * m; p.use = !a[o] ? b[o + 1] : !b[o] ? a[o + 1] : a[o + 1] + (b[o + 1] - a[o + 1]) * m; p.there = a[o + 2] + (b[o + 2] - a[o + 2]) * m; p.here = a[o + 3] + (b[o + 3] - a[o + 3]) * m; p.busy = a[o + 4] + (b[o + 4] - a[o + 4]) * m; if (p.show > .004) this.list.push(p); }
      this.list.sort((p, q) => p.a - q.a || p.b - q.b); this.stirred = true;
    }
    this.lacking = past.lack(view.t, this.year, this.numbered);
    if (this.stirred) this.sort();
    const step = this.hurry ? 1 : dt / .8; let changed = false;
    for (const [key, q] of this.pieces) { q.alive = clamp(q.alive + (q.stamp === this.round ? step : -step), 0, 1); if (!q.alive && q.stamp !== this.round) { this.pieces.delete(key); changed = true; } } if (changed) this.version++;
  }
  /** The line of one piece. */
  stretch(W, a, b) {
    const from = W.s[a], line = new Line(W.dir.subarray(a * 3, b * 3 + 3), W.up.subarray(a, b + 1), W.s.slice(a, b + 1).map(x => x - from), W.kind.subarray(a, b + 1), b - a + 1);
    // the way's own points next to its ends, so that where two pieces meet both turn the same way and no line is seen across the road
    const next = i => { if (i < 0 || i >= W.n) return null; const r = 1 + Math.max(W.up[i], 0) * RELIEF * M; return [W.dir[i * 3] * r, W.dir[i * 3 + 1] * r, W.dir[i * 3 + 2] * r]; };
    line.ferry = W.crossings.some(c => c.kind === 'ferry' && !c.sea && c.s > from && c.s < W.s[b]); line.pre = next(a - 1); line.post = next(b + 1); return line;
  }
  /** Which pieces are part of a road now. Ways share them, and each is there once. */
  sort() {
    this.stirred = false; this.round = (this.round || 0) + 1; let fresh = 0, n = 0;
    for (const p of this.list) {
      const W = p.way; if (!W) continue; p.go = p.from === p.a ? p.there : p.here; p.back = p.from === p.a ? p.here : p.there;
      for (let i = 0; i < W.pieces.length; i++) {
        const { key, s, len } = W.pieces[i]; let q = this.pieces.get(key);
        if (!q) { let a = 0, b; while (a + 1 < W.n && W.s[a] < s - .01) a++; b = a; while (b + 1 < W.n && W.s[b] < s + len - .01) b++; const m = b - a + 1; if (m < 2) continue; this.pieces.set(key, q = { key, line: this.stretch(W, a, b), alive: 0, stamp: 0, show: 0, use: 0, len, home: !i ? 0 : i === W.pieces.length - 1 ? 1 : -1 }); fresh++; }
        if (q.stamp !== this.round) { q.stamp = this.round; q.show = q.use = 0; } if (p.show > q.show) q.show = p.show; if (p.use > q.use) q.use = p.use; n++;
      }
      for (const c of W.crossings) { let x = this.crossings.get(c.id); if (!x || x.deck !== c.deck || x.length !== c.length || x.place[0] !== c.place[0]) this.crossings.set(c.id, x = { ...c, use: 0, show: 0, stamp: 0 }), fresh++; if (x.stamp !== this.round) { x.stamp = this.round; x.show = x.use = 0; } x.show = Math.max(x.show, p.show); x.use = Math.max(x.use, p.use); }
    }
    for (const [id, x] of this.crossings) if (x.stamp !== this.round) { this.crossings.delete(id); fresh++; }
    if (fresh || n !== this.count) { this.count = n; this.version++; }
  }
  /** Ask for the ways that are wanted, the nearest to what is looked at first. look: {x y z: focus, dist: world units, eye}. Now and then is enough. */
  ask(look) {
    const L = this.source.now; if (!L) return; this.missing = 0; const want = this.wanted ||= []; want.length = 0;
    for (const p of this.list) {
      if (p.land === this.land) continue; const A = this.seat.get(p.a), B = this.seat.get(p.b), a = A === undefined ? null : L.seat(A), b = B === undefined ? null : L.seat(B); if (!a || !b || a.drowned || b.drowned) { this.none(p); continue; }
      const x = (a.dir[0] + b.dir[0]) / 2, y = (a.dir[1] + b.dir[1]) / 2, z = (a.dir[2] + b.dir[2]) / 2, half = Math.sqrt((a.dir[0] - x) ** 2 + (a.dir[1] - y) ** 2 + (a.dir[2] - z) ** 2), d = Math.max(0, Math.sqrt((x - look.x) ** 2 + (y - look.y) ** 2 + (z - look.z) ** 2) - half) / look.dist;
      if (d > 2.2 || x * look.eye.x + y * look.eye.y + z * look.eye.z < .97 - half) { if (!p.wait) continue; } else this.missing++;
      p.far = d / (1 + p.use); want.push(p);
    }
    want.sort((p, q) => p.far - q.far);
    for (const p of want) {
      if (p.wait || this.asking >= 5) continue; this.asking++; const land = this.land, A = this.seat.get(p.a), B = this.seat.get(p.b);
      const w = p.wait = this.source.way(A, B, 40 + Math.min(20, p.far * 10)); w.then(way => { this.asking--; if (p.wait !== w) return; p.wait = null; if (this.land !== land && this.source.now !== L) p.land = -1; else p.land = land; this.lay(p, way, A < B); this.stirred = true; });
    }
  }
  none(p) { p.land = this.land; if (p.way) this.lay(p, null, true); }
  lay(p, way, straight) { way = bridged(way, this.source.now); p.way = way; p.seas = null; p.line = way ? new Line(way.dir, way.up, way.s, way.kind, way.n) : null; p.from = straight ? p.a : p.b; p.to = straight ? p.b : p.a; this.version++; p.alive = this.hurry ? 1 : 0; this.stirred = true; }

  // ---- for everybody: ctx.roads -------------------------------------------------------------------------------------------
  /** visit({way, from, to, key, use, show, go, back (t/week from `from` to `to`, and back)}) */
  each(visit) { for (const p of this.list) if (p.way) visit(p); }
  /** The roads of one town, the most trodden first. */
  of(uid) { const out = []; for (const p of this.list) if (p.way && (p.a === uid || p.b === uid)) out.push({ way: p.way, back: p.to === uid, to: p.a === uid ? p.b : p.a, use: p.use, show: p.show }); return out.sort((a, b) => b.use - a.use || a.to - b.to); }
  /** The stretches of a way on which one goes by boat, in metres along it, and how high the water stands there. */
  seas(p) { return p.seas ||= p.way.crossings.filter(c => c.kind === 'ferry').map(c => c.sea ? { a: c.s, b: c.s + c.length, up: 0 } : { a: c.s - c.length / 2, b: c.s + c.length / 2, up: c.level }); }
  /** Half the width of a road in metres: two carts can pass on every one. */
  half(use) { return 2.1 + .9 * use; }
  dispose() { this.off(); }
}
export { SEA };
