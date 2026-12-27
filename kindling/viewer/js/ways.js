// Which roads there are now, who uses them, and their lines, for layers/flows.js and, as `ctx.roads`, for everybody else.
//
// Two towns have a road while loads go between them, and it takes some ten years to grow over afterwards. That is read from the
// recording alone: from the moment shown and from the moments of all years that data.js keeps (data.keys). So the same year has the
// same roads, whichever way one came to it. The lines are the land's (land/roads.js); nothing here invents one.
// No three.js, so that Node can test it (tests/viewer_flows.mjs).
import { seats, SEA } from './land/index.js';
import { RELIEF, M } from './grid.js';

const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const BIG = 1 << 21, STAYS = 5, GONE = 12;            // years after the last load when a road begins to grow over, and when it is gone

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

export class Ways {
  /** least(): t/week that count as one where little is traded. now: do not ease anything in (for pictures that are waited for). */
  constructor(data, source, { now = false } = {}) {
    this.data = data; this.source = source; this.hurry = now; this.version = 0; this.pairs = new Map(); this.list = []; this.pieces = new Map(); this.crossings = new Map(); this.read = new Set(); this.epoch = data.epoch; this.asking = 0; this.land = 0; this.scale = .01;
    this.off = source.on(() => { this.land++; this.stirred = true; }); this.sites();
  }
  /** New towns have been founded, or the list of them has arrived. */
  sites() { this.seat = seats(this.data.sites); this.stirred = true; }
  pair(a, b) {
    const lo = Math.min(a, b), hi = Math.max(a, b), k = lo * BIG + hi; let p = this.pairs.get(k); if (p) return p;
    this.pairs.set(k, p = { key: lo + '-' + hi, a: lo, b: hi, past: [], t: new Float32Array(4), stamp: 0, show: 0, use: 0, way: null, line: null, land: -1, wait: null, from: lo, to: hi, go: 0, back: 0, alive: 0 }); return p;
  }
  /** visit(giver, taker, t/week) for all that goes from town to town in a recorded moment. */
  loads(frame, visit) { const S = this.data.S, t = frame.sites, R = t.rows; for (let r = 0; r < t.n; r++) { const o = r * t.stride; for (let i = 0; i < 6; i++) { const you = R[o + S.l0 + i * 2], w = R[o + S.t0 + i * 2]; if (you >= 0 && w > 0 && you !== R[o]) visit(R[o], you, w); } } }
  /** 0..1: is this enough to tread a path? A few hundred grams a week are a gift, not a road. */
  tread(w) { return smooth(.15, .6, w / this.scale); }
  use(w) { return clamp(.18 * Math.log2(1 + w / this.scale), 0, 1); }

  /** What the moment t shows. a, b: recorded frames either side, mix between them. */
  tell(view, dt) {
    const { data } = this; if (this.epoch !== data.epoch) { this.epoch = data.epoch; this.read.clear(); for (const p of this.pairs.values()) p.past.length = 0; }
    this.scale = clamp((data.busiest.trade || .1) / 12, 1e-3, 1);
    for (const f of data.keys.values()) { if (this.read.has(f.i)) continue; this.read.add(f.i); this.loads(f, (a, b, w) => { const p = this.pair(a, b), l = p.past[p.past.length - 1]; if (l && l.i === f.i) l.w += w; else { p.past.push({ i: f.i, w }); p.past.sort((x, y) => x.i - y.i); } }); }
    if (this.a !== view.a || this.b !== view.b || this.sorted !== this.read.size) {
      this.a = view.a; this.b = view.b; this.sorted = this.read.size; this.stamp = (this.stamp || 0) + 1; const put = k => (a, b, w) => { const p = this.pair(a, b); if (p.stamp !== this.stamp) { p.stamp = this.stamp; p.t.fill(0); } p.t[k + (a === p.a ? 0 : 1)] = w; }; this.loads(view.a, put(0)); this.loads(view.b, put(2)); this.at = NaN;
    }
    if (this.at !== view.t || this.mix !== view.mix) {
      this.at = view.t; this.mix = view.mix; const year = 52 * (data.manifest.causes?.year_scale || 1) / data.stepsPerFrame, stays = STAYS * year, gone = GONE * year; this.list.length = 0;
      for (const p of this.pairs.values()) {
        const now = p.stamp === this.stamp, there = now ? p.t[0] + (p.t[2] - p.t[0]) * view.mix : 0, here = now ? p.t[1] + (p.t[3] - p.t[1]) * view.mix : 0; let show = now ? this.tread(p.t[0] + p.t[1]) * (1 - view.mix) + this.tread(p.t[2] + p.t[3]) * view.mix : 0, use = this.use(there + here);
        for (let i = p.past.length - 1; i >= 0; i--) { const { i: at, w } = p.past[i], ago = view.t - at; if (ago < 0) continue; if (ago > gone) break; const k = 1 - smooth(stays, gone, ago); show = Math.max(show, this.tread(w) * k); use = Math.max(use, this.use(w) * k); }
        p.show = show; p.use = use; p.there = there; p.here = here; if (show > .004) this.list.push(p);
      }
      this.stirred = true;
    }
    if (this.stirred) this.sort();
    const step = this.hurry ? 1 : dt / .8; let changed = false;
    for (const [key, q] of this.pieces) { q.alive = clamp(q.alive + (q.stamp === this.round ? step : -step), 0, 1); if (!q.alive && q.stamp !== this.round) { this.pieces.delete(key); changed = true; } } if (changed) this.version++;
  }
  /** The line of one piece. A way goes straight from the last point on dry land to the water of a ford; the road there follows the bank. */
  stretch(W, a, b) {
    const from = W.s[a], L = this.source.now, ford = L && W.crossings.find(c => c.kind === 'ford' && c.s > from && c.s < W.s[b]), bridge = W.crossings.some(c => c.kind === 'bridge' && c.s > from && c.s < W.s[b]); let line;
    if (!ford) line = new Line(W.dir.subarray(a * 3, b * 3 + 3), W.up.subarray(a, b + 1), W.s.slice(a, b + 1).map(x => x - from), W.kind.subarray(a, b + 1), b - a + 1);
    else {
      const D = [], up = [], s = [], kind = [], put = (x, y, z, at, wet) => { const l = Math.hypot(x, y, z), h = L.height(x /= l, y /= l, z /= l); D.push(x, y, z); up.push(Math.max(h, ford.deck)); s.push(at - from); kind.push(wet); };
      for (let i = a; i <= b; i++) {
        const d = W.dir, o = i * 3; put(d[o], d[o + 1], d[o + 2], W.s[i], Math.abs(W.s[i] - ford.s) <= ford.half ? 1 : 0);
        if (i < b && (W.kind[i] || W.kind[i + 1])) { const far = W.s[i + 1] - W.s[i], n = Math.ceil(far / .8); for (let k = 1; k < n; k++) { const t = k / n, at = W.s[i] + far * t; put(d[o] + (d[o + 3] - d[o]) * t, d[o + 1] + (d[o + 4] - d[o + 1]) * t, d[o + 2] + (d[o + 5] - d[o + 2]) * t, at, Math.abs(at - ford.s) <= ford.half ? 1 : 0); } }
      }
      line = new Line(new Float64Array(D), new Float32Array(up), new Float64Array(s), new Uint8Array(kind), s.length);
    }
    // the way's own points next to its ends, so that where two pieces meet both turn the same way and no line is seen across the road
    const next = i => { if (i < 0 || i >= W.n) return null; const r = 1 + Math.max(W.up[i], 0) * RELIEF * M; return [W.dir[i * 3] * r, W.dir[i * 3 + 1] * r, W.dir[i * 3 + 2] * r]; };
    line.bridge = bridge; line.ferry = W.crossings.some(c => c.kind === 'ferry' && !c.sea && c.s > from && c.s < W.s[b]); line.pre = next(a - 1); line.post = next(b + 1); return line;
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
  lay(p, way, straight) { p.way = way; p.seas = null; p.line = way ? new Line(way.dir, way.up, way.s, way.kind, way.n) : null; p.from = straight ? p.a : p.b; p.to = straight ? p.b : p.a; this.version++; p.alive = this.hurry ? 1 : 0; this.stirred = true; }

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
