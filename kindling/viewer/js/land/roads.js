// Roads. A road looks for its way over a net of places laid over the whole planet, about a kilometre apart, that knows
// nothing of towns: so two roads that go the same way are the same road, and a road stays where it is for ever.
// It keeps out of rivers, crosses them square and seldom, and where it must cross the sea it says so.
import { dirs, faceCoords } from '../grid.js';
import { M, PER, PATCH, METRE, patchAt, cut, bankOf } from './rivers.js';
import { hash, noise, clamp } from './noise.js';
import { newWater } from './land.js';

const K = 8, R_M = 1 / METRE, v = new Float64Array(3), q8 = new Float64Array(8), wat = newWater();
export const LAND = 0, DECK = 1, SEA = 2;
const FORD = 3, BRIDGE = 26;                         // half widths in metres up to which one wades, or builds
const dist = (a, b) => Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2) * R_M;
const unit = (x, y, z) => { const l = 1 / Math.sqrt(x * x + y * y + z * z); return { x: x * l, y: y * l, z: z * l }; };
const mid = (a, b) => unit(a.x + b.x, a.y + b.y, a.z + b.z);

export class Roads {
  constructor(land) { this.land = land; this.N = land.grid.n * K; this.S = 6 * this.N * this.N; this.T = this.S + land.grid.C * 3; this.nodes = new Map(); this.links = new Map(); this.bad = new Map(); this.pieces = new Map(); this.ways = new Map(); this.P = new Float64Array(12); }

  node(id) {
    let p = this.nodes.get(id); if (p) return p; const { land, N } = this, R = land.rivers;
    const { S } = this; if (id >= S) { const o = (id - S) * 3; p = { x: R.spot[o], y: R.spot[o + 1], z: R.spot[o + 2] }; }
    else {
      const f = Math.floor(id / (N * N)), j = Math.floor(id / N) % N, i = id % N; dirs(f, -1 + (i + .5 + (hash(id, 1) - .5) * .7) * 2 / N, -1 + (j + .5 + (hash(id, 2) - .5) * .7) * 2 / N, v); p = { x: v[0], y: v[1], z: v[2] };
      // not in the bends of a river: aside, on the side where it is
      for (let t = 0; t < 4; t++) {
        const s = patchAt(land.grid, p.x, p.y, p.z); let free = 1e9, worst = 0, bx = 0, by = 0, bz = 0, bd = 1;
        for (let i = R.start[s]; i < R.start[s + 1]; i++) { const j = R.list[i], r = Math.floor(j / (M + 1)), k = j % (M + 1); if (k >= R.mouth[r]) continue; const o = (r * PER + k + 1) * 3, P = R.pts, ax = P[o] - p.x, ay = P[o + 1] - p.y, az = P[o + 2] - p.z, ex = P[o + 3] - P[o], ey = P[o + 4] - P[o + 1], ez = P[o + 5] - P[o + 2], u = clamp(-(ax * ex + ay * ey + az * ez) / (ex * ex + ey * ey + ez * ez), 0, 1), dx = ax + ex * u, dy = ay + ey * u, dz = az + ez * u, d = Math.sqrt(dx * dx + dy * dy + dz * dz) * R_M, off = d - Math.max(R.amp[j], R.amp[j + 1]) * 1.6 + R.half[j] * 1.5 - 45, need = -off; if (off < free) free = off; if (need > worst) { worst = need; bx = dx; by = dy; bz = dz; bd = d; } }
        p.free = Math.min(free, 1400); if (!worst) break; if (t === 3) p.shut = true; const k = (worst + 6) / Math.max(bd, .5); p = { ...unit(p.x - bx * k, p.y - by * k, p.z - bz * k), shut: p.shut };
      }
    }
    p.id = id; const e = {}; p.h = land.look(p.x, p.y, p.z, 300, null, e); p.sea = e.coast <= 0; p.valley = e.valley; p.lake = !p.sea && this.inLake(p); this.nodes.set(id, p); return p;
  }
  inLake(p) { const { near } = this.lakes ||= { near: this.land.rivers.lakeNear }, s = patchAt(this.land.grid, p.x, p.y, p.z); if (near.start[s] === near.start[s + 1]) return false; return this.land.water(p.x, p.y, p.z, wat).kind === 'lake'; }
  /** The places next to one, at most eight; and for a town's place all those around it. */
  around(p) {
    if (p.next) return p.next; const N = this.N, out = []; const { f, a, b } = faceCoords(p.x, p.y, p.z); let i, j, F = f;
    if (p.id < this.S) { F = Math.floor(p.id / (N * N)); i = p.id % N; j = Math.floor(p.id / N) % N; } else { i = clamp(Math.floor((a + 1) * N / 2), 0, N - 1); j = clamp(Math.floor((b + 1) * N / 2), 0, N - 1); }
    for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) { if (!di && !dj && p.id < this.S) continue; const I = i + di, J = j + dj; let id; if (I >= 0 && J >= 0 && I < N && J < N) id = F * N * N + J * N + I; else { dirs(F, -1 + (I + .5) * 2 / N, -1 + (J + .5) * 2 / N, v); const g = faceCoords(v[0], v[1], v[2]); id = g.f * N * N + clamp(Math.floor((g.b + 1) * N / 2), 0, N - 1) * N + clamp(Math.floor((g.a + 1) * N / 2), 0, N - 1); } if (id !== p.id && !out.includes(id)) out.push(id); }
    return p.next = out;
  }
  /** What it costs to go straight from one place to the next, in metres of good level road; and what lies between. */
  link(a, b) {
    const lo = a.id < b.id ? a : b, hi = lo === a ? b : a, at = lo.id * this.T + hi.id; let l = this.links.get(at); if (l) return l;
    const { land } = this, R = land.rivers, len = dist(lo, hi), g = mid(lo, hi); l = { at, a: lo, b: hi, cost: Infinity, gate: null }; this.links.set(at, l); if (lo.shut || hi.shut || lo.lake || hi.lake) return l;
    if (lo.sea && hi.sea) { l.cost = len * 1.15; return l; } if (lo.sea !== hi.sea) { l.cost = len * 1.3 + 5000; l.shore = true; return l; }
    const P = this.P, s = patchAt(land.grid, g.x, g.y, g.z); P[0] = lo.x; P[1] = lo.y; P[2] = lo.z; P[3] = hi.x; P[4] = hi.y; P[5] = hi.z; let hits = 0, hr = 0, hk = 0;
    if (!(lo.free > len || hi.free > len)) for (let i = R.start[s]; i < R.start[s + 1]; i++) { const j = R.list[i], r = Math.floor(j / (M + 1)), k = j % (M + 1); if (k >= R.mouth[r]) continue; const o = (r * PER + k + 1) * 3; for (let e = 0; e < 6; e++) P[6 + e] = R.pts[o + e]; if (cut(P, 0, 6)) { hits++; hr = r; hk = k; } }
    if (hits > 1) return l; const climb = Math.abs(lo.h - hi.h) / len; let c = len * (1.02 + .10 * hash(lo.id, hi.id) + .35 * (1 - (lo.valley + hi.valley) / 2) + Math.min(6, (climb / .06) ** 2));
    if (hits) { const G = l.gate = this.gate(lo, hi, hr, hk); if (!G) return l; c += G.kind === 'ford' ? 700 : G.kind === 'bridge' ? 1500 + 60 * G.half : 6000; }
    l.cost = c; return l;
  }
  /** Where a road from a to b crosses reach r near its point k: at the head of a bend, where both banks lie open, or straight over a straight river. */
  gate(a, b, r, k) {
    const { land } = this, R = land.rivers, P = this.P, x = P.slice(6, 9), y = P.slice(9, 12); const o = (r * PER + k + 1) * 3, s = (x0, x1, x2) => (a.y * b.z - a.z * b.y) * x0 + (a.z * b.x - a.x * b.z) * x1 + (a.x * b.y - a.y * b.x) * x2, s0 = s(R.pts[o], R.pts[o + 1], R.pts[o + 2]), s1 = s(R.pts[o + 3], R.pts[o + 4], R.pts[o + 5]), du = M / R.waves[r], last = R.end[r] >= 2 ? R.mouth[r] - 1 : M - .8; let u0 = k + s0 / (s0 - s1), best = 1e9, bu = -1;
    // a town has one crossing beside it, for all its roads
    for (const p of [a, b]) if (p.id >= this.S) { const e = (p.id - this.S) * 3; if (R.spotOn[e] === r && Math.abs(u0 - R.spotOn[e + 1]) < 1.3) { u0 = R.spotOn[e + 1] + 70 / R.len[r] * M; break; } }
    const amp = R.amp[r * (M + 1) + k]; for (let i = -16; i <= 16; i++) { const u = u0 + i / 16 * du * .75; if (u < .8 || u > last) continue; const c = Math.abs(i) / 16 * 20 + (1 - Math.abs(Math.sin(land.phase(r, u)))) * amp; if (c < best) { best = c; bu = u; } } if (bu < 0) return null;
    const swing = R.amp[r * (M + 1) + Math.floor(bu)]; land.along(r, bu, q8); const half = q8[7], level = q8[6], C = { x: q8[0], y: q8[1], z: q8[2] }; land.along(r, Math.min(M, bu + .003), q8); let tx = q8[0], ty = q8[1], tz = q8[2]; land.along(r, Math.max(0, bu - .003), q8); tx -= q8[0]; ty -= q8[1]; tz -= q8[2]; const l = 1 / Math.sqrt(tx * tx + ty * ty + tz * tz); tx *= l; ty *= l; tz *= l;
    const nx = C.y * tz - C.z * ty, ny = C.z * tx - C.x * tz, nz = C.x * ty - C.y * tx, over = (b.x - a.x) * nx + (b.y - a.y) * ny + (b.z - a.z) * nz >= 0;       // always from the right bank to the left; over: so is the way from a to b
    const kind = half <= FORD ? 'ford' : half <= BRIDGE ? 'bridge' : 'ferry', span = half + bankOf(half) * 2.5 + 1.5, E = clamp(2 * (swing * 1.5 + half + 8), 2 * (span + 16), Math.max(260, 2 * (span + 16))) * METRE, go = s => unit(C.x + nx * s, C.y + ny * s, C.z + nz * s);
    const bank = Math.max(...[-1, 1].map(s => { const p = go(s * span * METRE); return land.height(p.x, p.y, p.z); })), deck = kind === 'ford' ? level - .12 : kind === 'ferry' ? level + .25 : Math.max(bank + .15, level + 1.5 + half * .04);
    return { id: 'g' + R.cellOf[r] + '/' + Math.round(bu * 1e6), reach: r, u: bu, kind, half, level, deck, span, c: C, n: [nx, ny, nz], p0: go(-E), p1: go(E), over };
  }
  /** Is a link dry all the way, on a close look? Only asked of links a road would really use. */
  sound(l) {
    const was = this.bad.get(l.at); if (was !== undefined) return !was; const { land } = this; let ok = true; const G = l.gate;
    const walk = (a, b, want) => { const far = dist(a, b); let turns = 0, was = a.sea ?? false, step = 22; for (let m = 0, last = false; ok && !last; m += step) { last = m >= far; const t = last ? 1 : m / far, p = unit(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t); land.water(p.x, p.y, p.z, wat); const sea = wat.kind === 'sea'; if (want === 'dry') { step = clamp(wat.bank - 3, 3, 36); if (wat.kind || wat.bank < 3 && wat.reach >= 0) ok = false; } else if (want === 'sea') { if (!sea) ok = false; } else { step = sea ? 22 : clamp(wat.bank - 3, 3, 22); if (sea !== was) { turns++; was = sea; } if (wat.kind === 'lake' || !sea && wat.kind === 'river') ok = false; if (turns > 1) ok = false; } } };
    if (l.shore) walk(l.a, l.b, 'shore'); else if (l.a.sea) walk(l.a, l.b, 'sea'); else if (!G) walk(l.a, l.b, 'dry'); else { const s = (G.span + 1) * METRE, go = e => unit(G.c.x + G.n[0] * e, G.c.y + G.n[1] * e, G.c.z + G.n[2] * e); walk(G.over ? l.a : l.b, G.p0, 'dry'); walk(G.p0, go(-s), 'dry'); walk(go(s), G.p1, 'dry'); walk(G.p1, G.over ? l.b : l.a, 'dry'); }
    this.bad.set(l.at, !ok); return ok;
  }

  /** The road between two town places (numbers from `seat`), or null. The same both ways round, whatever was asked before. */
  way(s0, s1) {
    if (s0 === s1) return null; const a = Math.min(s0, s1), b = Math.max(s0, s1), key = a + '-' + b; if (this.ways.has(key)) return this.ways.get(key);
    let path = null; for (let t = 0; t < 60; t++) { path = this.search(a + this.S, b + this.S); if (!path) break; let fine = true; for (let i = 1; i < path.length; i++) { const l = this.link(path[i - 1], path[i]); if (!this.sound(l)) { l.cost = Infinity; fine = false; } } if (fine) break; path = null; }
    const w = path && this.lay(path, a, b); this.ways.set(key, w); return w;
  }
  search(from, to) {
    const A = this.node(from), B = this.node(to), g = new Map([[from, 0]]), back = new Map(), done = new Set(), heap = [[dist(A, B), A]]; const most = dist(A, B) * 5 + 40000;
    const push = e => { let i = heap.length; heap.push(e); while (i) { const p = i - 1 >> 1; if (heap[p][0] <= e[0]) break; heap[i] = heap[p]; i = p; } heap[i] = e; }, pop = () => { const top = heap[0], e = heap.pop(), n = heap.length; if (n) { let i = 0; for (;;) { let j = i * 2 + 1; if (j >= n) break; if (j + 1 < n && heap[j + 1][0] < heap[j][0]) j++; if (heap[j][0] >= e[0]) break; heap[i] = heap[j]; i = j; } heap[i] = e; } return top; };
    const near = new Set(this.around(B)); if (!near.size) return null;
    while (heap.length && heap[0][0] < most) {
      const p = pop()[1]; if (done.has(p.id)) continue; done.add(p.id); if (p.id === to) { const out = [p]; let i = to; while (i !== from) { i = back.get(i); out.push(this.node(i)); } return out.reverse(); }
      const c = g.get(p.id), next = this.around(p); for (let i = 0; i <= next.length; i++) { const id = i < next.length ? next[i] : near.has(p.id) ? to : -1; if (id < 0 || done.has(id)) continue; const q = this.node(id), l = this.link(p, q); if (l.cost === Infinity) continue; const d = c + l.cost; if (d < (g.get(id) ?? Infinity)) { g.set(id, d); back.set(id, p.id); push([d + dist(q, B), q]); } }
    }
    return null;
  }

  /** The line itself, from a found path: pieces that other roads through the same places share. */
  lay(path, s0, s1) {
    const C = [path[0]]; for (let i = 1; i < path.length; i++) { const a = path[i - 1], b = path[i], l = this.link(a, b); if (l.gate) { const G = l.gate, f = (l.a === a) === G.over; C.push({ ...(f ? G.p0 : G.p1), id: G.id + (f ? 'a' : 'b') }, { ...G.c, id: G.id, gate: G, turn: !f }, { ...(f ? G.p1 : G.p0), id: G.id + (f ? 'b' : 'a') }); } else if (l.shore) { l.land ||= this.landing(l); C.push({ ...l.land, id: 's' + l.at, shore: true, sea: true }); } C.push(b); }
    const parts = [], n = C.length; for (let i = 0; i < n; i++) { const p = i ? C[i - 1] : null, q = i < n - 1 ? C[i + 1] : null; parts.push(this.piece(p, C[i], q)); }
    let total = 0, count = 1; for (const { p } of parts) count += p.n - 1; const dir = new Float64Array(count * 3), up = new Float32Array(count), s = new Float64Array(count), kind = new Uint8Array(count), crossings = []; let o = 0; const at = [];
    for (const { p, turn } of parts) {
      for (let k = o ? 1 : 0; k < p.n; k++) { const i = turn ? p.n - 1 - k : k; dir.set(p.dir.subarray(i * 3, i * 3 + 3), o * 3); up[o] = p.up[i]; kind[o] = p.kind[i]; s[o] = total + (turn ? p.len - p.s[i] : p.s[i]); o++; }
      if (p.gate) { const G = p.gate; crossings.push({ kind: G.kind, place: Float64Array.of(G.c.x, G.c.y, G.c.z), dir: Float64Array.from(turn ? G.n.map(e => -e) : G.n), length: G.span * 2, deck: G.deck, level: G.level, half: G.half, reach: G.reach, u: G.u, s: total + p.len / 2, id: G.id }); } at.push({ key: p.key, s: total, len: p.len, turn }); total += p.len;
    }
    for (let i = 0; i < count; i++) if (kind[i] === SEA && (!i || kind[i - 1] !== SEA)) { let e = i; while (e + 1 < count && kind[e + 1] === SEA) e++; const x = dir[e * 3] - dir[i * 3], y = dir[e * 3 + 1] - dir[i * 3 + 1], z = dir[e * 3 + 2] - dir[i * 3 + 2], l = 1 / (Math.sqrt(x * x + y * y + z * z) || 1); crossings.push({ kind: 'ferry', sea: true, place: dir.slice(i * 3, i * 3 + 3), to: dir.slice(e * 3, e * 3 + 3), dir: Float64Array.of(x * l, y * l, z * l), length: s[e] - s[i], deck: .25, level: 0, half: 0, reach: -1, u: 0, s: s[i], id: 'sea' + s0 + '-' + s1 + '-' + i }); i = e; }
    crossings.sort((a, b) => a.s - b.s); return { from: s0, to: s1, length: total, n: count, dir, up, s, kind, crossings, pieces: at };
  }
  landing(l) { const { land } = this, L = l.a.sea ? l.b : l.a, S = l.a.sea ? l.a : l.b; let lo = 0, hi = 1; for (let i = 0; i < 22; i++) { const t = (lo + hi) / 2, p = unit(L.x + (S.x - L.x) * t, L.y + (S.y - L.y) * t, L.z + (S.z - L.z) * t); if (land.height(p.x, p.y, p.z) > 0) lo = t; else hi = t; } return unit(L.x + (S.x - L.x) * lo, L.y + (S.y - L.y) * lo, L.z + (S.z - L.z) * lo); }
  /** The stretch around control point c, between the middles of the lines to its neighbours. */
  piece(p, c, q) {
    const turn = !!(p && q && String(p.id) > String(q.id)); if (turn) [p, q] = [q, p]; else if (!p) { const k = this.make('.' + c.id + '|' + q.id, c, null, mid(c, q), c, q); return { p: k, turn: false }; } else if (!q) { const k = this.make('.' + c.id + '|' + p.id, c, null, mid(c, p), c, p); return { p: k, turn: true }; }
    return { p: this.make(p.id + '|' + c.id + '|' + q.id, mid(p, c), c, mid(c, q), p, q), turn };
  }
  make(key, a, c, b, p, q) {
    let P = this.pieces.get(key); if (P) return P; const { land } = this, pts = [], G = c?.gate, put = (x, k) => pts.push([x, k]);
    if (!c) { const n = Math.max(1, Math.ceil(dist(a, b) / 24)), sea = p.sea && q.sea ? SEA : LAND; for (let i = 0; i <= n; i++) put(unit(a.x + (b.x - a.x) * i / n, a.y + (b.y - a.y) * i / n, a.z + (b.z - a.z) * i / n), sea); }
    else if (G) { const s = dist(a, c) * METRE, f = ((b.x - a.x) * G.n[0] + (b.y - a.y) * G.n[1] + (b.z - a.z) * G.n[2]) < 0 ? -1 : 1, e = G.span * METRE, go = t => unit(c.x + G.n[0] * t * f, c.y + G.n[1] * t * f, c.z + G.n[2] * t * f), n = Math.max(2, Math.ceil((s - e) * R_M / 10)), m = Math.max(2, Math.ceil(G.span / 5)); for (let i = 0; i < n; i++) put(go(-s + (s - e) * i / n), LAND); for (let i = -m; i <= m; i++) put(go(e * i / m), DECK); for (let i = 1; i <= n; i++) put(go(e + (s - e) * i / n), LAND); }
    else {
      const len = dist(a, c) + dist(c, b), n = Math.max(2, Math.ceil(len / 48)) * 2, sharp = c.shore, line = sharp => { pts.length = 0; for (let i = 0; i <= n; i++) { const t = i / n; if (sharp) { const h = t < .5, [x, y, e] = h ? [a, c, t * 2] : [c, b, t * 2 - 1]; put(unit(x.x + (y.x - x.x) * e, x.y + (y.y - x.y) * e, x.z + (y.z - x.z) * e), LAND); } else { const u = (1 - t) * (1 - t), w = 2 * t * (1 - t), z = t * t; put(unit(a.x * u + c.x * w + b.x * z, a.y * u + c.y * w + b.y * z, a.z * u + c.z * w + b.z * z), LAND); } } };
      line(sharp); if (c.shore) { const first = p.sea; for (let i = 0; i <= n; i++) if (first ? i <= n / 2 : i >= n / 2) pts[i][1] = SEA; } else if (c.sea) for (const e of pts) e[1] = SEA; else for (const [x] of pts) { land.water(x.x, x.y, x.z, wat); if (wat.kind || wat.reach >= 0 && wat.bank < 3) { line(true); break; } }
    }
    const n = pts.length; P = { key, n, len: 0, dir: new Float64Array(n * 3), up: new Float32Array(n), s: new Float64Array(n), kind: new Uint8Array(n), gate: G || null };
    pts.forEach(([x, k], i) => { P.dir[i * 3] = x.x; P.dir[i * 3 + 1] = x.y; P.dir[i * 3 + 2] = x.z; P.kind[i] = k; if (i) P.len += dist(x, pts[i - 1][0]); P.s[i] = P.len; P.up[i] = k === SEA ? 0 : k === DECK ? G.deck : land.height(x.x, x.y, x.z); });
    if (G) for (let i = 0; i < n; i++) if (P.kind[i] === LAND) { const off = Math.abs(P.s[i] - P.len / 2) - G.span; if (G.kind === 'bridge') P.up[i] = Math.max(P.up[i], G.deck - off * .10); else P.up[i] += (G.deck - P.up[i]) * clamp(1 - off / 12, 0, 1); }
    this.pieces.set(key, P); return P;
  }
}
/** Where one is after s metres of a way: fills out.dir, out.ahead (unit vectors), out.up (metres), out.kind. */
export function wayAt(w, s, out) {
  s = clamp(s, 0, w.length); let a = 0, b = w.n - 1; while (b - a > 1) { const m = a + b >> 1; if (w.s[m] <= s) a = m; else b = m; } const t = (s - w.s[a]) / (w.s[b] - w.s[a] || 1), D = w.dir, d = out.dir, h = out.ahead; let l = 0, k = 0;
  for (let e = 0; e < 3; e++) { const x = D[a * 3 + e], y = D[b * 3 + e]; d[e] = x + (y - x) * t; l += d[e] * d[e]; h[e] = y - x; k += h[e] * h[e]; } l = 1 / Math.sqrt(l); k = 1 / (Math.sqrt(k) || 1); for (let e = 0; e < 3; e++) { d[e] *= l; h[e] *= k; } out.up = w.up[a] + (w.up[b] - w.up[a]) * t; out.kind = w.kind[a] && w.kind[b] ? w.kind[a] : 0; return out;
}
