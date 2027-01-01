// One land. How high the ground is, where the water is and where towns stand, from orbit down to a metre: every layer
// asks here and none works it out for itself. See "The land module" in docs/CONTRACTS.md for how to use it.
import * as exact from '../exact.js';
import { Grid, dirs, faceCoords, FACES, RADIUS_KM } from '../grid.js';
import { buildShape, cellAt, lie, hills, grain, climbIn } from './shape.js';
import { buildRivers, around, patchAt, shoreOf, M, PER, PATCH, STRIDE, METRE, wall, depthOf, bankOf, bankWide, halfWidth } from './rivers.js';
import { grove } from './wood.js';
import { slopes, sameSlopes, gullies } from './relief.js';
import { noise, clamp, smooth, hash } from './noise.js';

const R_M = RADIUS_KM * 1000, KEEP = 3000, PAD = 900, FAR = 800;      // PAD: how far a place for a town without a river levels the hills around it; FAR: spacing in metres from which rivers no longer shape the ground
const STRAY = 17;                                                      // metres that a river leans to one side and the other within some 600 m
const SHORE = 2;                                                       // `only` of look: nothing but `coast`, without a look at any river's bed
const KNOTS = 25, FIRTH = 7 + KNOTS * 4;                                // of the course round a mouth, and numbers kept of each (see firths)
const BENDS = 1.05;                                                    // by how much of a turn chance moves the bends of a river
const lie4 = new Float64Array(4), s4 = new Float64Array(6), v3 = new Float64Array(3), P = new Float64Array(12), FC = { r: -1, j: 0, u: 0, d: 0, half: 0, level: 0, tx: 0, ty: 0, tz: 0 };
/** Level between two points of a course, t = 0..1, with the slopes a and b there: smooth, and never uphill. */
const fallTo = (l0, l1, a, b, t) => { const t2 = t * t, t3 = t2 * t, h = 3 * t2 - 2 * t3; return l0 + (l1 - l0) * h + a * (t3 - 2 * t2 + t) + b * (t3 - t2); };
/** The lesser of a and b, rounded where they are less than k apart and untouched where they are not. */
const least = (a, b, k) => { const s = 1 - Math.abs(a - b) / k; return (a < b ? a : b) - (s > 0 ? s * s * k * .25 : 0); };
/** How much of its bends a river shows where one of them, there and back, is as long as r points of the picture: a tooth of a few pixels is no bend. */
const swung = r => r <= 4 ? 0 : 1 - exact.pow(4 / r, 1.1) * smooth(22, 9, r);
/** What `water` answers. kind: '' dry | 'sea' | 'lake' | 'river'. bank: metres to the water's edge, negative in the water. */
export const newWater = () => ({ kind: '', bank: 1e9, half: 0, level: 0, reach: -1, u: 0, dir: new Float64Array(3), height: 0 });

export class Land {
  /** land: {height, z?, down?, key} as data.land(i) gives it. */
  constructor(grid, land, built = null) {
    this.grid = grid; this.key = land.key; const S = this.shape = built?.shape || buildShape(grid, land.z || land.height); this.rivers = built?.rivers || buildRivers(grid, S, land.z || land.height, land.down);
    this.fine = new Map(); this.window = null; this.waterNear = newWater();
    if (built) return; const R = this.rivers, sp = R.spot, on = R.spotOn; R.brink = new Float64Array(R.n * 2); for (let i = 0; i < sp.length; i += 3) if (on[i] >= 0) this.place(i);
    R.lakeNear = around(grid, R.centre, R.lakes, 5, i => R.lakes[i + 3] * 2.6); R.near = { start: new Int32Array(R.start.length), list: new Int32Array(0) }; R.firths = new Float64Array(0); R.firthNear = R.near; this.mouths(); this.firths(); this.dry();
    // places without a river: the hills are levelled there to the height the middle of the place has anyway
    const up = R.padUp = new Float64Array(sp.length / 3); for (let i = 0; i < sp.length; i += 3) if (on[i] < 0 && (sp[i] || sp[i + 1] || sp[i + 2])) up[i / 3] = Math.max(1.5, this.terrace(i)); R.near = around(grid, R.centre, sp, 3, i => on[i] < 0 ? PAD * METRE : 0); delete R.centre; delete R.risk; delete R.wide; delete R.pool;
  }
  /** Any place for a town that came out in some other water goes to the other bank, or a little up or down the river; or, where nothing helps, to the middle of its cell. */
  dry() {
    const R = this.rivers, S = R.spot, on = R.spotOn, X = this.grid.xyz, bad = i => { const w = this.water(S[i], S[i + 1], S[i + 2]); return w.kind !== '' || w.bank < 15; };
    next: for (let i = 0; i < S.length; i += 3) {
      if (!R.risk[i / 3] || !S[i] && !S[i + 1] && !S[i + 2] || !bad(i)) continue;                    // risk: other water may be near
      if (on[i] >= 0) { const u = on[i + 1], side = on[i + 2]; for (let t = 1; t < 16; t++) { on[i + 1] = clamp(u + (t >> 2) * (t & 2 ? .4 : -.4), .5, M - .5); on[i + 2] = t & 1 ? -side : side; this.place(i); if (!bad(i)) continue next; } on[i] = on[i + 1] = on[i + 2] = -1; }
      const c = Math.floor(i / 9) * 3, kin = [0, 3, 6].map(o => c * 3 + o).find(j => j < i && (S[j] || S[j + 1])), k0 = [S[kin], S[kin + 1], S[kin + 2]]; for (let t = 0; t < (kin === undefined ? 80 : 260); t++) { const by = t < 80 ? X.subarray(c, c + 3) : k0, s = (t < 80 ? 100 * t : t < 200 ? 30 * (t - 40) : 24 * (t - 180)) * METRE, x = by[0] + (hash(i, t, 1) - .5) * s, y = by[1] + (hash(i, t, 2) - .5) * s, z = by[2] + (hash(i, t, 3) - .5) * s,       // round the cell's middle, and at last round a place that is dry already
         l = 1 / Math.sqrt(x * x + y * y + z * z); S[i] = x * l; S[i + 1] = y * l; S[i + 2] = z * l; if (!bad(i) && ![0, 3, 6].some(o => { const j = c * 3 + o; return j !== i && (S[i] - S[j]) ** 2 + (S[i + 1] - S[j + 1]) ** 2 + (S[i + 2] - S[j + 2]) ** 2 < ((t < 40 || t > 79 && t < 200 ? 600 : t < 80 ? 520 : 150) * METRE) ** 2; })) continue next; }
      S[i] = S[i + 1] = S[i + 2] = 0;                                                               // nowhere dry
    }
  }
  /** Where the sea begins, for every last reach: up to there its line is drawn. */
  mouths() { const R = this.rivers, e = {}; for (let r = 0; r < R.n; r++) if (R.end[r] === 2) for (let k = 1; k <= M; k++) { const o = (r * PER + k + 1) * 3, x = R.pts[o], y = R.pts[o + 1], z = R.pts[o + 2]; if (k < M && (lie(this.shape, cellAt(this.grid, x, y, z), x, y, z, 0, L4), L4[0] > .25)) continue; /* well inland, no need to look closely */ this.along(r, k, Q8); this.look(Q8[0], Q8[1], Q8[2], 0, null, e, SHORE); if (e.coast < 0 || k === M) { R.mouth[r] = k; break; } } this.fine.clear(); }
  /** What `firth` needs to know of every mouth. All in metres from the point where the river comes to the shore: x y z of that point, how far it is felt, how wide its banks open on the one side and on the other,
   *  by how much `coast` grows in a metre there, then the course round it: x y z and half width of KNOTS points.
   *  brink: for every reach from where (u) and over how much of it (in u) its water comes down to the sea, 0 for one that lies there anyway. */
  firths() {
    const R = this.rivers, S = this.shape, all = [], e = {}; let plain = true; const at = (x, y, z, scale) => { const l = 1 / Math.sqrt(x * x + y * y + z * z); if (plain) { lie(S, cellAt(this.grid, x * l, y * l, z * l), x * l, y * l, z * l, scale, L4); return L4[0]; } this.look(x * l, y * l, z * l, scale, null, e, SHORE); return e.coast; }, by = (r, u) => { this.along(r, u, Q8); return at(Q8[0], Q8[1], Q8[2], 0); };
    for (let r = 0; r < R.n; r++) {
      if (R.end[r] !== 2) continue; let b = 0; for (plain = true; ;) { let a = R.mouth[r] - 1; b = R.mouth[r]; for (let k = 0; k < 9; k++) { const c = (a + b) / 2; if (by(r, c) < 0) b = c; else a = c; } if (!plain) break; const L = by(r, b); plain = false; if (L < 0 && by(r, b) === L) { plain = true; break; } }          // the bare shore will do, unless another river holds the land up here: `solid` in look
      this.along(r, b, Q8); const x = Q8[0], y = Q8[1], z = Q8[2], half = Q8[7], id = R.cellOf[r], high = Q8[6];
      const one = half * (3.4 + 3 * hash(id, 1, 57)), two = half * (3.4 + 3 * hash(id, 2, 57)), k = Math.max(one, two), far = k * 1.9 + half; let s = b; if (high > .02) { plain = true; for (const step = 15 / R.len[r] * M; s > Math.max(0, b - 24 * step); s -= step) { this.along(r, s, Q8); let sea = false; for (const q of [-1, 1]) { const w = q * (Q8[7] + 45) * METRE, X = Q8[0], Y = Q8[1], Z = Q8[2]; sea ||= at(X + (Y * Q8[5] - Z * Q8[4]) * w, Y + (Z * Q8[3] - X * Q8[5]) * w, Z + (X * Q8[4] - Y * Q8[3]) * w, 0) <= 0; } if (!sea) break; } plain = false; this.along(r, b, Q8); }          // one that comes to the shore aslant has the sea beside it before it is there, and has come down by then
      if (high > .02) { R.brink[r * 2] = Math.min(s, b - k * .6 / R.len[r] * M); R.brink[r * 2 + 1] = clamp(high * 16, 40, 1500) / R.len[r] * M; }          // the course knows the shore to some hundred metres only: here its water would still hang above the sea
      const d = Math.max(k * .6, 15) * METRE, tx = Q8[3], ty = Q8[4], tz = Q8[5], nx = y * tz - z * ty, ny = z * tx - x * tz, nz = x * ty - y * tx;
      const up = [-1, 0, 1].map(e => at(x - (tx - nx * e) * d, y - (ty - ny * e) * d, z - (tz - nz * e) * d, k)), g1 = up[1] - at(x + tx * d, y + ty * d, z + tz * d, k), g2 = up[2] - up[0], rise = clamp(Math.max(Math.sqrt(g1 * g1 + g2 * g2) / 2, up[0] * .8, up[1], up[2] * .8) / d / R_M, 1 / S.cellM, 12 / S.cellM);          // the steepest of what is seen from here: the land may rise at once and then lie flat
      const o = all.length; all.push(x, y, z, far, one, two, rise); for (let i = 0; i < KNOTS; i++) { this.along(r, clamp(b + (.4 - i / (KNOTS - 1)) * 2 * far / R.len[r] * M, 0, M), Q8); all.push((Q8[0] - x) * R_M, (Q8[1] - y) * R_M, (Q8[2] - z) * R_M, Q8[7]); }
    }
    R.firths = Float64Array.from(all); R.firthNear = around(this.grid, R.centre, R.firths, FIRTH, i => R.firths[i + 3] * METRE);
    for (let r = 0; r < R.n; r++) if (R.end[r] === 2) while (R.mouth[r] > 1) { this.along(r, R.mouth[r] - 1, Q8); this.look(Q8[0], Q8[1], Q8[2], 0, null, e, SHORE); if (e.coast >= 0) break; R.mouth[r]--; } this.fine.clear();
  }
  /** The shore round the mouths of rivers. A river of some width that simply runs into the sea has banks cut off with a ruler and square corners. So near a mouth sea and river are one water: the shore bends into
   *  the bank, in a curve that leaves the one and comes to the other without a corner, whatever the angle between them; the two sides open differently far. Only `coast` is changed, so all that asks the land sees the same.
   *  L: the coast here; i: the mouth. -> the coast with it. */
  firth(i, x, y, z, L, scale) {
    const F = this.rivers.firths, X = (x - F[i]) * R_M, Y = (y - F[i + 1]) * R_M, Z = (z - F[i + 2]) * R_M, far = F[i + 3], r2 = X * X + Y * Y + Z * Z; if (r2 >= far * far) return L; const one = F[i + 4], two = F[i + 5], rise = F[i + 6], most = one > two ? one : two, a = L / rise; if (a > most * 2.5 || a < -most) return L;
    let best = 1e18, side = 0, half = 0; for (let k = 0, o = i + 7; k < KNOTS - 1; k++, o += 4) { const px = X - F[o], py = Y - F[o + 1], pz = Z - F[o + 2], bx = F[o + 4] - F[o], by = F[o + 5] - F[o + 1], bz = F[o + 6] - F[o + 2], l2 = bx * bx + by * by + bz * bz; if (!(l2 > 0)) continue; let t = (px * bx + py * by + pz * bz) / l2; t = t < 0 ? 0 : t > 1 ? 1 : t; const cx = px - bx * t, cy = py - by * t, cz = pz - bz * t, d = cx * cx + cy * cy + cz * cz; if (d < best) { best = d; half = F[o + 3] + (F[o + 7] - F[o + 3]) * t; side = (x * (by * cz - bz * cy) + y * (bz * cx - bx * cz) + z * (bx * cy - by * cx)) / Math.sqrt(l2); } }
    const r = Math.sqrt(r2), k0 = one + (two - one) * smooth(-half, half, side), k = k0 * (1 - .8 * smooth(far * .5, far * .95, r)) /* the curve grows small with the way from the mouth, and only then is left out: fading the whole of it cut the bank at a corner where a river runs beside the shore */, b = Math.abs(Math.sqrt(best) - half), gap = 1 - Math.abs(a - b) / k; if (b >= a && gap <= 0) return L;
    const both = (a < b ? a : b) - (gap > 0 ? gap * gap * k * .25 : 0); return L - (a - both) * rise * smooth(k0 * 2.5, k0, a) * smooth(far, far * .8, r) * (scale > 0 ? smooth(.5, 1.5, k0 / scale) : 1);
  }
  /** The land without its rivers, lakes and places, in a quarter of the time: seen from orbit (points FAR metres apart or more) its heights are already the right ones. */
  static bare(grid, land) { const n = 6 * (grid.n * PATCH) ** 2 + 1, none = () => ({ start: new Int32Array(n), list: new Int32Array(0) }), o = new Float64Array(0); return new Land(grid, land, { shape: buildShape(grid, land.z || land.height), rivers: { n: 0, ...none(), near: none(), lakeNear: none(), firthNear: none(), firths: o, lakes: o, spot: o, spotOn: o, half: o, mouth: o } }); }
  /** Everything worked out, to hand to another thread; Land.from(grid, pack) is quick. */
  pack() { return { key: this.key, shape: this.shape, rivers: this.rivers }; }
  static from(grid, p) { return new Land(grid, p, p); }

  // ---- rivers -----------------------------------------------------------------------------------------------------
  /** The river's middle at u = 0..M along reach r, bends and all. out: x y z, tangent x y z (unit), level m, half width m.
   *  scale: metres between the points of a picture: bends too short for it are drawn flatter, and grow in as one comes nearer; 0: the river as it is. */
  along(r, u, out = new Float64Array(8), scale = 0) {
    const R = this.rivers, { pts } = R, k = u >= M ? M - 1 : Math.floor(u), t = u - k, o = (r * PER + k + 1) * 3, t2 = t * t, t3 = t2 * t; let x = 0, y = 0, z = 0;
    const a = -.5 * t3 + t2 - .5 * t, b = 1.5 * t3 - 2.5 * t2 + 1, c = -1.5 * t3 + 2 * t2 + .5 * t, d = .5 * t3 - .5 * t2, da = -1.5 * t2 + 2 * t - .5, db = 4.5 * t2 - 5 * t, dc = -4.5 * t2 + 4 * t + .5, dd = 1.5 * t2 - t;
    x = pts[o - 3] * a + pts[o] * b + pts[o + 3] * c + pts[o + 6] * d; y = pts[o - 2] * a + pts[o + 1] * b + pts[o + 4] * c + pts[o + 7] * d; z = pts[o - 1] * a + pts[o + 2] * b + pts[o + 5] * c + pts[o + 8] * d;
    let tx = pts[o - 3] * da + pts[o] * db + pts[o + 3] * dc + pts[o + 6] * dd, ty = pts[o - 2] * da + pts[o + 1] * db + pts[o + 4] * dc + pts[o + 7] * dd, tz = pts[o - 1] * da + pts[o + 2] * db + pts[o + 5] * dc + pts[o + 8] * dd, l = 1 / Math.sqrt(tx * tx + ty * ty + tz * tz); tx *= l; ty *= l; tz *= l;
    // bends: a wide lazy one after two small quick ones, then none for a while, never two alike. pace: how quickly they follow each other here; quick ones are small, or they would be hairpins
    const id = R.cellOf[r], j = r * (M + 1) + k, n = R.waves[r], s = u / M, q = s * n, len = R.len[r], w = this.phase(r, u), p0 = (this.phase(r, u + .02) - this.phase(r, u - .02)) * M / (.25132741 * n), pace = (p0 + Math.sqrt(p0 * p0 + .04)) * .5, wild = clamp(.62 + .95 * noise(q * .31 + id * 3.1, id * .77, 5.5), .04, 1.15) * 2 / (pace + pace * pace + .15), ends = smooth(0, 1.1, q) * smooth(0, 1.1, n - q);
    const A = (R.amp[j] + (R.amp[j + 1] - R.amp[j]) * t) * (scale ? swung(len / n / scale) : 1) * ends * 1.3 * wild / Math.sqrt(wild * wild + 1.69) * METRE, sn = exact.sin(w), at = s * len / 330, lean = STRAY * METRE * (R.room[j] + (R.room[j + 1] - R.room[j]) * t) * (scale ? swung(660 / scale) : 1) * smooth(0, .9, at) * smooth(0, .9, len / 330 - at) * noise(at + id * 1.37, 3.7, id * .71) /* longer and lazier than its bends: or a brook that is too steep for them would be a canal */, side = A * (.88 * sn + .3 * exact.sin(w * .437 + id)) + lean, slip = -A * Math.min(1, A * R_M * n * pace / len * 4) * .36 * exact.sin(2 * w);
    x += (y * tz - z * ty) * side + tx * slip; const y0 = y, z0 = z; y += (z * tx - (x - (y0 * tz - z0 * ty) * side - tx * slip) * tz) * side + ty * slip; z += ((x - (y0 * tz - z0 * ty) * side - tx * slip) * ty - y0 * tx) * side + tz * slip;
    // a side stream turns into the line of the river it joins over its last few widths
    if (R.end[r] === 1) { const rest = (1 - s) * len, b2 = R.half[R.next[r] * (M + 1) + R.join[r]], L = 40 + b2 * 5 + R.half[r * (M + 1) + M] * 10; if (rest < L) { const q = 1 - rest / L, k2 = q * q * (3 - 2 * q); this.back(R.next[r], R.join[r], rest, P, scale); const x1 = P[0], y1 = P[1], z1 = P[2]; x += (x1 - x) * k2; y += (y1 - y) * k2; z += (z1 - z) * k2; } }
    l = 1 / Math.sqrt(x * x + y * y + z * z); out[0] = x * l; out[1] = y * l; out[2] = z * l; out[3] = tx; out[4] = ty; out[5] = tz; let lv = fallTo(R.level[j], R.level[j + 1], R.fall[j * 2 + 1], R.fall[j * 2 + 2], t); if (R.brink[r * 2 + 1] > 0) { const x = (R.brink[r * 2] - u) / R.brink[r * 2 + 1]; if (x < 1) lv *= x > 0 ? x * (2 - x) : 0; } out[6] = lv; out[7] = R.half[j] + (R.half[j + 1] - R.half[j]) * t; return out;
  }
  /** Where in its swinging the river is at u, in turns times 2 pi. Every half turn is moved by chance, so one bend is three times as long as the next. */
  phase(r, u) {
    const id = this.rivers.cellOf[r], q = u / M * this.rivers.waves[r], i = Math.floor(q * 2), t = q * 2 - i, t2 = t * t, t3 = t2 * t, a = hash(id, i - 1, 41), b = hash(id, i, 41), c = hash(id, i + 1, 41), d = hash(id, i + 2, 41);
    return 2 * Math.PI * (q + BENDS / 6 * (a * (1 - 3 * t + 3 * t2 - t3) + b * (3 * t3 - 6 * t2 + 4) + c * (-3 * t3 + 3 * t2 + 3 * t + 1) + d * t3) + .6 * noise(q * .23 + id * 1.7, 9.1, id * .31));
  }
  /** The point `rest` metres before place k of reach z, up the main stem. */
  back(z, k, rest, out, scale = 0) { const R = this.rivers; let u = k - rest / R.len[z] * M; if (u < 0) { const m = R.main[z]; if (m < 0) u = 0; else { u = M + u * R.len[z] / R.len[m]; z = m; } } const keep = P2; this.along(z, Math.max(0, u), keep, scale); out[0] = keep[0]; out[1] = keep[1]; out[2] = keep[2]; }
  /** Reach r as points: every 2^level-th of its finest line (level 0). -> {n, p: xyz.., s: [level m, half m]..} */
  line(r, level = 0) {
    const full = this.steps(r), step = Math.min(full, 1 << level), n = M * full / step, p = new Float64Array((n + 1) * 3), s = new Float64Array((n + 1) * 2);
    for (let i = 0; i <= n; i++) { this.along(r, Math.min(M, i * step / full), Q8); p[i * 3] = Q8[0]; p[i * 3 + 1] = Q8[1]; p[i * 3 + 2] = Q8[2]; s[i * 2] = Q8[6]; s[i * 2 + 1] = Q8[7]; } return { n: n + 1, p, s };
  }
  /** Finest points between two points of the course; a power of two. */
  steps(r) { const R = this.rivers, w = R.len[r] / R.waves[r], want = R.len[r] / M / Math.max(3.5, w / 22); return clamp(1 << Math.ceil(exact.log2(want)), 8, 256); }
  /** The finest line between course points k and k+1: x y z level half per point. Kept while it is in use. */
  piece(j) {
    let q = this.fine.get(j); if (q) return q; const r = Math.floor(j / (M + 1)), k = j - r * (M + 1), n = this.steps(r); q = new Float64Array((n + 1) * 5); for (let i = 0; i <= n; i++) { this.along(r, k + i / n, Q8); q[i * 5] = Q8[0]; q[i * 5 + 1] = Q8[1]; q[i * 5 + 2] = Q8[2]; q[i * 5 + 3] = Q8[6]; q[i * 5 + 4] = Q8[7]; }
    if (this.fine.size > KEEP) { let n = KEEP / 4; for (const k of this.fine.keys()) { this.fine.delete(k); if (!--n) break; } } this.fine.set(j, q); return q;
  }

  // ---- places for towns ------------------------------------------------------------------------------------------------
  place(i) {
    const R = this.rivers, sp = R.spot, r = R.spotOn[i], u = R.spotOn[i + 1], side = R.spotOn[i + 2], q = this.along(r, u, Q8); const off = (q[7] + 1.5 + bankWide(q[7]) + 38) * METRE * side, nx = q[1] * q[5] - q[2] * q[4], ny = q[2] * q[3] - q[0] * q[5], nz = q[0] * q[4] - q[1] * q[3], x = q[0] + nx * off, y = q[1] + ny * off, z = q[2] + nz * off, l = 1 / Math.sqrt(x * x + y * y + z * z); sp[i] = x * l; sp[i + 1] = y * l; sp[i + 2] = z * l;
  }
  /** How high the terrace of a dry place lies: as the ground there. But above a river it lies as low as the slope stands towards it, so that there is level ground and then the valley's own wall: from the terrace in the middle of the slope the wall would begin at the first house. Never below the water that goes by. */
  terrace(i) {
    const { rivers: R } = this, sp = R.spot, x = sp[i], y = sp[i + 1], z = sp[i + 2], h = this.look(x, y, z, 30, null), s = patchAt(this.grid, x, y, z), P = R.pts; let near = 600 * METRE, dx = 0, dy = 0, dz = 0, wet = 0;
    for (let e = R.start[s]; e < R.start[s + 1]; e++) { const j = R.list[e], r = Math.floor(j / (M + 1)), k = j % (M + 1); if (k >= R.mouth[r]) continue; const o = (r * PER + k + 1) * 3, ax = P[o] - x, ay = P[o + 1] - y, az = P[o + 2] - z, bx = P[o + 3] - P[o], by = P[o + 4] - P[o + 1], bz = P[o + 5] - P[o + 2], t = clamp(-(ax * bx + ay * by + az * bz) / (bx * bx + by * by + bz * bz), 0, 1), cx = ax + bx * t, cy = ay + by * t, cz = az + bz * t, d = Math.sqrt(cx * cx + cy * cy + cz * cz); if (d < near) { near = d; dx = cx; dy = cy; dz = cz; wet = R.level[j] + (R.level[j + 1] - R.level[j]) * t; } }
    if (near === 600 * METRE) return h; const f = Math.min(150, Math.max(0, near * R_M - 40)) / (near * R_M || 1), X = x + dx * f, Y = y + dy * f, Z = z + dz * f, l = 1 / Math.sqrt(X * X + Y * Y + Z * Z); return Math.max(wet + 1.5, Math.min(h, this.look(X * l, Y * l, Z * l, 30, null)));
  }
  /** Where the nth town of a cell stands (n = 0, 1, 2): {dir, reach, u, side} ; reach -1: no river there. */
  spot(cell, n = 0) { return this.seat(cell * 3 + Math.min(2, n)); }
  /** The same by its number, as `seats` gives it; null for no such number. up: metres, the ground there. drowned: the cell is under
   *  water in this land, or has no dry place; `dir` is then its middle and `up` the water: a name can still be written there, but nothing stands. */
  seat(number) {
    if (!(number >= 0 && number < this.grid.C * 3)) return null; const i = number * 3, R = this.rivers, S = R.spot; if (S[i] || S[i + 1] || S[i + 2]) return { dir: S.subarray(i, i + 3), reach: R.spotOn[i], u: R.spotOn[i + 1], side: R.spotOn[i + 2], up: this.height(S[i], S[i + 1], S[i + 2]), drowned: false };
    const c = Math.floor(number / 3) * 3, d = this.grid.xyz.subarray(c, c + 3), w = this.water(d[0], d[1], d[2]); return { dir: d, reach: -1, u: 0, side: 0, up: w.kind === 'lake' ? w.level : Math.max(0, w.height), drowned: true };
  }

  // ---- the ground ------------------------------------------------------------------------------------------------------
  /** Height of the ground in metres above the sea (the bed, where there is water). scale: metres between the points you
   *  ask for; detail finer than that is left out, gradually. 0 = what one stands on. */
  height(x, y, z, scale = 0) { return this.look(x, y, z, scale, null); }
  /** Which water is here or nearest (rivers: within some hundred metres). Fills and returns `out`. */
  water(x, y, z, out = this.waterNear) { this.look(x, y, z, 0, out); return out; }
  /** The same without `height`, in a fraction of the time: for asking whether it is dry somewhere. */
  wet(x, y, z, out = this.waterNear) { this.look(x, y, z, 0, out, null, true); return out; }

  look(x, y, z, scale, wat, extra = null, only = false) {
    const { grid, shape: S, rivers: R } = this, n = grid.n, fc = faceCoords(x, y, z), f = fc.f, fa = (fc.a + 1) * n / 2, fb = (fc.b + 1) * n / 2, ci = clamp(Math.floor(fa), 0, n - 1), cj = clamp(Math.floor(fb), 0, n - 1), N = n * PATCH, patch = f * N * N + clamp(Math.floor(fb * PATCH), 0, N - 1) * N + clamp(Math.floor(fa * PATCH), 0, N - 1);
    lie(S, f * n * n + cj * n + ci, x, y, z, scale, lie4, only !== SHORE); let L = lie4[0]; const rough = lie4[3];
    // The valleys. Beside a river the ground is just above its water, on a floor of some width; from there the hills may rise,
    // or fall away, only so steeply. So every river lies in a valley as deep as it needs, and never on a dam. Seen from afar the floor
    // is at least as wide as two points of the net, so that it neither flickers nor hides the river.
    const { pts, half, amp, data: D } = R, some = this.window && this.trimmed(patch), list = some || R.list, s0 = some ? 0 : R.start[patch], s1 = some ? some.length : R.start[patch + 1], M1 = M + 1, Q = R.near, p0 = Q.start[patch], p1 = Q.start[patch + 1], K = R.lakeNear, k0 = K.start[patch], k1 = K.start[patch + 1], shaped = scale < FAR && (s1 > s0 || p1 > p0) && !(only && L >= .5); let hi = 0, lo = 0, ws = 0, solid = 0, flat = 0, clear = 1e9 /* metres from the floor of the nearest valley: gullies begin only further up its side, the greater the later */, valley = 0, lvs = 0, green = 0, uneven = 1, broken = 0, open = 0;
    const broad = scale * smooth(9, 26, scale);                      // close up nothing is added: it would move the whole hillside sideways, off the ground that things stand on
    const away = scale > 250 ? smooth(250, FAR, scale) : 0, T = 6000 * away * away;
    if (shaped) {
      uneven = 1 + .38 * noise(x * 260, y * 260 + 3, z * 260) + (scale < 200 ? .2 * noise(x * 710, y * 710, z * 710 + 5) : 0), broken = .5 * noise(x * 190 + 7, y * 190, z * 190) + .2 * noise(x * 470, y * 470 + 7, z * 470);
      for (let i = s0; i < s1; i++) {
        const j = list[i], r = j / M1 | 0, k = j - r * M1; if (k === M) continue; const o = j * STRIDE, x0 = D[o], y0 = D[o + 1], z0 = D[o + 2], x1 = D[o + STRIDE], y1 = D[o + STRIDE + 1], z1 = D[o + STRIDE + 2], bx = x1 - x0, by = y1 - y0, bz = z1 - z0; let t = ((x - x0) * bx + (y - y0) * by + (z - z0) * bz) / (bx * bx + by * by + bz * bz); let past = 0, over = t < 0 ? Math.max(t, -.6) : t > 1 ? Math.min(t - 1, .6) : 0; if (t < 0) { if (k || R.main[r] >= 0) past = -t; t = 0; } else if (t > 1) { if (k < M - 1 || R.end[r] < 2) past = t - 1; t = 1; }        // past: beside the next stretch rather than this one
        let cx = x0 + bx * t - x, cy = y0 + by * t - y, cz = z0 + bz * t - z, dd = cx * cx + cy * cy + cz * cz; const most = (D[o + 3] > D[o + STRIDE + 3] ? D[o + 3] : D[o + STRIDE + 3]) * METRE * 1.1; if (dd > most * most) continue;
        { // on the smooth curve through the points, not on the straight line between them
          const p = (r * PER + k) * 3, xa = pts[p], ya = pts[p + 1], za = pts[p + 2], xb = pts[p + 9], yb = pts[p + 10], zb = pts[p + 11]; let t2 = t * t, t3 = t2 * t, a = -.5 * t3 + t2 - .5 * t, b = 1.5 * t3 - 2.5 * t2 + 1, c = -1.5 * t3 + 2 * t2 + .5 * t, d = .5 * t3 - .5 * t2; cx = xa * a + x0 * b + x1 * c + xb * d - x; cy = ya * a + y0 * b + y1 * c + yb * d - y; cz = za * a + z0 * b + z1 * c + zb * d - z;
          // The refining is for near the water. As far off as a bend is round it would jump from one end of the stretch to the other: there the straight line's own t is kept
          const X = xa - x0 - x1 + xb, Y = ya - y0 - y1 + yb, Z = za - z0 - z1 + zb, round = 2 * (bx * bx + by * by + bz * bz) / (Math.sqrt(X * X + Y * Y + Z * Z) + 1e-12) * R_M, t0 = t, near = smooth(Math.min(500, round * .8), Math.min(200, round * .4), Math.sqrt(dd) * R_M);
          if (near > 0) for (let turn = 0; ; turn++) {
            a = -1.5 * t2 + 2 * t - .5; b = 4.5 * t2 - 5 * t; c = -4.5 * t2 + 4 * t + .5; d = 1.5 * t2 - t; const ux = xa * a + x0 * b + x1 * c + xb * d, uy = ya * a + y0 * b + y1 * c + yb * d, uz = za * a + z0 * b + z1 * c + zb * d; const go = (cx * ux + cy * uy + cz * uz) / (ux * ux + uy * uy + uz * uz); t -= go; t = t < 0 ? 0 : t > 1 ? 1 : t;
            t2 = t * t; t3 = t2 * t; a = -.5 * t3 + t2 - .5 * t; b = 1.5 * t3 - 2.5 * t2 + 1; c = -1.5 * t3 + 2 * t2 + .5 * t; d = .5 * t3 - .5 * t2; cx = xa * a + x0 * b + x1 * c + xb * d - x; cy = ya * a + y0 * b + y1 * c + yb * d - y; cz = za * a + z0 * b + z1 * c + zb * d - z; if (turn || t === 0 || t === 1 || go < .015 && go > -.015) break;
          }
          if (near > 0) { let o = 0; if (t === 0 || t === 1) { const ux = t ? (xb - x0) * .5 : (x1 - xa) * .5, uy = t ? (yb - y0) * .5 : (y1 - ya) * .5, uz = t ? (zb - z0) * .5 : (z1 - za) * .5, g = -(cx * ux + cy * uy + cz * uz) / (ux * ux + uy * uy + uz * uz); o = t ? clamp(g, 0, .6) : clamp(g, -.6, 0); } over += (o - over) * near; }
          if (near > 0 && near < 1 && t !== t0) { t = t0 + (t - t0) * near; t2 = t * t; t3 = t2 * t; a = -.5 * t3 + t2 - .5 * t; b = 1.5 * t3 - 2.5 * t2 + 1; c = -1.5 * t3 + 2 * t2 + .5 * t; d = .5 * t3 - .5 * t2; cx = xa * a + x0 * b + x1 * c + xb * d - x; cy = ya * a + y0 * b + y1 * c + yb * d - y; cz = za * a + z0 * b + z1 * c + zb * d - z; }
          dd = cx * cx + cy * cy + cz * cz;
        }
        const d = Math.sqrt(dd) * R_M, ts = t * t * (3 - 2 * t) /* so floor and walls go over from point to point without a crease across the valley */, reach = D[o + 3] + (D[o + STRIDE + 3] - D[o + 3]) * ts; if (d >= reach) continue;
        const so = (D[o + 8] + (D[o + STRIDE + 8] - D[o + 8]) * t) * smooth(1000, 300, d); if (so > solid) solid = so;
        const F = D[o + 6] + (D[o + STRIDE + 6] - D[o + 6]) * ts, e = d - (F - 12) / uneven - 12 - broad, r_ = 40 + F * .3; let g = d / reach; g = 1.0001 - g * g * g; const steep = (D[o + 7] + (D[o + STRIDE + 7] - D[o + 7]) * ts) * (1 + broken * (d > 500 ? 500 / d : 1)) / g; let up = 0, fall = 0; if (e > 0) { up = steep * (Math.sqrt(e * e + r_ * r_) - r_); fall = steep * (Math.sqrt(e * e + 250000) - 500); }
        const lv = fallTo(D[o + 4], D[o + STRIDE + 4], R.fall[j * 2 + 1], R.fall[j * 2 + 2], t) + over * R.fall[j * 2 + (over < 0 ? 1 : 2)] /* beyond its ends the stretch falls on, or the valley would go down in steps */, top = lv + bankOf(D[o + 5] + (D[o + STRIDE + 5] - D[o + 5]) * t) + .15, st = 1 - smooth(0, 60 + F * .4, e), q = d * d + 100; let w = g * g * g / (q * q); if (past > 0) { const f = 1 - past * Math.sqrt(bx * bx + by * by + bz * bz) * R_M / (6 + .8 * d); w *= f > .02 ? f * f : 4e-4; }
        ws += w; hi += w * (top + .45 + up); lo += w * (top - fall); lvs += w * lv; if (D[o + 9] > 0) open += w * (D[o + 9] + (D[o + STRIDE + 9] - D[o + 9]) * ts) * smooth(F + 15, F * 1.5 + 160, d);
        if (st > flat) flat = st; if (e / g < clear) clear = e / g; /* and none is felt at the end of its reach */ { const wide = (R.half[j] + (R.half[j + 1] - R.half[j]) * t) * (R.main[r] < 0 ? smooth(0, 9, k + t) : 1), b = (300 + wide * 14) * Math.min(1, .15 + wide * .5) * Math.max(.12, 1 + 1.4 * (uneven - 1 + broken * .8)); if (d < b * 2) { const m = smooth(b * 2, b * .2, d) * (R.main[r] < 0 && k < 9 ? smooth(0, 9, k + t) : 1) * g; green = green + m - green * m; } }
      }
      for (let i = p0; i < p1; i++) { const j = Q.list[i], dx = R.spot[j] - x, dy = R.spot[j + 1] - y, dz = R.spot[j + 2] - z, d = Math.sqrt(dx * dx + dy * dy + dz * dz) * R_M; if (d < PAD) { const st = 1 - smooth(110, 300, d); if (st > flat) flat = st; } }          // (of the grain of the ground alone)
      if (L < .5 && solid > 0) L += (.5 - L) * solid * (1 - away);
    }
    for (let i = R.firthNear.start[patch], e = R.firthNear.start[patch + 1]; i < e; i++) L = this.firth(R.firthNear.list[i], x, y, z, L, scale);
    // ---- lakes: their shores rise and fall as a river's do
    let kind = L > 0 ? '' : 'sea', lakeBank = 1e9, lakeLevel = 0, deep = 0;
    if (L > 0) for (let a = k0; a < k1; a++) {
      const i = K.list[a], r = R.lakes[i + 3] * R_M, e = shoreOf(R.lakes, i, x, y, z, scale); if (e > 1.6) continue; const lv = R.lakes[i + 4], d = e * r; if (d < lakeBank) { lakeBank = d; lakeLevel = lv; deep = e; }
      if (e > 0) { const es = shoreOf(R.lakes, i, x, y, z, 1e9), ds = Math.max(0, es) * r; let g = e / 1.6; g *= g * g; g = 1.0001 - g * g; const steep = wall(rough) / g, top = lv + .3 + Math.min(.7, d * .02), c = ds - r * .1 - 40; let up = 0, fall = 0; if (c > 0) { up = steep * (Math.sqrt(c * c + 14400) - 120); fall = steep * (Math.sqrt(c * c + 250000) - 500); } const q = c * c * (c > 0 ? 1 : 0) + 100, w = g * g * g / (q * q); ws += w; hi += w * (top + .3 + up); lo += w * (top - fall); lvs += w * lv; flat = Math.max(flat, 1 - smooth(0, 150, c)); if (c < clear) clear = c; { const m = smooth(850, 85, d); green = green + m - green * m; } }
    }
    if (ws > 0) { open /= ws; hi = hi / ws + T; lo = lo / ws - T; } else { hi = 1e9; lo = -1e9; }
    let h;
    if (only) { h = 0; if (L > 0 && deep < 0 && lakeBank < 1e8) kind = 'lake'; }
    else if (L > 0) {
      const ramp = climbIn(L, lie4[1]), am = (rough * .05 + 7) * smooth(0, .4, L), floor = 14 * L, H = hills(S, scale, am);
      let E = 0, G = 0; if (S.relief && scale < 5000) { slopes(S, x, y, z, s4); E = s4[0] * (scale > 0 ? smooth(3, 6.5, 8000 / scale) : 1) * smooth(0, .4, L); G = gullies(x, y, z, s4[1], s4[2], s4[3], s4[4], s4[5], scale, clear + T) * smooth(0, .8, L); }
      const up = (lie4[1] + 2.5) * ramp + H * am + E, whole = up, e = up - floor, dry = floor + (e + Math.sqrt(e * e + 16 * L)) * .5; h = dry;
      // the valley's walls keep something of the ridges and gullies of the hills they are cut into
      if (hi < 1e8) { h = least(h, hi, (.3 + Math.min(260, Math.max(0, hi - lo) * .4)) * Math.min(1, L * 6)); }
      if (lo > -1e8) { const l = lo > 0 ? lo * smooth(0, .03, L) : lo; h = -least(-h, -l, (.3 + Math.min(260, Math.max(0, hi - lo) * .4)) * Math.min(1, L * 6)); }
      if (open > 0) h += (dry - h) * open;
      // gullies and spurs come last, or the valley's walls would be bare of them; they never cut lower than the water they run to
      if (G) { G *= 1 - .4 * smooth(20, 400, whole - h); if (G < 0 && lo > -1e8) { const room = Math.max(0, h - lo) * .8 + open * 150; G = room * G / (room - G + 1e-9); } h += G; }
      // a place for a town without a river: a terrace, as high as the slope is there
      if (shaped) for (let i = p0; i < p1; i++) { const j = Q.list[i], dx = R.spot[j] - x, dy = R.spot[j + 1] - y, dz = R.spot[j + 2] - z, d = Math.sqrt(dx * dx + dy * dy + dz * dz) * R_M; if (d < PAD) { const n = 110 / uneven, t = d <= n ? 0 : d >= 600 ? 1 : (d - n) / (600 - n); let to = R.padUp[j / 3]; if (ws > 0 && clear < 80) to += (-least(-least(to, hi, 6), -lo, 6) - to) * smooth(80, 25, clear); /* the valley of a river that goes by stays as it is: filled up to the terrace it was a gorge as wide as the water, and the road over the bridge a ladder */ h += (to - h) * (1 - t * (.6 * (2 - t) * smooth(0, .3, t) + .4 * t * (3 - 2 * t))) /* no ring of cliffs round it: gentle by the terrace, and least where the slope has risen far above it */ * (1 - away); } }
      // meadows: what lies hardly higher than the water beside it
      if (green > 0) { const a = (3 + 5 * green) * (.8 + .6 * (uneven - 1 + broken * .8)); valley = a <= 0 ? 0 : green * smooth(a * 1.7, a * .1, h - lvs / ws - .8); }
      if (scale < 90) h += grain(S, x, y, z, scale) * smooth(0, .1, L) * (1 - .8 * flat) * .8;
      { const low = .5 * Math.min(1, L * 12), x = h - low; if (x < 2) h = low + (x + Math.sqrt(x * x + .04)) * .5; }          // no hollow inland goes below the sea: it would be painted as water
      if (deep >= 0 && deep < .45 && lakeBank < 1e8) h = Math.max(h, lakeLevel + .06 + Math.min(.5, lakeBank * .02) - 12 * smooth(.32, .45, deep));          // nothing beside a lake lies lower than its water
      if (deep < 0 && lakeBank < 1e8) { h = lakeLevel - 14 * Math.min(1, -deep * 3); kind = 'lake'; }
    } else { h = -(lie4[2] + 3) * -L / (-L + .22) * 1.22; }
    if (extra) { extra.coast = L; extra.valley = valley; extra.rough = rough; extra.deep = extra.bank = 0; } const sea = h < 0 ? -h : 0;
    // ---- the bed itself
    FC.r = -1; FC.d = 1e9; let best = 1e9, sure = 900;                        // sure: no water of a river left out below is nearer than this
    if (s1 > s0 && scale < 30 && only !== SHORE) {
      let cut = 1e9, dry = 1, bed = h;                                       // bed: the ground, nowhere below the banks
      for (let i = s0; i < s1; i++) {
        const j = list[i], r = j / M1 | 0, k = j - r * M1; if (k === M) continue; const b0 = half[j], b1 = half[j + 1], bm = b0 > b1 ? b0 : b1, o = (r * PER + k + 1) * 3, reach = (Math.max(amp[j], amp[j + 1]) * 1.55 + bm * 7 + 45 + STRAY) * METRE;
        // near enough to this stretch of its course?
        const ax = pts[o] - x, ay = pts[o + 1] - y, az = pts[o + 2] - z, bx = pts[o + 3] - pts[o], by = pts[o + 4] - pts[o + 1], bz = pts[o + 5] - pts[o + 2], l2 = bx * bx + by * by + bz * bz; let t = -(ax * bx + ay * by + az * bz) / l2; t = t < 0 ? 0 : t > 1 ? 1 : t; { const cx = ax + bx * t, cy = ay + by * t, cz = az + bz * t, g = reach + Math.sqrt(l2) * .10; const c2 = cx * cx + cy * cy + cz * cz; if (c2 > g * g) { const m = (Math.sqrt(c2) - g) * R_M + bm * 6 + 45; if (m < sure) sure = m; continue; } }
        const q = this.piece(j), n = q.length / 5 - 1; let bd = 1e9, bi = 0, bt = 0;
        for (let i = 0, o = 0; i < n; i++, o += 5) { const ax = q[o] - x, ay = q[o + 1] - y, az = q[o + 2] - z, bx = q[o + 5] - q[o], by = q[o + 6] - q[o + 1], bz = q[o + 7] - q[o + 2]; let t = -(ax * bx + ay * by + az * bz) / (bx * bx + by * by + bz * bz); t = t < 0 ? 0 : t > 1 ? 1 : t; const cx = ax + bx * t, cy = ay + by * t, cz = az + bz * t, d = cx * cx + cy * cy + cz * cz; if (d < bd) { bd = d; bi = i; bt = t; } }
        const d = Math.sqrt(bd) * R_M, oq = bi * 5, hw = q[oq + 4] + (q[oq + 9] - q[oq + 4]) * bt, lv = q[oq + 3] + (q[oq + 8] - q[oq + 3]) * bt, bank = bankOf(hw), slope = bankWide(hw), edge = d - hw;
        if (edge < best) { best = edge; FC.r = r; FC.j = j; FC.u = k + (bi + bt) / n; FC.d = d; FC.half = hw; FC.level = lv; const l = 1 / (Math.sqrt((q[oq + 5] - q[oq]) ** 2 + (q[oq + 6] - q[oq + 1]) ** 2 + (q[oq + 7] - q[oq + 2]) ** 2) || 1); FC.tx = (q[oq + 5] - q[oq]) * l; FC.ty = (q[oq + 6] - q[oq + 1]) * l; FC.tz = (q[oq + 7] - q[oq + 2]) * l; }
        const show = scale > 0 ? smooth(1.3, .3, scale / hw) : 1; if (show <= 0) continue;
        if (L > 0) { const lack = lv + bank - h; if (lack > 0) { let near = smooth(hw * 5 + 32, slope + 1, edge) * show * smooth(0, .12, L); if (bt === 0 && bi === 0 || bt === 1 && bi === n - 1) { const e = q[oq + 5] - q[oq], f = q[oq + 6] - q[oq + 1], g = q[oq + 7] - q[oq + 2], t = ((x - q[oq]) * e + (y - q[oq + 1]) * f + (z - q[oq + 2]) * g) / (e * e + f * f + g * g), past = (t < 0 ? -t : t - 1) * Math.sqrt(e * e + f * f + g * g) * R_M; near *= Math.max(0, 1 - past / (4 + .5 * d)); } if (h + lack * near > bed) bed = h + lack * near; } }
        if (edge < slope && (k === 0 || bi > 0 || bt > 0)) { /* up the river from where this stretch begins the one before it digs: this one, already lower, took the banks there away from under the water */ const p = edge < 0 ? lv - depthOf(hw) * (1 - (d / hw) ** 2) * (L > 0 ? 1 : smooth(-.12, 0, L)) : lv + Math.max(bank, h - lv) * smooth(0, slope, edge); if (p < cut) cut = p; if (1 - show < dry) dry = 1 - show; }
      }
      if (kind !== 'lake') { if (cut < bed && (L > 0 || cut < 0)) bed += (cut - bed) * (1 - dry); h = bed; }
      // Where sea and river are one water: how far it is to a true bank, and how deep the water is to look. By `coast` and the bed alone the bare shore, which runs on through the river's mouth, and the river's own edge out in the open water
      // were drawn as shores, with sand and surf along them, and a steep sea floor beside the shallow river as a step in the blue
      if (extra && best < 1e8 && (L < 0 || h < 0 && L < .5)) {
        const hw = FC.half, near = smooth(hw * 6 + 40, hw, best) * smooth(1.3, .3, scale / hw), out = Math.max(0, -L * S.cellM * .5), bank = out + Math.max(0, -best), a = bank * .035;
        extra.bank = bank * near; extra.deep = sea + (Math.max(a / (1 + a / 5), Math.min(sea, 3 + .15 * Math.max(0, best) + .5 * Math.max(0, out - hw * .6))) - sea) * near;
      }
    }
    if (wat) {
      wat.height = h; wat.reach = -1; wat.u = 0; wat.half = 0; wat.dir[0] = wat.dir[1] = wat.dir[2] = 0; wat.level = 0; wat.coast = L;
      if (kind === 'sea') { wat.kind = kind; wat.bank = Math.min(-.01, L * S.cellM * .5); } else if (kind === 'lake') { wat.kind = kind; wat.bank = lakeBank; wat.level = lakeLevel; }
      else { wat.kind = best < 0 ? 'river' : ''; const shore = L * S.cellM * .5; if (best < 1e8 && best <= shore) { wat.bank = Math.min(best, sure); wat.reach = FC.r; wat.u = FC.u; wat.half = FC.half; wat.level = FC.level; wat.dir[0] = FC.tx; wat.dir[1] = FC.ty; wat.dir[2] = FC.tz; } else { wat.bank = Math.min(shore, sure); if (lakeBank < shore) { wat.bank = Math.min(lakeBank, sure); wat.level = lakeLevel; } } }
    }
    return h;
  }

  /** Of the rivers of a small square, those that can matter inside `window` (a ball x y z radius): the same answers, sooner. */
  trimmed(patch) {
    const W = this.window; let l = W.lists.get(patch); if (l) return l; const { list, start, data: D } = this.rivers; l = [];
    for (let i = start[patch]; i < start[patch + 1]; i++) { const j = list[i]; if (j % (M + 1) === M) continue; const o = j * STRIDE, X = D[o], Y = D[o + 1], Z = D[o + 2], bx = D[o + STRIDE] - X, by = D[o + STRIDE + 1] - Y, bz = D[o + STRIDE + 2] - Z, t = clamp(((W.x - X) * bx + (W.y - Y) * by + (W.z - Z) * bz) / (bx * bx + by * by + bz * bz), 0, 1), dx = X + bx * t - W.x, dy = Y + by * t - W.y, dz = Z + bz * t - W.z, far = Math.max(D[o + 3], D[o + STRIDE + 3]) * METRE * 1.1 + W.r; if (dx * dx + dy * dy + dz * dz <= far * far) l.push(j); }
    W.lists.set(patch, l); return l;
  }

  // ---- for the picture ---------------------------------------------------------------------------------------------------
  /** A square of ground for drawing: (n+1) x (n+1) corners of the square (i, j) of 2^level x 2^level on a cube face, and one
   *  row more all round, so m = n + 3 to a side; corner (u, v) is at (v + 1) * m + u + 1. Squares of one level meet exactly.
   *  h: metres, Float32. coast: how far inland, 0 on the shore, below 0 at sea, about 1 half a cell off. deep: metres of water to show where h is below 0, bank: metres to the true bank where river and sea are one, else 0 (see look). rgba: r shore (128 = the line, 255 = half a cell inland), g water of rivers and lakes (0..255 of this
   *  point's surroundings), b groves (see wood.js), a valley floor (0 hills .. 255 meadow by the water). */
  tile(face, level, i, j, n = 64) {
    const m = n + 3, h = new Float32Array(m * m), coast = new Float32Array(m * m), deep = new Float32Array(m * m), bank = new Float32Array(m * m), rgba = new Uint8Array(m * m * 4), step = 2 / (2 ** level * n), a0 = -1 + i * 2 / 2 ** level, b0 = -1 + j * 2 / 2 ** level, scale = step * this.shape.cellM * this.grid.n / 2, wat = newWater(), e = {}; let lo = 1e9, hi = -1e9; dirs(face, a0 + step * n / 2, b0 + step * n / 2, v3); if (level > 6) this.window = { x: v3[0], y: v3[1], z: v3[2], r: scale * n * METRE, lists: new Map() };
    for (let v = -1, o = 0; v <= n + 1; v++) for (let u = -1; u <= n + 1; u++, o++) {
      dirs(face, a0 + u * step, b0 + v * step, v3); const x = v3[0], y = v3[1], z = v3[2], q = h[o] = this.look(x, y, z, scale, wat, e); if (q < lo) lo = q; if (q > hi) hi = q;
      coast[o] = e.coast; deep[o] = q < 0 ? e.deep || -q : 0; bank[o] = e.bank; rgba[o * 4] = clamp(Math.round(128 + e.coast * 254), 0, 255); rgba[o * 4 + 1] = wat.kind === 'sea' || wat.bank > scale && wat.kind === '' ? 0 : Math.round(255 * clamp(.5 - wat.bank / scale, 0, 1)); rgba[o * 4 + 2] = clamp(Math.round(128 + grove(x, y, z, scale) * 42), 0, 255); rgba[o * 4 + 3] = Math.round(255 * e.valley);
    }
    this.window = null; return { face, level, i, j, n, m, h, coast, deep, bank, rgba, scale, lo, hi, rivers: this.streams(face, level, i, j, n, scale, h) };
  }
  /** The rivers of one square as lines that lie on that very square: cut off at its edges, where the neighbour's go on; with as
   *  many points as its scale is worth; and never under it, because `up` is the water's level or the drawn ground, whichever is higher.
   *  -> {start: first point of each line, and the end; reach: of each line; dir: x y z..; data: [up m, half width m, level m, u along the reach]..} */
  streams(face, level, ti, tj, n, scale, h) {
    const R = this.rivers, N = this.grid.n * PATCH, W = 2 ** level, m = n + 3, D = [], A = [], start = [], ids = [], least = scale * .0015, G = FACES.subarray(face * 9, face * 9 + 9), rs = new Set();
    const s = N / W, a0 = Math.max(0, Math.floor(ti * s)), a1 = Math.min(N - 1, Math.ceil((ti + 1) * s) - 1), b0 = Math.max(0, Math.floor(tj * s)), b1 = Math.min(N - 1, Math.ceil((tj + 1) * s) - 1); if (R.n) { if (a1 - a0 > N / 2) for (let r = 0; r < R.n; r++) rs.add(r); else for (let y = b0; y <= b1; y++) for (let x = a0; x <= a1; x++) { const p = (face * N + y) * N + x; for (let i = R.start[p]; i < R.start[p + 1]; i++) rs.add(R.list[i] / (M + 1) | 0); } }
    // where a direction is in the square's own points: 0..n
    const on = [0, 0], where = (x, y, z) => { const w = x * G[0] + y * G[1] + z * G[2]; if (w < .3) return false; on[0] = ((exact.atan((x * G[3] + y * G[4] + z * G[5]) / w) * 4 / Math.PI + 1) / 2 * W - ti) * n; on[1] = ((exact.atan((x * G[6] + y * G[7] + z * G[8]) / w) * 4 / Math.PI + 1) / 2 * W - tj) * n; return true; };
    const ground = (u, v) => { const i = clamp(Math.floor(u), 0, n - 1), j = clamp(Math.floor(v), 0, n - 1), s = clamp(u - i, 0, 1), t = clamp(v - j, 0, 1), o = (j + 1) * m + i + 1; return s + t <= 1 ? h[o] + (h[o + 1] - h[o]) * s + (h[o + m] - h[o]) * t : h[o + m + 1] + (h[o + m] - h[o + m + 1]) * (1 - s) + (h[o + 1] - h[o + m + 1]) * (1 - t); };
    for (const r of [...rs].sort((a, b) => a - b)) {
      if (R.half[r * (M + 1) + M] < least) continue; const full = this.steps(r), step = clamp(1 << Math.max(0, Math.floor(exact.log2(scale * .9 * M * full / R.len[r]))), 1, full), end = R.end[r] === 3 ? this.lakeEnd(r, scale) : R.end[r] === 2 ? R.mouth[r] : this.shoreUp(r, scale); let open = false, pu = 0, pv = 0, P = null;
      for (let i = 0; ; i++) {
        const u = Math.min(end, i * step / full); this.along(r, u, Q8, scale); const c = where(Q8[0], Q8[1], Q8[2]) ? [Q8[0], Q8[1], Q8[2], Q8[6], Q8[7], u] : null, cu = on[0], cv = on[1];
        if (c && P) {                                                       // the part of this stretch inside, with a point wherever it leaves a triangle
          let t0 = 0, t1 = 1; const du = cu - pu, dv = cv - pv; for (const [p, d] of [[pu, du], [pv, dv]]) if (!d) { if (p < 0 || p >= n) t1 = -1; } else { const a = -p / d, b = (n - p) / d; t0 = Math.max(t0, Math.min(a, b)); t1 = Math.min(t1, Math.max(a, b)); }
          if (t0 < t1) {
            const ts = [t0, t1]; for (const [p, d] of [[pu, du], [pv, dv], [pu + pv, du + dv]]) if (Math.abs(d) > 1e-9) { const lo = Math.min(p + d * t0, p + d * t1), hi = Math.max(p + d * t0, p + d * t1); for (let g = Math.ceil(lo); g <= hi; g++) ts.push((g - p) / d); } ts.sort((a, b) => a - b);
            if (!open) { start.push(A.length / 4); ids.push(r); open = true; } else if (ts[0] === t0) ts.shift(); let last = -1; for (const t of ts) { if (t <= last + 1e-6 && last >= 0) continue; last = t; const x = P[0] + (c[0] - P[0]) * t, y = P[1] + (c[1] - P[1]) * t, z = P[2] + (c[2] - P[2]) * t, l = 1 / Math.sqrt(x * x + y * y + z * z), lv = P[3] + (c[3] - P[3]) * t; D.push(x * l, y * l, z * l); A.push(Math.max(lv, ground(pu + du * t, pv + dv * t)), P[4] + (c[4] - P[4]) * t, lv, P[5] + (c[5] - P[5]) * t); }
            if (t1 < 1) open = false;
          } else open = false;
        } else open = false;
        P = c; pu = cu; pv = cv; if (u >= end) break;
      }
    }
    start.push(A.length / 4); return { start: Int32Array.from(start), reach: Int32Array.from(ids), dir: Float64Array.from(D), data: Float32Array.from(A) };
  }
  /** How far a river is drawn that runs into a lake: a little into its water. */
  lakeEnd(r, scale = 0) {
    const R = this.rivers, L = R.lakes, p = this.along(r, M, P2); let i = -1; for (let k = 0; k < L.length; k += 5) if (shoreOf(L, k, p[0], p[1], p[2], 0) < 0) i = k; if (i < 0) return R.mouth[r];
    let a = 0, b = M; for (let k = 1; k <= M * 4; k++) { this.along(r, k / 4, P2); if (shoreOf(L, i, P2[0], P2[1], P2[2], scale) < 0) { b = k / 4; break; } a = k / 4; } for (let k = 0; k < 9; k++) { const u = (a + b) / 2; this.along(r, u, P2); if (shoreOf(L, i, P2[0], P2[1], P2[2], scale) < 0) b = u; else a = u; } return Math.min(M, b + Math.max(12, scale * 3) / R.len[r] * M);
  }
  /** How far a side stream is drawn: to the bank of the greater river, as long as it is only a line itself; near enough to have a width it runs on into it, and the two are one water. */
  shoreUp(r, scale) {
    const R = this.rivers, z = R.next[r]; if (R.end[r] !== 1 || z < 0) return M; const c = R.join[r], big = R.half[z * (M + 1) + c]; if (R.half[r * (M + 1) + M] > scale * .5 || big < scale * .12) return M;
    const n = 24, by = (big * 5 + 200) / R.len[z] * M / n, L = SIDE; for (let g = 0; g <= n; g++) { const u = c + (g - n * .8) * by; if (u < 0 && R.main[z] >= 0) this.along(R.main[z], M + u * R.len[z] / R.len[R.main[z]], P2, scale); else this.along(z, clamp(u, 0, M), P2, scale); L[g * 3] = P2[0]; L[g * 3 + 1] = P2[1]; L[g * 3 + 2] = P2[2]; }
    const off = u => { this.along(r, u, P2, scale); let d = 9; for (let g = 0; g < n * 3; g += 3) { const bx = L[g + 3] - L[g], by = L[g + 4] - L[g + 1], bz = L[g + 5] - L[g + 2], x = P2[0] - L[g], y = P2[1] - L[g + 1], z = P2[2] - L[g + 2], t = clamp((x * bx + y * by + z * bz) / (bx * bx + by * by + bz * bz || 1), 0, 1); d = Math.min(d, (x - bx * t) ** 2 + (y - by * t) ** 2 + (z - bz * t) ** 2); } return Math.sqrt(d) * R_M - big * .94; };
    const go = Math.min(4, (big * 5 + 200) / R.len[r] * M); let a = M - go, b = M; for (let i = 1; i <= 24; i++) { const u = M - go + go * i / 24; if (off(u) < 0) { b = u; break; } a = u; } for (let i = 0; i < 8; i++) { const u = (a + b) / 2; if (off(u) < 0) b = u; else a = u; } return b;
  }
  /** What this land changed against an earlier one: 1 for every small square (PATCH x PATCH to a cell) that looks different now. */
  changed(old) {
    const { grid } = this, N = grid.n * PATCH, out = new Uint8Array(6 * N * N), A = this.shape, B = old.shape, R = this.rivers, Q = old.rivers, C = grid.C, cell = new Uint8Array(C), off = (a, b, e) => Math.abs(a - b) > e;
    for (let c = 0; c < C; c++) if (off(A.coast[c], B.coast[c], 2e-4) || off(A.up[c], B.up[c], .02) || off(A.deep[c], B.deep[c], .1) || off(A.rough[c], B.rough[c], .05)) cell[c] = 1;
    const wide = new Uint8Array(C); for (let c = 0; c < C; c++) for (let i = A.start[c]; i < A.start[c + 1]; i++) if (cell[A.list[i]]) { wide[c] = 1; break; }
    const same = (r, q) => { if (r.length !== q.length) return false; for (let i = 0; i < r.length; i++) { const a = r[i] * STRIDE, b = q[i] * STRIDE; for (let e = 0; e < STRIDE; e++) if (Math.abs(R.data[a + e] - Q.data[b + e]) > LITTLE[e]) return false; const g = r[i] / (M + 1) | 0, h = q[i] / (M + 1) | 0; if (Math.abs(R.amp[r[i]] - Q.amp[q[i]]) > .05 || Math.abs(R.room[r[i]] - Q.room[q[i]]) > .003 || Math.abs(R.waves[g] - Q.waves[h]) > 1e-9 || R.cellOf[g] !== Q.cellOf[h] || Math.abs(R.brink[g * 2] - Q.brink[h * 2]) > 1e-4 || Math.abs(R.brink[g * 2 + 1] - Q.brink[h * 2 + 1]) > 1e-4 || Math.abs(R.fall[r[i] * 2] - Q.fall[q[i] * 2]) > .02 || Math.abs(R.fall[r[i] * 2 + 1] - Q.fall[q[i] * 2 + 1]) > .02) return false; } return true; };
    const near = (L, i, a, G, j, b, k) => { const x = L.list.subarray(L.start[i], L.start[i + 1]), y = G.list.subarray(G.start[j], G.start[j + 1]); if (x.length !== y.length) return false; for (let e = 0; e < x.length; e++) for (let d = 0; d < k; d++) if (Math.abs(a[x[e] + d] - b[y[e] + d]) > (d < 3 ? 1e-9 : .004)) return false; return true; };
    for (let p = 0; p < out.length; p++) { const f = Math.floor(p / (N * N)), j = Math.floor(p / N) % N, i = p % N, c = (f * grid.n + Math.floor(j / PATCH)) * grid.n + Math.floor(i / PATCH); if (wide[c] || !sameSlopes(A, B, f, i, j, PATCH) || !same(R.list.subarray(R.start[p], R.start[p + 1]), Q.list.subarray(Q.start[p], Q.start[p + 1])) || !near(R.near, p, R.spot, Q.near, p, Q.spot, 3) || R.near.start[p] < R.near.start[p + 1] && Math.abs(R.padUp[R.near.list[R.near.start[p]] / 3] - Q.padUp[Q.near.list[Q.near.start[p]] / 3]) > .02 || !near(R.lakeNear, p, R.lakes, Q.lakeNear, p, Q.lakes, 5) || !near(R.firthNear, p, R.firths, Q.firthNear, p, Q.firths, FIRTH)) out[p] = 1; }
    return out;
  }
}
const LITTLE = [1e-9, 1e-9, 1e-9, 4, .02, .01, .5, .002, .01, .02];             // of R.data: x y z, reach, level, half, floor, steep, solid, open: what nobody sees
const SIDE = new Float64Array(75), Q8 = new Float64Array(8), P2 = new Float64Array(8), L4 = new Float64Array(4);
export { M, METRE, halfWidth, hash };
