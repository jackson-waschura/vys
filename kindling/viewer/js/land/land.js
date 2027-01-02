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
const DIP = 8;
const CUTS = new Float64Array(4096);                 // what the waters near a place would leave of the ground there, and how far off the edge of each is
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
    if (built) return; const R = this.rivers, sp = R.spot, on = R.spotOn; R.brink = new Float64Array(R.n * 2); R.lowAt = new Int32Array(R.n).fill(-1); R.low = new Float64Array(0); R.gone = new Uint8Array(R.n).fill(99); this.turnings(); for (let i = 0; i < sp.length; i += 3) if (on[i] >= 0) this.place(i);
    R.lakeNear = around(grid, R.centre, R.lakes, 5, i => R.lakes[i + 3] * 2.6); R.near = { start: new Int32Array(R.start.length), list: new Int32Array(0) }; R.firths = new Float64Array(0); R.firthNear = R.near; this.mouths(); this.firths(); this.sink(); this.dry();
    // places without a river: the hills are levelled there to the height the middle of the place has anyway
    const up = R.padUp = new Float64Array(sp.length / 3); for (let i = 0; i < sp.length; i += 3) if (on[i] < 0 && (sp[i] || sp[i + 1] || sp[i + 2])) up[i / 3] = Math.max(1.5, this.terrace(i)); R.near = around(grid, R.centre, sp, 3, i => on[i] < 0 ? PAD * METRE : 0); delete R.centre; delete R.risk; delete R.wide; delete R.pool;
  }
  /** Any place for a town that came out in some other water goes to the other bank, or a little up or down the river; or, where nothing helps, to the middle of its cell. */
  dry() {
    const R = this.rivers, S = R.spot, on = R.spotOn, X = this.grid.xyz, bad = i => { const w = this.wet(S[i], S[i + 1], S[i + 2]); return w.kind !== '' || w.bank < 15; };
    next: for (let i = 0; i < S.length; i += 3) {
      if (!R.risk[i / 3] || !S[i] && !S[i + 1] && !S[i + 2] || !bad(i)) continue;                    // risk: other water may be near
      if (on[i] >= 0) { const u = on[i + 1], side = on[i + 2]; for (let t = 1; t < 16; t++) { on[i + 1] = clamp(u + (t >> 2) * (t & 2 ? .4 : -.4), .5, M - .5); on[i + 2] = t & 1 ? -side : side; this.place(i); if (!bad(i)) continue next; } on[i] = on[i + 1] = on[i + 2] = -1; }
      const c = Math.floor(i / 9) * 3, kin = [0, 3, 6].map(o => c * 3 + o).find(j => j < i && (S[j] || S[j + 1])), k0 = [S[kin], S[kin + 1], S[kin + 2]]; for (let t = 0; t < (kin === undefined ? 80 : 260); t++) { const by = t < 80 ? X.subarray(c, c + 3) : k0, s = (t < 80 ? 100 * t : t < 200 ? 30 * (t - 40) : 24 * (t - 180)) * METRE, x = by[0] + (hash(i, t, 1) - .5) * s, y = by[1] + (hash(i, t, 2) - .5) * s, z = by[2] + (hash(i, t, 3) - .5) * s,       // round the cell's middle, and at last round a place that is dry already
         l = 1 / Math.sqrt(x * x + y * y + z * z); S[i] = x * l; S[i + 1] = y * l; S[i + 2] = z * l; if (!bad(i) && ![0, 3, 6].some(o => { const j = c * 3 + o; return j !== i && (S[i] - S[j]) ** 2 + (S[i + 1] - S[j + 1]) ** 2 + (S[i + 2] - S[j + 2]) ** 2 < ((t < 40 || t > 79 && t < 200 ? 600 : t < 80 ? 520 : 150) * METRE) ** 2; })) continue next; }
      S[i] = S[i + 1] = S[i + 2] = 0;                                                               // nowhere dry
    }
  }
  /** Where the sea begins, for every last reach: up to there its line is drawn. */
  mouths() { const R = this.rivers, e = {}, inland = new Float32Array(R.n * (M + 1)).fill(-1); for (let r = 0; r < R.n; r++) if (R.end[r] === 2) for (let k = 1; k <= M; k++) { const o = (r * PER + k + 1) * 3, x = R.pts[o], y = R.pts[o + 1], z = R.pts[o + 2]; lie(this.shape, cellAt(this.grid, x, y, z), x, y, z, 0, L4); inland[r * (M + 1) + k] = L4[0]; if (k < M && L4[0] > .25) continue; /* well inland, no need to look closely */ this.along(r, k, Q8); this.look(Q8[0], Q8[1], Q8[2], 0, null, e, SHORE); if (e.coast < 0 || k === M) { R.mouth[r] = k; break; } } this.ashore(inland); this.fine.clear(); }
  /** Between two points of its course on land a river may cross a bay, some fifty metres and more. There it ends: it used to run on, a dark ribbon through the sea and up the next beach. R.meets: where it comes to the sea, for those alone, or 0;
   *  R.gone: the point from which there is no river any more. One that others join further down goes on as it was. */
  ashore(inland) {
    const R = this.rivers, N = M + 1, e = {}, meets = R.meets = new Float64Array(R.n), gone = R.gone = new Uint8Array(R.n).fill(99), last = new Uint8Array(R.n); for (let r = 0; r < R.n; r++) if (R.end[r] < 2 && R.next[r] >= 0) last[R.next[r]] = Math.max(last[R.next[r]], R.join[r]);
    for (let r = 0; r < R.n; r++) { if (R.end[r] !== 2) continue; let run = 0; for (let k = Math.max(1, last[r]); k < R.mouth[r] - 1 && run < 2; k++) {
      const j = r * (M + 1) + k; if (inland[j] > .15 && inland[j + 1] > .15) { run = 0; continue; }
      const seen = [run > 0], wet = i => { if (seen[i] === undefined) { this.along(r, k + i / 8, Q8); this.look(Q8[0], Q8[1], Q8[2], 0, null, e, SHORE); seen[i] = e.coast < 0; } return seen[i]; };
      for (let i = 1; i <= 8 && run < 2; i++) if (i & 1 ? wet(i - 1) && wet(i) : wet(i) && wet(i - 1)) { run = 2; meets[r] = k + (i - 1) / 8; gone[r] = R.mouth[r] = Math.ceil(meets[r]); }          // two in the sea one after the other: an odd one is asked only beside an even one that is
      if (run < 2) run = wet(8) ? 1 : 0;
    } }
    const on = R.spotOn; for (let i = 0; i < on.length; i += 3) if (on[i] >= 0 && on[i + 1] >= gone[on[i]] - 1) on[i] = on[i + 1] = on[i + 2] = -1;          // who lived by it there has a place without a river
  }
  /** What `firth` needs to know of every mouth. All in metres from the point where the river comes to the shore: x y z of that point, how far it is felt, how wide its banks open on the one side and on the other,
   *  by how much `coast` grows in a metre there, then the course round it: x y z and half width of KNOTS points.
   *  brink: for every reach from where (u) and over how much of it (in u) its water comes down to the sea, 0 for one that lies there anyway. */
  firths() {
    const R = this.rivers, S = this.shape, all = [], e = {}; let plain = true; const at = (x, y, z, scale) => { const l = 1 / Math.sqrt(x * x + y * y + z * z); if (plain) { lie(S, cellAt(this.grid, x * l, y * l, z * l), x * l, y * l, z * l, scale, L4); return L4[0]; } this.look(x * l, y * l, z * l, scale, null, e, SHORE); return e.coast; }, by = (r, u) => { this.along(r, u, Q8); return at(Q8[0], Q8[1], Q8[2], 0); };
    for (let r = 0; r < R.n; r++) {
      if (R.end[r] !== 2) continue; let b = 0; for (plain = true; ;) { let a = R.mouth[r] - 1; b = R.meets[r] || R.mouth[r]; if (R.meets[r]) a = Math.max(a, b - .125); for (let k = 0; k < 9; k++) { const c = (a + b) / 2; if (by(r, c) < 0) b = c; else a = c; } if (!plain) break; const L = by(r, b); plain = false; if (L < 0 && by(r, b) === L) { plain = true; break; } }          // the bare shore will do, unless another river holds the land up here: `solid` in look
      this.along(r, b, Q8); const x = Q8[0], y = Q8[1], z = Q8[2], half = Q8[7], id = R.cellOf[r], high = Q8[6];
      const one = half * (3.4 + 3 * hash(id, 1, 57)), two = half * (3.4 + 3 * hash(id, 2, 57)), k = Math.max(one, two), far = k * 1.9 + half; let s = b; if (high > .02) { plain = true; for (const step = 15 / R.len[r] * M; s > Math.max(0, b - 24 * step); s -= step) { this.along(r, s, Q8); let sea = false; for (const q of [-1, 1]) { const w = q * (Q8[7] + 45) * METRE, X = Q8[0], Y = Q8[1], Z = Q8[2]; sea ||= at(X + (Y * Q8[5] - Z * Q8[4]) * w, Y + (Z * Q8[3] - X * Q8[5]) * w, Z + (X * Q8[4] - Y * Q8[3]) * w, 0) <= 0; } if (!sea) break; } plain = false; this.along(r, b, Q8); }          // one that comes to the shore aslant has the sea beside it before it is there, and has come down by then
      if (high > .02) { R.brink[r * 2] = Math.min(s, b - k * .6 / R.len[r] * M); R.brink[r * 2 + 1] = clamp(high * 16, 40, 1500) / R.len[r] * M; }          // the course knows the shore to some hundred metres only: here its water would still hang above the sea
      const d = Math.max(k * .6, 15) * METRE, tx = Q8[3], ty = Q8[4], tz = Q8[5], nx = y * tz - z * ty, ny = z * tx - x * tz, nz = x * ty - y * tx;
      const up = [-1, 0, 1].map(e => at(x - (tx - nx * e) * d, y - (ty - ny * e) * d, z - (tz - nz * e) * d, k)), g1 = up[1] - at(x + tx * d, y + ty * d, z + tz * d, k), g2 = up[2] - up[0], rise = clamp(Math.max(Math.sqrt(g1 * g1 + g2 * g2) / 2, up[0] * .8, up[1], up[2] * .8) / d / R_M, 1 / S.cellM, 12 / S.cellM);          // the steepest of what is seen from here: the land may rise at once and then lie flat
      const o = all.length; all.push(x, y, z, far, one, two, rise); for (let i = 0; i < KNOTS; i++) { this.along(r, clamp(b + (.4 - i / (KNOTS - 1)) * 2 * far / R.len[r] * M, 0, M), Q8); all.push((Q8[0] - x) * R_M, (Q8[1] - y) * R_M, (Q8[2] - z) * R_M, Q8[7]); }
    }
    R.firths = Float64Array.from(all); R.firthNear = around(this.grid, R.centre, R.firths, FIRTH, i => R.firths[i + 3] * METRE);
    for (let r = 0; r < R.n; r++) if (R.end[r] === 2) while (R.mouth[r] > 1 && !R.meets[r]) { this.along(r, R.mouth[r] - 1, Q8); this.look(Q8[0], Q8[1], Q8[2], 0, null, e, SHORE); if (e.coast >= 0) break; R.mouth[r]--; } this.fine.clear();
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
  /** R.off: how many metres a stream leaves the line through its points where it turns into a wide river (`along`), for each stretch: there `look` has to look for it further off, or its water ended in a meadow some hundred metres before the river. */
  turnings() {
    const R = this.rivers, { n, pts } = R, N = M + 1, off = R.off = new Float32Array(n * N), Q = new Float64Array(8); for (let r = 0; r < n; r++) { if (R.end[r] !== 1) continue; const L = 40 + R.half[R.next[r] * N + R.join[r]] * 5 + R.half[r * N + M] * 10; for (let k = Math.max(0, M - Math.ceil(L / R.len[r] * M)); k < M; k++) {
      const o = (r * PER + k + 1) * 3, bx = pts[o + 3] - pts[o], by = pts[o + 4] - pts[o + 1], bz = pts[o + 5] - pts[o + 2], l2 = bx * bx + by * by + bz * bz; let far = 0; for (let i = 0; i <= 6; i++) { this.along(r, k + i / 6, Q); const x = Q[0] - pts[o], y = Q[1] - pts[o + 1], z = Q[2] - pts[o + 2], t = clamp((x * bx + y * by + z * bz) / l2, 0, 1); far = Math.max(far, (x - bx * t) ** 2 + (y - by * t) ** 2 + (z - bz * t) ** 2); } off[r * N + k] = Math.sqrt(far) * R_M * 1.05;
    } } }
  /** The highest that the water of reach r may stand at u, for what lies beside it (`sink`). */
  low(r, u) { const { lowAt, low } = this.rivers, x = clamp(u, 0, M) * DIP, i = Math.min(M * DIP - 1, Math.floor(x)), o = lowAt[r] + i; return low[o] + (low[o + 1] - low[o]) * (x - i); }
  /** The levels are found at the points of the courses, some hundred metres apart. Between them a stream may come close beside lower water, mostly just before it joins it, or its banks go down to the sea sooner than it does; there it
   *  stood metres above the ground beside it. So it comes down in time, and so does the floor of its valley: R.low, for the few reaches that need it (R.lowAt: where theirs begins, or -1), DIP values from point to point of the course. */
  sink() {
    const R = this.rivers, { n, pts, half, amp, level, len, list, start } = R, N = M + 1, K = M * DIP + 1, caps = new Map(), held = new Map(), pairs = [], Q = new Float64Array(8), W = newWater(), e = {};
    const mid = new Float64Array(n * N * 4); for (let r = 0; r < n; r++) for (let k = 0; k < M; k++) { const j = r * N + k, o = (r * PER + k + 1) * 3, i = j * 4, x = pts[o + 3] - pts[o], y = pts[o + 4] - pts[o + 1], z = pts[o + 5] - pts[o + 2]; mid[i] = pts[o] + x / 2; mid[i + 1] = pts[o + 1] + y / 2; mid[i + 2] = pts[o + 2] + z / 2; mid[i + 3] = Math.sqrt(x * x + y * y + z * z) * .55 + ((amp[j] + amp[j + 1]) * .8 + Math.max(half[j], half[j + 1]) + STRAY + 20 + R.off[j]) * METRE; }
    const plain = (r, u) => { const k = u >= M ? M - 1 : Math.floor(u), j = r * N + k; let lv = fallTo(level[j], level[j + 1], R.fall[j * 2 + 1], R.fall[j * 2 + 2], u - k); if (R.brink[r * 2 + 1] > 0) { const x = (R.brink[r * 2] - u) / R.brink[r * 2 + 1]; if (x < 1) lv *= x > 0 ? x * (2 - x) : 0; } return lv; };          // the level as `along` has it
    // may they come near each other, by the straight lines between their points and how far each strays from its own?
    const by = (a, b) => { const o = (a + 2 * (a / N | 0) + 1) * 3, p = (b + 2 * (b / N | 0) + 1) * 3, ex = pts[p + 3] - pts[p], ey = pts[p + 4] - pts[p + 1], ez = pts[p + 5] - pts[p + 2], l2 = ex * ex + ey * ey + ez * ez || 1e-30, X = pts[o + 3] - pts[o], Y = pts[o + 4] - pts[o + 1], Z = pts[o + 5] - pts[o + 2], la = Math.sqrt(X * X + Y * Y + Z * Z), lb = Math.sqrt(l2), far = mid[a * 4 + 3] - la * .55 + mid[b * 4 + 3] - lb * .55 + .1 * (la + lb) + la / 8 + 60 * METRE; for (let i = 0; i < 5; i++) { const x = pts[o] + X * i / 4 - pts[p], y = pts[o + 1] + Y * i / 4 - pts[p + 1], z = pts[o + 2] + Z * i / 4 - pts[p + 2], t = clamp((x * ex + y * ey + z * ez) / l2, 0, 1); if ((x - ex * t) ** 2 + (y - ey * t) ** 2 + (z - ez * t) ** 2 < far * far) return true; } return false; };
    for (let a = 0; a < n * N; a++) {          // all that could be near it is on the list of the small square where its middle lies
      const k = a % N, ra = (a - k) / N; if (k >= R.mouth[ra] || k === M) continue; const i = a * 4, x = mid[i], y = mid[i + 1], z = mid[i + 2], l = 1 / Math.sqrt(x * x + y * y + z * z), s = patchAt(this.grid, x * l, y * l, z * l), top = level[a] - 1;
      for (let g = start[s]; g < start[s + 1]; g++) { const b = list[g]; if (top < level[b + 1]) continue; const q = b * 4, d = mid[i + 3] + mid[q + 3], X = x - mid[q], Y = y - mid[q + 1], Z = z - mid[q + 2]; if (X * X + Y * Y + Z * Z > d * d || b >= ra * N && b < ra * N + N || b % N >= R.mouth[b / N | 0] || b % N === M || !by(a, b)) continue; pairs.push([a, b]); }
    }
    // Few of them matter: so first the plain curve through the points, DIP stretches of every piece, and how far its water may stray from that; bends and all (`bent`) only where by this it could stand too high.
    // a side stream turns into the other river over its last L metres: with `rest` to go it is drawn by q q (3 - 2 q), q = 1 - rest / L, towards a place no more than 2 rest away, so never by more than .52 L
    const turn = j => { const r = j / N | 0; if (R.end[r] !== 1) return 0; const L = 40 + half[R.next[r] * N + R.join[r]] * 5 + half[r * N + M] * 10; return j % N + 1 > M - L / len[r] * M ? .55 * L + Math.max(half[j], half[j + 1]) : 0; };
    const ties = [], rough = new Map(), curves = new Map(), step = [], far_ = j => Math.max(amp[j], amp[j + 1]) * 1.61 + 1.39 * STRAY * Math.max(R.room[j], R.room[j + 1]) + Math.max(half[j], half[j + 1], turn(j));
    for (let i = 0; i <= DIP; i++) { const t = i / DIP, t2 = t * t, t3 = t2 * t; step.push([-.5 * t3 + t2 - .5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + .5 * t, .5 * t3 - .5 * t2]); }
    const curve = j => { let q = curves.get(j); if (q) return q; q = new Float64Array(DIP * 4 + 4); const o = (j + 2 * (j / N | 0)) * 3; for (let i = 0; i <= DIP; i++) { const [a, b, c, d] = step[i]; for (let e = 0; e < 3; e++) q[i * 4 + e] = (pts[o + e] * a + pts[o + 3 + e] * b + pts[o + 6 + e] * c + pts[o + 9 + e] * d) * R_M; q[i * 4 + 3] = plain(j / N | 0, j % N + i / DIP); } curves.set(j, q); return q; };
    const bent = j => { let q = rough.get(j); if (q) return q; const r = j / N | 0, m = Math.max(DIP, this.steps(r) >> 2); q = new Float64Array((m + 1) * 5); for (let i = 0; i <= m; i++) { this.along(r, j % N + i / m, Q); for (let e = 0; e < 3; e++) q[i * 5 + e] = Q[e]; q[i * 5 + 4] = Q[7]; } rough.set(j, q); return q; };
    const spots = new Map(), spot = (r, u) => { const id = (r * N + u) * DIP; let q = spots.get(id); if (!q) spots.set(id, q = this.along(r, u)); return q; };
    /** One tie, for place i of piece a beside piece b: [reach, place of its table, the other reach, where there, how much higher this one may stand], or null if they are not near. */
    const tie = (a, b, i, top, stray) => {
      const ra = a / N | 0, rb = b / N | 0, B = b * 4, u = a % N + i / DIP, Q = spot(ra, u); const all = mid[B + 3] + (60 + Q[7]) * METRE; if ((Q[0] - mid[B]) ** 2 + (Q[1] - mid[B + 1]) ** 2 + (Q[2] - mid[B + 2]) ** 2 > all * all) return null;
      const x0 = Q[0], y0 = Q[1], z0 = Q[2], h0 = Q[7]; if (!near(top, b, stray - far_(a) + h0, x0 * R_M, y0 * R_M, z0 * R_M)) return undefined; const q = bent(b), m = q.length / 5 - 1; let best = 1e9, v = 0, w = 0; for (let h = 0, o = 0; h < m; h++, o += 5) { const bx = q[o + 5] - q[o], by = q[o + 6] - q[o + 1], bz = q[o + 7] - q[o + 2], x = x0 - q[o], y = y0 - q[o + 1], z = z0 - q[o + 2], t = clamp((x * bx + y * by + z * bz) / (bx * bx + by * by + bz * bz), 0, 1), d = (x - bx * t) ** 2 + (y - by * t) ** 2 + (z - bz * t) ** 2; if (d < best) { best = d; v = b % N + (h + t) / m; w = q[o + 4]; } }
      const far = Math.sqrt(best) * R_M, gap = far - h0 - w; if (R.end[ra] === 0 && R.next[ra] === rb && a % N === M - 1 && b % N === 0 && far > .7 * ((M - u) * len[ra] + v * len[rb]) / M) return null; /* one river, going on */
      return gap < 60 ? [ra, a % N * DIP + i, rb, v, .8 + .5 * Math.max(0, gap - 12)] : null;
    };
    /** May water that stands at `top` in x0 y0 z0 (metres) stand too high above that of piece b, as it is held now, if the two stray so far? */
    const near = (top, b, stray, x0, y0, z0) => { const B = curve(b), c = caps.get(b / N | 0), from = b % N * DIP; let under = c ? Math.min(B[DIP * 4 + 3], c[from + DIP]) : B[DIP * 4 + 3];
      for (let h = DIP - 1, o = h * 4; h >= 0 && top > under + .75; h--, o -= 4) { const room = 12 + Math.min(48, (top - under - .75) * 2) + stray, bx = B[o + 4] - B[o], by = B[o + 5] - B[o + 1], bz = B[o + 6] - B[o + 2], x = x0 - B[o], y = y0 - B[o + 1], z = z0 - B[o + 2], t = clamp((x * bx + y * by + z * bz) / (bx * bx + by * by + bz * bz), 0, 1); if ((x - bx * t) ** 2 + (y - by * t) ** 2 + (z - bz * t) ** 2 < room * room) return true; under = c ? Math.min(B[o + 3], c[from + h]) : B[o + 3]; }
      return false; };
    // a steep brook that hardly gets on for a while in its swinging: it falls by its course, and here that was five metres in four
    const at = new Float64Array(DIP * 3 + 3), lv = new Float64Array(DIP + 1); for (let r = 0; r < n; r++) for (let k = 0; k < Math.min(M, R.mouth[r]); k++) { const j = r * N + k; if (level[j] - level[j + 1] < Math.max(6, len[r] / M * .1) || amp[j] + amp[j + 1] < 4) continue;
      { const q = curve(j), w = 1.3 * Math.max(half[j], half[j + 1]) + 2 * (far_(j) - Math.max(half[j], half[j + 1])); let may = false; for (let i = 1; i <= DIP && !may; i++) for (let e = Math.max(0, i - 3); e < i; e++) { const x = q[i * 4] - q[e * 4], y = q[i * 4 + 1] - q[e * 4 + 1], z = q[i * 4 + 2] - q[e * 4 + 2]; if (q[e * 4 + 3] - q[i * 4 + 3] > Math.max(.79, Math.sqrt(x * x + y * y + z * z) - w)) may = true; } if (!may) continue; }          // by the plain curve it gets on well enough
      for (let i = 0; i <= DIP; i++) { this.along(r, k + i / DIP, Q); at[i * 3] = Q[0]; at[i * 3 + 1] = Q[1]; at[i * 3 + 2] = Q[2]; lv[i] = Q[6]; for (let e = Math.max(0, i - 3); e < i; e++) { const far = Math.sqrt((Q[0] - at[e * 3]) ** 2 + (Q[1] - at[e * 3 + 1]) ** 2 + (Q[2] - at[e * 3 + 2]) ** 2) * R_M, over = Math.max(.8, far - 1.3 * Q[7]); if (lv[e] > lv[i] + over) ties.push([r, k * DIP + e, r, k + i / DIP, over]); } } }
    const of = (r, u) => { const lv = plain(r, u), c = caps.get(r); if (!c) return lv; const x = Math.min(M, u) * DIP, i = Math.min(K - 2, Math.floor(x)); return Math.min(lv, c[i] + (c[i + 1] - c[i]) * (x - i)); };
    /** Reach r at most so high at i; below that nowhere higher, and above it only by a slope that water may have. -> was it higher? */
    const hold = (r, i, top) => { if (of(r, i / DIP) <= top + .02) return false; let c = caps.get(r); if (!c) caps.set(r, c = new Float64Array(K).fill(1e6)); const least_ = len[r] / M / DIP * .2, rise = e => { const k = Math.min(M - 1, e / DIP | 0); return Math.max(least_, (level[r * N + k] - level[r * N + k + 1]) / DIP * 1.6); }; for (let e = i; e < K && c[e] > top; e++) c[e] = top; for (let e = i - 1, t = top + rise(i - 1); e >= 0 && c[e] > t; e--, t += rise(e)) c[e] = t; held.set(r, (held.get(r) || 0) + 1); return true; };
    /** The level of reach r where it is nearest to p, from the piece of place i on. */
    const beside = (r, i, [x, y, z]) => { const k0 = Math.min(M - 1, i / DIP | 0); let best = 1e9, lv = 0; for (let k = k0; k < M && k <= k0 + (i % DIP > DIP - 3 ? 1 : 0); k++) { const q = this.piece(r * N + k); for (let o = 0; o < q.length - 5; o += 5) { const bx = q[o + 5] - q[o], by = q[o + 6] - q[o + 1], bz = q[o + 7] - q[o + 2], X = x - q[o], Y = y - q[o + 1], Z = z - q[o + 2], t = clamp((X * bx + Y * by + Z * bz) / (bx * bx + by * by + bz * bz), 0, 1), d = (X - bx * t) ** 2 + (Y - by * t) ** 2 + (Z - bz * t) ** 2; if (d < best) { best = d; lv = q[o + 3] + (q[o + 8] - q[o + 3]) * t; } } } return lv; };
    for (let r = 0; r < n; r++) if (R.end[r] === 2) { const b = R.mouth[r], from = Math.max(0, b - 1 - Math.ceil((half[r * N + b] * 14 + 60) / len[r] * M)); for (let i = b * DIP; i >= Math.floor(from * DIP); i--) {          // up from the sea, as far as the shore is felt: further inland `look` lifts the banks itself
      const high = plain(r, i / DIP); if (high < .5) continue; this.along(r, i / DIP, Q); this.look(Q[0], Q[1], Q[2], 0, null, e, SHORE); if (e.coast > .3) break; if (e.coast > .13) continue;
      const [x, y, z, tx, ty, tz, lv, hw] = Q, L = e.coast, firm = L => (high + bankOf(hw)) * smooth(.005, .035, L) > high - .15, side = [-4, -1, 1, 4].map(s => { const w = (s < 0 ? s - hw : s + hw) * METRE, X = x + (y * tz - z * ty) * w, Y = y + (z * tx - x * tz) * w, Z = z + (x * ty - y * tx) * w, l = 1 / Math.sqrt(X * X + Y * Y + Z * Z); return [X * l, Y * l, Z * l]; });
      if (firm(L) && side.every(p => firm(this.look(...p, 0, null, e, SHORE) || e.coast) && beside(r, i, p) > high - .15)) continue;          // so far inland the floor of the valley holds the banks up (see `lo` in `look`), and no lower part of the same river lies there
      let g = 1e9; for (const [X, Y, Z] of side) { this.water(X, Y, Z, W); if (W.kind === 'river' || W.kind === 'lake') continue; g = Math.min(g, W.height); }
      if (g < lv - .3) hold(r, i, Math.max(0, g - .3)); } }
    const strays = pairs.map(([a, b]) => far_(a) + far_(b) + .002 * (len[a / N | 0] + len[b / N | 0]) / M), found = [], asked = new Int32Array(pairs.length).fill(-1);          // held: how often a reach was lowered. A pair is asked again only when its lower water was
    for (let more = true, turn = 0; more && turn < 12; turn++) { more = false; const bind = ([r, i, q, v, over]) => { if (hold(r, i, Math.max(0, of(q, v)) + over)) more = true; };
      for (let p = 0; p < pairs.length; p++) { const [a, b] = pairs[p], now = held.get(b / N | 0) || 0; let own = found[p];
        if (asked[p] !== now) { asked[p] = now; const A = curve(a); for (let i = 0; i <= DIP; i++) if (!own || own[i] === undefined) { const top = of(a / N | 0, a % N + i / DIP); if (near(top, b, strays[p], A[i * 4], A[i * 4 + 1], A[i * 4 + 2])) { const t = tie(a, b, i, top, strays[p]); if (t !== undefined) (own ||= found[p] = Array(DIP + 1).fill(undefined))[i] = t; } } }
        if (own) for (const t of own) if (t) bind(t); }
      ties.forEach(bind);
      // and where one runs into another both stand alike
      for (const r of [...caps.keys()]) { if (R.end[r] < 2) { const z = R.next[r], j = R.join[r]; if (hold(z, j * DIP, of(r, M))) more = true; } }
      for (let r = 0; r < n; r++) if (R.end[r] < 2 && caps.has(R.next[r]) && hold(r, M * DIP, of(R.next[r], R.join[r]))) more = true; }
    R.low = new Float64Array(caps.size * K); let o = 0; for (const [r, c] of caps) { R.low.set(c, o); R.lowAt[r] = o; o += K; }
    for (const j of [...this.fine.keys()]) if (caps.has(j / N | 0) || R.end[j / N | 0] === 1 && caps.has(R.next[j / N | 0])) this.fine.delete(j);          // what has not come down may stay
  }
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
    l = 1 / Math.sqrt(x * x + y * y + z * z); out[0] = x * l; out[1] = y * l; out[2] = z * l; out[3] = tx; out[4] = ty; out[5] = tz; let lv = fallTo(R.level[j], R.level[j + 1], R.fall[j * 2 + 1], R.fall[j * 2 + 2], t); if (R.brink[r * 2 + 1] > 0) { const x = (R.brink[r * 2] - u) / R.brink[r * 2 + 1]; if (x < 1) lv *= x > 0 ? x * (2 - x) : 0; } if (R.lowAt[r] >= 0) lv = Math.min(lv, this.low(r, u)); out[6] = lv; out[7] = R.half[j] + (R.half[j + 1] - R.half[j]) * t; return out;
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
    if (near === 600 * METRE) return h; const W = this.water(x, y, z, newWater()); if (W && W.reach >= 0 && W.bank < 600) wet = Math.max(wet, W.level); const f = Math.min(150, Math.max(0, near * R_M - 40)) / (near * R_M || 1), X = x + dx * f, Y = y + dy * f, Z = z + dz * f, l = 1 / Math.sqrt(X * X + Y * Y + Z * Z); return Math.max(wet + 1.5, Math.min(h, this.look(X * l, Y * l, Z * l, 30, null)));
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
      if (!only) uneven = 1 + .38 * noise(x * 260, y * 260 + 3, z * 260) + (scale < 200 ? .2 * noise(x * 710, y * 710, z * 710 + 5) : 0), broken = .5 * noise(x * 190 + 7, y * 190, z * 190) + .2 * noise(x * 470, y * 470 + 7, z * 470);
      for (let i = s0; i < s1; i++) {
        const j = list[i], r = j / M1 | 0, k = j - r * M1; if (k === M || k >= R.gone[r]) continue; const o = j * STRIDE; if (only && !(D[o + 8] > 0) && !(D[o + STRIDE + 8] > 0)) continue; /* of the valley nothing is asked but how far it holds the sea off */ const x0 = D[o], y0 = D[o + 1], z0 = D[o + 2], x1 = D[o + STRIDE], y1 = D[o + STRIDE + 1], z1 = D[o + STRIDE + 2], bx = x1 - x0, by = y1 - y0, bz = z1 - z0; let t = ((x - x0) * bx + (y - y0) * by + (z - z0) * bz) / (bx * bx + by * by + bz * bz); let past = 0, over = t < 0 ? Math.max(t, -.6) : t > 1 ? Math.min(t - 1, .6) : 0; if (t < 0) { if (k || R.main[r] >= 0) past = -t; t = 0; } else if (t > 1) { if (k < M - 1 || R.end[r] < 2) past = t - 1; t = 1; }        // past: beside the next stretch rather than this one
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
        const so = (D[o + 8] + (D[o + STRIDE + 8] - D[o + 8]) * t) * smooth(1000, 300, d); if (so > solid) solid = so; if (only) continue;
        const F = D[o + 6] + (D[o + STRIDE + 6] - D[o + 6]) * ts, e = d - (F - 12) / uneven - 12 - broad, r_ = 40 + F * .3; let g = d / reach; g = 1.0001 - g * g * g; const steep = (D[o + 7] + (D[o + STRIDE + 7] - D[o + 7]) * ts) * (1 + broken * (d > 500 ? 500 / d : 1)) / g; let up = 0, fall = 0; if (e > 0) { up = steep * (Math.sqrt(e * e + r_ * r_) - r_); fall = steep * (Math.sqrt(e * e + 250000) - 500); }
        let lv = fallTo(D[o + 4], D[o + STRIDE + 4], R.fall[j * 2 + 1], R.fall[j * 2 + 2], t) + over * R.fall[j * 2 + (over < 0 ? 1 : 2)] /* beyond its ends the stretch falls on, or the valley would go down in steps */; if (R.lowAt[r] >= 0) { const c = this.low(r, k + t); if (c < lv) lv = c; } const top = lv + bankOf(D[o + 5] + (D[o + STRIDE + 5] - D[o + 5]) * t) + .15, st = 1 - smooth(0, 60 + F * .4, e), q = d * d + 100; let w = g * g * g / (q * q); if (past > 0) {
          // but behind a sharp bend it is beside neither, so no more than it lies along that one: else the outside of a hairpin was nobody's, and the walls of waters far off stood up there with a scoop between them
          const p = (r * PER + k + (t ? 2 : 1)) * 3, e = t ? p + 3 : p - 3, ux = pts[e] - pts[p], uy = pts[e + 1] - pts[p + 1], uz = pts[e + 2] - pts[p + 2], on = ((x - pts[p]) * ux + (y - pts[p + 1]) * uy + (z - pts[p + 2]) * uz) / (Math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-12);
          const f = 1 - Math.min(past * Math.sqrt(bx * bx + by * by + bz * bz), on > 0 ? on : 0) * R_M / (6 + .8 * d); w *= f > .02 ? f * f : 4e-4;
        }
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
      const i = K.list[a], r = R.lakes[i + 3] * R_M, e = shoreOf(R.lakes, i, x, y, z, scale); if (e > 1.6) continue; const lv = R.lakes[i + 4], d = e * r; if (d < lakeBank) { lakeBank = d; lakeLevel = lv; deep = e; } if (only) continue;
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
      let cut = 1e9, dry = 1, bed = h, cuts = 0, rim = 0;                                       // bed: the ground, nowhere below the banks
      for (let i = s0; i < s1; i++) {
        const j = list[i], r = j / M1 | 0, k = j - r * M1; if (k === M || k >= R.gone[r]) continue; const b0 = half[j], b1 = half[j + 1], bm = b0 > b1 ? b0 : b1, o = (r * PER + k + 1) * 3, reach = (Math.max(amp[j], amp[j + 1]) * 1.55 + bm * 7 + 45 + STRAY + R.off[j]) * METRE;
        // near enough to this stretch of its course?
        const ax = pts[o] - x, ay = pts[o + 1] - y, az = pts[o + 2] - z, bx = pts[o + 3] - pts[o], by = pts[o + 4] - pts[o + 1], bz = pts[o + 5] - pts[o + 2], l2 = bx * bx + by * by + bz * bz; let t = -(ax * bx + ay * by + az * bz) / l2; t = t < 0 ? 0 : t > 1 ? 1 : t; { const cx = ax + bx * t, cy = ay + by * t, cz = az + bz * t, g = reach + Math.sqrt(l2) * .10; const c2 = cx * cx + cy * cy + cz * cz; if (c2 > g * g) { const m = (Math.sqrt(c2) - g) * R_M + bm * 6 + 45; if (m < sure) sure = m; continue; } }
        const q = this.piece(j), n = q.length / 5 - 1; let bd = 1e9, bi = 0, bt = 0;
        for (let i = 0, o = 0; i < n; i++, o += 5) { const ax = q[o] - x, ay = q[o + 1] - y, az = q[o + 2] - z, bx = q[o + 5] - q[o], by = q[o + 6] - q[o + 1], bz = q[o + 7] - q[o + 2]; let t = -(ax * bx + ay * by + az * bz) / (bx * bx + by * by + bz * bz); t = t < 0 ? 0 : t > 1 ? 1 : t; const cx = ax + bx * t, cy = ay + by * t, cz = az + bz * t, d = cx * cx + cy * cy + cz * cz; if (d < bd) { bd = d; bi = i; bt = t; } }
        if (k + 1 === R.gone[r] && k + (bi + bt) / n > R.meets[r]) continue; /* out in the bay: no bed on its far shore */ const d = Math.sqrt(bd) * R_M, oq = bi * 5, hw = q[oq + 4] + (q[oq + 9] - q[oq + 4]) * bt, lv = q[oq + 3] + (q[oq + 8] - q[oq + 3]) * bt, bank = bankOf(hw), slope = bankWide(hw), edge = d - hw;
        if (edge < best) { best = edge; rim = lv + bank; FC.r = r; FC.j = j; FC.u = k + (bi + bt) / n; FC.d = d; FC.half = hw; FC.level = lv; const l = 1 / (Math.sqrt((q[oq + 5] - q[oq]) ** 2 + (q[oq + 6] - q[oq + 1]) ** 2 + (q[oq + 7] - q[oq + 2]) ** 2) || 1); FC.tx = (q[oq + 5] - q[oq]) * l; FC.ty = (q[oq + 6] - q[oq + 1]) * l; FC.tz = (q[oq + 7] - q[oq + 2]) * l; }
        const show = scale > 0 ? smooth(1.3, .3, scale / hw) : 1; if (show <= 0) continue;
        if (L > 0) { const lack = lv + bank - h; if (lack > 0) { let near = smooth(hw * 5 + 32, slope + 1, edge) * show * smooth(0, .12, L); if (bt === 0 && bi === 0 || bt === 1 && bi === n - 1) { const e = q[oq + 5] - q[oq], f = q[oq + 6] - q[oq + 1], g = q[oq + 7] - q[oq + 2], t = ((x - q[oq]) * e + (y - q[oq + 1]) * f + (z - q[oq + 2]) * g) / (e * e + f * f + g * g), past = (t < 0 ? -t : t - 1) * Math.sqrt(e * e + f * f + g * g) * R_M; near *= Math.max(0, 1 - past / (4 + .5 * d)); } if (h + lack * near > bed) bed = h + lack * near; } }
        if (edge < slope && (k === 0 || bi > 0 || bt > 0)) { /* up the river from where this stretch begins the one before it digs: this one, already lower, took the banks there away from under the water */ const p = edge < 0 ? lv - depthOf(hw) * (1 - (d / hw) ** 2) * (L > 0 ? 1 : smooth(-.12, 0, L)) : lv + Math.max(bank, h - lv) * smooth(0, slope, edge); CUTS[cuts++] = p; CUTS[cuts++] = edge; if (1 - show < dry) dry = 1 - show; }
      }
      // each digs its banks; but the bank of the water that is nearest is not dug away by lower water beyond it: where a stream ran along close above another one it stood higher than the ground beside it
      for (let i = 0; i < cuts; i += 2) { let p = CUTS[i]; const e = CUTS[i + 1]; if (p < rim && e > best && best > 0) p += (rim - p) * smooth(.2, .55, e / (e + best)) * (L > 0 ? 1 : 0); if (p < cut) cut = p; }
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
      if (R.half[r * (M + 1) + M] < least) continue; const full = this.steps(r), step = clamp(1 << Math.max(0, Math.floor(exact.log2(scale * .9 * M * full / R.len[r]))), 1, full), end = R.end[r] === 3 ? this.lakeEnd(r, scale) : R.end[r] === 2 ? R.meets[r] || R.mouth[r] : this.shoreUp(r, scale); let open = false, pu = 0, pv = 0, P = null;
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
    const none = (L, r) => L.rivers.lowAt[r] < 0, alike = (a, b) => { const r = a / (M + 1) | 0, q = b / (M + 1) | 0; if (none(this, r) && none(old, q)) return true; for (let i = 0; i <= DIP; i++) { const x = none(this, r) ? 1e6 : this.low(r, a % (M + 1) + i / DIP), y = none(old, q) ? 1e6 : old.low(q, b % (M + 1) + i / DIP); if (Math.abs(x - y) > .02) return false; } return true; };
    const same = (r, q) => { if (r.length !== q.length) return false; for (let i = 0; i < r.length; i++) { const a = r[i] * STRIDE, b = q[i] * STRIDE; for (let e = 0; e < STRIDE; e++) if (Math.abs(R.data[a + e] - Q.data[b + e]) > LITTLE[e]) return false; const g = r[i] / (M + 1) | 0, h = q[i] / (M + 1) | 0; if (Math.abs(R.amp[r[i]] - Q.amp[q[i]]) > .05 || Math.abs(R.room[r[i]] - Q.room[q[i]]) > .003 || Math.abs(R.waves[g] - Q.waves[h]) > 1e-9 || R.cellOf[g] !== Q.cellOf[h] || Math.abs(R.meets[g] - Q.meets[h]) > 1e-4 || !alike(r[i], q[i]) || Math.abs(R.brink[g * 2] - Q.brink[h * 2]) > 1e-4 || Math.abs(R.brink[g * 2 + 1] - Q.brink[h * 2 + 1]) > 1e-4 || Math.abs(R.fall[r[i] * 2] - Q.fall[q[i] * 2]) > .02 || Math.abs(R.fall[r[i] * 2 + 1] - Q.fall[q[i] * 2 + 1]) > .02) return false; } return true; };
    const near = (L, i, a, G, j, b, k) => { const x = L.list.subarray(L.start[i], L.start[i + 1]), y = G.list.subarray(G.start[j], G.start[j + 1]); if (x.length !== y.length) return false; for (let e = 0; e < x.length; e++) for (let d = 0; d < k; d++) if (Math.abs(a[x[e] + d] - b[y[e] + d]) > (d < 3 ? 1e-9 : .004)) return false; return true; };
    for (let p = 0; p < out.length; p++) { const f = Math.floor(p / (N * N)), j = Math.floor(p / N) % N, i = p % N, c = (f * grid.n + Math.floor(j / PATCH)) * grid.n + Math.floor(i / PATCH); if (wide[c] || !sameSlopes(A, B, f, i, j, PATCH) || !same(R.list.subarray(R.start[p], R.start[p + 1]), Q.list.subarray(Q.start[p], Q.start[p + 1])) || !near(R.near, p, R.spot, Q.near, p, Q.spot, 3) || R.near.start[p] < R.near.start[p + 1] && Math.abs(R.padUp[R.near.list[R.near.start[p]] / 3] - Q.padUp[Q.near.list[Q.near.start[p]] / 3]) > .02 || !near(R.lakeNear, p, R.lakes, Q.lakeNear, p, Q.lakes, 5) || !near(R.firthNear, p, R.firths, Q.firthNear, p, Q.firths, FIRTH)) out[p] = 1; }
    return out;
  }
}
const LITTLE = [1e-9, 1e-9, 1e-9, 4, .02, .01, .5, .002, .01, .02];             // of R.data: x y z, reach, level, half, floor, steep, solid, open: what nobody sees
const SIDE = new Float64Array(75), Q8 = new Float64Array(8), P2 = new Float64Array(8), L4 = new Float64Array(4);
export { M, METRE, halfWidth, hash };
