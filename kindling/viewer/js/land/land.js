// One land. How high the ground is, where the water is and where towns stand, from orbit down to a metre: every layer
// asks here and none works it out for itself. See "The land module" in docs/CONTRACTS.md for how to use it.
import { Grid, dirs, faceCoords, RADIUS_KM } from '../grid.js';
import { buildShape, lie, hills, grain } from './shape.js';
import { buildRivers, around, shoreOf, M, PER, PATCH, METRE, depthOf, bankOf, halfWidth } from './rivers.js';
import { grove } from './wood.js';
import { noise, clamp, smooth, hash } from './noise.js';

const R_M = RADIUS_KM * 1000, NEAR2 = (430 * METRE) ** 2, KEEP = 3000;
export const SPOT_FLAT = 450;                         // metres around a town's place that are kept level
const SPOT_FAR = SPOT_FLAT * 1.9 * METRE, lie4 = new Float64Array(4), v3 = new Float64Array(3), P = new Float64Array(12), FC = { r: -1, j: 0, u: 0, d: 0, half: 0, level: 0, tx: 0, ty: 0, tz: 0 };
/** What `water` answers. kind: '' dry | 'sea' | 'lake' | 'river'. bank: metres to the water's edge, negative in the water. */
export const newWater = () => ({ kind: '', bank: 1e9, half: 0, level: 0, reach: -1, u: 0, dir: new Float64Array(3), height: 0 });

export class Land {
  /** land: {height, z?, down?, key} as data.land(i) gives it. */
  constructor(grid, land, built = null) {
    this.grid = grid; this.key = land.key; const S = this.shape = built?.shape || buildShape(grid, land.z || land.height); this.rivers = built?.rivers || buildRivers(grid, S, land.z || land.height, land.down);
    this.fine = new Map(); this.waterNear = newWater();
    if (!built) { const R = this.rivers; for (let i = 0; i < R.spot.length; i += 3) if (R.spotOn[i] >= 0) this.place(i); const near = () => R.near = around(grid, R.centre, R.spot, 3, () => SPOT_FAR); near(); R.lakeNear = around(grid, R.centre, R.lakes, 5, i => R.lakes[i + 3] * 2.6); this.mouths(); for (let t = 0; t < 4 && this.dry(); t++) near(); delete R.centre; }
  }
  /** Any place for a town that came out in some other water goes to the other bank, or up or down the river; or, where nothing helps, to the middle of its cell. How many had to. */
  dry() {
    const R = this.rivers, S = R.spot, on = R.spotOn, X = this.grid.xyz; let n = 0; const bad = i => { const w = this.water(S[i], S[i + 1], S[i + 2]); return w.kind !== '' || w.bank < 15; };
    next: for (let i = 0; i < S.length; i += 3) {
      if (!R.risk[i / 3] || !S[i] && !S[i + 1] && !S[i + 2] || !bad(i)) continue; n++;          // risk: other water may be near
      if (on[i] >= 0) { const u = on[i + 1], side = on[i + 2]; for (let t = 1; t < 24; t++) { on[i + 1] = clamp(u + (t >> 1) * (t & 2 ? .3 : -.3), .5, M - .5); on[i + 2] = t & 1 ? -side : side; this.place(i); if (!bad(i)) continue next; } on[i] = on[i + 1] = on[i + 2] = -1; }
      const c = Math.floor(i / 9) * 3; for (let t = 0; t < 60; t++) { const s = 100 * t * METRE, x = X[c] + (hash(i, t, 1) - .5) * s, y = X[c + 1] + (hash(i, t, 2) - .5) * s, z = X[c + 2] + (hash(i, t, 3) - .5) * s, l = 1 / Math.sqrt(x * x + y * y + z * z); S[i] = x * l; S[i + 1] = y * l; S[i + 2] = z * l; if (!bad(i) && ![0, 3, 6].some(o => { const j = c * 3 + o; return j !== i && (S[i] - S[j]) ** 2 + (S[i + 1] - S[j + 1]) ** 2 + (S[i + 2] - S[j + 2]) ** 2 < ((t < 40 ? 600 : 150) * METRE) ** 2; })) continue next; }
      S[i] = X[c]; S[i + 1] = X[c + 1]; S[i + 2] = X[c + 2];
    }
    return n;
  }
  /** Where the sea begins, for every last reach: up to there its line is drawn. */
  mouths() { const R = this.rivers, e = {}; for (let r = 0; r < R.n; r++) if (R.end[r] === 2) for (let k = R.mouth[r]; k <= M; k++) { this.along(r, k, Q8); this.look(Q8[0], Q8[1], Q8[2], 0, null, e); if (e.coast < 0 || k === M) { R.mouth[r] = k; break; } } this.fine.clear(); }
  /** Everything worked out, to hand to another thread; Land.from(grid, pack) is quick. */
  pack() { return { key: this.key, shape: this.shape, rivers: this.rivers }; }
  static from(grid, p) { return new Land(grid, p, p); }

  // ---- rivers -----------------------------------------------------------------------------------------------------
  /** The river's middle at u = 0..M along reach r, bends and all. out: x y z, tangent x y z (unit), level m, half width m */
  along(r, u, out = new Float64Array(8)) {
    const R = this.rivers, { pts } = R, k = u >= M ? M - 1 : Math.floor(u), t = u - k, o = (r * PER + k + 1) * 3, t2 = t * t, t3 = t2 * t; let x = 0, y = 0, z = 0;
    const a = -.5 * t3 + t2 - .5 * t, b = 1.5 * t3 - 2.5 * t2 + 1, c = -1.5 * t3 + 2 * t2 + .5 * t, d = .5 * t3 - .5 * t2, da = -1.5 * t2 + 2 * t - .5, db = 4.5 * t2 - 5 * t, dc = -4.5 * t2 + 4 * t + .5, dd = 1.5 * t2 - t;
    x = pts[o - 3] * a + pts[o] * b + pts[o + 3] * c + pts[o + 6] * d; y = pts[o - 2] * a + pts[o + 1] * b + pts[o + 4] * c + pts[o + 7] * d; z = pts[o - 1] * a + pts[o + 2] * b + pts[o + 5] * c + pts[o + 8] * d;
    let tx = pts[o - 3] * da + pts[o] * db + pts[o + 3] * dc + pts[o + 6] * dd, ty = pts[o - 2] * da + pts[o + 1] * db + pts[o + 4] * dc + pts[o + 7] * dd, tz = pts[o - 1] * da + pts[o + 2] * db + pts[o + 5] * dc + pts[o + 8] * dd, l = 1 / Math.sqrt(tx * tx + ty * ty + tz * tz); tx *= l; ty *= l; tz *= l;
    const id = R.cellOf[r], j = r * (M + 1) + k, A0 = R.amp[j] + (R.amp[j + 1] - R.amp[j]) * t, w = this.phase(r, u), len = R.len[r], s = u / M, wave = len / R.waves[r], ends = smooth(0, 1.1, s * R.waves[r]) * smooth(0, 1.1, (1 - s) * R.waves[r]);
    const A = A0 * ends * (.72 + .5 * noise(s * R.waves[r] * .37 + id * 3.1, id * .77, 5.5)) * METRE, sn = Math.sin(w), side = A * sn, slip = -A * Math.min(1, A * R_M / wave * 4) * .42 * Math.sin(2 * w);
    x += (y * tz - z * ty) * side + tx * slip; const y0 = y, z0 = z; y += (z * tx - (x - (y0 * tz - z0 * ty) * side - tx * slip) * tz) * side + ty * slip; z += ((x - (y0 * tz - z0 * ty) * side - tx * slip) * ty - y0 * tx) * side + tz * slip;
    // a side stream turns into the line of the river it joins over its last few widths
    if (R.end[r] === 1) { const rest = (1 - s) * len, b2 = R.half[R.next[r] * (M + 1) + R.join[r]], L = 30 + b2 * 5; if (rest < L) { const q = 1 - rest / L, k2 = q * q * (3 - 2 * q); this.back(R.next[r], R.join[r], rest, P); const x1 = P[0], y1 = P[1], z1 = P[2]; x += (x1 - x) * k2; y += (y1 - y) * k2; z += (z1 - z) * k2; } }
    l = 1 / Math.sqrt(x * x + y * y + z * z); out[0] = x * l; out[1] = y * l; out[2] = z * l; out[3] = tx; out[4] = ty; out[5] = tz; out[6] = R.level[j] + (R.level[j + 1] - R.level[j]) * t; out[7] = R.half[j] + (R.half[j + 1] - R.half[j]) * t; return out;
  }
  phase(r, u) { const n = this.rivers.waves[r], id = this.rivers.cellOf[r], s = u / M; return 2 * Math.PI * (n * s + .8 * 4 * s * (1 - s) * noise(s * n * .21 + id * 1.7, 9.1, id * .31)); }
  /** The point `rest` metres before place k of reach z, up the main stem. */
  back(z, k, rest, out) { const R = this.rivers; let u = k - rest / R.len[z] * M; if (u < 0) { const m = R.main[z]; if (m < 0) u = 0; else { u = M + u * R.len[z] / R.len[m]; z = m; } } const keep = P2; this.along(z, Math.max(0, u), keep); out[0] = keep[0]; out[1] = keep[1]; out[2] = keep[2]; }
  /** Reach r as points: every 2^level-th of its finest line (level 0). -> {n, p: xyz.., s: [level m, half m]..} */
  line(r, level = 0) {
    const full = this.steps(r), step = Math.min(full, 1 << level), n = M * full / step, p = new Float64Array((n + 1) * 3), s = new Float64Array((n + 1) * 2);
    for (let i = 0; i <= n; i++) { this.along(r, Math.min(M, i * step / full), Q8); p[i * 3] = Q8[0]; p[i * 3 + 1] = Q8[1]; p[i * 3 + 2] = Q8[2]; s[i * 2] = Q8[6]; s[i * 2 + 1] = Q8[7]; } return { n: n + 1, p, s };
  }
  /** Finest points between two points of the course; a power of two. */
  steps(r) { const R = this.rivers, w = R.len[r] / R.waves[r], want = R.len[r] / M / Math.max(3.5, w / 22); return clamp(1 << Math.ceil(Math.log2(want)), 8, 256); }
  /** The finest line between course points k and k+1: x y z level half per point. Kept while it is in use. */
  piece(j) {
    let q = this.fine.get(j); if (q) return q; const r = Math.floor(j / (M + 1)), k = j - r * (M + 1), n = this.steps(r); q = new Float64Array((n + 1) * 5); for (let i = 0; i <= n; i++) { this.along(r, k + i / n, Q8); q[i * 5] = Q8[0]; q[i * 5 + 1] = Q8[1]; q[i * 5 + 2] = Q8[2]; q[i * 5 + 3] = Q8[6]; q[i * 5 + 4] = Q8[7]; }
    if (this.fine.size > KEEP) { let n = KEEP / 4; for (const k of this.fine.keys()) { this.fine.delete(k); if (!--n) break; } } this.fine.set(j, q); return q;
  }

  // ---- places for towns ------------------------------------------------------------------------------------------------
  place(i) {
    const R = this.rivers, sp = R.spot, r = R.spotOn[i], u = R.spotOn[i + 1], side = R.spotOn[i + 2], q = this.along(r, u, Q8); const off = (q[7] + 1.5 + bankOf(q[7]) * 2.5 + 38) * METRE * side, nx = q[1] * q[5] - q[2] * q[4], ny = q[2] * q[3] - q[0] * q[5], nz = q[0] * q[4] - q[1] * q[3], x = q[0] + nx * off, y = q[1] + ny * off, z = q[2] + nz * off, l = 1 / Math.sqrt(x * x + y * y + z * z); sp[i] = x * l; sp[i + 1] = y * l; sp[i + 2] = z * l;
  }
  /** Where the nth town of a cell stands (n = 0, 1, 2): {dir, reach, u, side} ; reach -1: no river there. */
  spot(cell, n = 0) { return this.seat(cell * 3 + Math.min(2, n)); }
  /** The same by its number, as `seats` gives it. up: metres, the ground there. */
  seat(number) { const i = number * 3, R = this.rivers; return { dir: R.spot.subarray(i, i + 3), reach: R.spotOn[i], u: R.spotOn[i + 1], side: R.spotOn[i + 2], up: this.height(R.spot[i], R.spot[i + 1], R.spot[i + 2]) }; }

  // ---- the ground ------------------------------------------------------------------------------------------------------
  /** Height of the ground in metres above the sea (the bed, where there is water). scale: metres between the points you
   *  ask for; detail finer than that is left out, gradually. 0 = what one stands on. */
  height(x, y, z, scale = 0) { return this.look(x, y, z, scale, null); }
  /** Which water is here or nearest (rivers: within some hundred metres). Fills and returns `out`. */
  water(x, y, z, out = this.waterNear) { this.look(x, y, z, 0, out); return out; }

  look(x, y, z, scale, wat, extra = null) {
    const { grid, shape: S, rivers: R } = this, n = grid.n, fc = faceCoords(x, y, z), f = fc.f, fa = (fc.a + 1) * n / 2, fb = (fc.b + 1) * n / 2, ci = clamp(Math.floor(fa), 0, n - 1), cj = clamp(Math.floor(fb), 0, n - 1), N = n * PATCH, patch = f * N * N + clamp(Math.floor(fb * PATCH), 0, N - 1) * N + clamp(Math.floor(fa * PATCH), 0, N - 1);
    lie(S, f * n * n + cj * n + ci, x, y, z, scale, lie4); let L = lie4[0]; const rough = lie4[3];
    // the valley: how much of it this place is, and how high its floor
    const { pts, half, amp, data: D } = R, s0 = R.start[patch], s1 = R.start[patch + 1], M1 = M + 1; let G = 0, Gs = 0, wt = 0, wl = 0, wb = 0;
    for (let i = s0; i < s1; i++) {
      const o = R.list[i] * 8, dx = D[o] - x, dy = D[o + 1] - y, dz = D[o + 2] - z, d2 = dx * dx + dy * dy + dz * dz, q = 1 - d2 * D[o + 3]; if (q <= 0) continue;
      const g = q * q * q * D[o + 4], e = g / ((d2 + NEAR2) * (d2 + NEAR2)); G += g; Gs += g * D[o + 7]; wt += e; wl += e * D[o + 5]; wb += e * D[o + 6];
    }
    // level ground where a town may stand
    let town = 0; for (let N = R.near, i = N.start[patch], e = N.start[patch + 1], sp = R.spot; i < e; i++) { const j = N.list[i], dx = sp[j] - x, dy = sp[j + 1] - y, dz = sp[j + 2] - z, q = 1 - (dx * dx + dy * dy + dz * dz) / (SPOT_FAR * SPOT_FAR); if (q > 0) town += q * q; }
    let flat = 0, W = 0, B = 0; if (wt > 0) {
      W = wl / wt; B = wb / wt; let q = Gs / .5; if (L < .5) { q = q >= 1 ? 1 : q * q * (3 - 2 * q); L += (.5 - L) * q; }
      q = G / .914; const k = 1 / S.cell; if (q > .02) q *= 1 + .5 * noise(x * k * 8.7, y * k * 8.7 + 3, z * k * 8.7) + (scale < 200 ? .25 * noise(x * k * 23, y * k * 23, z * k * 23 + 5) : 0);
      flat = smooth(0, .60 + .28 * smooth(20, 260, rough), q); flat += (1 - flat) * smooth(.10, .75, town * (1 + (scale < 200 ? .35 * noise(x * k * 14, y * k * 14, z * k * 14 + 9) : 0)));
    }
    if (town > 1) town = 1; town = smooth(0, .8, town);
    let h;
    if (L > 0) {
      const ramp = L / (L + .22) * 1.22, shore = smooth(.02, .20, L), am = (rough * .34 + 7 + lie4[1] * .03) * smooth(0, .4, L), still = Math.max(flat, town), floor = 14 * L;
      let up = (lie4[1] + 2.5) * ramp; if (still < 1) up += hills(S, scale, am) * am * (1 - town); const e = up - floor; h = floor + (e + Math.sqrt(e * e + 16 * L)) * .5;
      const keep = flat * shore; if (keep > 0) h += (W + bankOf(B) + .6 - h) * keep;
      if (scale < 90) h += grain(S, x, y, z, scale) * smooth(0, .1, L) * (1 - .75 * still) * .8;
    } else { h = -(lie4[2] + 3) * -L / (-L + .22) * 1.22; }
    if (extra) { extra.coast = L; extra.valley = flat; extra.town = town; extra.rough = rough; }
    // ---- lakes
    let kind = L > 0 ? '' : 'sea', lakeBank = 1e9, lakeLevel = 0;
    for (let N = R.lakeNear, a = N.start[patch], b = N.start[patch + 1]; a < b; a++) {
      const i = N.list[a]; if (L <= 0) break; const r = R.lakes[i + 3], e = shoreOf(R.lakes, i, x, y, z, scale); if (e > 1.6) continue; const lv = R.lakes[i + 4], rim = lv + (e > 0 ? Math.min(6, e * 60) : 0), t = smooth(1.15, .25, e); h = Math.max(h, 0) * (1 - t) + rim * t; if (e < 0) { h = lv - 14 * Math.min(1, -e * 3); if (kind !== 'sea') kind = 'lake'; } lakeBank = Math.min(lakeBank, e * r * R_M); lakeLevel = lv;
    }
    // ---- the bed itself
    FC.r = -1; FC.d = 1e9; let best = 1e9;
    if (s1 > s0 && scale < 30) {
      let nt = 0, nl = 0, nn = 0, cut = 1e9, dry = 1;
      for (let i = s0; i < s1; i++) {
        const j = R.list[i], r = j / M1 | 0, k = j - r * M1; if (k === M) continue; const b0 = half[j], b1 = half[j + 1], bm = b0 > b1 ? b0 : b1, o = (r * PER + k + 1) * 3, reach = (Math.max(amp[j], amp[j + 1]) * 1.55 + bm * 7 + 45) * METRE;
        // near enough to this stretch of its course?
        const ax = pts[o] - x, ay = pts[o + 1] - y, az = pts[o + 2] - z, bx = pts[o + 3] - pts[o], by = pts[o + 4] - pts[o + 1], bz = pts[o + 5] - pts[o + 2], l2 = bx * bx + by * by + bz * bz; let t = -(ax * bx + ay * by + az * bz) / l2; t = t < 0 ? 0 : t > 1 ? 1 : t; { const cx = ax + bx * t, cy = ay + by * t, cz = az + bz * t, g = reach + Math.sqrt(l2) * .10; if (cx * cx + cy * cy + cz * cz > g * g) continue; }
        const q = this.piece(j), n = q.length / 5 - 1; let bd = 1e9, bi = 0, bt = 0;
        for (let i = 0, o = 0; i < n; i++, o += 5) { const ax = q[o] - x, ay = q[o + 1] - y, az = q[o + 2] - z, bx = q[o + 5] - q[o], by = q[o + 6] - q[o + 1], bz = q[o + 7] - q[o + 2]; let t = -(ax * bx + ay * by + az * bz) / (bx * bx + by * by + bz * bz); t = t < 0 ? 0 : t > 1 ? 1 : t; const cx = ax + bx * t, cy = ay + by * t, cz = az + bz * t, d = cx * cx + cy * cy + cz * cz; if (d < bd) { bd = d; bi = i; bt = t; } }
        const d = Math.sqrt(bd) * R_M, oq = bi * 5, hw = q[oq + 4] + (q[oq + 9] - q[oq + 4]) * bt, lv = q[oq + 3] + (q[oq + 8] - q[oq + 3]) * bt, bank = bankOf(hw), slope = bank * 2.5, edge = d - hw;
        if (edge < best) { best = edge; FC.r = r; FC.j = j; FC.u = k + (bi + bt) / n; FC.d = d; FC.half = hw; FC.level = lv; const l = 1 / (Math.sqrt((q[oq + 5] - q[oq]) ** 2 + (q[oq + 6] - q[oq + 1]) ** 2 + (q[oq + 7] - q[oq + 2]) ** 2) || 1); FC.tx = (q[oq + 5] - q[oq]) * l; FC.ty = (q[oq + 6] - q[oq + 1]) * l; FC.tz = (q[oq + 7] - q[oq + 2]) * l; }
        const show = scale > 0 ? smooth(1.3, .3, scale / hw) : 1; if (show <= 0) continue;
        const near = smooth(hw * 5 + 32, slope + 1, edge); if (near > 0) { const a = near / (1.0001 - near); nt += a; nl += a * (lv + bank); nn = Math.max(nn, near * show); }
        if (edge < slope) { const p = edge < 0 ? lv - depthOf(hw) * (1 - (d / hw) ** 2) * (L > 0 ? 1 : smooth(-.12, 0, L)) : lv + bank * smooth(0, slope, edge); cut = Math.min(cut, p); dry = Math.min(dry, 1 - show); }
      }
      if (kind !== 'lake') { if (nt > 0 && L > 0) h += (nl / nt - h) * nn * smooth(.0, .12, L); if (cut < h && (L > 0 || cut < 0)) h += (cut - h) * (1 - dry); }
    }
    if (wat) {
      wat.height = h; wat.reach = -1; wat.u = 0; wat.half = 0; wat.dir[0] = wat.dir[1] = wat.dir[2] = 0; wat.level = 0; wat.coast = L;
      if (kind === 'sea') { wat.kind = kind; wat.bank = Math.min(-.01, L * S.cellM * .5); } else if (kind === 'lake') { wat.kind = kind; wat.bank = lakeBank; wat.level = lakeLevel; }
      else { wat.kind = best < 0 ? 'river' : ''; const shore = L * S.cellM * .5; if (best < 1e8 && best <= shore) { wat.bank = best; wat.reach = FC.r; wat.u = FC.u; wat.half = FC.half; wat.level = FC.level; wat.dir[0] = FC.tx; wat.dir[1] = FC.ty; wat.dir[2] = FC.tz; } else { wat.bank = shore; if (lakeBank < shore) { wat.bank = lakeBank; wat.level = lakeLevel; } } }
    }
    return h;
  }

  // ---- for the picture ---------------------------------------------------------------------------------------------------
  /** A square of ground for drawing: (n+1) x (n+1) corners of the square (i, j) of 2^level x 2^level on a cube face, and one
   *  row more all round, so m = n + 3 to a side; corner (u, v) is at (v + 1) * m + u + 1. Squares of one level meet exactly.
   *  h: metres, Float32. rgba: r shore (128 = the line, 255 = half a cell inland), g water of rivers and lakes (0..255 of this
   *  point's surroundings), b groves (see wood.js), a valley floor (0 hills .. 255 meadow by the water). */
  tile(face, level, i, j, n = 64) {
    const m = n + 3, h = new Float32Array(m * m), rgba = new Uint8Array(m * m * 4), step = 2 / (2 ** level * n), a0 = -1 + i * 2 / 2 ** level, b0 = -1 + j * 2 / 2 ** level, scale = step * this.shape.cellM * this.grid.n / 2, wat = newWater(), e = {}; let lo = 1e9, hi = -1e9;
    for (let v = -1, o = 0; v <= n + 1; v++) for (let u = -1; u <= n + 1; u++, o++) {
      dirs(face, a0 + u * step, b0 + v * step, v3); const x = v3[0], y = v3[1], z = v3[2], q = h[o] = this.look(x, y, z, scale, wat, e); if (q < lo) lo = q; if (q > hi) hi = q;
      rgba[o * 4] = clamp(Math.round(128 + e.coast * 254), 0, 255); rgba[o * 4 + 1] = wat.kind === 'sea' || wat.bank > scale && wat.kind === '' ? 0 : Math.round(255 * clamp(.5 - wat.bank / scale, 0, 1)); rgba[o * 4 + 2] = clamp(Math.round(128 + grove(x, y, z, scale) * 42), 0, 255); rgba[o * 4 + 3] = Math.round(255 * e.valley);
    }
    return { face, level, i, j, n, m, h, rgba, scale, lo, hi };
  }
  /** Rivers as one long list for drawing ribbons, those at least `half` metres wide to each side, at every 2^level-th point.
   *  dir: x y z per point (Float64), data: level m, half width m, metres to go to the reach's end, reach; start: where each reach begins. */
  ribbons(level = 5, half = 0) {
    const R = this.rivers, D = [], A = [], start = [], ids = [];
    for (let r = 0; r < R.n; r++) { if (R.half[r * (M + 1) + M] < half) continue; const l = this.line(r, level), per = M / (l.n - 1); start.push(A.length / 4); ids.push(r); for (let i = 0; i < l.n; i++) { if (R.end[r] >= 2 && (i - 1) * per >= R.mouth[r]) break; D.push(l.p[i * 3], l.p[i * 3 + 1], l.p[i * 3 + 2]); A.push(l.s[i * 2], l.s[i * 2 + 1], R.len[r] * (1 - i / (l.n - 1)), r); } }
    start.push(A.length / 4); return { dir: Float64Array.from(D), data: Float32Array.from(A), start: Int32Array.from(start), reach: Int32Array.from(ids) };
  }
  /** What this land changed against an earlier one: 1 for every small square (PATCH x PATCH to a cell) that looks different now. */
  changed(old) {
    const { grid } = this, N = grid.n * PATCH, out = new Uint8Array(6 * N * N), A = this.shape, B = old.shape, R = this.rivers, Q = old.rivers, C = grid.C, cell = new Uint8Array(C), off = (a, b, e) => Math.abs(a - b) > e;
    for (let c = 0; c < C; c++) if (off(A.coast[c], B.coast[c], 2e-4) || off(A.up[c], B.up[c], .02) || off(A.deep[c], B.deep[c], .1) || off(A.rough[c], B.rough[c], .05)) cell[c] = 1;
    const wide = new Uint8Array(C); for (let c = 0; c < C; c++) for (let i = A.start[c]; i < A.start[c + 1]; i++) if (cell[A.list[i]]) { wide[c] = 1; break; }
    const same = (r, q) => { if (r.length !== q.length) return false; for (let i = 0; i < r.length; i++) { const a = r[i] * 8, b = q[i] * 8; for (let e = 0; e < 8; e++) { const x = R.data[a + e], y = Q.data[b + e]; if (Math.abs(x - y) > (e < 3 ? 1e-9 : e === 3 || e === 4 ? Math.abs(x) * 1e-6 : e === 5 ? .004 : .002)) return false; } if (Math.abs(R.amp[r[i]] - Q.amp[q[i]]) > .02) return false; } return true; };
    const near = (L, i, a, G, j, b, k) => { const x = L.list.subarray(L.start[i], L.start[i + 1]), y = G.list.subarray(G.start[j], G.start[j + 1]); if (x.length !== y.length) return false; for (let e = 0; e < x.length; e++) for (let d = 0; d < k; d++) if (Math.abs(a[x[e] + d] - b[y[e] + d]) > (d < 3 ? 1e-9 : .004)) return false; return true; };
    for (let p = 0; p < out.length; p++) { const f = Math.floor(p / (N * N)), j = Math.floor(p / N) % N, i = p % N, c = (f * grid.n + Math.floor(j / PATCH)) * grid.n + Math.floor(i / PATCH); if (wide[c] || !same(R.list.subarray(R.start[p], R.start[p + 1]), Q.list.subarray(Q.start[p], Q.start[p + 1])) || !near(R.near, p, R.spot, Q.near, p, Q.spot, 3) || !near(R.lakeNear, p, R.lakes, Q.lakeNear, p, Q.lakes, 5)) out[p] = 1; }
    return out;
  }
}
const Q8 = new Float64Array(8), P2 = new Float64Array(8);
export { M, METRE, halfWidth, hash };
