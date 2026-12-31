// Woods and fields. A recording says how much of a cell is wooded. Here is which part of it: groves are where a certain
// noise is low, more of it the more forest there is; a single tree stands on a fixed net of places, if chance is below
// the cover there. Seen from afar the finer part of the noise can not be made out: what is left of it is averaged by the
// same formula, so the colour of a distant wood is the mean of the trees one finds in it.
import * as exact from '../exact.js';
import { dirs } from '../grid.js';
import { noise, hash, clamp, smooth } from './noise.js';

const K = 300000, OCT = [[3100, .62], [1130, .56], [410, .44], [130, .30]], SPREAD = 3.8;     // [metres, weight]; SPREAD makes the whole vary by about 1
export const TREES = 32768;                                    // places for trees along a cube face, about 14 m apart
/** The noise of the groves, about -2..2 around 0, without what is finer than `scale` metres. */
export function grove(x, y, z, scale = 0) { let s = 0; for (let i = 0; i < 4; i++) { const l = OCT[i][0], g = scale > 0 ? smooth(1, 3, l / scale) : 1; if (g <= 0) break; s += g * OCT[i][1] * noise(x * K / l + 31 * i, y * K / l + 7, z * K / l - 13 * i); } return s * SPREAD; }
/** How soft the edge of a grove is when only things of `scale` metres are seen: pass it to `cover`. */
export function soft(scale = 0) { let s = .15; if (scale > 0) for (const [l, a] of OCT) { const g = 1 - smooth(1, 3, l / scale); s += g * a * a; } return Math.sqrt(s); }
/** Share of the ground under trees where the recording says `forest` (0..1) and the groves' noise is n. */
export function cover(forest, n, softness) { if (forest <= 0) return 0; const s = 2 * exact.sin(exact.asin(clamp(forest, .001, .999) * 2 - 1) / 3), d = (2 * s / Math.sqrt(1 - s * s) - n) / softness, q = d / Math.sqrt(4 + d * d); return .5 + q * (.75 - .25 * q * q); }
/** The same for shaders: grove noise from a tile's blue channel is n = (b * 255. - 128.) / 42. */
export const COVER_GLSL = `float woodCover(float forest, float n, float soft_) { if (forest <= 0.) return 0.; float s = 2. * sin(asin(clamp(forest, .001, .999) * 2. - 1.) / 3.), d = (2. * s / sqrt(1. - s * s) - n) / soft_, q = d / sqrt(4. + d * d); return .5 + q * (.75 - .25 * q * q); }`;

/** From how much recorded forest on there is a tree at a place where the groves' noise is n and chance is c (0..1): `cover` read backwards. */
function least(n, c, softness) { const q = 2 * exact.sin(exact.asin(clamp(c, 1e-6, 1 - 1e-6) * 2 - 1) / 3), t = n + 2 * q / Math.sqrt(1 - q * q) * softness, s = t / Math.sqrt(4 + t * t); return .5 + s * (.75 - .25 * s * s); }

const v = new Float64Array(3);
/** Every place in the square (i, j) of 2^level x 2^level on a cube face where a tree can stand; level 8 to 13, 9 is some 900 m wide.
 *  They stand on dry ground; keep them off roads, houses and fields yourself. The same trees whatever else is asked, and for all
 *  time: a tree is there when the forest at its place (grid.sample of the recorded share, 0..1) is above its `least`.
 *  -> {n, dir: x y z.., up: m, least, size: 0..1 for its height and turn, id}. In the order in which to leave them out: the
 *  first tenth of the list is the same wood with a tenth of its trees. young: with `young`, {n, dir, up, least, size} of the two younger
 *  trees beside each place k, at k * 2 and k * 2 + 1 (least 9: none, too near the water), or a closed wood would be a park. */
export function trees(land, face, level, i, j, young = false) {
  const N = TREES, side = N >> level, near = soft(0), out = []; let W = land.waterNear;
  for (let y = j * side; y < (j + 1) * side; y++) for (let x = i * side; x < (i + 1) * side; x++) {
    dirs(face, -1 + (x + .5 + (hash(x, y, face * 4 + 1) - .5) * .8) * 2 / N, -1 + (y + .5 + (hash(x, y, face * 4 + 2) - .5) * .8) * 2 / N, v); const X = v[0], Y = v[1], Z = v[2], from = least(grove(X, Y, Z), hash(x, y, face * 4 + 3), near); if (from > .985) continue;
    W = land.water(X, Y, Z, W); if (W.kind || W.bank < 2.5) continue; out.push([hash(x, y, face * 4 + 5), X, Y, Z, W.height, from, hash(x, y, face * 4 + 4), (face * N + y) * N + x]);
  }
  out.sort((a, b) => a[0] - b[0] || a[7] - b[7]); const n = out.length, t = { face, level, i, j, n, dir: new Float64Array(n * 3), up: new Float32Array(n), least: new Float32Array(n), size: new Float32Array(n), id: new Float64Array(n) };
  out.forEach((o, k) => { t.dir[k * 3] = o[1]; t.dir[k * 3 + 1] = o[2]; t.dir[k * 3 + 2] = o[3]; t.up[k] = o[4]; t.least[k] = o[5]; t.size[k] = o[6]; t.id[k] = o[7]; }); if (young) t.young = younger(land, t); return t;
}
function younger(land, t) {
  const n = t.n * 2, m = { n, dir: new Float64Array(n * 3), up: new Float32Array(n), least: new Float32Array(n).fill(9), size: new Float32Array(n) }; let W = land.waterNear;
  for (let k = 0; k < t.n; k++) {
    const x = t.dir[k * 3], y = t.dir[k * 3 + 1], z = t.dir[k * 3 + 2], id = t.id[k], i = id % 32768, j = Math.floor(id / 32768) | 0, turn = hash(i, j, 51) * 6.2832, l = Math.sqrt(x * x + y * y) || 1e-9;
    for (let q = 0; q < 2; q++) {
      const o = k * 2 + q, a = turn + q * (2.2 + 1.6 * hash(i, j, 52)), r = (5 + 2.6 * hash(i, j, 53 + q)) / K, e = exact.cos(a) * r, g = exact.sin(a) * r; let X = x - y / l * e - z * x / l * g, Y = y + x / l * e - z * y / l * g, Z = z + l * g; const f = 1 / Math.sqrt(X * X + Y * Y + Z * Z); X *= f; Y *= f; Z *= f;
      W = land.water(X, Y, Z, W); if (W.kind || W.bank < 7) continue; m.dir[o * 3] = X; m.dir[o * 3 + 1] = Y; m.dir[o * 3 + 2] = Z; m.up[o] = W.height; m.size[o] = .02 + .5 * hash(i, j, 55 + q) * (.4 + .6 * t.size[k]); m.least[o] = Math.min(.99, t.least[k] + .01 + .05 * hash(i, j, 57 + q));
    }
  }
  return m;
}

/** The fields of a town, nearest first: {dir, along (unit vector of the furrows), length, width, up, id}, in blocks that lie by
 *  the river. All dry, on gentle ground, apart from each other, at least `from` metres out, and off every way in `ways`. Use as many as are tilled. */
export function fields(land, seat, { from = 190, to = 1150, ways = [], most = 260 } = {}) {
  if (!seat || seat.drowned) return []; const [x, y, z] = seat.dir, w = land.water(x, y, z); let a = w.reach >= 0 && w.bank < 300 ? [...w.dir] : [-y, x, 0]; if (Math.abs(z) > .999 && w.reach < 0) a = [1, 0, 0]; { const d = a[0] * x + a[1] * y + a[2] * z; a = a.map((e, i) => e - d * [x, y, z][i]); const l = Math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2); a = a.map(e => e / l); }
  const b = [y * a[2] - z * a[1], z * a[0] - x * a[2], x * a[1] - y * a[0]], at = (u, v) => { const p = [x + (a[0] * u + b[0] * v) / K, y + (a[1] * u + b[1] * v) / K, z + (a[2] * u + b[2] * v) / K], l = 1 / Math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2); return p.map(e => e * l); };
  const road = []; for (const w of ways) for (let i = 0; i < w.n; i++) { const dx = w.dir[i * 3] - x, dy = w.dir[i * 3 + 1] - y, dz = w.dir[i * 3 + 2] - z; if (dx * dx + dy * dy + dz * dz < ((to + 200) / K) ** 2) road.push((dx * a[0] + dy * a[1] + dz * a[2]) * K, (dx * b[0] + dy * b[1] + dz * b[2]) * K); }
  const blocks = [], BU = 122, BV = 176, seed = Math.round((x + y * 7 + z * 13) * 1e6), R = Math.ceil(to / BU); for (let j = -R; j <= R; j++) for (let i = -R; i <= R; i++) { const u = (i + (j & 1) * .5 + (hash(i, j, seed) - .5) * .06) * BU, v = (j + (hash(i, j, seed + 1) - .5) * .04) * BV, d = Math.sqrt(u * u + v * v) + 90 * hash(i, j, seed + 2); if (d < to && d > from) blocks.push([d, u, v, i, j]); }
  blocks.sort((p, q) => p[0] - q[0]); const out = [];
  for (const [, u, v, i, j] of blocks) {
    if (out.length >= most) break; const L = 92 + 22 * hash(i, j, seed + 3), wid = 30;
    for (let k = 0; k < 5; k++) {
      const V = v + (k - 2) * 32, tests = [[0, 0], [-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5], [0, .5], [0, -.5]]; let lo = 1e9, hi = -1e9, ok = Math.sqrt(u * u + V * V) - 55 > from * .8, up = 0;
      for (const [e, g] of tests) { if (!ok) break; const p = at(u + e * L, V + g * wid), w = land.water(p[0], p[1], p[2]); if (w.kind || w.bank < 5) { ok = false; break; } if (!e && !g) up = w.height; lo = Math.min(lo, w.height); hi = Math.max(hi, w.height); }
      if (!ok || hi - lo > 11) continue; for (let e = 0; e < road.length && ok; e += 2) if (Math.abs(road[e] - u) < L / 2 + 14 && Math.abs(road[e + 1] - V) < wid / 2 + 14) ok = false; if (!ok) continue;
      out.push({ dir: Float64Array.from(at(u, V)), along: Float64Array.from(a), length: L, width: wid, up, id: ((i + 40) * 100 + j + 40) * 8 + k }); if (out.length >= most) break;
    }
  }
  return out;
}
