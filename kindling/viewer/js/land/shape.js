// The lie of the land before any water has worked on it: where the sea begins, how high the hills are, how rough.
//
// A recording says one height per cell, some ten kilometres wide. Here every cell is a soft round stamp; the stamps are
// weighed against each other at the place asked about, after that place has been pushed about by noise. So nothing in
// the result knows of squares or cube faces, and a cell's middle still has the height that was recorded.
import { faceCoords, dirs } from '../grid.js';
import { noise, push3, clamp, smooth } from './noise.js';

const REACH = 1.55;                           // how far a stamp reaches, in cells
const PUSH = [[.40, .25], [.93, .11], [2.1, .055], [4.9, .030]];         // [steps per cell, cells] : what frays the coasts
const w = new Float64Array(3);

/** out[0..2] = the place d, in cells, pushed about. scale: metres below which detail is left out.
 *  drawn: for a net of points that is drawn, detail stays until the points lie further apart than half its waves are long. The finest fraying, some 400 m of coast, came all at once between two nets where it can be seen: capes grew a head.
 *  What is built (rivers, relief) asks without it and must go on doing so: another shore at 900 m, and rivers would run elsewhere. */
function pushed(S, x, y, z, scale, out, drawn = false) {
  const k = 1 / S.cell; x *= k; y *= k; z *= k; w[0] = w[1] = w[2] = 0;
  for (let i = 0; i < 4; i++) { const f = PUSH[i][0], a = scale > 0 ? drawn ? smooth(1.3, 2.1, S.cellM / f / scale) : smooth(2, 4, S.cellM / f / scale) : 1; if (a <= 0) break; push3(x * f + 17.3 * i, y * f + 5.1, z * f - 8.7 * i, PUSH[i][1] * a * 1.5, w); }
  out[0] = x + w[0]; out[1] = y + w[1]; out[2] = z + w[2];
}

/** What depends on the net of cells alone: where each stamp lies, which touch a cell, their weights at its middle. Worked out once per net. */
const nets = new WeakMap();
function net(grid) {
  let G = nets.get(grid); if (G) return G;
  const { C, xyz, nbr } = grid, cell = Math.PI / 2 / grid.n, S = { cell, cellM: grid.cell_km * 1000 }, at = S.at = new Float64Array(C * 3);
  for (let c = 0; c < C; c++) { const o = c * 3; pushed(S, xyz[o], xyz[o + 1], xyz[o + 2], 0, w3); at[o] = w3[0]; at[o + 1] = w3[1]; at[o + 2] = w3[2]; }
  // the cells whose stamps can touch any place inside a cell
  const start = S.start = new Int32Array(C + 1), list = [], seen = new Int32Array(C).fill(-1), ring = [], spots = new Float64Array(48), n = grid.n;
  for (let c = 0; c < C; c++) {
    const f = Math.floor(c / (n * n)), J = Math.floor(c / n) % n, I = c % n; for (let q = 0; q < 16; q++) { dirs(f, -1 + (I + (q & 3) / 3) * 2 / n, -1 + (J + (q >> 2) / 3) * 2 / n, w4); pushed(S, w4[0], w4[1], w4[2], 0, w3); spots.set(w3, q * 3); }
    ring.length = 0; ring.push(c); seen[c] = c; let from = 0;
    for (let r = 0; r < 7; r++) { const to = ring.length; for (; from < to; from++) for (let q = 0; q < 4; q++) { const m = nbr[ring[from] * 4 + q]; if (seen[m] !== c) { seen[m] = c; ring.push(m); } } }
    for (const m of ring) { let d2 = 1e9; for (let q = 0; q < 48; q += 3) { const dx = at[m * 3] - spots[q], dy = at[m * 3 + 1] - spots[q + 1], dz = at[m * 3 + 2] - spots[q + 2], d = dx * dx + dy * dy + dz * dz; if (d < d2) d2 = d; } if (d2 < (REACH + .55) ** 2) list.push(m); }
    start[c + 1] = list.length;
  }
  S.list = Int32Array.from(list); const wl = [], ws = S.wStart = new Int32Array(C + 1), ww = [];
  for (let c = 0; c < C; c++) { const from = ww.length; let t = 0; for (let i = start[c]; i < start[c + 1]; i++) { const m = list[i] * 3, dx = at[m] - at[c * 3], dy = at[m + 1] - at[c * 3 + 1], dz = at[m + 2] - at[c * 3 + 2], q = 1 - (dx * dx + dy * dy + dz * dz) / (REACH * REACH); if (q > 0) { const e = q * q * q; t += e; wl.push(list[i]); ww.push(e); } } for (let i = from; i < ww.length; i++) ww[i] /= t; ws[c + 1] = ww.length; }
  S.wList = Int32Array.from(wl); S.w = Float64Array.from(ww); nets.set(grid, S); return S;
}

/** Everything about a land's shape that is worked out once. Plain typed arrays, so it can be sent from a worker. */
export function buildShape(grid, height) {
  const { C, nbr } = grid, G = net(grid), S = { cell: G.cell, cellM: G.cellM, at: G.at, start: G.start, list: G.list }, { w: W, wList, wStart } = G;
  // coast: + on land, - at sea, never near 0 in a cell's middle; up, deep: metres; rough: how much the ground varies around
  const coast = new Float64Array(C), up = new Float64Array(C), deep = new Float64Array(C), rough = new Float64Array(C);
  for (let c = 0; c < C; c++) {
    const h = height[c]; coast[c] = h > 0 ? Math.min(1, .42 + h / 260) : -Math.min(1, .42 - h / 500); up[c] = Math.max(h, 0); deep[c] = Math.max(-h, 0);
    let lo = up[c], hi = up[c]; for (let q = 0; q < 4; q++) { const v = Math.max(0, height[nbr[c * 4 + q]]); if (v < lo) lo = v; if (v > hi) hi = v; } rough[c] = Math.min(1600, hi - lo);
  }
  // Stamps blur. Correct what is stamped until the middles come out as recorded.
  const sum = (a, c) => { let s = 0; for (let i = wStart[c], e = wStart[c + 1]; i < e; i++) s += W[i] * a[wList[i]]; return s; };
  const settle = (want, rounds, k, lo) => { const a = Float64Array.from(want), b = new Float64Array(C); for (let r = 0; r < rounds; r++) { for (let c = 0; c < C; c++) b[c] = want[c] - sum(a, c); for (let c = 0; c < C; c++) a[c] = Math.max(lo, a[c] + b[c] * k); } return a; };
  S.coast = settle(coast, 40, 1, -80); S.up = settle(up, 4, 1, 0); S.deep = settle(deep, 1, 1, 0); S.rough = rough;
  return S;
}
const w3 = new Float64Array(3), w4 = new Float64Array(3);

/** Which cell a direction is in, and the place inside its face. */
export function cellAt(grid, x, y, z) { const n = grid.n, { f, a, b } = faceCoords(x, y, z); return f * n * n + clamp(Math.floor((b + 1) * n / 2), 0, n - 1) * n + clamp(Math.floor((a + 1) * n / 2), 0, n - 1); }

const q3 = new Float64Array(3);
/** out: [coast (0 = the shore, about 1 far inland, -1 far out), hills m, sea depth m, roughness m] */
export function lie(S, c, x, y, z, scale, out, drawn = false) {
  pushed(S, x, y, z, scale, q3, drawn); const { at, list, start, coast, up, deep, rough } = S, X = q3[0], Y = q3[1], Z = q3[2];
  let t = 0, a = 0, b = 0, d = 0, r = 0;
  for (let i = start[c], e = start[c + 1]; i < e; i++) {
    const m = list[i], o = m * 3, dx = at[o] - X, dy = at[o + 1] - Y, dz = at[o + 2] - Z, l = dx * dx + dy * dy + dz * dz; if (l >= REACH * REACH) continue;
    let q = 1 - l / (REACH * REACH); q *= q * q; t += q; a += q * coast[m]; b += q * up[m]; d += q * deep[m]; r += q * rough[m];
  }
  t = t > 0 ? 1 / t : 0; a *= t;
  // the shore goes on fraying down to a few metres, rocky in one place and smooth in the next
  if (a < .5 && a > -.5) {
    const k = 1 / S.cell, R = .35 + 1.0 * smooth(-.5, .6, noise(x * k * .55 + 40, y * k * .55, z * k * .55)), hold = 1 - 4 * a * a; let f = 9.3 * k, lm = S.cellM / 9.3, amp = .040 * R * hold;
    for (let i = 0; i < 8; i++) { const g = scale > 0 ? smooth(2, 4, lm / scale) : 1; if (g <= 0) break; a += amp * g * noise(x * f + i * 9.1, y * f + 3.3, z * f - i * 4.7); f *= 2.13; lm /= 2.13; amp *= .50; }
  }
  out[0] = a; out[1] = b * t; out[2] = d * t; out[3] = r * t; return out;
}

/** Hills on top of the recorded heights, about -1..1: ridges with side valleys in rough country, softer the smaller they
 *  get. Reads the place that `lie` has just pushed about. amp: metres they will be multiplied by. */
export function hills(S, scale, amp) {
  const x = q3[0], y = q3[1], z = q3[2]; let f = 1.45, lm = S.cellM / 1.45, a = 1, s = 0, w = 1;
  for (let i = 0; i < 8; i++) {
    const g = scale > 0 ? smooth(2, 4, lm / scale) : 1; if (g <= 0 || a * amp < .08) break;
    const n = noise(x * f + 3.7 * i, y * f - 11.3 * i, z * f + 6.1);
    if (i < 5) { let r = 1 - Math.sqrt(n * n + ROUND[i]) * 1.75; r = r < 0 ? 0 : r * r; s += (r - .33) * a * w * g; w = clamp(w * (.35 + r * 1.5), .10, 1); } else s += n * a * w * g * .7;
    f *= 2.03; lm /= 2.03; a *= .53;
  }
  return s;
}
/** How much of its height the land has this far in from the shore (L: 0 there, 1 a cell inland): high land takes longer to rise, or its coast would be one wall. */
export const climbIn = (L, up) => { const w = .22 + .8 * smooth(0, 500, up); return L / (L + w) * (1 + w); };
/** The dry ground where `lie` has just been asked, [coast, hills, , roughness] = l, before rivers and gullies: a function of the rise of the slopes there (relief.js). */
export function bare(S, l, scale) {
  const L = l[0], am = (l[3] * .05 + 7) * smooth(0, .4, L), up = (l[1] + 2.5) * climbIn(L, l[1]) + hills(S, scale, am) * am, floor = 14 * L, E = smooth(0, .4, L);
  return rise => { const e = up + rise * E - floor; return floor + (e + Math.sqrt(e * e + 16 * L)) * .5; };
}
const ROUND = [.002, .004, .010, .025, .06];
/** Small unevenness of ordinary ground, metres; at most about half a metre. */
export function grain(S, x, y, z, scale) {
  let s = 0; const K = 300000; // metres
  for (const [l, a] of GRAIN) { const g = scale > 0 ? smooth(2, 4, l / scale) : 1; if (g > 0) s += a * g * noise(x * K / l, y * K / l + 2.2, z * K / l); }
  return s;
}
const GRAIN = [[160, 1.1], [61, .42], [23, .16], [9, .05]];
