// The rivers of a land: which way every cell drains, one smooth line per reach (from one cell's node to the next), how
// high and how wide the water is along it, and where people would settle beside it. All of it follows from the heights
// (and the recorded `down`, when there is one), never from towns, traffic or the time shown.
//
// A reach has M+1 points some 400 m apart, its course; the bends between them, down to a few metres, are a formula of
// the way along it (`along`), so a coarser line is simply fewer points of the very same one.
import * as exact from '../exact.js';
import { RADIUS_KM } from '../grid.js';
import { lie, cellAt, bare } from './shape.js';
import { buildRelief, carve, slopes, gullies } from './relief.js';
import { tree, ease } from './net.js';
import { hash, noise, push3, clamp, smooth } from './noise.js';

export const M = 24, PER = M + 3, PATCH = 4;          // points of a reach; with one before and one after; patches along a cell's side
export const METRE = 1 / (RADIUS_KM * 1000), R_M = RADIUS_KM * 1000;
/** How steeply the hills rise from a valley's floor, by how rough the country is. */
export const wall = rough => .03 + .27 * smooth(15, 500, rough) + .24 * smooth(400, 1500, rough);
const BEND = 1.2;
const RAIN = .3 / 31557600 * 1e6;                       // m3/s from a square kilometre, as history/recorder.py `_drainage`
/** Half the width in metres of a river that carries q m3/s. */
export const halfWidth = q => .5 + 3.3 * Math.sqrt(q);
export const depthOf = b => .35 + .30 * Math.sqrt(b);
export const bankOf = b => .7 + .16 * Math.sqrt(b);
/** Metres from the water's edge to the top of the bank: a dip that grass and snow lie in as they do beside it. Steeper it was bare earth, a pale strip along every river. */
export const bankWide = b => bankOf(b) * 11;
const s4 = new Float64Array(6), out4 = new Float64Array(4), a3 = new Float64Array(3), b3 = new Float64Array(3);
const len3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);

/** Where each cell drains: `down` as recorded, or else over the lowest rim, the way the simulation does it. A cell that keeps its water points at itself. */
export function drain(grid, height, recorded) {
  const { C, nbr } = grid, down = new Int32Array(C); for (let c = 0; c < C; c++) down[c] = c;
  if (recorded) {
    let ok = true; const at = c => recorded[c] < 0 ? c : recorded[c]; for (let c = 0; c < C && ok; c++) { const d = at(c); if (height[c] > 0 && d !== c && !(d === nbr[c * 4] || d === nbr[c * 4 + 1] || d === nbr[c * 4 + 2] || d === nbr[c * 4 + 3])) ok = false; }
    if (ok) { for (let c = 0; c < C; c++) if (height[c] > 0) down[c] = at(c); return unloop(down, height, C); }
  }
  // flood inwards from the sea, lowest rim first; ties by cell number
  const key = new Float64Array(C).fill(Infinity), heap = new Int32Array(C + 1), done = new Uint8Array(C); let n = 0;
  const less = (a, b) => key[a] < key[b] || key[a] === key[b] && a < b;
  const put = c => { let i = n++; while (i > 0) { const p = i - 1 >> 1; if (!less(c, heap[p])) break; heap[i] = heap[p]; i = p; } heap[i] = c; };
  const take = () => { const top = heap[0], c = heap[--n]; let i = 0; for (;;) { let j = i * 2 + 1; if (j >= n) break; if (j + 1 < n && less(heap[j + 1], heap[j])) j++; if (!less(heap[j], c)) break; heap[i] = heap[j]; i = j; } heap[i] = c; return top; };
  const run = () => { while (n) { const c = take(); if (done[c]) continue; done[c] = 1; for (let q = 0; q < 4; q++) { const m = nbr[c * 4 + q]; if (done[m] || height[m] <= 0) continue; const k = Math.max(height[m], key[c] + .02 + .18 * hash(m, 5)); if (k < key[m]) { key[m] = k; put(m); } } } };
  let any = false; for (let c = 0; c < C; c++) if (height[c] <= 0) { key[c] = height[c]; any = true; done[c] = 1; }
  if (!any) { let b = 0; for (let c = 1; c < C; c++) if (height[c] < height[b]) b = c; key[b] = height[b]; put(b); }
  for (let c = 0; c < C; c++) if (height[c] <= 0) { done[c] = 1; for (let q = 0; q < 4; q++) { const m = nbr[c * 4 + q]; if (height[m] > 0) { const k = height[m]; if (k < key[m]) { key[m] = k; put(m); } } } }
  run();
  for (let c = 0; c < C; c++) { if (height[c] <= 0) continue; let best = c, s = 0; for (let q = 0; q < 4; q++) { const m = nbr[c * 4 + q], d = height[m] <= 0 ? key[c] + 2 : key[c] - key[m]; if (d > s || d === s && m < best && best !== c) { s = d; best = m; } } down[c] = best; }
  // a deep hollow that gathers the water of a wide country keeps it, as a salt lake
  const area = catchment(grid, down, height).cells;
  for (let c = 0; c < C; c++) if (height[c] > 0 && down[c] !== c && key[c] - height[c] > 25 && area[c] >= 26) { let low = true; for (let q = 0; q < 4; q++) if (height[nbr[c * 4 + q]] < height[c]) low = false; if (low) down[c] = c; }
  return unloop(down, height, C);
}
function unloop(down, height, C) {                      // a damaged recording must not hang the picture
  const state = new Uint8Array(C); for (let c = 0; c < C; c++) { let x = c; const way = []; while (!state[x]) { state[x] = 1; way.push(x); if (down[x] === x || height[x] <= 0) break; x = down[x]; if (state[x] === 1) { down[way[way.length - 1]] = way[way.length - 1]; break; } } for (const y of way) state[y] = 2; }
  return down;
}
function catchment(grid, down, height) {
  const C = grid.C, waits = new Int32Array(C), order = [], km2 = new Float64Array(C), cells = new Float64Array(C).fill(1), { xyz, nbr } = grid;
  for (let c = 0; c < C; c++) { if (height[c] > 0 && down[c] !== c) waits[down[c]]++; const o = c * 3, a = nbr[c * 4] * 3, b = nbr[c * 4 + 1] * 3, d = nbr[c * 4 + 2] * 3, e = nbr[c * 4 + 3] * 3, x = xyz[a] - xyz[b], y = xyz[a + 1] - xyz[b + 1], z = xyz[a + 2] - xyz[b + 2], u = xyz[d] - xyz[e], v = xyz[d + 1] - xyz[e + 1], w = xyz[d + 2] - xyz[e + 2]; km2[c] = Math.abs((y * w - z * v) * xyz[o] + (z * u - x * w) * xyz[o + 1] + (x * v - y * u) * xyz[o + 2]) / 4 * RADIUS_KM * RADIUS_KM; }
  const own = Float64Array.from(km2); for (let c = 0; c < C; c++) if (height[c] > 0 && !waits[c]) order.push(c);
  for (let i = 0; i < order.length; i++) { const c = order[i], d = down[c]; if (d === c || height[d] <= 0) continue; km2[d] += km2[c]; cells[d] += cells[c]; if (--waits[d] === 0) order.push(d); }
  return { km2, own, cells, order };                      // order: every cell after all that drain into it
}

/** Where each cell's river lies: node, and which of the rivers that come into a cell is the main one: from. */
function nodes(grid, S, height, down) {
  const { C, xyz } = grid, { nbr } = grid, cell = S.cell, kind = catchment(grid, down, height), { km2, order } = kind, from = new Int32Array(C).fill(-1);
  for (const c of order) { const d = down[c]; if (d !== c && (from[d] < 0 || km2[c] > km2[from[d]] || km2[c] === km2[from[d]] && c < from[d])) from[d] = c; }
  // ---- nodes: somewhere in the cell, then eased along the main stem, because no river turns at right angles
  const node = new Float64Array(C * 3);
  for (let c = 0; c < C; c++) for (let d = 0; d < 3; d++) node[c * 3 + d] = xyz[c * 3 + d] + (height[c] > 0 && down[c] !== c ? (hash(c, d, 31) - .5) * cell * .6 : 0);
  const plainly = Float64Array.from(xyz);               // the bent net itself, without chance and easing: on it nothing crosses
  // the whole net is bent this way and that, all of it alike, so that nothing crosses that did not cross before: or country far from the sea would be ruled like paper
  // less by the sea, whose shore stays where it is, and in the mountains; and it changes slowly from cell to cell, or the net would fold
  let bend = Float64Array.from({ length: C }, (_, c) => height[c] > 0 ? 1 - .5 * smooth(250, 1000, S.rough[c]) : 0); for (let e = 0; e < 3; e++) { const b = bend, B = q => b[nbr[q]]; bend = b.map((v, c) => { if (height[c] <= 0) return 0; const q = c * 4, all = [B(q), B(q + 1), B(q + 2), B(q + 3)]; return Math.min((2 * v + all[0] + all[1] + all[2] + all[3]) / 6, Math.min(...all) + .18); }); }
  for (let c = 0; c < C; c++) { if (height[c] <= 0) continue; const o = c * 3, k = 1 / cell, x = xyz[o] * k, y = xyz[o + 1] * k, z = xyz[o + 2] * k, a = cell * BEND * bend[c]; a3[0] = a3[1] = a3[2] = 0; push3(x * .15 + 5, y * .15, z * .15 + 9, a, a3); push3(x * .42, y * .42 + 7, z * .42, a * .16, a3); const d = a3[0] * xyz[o] + a3[1] * xyz[o + 1] + a3[2] * xyz[o + 2]; for (let e = 0; e < 3; e++) { const by = a3[e] - d * xyz[o + e]; plainly[o + e] += by; node[o + e] += by; } }
  // springs lie well back, so that a cell's own brook runs through its middle
  for (let c = 0; c < C; c++) if (height[c] > 0 && down[c] !== c && from[c] < 0) for (let d = 0; d < 3; d++) node[c * 3 + d] -= (xyz[down[c] * 3 + d] - xyz[c * 3 + d]) * .30;
  ease(grid, height, down, from, node, cell);
  // and not beyond a ridge: a stream begins at the highest place on the way
  for (let c = 0; c < C; c++) if (height[c] > 0 && down[c] !== c && from[c] < 0) { const o = c * 3, d = down[c] * 3, by = [0, 1, 2].map(e => node[d + e] - node[o + e]); let best = -1, t = 0; for (let k = 0; k <= 6; k++) { const x = node[o] + by[0] * k * .09, y = node[o + 1] + by[1] * k * .09, z = node[o + 2] + by[2] * k * .09, l = 1 / len3(x, y, z); lie(S, cellAt(grid, x * l, y * l, z * l), x * l, y * l, z * l, 900, out4); const h = Math.min(out4[1], out4[0] * 2000) - k * 3; if (h > best) { best = h; t = k * .09; } } for (let e = 0; e < 3; e++) node[o + e] += by[e] * t; }
  // nor does any river touch the shore before its mouth, or the coast would have to bulge round it: inland, as far as that takes, up to half a cell, springs further than others
  const shoreAt = (x, y, z) => { const l = 1 / len3(x, y, z); lie(S, cellAt(grid, x * l, y * l, z * l), x * l, y * l, z * l, 900, out4); return out4[0]; };
  for (let c = 0; c < C; c++) if (height[c] > 0 && down[c] !== c) { const o = c * 3, most = from[c] < 0 ? .6 : .48; let L = shoreAt(node[o], node[o + 1], node[o + 2]); for (let k = 0; k < 7 && L < most; k++) { const x = node[o], y = node[o + 1], z = node[o + 2], ex = -y, ey = x, el = cell * .07 / (Math.hypot(ex, ey) || 1), nx = -z * x, ny = -z * y, nz = x * x + y * y, nl = cell * .07 / (len3(nx, ny, nz) || 1); let bx = x, by = y, bz = z; for (let a = 0; a < 8; a++) { const u = exact.cos(a * Math.PI / 4), v = exact.sin(a * Math.PI / 4), px = x + ex * el * u + nx * nl * v, py = y + ey * el * u + ny * nl * v, pz = z + nz * nl * v, q = shoreAt(px, py, pz); if (q > L) { L = q; bx = px; by = py; bz = pz; } } if (bx === x && by === y && bz === z) break; node[o] = bx; node[o + 1] = by; node[o + 2] = bz; } }
  for (let c = 0; c < C; c++) { const o = c * 3, l = 1 / len3(node[o], node[o + 1], node[o + 2]); node[o] *= l; node[o + 1] *= l; node[o + 2] *= l; }
  return { from, node, plainly, kind };
}
/** Water on its way that comes to the drawn shore goes into the sea there: run on along the beach it was two and three rivers side by side, and a hairpin to a mouth further on. down: changed in place. */
function seaward(grid, S, height, down, cells, node) {
  const { C, xyz, nbr } = grid, p = new Float64Array(3); let some = false;
  for (let c = 0; c < C; c++) {
    const d = down[c]; if (height[c] <= 0 || d === c || height[d] <= 0 || down[d] === d) continue; let low = cells[c] > 40 ? .05 : .16, t = 0; const o = c * 3, e = d * 3;
    for (let k = 1; k < 10; k++) { const x = node[o] + (node[e] - node[o]) * k / 10, y = node[o + 1] + (node[e + 1] - node[o + 1]) * k / 10, z = node[o + 2] + (node[e + 2] - node[o + 2]) * k / 10, l = 1 / len3(x, y, z); lie(S, cellAt(grid, x * l, y * l, z * l), x * l, y * l, z * l, 900, out4); if (out4[0] < low) { low = out4[0]; t = k; p[0] = x * l; p[1] = y * l; p[2] = z * l; } }
    if (!t) continue; let best = -1, near = 1.9 * S.cell; const all = new Set([c, d]); for (let r = 0; r < 2; r++) for (const m of [...all]) for (let q = 0; q < 4; q++) all.add(nbr[m * 4 + q]);
    for (const m of all) { if (height[m] > 0) continue; const w = len3(xyz[m * 3] - p[0], xyz[m * 3 + 1] - p[1], xyz[m * 3 + 2] - p[2]) + .3 * len3(xyz[m * 3] - node[o], xyz[m * 3 + 1] - node[o + 1], xyz[m * 3 + 2] - node[o + 2]); if (w < near || w === near && m < best) { near = w; best = m; } }
    if (best >= 0) { down[c] = best; some = true; }
  }
  return some;
}

/** The whole network, as plain typed arrays. */
export function buildRivers(grid, S, height, recorded) {
  const { C, xyz, nbr } = grid, cell = S.cell, down = drain(grid, height, recorded); { const { cells, order } = catchment(grid, down, height); tree(grid, height, down, cells, order); } let from, node, plainly, kind; for (let round = 0; ; round++) { ({ from, node, plainly, kind } = nodes(grid, S, height, down)); if (round > 5 || !seaward(grid, S, height, down, kind.cells, node)) { break; } }
  const { km2, own, cells, order } = kind, feeds = Array.from({ length: C }, () => []); for (let c = 0; c < C; c++) if (height[c] > 0 && down[c] !== c) feeds[down[c]].push(c);
  const reachOf = new Int32Array(C).fill(-1), cellOf = []; for (let i = order.length - 1; i >= 0; i--) { const c = order[i]; if (down[c] !== c) { reachOf[c] = cellOf.length; cellOf.push(c); } }        // mouths first
  const n = cellOf.length, main = new Int32Array(n).fill(-1), next = new Int32Array(n).fill(-1), end = new Uint8Array(n), join = new Uint8Array(n);
  const shoreAt = (x, y, z) => { const l = 1 / len3(x, y, z); lie(S, cellAt(grid, x * l, y * l, z * l), x * l, y * l, z * l, 900, out4); return out4[0]; };
  const bold = new Uint8Array(n) /* where nothing else keeps two courses from crossing, one keeps closer to the shore, and at last may cut across a bay after all */, near3 = new Float64Array((M + 1) * 3), pts = new Float64Array(n * PER * 3), len = new Float64Array(n), T = new Float64Array(3), E = new Float64Array(3), at = (r, k) => (r * PER + k + 1) * 3, calm = new Float64Array(n).fill(1), chance = new Uint8Array(n) /* which of its possible ways a river wanders */, plain = new Uint8Array(n), alt = new Int8Array(n).fill(-1) /* a place further up where it came in by itself */;       // plain: a side stream that comes in at the very node
  for (let r = 0; r < n; r++) { const c = cellOf[r], d = down[c]; next[r] = reachOf[d]; end[r] = height[d] <= 0 ? 2 : d === down[d] ? 3 : from[d] === c ? 0 : 1; if (from[c] >= 0) main[r] = reachOf[from[c]]; }
  // two rivers that end in one cell of the sea do not end in one point of it
  const tip = new Float64Array(n * 3); for (let r = 0; r < n; r++) if (end[r] === 2) for (const t of [.22, .11, 0]) { const c = cellOf[r] * 3, d = down[cellOf[r]] * 3, p = [0, 1, 2].map(e => xyz[d + e] + (xyz[c + e] - xyz[d + e]) * t), l = 1 / len3(...p); for (let e = 0; e < 3; e++) tip[r * 3 + e] = p[e]; lie(S, cellAt(grid, p[0] * l, p[1] * l, p[2] * l), p[0] * l, p[1] * l, p[2] * l, 100, out4); if (out4[0] < -.12) break; }
  const wild = Float64Array.from(cellOf, c => 1.25 - .8 * smooth(60, 700, S.rough[c]));          // over plains water wanders, between mountains it cannot
  function lay(r) {
    const c = cellOf[r], d = down[c], f = from[c], a = c * 3; let b = d * 3, B = node, k0 = 0; if (end[r] === 2) { B = tip; b = r * 3; } const chord = len3(node[a] - B[b], node[a + 1] - B[b + 1], node[a + 2] - B[b + 2]);
    for (let e = 0; e < 3; e++) T[e] = f >= 0 ? (node[d * 3 + e] - node[f * 3 + e]) * .5 /* the very way in which the reach before comes in, or the two would not meet */ : B[b + e] - node[a + e];
    { const l = chord * (calm[r] < .1 ? .5 : 1) / (len3(T[0], T[1], T[2]) || 1); for (let e = 0; e < 3; e++) T[e] *= l; }
    if (end[r] === 0) { const g = down[d] * 3; for (let e = 0; e < 3; e++) E[e] = (node[g + e] - node[a + e]) * .5; const l = chord / (len3(E[0], E[1], E[2]) || 1); for (let e = 0; e < 3; e++) E[e] *= l; }
    else if (end[r] === 1) {
      // a side stream comes in from its own side, at a slant; a second one on that side a little further down
      const z = next[r], me = sideOf(d, a), side = Math.sign(me); let nth = 0; for (const m of feeds[d]) if (m !== c && m !== from[d]) { const o = Math.abs(sideOf(d, m * 3)); if (o > Math.abs(me) || o === Math.abs(me) && m < c) nth++; } join[r] = k0 = alt[r] >= 0 ? alt[r] : plain[r] ? 0 : Math.min(M - 8, 1 + nth * 4 + (hash(c, 7, 12) * 2.99 | 0)) /* well apart down the river: all in one place they were spokes of a wheel */; if (end[z] === 2) { let k = 0; while (k < k0) { const o = at(z, k + 2); if (shoreAt(pts[o], pts[o + 1], pts[o + 2]) < .15) break; k++; } join[r] = k0 = k; }          /* and on land, not beyond the mouth */ B = pts; b = at(z, k0); const o = at(z, k0 + 1), p = b;
      let tx = pts[o] - pts[p], ty = pts[o + 1] - pts[p + 1], tz = pts[o + 2] - pts[p + 2]; const l = 1 / len3(tx, ty, tz); tx *= l; ty *= l; tz *= l;
      const X = pts[p], Y = pts[p + 1], Z = pts[p + 2], nx = Y * tz - Z * ty, ny = Z * tx - X * tz, nz = X * ty - Y * tx, like = ((X - node[a]) * tx + (Y - node[a + 1]) * ty + (Z - node[a + 2]) * tz) / (chord || 1), u = like < 0 ? Math.max(-.05, .49 + like * .8) /* what comes up the valley comes in square: at a slant it would have to turn right round */ : .49, s = side * Math.sqrt(1 - u * u), L = chord * (calm[r] < .1 ? .3 : .75); E[0] = (tx * u - nx * s) * L; E[1] = (ty * u - ny * s) * L; E[2] = (tz * u - nz * s) * L;
    } else for (let e = 0; e < 3; e++) E[e] = B[b + e] - node[a + e];
    if (calm[r] < 0) for (let e = 0; e < 3; e++) T[e] = E[e] = B[b + e] - node[a + e];        // nothing else helped: straight on
    // it wanders over its nodes too, and there both reaches say the same
    const up = main[r], on = end[r] === 0 ? next[r] : -1, c0 = up >= 0 ? Math.min(calm[r], calm[up]) : calm[r], c1 = on >= 0 ? Math.min(calm[r], calm[on]) : calm[r], w0 = wild[r], w1 = on >= 0 ? wild[on] : w0, W0 = chance[r] * 7.3, W1 = on >= 0 ? chance[on] * 7.3 : W0;
    for (let k = 0; k <= M; k++) {
      const t = k / M, t2 = t * t, t3 = t2 * t, h0 = 2 * t3 - 3 * t2 + 1, h1 = t3 - 2 * t2 + t, h2 = 3 * t2 - 2 * t3, h3 = t3 - t2, o = at(r, k);
      for (let e = 0; e < 3; e++) { pts[o + e] = node[a + e] * h0 + T[e] * h1 + B[b + e] * h2 + E[e] * h3; b3[e] = node[a + e] * (6 * t2 - 6 * t) + T[e] * (3 * t2 - 4 * t + 1) + B[b + e] * (6 * t - 6 * t2) + E[e] * (3 * t2 - 2 * t); }
      let X = pts[o], Y = pts[o + 1], Z = pts[o + 2], nx = Y * b3[2] - Z * b3[1], ny = Z * b3[0] - X * b3[2], nz = X * b3[1] - Y * b3[0]; const l = 1 / (len3(nx, ny, nz) || 1), blend = smooth(0, 1, t), hold = (up >= 0 ? 1 : smooth(0, .3, t)) * (on >= 0 ? 1 : smooth(0, .3, 1 - t)), q = 1 / cell, free = c0 + (c1 - c0) * blend, w = w0 + (w1 - w0) * blend, most = hold * Math.max(0, free), some = Math.max(most, .3 * smooth(0, .3, t) * smooth(0, .3, 1 - t)) * w * (.35 + 1.1 * smooth(-.4, .5, noise(X * q * .8, Y * q * .8 + 3, Z * q * .8)));
      const sway = W => most * noise(X * q * 1.9 + 11 + W, Y * q * 1.9, Z * q * 1.9) * .20 + some * (noise(X * q * 4.2 + W, Y * q * 4.2 + 7, Z * q * 4.2) * .075 + noise(X * q * 9.1, Y * q * 9.1 + 7 + W, Z * q * 9.1) * .030), s = l * cell * (blend < 1 ? sway(W0) * (1 - blend) : 0) + l * cell * (blend > 0 ? sway(W1) * blend : 0); X += nx * s; Y += ny * s; Z += nz * s; const m = 1 / len3(X, Y, Z); pts[o] = X * m; pts[o + 1] = Y * m; pts[o + 2] = Z * m;
    }
    if (end[r] < 2 && bold[r] < 3) inland(r);
    if (end[r] === 1 && bold[r] < 2) apart(r);
    let L = 0; for (let k = 1; k <= M; k++) { const p = at(r, k); L += len3(pts[p] - pts[p - 3], pts[p + 1] - pts[p - 2], pts[p + 2] - pts[p - 1]); } len[r] = L * R_M;
  }
  /** A side stream comes in at an angle and stays on its own side: running down beside the river it would weave through it. */
  function apart(r) {
    const z = next[r], line = []; for (let k = Math.min(M, join[r] + 1), q = z, i = 0; i < 9 && q >= 0; i++) { line.push(at(q, k)); if (--k < 0) { q = main[q]; k = M - 1; } }
    const gap = new Float64Array(10), way = new Float64Array(30); let side = 0, rest = 0;
    for (let i = 1; i < 10; i++) {
      const o = at(r, M - i), x = pts[o], y = pts[o + 1], z = pts[o + 2]; rest += len3(pts[o + 3] - x, pts[o + 4] - y, pts[o + 5] - z); let best = 1e9;
      for (let j = 1; j < line.length; j++) { const a = line[j], b = line[j - 1], ex = pts[b] - pts[a], ey = pts[b + 1] - pts[a + 1], ez = pts[b + 2] - pts[a + 2], l2 = ex * ex + ey * ey + ez * ez || 1e-30, t = clamp(((x - pts[a]) * ex + (y - pts[a + 1]) * ey + (z - pts[a + 2]) * ez) / l2, 0, 1), dx = x - pts[a] - ex * t, dy = y - pts[a + 1] - ey * t, dz = z - pts[a + 2] - ez * t, d = len3(dx, dy, dz); if (d < best) { best = d; const l = 1 / Math.sqrt(l2), nx = (y * ez - z * ey) * l, ny = (z * ex - x * ez) * l, nz = (x * ey - y * ex) * l; gap[i] = dx * nx + dy * ny + dz * nz; way[i * 3] = nx; way[i * 3 + 1] = ny; way[i * 3 + 2] = nz; } }
      if (best >= rest * .2) { side = Math.sign(gap[i]); if (i === 1) return; rest = 0; for (let k = 1; k < i; k++) { const p = at(r, M - k); rest += len3(pts[p + 3] - pts[p], pts[p + 4] - pts[p + 1], pts[p + 5] - pts[p + 2]); const by = side * rest * .2 - gap[k]; if (by * side <= 0) continue; for (let e = 0; e < 3; e++) pts[p + e] += way[k * 3 + e] * by; } return; }
    }
  }
  /** Bends a course round the bays it would cut across: the land is never heaped up in the sea for it. */
  function inland(r) {
    const by = near3.fill(0), D = cell * .06, want = [.3, .16, .05][bold[r]]; let some = false;
    for (let round = 0; round < 6; round++) {
      some = false; by.fill(0);
      for (let k = 1; k < M; k++) {
        const o = at(r, k), x = pts[o], y = pts[o + 1], z = pts[o + 2], L = shoreAt(x, y, z); if (L >= want) { if (L > .8) k++; continue; } some = true;
        const h = 1 / (Math.hypot(x, y) || 1), ex = -y * h, ey = x * h, nx = -z * ey, ny = z * ex, nz = x * ey - y * ex, gx = shoreAt(x + ex * D, y + ey * D, z) - shoreAt(x - ex * D, y - ey * D, z), gy = shoreAt(x + nx * D, y + ny * D, z + nz * D) - shoreAt(x - nx * D, y - ny * D, z - nz * D), g = Math.hypot(gx, gy) || 1, q = Math.min(.12, (want + .05 - L) * .35) * cell / g; by[k * 3] = (ex * gx + nx * gy) * q; by[k * 3 + 1] = (ey * gx + ny * gy) * q; by[k * 3 + 2] = nz * gy * q;
      }
      if (!some) break; for (let e = 0; e < 4; e++) for (let d = 0; d < 3; d++) { let p = 0; for (let k = 1; k < M; k++) { const i = k * 3 + d, v = by[i]; by[i] = (p + 2 * v + by[i + 3]) / 4 * 1.12; p = v; } }
      for (let k = 1; k < M; k++) { const f = smooth(1, 4, Math.min(k, M - k)) /* it leaves its ends as it did, for others go on there */, o = at(r, k), x = pts[o] + by[k * 3] * f, y = pts[o + 1] + by[k * 3 + 1] * f, z = pts[o + 2] + by[k * 3 + 2] * f, l = 1 / len3(x, y, z); pts[o] = x * l; pts[o + 1] = y * l; pts[o + 2] = z * l; }
    }
    // no hairpins: what turns sharply is drawn in; and pushed about like that its points may have run together in one place and apart in another, where it had a corner: they are set evenly along it again
    for (let turn = 0; turn < 3; turn++) {
      for (let e = 0; e < 16; e++) for (let k = 1; k < M; k++) { const o = at(r, k), ax = pts[o] - pts[o - 3], ay = pts[o + 1] - pts[o - 2], az = pts[o + 2] - pts[o - 1], bx = pts[o + 3] - pts[o], by = pts[o + 4] - pts[o + 1], bz = pts[o + 5] - pts[o + 2]; if (ax * bx + ay * by + az * bz < .75 * len3(ax, ay, az) * len3(bx, by, bz)) for (let d = 0; d < 3; d++) pts[o + d] = (pts[o + d - 3] + pts[o + d + 3] + pts[o + d]) / 3; }
      { let lo = 1e9, hi = 0; const s_ = [0], was = []; for (let k = 0; k <= M; k++) { const o = at(r, k); was.push(pts[o], pts[o + 1], pts[o + 2]); if (k) { const d = len3(pts[o] - pts[o - 3], pts[o + 1] - pts[o - 2], pts[o + 2] - pts[o - 1]); lo = Math.min(lo, d); hi = Math.max(hi, d); s_.push(s_[k - 1] + d); } }
        if (hi < lo * 3.5 || end[r] === 2) break; let shore = 9; for (let k = 1; k < M; k++) shore = Math.min(shore, shoreAt(was[k * 3], was[k * 3 + 1], was[k * 3 + 2]));
        let wet = true; for (const much of [1, .5, .25, .12]) {          // all the way, or as far as it goes without crossing a bay
          for (let k = 1, i = 0; k < M; k++) { const m = s_[k] + (s_[M] * k / M - s_[k]) * much, o = at(r, k); while (i < M - 1 && s_[i + 1] < m) i++; const t = (m - s_[i]) / (s_[i + 1] - s_[i] || 1); let l = 0; for (let e = 0; e < 3; e++) { pts[o + e] = was[i * 3 + e] + (was[i * 3 + 3 + e] - was[i * 3 + e]) * t; l += pts[o + e] ** 2; } l = 1 / Math.sqrt(l); for (let e = 0; e < 3; e++) pts[o + e] *= l; }
          wet = false; for (let k = 1; k < M && !wet; k++) { const o = at(r, k); wet = shoreAt(pts[o], pts[o + 1], pts[o + 2]) < Math.min(.1, shore - .12); } if (!wet) break; }
        if (wet) { for (let k = 1; k < M; k++) for (let e = 0; e < 3; e++) pts[at(r, k) + e] = was[k * 3 + e]; break; } }
    }
  }
  /** How far round from the way on a place lies, seen from the river through cell d: above 0 left of its flow, below 0 right. */
  function sideOf(d, a) {
    // against the stem from above: angle between coming down it and the place asked about, measured to the way on
    const f = from[d] * 3, o = d * 3, g = down[d] * 3, X = node[o], Y = node[o + 1], Z = node[o + 2], ang = p => { let x = node[p] - X, y = node[p + 1] - Y, z = node[p + 2] - Z; const ux = node[g] - X, uy = node[g + 1] - Y, uz = node[g + 2] - Z; return exact.atan2(X * (uy * z - uz * y) + Y * (uz * x - ux * z) + Z * (ux * y - uy * x), ux * x + uy * y + uz * z); };
    const up = ang(f), me = ang(a), u = up < 0 ? up + 2 * Math.PI : up, m = me < 0 ? me + 2 * Math.PI : me; return m < u ? m + .001 : m - 2 * Math.PI - .001;
  }
  // the points before the first and after the last, as far off as the reach's own next point is: with the neighbour's own spacing a short reach would kink at the joint
  const ghost = (o, way, g) => { const own = len3(pts[o] - pts[o - way], pts[o + 1] - pts[o - way + 1], pts[o + 2] - pts[o - way + 2]), d = g < 0 ? 0 : len3(pts[g] - pts[o], pts[g + 1] - pts[o + 1], pts[g + 2] - pts[o + 2]); for (let e = 0; e < 3; e++) pts[o + way + e] = pts[o + e] + (d ? (pts[g + e] - pts[o + e]) * own / d : pts[o + e] - pts[o - way + e]); };
  const ghosts = () => { for (let r = 0; r < n; r++) { ghost(at(r, 0), -3, main[r] >= 0 ? at(main[r], M - 1) : -1); ghost(at(r, M), 3, end[r] === 0 && next[r] >= 0 ? at(next[r], join[r] + 1) : -1); } };
  // where a river would turn right round in one cell, its place there is drawn in towards the way from the cell before to the cell after
  for (let round = 0; round < 8; round++) { const to = []; for (let r = 0; r < n; r++) { const c = cellOf[r], f = from[c], g = down[c]; if (f < 0 || g === c) continue; const a = f * 3, o = c * 3, b = g * 3, ux = node[o] - node[a], uy = node[o + 1] - node[a + 1], uz = node[o + 2] - node[a + 2], vx = node[b] - node[o], vy = node[b + 1] - node[o + 1], vz = node[b + 2] - node[o + 2]; if (ux * vx + uy * vy + uz * vz < -.05 * len3(ux, uy, uz) * len3(vx, vy, vz)) to.push([o, a, b]); }
    if (!to.length) break; for (const p of to) p.push(...[0, 1, 2].map(e => node[p[0] + e] * .65 + (node[p[1] + e] + node[p[2] + e]) * .175)); for (const [o, , , x, y, z] of to) { if (shoreAt(x, y, z) < Math.min(.3, shoreAt(node[o], node[o + 1], node[o + 2]))) continue; /* but not across a bay */ const l = 1 / len3(x, y, z); node[o] = x * l; node[o + 1] = y * l; node[o + 2] = z * l; } }
  for (let r = 0; r < n; r++) lay(r);
  // A spring lies away from other water: not on the bank of the river it feeds, nor of any other, nor close to another spring. Those are moved off, or begin further down
  for (let round = 0; round < 3; round++) { const B = .35 * cell, bin = new Map(), slot = (x, y, z) => (Math.floor(x / B) * 8192 + Math.floor(y / B)) * 8192 + Math.floor(z / B), N1 = M + 1; for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) { const o = at(r, k), i = slot(pts[o], pts[o + 1], pts[o + 2]); (bin.get(i) || bin.set(i, []).get(i)).push(r * N1 + k); }
    const near = (r, x, y, z, mine) => { let best = B * B, b = -1; for (let i = 0; i < 27; i++) for (const j of bin.get(slot(x + (i % 3 - 1) * B, y + ((i / 3 | 0) % 3 - 1) * B, z + ((i / 9 | 0) - 1) * B)) || []) { const q = j / N1 | 0; if (q === r || (q === next[r]) !== mine) continue; const o = at(q, j % N1), d = (pts[o] - x) ** 2 + (pts[o + 1] - y) ** 2 + (pts[o + 2] - z) ** 2; if (d < best) { best = d; b = o; } } return [Math.sqrt(best), b]; }, again = [];
    for (let r = 0; r < n; r++) {
      if (main[r] >= 0) continue; const c = cellOf[r] * 3, o = at(r, 0), [d, b] = end[r] === 1 ? near(r, pts[o], pts[o + 1], pts[o + 2], true) : [B, -1];
      if (d < .3 * cell && b >= 0) { const x = pts[o] - pts[b], y = pts[o + 1] - pts[b + 1], z = pts[o + 2] - pts[b + 2], g = (.32 * cell - d) / (d || 1); again.push([r, c, pts[o] + x * g, pts[o + 1] + y * g, pts[o + 2] + z * g]); continue; }
      // nor does it flow towards where the river has come from, and turn round on its first kilometre
      if (end[r] === 0) { const g = down[down[cellOf[r]]] * 3, m = down[cellOf[r]] * 3, u = [0, 1, 2].map(e => node[m + e] - node[c + e]), v = [0, 1, 2].map(e => node[g + e] - node[m + e]), lu = len3(...u), lv = len3(...v), like = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (lu * lv || 1); if (like < -.1 && lv > 0) { const l = Math.max(lu, .35 * cell), w = [0, 1, 2].map(e => u[e] / lu - v[e] / lv * (like - .5)), lw = len3(...w); again.push([r, c, ...[0, 1, 2].map(e => node[m + e] - w[e] / lw * l)]); continue; } }
      let k = 0; for (; k < 9; k++) { const p = at(r, k); if (near(r, pts[p], pts[p + 1], pts[p + 2], false)[0] > .12 * cell) break; } if (k) { const p = at(r, k); again.push([r, c, pts[p], pts[p + 1], pts[p + 2]]); }
    }
    if (!again.length) break; for (const [r, c, x, y, z] of again) { if (shoreAt(x, y, z) < Math.min(.3, shoreAt(node[c], node[c + 1], node[c + 2]))) continue; const l = 1 / len3(x, y, z); node[c] = x * l; node[c + 1] = y * l; node[c + 2] = z * l; } for (let r = 0; r < n; r++) lay(r); }
  // Where two courses come out crossing, both are drawn straighter until they no longer do.
  const kin = () => { for (const r of [...fresh.keys()].filter(r => fresh[r])) { if (main[r] >= 0) fresh[main[r]] = 1; if (end[r] === 0) fresh[next[r]] = 1; } };          // how a reach wanders shows in the two it goes over into
  let crossings = 0, fresh = null; const sides = Array.from({ length: n }, () => null); for (let r = 0; r < n; r++) if (end[r] === 1) (sides[next[r]] ||= []).push(r);
  for (let round = 0; round < 36; round++) {
    const bad = crossed(n, pts, next, main, join, cell, fresh); crossings = bad.length;  if (!bad.length) break; fresh = new Uint8Array(n); const moved = new Set(), loose = new Set();
    for (const pair of bad) {                            // the lesser of the two gives way, the greater only when that has not helped
      const less = km2[cellOf[pair[0]]] < km2[cellOf[pair[1]]] ? 0 : 1; fresh[pair[0]] = fresh[pair[1]] = 1; if (round < 5) { chance[pair[less]]++; continue; }          // first another way of wandering, and only then a straighter one
      for (const r of round % 3 < 2 ? [pair[less]] : pair) { calm[r] = round < 8 ? calm[r] * .3 : Math.min(calm[r], round < 11 ? 0 : -1); if (round > 7) for (const c of [cellOf[r], down[cellOf[r]]]) for (let q = -1; q < (round > 13 ? 4 : 0); q++) loose.add(q < 0 ? c : nbr[c * 4 + q]); if (round > 15 && end[r] === 1) plain[r] = 1; } if (round === 7 || round === 11 || round === 18) for (const r of pair) bold[r]++;
    }
    for (const c of loose) if (height[c] > 0) { moved.add(c); const back = round < 14 ? .3 : .6; const o = c * 3; for (let e = 0; e < 3; e++) node[o + e] += ((round < 17 ? plainly : xyz)[o + e] - node[o + e]) * back; const l = 1 / len3(node[o], node[o + 1], node[o + 2]); for (let e = 0; e < 3; e++) node[o + e] *= l; }        // and the last resort: the net less and less bent there, until every river runs from the middle of its cell to the middle of the next
    if (moved.size) for (let r = 0; r < n; r++) { const c = cellOf[r], d = down[c]; if (moved.has(c) || moved.has(d) || from[c] >= 0 && moved.has(from[c]) || moved.has(down[d]) || from[d] >= 0 && moved.has(from[d])) fresh[r] = 1; }
    kin(); for (let r = 0; r < n; r++) if (fresh[r]) { lay(r); for (const q of sides[r] || []) fresh[q] = 1; }                 // mouths first, so a side stream comes after the river it joins
  }
  // A side stream that has come close to the greater river joins it there, and does not run on beside it for kilometres. seq: every reach after the one it runs into, which its number alone no longer says
  let seq = Int32Array.from({ length: n }, (_, r) => r);
  const early = () => {
    const was = next.slice(), moved = []; for (let r = 0; r < n; r++) {
      if (end[r] !== 1 || alt[r] >= 0) continue; const z = next[r], u = main[z], step = len[r] / M; let hit = -1, to = -1;
      for (let k = 3; k < M - 1700 / step; k++) { const o = at(r, k); let best = 750 * METRE, b = -1; for (const [q, last] of [[z, join[r]], [u, M - 1]]) if (q >= 0) for (let i = q === u ? 4 : 0; i <= last; i++) { const p = at(q, i), d = len3(pts[p] - pts[o], pts[p + 1] - pts[o + 1], pts[p + 2] - pts[o + 2]); if (d < best) { best = d; b = q * 64 + i; } } if (b >= 0) { hit = k; to = b; break; } }
      if (hit < 0) continue; const q = to / 64 | 0, a = at(r, 0), b = at(q, to % 64), b2 = at(q, Math.min(M, to % 64 + 2)); let on = 0, far = 0; for (let e = 0; e < 3; e++) { on += (pts[b + e] - pts[a + e]) * (pts[b2 + e] - pts[b + e]); far += (pts[b + e] - pts[a + e]) ** 2; } if (on <= 0 || far < (3000 * METRE) ** 2) continue;          // back up the river, or next to nothing left of it: it would curl
      alt[r] = Math.min(M - 1, to % 64 + 2); next[r] = q; moved.push(r);
    }
    const sort = () => { const done = new Uint8Array(n), out = []; for (let r0 = 0; r0 < n; r0++) { const way = []; for (let r = r0; r >= 0 && !done[r]; r = end[r] < 2 ? next[r] : -1) { done[r] = 1; way.push(r); } while (way.length) out.push(way.pop()); } seq = Int32Array.from(out); };
    for (let e = 0; e < 7; e++) { sort(); for (const q in sides) sides[q] = null; for (let r = 0; r < n; r++) if (end[r] === 1) (sides[next[r]] ||= []).push(r); for (const r of moved) lay(r); const bad = crossed(n, pts, next, main, join, cell); if (!bad.length) break; for (const r of moved) if (e > 4 || bad.some(p => p[0] === r || p[1] === r)) { alt[r] = -1; next[r] = was[r]; } }
  };
  // What had to be drawn straight for that may wander again wherever nothing is in its way after all
  const again = new Uint8Array(n), relay = () => { kin(); for (const r of seq) if (fresh[r]) { lay(r); for (const q of sides[r] || []) fresh[q] = 1; } }; if (!crossings) for (let t = 1; t < 4; t++) {
    const was = calm.slice(), old = chance.slice(); fresh = new Uint8Array(n); let some = 0; for (let r = 0; r < n; r++) { again[r] = calm[r] < .6 ? 1 : 0; if (again[r]) { calm[r] = t < 3 ? .9 : .6; chance[r] = old[r] + t; fresh[r] = 1; some++; } } if (!some) break; relay();
    for (let e = 0; ; e++) { const bad = crossed(n, pts, next, main, join, cell); if (!bad.length) break; fresh = new Uint8Array(n); const of = new Set(bad.flat()); for (const r of [...of]) if (!again[r]) for (const q of [next[r], main[r]]) if (q >= 0) of.add(q); /* what comes in there has moved with it */ for (let r = 0; r < n; r++) if (again[r] && (e > 7 || of.has(r))) { calm[r] = was[r]; chance[r] = old[r]; again[r] = 0; fresh[r] = 1; } if (e > 8) break; relay(); }
  }
  if (!crossings) early();
  ghosts();
  // how high above the bottom of the country's great valleys a stream runs, in shares of a cell: a spring far up its slope, a great river at the very bottom. By size in rough steps, so that a little more water from far away moves nothing here
  const above = new Float32Array(n * 2), highUp = km => km <= 0 ? .44 : .6 / (1 + 1.1 * Math.sqrt(exact.pow(2, Math.round(2 * exact.log2(km / cellKm)) / 2))), cellKm = (S.cellM / 1000) ** 2; for (let r = 0; r < n; r++) { above[r * 2 + 1] = highUp(km2[cellOf[r]]); above[r * 2] = main[r] >= 0 ? highUp(km2[cellOf[main[r]]]) : .44; }
  for (let r = 0; r < n; r++) if (end[r] >= 2) above[r * 2 + 1] = Math.min(above[r * 2 + 1], .05); else if (end[r] === 1) above[r * 2 + 1] = Math.min(above[r * 2 + 1], above[next[r] * 2] + .02);         // to the sea, a lake or a greater river it comes down
  buildRelief(grid, S, { pts, n, M, PER, above });

  // ---- lakes, where water gathers and stays; how wide, how high ----------------------------------------------------------------------------------------
  const N = M + 1, half = new Float64Array(n * N), level = new Float64Array(n * N), rise = new Float64Array(n * N), shore = new Float64Array(n * N).fill(1e9), W = new Float64Array(C), sink = [], mouth = new Uint8Array(n).fill(M);
  const ground = (x, y, z, scale) => { const c = cellAt(grid, x, y, z); lie(S, c, x, y, z, scale, out4); const L = out4[0]; if (L <= 0) return -1; const h = bare(S, out4, scale); slopes(S, x, y, z, s4); return h(s4[0]); };
  for (let c = 0; c < C; c++) if (height[c] > 0) { const o = c * 3, g = ground(node[o], node[o + 1], node[o + 2], 900); W[c] = Math.max(.3, from[c] < 0 ? g - 1.2 : Math.min(g, height[c] * 1.1) - 2 - Math.min(25, out4[3] * .05)); }
  // a hollow that brims over is filled a little with what the river brought; out of a deeper one the river has dug its way
  const brim = new Float64Array(C); for (let i = order.length - 1; i >= 0; i--) { const c = order[i], d = down[c]; brim[c] = d === c || height[d] <= 0 ? height[c] : Math.max(height[c], brim[d]); }
  for (let c = 0; c < C; c++) if (height[c] > 0 && brim[c] > height[c]) W[c] += Math.min(6, brim[c] - height[c]);
  for (const c of order) { const d = down[c]; if (d !== c && height[d] > 0) W[d] = Math.min(W[d], W[c]); }
  const phi = new Float64Array(n * N), pool = new Int32Array(C).fill(-1);
  for (let i = order.length - 1; i >= 0; i--) { const c = order[i]; if (height[c] > 0 && down[c] === c && cells[c] >= 2) { pool[c] = sink.length * 5; sink.push(c); } }
  const lakes = new Float64Array(sink.length * 5); sink.forEach((c, i) => { const o = c * 3; lakes.set([node[o], node[o + 1], node[o + 2], cell * (.09 + .055 * Math.min(4.4, Math.sqrt(cells[c]) * .45)), W[c]], i * 5); });
  for (let r = 0; r < n; r++) {                                          // from the mouths upwards
    const c = cellOf[r], d = down[c], w1 = height[d] <= 0 ? 0 : W[d]; let k0 = M;
    const low = r * N, prof = level;
    const step = end[r] >= 2 ? 1 : 4; for (let k = 0; k <= M; k += step) { const o = at(r, k); rise[low + k] = ground(pts[o], pts[o + 1], pts[o + 2], 900) + out4[3] * .3; prof[low + k] = rise[low + k] - out4[3] * .3 - (2 + Math.min(20, out4[3] * .04)) * (main[r] < 0 ? .3 + .7 * smooth(0, 12, k) : 1); if (end[r] === 2) { const L = out4[0]; if (L < .5) { lie(S, cellAt(grid, pts[o], pts[o + 1], pts[o + 2]), pts[o], pts[o + 1], pts[o + 2], 100, out4); shore[low + k] = .6 + Math.max(0, out4[0] - .03) * S.cellM * .3 * .1; } out4[0] = L; } else if (out4[0] < .5) shore[low + k] = 1 + Math.max(0, out4[0] - .03) * S.cellM * .05;          // a river that only comes by the sea lies no higher there than a beach can climb
      if (end[r] === 2 && k0 === M && k > 2 && out4[0] < .12) k0 = k; if (end[r] === 3 && k && k0 === M && pool[d] >= 0 && shoreOf(lakes, pool[d], pts[o], pts[o + 1], pts[o + 2], 900) < -.12) k0 = k; if (step > 1 && k) for (let e = 1; e < step; e++) for (const a of [prof, rise, shore]) a[low + k - e] = a[low + k] + (a[low + k - step] - a[low + k]) * e / step; }
    mouth[r] = k0; W[c] = Math.max(W[c], w1); let run = W[c]; const w0 = W[c];
    for (let k = 0; k <= M; k++) { const t = Math.min(1, k / k0); run = Math.min(run, clamp(prof[low + k], w1, w0), w1 + (w0 - w1) * Math.min(1, (1 - t) * 2.2)); prof[low + k] = k === 0 ? w0 : t >= 1 ? w1 : run; if (k) prof[low + k] = Math.min(prof[low + k], prof[low + k - 1]); run = Math.min(run, prof[low + k]); }
    // ease the steps out of it; a mean of falling numbers still falls
    for (let round = 0; round < 3; round++) { let p = prof[low]; for (let k = 1; k < k0; k++) { const v = prof[low + k]; prof[low + k] = (p + 2 * v + prof[low + k + 1]) / 4; p = v; } }
    for (let k = 0; k <= M; k++) prof[low + k] = Math.min(prof[low + k], shore[low + k]);                   // near the sea it has come down, cliffs or not
  }
  // a little fall everywhere, so that water always knows its way
  for (const r of seq) { const fall = 2.5e-5 * len[r] / M, rest = end[r] >= 2 ? 0 : phi[next[r] * N + join[r]]; for (let k = 0; k <= M; k++) phi[r * N + k] = rest + fall * Math.max(0, mouth[r] - k); }
  for (const c of order) { const r = reachOf[c]; if (r < 0) continue; const m = main[r], q1 = km2[c] * RAIN, q0 = (km2[c] - own[c]) * RAIN, qm = m >= 0 ? km2[cellOf[m]] * RAIN : 0; for (let k = 0; k <= M; k++) { const t = k / M, all = q0 + (q1 - q0) * t; const h = halfWidth(m < 0 ? all : qm + (all - qm) * smooth(0, .3, t)); half[r * N + k] = end[r] === 2 ? h * (1 + 1.1 * smooth(5, 0, mouth[r] - k) * smooth(5, 25, h)) : h; }  /* a great river opens towards the sea */ }
  const R = { n, down, km2, reachOf, cellOf: Int32Array.from(cellOf), main, next, end, join, mouth, pts, len, half, level, node, sink: Int32Array.from(sink), lakes, crossings };
  // how many bends to a reach: by its width in rough steps, so that a little more water from far away moves nothing here
  R.waves = Float64Array.from({ length: n }, (_, r) => { const h = half[r * N + (M >> 1)], e = exact.log2(Math.max(h, 3)) + hash(cellOf[r], 3, 8); return len[r] / (25 * exact.pow(2, Math.floor(e) - hash(cellOf[r], 3, 8) + .5) * (.85 + .4 * hash(cellOf[r], 5, 2))); });
  R.pool = pool; const close = neighbours(n, pts, cell); settle(grid, S, R, height, close); const floor = floors(grid, S, R); agree(R, S, close, floor, phi); swing(S, R, close, floor);
  // the numbers `look` reads again and again, side by side: see VAL in land.js
  const D = R.data = new Float64Array(n * N * STRIDE), wide = R.wide = new Float64Array(n * N);
  for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) {
    const j = r * N + k, o = at(r, k), i = j * STRIDE, rough = Math.min(S.rough[cellOf[r]], S.rough[down[cellOf[r]]] + 400), steep = wall(rough), deep = Math.max(0, rise[j] - level[j]);
    D[i] = pts[o]; D[i + 1] = pts[o + 1]; D[i + 2] = pts[o + 2]; D[i + 3] = Math.max(clamp(floor[j] + deep / steep * 1.8 + 500, 1400, 3600), half[j] * 8 + R.amp[j] * 1.8 + 120); D[i + 4] = level[j]; D[i + 5] = half[j]; D[i + 6] = floor[j]; D[i + 7] = steep; D[i + 8] = end[r] === 2 ? 0 : 1;
  }
  // where one reach goes over into the next, both say the same
  for (let r = 0; r < n; r++) if (next[r] >= 0) { const a = (r * N + M) * STRIDE, b = (next[r] * N + join[r]) * STRIDE; for (let k = M - 6; k <= M; k++) for (const e of [3, 6, 7]) { const i = (r * N + k) * STRIDE + e, t = (k - M + 6) / 6; D[i] += (D[b + e] - D[a + e]) * t; } }
  carve(grid, S, { D, STRIDE, n, M }); R.again(); delete R.again; const still = new Uint8Array(n * N); for (let i = 0, on = R.spotOn; i < on.length; i += 3) if (on[i] >= 0) for (let k = Math.max(0, on[i + 1] - 1); k <= on[i + 1] && k < M; k++) { const j = on[i] * N + k; if (level[j] - level[j + 1] < .0125 * len[on[i]] / M) still[j] = 1; }          // where the water goes calmly past a place for a town
  for (let r = 0; r < n; r++) if (main[r] < 0) {
    const down_ = .16 * len[r] / M, base = r * N, plain = []; for (let k = 0; k <= M; k++) { const o = at(r, k); const g = ground(pts[o], pts[o + 1], pts[o + 2], 900); rise[base + k] = g + out4[3] * .3; plain.push(k > 8 ? g : g + (ground(pts[o], pts[o + 1], pts[o + 2], 100) - g) * smooth(9, 5, k)); }
    // a spring lies on the open slope and the water digs itself in by and by: a brook that began deep in the hill would stand in a ditch with a blunt end
    let own = Math.min(M, mouth[r]); for (const q of sides[r] || []) own = Math.min(own, join[q]);          // from where another stream comes in the level is not its own any more
    for (let k = own - 1; k >= 0; k--) { const j = base + k, least_ = level[j + 1] + 2.5e-5 * len[r] / M, most = still[j] ? .012 * len[r] / M : down_, t = Math.min(plain[k] - 1.5 - (level[j] > plain[k] - 1.5 ? 0 : 60 * smooth(1, 14, k) + 300 * smooth(6, 18, k)), level[j + 1] + most); level[j] = Math.max(least_, level[j] > plain[k] - 1.5 ? t : Math.min(level[j + 1] + most * (still[j] ? 1 : 1.3), Math.max(level[j], t))); D[j * STRIDE + 4] = level[j]; }
    // no valley there yet: 1 at the spring, 0 from where the water has dug itself in or a town has room
    for (let k = 0; k <= M; k++) { const j = base + k, i = j * STRIDE; D[i + 9] = Math.min(k ? D[i - STRIDE + 9] : 1, smooth(10, 1, k) * smooth(140, 50, floor[j]) * smooth(60, 15, plain[k] - level[j])); }
  }
  // how fast the level changes at each point: fall[2 j] seen from above it, fall[2 j + 1] from below; the harmonic mean keeps it from ever rising
  const fall = R.fall = new Float64Array(n * N * 2 + 2), mean = (a, b) => a < 0 && b < 0 ? 2 / (1 / a + 1 / b) : 0;
  for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) { const j = r * N + k, one = k ? level[j] - level[j - 1] : 0, two = k < M ? level[j + 1] - level[j] : 0; let a, b; if (k && k < M) a = b = mean(one, two); else if (!k) { const m = main[r], per = m < 0 ? 0 : len[r] / len[m]; b = m < 0 ? 0 : mean((level[m * N + M] - level[m * N + M - 1]) * per, two); a = 0; } else { const z = next[r]; b = 0; if (end[r] === 0 && z >= 0) { const per = len[r] / len[z]; a = mean(one, (level[z * N + 1] - level[z * N]) * per); } else a = 0; } fall[j * 2] = a; fall[j * 2 + 1] = b; }
  for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) { const j = r * N + k, i = j * STRIDE; wide[j] = (Math.max(D[i + 3], k < M ? D[i + STRIDE + 3] : 0) + 1.08 * len[r] / M + 40) * METRE; }
  index(grid, R); return R;
}
export const STRIDE = 10;

/** The shore of the lake at offset i of `lakes`: below 0 in the water, 1 = one radius away from it. How far out it lies depends on the direction from
 *  the middle alone, so a lake is one water, whatever its bays: no puddles beside it. scale: metres below which bays are left out, by and by. */
export function shoreOf(lakes, i, x, y, z, scale) {
  const r = lakes[i + 3], dx = x - lakes[i], dy = y - lakes[i + 1], dz = z - lakes[i + 2], l = Math.sqrt(dx * dx + dy * dy + dz * dz), d = l / r; if (d > 2.6) return 9; if (d < .05) return d - 1;
  const q = 1 / l, a = dx * q, b = dy * q, c = dz * q, X = lakes[i] / r, Y = lakes[i + 1] / r, Z = lakes[i + 2] / r, near = smooth(2.3, 1.1, d), m = r * R_M,      // longer one way than the other, each its own way; and what noise bends it is asked across the noise's own squares, or lakes would come out square
    ex = exact.sin(X * 12.3), ey = exact.sin(Y * 12.3 + 1), ez = exact.sin(Z * 12.3 + 2), t = (a * ex + b * ey + c * ez) ** 2 / (ex * ex + ey * ey + ez * ez + 1e-9), A = .74 * a + .57 * b - .36 * c, B = -.31 * a + .76 * b + .57 * c, C = .6 * a - .31 * b + .74 * c;
  let out = .5 * (.42 - t) + .33 * noise(X * 1.1 + A * 1.3, Y * 1.1 + B * 1.3, Z * 1.1 + C * 1.3) + .20 * noise(X * 2.7 + A * 2.9, Y * 2.7 + B * 2.9 + 4, Z * 2.7 + C * 2.9);
  if (near > 0) for (let f = 8, h = .07, k = 0; k < 3; k++, f *= 3, h *= .36) { const g = scale > 0 ? smooth(2, 5, m / f / scale) : 1; if (g <= 0) break; out += h * g * noise(X * f + A * f, Y * f + B * f, Z * f + C * f + k); }
  return d * (1 + near * out) - 1;
}

/** Pairs of reaches whose courses cross, ends that belong together apart. */
function crossed(n, pts, next, main, join, cell, fresh = null) {
  const B = cell * .11, SZ = 1 << 19, head = new Int32Array(SZ).fill(-1), after = new Int32Array(n * M), bad = new Map(), at = (r, k) => (r * PER + k + 1) * 3, slot = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & SZ - 1;
  // fresh: only these have moved since the last look, so only what touches one of them is looked at
  for (const moved of fresh ? [1, 0] : [1]) for (let r = 0; r < n; r++) if (!fresh || !!fresh[r] === !!moved) for (let k = 0; k < M; k++) {
    const id = r * M + k, a = at(r, k), x = (pts[a] + pts[a + 3]) / 2 / B, y = (pts[a + 1] + pts[a + 4]) / 2 / B, z = (pts[a + 2] + pts[a + 5]) / 2 / B, X = Math.floor(x - .5), Y = Math.floor(y - .5), Z = Math.floor(z - .5);
    for (let e = 0; e < 8; e++) for (let s = head[slot(X + (e & 1), Y + (e >> 1 & 1), Z + (e >> 2))]; s >= 0; s = after[s]) {
      const q = Math.floor(s / M), m = s - q * M; if (q === r && Math.abs(m - k) < 2) continue;
      if (cut(pts, at(q, m), a)) bad.set(Math.min(q, r) * 262144 + Math.max(q, r), [Math.min(q, r), Math.max(q, r)]);
    }
    if (moved) { const h = slot(Math.floor(x), Math.floor(y), Math.floor(z)); after[id] = head[h]; head[h] = id; }
  }
  return [...bad.values()];
}
const det = (P, a, b, c) => P[a] * (P[b + 1] * P[c + 2] - P[b + 2] * P[c + 1]) + P[a + 1] * (P[b + 2] * P[c] - P[b] * P[c + 2]) + P[a + 2] * (P[b] * P[c + 1] - P[b + 1] * P[c]);
/** Do the great-circle steps P[a..a+3] and P[b..b+3] cross? */
export const cut = (P, a, b) => det(P, a, a + 3, b) * det(P, a, a + 3, b + 3) < -1e-22 && det(P, b, b + 3, a) * det(P, b, b + 3, a + 3) < -1e-22;

/** Which of some places matter in each small square: pts x y z.. (stride), radius(i) around each. -> {start, list of offsets into pts} */
export function around(grid, centre, pts, stride, radius) {
  const N = grid.n * PATCH, big = new Grid4(grid, N), start = new Int32Array(6 * N * N + 1), p = [], q = [], stamp = new Int32Array(6 * N * N).fill(-1), stack = [], v = centre, size = Math.PI / 2 / N;
  for (let i = 0; i < pts.length; i += stride) { const own = radius(i); if (own <= 0 || !pts[i] && !pts[i + 1] && !pts[i + 2]) continue; const x = pts[i], y = pts[i + 1], z = pts[i + 2], s = big.at(x, y, z), reach = own + size * .76; stack.push(s); stamp[s] = i; while (stack.length) { const c = stack.pop(), o = c * 3, dx = v[o] - x, dy = v[o + 1] - y, dz = v[o + 2] - z; if (dx * dx + dy * dy + dz * dz > reach * reach) continue; p.push(c); q.push(i); start[c + 1]++; for (let e = 0; e < 4; e++) { const m = big.next(c, e); if (stamp[m] !== i) { stamp[m] = i; stack.push(m); } } } }
  for (let i = 0; i < 6 * N * N; i++) start[i + 1] += start[i]; const fill = start.slice(), list = new Int32Array(q.length); for (let i = 0; i < q.length; i++) list[fill[p[i]]++] = q[i]; return { start, list };
}

/** Which points of which rivers matter in each small square of the map (PATCH x PATCH of them to a cell). */
function index(grid, R) {
  const { n: g } = grid, N = g * PATCH, { pts, n, wide } = R, size = Math.PI / 2 / N, start = R.start = new Int32Array(6 * N * N + 1), centre = new Float64Array(6 * N * N * 3);
  { const tan = new Float64Array(N); for (let i = 0; i < N; i++) tan[i] = exact.tan((-1 + (i + .5) * 2 / N) * Math.PI / 4); const U = [[1, 0, 0, 0, 1, 0, 0, 0, 1], [-1, 0, 0, 0, -1, 0, 0, 0, 1], [0, 1, 0, -1, 0, 0, 0, 0, 1], [0, -1, 0, 1, 0, 0, 0, 0, 1], [0, 0, 1, 0, 1, 0, -1, 0, 0], [0, 0, -1, 0, 1, 0, 1, 0, 0]]; for (let f = 0, o = 0; f < 6; f++) for (let j = 0; j < N; j++) for (let i = 0; i < N; i++, o += 3) { const F = U[f], a = tan[i], b = tan[j], x = F[0] + F[3] * a + F[6] * b, y = F[1] + F[4] * a + F[7] * b, z = F[2] + F[5] * a + F[8] * b, l = 1 / Math.sqrt(x * x + y * y + z * z); centre[o] = x * l; centre[o + 1] = y * l; centre[o + 2] = z * l; } }
  // from every point outwards over the neighbouring squares
  R.centre = centre; const stamp = new Int32Array(6 * N * N).fill(-1), stack = [], big = new Grid4(grid, N);
  const pairsP = [], pairsJ = [];
  for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) {
    const o = (r * PER + k + 1) * 3, j = r * (M + 1) + k, x = pts[o], y = pts[o + 1], z = pts[o + 2], reach = wide[j] + size * .76; stack.length = 0; const s = big.at(x, y, z); stack.push(s); stamp[s] = j;
    while (stack.length) { const p = stack.pop(), q = p * 3, dx = centre[q] - x, dy = centre[q + 1] - y, dz = centre[q + 2] - z; if (dx * dx + dy * dy + dz * dz > reach * reach) continue; pairsP.push(p); pairsJ.push(j); start[p + 1]++; for (let e = 0; e < 4; e++) { const m = big.next(p, e); if (stamp[m] !== j) { stamp[m] = j; stack.push(m); } } }
  }
  for (let i = 0; i < 6 * N * N; i++) start[i + 1] += start[i]; const fill = start.slice(), list = R.list = new Int32Array(pairsJ.length); for (let i = 0; i < pairsJ.length; i++) list[fill[pairsP[i]]++] = pairsJ[i];
}
class Grid4 {                                                                    // the same cube, cut finer
  constructor(grid, N) { this.g = grid; this.N = N; this.K = N / grid.n; }
  at(x, y, z) { return patchAt(this.g, x, y, z); }
  next(p, e) { const N = this.N, f = Math.floor(p / (N * N)), j = Math.floor(p / N) % N, i = p % N, K = this.K; if (e === 0 && i < N - 1) return p + 1; if (e === 1 && i > 0) return p - 1; if (e === 2 && j < N - 1) return p + N; if (e === 3 && j > 0) return p - N;
    const a = -1 + (i + .5 + (e === 0) - (e === 1)) * 2 / N, b = -1 + (j + .5 + (e === 2) - (e === 3)) * 2 / N; dir(f, a, b, a3); return patchAt(this.g, a3[0], a3[1], a3[2]); }
}
import { dirs as dir, faceCoords } from '../grid.js';
/** The small square a direction is in. */
export function patchAt(grid, x, y, z) { const N = grid.n * PATCH, { f, a, b } = faceCoords(x, y, z); return f * N * N + clamp(Math.floor((b + 1) * N / 2), 0, N - 1) * N + clamp(Math.floor((a + 1) * N / 2), 0, N - 1); }

/** Points of different reaches less than a kilometre apart: a, b, metres. */
function neighbours(n, pts, cell) {
  const N = M + 1, far = 1000 * METRE, B = far * 2, SZ = 1 << 18, head = new Int32Array(SZ).fill(-1), after = new Int32Array(n * N), a = [], b = [], d = [], slot = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & SZ - 1;
  for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) {
    const j = r * N + k, o = (r * PER + k + 1) * 3, x = pts[o], y = pts[o + 1], z = pts[o + 2], X = Math.floor(x / B - .5), Y = Math.floor(y / B - .5), Z = Math.floor(z / B - .5); let last = -1;
    for (let e = 0; e < 8; e++) { const h = slot(X + (e & 1), Y + (e >> 1 & 1), Z + (e >> 2)); for (let s = head[h]; s >= 0; s = after[s]) { const q = s / N | 0; if (q === r) continue; const i = (s + q * 2 + 1) * 3, l = len3(pts[i] - x, pts[i + 1] - y, pts[i + 2] - z); if (l < far) { a.push(s); b.push(j); d.push(l * R_M); } } }
    const h = slot(Math.floor(x / B), Math.floor(y / B), Math.floor(z / B)); after[j] = head[h]; head[h] = j;
  }
  return { a: Int32Array.from(a), b: Int32Array.from(b), d: Float64Array.from(d) };
}
/** Are two points of different reaches near only because one reach goes over into the other? */
function family(R, a, b) { const N = M + 1, q = a / N | 0, r = b / N | 0, k = a % N, m = b % N; return R.next[q] === r && R.end[q] === 0 && M - k + m < 8 || R.next[r] === q && R.end[r] === 0 && M - m + k < 8; }

/** Half the width in metres of the level ground along a river: a brook in the hills has next to none, then the valley opens for a while. Wide where a town may stand. */
function floors(grid, S, R) {
  const { n, pts, half, cellOf, end } = R, N = M + 1, F = new Float64Array(n * N), q = 1 / S.cell;
  for (let r = 0; r < n; r++) { const rough = S.rough[cellOf[r]], open = 620 * (1 - smooth(8, 120, rough)) + 110 * (1 - smooth(120, 700, rough)); for (let k = 0; k <= M; k++) { const j = r * N + k, o = (r * PER + k + 1) * 3, x = pts[o] * q, y = pts[o + 1] * q, z = pts[o + 2] * q, v = clamp(.45 + .75 * noise(x * 2.3 + 5, y * 2.3, z * 2.3) + .4 * noise(x * 6.1, y * 6.1 + 5, z * 6.1), .04, 1.3); F[j] = half[j] * (1.3 + 3.2 * v) + (R.main[r] < 0 ? 5 + 11 * smooth(0, 9, k) : 16) + open * v * (R.main[r] < 0 ? smooth(0, 11, k) : 1); } }
  const on = R.spotOn; for (let i = 0; i < on.length; i += 3) if (on[i] >= 0) for (let e = -2; e <= 2; e++) { const k = on[i + 1] + e; if (k < 0 || k > M) continue; const j = on[i] * N + k, a = on[i] * N + Math.max(0, on[i + 1] - 2), b = on[i] * N + Math.min(M, on[i + 1] + 2), few = i % 9 ? 1 - .75 * smooth(.03, .10, (R.level[a] - R.level[b]) / (R.len[on[i]] * (b - a) / M)) : 1;          // few: on a steep brook only the first place of a cell gets its full terrace
    F[j] = Math.max(F[j], half[j] + few * (R.main[on[i]] < 0 ? smooth(0, 5, k) : 1) /* and none at a spring */ * (e ? Math.abs(e) > 1 ? 50 : 165 : 235) * (.9 + .25 * hash(i, e + 2, 6))); }
  return F;
}

/** Levels that go with each other. Water only falls, but nowhere like off a table; and no two streams lie so near and at such
 *  different heights that no ground could be between them. All of these say "this one at most so much above that one", so
 *  there is one highest answer below what the lie of the land gave, and it does not matter in which order it is found. */
function agree(R, S, close, F, phi) {
  const { n, pts, level, half, len, next, end, join, down, cellOf, pool, lakes, mouth } = R, N = M + 1, C = n * N, all = C + lakes.length / 5, from = new Int32Array(all + 1), P = [], Q = [], K = [], add = (a, b, w) => { P.push(a); Q.push(b); K.push(w); };       // level[b] <= level[a] + w
  const calm = new Uint8Array(C); for (let i = 0, on = R.spotOn; i < on.length; i += 3) if (on[i] >= 0 && F[on[i] * N + on[i + 1]] > 180 * (R.main[on[i]] < 0 ? smooth(0, 5, on[i + 1]) : 1)) for (let e = -1; e <= 0; e++) { const k = on[i + 1] + e; if (k >= 0 && k < M) calm[on[i] * N + k] = 1; }
  for (let r = 0; r < n; r++) {
    const step = len[r] / M; for (let k = 0; k < M; k++) { const j = r * N + k; add(j, j + 1, 0); add(j + 1, j, step * (calm[j] ? .012 : .01 + .225 / (1 + half[j] * half[j] / 16))); }
    if (end[r] < 2) { const j = r * N + M, z = next[r] * N + join[r]; add(j, z, 0); add(z, j, 0); } else if (end[r] === 3 && pool[down[cellOf[r]]] >= 0) { const z = C + pool[down[cellOf[r]]] / 5, k = r * N + mouth[r]; add(k, z, 0); add(z, k, 0); }
  }
  const slope = r => wall(S.rough[cellOf[r]]); for (let i = 0; i < close.a.length; i++) { const a = close.a[i], b = close.b[i]; if (family(R, a, b)) continue; const w = Math.min(slope(a / N | 0), slope(b / N | 0)) * .6 * Math.max(0, close.d[i] - 130 - Math.min(F[a], 400) - Math.min(F[b], 400)); add(a, b, w); add(b, a, w); }
  for (let i = 0; i < lakes.length; i += 5) for (let r = 0; r < n; r++) { const q = r * PER * 3 + 39; if (len3(pts[q] - lakes[i], pts[q + 1] - lakes[i + 1], pts[q + 2] - lakes[i + 2]) > lakes[i + 3] * 2.6 + len[r] * METRE) continue; for (let k = 0; k <= M; k++) { const o = (r * PER + k + 1) * 3, e = shoreOf(lakes, i, pts[o], pts[o + 1], pts[o + 2], 100); if (e > 1.4) continue; const j = r * N + k, w = wall(S.rough[cellOf[r]]) * .85 * Math.max(0, (e - .1) * lakes[i + 3] * R_M - 60 - Math.min(F[j], 400)); add(C + i / 5, j, w); add(j, C + i / 5, w); } }
  for (const a of P) from[a + 1]++; for (let i = 0; i < all; i++) from[i + 1] += from[i]; const fill = from.slice(), to = new Int32Array(P.length), w = new Float64Array(P.length); for (let i = 0; i < P.length; i++) { const e = fill[P[i]]++; to[e] = Q[i]; w[e] = K[i]; }
  const L = new Float64Array(all); L.set(level); for (let i = 0; i * 5 < lakes.length; i++) L[C + i] = lakes[i * 5 + 4]; const inLine = new Uint8Array(all).fill(1); let line = Array.from({ length: all }, (_, i) => i);
  while (line.length) { const later = []; for (const a of line) { inLine[a] = 0; const l = L[a]; for (let e = from[a]; e < from[a + 1]; e++) { const b = to[e]; if (l + w[e] < L[b]) { L[b] = l + w[e]; if (!inLine[b]) { inLine[b] = 1; later.push(b); } } } } line = later; }
  for (let j = 0; j < C; j++) level[j] = L[j] + phi[j]; for (let i = 0; i * 5 < lakes.length; i++) lakes[i * 5 + 4] = L[C + i];
}

/** How far each point of a course may swing without meeting another river; and the level ground beside it made wide enough for that. */
function swing(S, R, close, F) {
  const { n, pts, half, len, level, end, spotOn: on } = R, N = M + 1, amp = R.amp = new Float64Array(n * N), free = new Float64Array(n * N).fill(1e9);
  for (let i = 0; i < close.a.length; i++) { const a = close.a[i], b = close.b[i]; if (family(R, a, b)) continue; const d = close.d[i] - half[a] - half[b]; if (d < free[a]) free[a] = d; if (d < free[b]) free[b] = d; }
  for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) {
    const o = (r * PER + k + 1) * 3, j = r * N + k, a0 = Math.max(0, k - 1), z1 = Math.min(M, k + 1), slope = (level[r * N + a0] - level[r * N + z1]) / (len[r] * (z1 - a0) / M), wave = len[r] / R.waves[r];        // where the ground falls steeply water runs straight
    let round = 1e9; const a = k ? o - 3 : o, b = k < M ? o + 3 : o, pace = Math.min(1, len3(pts[b] - pts[a], pts[b + 1] - pts[a + 1], pts[b + 2] - pts[a + 2]) * 3 / (b - a) * R_M * M / len[r]);
    if (k && k < M) { const X = 2 * pts[o] - pts[o - 3] - pts[o + 3], Y = 2 * pts[o + 1] - pts[o - 2] - pts[o + 4], Z = 2 * pts[o + 2] - pts[o - 1] - pts[o + 5], d = len[r] / M; round = d * d / (Math.sqrt(X * X + Y * Y + Z * Z) * R_M + .01); }
    amp[j] = Math.max(0, Math.min(wave * pace * pace * .195, (free[j] - 120) * .22, round * .3, wave * .015 + .16 / (slope + .0008), wave * wave * pace * pace / (half[j] * 105))) * (1 - .3 * smooth(12, 34, half[j]));
  }
  for (let i = 0; i < on.length; i += 3) if (on[i] >= 0) for (let e = -1; e <= 1; e++) { const k = on[i + 1] + e; if (k >= 0 && k <= M) amp[on[i] * N + k] *= e ? .6 : .3; }      // calmly past a place for a town
  for (let j = 0; j < n * N; j++) F[j] = Math.max(F[j], amp[j] * 1.5 + half[j] + bankWide(half[j]) + 14);
}

/** Three places in every land cell where a town could stand: on a bank of the cell's own river (which may run a little outside it) near the middle, well apart, on ground that is kept level for them. */
function settle(grid, S, R, height, close) {
  const { C, xyz } = grid, { n, pts, half, level, len, mouth, cellOf } = R, K = 3, spot = R.spot = new Float64Array(C * K * 3), on = R.spotOn = new Float64Array(C * K * 3).fill(-1), risk = R.risk = new Uint8Array(C * K).fill(1), found = Array.from({ length: C }, () => null), cell = S.cell, near_ = new Float64Array(n * (M + 1)).fill(1e9);      // spotOn: reach, way along it 0..M, bank
  for (let r = 0; r < n; r++) for (let k = 1; k < (R.end[r] < 2 ? M : mouth[r] - 1); k++) { const o = (r * PER + k + 1) * 3, own = cellOf[r], c = len3(pts[o] - xyz[own * 3], pts[o + 1] - xyz[own * 3 + 1], pts[o + 2] - xyz[own * 3 + 2]) < .85 * cell ? own : cellAt(grid, pts[o], pts[o + 1], pts[o + 2]); if (height[c] > 0) (found[c] ||= []).push(r * (M + 1) + k); }
  const runs = Array.from({ length: C }, () => null); for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) { const o = (r * PER + k + 1) * 3; (runs[cellAt(grid, pts[o], pts[o + 1], pts[o + 2])] ||= []).push(r * (M + 1) + k); }      // all water that runs, to its very mouth
  for (let i = 0; i < close.a.length; i++) { const { a, b, d } = close; if (d[i] < near_[a[i]]) near_[a[i]] = d[i]; if (d[i] < near_[b[i]]) near_[b[i]] = d[i]; }
  const wet = p => { for (let i = 0; i < R.lakes.length; i += 5) if (p.x * R.lakes[i] + p.y * R.lakes[i + 1] + p.z * R.lakes[i + 2] > .99 && shoreOf(R.lakes, i, p.x, p.y, p.z, 100) < .3) return true; return false; };
  /** Dry places of a cell, the levellest first. */
  const dryAt = (c, cut) => {                            // cut: the valleys are in the relief already. Before that a place in the hills need only be dry
    const X = xyz[c * 3], Y = xyz[c * 3 + 1], Z = xyz[c * 3 + 2], quick = !cut && S.rough[c] >= 60, enough = cut ? 16 : 40, side = [...grid.nbr.subarray(c * 4, c * 4 + 4)], some = [];
    const by = [...new Set([c, ...side, ...side.flatMap(q => [...grid.nbr.subarray(q * 4, q * 4 + 4)])])].flatMap(q => runs[q] || []), reach = ((cut || quick ? 800 : 3600) + 310) * METRE;          // rivers round about: towards them the land is cut down, as steep as their valleys' walls
    for (let t = 0; t < 90 && some.length < enough; t++) {
      const h1 = hash(c, t, 71) - .5, h2 = hash(c, t, 72) - .5, h3 = hash(c, t, 73) - .5, s = cell * (.1 + t * .012), x0 = X + h1 * s, y0 = Y + h2 * s, z0 = Z + h3 * s, l = 1 / len3(x0, y0, z0), p = { x: x0 * l, y: y0 * l, z: z0 * l, t };
      lie(S, cellAt(grid, p.x, p.y, p.z), p.x, p.y, p.z, 200, out4); if (out4[0] < .2 && t < 80 || wet(p)) continue; const close = []; for (const j of by) { const a = (Math.floor(j / (M + 1)) * PER + j % (M + 1) + 1) * 3, x = p.x - pts[a], y = p.y - pts[a + 1], z = p.z - pts[a + 2]; if (x * x + y * y + z * z < reach * reach) close.push(j, a); }
      let lo = 1e9, hi = -1e9; for (let e = 0; e < 5; e++) {
        const q = [p.x, p.y, p.z]; if (e) q[e % 3] += (e > 2 ? 300 : -300) * METRE; let g = 0, steep = 0; if (!quick) { lie(S, cellAt(grid, ...q), ...q, 150, out4); slopes(S, q[0], q[1], q[2], s4); g = (out4[1] + s4[0] + gullies(q[0], q[1], q[2], s4[1], s4[2], s4[3], s4[4], s4[5], 200)) * Math.min(1, Math.max(0, out4[0]) * 4); steep = wall(out4[3]); }
        for (let i = 0; i < close.length; i += 2) { const a = close[i + 1], d = len3(q[0] - pts[a], q[1] - pts[a + 1], q[2] - pts[a + 2]) * R_M; if (!cut && !quick && d < 3600) g = Math.min(g, level[close[i]] + steep * d); if (d < 800) p.near = 3000; } lo = Math.min(lo, g); hi = Math.max(hi, g); }
      p.s = hi - lo + t * .5 + (p.near || 0) /* the terrace would lie across the brook */; some.push(p);
    }
    return some.sort((a, b) => a.s - b.s || a.t - b.t);
  };
  // once the valleys are cut into the hills, what was a level place may hang on a wall, and a terrace there would be a crater: such towns look for another
  R.again = () => { for (let c = 0; c < C; c++) { if (height[c] <= 0 || S.rough[c] < 60) continue; const i0 = c * K * 3, mine = [0, 3, 6].filter(e => on[i0 + e] < 0 && (e === 0 || spot[i0 + e] !== spot[i0])); if (!mine.length) continue;
    const put = [0, 3, 6].filter(e => !mine.includes(e)).map(e => { const o = (on[i0 + e] * PER + on[i0 + e + 1] + 1) * 3; return { x: pts[o], y: pts[o + 1], z: pts[o + 2] }; }), some = dryAt(c, true); for (const e of mine) for (const far of [1500, 1000, 800]) { const p = some.find(p => !put.some(q => len3(q.x - p.x, q.y - p.y, q.z - p.z) * R_M < far)); if (!p) continue; spot[i0 + e] = p.x; spot[i0 + e + 1] = p.y; spot[i0 + e + 2] = p.z; put.push(p); break; } } };
  for (let c = 0; c < C; c++) {
    if (height[c] <= 0) continue; const o = c * 3, X = xyz[o], Y = xyz[o + 1], Z = xyz[o + 2], put = [];
    const cand = (found[c] || []).map(j => {
      const r = Math.floor(j / (M + 1)), k = j % (M + 1), q = (r * PER + k + 1) * 3, x = pts[q], y = pts[q + 1], z = pts[q + 2], d = len3(x - X, y - Y, z - Z) / cell, slope = (level[j - 1] - level[j + 1]) / (len[r] * 2 / M);
      lie(S, cellAt(grid, x, y, z), x, y, z, 200, out4); const near = near_[j];
      return { j, r, k, x, y, z, slope, risk: near < 900 || out4[0] < .4 || half[j] > 9, s: d + 2 * smooth(.35, .10, out4[0]) + 1.2 * smooth(900, 250, near) + 1.5 * smooth(.01, .06, slope) + .7 * smooth(60, 500, out4[3]) + (k < 6 && R.main[r] < 0 ? 2 * (1 - k / 7) /* a brook that has only just begun is no place for a town */ : 0) + (R.end[r] === 1 && k > M - 4 ? .5 * (k - M + 4) : 0) /* not in the narrows where a side stream comes in */ };
    }).sort((a, b) => a.s - b.s || a.j - b.j);
    const byRiver = (far, any) => { for (const p of cand) { if (put.length === K) break; if (put.length && !any && (p.slope > .055 || p.k < 7 && R.main[p.r] < 0 || R.end[p.r] === 1 && p.k > M - 4) /* a second town finds more room on dry ground than by a steep brook or in the narrows where two meet */ || put.some(q => len3(q.x - p.x, q.y - p.y, q.z - p.z) * R_M < far) || wet(p)) continue; const i = c * K * 3 + put.length * 3, a = (p.r * PER + p.k + 1) * 3, tx = pts[a + 3] - pts[a - 3], ty = pts[a + 4] - pts[a - 2], tz = pts[a + 5] - pts[a - 1];
      const nx = p.y * tz - p.z * ty, ny = p.z * tx - p.x * tz, nz = p.x * ty - p.y * tx, side = (X - p.x) * nx + (Y - p.y) * ny + (Z - p.z) * nz >= 0 ? 1 : -1; on[i] = p.r; on[i + 1] = p.k; on[i + 2] = side; risk[i / 3] = p.risk ? 1 : 0; put.push(p); } }; byRiver(1700); byRiver(1000);
    // no river of its own: wherever it is dry, and of such places the levellest
    if (put.length < K) {
      const some = dryAt(c, false); const onDry = far => { for (const p of some) { if (put.length === K) break; if (put.some(q => len3(q.x - p.x, q.y - p.y, q.z - p.z) * R_M < far)) continue; const i = c * K * 3 + put.length * 3; spot[i] = p.x; spot[i + 1] = p.y; spot[i + 2] = p.z; put.push(p); } }; onDry(1700); onDry(1150); onDry(800); byRiver(1000, true); onDry(600);
      // an islet too small for all that: round about the first place, where the land lies highest above the sea
      if (put.length && put.length < K) { const p = put[0], h = Math.hypot(p.x, p.y) || 1, ring = []; some.length = 0;
        for (let t = 0; t < 24; t++) { const a = t * Math.PI / 6, d = (t < 12 ? 640 : 900) * METRE, u = exact.cos(a) * d, v = exact.sin(a) * d, x0 = p.x - p.y / h * u - p.x * p.z / h * v, y0 = p.y + p.x / h * u - p.y * p.z / h * v, z0 = p.z + h * v, l = 1 / len3(x0, y0, z0), q = { x: x0 * l, y: y0 * l, z: z0 * l, t }; lie(S, cellAt(grid, q.x, q.y, q.z), q.x, q.y, q.z, 200, out4); q.s = -out4[0]; if (out4[0] > 0 && !wet(q)) ring.push(q); }
        some.push(...ring.sort((a, b) => a.s - b.s || a.t - b.t)); onDry(600); }
    }
    for (let i = put.length; i < K; i++) for (let e = 0; e < 3; e++) { spot[(c * K + i) * 3 + e] = put.length ? [put[0].x, put[0].y, put[0].z][e] : xyz[o + e]; }
  }
}
