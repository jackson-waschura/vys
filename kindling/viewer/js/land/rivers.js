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
  for (let c = 0; c < C; c++) if (height[c] > 0 && down[c] !== c) { const o = c * 3, most = from[c] < 0 ? .6 : .48; let L = shoreAt(node[o], node[o + 1], node[o + 2]); for (let k = 0; k < 7 && L < most; k++) { const x = node[o], y = node[o + 1], z = node[o + 2], ex = -y, ey = x, el = cell * .07 / (Math.sqrt(ex * ex + ey * ey) || 1), nx = -z * x, ny = -z * y, nz = x * x + y * y, nl = cell * .07 / (len3(nx, ny, nz) || 1); let bx = x, by = y, bz = z; for (let a = 0; a < 8; a++) { const u = exact.cos(a * Math.PI / 4), v = exact.sin(a * Math.PI / 4), px = x + ex * el * u + nx * nl * v, py = y + ey * el * u + ny * nl * v, pz = z + nz * nl * v, q = shoreAt(px, py, pz); if (q > L) { L = q; bx = px; by = py; bz = pz; } } if (bx === x && by === y && bz === z) break; node[o] = bx; node[o + 1] = by; node[o + 2] = bz; } }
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
  const bold = new Uint8Array(n) /* where nothing else keeps two courses from crossing, one keeps closer to the shore, and at last may cut across a bay after all */, near3 = new Float64Array((M + 1) * 3), pts = new Float64Array(n * PER * 3), len = new Float64Array(n), T = new Float64Array(3), E = new Float64Array(3), at = (r, k) => (r * PER + k + 1) * 3, calm = new Float64Array(n).fill(1), chance = new Uint8Array(n) /* which of its possible ways a river wanders */, plain = new Uint8Array(n), led = new Uint8Array(n) /* ends in another river than its cell says, see `lead`; it may have been cut short more than once */;       // plain: a side stream that comes in at the very node
  for (let r = 0; r < n; r++) { const c = cellOf[r], d = down[c]; next[r] = reachOf[d]; end[r] = height[d] <= 0 ? 2 : d === down[d] ? 3 : from[d] === c ? 0 : 1; if (from[c] >= 0) main[r] = reachOf[from[c]]; }
  // two rivers that end in one cell of the sea do not end in one point of it
  const tip = new Float64Array(n * 3); for (let r = 0; r < n; r++) if (end[r] === 2) for (const t of [.22, .11, 0]) { const c = cellOf[r] * 3, d = down[cellOf[r]] * 3, p = [0, 1, 2].map(e => xyz[d + e] + (xyz[c + e] - xyz[d + e]) * t), l = 1 / len3(...p); for (let e = 0; e < 3; e++) tip[r * 3 + e] = p[e]; lie(S, cellAt(grid, p[0] * l, p[1] * l, p[2] * l), p[0] * l, p[1] * l, p[2] * l, 100, out4); if (out4[0] < -.12) break; }
  const wild = Float64Array.from(cellOf, c => 1.25 - .8 * smooth(60, 700, S.rough[c]));          // over plains water wanders, between mountains it cannot
  function lay(r) {
    if (led[r]) return hitch(r);
    const c = cellOf[r], d = down[c], f = from[c], a = c * 3; let b = d * 3, B = node, k0 = 0; if (end[r] === 2) { B = tip; b = r * 3; } const chord = len3(node[a] - B[b], node[a + 1] - B[b + 1], node[a + 2] - B[b + 2]);
    for (let e = 0; e < 3; e++) T[e] = f >= 0 ? (node[d * 3 + e] - node[f * 3 + e]) * .5 /* the very way in which the reach before comes in, or the two would not meet */ : B[b + e] - node[a + e];
    { const l = chord * (calm[r] < .1 ? .5 : 1) / (len3(T[0], T[1], T[2]) || 1); for (let e = 0; e < 3; e++) T[e] *= l; }
    if (end[r] === 0) { const g = down[d] * 3; for (let e = 0; e < 3; e++) E[e] = (node[g + e] - node[a + e]) * .5; const l = chord / (len3(E[0], E[1], E[2]) || 1); for (let e = 0; e < 3; e++) E[e] *= l; }
    else if (end[r] === 1) {
      // a side stream comes in from its own side, at a slant; a second one on that side a little further down
      const z = next[r], me = sideOf(d, a), side = Math.sign(me); let nth = 0; for (const m of feeds[d]) if (m !== c && m !== from[d]) { const o = Math.abs(sideOf(d, m * 3)); if (o > Math.abs(me) || o === Math.abs(me) && m < c) nth++; } join[r] = k0 = plain[r] ? 0 : Math.min(M - 8, 1 + nth * 4 + (hash(c, 7, 12) * 2.99 | 0)) /* well apart down the river: all in one place they were spokes of a wheel */; if (end[z] === 2) { let k = 0; while (k < k0) { const o = at(z, k + 2); if (shoreAt(pts[o], pts[o + 1], pts[o + 2]) < .15) break; k++; } join[r] = k0 = k; }          /* and on land, not beyond the mouth */ B = pts; b = at(z, k0); const o = at(z, k0 + 1), p = b;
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
        const h = 1 / (Math.sqrt(x * x + y * y) || 1), ex = -y * h, ey = x * h, nx = -z * ey, ny = z * ex, nz = x * ey - y * ex, gx = shoreAt(x + ex * D, y + ey * D, z) - shoreAt(x - ex * D, y - ey * D, z), gy = shoreAt(x + nx * D, y + ny * D, z + nz * D) - shoreAt(x - nx * D, y - ny * D, z - nz * D), g = Math.sqrt(gx * gx + gy * gy) || 1, q = Math.min(.12, (want + .05 - L) * .35) * cell / g; by[k * 3] = (ex * gx + nx * gy) * q; by[k * 3 + 1] = (ey * gx + ny * gy) * q; by[k * 3 + 2] = nz * gy * q;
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
  let fresh = null; const key = ([a, b]) => a * 262144 + b, known = new Set() /* pairs that cross whatever one does: they stop nothing elsewhere */; const sides = Array.from({ length: n }, () => null); for (let r = 0; r < n; r++) if (end[r] === 1) (sides[next[r]] ||= []).push(r);
  const gone = (a, b, A = pts, B = pts) => len3(A[a] - B[b], A[a + 1] - B[b + 1], A[a + 2] - B[b + 2]) * R_M;
  /** Lays a course along a line x y z x y z.., its points evenly spaced. -> metres along it at each point of the line */
  const thread = (r, Q) => {
    const c = Q.length / 3, s = [0]; for (let k = 1; k < c; k++) s.push(s[k - 1] + gone(k * 3 - 3, k * 3, Q, Q));
    for (let k = 1, i = 0; k <= M; k++) { const w = s[c - 1] * k / M, o = at(r, k); while (i < c - 2 && s[i + 1] < w) i++; const t = k === M ? 1 : (w - s[i]) / (s[i + 1] - s[i] || 1); let l = 0; for (let e = 0; e < 3; e++) { pts[o + e] = Q[i * 3 + e] + (Q[i * 3 + 3 + e] - Q[i * 3 + e]) * t; l += pts[o + e] ** 2; } l = 1 / Math.sqrt(l); for (let e = 0; e < 3; e++) pts[o + e] *= l; }
    len[r] = s[c - 1]; return s;
  };
  const tie = r => { const o = at(r, M), b = at(next[r], join[r]); for (let e = 0; e < 3; e++) pts[o + e] = pts[b + e]; };          // to the last digit the same place, or the two would seem to cross there
  /** Such a one as `lead` made keeps its course; only its two ends go along with what they hang on. Has the other been laid quite elsewhere since, it goes its own way again. */
  function hitch(r) {
    if (gone(at(r, M), at(next[r], join[r])) > 1000) { sides[next[r]] = (sides[next[r]] || []).filter(q => q !== r); [end[r], next[r], join[r]] = home.get(r); if (end[r] === 1) (sides[next[r]] ||= []).push(r); led[r] = 0; fresh[r] = 1; lay(r); return; }
    const o = at(r, 0), m = main[r] < 0 ? o : at(main[r], M), by = [0, 1, 2].map(e => pts[m + e] - pts[o + e]); for (let k = 0; k < 8; k++) for (let e = 0; e < 3; e++) pts[at(r, k) + e] += by[e] * (1 - k / 8);
    const p = at(r, M), b = at(next[r], join[r]), to = [0, 1, 2].map(e => pts[b + e] - pts[p + e]); for (let k = M - 5; k < M; k++) for (let e = 0; e < 3; e++) pts[at(r, k) + e] += to[e] * (k - M + 6) / 6; tie(r);
  }
  /** Two that cross whatever one does, because one goes to a mouth beyond the other: then the lesser ends in the greater, there. */
  const home = new Map(), lead = (a, b) => {          // home: where those went before
    const below = (r, q) => { for (; q >= 0; q = end[q] < 2 ? next[q] : -1) if (q === r) return true; return false; }, may = (r, q) => r !== q && end[r] > 0 && led[r] < 6 && !below(r, q), less = km2[cellOf[a]] < km2[cellOf[b]] || km2[cellOf[a]] === km2[cellOf[b]] && cellOf[a] > cellOf[b], [r, q] = less ? [a, b] : [b, a], one = may(r, q) ? [r, q] : may(q, r) ? [q, r] : null; if (!one) return false;
    const [x, y] = one; for (let k = 0; k < M; k++) for (let i = 0; i < M; i++) if (cut(pts, at(x, k), at(y, i))) { const Q = []; for (let e = 0; e <= k; e++) { const o = at(x, e); Q.push(pts[o], pts[o + 1], pts[o + 2]); } const j = Math.min(M - 1, i + 1), o = at(y, j); for (let e = Q.length - 3; e > 3; e -= 3) { const f = (a, b, A, B) => [0, 1, 2].map(d => B[b + d] - A[a + d]), u = f(e - 3, e, Q, Q), v = f(e, o, Q, pts); if (u[0] * v[0] + u[1] * v[1] + u[2] * v[2] > .4 * len3(...u) * len3(...v)) break; Q.length = e; } /* and does not turn back for it */ Q.push(pts[o], pts[o + 1], pts[o + 2]); thread(x, Q); if (!led[x]) home.set(x, [end[x], next[x], join[x]]); if (end[x] === 1) sides[next[x]] = sides[next[x]].filter(r => r !== x); end[x] = 1; next[x] = y; join[x] = j; tie(x); led[x]++; (sides[y] ||= []).push(x); return true; }
    return false;
  };
  const relaid = () => { for (let r = 0; r < n; r++) if (fresh[r]) { lay(r); for (const q of sides[r] || []) fresh[q] = 1; } for (let r = 0; r < n; r++) if (led[r]) hitch(r); };          // mouths first, so a side stream comes after the river it joins
  // Two side streams of one river that cross will be one before they get there (`gather`), and so will a stream and the river it goes to: nothing is drawn straight for that. alone: those for whom that did not help
  const alone = new Uint8Array(n), soon = (a, b) => end[a] === 1 && !alone[a] && !alone[b] && (next[a] === b || main[next[a]] === b || end[b] === 1 && next[a] === next[b]), mild = new Uint8Array(n) /* those of whom that is so */, tangles = fresh => crossed(n, pts, next, main, join, cell, fresh).filter(([a, b]) => { if (!soon(a, b) && !soon(b, a)) return true; mild[a] = mild[b] = 1; return false; });
  const settled = calm.slice(), untangle = first => { fresh = first ? null : mild; settled.set(calm); for (let round = 0; round < 36; round++) {
    const bad = tangles(fresh); known.clear(); if (!bad.length) break; if (round === 35) for (const p of bad) known.add(key(p)); if (round > 18 && bad.some(([a, b]) => lead(a, b))) { fresh = new Uint8Array(n); for (const p of bad) for (const r of p) if (led[r]) for (const q of sides[r] || []) fresh[q] = 1; relaid(); for (const p of bad) for (const r of p) fresh[r] = 1; continue; } fresh = new Uint8Array(n); const moved = new Set(), loose = new Set();
    for (const pair of bad) {                            // the lesser of the two gives way, the greater only when that has not helped
      const less = km2[cellOf[pair[0]]] < km2[cellOf[pair[1]]] ? 0 : 1; fresh[pair[0]] = fresh[pair[1]] = 1; if (round < 5) { chance[pair[less]]++; continue; }          // first another way of wandering, and only then a straighter one
      for (const r of round % 3 < 2 ? [pair[less]] : pair) { calm[r] = round < 8 ? calm[r] * .3 : Math.min(calm[r], round < 11 ? 0 : -1); if (round > 7) for (const c of [cellOf[r], down[cellOf[r]]]) for (let q = -1; q < (round > 13 ? 4 : 0); q++) loose.add(q < 0 ? c : nbr[c * 4 + q]); if (round > 15 && end[r] === 1) plain[r] = 1; } if (round === 7 || round === 11 || round === 18) for (const r of pair) bold[r]++;
    }
    for (const c of loose) if (height[c] > 0) { moved.add(c); const back = round < 14 ? .3 : .6; const o = c * 3; for (let e = 0; e < 3; e++) node[o + e] += ((round < 17 ? plainly : xyz)[o + e] - node[o + e]) * back; const l = 1 / len3(node[o], node[o + 1], node[o + 2]); for (let e = 0; e < 3; e++) node[o + e] *= l; }        // and the last resort: the net less and less bent there, until every river runs from the middle of its cell to the middle of the next
    if (moved.size) for (let r = 0; r < n; r++) { const c = cellOf[r], d = down[c]; if (moved.has(c) || moved.has(d) || from[c] >= 0 && moved.has(from[c]) || moved.has(down[d]) || from[d] >= 0 && moved.has(from[d])) fresh[r] = 1; }
    kin(); relaid();
  } };
  // ---- two streams that come near each other become one ----
  // Nearly all rivers that ran side by side, and nearly all that crossed, were side streams of one river, coming down to it from cells beside each other. So every side stream is followed down its own bed,
  // and where it first comes near a greater one on its way to the same river, or near that river itself, it turns into it and ends there. What is kept is a part of a drawing in which nothing crossed; new is only the last bend.
  // Mouths first, and of the side streams of one river the greater first: so each finds what it may run into already in its place. Only streams of one and the same river are asked, so nothing far away has a say in it.
  const NEAR = 780, LAST = 1700, LEAST = 1500, streams = Array.from({ length: n }, () => []); let seq = []; const flow = [], sort = () => { seq = []; const done = new Uint8Array(n); for (let r0 = 0; r0 < n; r0++) { const way = []; for (let r = r0; r >= 0 && !done[r]; r = end[r] < 2 ? next[r] : -1) { done[r] = 1; way.push(r); } while (way.length) seq.push(way.pop()); } }; sort();          // seq: every reach after the one it runs into, which its number alone does not say
  const into = new Float64Array(3);
  /** The place of reach q nearest to x y z: metres, which step of it, how far along that. */
  const nearest = (q, x, y, z, out) => { let best = 1e9; for (let i = 0; i < M; i++) { const a = at(q, i), ex = pts[a + 3] - pts[a], ey = pts[a + 4] - pts[a + 1], ez = pts[a + 5] - pts[a + 2], t = clamp(((x - pts[a]) * ex + (y - pts[a + 1]) * ey + (z - pts[a + 2]) * ez) / (ex * ex + ey * ey + ez * ez || 1e-30), 0, 1), dx = x - pts[a] - ex * t, dy = y - pts[a + 1] - ey * t, dz = z - pts[a + 2] - ez * t, d = dx * dx + dy * dy + dz * dz; if (d < best) { best = d; out[1] = i; out[2] = t; } } return out[0] = Math.sqrt(best) * R_M; };
  let prior = null, goes = null, kept = null; const N1 = M + 1, gather = last => {
    flow.length = 0; for (const l of streams) l.length = 0;
    const pts0 = pts.slice(), next0 = next.slice(), join0 = join.slice(), len0 = len.slice(), stay = new Uint8Array(n), cutAt = new Float64Array(n), W = [], P = [], Q = [], FINE = 4;
    for (let r = 0; r < n; r++) if (end[r] < 2) streams[next[r]].push(r); const size = r => km2[cellOf[r]]; for (const l of streams) l.sort((a, b) => end[a] - end[b] || size(b) - size(a) || cellOf[a] - cellOf[b]);
    for (let r = 0; r < n; r++) if (end[r] >= 2) flow.push(r); for (let i = 0; i < flow.length; i++) flow.push(...streams[flow[i]]);
    const turn = r => {
      let z = next0[r], j = join0[r]; W.length = P.length = 0; for (let k = 0; k <= M; k++) { const o = at(r, k); W.push(pts0[o], pts0[o + 1], pts0[o + 2]); }
      const all = []; const add = q => { if (q >= 0 && q !== r && !all.includes(q)) all.push(q); };
      while (cutAt[z] && j > cutAt[z]) { for (let k = j + 1; k <= M; k++) { const o = at(z, k); W.push(pts0[o], pts0[o + 1], pts0[o + 2]); } add(z); add(next[z]); j = join0[z]; z = next0[z]; }          // its river ends sooner now: on in the bed that one has left
      const w = W.length / 3; for (let k = 0; k < w - 1; k++) for (let q = 0; q < FINE; q++) { const t = q / FINE, p1 = k * 3, p0 = k ? p1 - 3 : p1, p2 = p1 + 3, p3 = k + 2 < w ? p1 + 6 : p2; for (let e = 0; e < 3; e++) P.push(W[p1 + e] + .5 * t * (W[p2 + e] - W[p0 + e] + t * (2 * W[p0 + e] - 5 * W[p1 + e] + 4 * W[p2 + e] - W[p3 + e] + t * (3 * (W[p1 + e] - W[p2 + e]) + W[p3 + e] - W[p0 + e])))); } P.push(W[w * 3 - 3], W[w * 3 - 2], W[w * 3 - 1]);
      const m = P.length / 3, s = [0]; for (let k = 1; k < m; k++) s.push(s[k - 1] + gone(k * 3 - 3, k * 3, P, P)); const whole = s[m - 1], fed = all.length ? z : -1; add(z); add(main[z]); const own = all.length;
      for (const q of streams[next0[r]]) { if (q === r) break; add(q); add(main[q]); }
      const tries = new Map(), idle = all.map(() => 0); for (let from = 1; ; ) { let hit = -1, to = -1, on = 0, dist = 0; if (!stay[r]) for (let k = from; k < m - 1 && hit < 0; k++) {
        if (s[k] < LEAST) continue; const rest = whole - s[k]; let best = 1e9;
        for (let e = 0; e < all.length; e++) {
          const q = all[e]; if (idle[e] > s[k] || tries.get(q) > 8) continue; const mine = e < own && rest < LAST && fed < 0; /* to the very place it goes to anyway: only where it would come in too flat, along the bank */ if (mine && rest < 200) continue; const d = nearest(q, P[k * 3], P[k * 3 + 1], P[k * 3 + 2], into); idle[e] = s[k] + d - NEAR; /* so far on it cannot be near */ if (d >= best || d > (mine ? rest * .4 : rest < LAST ? 330 + (NEAR - 330) * rest / LAST : NEAR)) continue;
          const a = at(q, into[1]), l = len3(P[k * 3 + 3] - P[k * 3 - 3], P[k * 3 + 4] - P[k * 3 - 2], P[k * 3 + 5] - P[k * 3 - 1]) * gone(a, a + 3) / R_M || 1; if (((P[k * 3 + 3] - P[k * 3 - 3]) * (pts[a + 3] - pts[a]) + (P[k * 3 + 4] - P[k * 3 - 2]) * (pts[a + 4] - pts[a + 1]) + (P[k * 3 + 5] - P[k * 3 - 1]) * (pts[a + 5] - pts[a + 2])) / l < -.5) continue;          // that one runs the other way
          best = d; hit = k; to = q; on = into[1] + into[2]; dist = d;
        }
      }
      if (hit < 0) { if (z === next0[r] && !cutAt[z]) return false; if (z === next0[r]) { /* the same place of a river that ends sooner */ const o = at(z, j); nearest(z, pts0[o], pts0[o + 1], pts0[o + 2], into); join[r] = clamp(Math.ceil(into[1] + into[2] - .2), 1, M - 1); const b = at(z, join[r]); for (let k = M - 5; k <= M; k++) { const p = at(r, k), t = (k - M + 6) / 6; for (let e = 0; e < 3; e++) pts[p + e] += (pts[b + e] - pts0[o + e]) * t; } tie(r); return true; } hit = m - 1; to = z; const o = (m - 1) * 3; dist = nearest(z, P[o], P[o + 1], P[o + 2], into); on = into[1] + into[2]; }
      // where it comes in: as far down the greater one as it has to go across, not in the sea, nor beyond the end
      const pick = to; const form = (tries.get(pick) || 0) % 3; let i = form === 0 ? Math.ceil(on + dist * 1.1 / (len[to] / M)) : form === 1 ? Math.round(on + dist * .3 / (len[to] / M)) : Math.floor(on); if (i >= M && end[to] === 0) { i = clamp(Math.ceil((i - M) * len[to] / len[next[to]]), 0, M - 1); to = next[to]; } i = clamp(i, form && main[to] >= 0 ? 0 : 1, M - 1); while (i > 0 && i < M - 1 && gone(at(to, i - 1), at(to, i)) > 1.8 * len[to] / M) i++; /* not at the end of a step so long that its bend swings out */ if (end[to] === 2) while (i > 1 && shoreAt(pts[at(to, i)], pts[at(to, i) + 1], pts[at(to, i) + 2]) < .15) i--;
      const b = at(to, i), h = hit * 3, X = pts[b], Y = pts[b + 1], Z = pts[b + 2], ax = P[h] - X, ay = P[h + 1] - Y, az = P[h + 2] - Z, L = len3(ax, ay, az), bow = form ? .45 : 1; const b0 = i ? b - 3 : at(main[to], M - 1); let tx = pts[b + 3] - pts[b0], ty = pts[b + 4] - pts[b0 + 1], tz = pts[b + 5] - pts[b0 + 2]; const tl = 1 / len3(tx, ty, tz); tx *= tl; ty *= tl; tz *= tl;
      const nx = Y * tz - Z * ty, ny = Z * tx - X * tz, nz = X * ty - Y * tx, side = ax * nx + ay * ny + az * nz < 0 ? 1 : -1, g = Math.min(h, m * 3 - 6), gx = P[g + 3] - P[g - 3], gy = P[g + 4] - P[g - 2], gz = P[g + 5] - P[g - 1], gl = L * bow / (len3(gx, gy, gz) || 1), E = [(tx * .6 + nx * side * .8) * L * bow, (ty * .6 + ny * side * .8) * L * bow, (tz * .6 + nz * side * .8) * L * bow], G = [gx * gl, gy * gl, gz * gl];
      Q.length = 0; for (let k = 0; k < h; k++) Q.push(P[k]);
      for (let k = 0; k <= 8; k++) { const t = k / 8, t2 = t * t, t3 = t2 * t; for (let e = 0; e < 3; e++) Q.push(P[h + e] * (2 * t3 - 3 * t2 + 1) + G[e] * (t3 - 2 * t2 + t) + pts[b + e] * (3 * t2 - 2 * t3) + E[e] * (t3 - t2)); }
      const S_ = thread(r, Q), c = S_.length;
      // that bend may not lead over any of the others: where it would, those two do not meet here
      if (to !== z || hit < m - 1) { let over = false; for (const q of all.includes(to) ? [r, ...all] : [r, ...all, to]) { if (over) break; for (let k = Math.max(0, Math.floor(S_[hit] / S_[c - 1] * M) - 1); k < M && !over; k++) { const o = at(r, k); for (let i = 0; i < (q === r ? k - 1 : M); i++) if (cut(pts, o, at(q, i))) { over = true; break; } } } for (let k = c - 2; k > hit && !over; k--) { const rest = S_[c - 1] - S_[k]; if (rest > 180) for (const q of [to, main[to]]) if (q >= 0 && nearest(q, Q[k * 3], Q[k * 3 + 1], Q[k * 3 + 2], into) < rest * .3) over = true; /* nor along the bank */ } if (over) { for (let k = 0; k <= M; k++) for (let e = 0, o = at(r, k); e < 3; e++) pts[o + e] = pts0[o + e]; len[r] = len0[r]; tries.set(pick, (tries.get(pick) || 0) + 1); from = hit + (form === 2 && tries.get(pick) < 9 ? 2 : 0); continue; } }
      next[r] = to; join[r] = i; tie(r); cutAt[r] = hit / FINE; return true; }
    };
    // what fails is tried again with those staying as they were, but only on the rivers concerned: no other has a say in it
    const mouthOf = new Int32Array(n); for (const r of flow) mouthOf[r] = end[r] >= 2 ? r : mouthOf[next[r]]; goes = mouthOf; kept = stay; let redo = null;
    // so too when all is laid once more because of some: rivers that lie as they did the last time turn in as they did
    if (prior) { redo = new Set(prior.bad.flat().flatMap(r => [mouthOf[r], prior.of[r]])); for (let r = 0; r < n; r++) if (prior.stay[r]) redo.add(mouthOf[r]).add(prior.of[r]); const [before, , nexts, joins] = prior.was; for (const r of flow) { let same = next[r] === nexts[r] && join[r] === joins[r]; for (let i = at(r, 0), z = i + N1 * 3; same && i < z; i++) same = pts[i] === before[i]; if (!same) redo.add(mouthOf[r]).add(prior.of[r]); /* it may have been another river's */ }
      for (const r of flow) if (!redo.has(mouthOf[r])) { const o = at(r, 0); pts.set(prior.now[0].subarray(o, o + N1 * 3), o); len[r] = prior.now[1][r]; next[r] = prior.now[2][r]; join[r] = prior.now[3][r]; } }
    for (let e = 0; ; e++) {
      const moved = redo ? new Uint8Array(n) : mild.slice(); for (const r of flow) if (!redo || redo.has(mouthOf[r])) { cutAt[r] = 0; if (redo) moved[r] = 1; } for (const r of flow) if (end[r] === 1 && (!redo || redo.has(mouthOf[r])) && turn(r)) moved[r] = 1; const bad = crossed(n, pts, next, main, join, cell, moved); if (!bad.length || e > (last ? 6 : 0)) { sort(); shut(); return bad; }
      for (const p of bad) for (const r of p) { stay[r] = 1; if (e > 1) for (const q of streams[r]) stay[q] = 1; if (e > 2 && next0[r] >= 0) stay[next0[r]] = 1; } if (e > 4) for (const p of bad) for (const r of p) for (const q of [next0[r], main[next0[r]]]) if (q >= 0) for (const m of streams[q]) stay[m] = 1; redo = new Set(bad.flat().map(r => mouthOf[r]));
      for (const r of flow) if (redo.has(mouthOf[r])) { const o = at(r, 0) - 3; pts.set(pts0.subarray(o, o + PER * 3), o); next[r] = next0[r]; join[r] = join0[r]; len[r] = len0[r]; }
    }
  };
  /** Where a course was pushed from the shore its points may lie in a heap, and one step go back over the last: such a point goes to the middle between the two beside it. */
  const iron = (some = seq) => {
    for (const r of some) for (let t = 0, some = true; t < 6 && some; t++) { some = false; for (let k = 1; k < M; k++) {
      const o = at(r, k), back = (a, b, c) => (pts[b] - pts[a]) * (pts[c] - pts[b]) + (pts[b + 1] - pts[a + 1]) * (pts[c + 1] - pts[b + 1]) + (pts[b + 2] - pts[a + 2]) * (pts[c + 2] - pts[b + 2]) < 0; if (!back(o - 3, o, o + 3) && !(k === 1 && main[r] >= 0 && gone(o - 3, o) < 60 && back(at(main[r], M - 1), o - 3, o) && gone(o, o + 3) > gone(o - 3, o) * 1.5)) continue;
      some = true; mild[r] = 1; let l = 0; for (let e = 0; e < 3; e++) { pts[o + e] = (pts[o + e - 3] + pts[o + e + 3]) / 2; l += pts[o + e] ** 2; } l = 1 / Math.sqrt(l); for (let e = 0; e < 3; e++) pts[o + e] *= l; } }
    for (const r of some) if (end[r] === 1) tie(r);
  };
  const shut = () => { sides.fill(null); for (let r = 0; r < n; r++) if (end[r] === 1) (sides[next[r]] ||= []).push(r); };
  // ---- and what does not meet keeps its distance ----
  // Whatever else runs closer than that to another river, or to a stream that ends elsewhere, is pushed aside, the greater less than the lesser, a little at a time and the more the closer; never so far at once that one could come to lie beyond the other.
  const APART = 780, spread = () => {
    const N = M + 1, held = new Uint8Array(n), rest = (r, k) => len[r] * (1 - k / M), meets = (r, k, q) => end[r] === 1 && rest(r, k) < 2600 && (q === next[r] || q === main[next[r]] || q === next[next[r]]), family = (r, k, q, i) => end[r] === 0 && next[r] === q && (rest(r, k) + len[q] - rest(q, i) < 3000);
    const near = neighbours(n, pts, Math.sqrt(APART * APART + 330 * 330) /* so far apart may be two points, half a step before and behind the narrowest place */), pairs = []; for (let e = 0; e < near.a.length; e++) { const a = near.a[e], b = near.b[e], r = a / N | 0, q = b / N | 0, k = a % N, i = b % N; if (family(r, k, q, i) || family(q, i, r, k) || meets(r, k, q) || meets(q, i, r) || end[r] === 1 && end[q] === 1 && (next[r] === next[q] || next[r] === main[next[q]] || next[q] === main[next[r]]) && rest(r, k) < 2600 && rest(q, i) < 2600) continue; pairs.push(a, b); }
    // a river that turns sharply right at the node, where one reach goes over into the next: that no reach can see by itself
    const sharp = [], bent = new Uint8Array(n), turned = (a, o, b) => ((pts[o] - pts[a]) * (pts[b] - pts[o]) + (pts[o + 1] - pts[a + 1]) * (pts[b + 1] - pts[o + 1]) + (pts[o + 2] - pts[a + 2]) * (pts[b + 2] - pts[o + 2])) * R_M * R_M / (gone(a, o) * gone(o, b) || 1);
    for (const far of [420, 150]) for (let r = 0; r < n; r++) { if (end[r] !== 0 || bent[r]) continue; const z = next[r], o = at(z, 0); let i = 1, j = 1; while (i < M >> 1 && gone(at(r, M - i), o) < far) i++; while (j < M >> 1 && gone(at(z, j), o) < far) j++; const a = at(r, M - i), b = at(z, j); if (turned(a, o, b) < -.3) { bent[r] = 1; sharp.push([z * N * 3, o, a, b, r, z]); } }
    if (!pairs.length && !sharp.length) return near; const was = pts.slice(), by = new Float64Array(n * N * 3), some = new Uint8Array(n), moved = new Uint8Array(n);
    const step = (a, b) => {                              // point a away from the steps on either side of point b
      const r = a / N | 0, q = b / N | 0, i = b % N, o = at(r, a % N); let best = 1e9, X = 0, Y = 0, Z = 0, m = 0, u = 0; for (let e = Math.max(0, i - 1); e < Math.min(M, i + 1); e++) { const p = at(q, e), ex = pts[p + 3] - pts[p], ey = pts[p + 4] - pts[p + 1], ez = pts[p + 5] - pts[p + 2], t = clamp(((pts[o] - pts[p]) * ex + (pts[o + 1] - pts[p + 1]) * ey + (pts[o + 2] - pts[p + 2]) * ez) / (ex * ex + ey * ey + ez * ez || 1e-30), 0, 1), dx = pts[o] - pts[p] - ex * t, dy = pts[o + 1] - pts[p + 1] - ey * t, dz = pts[o + 2] - pts[p + 2] - ez * t, d = len3(dx, dy, dz); if (d < best) { best = d; X = dx; Y = dy; Z = dz; m = e; u = t; } }
      const d = best * R_M; if (d >= APART || d < 1) return; const g = Math.min(.32 * (APART - d) / d, .44), wa = Math.sqrt(km2[cellOf[r]]), wb = Math.sqrt(km2[cellOf[q]]), f = wb / (wa + wb), A = a * 3, B = (q * N + m) * 3, add = (o, f) => { const l = len3(X, Y, Z) * Math.abs(f), was = len3(by[o], by[o + 1], by[o + 2]); if (l <= was) return; by[o] = X * f; by[o + 1] = Y * f; by[o + 2] = Z * f; };          // the strongest push counts, or many points close together would push harder than few
      add(A, g * f); add(B, -g * (1 - f) * (1 - u)); add(B + 3, -g * (1 - f) * u); some[r] = some[q] = 1;
    };
    for (let e = 0; e < 4; e++) {
      for (let round = 0; round < 35; round++) {                 // the sharp turns take longest
        if (round > 13 && !sharp.some(([, o, a, b, r, z]) => !held[r] && !held[z] && turned(a, o, b) < -.3)) break; if (round > 13) some.fill(0); by.fill(0); if (round < 14) for (let i = 0; i < pairs.length; i += 2) { const a = pairs[i], b = pairs[i + 1]; if (held[a / N | 0] || held[b / N | 0]) continue; step(a, b); step(b, a); }
        for (const [c, o, a, b, r, z] of sharp) { if (held[r] || held[z] || turned(a, o, b) > (round > 13 ? -.3 : .3)) continue; some[r] = some[z] = 1; for (let e = 0; e < 3; e++) by[c + e] += ((pts[a + e] + pts[b + e]) / 2 - pts[o + e]) * .2; }
        const live = seq.filter(r => some[r] || next[r] >= 0 && some[next[r]] || main[r] >= 0 && some[main[r]]); for (const r of live) moved[r] = 1;
        const knot = () => { for (const r of live) if (held[r]) by.fill(0, r * N * 3, (r * N + N) * 3); for (const last of [0, 1]) for (const r of live) { if (end[r] === 1 !== !!last) continue; const o = (r * N + M) * 3, z = (next[r] * N + join[r]) * 3; for (let e = 0; e < 3; e++) if (end[r] >= 2) by[o + e] = 0; else if (end[r] === 1) by[o + e] = by[z + e]; else by[o + e] = by[z + e] = Math.abs(by[o + e]) > Math.abs(by[z + e]) ? by[o + e] : by[z + e]; if (end[r] === 0 && (held[r] || held[next[r]])) for (let e = 0; e < 3; e++) by[o + e] = by[z + e] = 0; if (end[r] === 0) { const f = Math.min(1, (bent[r] ? .035 : .012) * Math.min(len[r], len[next[r]]) * METRE / (len3(by[o], by[o + 1], by[o + 2]) || 1)); for (let e = 0; e < 3; e++) by[z + e] = by[o + e] *= f; } } };          // a node of short reaches moves less, or they would be bent out of shape
        for (let t = 0; t < 3; t++) { knot(); for (const r of live) if (!held[r]) for (let e = 0; e < 3; e++) { let p = by[r * N * 3 + e]; for (let k = 1; k < M; k++) { const i = (r * N + k) * 3 + e, v = by[i]; by[i] = (p + 2 * v + by[i + 3]) / 4; p = v; } } }
        for (const r of live) if (!held[r]) for (const way of [3, -3]) for (let k = 0, i = (r * N + (way > 0 ? 0 : M)) * 3; k < M - 1; k++, i += way) { const j = i + way, X = by[i] - by[j], Y = by[i + 1] - by[j + 1], Z = by[i + 2] - by[j + 2], d = len3(X, Y, Z), most = .03 * len[r] / M * METRE; if (d <= most || len3(by[j], by[j + 1], by[j + 2]) >= len3(by[i], by[i + 1], by[i + 2])) continue; const f = 1 - most / d; by[j] += X * f; by[j + 1] += Y * f; by[j + 2] += Z * f; }          // and takes what is next to it along
        knot();
        for (const r of live) if (end[r] === 1 && !held[r]) for (let k = M - 1; k > 0; k--) {          // by its mouth a stream goes along with the river beside it
          const o = at(r, k); let best = 1000, q = -1; for (const z of [next[r], main[next[r]]]) if (z >= 0) { const d = nearest(z, pts[o], pts[o + 1], pts[o + 2], into); if (d < best) { best = d; q = (z * N + into[1]) * 3; } } if (q < 0) break; const g = smooth(1000, 350, best) * smooth(0, M / 2, k) /* but a short one, near it all the way, is not torn from its spring */; nearest(q / 3 / N | 0, pts[o], pts[o + 1], pts[o + 2], into); for (let e = 0; e < 3; e++) { const i = (r * N + k) * 3 + e; by[i] += (by[q + e] + (by[q + 3 + e] - by[q + e]) * into[2] - by[i]) * g; }
        }
        for (const r of live) for (let k = 0; k <= M; k++) { const i = (r * N + k) * 3, o = at(r, k); if (!by[i] && !by[i + 1] && !by[i + 2]) continue; const x = pts[o] + by[i], y = pts[o + 1] + by[i + 1], z = pts[o + 2] + by[i + 2], l = 1 / len3(x, y, z); pts[o] = x * l; pts[o + 1] = y * l; pts[o + 2] = z * l; }
      }
      for (const r of seq) if (end[r] === 1) tie(r); const bad = crossed(n, pts, next, main, join, cell, moved).filter(p => !known.has(key(p))); if (!bad.length) break;
      pts.set(was); if (e === 3) return near; for (const p of bad) for (const r of p) { held[r] = 1; if (next[r] >= 0) held[next[r]] = 1; if (main[r] >= 0) held[main[r]] = 1; }
    }
    for (let r = 0; r < n; r++) { let L = 0; for (let k = 1; k <= M; k++) { const p = at(r, k); L += len3(pts[p] - pts[p - 3], pts[p + 1] - pts[p - 2], pts[p + 2] - pts[p - 1]); } len[r] = L * R_M; }
    return near;
  };
  // ---- and what is drawn is a curve ----
  // Until here a river was looked at as straight steps; but where its points are a kilometre apart the curve through them leaves those by tens of metres, and a small stream beside it can lie between the two.
  // So at last the curves themselves are looked at, wherever two come near, and where they do cross: a spur, where a river turns back at a node, is cut off; a brook begins only below the place; or it ends there, coming in from its own side.
  const FINE = 6, BACK = -.3 /* a turn of 107 degrees */, mend = near => {
    ghosts(); const lines = new Map(), halves = new Map(), box = new Float64Array(12);
    /** The curve through step k of reach r (or all of it), as `along` draws it, without its bends: worked out when it is first asked for. */
    const curve = (r, only = -1) => { let l = lines.get(r); if (!l) lines.set(r, l = new Float64Array((M * FINE + 1) * 3)); for (let k = only < 0 ? 0 : only; k <= (only < 0 ? M - 1 : only); k++) { if (l[(k * FINE + 1) * 3] || l[(k * FINE + 1) * 3 + 1]) continue; const o = at(r, k); for (let i = 0; i <= FINE; i++) { const t = i / FINE, t2 = t * t, t3 = t2 * t, a = -.5 * t3 + t2 - .5 * t, b = 1.5 * t3 - 2.5 * t2 + 1, c = -1.5 * t3 + 2 * t2 + .5 * t, d = .5 * t3 - .5 * t2; for (let e = 0; e < 3; e++) l[(k * FINE + i) * 3 + e] = pts[o - 3 + e] * a + pts[o + e] * b + pts[o + 3 + e] * c + pts[o + 6 + e] * d; } } return l; };
    /** Of each step of a reach's curve its middle, and how far it can be from there to any place on it; at last the same of the whole. */
    const middle = r => { let m = halves.get(r); if (m) return m; halves.set(r, m = new Float64Array(M * 4 + 4)); for (let k = 0; k < M; k++) { const i = at(r, k), j = i + 3; for (let e = 0; e < 3; e++) m[k * 4 + e] = (pts[i + e] + pts[j + e]) / 2; m[k * 4 + 3] = len3(pts[j] - pts[i], pts[j + 1] - pts[i + 1], pts[j + 2] - pts[i + 2]) * .7; } const c = M >> 1; let far = 0; for (let k = 0; k < M; k++) far = Math.max(far, len3(m[k * 4] - m[c * 4], m[k * 4 + 1] - m[c * 4 + 1], m[k * 4 + 2] - m[c * 4 + 2]) + m[k * 4 + 3]); m.set(m.subarray(c * 4, c * 4 + 3), M * 4); m[M * 4 + 3] = far; return m; };
    /** Does the way turn back at either end of step k? Only there can a curve cross itself within a step, or the one after. */
    const hooked = (r, k) => { for (let i = 0; i < 3; i++) { const o = at(r, k - 1 + i); if (k - 1 + i > 0 && k - 1 + i <= M && (pts[o] - pts[o - 3]) * (pts[o + 3] - pts[o]) + (pts[o + 1] - pts[o - 2]) * (pts[o + 4] - pts[o + 1]) + (pts[o + 2] - pts[o - 1]) * (pts[o + 5] - pts[o + 2]) < 0) return true; } return !k; };
    /** Where the curves of two reaches cross: [way along a, way along b] in points of `curve`, or null. The last 50 m of a side stream are not looked at: there it turns into its river. */
    const meet = (a, b) => {
      const ea = end[a] === 1 ? Math.floor(M * FINE * (1 - 50 / len[a])) : M * FINE, eb = end[b] === 1 ? Math.floor(M * FINE * (1 - 50 / len[b])) : M * FINE, X = middle(a), Y = middle(b);
      if ((X[M * 4] - Y[M * 4]) ** 2 + (X[M * 4 + 1] - Y[M * 4 + 1]) ** 2 + (X[M * 4 + 2] - Y[M * 4 + 2]) ** 2 > (X[M * 4 + 3] + Y[M * 4 + 3]) ** 2) return null;
      for (let k = 0; k < M; k++) { const x = X[k * 4], y = X[k * 4 + 1], z = X[k * 4 + 2], h = X[k * 4 + 3], W = M * 4; if ((x - Y[W]) ** 2 + (y - Y[W + 1]) ** 2 + (z - Y[W + 2]) ** 2 > (h + Y[W + 3]) ** 2) continue; for (let q = 0, m = 0; q < M; q++, m += 4) { if (a === b && (q > k || q > k - 2 && !hooked(a, k))) break; const dx = x - Y[m], dy = y - Y[m + 1], dz = z - Y[m + 2], d = h + Y[m + 3]; if (dx * dx + dy * dy + dz * dz > d * d) continue; const A = curve(a, k), B = curve(b, q); for (let i = k * FINE; i < Math.min(ea, (k + 1) * FINE); i++) { for (let e = 0; e < 6; e++) box[e] = A[i * 3 + e]; for (let j = q * FINE; j < Math.min(eb, (q + 1) * FINE); j++) { if (a === b && j > i - 2) break; for (let e = 0; e < 6; e++) box[6 + e] = B[j * 3 + e]; if (cut(box, 0, 6)) return [i, j]; } } } }
      return null;
    };
    const line = (r, a, b) => Array.from(pts.subarray(at(r, a), at(r, b) + 3)), dot = (P, a, Q, b, S, c) => { let v = 0, l = 0, m = 0; for (let e = 0; e < 3; e++) { const x = Q[b + e] - P[a + e], y = S[c + e] - Q[b + e]; v += x * y; l += x * x; m += y * y; } return v / (Math.sqrt(l * m) || 1); };
    /** The end of side stream q goes along with the place it ends at, and so do those that end in q just there. */
    const follow = (q, touched) => { const o = at(q, M), b = at(next[q], join[q]), by = [0, 1, 2].map(e => pts[b + e] - pts[o + e]); for (let k = M - 5; k < M; k++) for (let e = 0; e < 3; e++) pts[at(q, k) + e] += by[e] * (k - M + 6) / 6; tie(q); touched.add(q); for (const m of sides[q] || []) if (join[m] > M - 6) follow(m, touched); };
    /** Lays r along Q, of which its old point k was the point now(k), and brings the streams that end in it to where that now is. */
    const again = (r, Q, now, touched) => { pts.set(Q.slice(0, 3), at(r, 0)); const s = thread(r, Q), whole = s[s.length - 1]; touched.add(r); for (const q of sides[r] || []) { join[q] = clamp(Math.round(s[clamp(now(join[q]), 0, s.length - 1)] / whole * M), 1, M - 1); follow(q, touched); } };
    const spur = (r, touched, round = .1) => {
      const z = next[r]; let best = 2400, I = -1, J = 0; for (let i = 0, a = 0; i < M - 2 && a < 1200; i++, a += gone(at(r, M - i), at(r, M - i + 1))) for (let j = 1, b = gone(at(z, 0), at(z, 1)); j < M - 1 && (j < 2 || b < 1500); j++, b += gone(at(z, j - 1), at(z, j))) if (i + j > 1 && a + b < best && dot(pts, at(r, M - i - 1), pts, at(r, M - i), pts, at(z, j)) > round && dot(pts, at(r, M - i), pts, at(z, j), pts, at(z, j + 1)) > round) { best = a + b; I = i; J = j; }
      if (I < 0) return false; const P = line(r, 0, M - I), Q = [...line(r, M - I, M - I), ...line(z, J, M)]; again(r, P, k => k, touched); again(z, Q, k => k - J + 1, touched); return true;
    };
    /** Where a course turns back on itself the way out and back again is left out. */
    const trim = (r, touched) => {
      for (let t = 0; t < 4; t++) {
        let k = 1; for (let o = at(r, 1); k < M; k++, o += 3) if ((pts[o] - pts[o - 3]) * (pts[o + 3] - pts[o]) + (pts[o + 1] - pts[o - 2]) * (pts[o + 4] - pts[o + 1]) + (pts[o + 2] - pts[o - 1]) * (pts[o + 5] - pts[o + 2]) < 0) break; if (k === M) return;
        let best = 1500, A = -1, B = 0; for (let a = k - 1; a >= 0; a--) for (let b = k + 1; b <= M; b++) { const l = (b - a) * len[r] / M; if (l >= best) break; if ((!a || dot(pts, at(r, a - 1), pts, at(r, a), pts, at(r, b)) > .2) && (b === M || dot(pts, at(r, a), pts, at(r, b), pts, at(r, b + 1)) > .2)) { best = l; A = a; B = b; break; } }
        if (A < 0 || A === 0 && B === M) return iron([r]); again(r, [...line(r, 0, A), ...line(r, B, M)], k => k <= A ? k : Math.max(A, k - B + A + 1), touched);
      }
    };
    const behead = (r, i, touched, more) => { const k = Math.floor(i / FINE) + 1 + more; if (main[r] >= 0 || k > M - 3 || gone(at(r, k), at(r, M)) < 350) return false; again(r, line(r, k, M), e => e - k, touched); return true; };
    /** r ends in z, at the first point below the place where they cross; its last stretch is drawn from its own side, ever closer to that river's curve. */
    const enter = (r, i, z, j, touched, J = clamp(Math.ceil(j / FINE + .3), 1, M - 1)) => {
      for (let q = z; q >= 0; q = end[q] < 2 ? next[q] : -1) if (q === r) return false; if (next[r] === z) J = Math.min(J, join[r]); if (end[r] !== 1 || !J) return false; const Z = curve(z);
      for (let k = Math.floor(i / FINE); k > 1; k--) {
        const o = at(r, k); let best = 1e9, f = 0; for (let e = 0; e < J * FINE; e++) { const d = gone(o, e * 3, pts, Z); if (d < best) { best = d; f = e; } } let way = 0; for (let e = f; e < J * FINE; e++) way += gone(e * 3, e * 3 + 3, Z, Z); if (best < Math.min(150, way * .3)) continue;
        const Q = line(r, 0, k), a = f * 3, off = [0, 1, 2].map(e => pts[o + e] - Z[a + e]); for (let e = f + 2; e < J * FINE; e += 2) for (let c = 0; c < 3; c++) Q.push(Z[e * 3 + c] + off[c] * (1 - (e - f) / (J * FINE - f))); const b = at(z, J); Q.push(pts[b], pts[b + 1], pts[b + 2]);
        const old = next[r]; again(r, Q, k => k, touched); if (old !== z) { sides[old] = sides[old].filter(q => q !== r); (sides[z] ||= []).push(r); } next[r] = z; join[r] = J; tie(r); return true;
      }
      return false;
    };
    /** Does side stream r come in so flat that it lies on the bank of its river, where that sways a little? */
    const flat = r => {
      const z = next[r], J = join[r]; if (end[r] !== 1 || !J) return null; const wide = halfWidth(km2[cellOf[z]] * RAIN);
      for (let rest = Math.min(600, len[r] * .9); rest > Math.max(120, 40 + 9 * wide); rest -= 40) { const u = M * (1 - rest / len[r]), k = Math.floor(u), o = at(r, k), f = u - k, px = pts[o] + (pts[o + 3] - pts[o]) * f, py = pts[o + 1] + (pts[o + 4] - pts[o + 1]) * f, pz = pts[o + 2] + (pts[o + 5] - pts[o + 2]) * f, most = Math.min(45, .1 * rest + 14) + .6 * wide; for (let q = Math.max(0, J - Math.ceil(600 / (len[z] / M))); q < J; q++) { const p = at(z, q), h = gone(p, p + 3) * .7 + most; if (((pts[p] + pts[p + 3]) / 2 - px) ** 2 + ((pts[p + 1] + pts[p + 4]) / 2 - py) ** 2 + ((pts[p + 2] + pts[p + 5]) / 2 - pz) ** 2 > (h * METRE) ** 2) continue; const Z = curve(z, q); for (let i = 0, s = q * FINE * 3; i < FINE; i++, s += 3) { const x = Z[s + 3] - Z[s], y = Z[s + 4] - Z[s + 1], w = Z[s + 5] - Z[s + 2], X = px - Z[s], Y = py - Z[s + 1], W = pz - Z[s + 2], f = clamp((X * x + Y * y + W * w) / (x * x + y * y + w * w || 1e-30), 0, 1); if (len3(X - x * f, Y - y * f, W - w * f) * R_M < most) return [Math.floor(u * FINE), q * FINE + i, J]; } } }
      return null;
    };
    const turned = new Set(); for (let r = 0; r < n; r++) trim(r, turned); if (turned.size) { ghosts(); lines.clear(); halves.clear(); }
    let last = -1; const look = new Set(); for (let e = 0; e < near.a.length; e++) { const a = near.a[e], b = near.b[e], r = a / N1 | 0, q = b / N1 | 0, key = Math.min(r, q) * 262144 + Math.max(r, q); if (key !== last) look.add(last = key); } for (let r = 0; r < n; r++) { look.add(r * 262144 + r); if (end[r] < 2) look.add(Math.min(r, next[r]) * 262144 + Math.max(r, next[r])); }
    const crossing = []; for (const p of look) { const a = Math.floor(p / 262144), b = p % 262144; if (meet(a, b) || next[a] === b && flat(a) || next[b] === a && flat(b)) crossing.push([a, b]); } crossing.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    const beside = new Map(); for (const p of look) { const a = Math.floor(p / 262144), b = p % 262144; (beside.get(a) || beside.set(a, []).get(a)).push(b); (beside.get(b) || beside.set(b, []).get(b)).push(a); }
    /** Changes some courses, and changes them back unless all is well then: nothing crosses that did not, nothing comes in flat, and it is `fine`. */
    const tried = (way, fine = () => true) => {
      const was = [pts, len, next, join].map(l => l.slice()), kept = sides.map(l => l && l.slice()), touched = new Set(); let good = way(touched);
      if (good) { ghosts(); for (const r of touched) for (const q of [r, main[r], next[r], ...(sides[r] || [])]) lines.delete(q), halves.delete(q); const seen = new Set(); for (const r of touched) for (const q of [r, main[r], next[r], ...(sides[r] || []), ...(beside.get(r) || []), ...(beside.get(next[r]) || [])]) if (q >= 0) { const key = Math.min(r, q) * 262144 + Math.max(r, q); if (!seen.has(key)) { seen.add(key); if (meet(r, q)) good = false; } if (flat(r)) good = false; } if (good && fine(touched)) return true; }
      [pts, len, next, join].forEach((l, i) => l.set(was[i])); kept.forEach((l, i) => { sides[i] = l; }); lines.clear(); halves.clear(); return false;
    };
    for (const [a, b] of crossing) {
      const less = km2[cellOf[a]] < km2[cellOf[b]] || km2[cellOf[a]] === km2[cellOf[b]] && cellOf[a] > cellOf[b], ways = [];
      const node = a === b ? [a, main[a]] : end[a] === 0 && next[a] === b ? [a] : end[b] === 0 && next[b] === a ? [b] : null; if (a === b) ways.push(t => { iron([a]); t.add(a); return true; }); if (node) { for (const r of node) if (r >= 0 && end[r] === 0) ways.push(t => spur(r, t)); }
      else for (const [r, z, i, j] of less ? [[a, b, 0, 1], [b, a, 1, 0]] : [[b, a, 1, 0], [a, b, 0, 1]]) ways.push(...[0, 2, 5].map(more => (t, c) => behead(r, c[i], t, more)), (t, c) => enter(r, c[i], z, c[j], t, c[2]));
      for (const way of ways) {
        const f = next[a] === b ? flat(a) : null, g = f || next[b] !== a ? null : flat(b), c = meet(a, b) || f || g && [g[1], g[0], g[2]]; if (!c || tried(t => way(t, c))) break;
      }
    }
    // ---- no river turns back beside itself ----
    // On its way over a node a course sways aside, by kilometres; where a short reach turns within less than that, the line beside it runs backwards for a while, as the inner rail of a bend tighter than the track is wide,
    // and there was a spike: two streams, seen from above, which end in a stump. And where points pushed from a bay lie in a heap before one long step, the curve through them swings back over itself. So that is left out, or its points are set evenly.
    const cr = [0, 0, 0, 0, 0, 0, 0, 0, 0], on = (r, u, i) => { const k = Math.min(M - 1, Math.floor(u)), t = u - k, t2 = t * t, t3 = t2 * t, o = at(r, k), a = -.5 * t3 + t2 - .5 * t, b = 1.5 * t3 - 2.5 * t2 + 1, c = -1.5 * t3 + 2 * t2 + .5 * t, d = .5 * t3 - .5 * t2; for (let e = 0; e < 3; e++) cr[i + e] = pts[o - 3 + e] * a + pts[o + e] * b + pts[o + 3 + e] * c + pts[o + 6 + e] * d; };
    /** How sharply reach r turns at u, 1 straight on .. -1 straight back: `far` metres back against as many on, more for a wide river. */
    const sharpAt = (r, u) => { const far = Math.max(45, 6 * halfWidth(km2[cellOf[r]] * RAIN)), by = far * M / len[r]; let z = r, v = u - by; if (v < 0) { if ((z = main[r]) < 0) return 1; v = Math.max(0, M + v * len[r] / len[z]); } on(z, v, 0); on(r, u, 3); z = r; v = u + by; if (v > M) { if (end[r] !== 0) return 1; z = next[r]; v = (v - M) * len[r] / len[z]; } on(z, Math.min(M, v), 6); return dot(cr, 0, cr, 3, cr, 6); };
    const worst = r => { const uneven = k => { const p = gone(at(r, k - 1), at(r, k)), q = gone(at(r, k), at(r, k + 1)); return p > q * 4 || q > p * 4; }; let w = 1, U = 0; for (let k = 0; k <= M; k++) if (sharpAt(r, k) < .5 || uneven(k)) for (let e = -8; e <= 8; e++) { const u = k + e / 8; if (u < 0 || u > M) continue; const v = sharpAt(r, u); if (v < w) { w = v; U = u; } } return [w, U]; };
    const hooks = []; for (let r = 0; r < n; r++) if (worst(r)[0] < BACK) hooks.push(r);
    for (const r of hooks) {
      const [w, u] = worst(r); if (w >= BACK) continue; const low = q => { let l = .1; for (let k = 0; k < M * 4; k++) { const o = at(q, k >> 2), t = k % 4 / 4, p = e => pts[o + e] + (pts[o + 3 + e] - pts[o + e]) * t; l = Math.min(l, shoreAt(p(0), p(1), p(2))); } return l; }, dry = new Map([r, main[r], next[r]].filter(q => q >= 0).map(q => [q, low(q)])), fine = t => { let good = worst(r)[0] > Math.max(BACK, w + .1); for (const q of t) if (worst(q)[0] < BACK || dry.has(q) && end[q] < 2 && low(q) < dry.get(q) - .1) good = false; return good; };
      const ways = [t => { again(r, line(r, 0, M), k => k, t); return true; }]; for (const round of [.6, .1]) { if (end[r] === 0 && u > M / 2) ways.push(t => spur(r, t, round)); if (main[r] >= 0 && u < M / 2) ways.push(t => spur(main[r], t, round)); } ways.push(t => { trim(r, t); return t.size > 0; });
      ways.some(way => tried(way, fine));
    }
    if (crossing.length || turned.size || hooks.length) { sort(); shut(); }
  };
  // What had to be drawn straight for that may wander again wherever nothing is in its way after all
  const relay = () => { kin(); relaid(); };
  const loosen = () => { const again = new Uint8Array(n); for (let t = 1; t < 4; t++) {
    const was = calm.slice(), old = chance.slice(); fresh = new Uint8Array(n); let some = 0; for (let r = 0; r < n; r++) { again[r] = calm[r] < .6 && calm[r] !== settled[r] ? 1 : 0; if (again[r]) { calm[r] = t < 3 ? .9 : .6; chance[r] = old[r] + t; fresh[r] = 1; some++; } } if (!some) break; const moved = new Uint8Array(n); relay();
    for (let e = 0; ; e++) { for (let r = 0; r < n; r++) moved[r] |= fresh[r]; const bad = tangles(moved).filter(p => !known.has(key(p))); if (!bad.length) break; fresh = new Uint8Array(n); const of = new Set(bad.flat()); for (const r of [...of]) if (!again[r]) for (const q of [next[r], main[r]]) if (q >= 0) of.add(q); /* what comes in there has moved with it */ for (let r = 0; r < n; r++) if (again[r] && (e > 7 || of.has(r))) { calm[r] = was[r]; chance[r] = old[r]; again[r] = 0; fresh[r] = 1; } if (e > 8) break; relay(); }
  }
  };
  for (let e = 0; e < 5; e++) {
    untangle(e === 0); loosen(); sort(); iron(); const was = [pts, len, next, join].map(a => a.slice()); const bad = gather(e === 4); if (!bad.length) break; if (e === 4) { for (const p of bad) known.add(key(p)); break; }
    prior = { was, bad, of: goes, stay: kept, now: [pts, len, next, join].map(a => a.slice()) }; [pts, len, next, join].forEach((a, i) => a.set(was[i])); sort(); shut(); if (e > 2) alone.fill(1); for (const p of bad) for (const r of p) { alone[r] = mild[r] = 1; if (e) for (const q of streams[r]) alone[q] = 1; }
  }
  const left = crossed(n, pts, next, main, join, cell); known.clear(); for (const p of left) known.add(key(p));
  mend(spread());
  if (known.size) { known.clear(); for (const p of crossed(n, pts, next, main, join, cell)) known.add(key(p)); }
  ghosts();
  // how high above the bottom of the country's great valleys a stream runs, in shares of a cell: a spring far up its slope, a great river at the very bottom. By size in rough steps, so that a little more water from far away moves nothing here
  const above = new Float32Array(n * 2), highUp = km => km <= 0 ? .44 : .6 / (1 + 1.1 * Math.sqrt(exact.pow(2, Math.round(2 * exact.log2(km / cellKm)) / 2))), cellKm = (S.cellM / 1000) ** 2; for (let r = 0; r < n; r++) { above[r * 2 + 1] = highUp(km2[cellOf[r]]); above[r * 2] = main[r] >= 0 ? highUp(km2[cellOf[main[r]]]) : .44; }
  for (const r of seq) if (end[r] >= 2) above[r * 2 + 1] = Math.min(above[r * 2 + 1], .05); else if (end[r] === 1) above[r * 2 + 1] = Math.min(above[r * 2 + 1], above[next[r] * 2] + (above[next[r] * 2 + 1] - above[next[r] * 2]) * join[r] / M + .02);         // to the sea, a lake or a greater river it comes down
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
  for (const r of seq) {                                                 // from the mouths upwards; what comes in further up, by another stream, comes down to the water there
    const c = cellOf[r], d = down[c], w1 = height[d] <= 0 ? 0 : next[r] >= 0 && next[r] !== reachOf[d] ? level[next[r] * N + join[r]] : W[d]; let k0 = M;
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
  // the water of a stream that comes in further up than its cell says is in the river from there on
  const brought = new Float64Array(n), guests = new Map(); for (let i = n - 1; i >= 0; i--) { const r = seq[i], z = next[r]; if (end[r] !== 1 || z === reachOf[down[cellOf[r]]]) continue; const q = km2[cellOf[r]] + brought[r]; brought[z] += q; if (!guests.has(z)) guests.set(z, []); guests.get(z).push([join[r], q * RAIN]); }
  for (const c of order) { const r = reachOf[c]; if (r < 0) continue; const m = main[r], q1 = km2[c] * RAIN, q0 = (km2[c] - own[c]) * RAIN, qm = m >= 0 ? (km2[cellOf[m]] + brought[m]) * RAIN : 0; for (let k = 0; k <= M; k++) { const t = k / M; let all = q0 + (q1 - q0) * t; for (const [j, q] of guests.get(r) || []) all += q * smooth(j - 1, Math.min(M, j + 3 + 7 * Math.min(1, q / (q1 + 1e-9))), k) /* the more it brings, the longer the river takes to grow as wide */; const h = halfWidth(m < 0 ? all : qm + (all - qm) * smooth(0, .3, t)); half[r * N + k] = end[r] === 2 ? h * (1 + 1.1 * smooth(5, 0, mouth[r] - k) * smooth(5, 25, h)) : h; }  /* a great river opens towards the sea */ }
  const R = { n, down, km2, reachOf, cellOf: Int32Array.from(cellOf), main, next, end, join, mouth, pts, len, half, level, node, sink: Int32Array.from(sink), lakes, crossings: known.size };
  // how many bends to a reach: by its width in rough steps, so that a little more water from far away moves nothing here
  R.waves = Float64Array.from({ length: n }, (_, r) => { const h = half[r * N + (M >> 1)], e = exact.log2(Math.max(h, 3)) + hash(cellOf[r], 3, 8); return len[r] / (25 * exact.pow(2, Math.floor(e) - hash(cellOf[r], 3, 8) + .5) * (.85 + .4 * hash(cellOf[r], 5, 2))); });
  R.pool = pool; const close = neighbours(n, pts); settle(grid, S, R, height, close); const floor = floors(grid, S, R); agree(R, S, close, floor, phi); swing(S, R, close, floor);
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
    for (let k = own - 1; k >= 0; k--) { const j = base + k, least_ = level[j + 1] + 2.5e-5 * len[r] / M, most = still[j] ? .012 * len[r] / M : down_, t = Math.min(plain[k] - 1.5 - (level[j] > plain[k] - 1.5 ? 0 : 60 * smooth(1, 14, k) + 300 * smooth(6, 18, k)), level[j + 1] + most); const top = Math.max(level[j], shore[j]) /* and by the sea no higher than before, or it ran along the beach on a wall */; level[j] = Math.max(least_, Math.min(top, level[j] > plain[k] - 1.5 ? t : Math.min(level[j + 1] + most * (still[j] ? 1 : 1.3), Math.max(level[j], t)))); D[j * STRIDE + 4] = level[j]; }
    // no valley there yet: 1 at the spring, 0 from where the water has dug itself in or a town has room
    for (let k = 0; k <= M; k++) { const j = base + k, i = j * STRIDE; D[i + 9] = Math.min(k ? D[i - STRIDE + 9] : 1, smooth(10, 1, k) * smooth(140, 50, floor[j]) * smooth(60, 15, plain[k] - level[j]) * smooth(30, 4, level[j] - plain[k]) /* nor where the water stands above the slope, for the ground beyond the spring lies lower than that further on: with nothing to hold it up it ran along a wall of hundreds of metres */); }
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
  let some = n; if (fresh) { some = 0; for (let r = 0; r < n; r++) if (fresh[r]) some++; if (!some) return []; }
  let SZ = 1024; while (SZ < some * M * 2 && SZ < 1 << 18) SZ *= 2; const B = cell * .14, head = new Int32Array(SZ).fill(-1), after = [], whose = [], mid = new Float64Array(n * M * 4), bad = new Map(), at = (r, k) => (r * PER + k + 1) * 3, slot = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & SZ - 1;
  // round each reach a ball that holds it: what lies in none of those of the fresh ones need not be looked at
  const ball = new Float64Array(n * 4), balls = []; if (some < n / 6) { for (let r = 0; r < n; r++) { const c = at(r, M >> 1); let far = 0; for (let k = 0, a = at(r, 0); k <= M; k++, a += 3) far = Math.max(far, (pts[a] - pts[c]) ** 2 + (pts[a + 1] - pts[c + 1]) ** 2 + (pts[a + 2] - pts[c + 2]) ** 2); ball[r * 4] = pts[c]; ball[r * 4 + 1] = pts[c + 1]; ball[r * 4 + 2] = pts[c + 2]; ball[r * 4 + 3] = Math.sqrt(far); if (fresh[r]) balls.push(Math.sqrt(far), pts[c], pts[c + 1], pts[c + 2]); } }
  const asked = new Uint8Array(n).fill(1); if (balls.length) for (let r = 0; r < n; r++) if (!fresh[r]) { const i = r * 4; asked[r] = 0; for (let j = 0, x = ball[i], y = ball[i + 1], z = ball[i + 2], own = ball[i + 3]; j < balls.length; j += 4) { const d = own + balls[j], dx = x - balls[j + 1], dy = y - balls[j + 2], dz = z - balls[j + 3]; if (dx * dx + dy * dy + dz * dz <= d * d) { asked[r] = 1; break; } } }
  for (let r = 0; r < n; r++) if (asked[r]) for (let k = 0, a = at(r, 0), i = r * M * 4; k < M; k++, a += 3, i += 4) { mid[i] = (pts[a] + pts[a + 3]) / 2; mid[i + 1] = (pts[a + 1] + pts[a + 4]) / 2; mid[i + 2] = (pts[a + 2] + pts[a + 5]) / 2; mid[i + 3] = len3(pts[a + 3] - pts[a], pts[a + 4] - pts[a + 1], pts[a + 5] - pts[a + 2]) / 2; }
  // Half a box is looked at to either side, so a step longer than that is looked for, and found, in several pieces: by its middle alone crossings of long steps went unseen.
  // fresh: only these have moved since the last look, so only what touches one of them is looked at
  for (const moved of fresh ? [1, 0] : [1]) for (let r = 0; r < n; r++) if (asked[r] && (!fresh || !!fresh[r] === !!moved)) for (let k = 0; k < M; k++) {
    const id = r * M + k, a = at(r, k), i = id * 4, h = mid[i + 3], parts = Math.ceil(h * 4 / B), mx = mid[i], my = mid[i + 1], mz = mid[i + 2];
    for (let p = 0; p < parts; p++) {
      const t = (p + .5) / parts, x = (pts[a] + (pts[a + 3] - pts[a]) * t) / B, y = (pts[a + 1] + (pts[a + 4] - pts[a + 1]) * t) / B, z = (pts[a + 2] + (pts[a + 5] - pts[a + 2]) * t) / B, X = Math.floor(x - .5), Y = Math.floor(y - .5), Z = Math.floor(z - .5);
      for (let e = 0; e < 8; e++) for (let s = head[slot(X + (e & 1), Y + (e >> 1 & 1), Z + (e >> 2))]; s >= 0; s = after[s]) {
        const o = whose[s], j = o * 4, dx = mid[j] - mx, dy = mid[j + 1] - my, dz = mid[j + 2] - mz, d = mid[j + 3] + h; if (dx * dx + dy * dy + dz * dz > d * d) continue;
        const q = Math.floor(o / M), m = o - q * M; if (q === r && Math.abs(m - k) < 2) continue;
        if (cut(pts, at(q, m), a)) bad.set(Math.min(q, r) * 262144 + Math.max(q, r), [Math.min(q, r), Math.max(q, r)]);
      }
    }
    if (moved) for (let p = 0; p < parts; p++) { const t = (p + .5) / parts, g = slot(Math.floor((pts[a] + (pts[a + 3] - pts[a]) * t) / B), Math.floor((pts[a + 1] + (pts[a + 4] - pts[a + 1]) * t) / B), Math.floor((pts[a + 2] + (pts[a + 5] - pts[a + 2]) * t) / B)); whose.push(id); after.push(head[g]); head[g] = whose.length - 1; }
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

/** Points of different reaches less than so many metres apart: a, b, metres. */
function neighbours(n, pts, metres = 1000) {
  const N = M + 1, far = metres * METRE, B = far * 2, SZ = 1 << 18, head = new Int32Array(SZ).fill(-1), after = new Int32Array(n * N), a = [], b = [], d = [], slot = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & SZ - 1;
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
  /** Metres from point a to the river at point b: to the steps on either side of it, for between two points it may come much closer than at either. */
  const aside = (a, b) => { const o = (a + 2 * (a / N | 0) + 1) * 3, i = b % N; let best = 9; for (let e = i ? -1 : 0; e < (i < M ? 1 : 0); e++) { const p = (b + e + 2 * (b / N | 0) + 1) * 3, ex = pts[p + 3] - pts[p], ey = pts[p + 4] - pts[p + 1], ez = pts[p + 5] - pts[p + 2], x = pts[o] - pts[p], y = pts[o + 1] - pts[p + 1], z = pts[o + 2] - pts[p + 2], t = clamp((x * ex + y * ey + z * ez) / (ex * ex + ey * ey + ez * ez || 1e-30), 0, 1), d = (x - ex * t) ** 2 + (y - ey * t) ** 2 + (z - ez * t) ** 2; if (d < best) best = d; } if (best * R_M * R_M > 6e4) return Math.sqrt(best) * R_M;
    // close by it counts where the river's curve runs, not the straight step
    best = 9; for (let e = i ? -1 : 0; e < (i < M ? 1 : 0); e++) { const p = (b + e + 2 * (b / N | 0) + 1) * 3; let x0 = pts[o] - pts[p], y0 = pts[o + 1] - pts[p + 1], z0 = pts[o + 2] - pts[p + 2]; for (let q = 1; q < 9; q++) { const t = q / 8, t2 = t * t, t3 = t2 * t, A = -.5 * t3 + t2 - .5 * t, B = 1.5 * t3 - 2.5 * t2 + 1, C = -1.5 * t3 + 2 * t2 + .5 * t, D = .5 * t3 - .5 * t2, x = pts[o] - pts[p - 3] * A - pts[p] * B - pts[p + 3] * C - pts[p + 6] * D, y = pts[o + 1] - pts[p - 2] * A - pts[p + 1] * B - pts[p + 4] * C - pts[p + 7] * D, z = pts[o + 2] - pts[p - 1] * A - pts[p + 2] * B - pts[p + 5] * C - pts[p + 8] * D, ex = x0 - x, ey = y0 - y, ez = z0 - z, f = clamp((x0 * ex + y0 * ey + z0 * ez) / (ex * ex + ey * ey + ez * ez || 1e-30), 0, 1), d = (x0 - ex * f) ** 2 + (y0 - ey * f) ** 2 + (z0 - ez * f) ** 2; if (d < best) best = d; x0 = x; y0 = y; z0 = z; } }
    return Math.sqrt(best) * R_M; };
  const { n, pts, half, len, level, end, spotOn: on } = R, N = M + 1, amp = R.amp = new Float64Array(n * N), room = R.room = new Float64Array(n * N), free = new Float64Array(n * N).fill(1e9);
  for (let i = 0; i < close.a.length; i++) { const a = close.a[i], b = close.b[i]; if (family(R, a, b)) continue; const w = half[a] + half[b], d = aside(a, b) - w, e = aside(b, a) - w; if (d < free[a]) free[a] = d; if (e < free[b]) free[b] = e; }
  for (let j = 0; j < n * N; j++) room[j] = smooth(25, 130, free[j]);          // two that are to meet do not sway into each other on the last few hundred metres
  for (let r = 0; r < n; r++) for (let k = 0; k <= M; k++) {
    const o = (r * PER + k + 1) * 3, j = r * N + k, a0 = Math.max(0, k - 1), z1 = Math.min(M, k + 1), slope = (level[r * N + a0] - level[r * N + z1]) / (len[r] * (z1 - a0) / M), wave = len[r] / R.waves[r];        // where the ground falls steeply water runs straight
    let round = 1e9; const a = k ? o - 3 : o, b = k < M ? o + 3 : o, pace = Math.min(1, len3(pts[b] - pts[a], pts[b + 1] - pts[a + 1], pts[b + 2] - pts[a + 2]) * 3 / (b - a) * R_M * M / len[r]);
    if (k && k < M) { const X = 2 * pts[o] - pts[o - 3] - pts[o + 3], Y = 2 * pts[o + 1] - pts[o - 2] - pts[o + 4], Z = 2 * pts[o + 2] - pts[o - 1] - pts[o + 5], d = len[r] / M; round = d * d / (Math.sqrt(X * X + Y * Y + Z * Z) * R_M + .01); }
    // how sharply the line that `along` draws through the points turns just here, at the end of one step and at the start of the next
    let tight = 1e9; if (k && k < M) for (const w of [[-1, 4, -5, 2, -3], [2, -5, 4, -1, 0]]) { const q = o + w[4], V = [0, 1, 2].map(e => (pts[o + 3 + e] - pts[o - 3 + e]) / 2), U = [0, 1, 2].map(e => w[0] * pts[q - 3 + e] + w[1] * pts[q + e] + w[2] * pts[q + 3 + e] + w[3] * pts[q + 6 + e]), v = len3(...V); tight = Math.min(tight, v * v * v * R_M / (len3(V[1] * U[2] - V[2] * U[1], V[2] * U[0] - V[0] * U[2], V[0] * U[1] - V[1] * U[0]) || 1e-30)); }
    amp[j] = Math.max(0, Math.min(wave * pace * pace * .195, (free[j] - 120) * .22, round * .3, wave * .015 + .16 / (slope + .0008), wave * wave * pace * pace / (half[j] * 105), (tight - 1.2 * half[j]) * .8 /* on the inner side of a turn a bend is the sharper by as much as it reaches in: never sharper than the river is wide */)) * (1 - .3 * smooth(12, 34, half[j]));
  }
  // a wide river swings evenly: from much to little and back within one step it had a corner there
  for (let r = 0; r < n; r++) { const o = r * N; if (half[o + M] < 6) continue; const a = amp.slice(o, o + N), v = (l, k) => l[clamp(k, 0, M)], low = a.map((_, k) => Math.min(v(a, k - 1), a[k], v(a, k + 1))); for (let k = 0; k <= M; k++) amp[o + k] += ((v(low, k - 1) + 2 * low[k] + v(low, k + 1)) / 4 - amp[o + k]) * smooth(6, 14, half[o + k]); }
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
    const by = [...new Set([c, ...side, ...side.flatMap(q => [...grid.nbr.subarray(q * 4, q * 4 + 4)])])].flatMap(q => runs[q] || []), spots = new Float64Array(by.length * 3), reach = ((cut || quick ? 800 : 3600) + 310) * METRE;          // rivers round about: towards them the land is cut down, as steep as their valleys' walls
    for (let i = 0; i < by.length; i++) { const a = (Math.floor(by[i] / (M + 1)) * PER + by[i] % (M + 1) + 1) * 3; for (let e = 0; e < 3; e++) spots[i * 3 + e] = pts[a + e]; }
    for (let t = 0; t < 90 && some.length < enough; t++) {
      const h1 = hash(c, t, 71) - .5, h2 = hash(c, t, 72) - .5, h3 = hash(c, t, 73) - .5, s = cell * (.1 + t * .012), x0 = X + h1 * s, y0 = Y + h2 * s, z0 = Z + h3 * s, l = 1 / len3(x0, y0, z0), p = { x: x0 * l, y: y0 * l, z: z0 * l, t };
      lie(S, cellAt(grid, p.x, p.y, p.z), p.x, p.y, p.z, 200, out4); if (out4[0] < .2 && t < 80 || wet(p)) continue; const close = []; for (let i = 0, a = 0; i < by.length; i++, a += 3) { const x = p.x - spots[a], y = p.y - spots[a + 1], z = p.z - spots[a + 2]; if (x * x + y * y + z * z < reach * reach) close.push(by[i], a); }
      let lo = 1e9, hi = -1e9; for (let e = 0; e < 5; e++) {
        const q = [p.x, p.y, p.z]; if (e) q[e % 3] += (e > 2 ? 300 : -300) * METRE; let g = 0, steep = 0; if (!quick) { lie(S, cellAt(grid, ...q), ...q, 150, out4); slopes(S, q[0], q[1], q[2], s4); g = (out4[1] + s4[0] + gullies(q[0], q[1], q[2], s4[1], s4[2], s4[3], s4[4], s4[5], 200)) * Math.min(1, Math.max(0, out4[0]) * 4); steep = wall(out4[3]); }
        for (let i = 0; i < close.length; i += 2) { const a = close[i + 1], d = len3(q[0] - spots[a], q[1] - spots[a + 1], q[2] - spots[a + 2]) * R_M; if (!cut && !quick && d < 3600) g = Math.min(g, level[close[i]] + steep * d); if (d < 800) p.near = 3000; } lo = Math.min(lo, g); hi = Math.max(hi, g); }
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
      if (put.length && put.length < K) { const p = put[0], h = Math.sqrt(p.x * p.x + p.y * p.y) || 1, ring = []; some.length = 0;
        for (let t = 0; t < 24; t++) { const a = t * Math.PI / 6, d = (t < 12 ? 640 : 900) * METRE, u = exact.cos(a) * d, v = exact.sin(a) * d, x0 = p.x - p.y / h * u - p.x * p.z / h * v, y0 = p.y + p.x / h * u - p.y * p.z / h * v, z0 = p.z + h * v, l = 1 / len3(x0, y0, z0), q = { x: x0 * l, y: y0 * l, z: z0 * l, t }; lie(S, cellAt(grid, q.x, q.y, q.z), q.x, q.y, q.z, 200, out4); q.s = -out4[0]; if (out4[0] > 0 && !wet(q)) ring.push(q); }
        some.push(...ring.sort((a, b) => a.s - b.s || a.t - b.t)); onDry(600); }
    }
    for (let i = put.length; i < K; i++) for (let e = 0; e < 3; e++) { spot[(c * K + i) * 3 + e] = put.length ? [put[0].x, put[0].y, put[0].z][e] : xyz[o + e]; }
  }
}
