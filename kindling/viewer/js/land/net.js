// Which way the water goes between the cells, and where in its cell each piece of river lies, before any line is drawn.
//
// The recording lets a cell drain only to one of the four beside it. Drawn as it is, that gives rivers ruled like paper:
// straight trunks along the net, side rivers like the rungs of a ladder, corners of a right angle. So here every basin
// grows its rivers anew (`tree`), near the cells recorded for the great ones; and then all places are eased together: along a
// river they pull straight, two rivers push each other apart, and none goes far from its own cell.
import * as exact from '../exact.js';
import { hash, noise, clamp, smooth } from './noise.js';

/** For every cell the four over its corners: [the cell, and the two that lie on the other diagonal], -1 where three cells meet. Once per net. */
const seen = new WeakMap();
export function corners(grid) {
  let D = seen.get(grid); if (D) return D; const { C, nbr } = grid; D = new Int32Array(C * 12).fill(-1);
  for (let c = 0; c < C; c++) for (let q = 0; q < 4; q++) { const a = nbr[c * 4 + (q >> 1)], b = nbr[c * 4 + 2 + (q & 1)], o = c * 12 + q * 3; for (let i = 0; i < 4; i++) { const m = nbr[a * 4 + i]; if (m === c || m === b) continue; for (let j = 0; j < 4; j++) if (nbr[b * 4 + j] === m && a !== b) { D[o] = m; D[o + 1] = a; D[o + 2] = b; } } }
  seen.set(grid, D); return D;
}

const ROUNDS = 4;
/** The way of the water drawn anew. What was recorded says which country drains where, and roughly along which cells the great rivers go; but it only knows four ways out of
 *  a cell, and over a plain it takes them in straight files. So within each basin, from its mouth or its salt lake upwards, every cell here takes the easiest way there: over corners
 *  too, by low ground, near where the greater rivers were recorded (some two cells to either side), and never quite straight, because no ground is the same everywhere. Water that has
 *  come together stays together, so each round goes by where the one before gathered most.
 *  down: changed in place; cells: how many cells drain through each; order: every cell after those that drain into it. */
export function tree(grid, height, down, cells, order) {
  const { C, nbr, xyz } = grid, D = corners(grid), q = grid.n * 2 / Math.PI, land = c => height[c] > 0, runs = c => land(c) && down[c] !== c && land(down[c]), root = new Int32Array(C).fill(-1), D8 = (c, k) => k < 4 ? nbr[c * 4 + k] : D[c * 12 + (k - 4) * 3];
  for (let i = order.length - 1; i >= 0; i--) { const c = order[i]; root[c] = runs(c) ? root[down[c]] : c; }
  const blur = (a, rounds) => { for (let e = 0; e < rounds; e++) { const b = a; a = b.map((v, c) => (2 * v + b[nbr[c * 4]] + b[nbr[c * 4 + 1]] + b[nbr[c * 4 + 2]] + b[nbr[c * 4 + 3]]) / 6); } return a; };
  let wide = Float64Array.from(cells, (n, c) => land(c) ? Math.sqrt(n) : 0); for (let e = 0; e < 3; e++) { const b = wide; wide = b.map((v, c) => { for (let k = 0; k < (e & 1 ? 8 : 4); k++) { const m = D8(c, k); if (m >= 0 && root[m] === root[c] && b[m] > v) v = b[m]; } return v; }); }          // as great as the greatest within some three cells: between those it may wander
  const great = blur(wide, 2), uneven = new Float64Array(C), H = blur(Float64Array.from(height, h => Math.max(0, h)), 2);          // H: the lie of the land, without the narrow beds that the simulation's rivers have cut from cell to cell
  // how hard a cell is to cross: high ground beside low, the edge of the sea, and chance in patches of one, two and five cells
  for (let c = 0; c < C; c++) {
    if (!land(c)) continue; let lo = H[c], hi = lo, sea = 0; for (let k = 0; k < 8; k++) { const m = D8(c, k); if (m < 0) continue; if (!land(m)) { sea = 1; continue; } if (H[m] < lo) lo = H[m]; if (H[m] > hi) hi = H[m]; }
    const o = c * 3, x = xyz[o] * q, y = xyz[o + 1] * q, z = xyz[o + 2] * q; uneven[c] = exact.exp(.6 * noise(x * .13 + 3, y * .13, z * .13 + 8) + .9 * noise(x * .31, y * .31 + 7, z * .31) + .5 * (hash(c, 3, 91) - .5)) * (1 + 2.5 * (H[c] - lo) / (hi - lo + 25)) * (1 + sea);
  }
  const E = [], less = (a, b) => a[0] < b[0] || a[0] === b[0] && (a[1] < b[1] || a[1] === b[1] && a[2] < b[2]);
  const put = e => { let i = E.length; E.push(e); while (i > 0) { const p = i - 1 >> 1; if (!less(e, E[p])) break; E[i] = E[p]; i = p; } E[i] = e; }, take = () => { const top = E[0], e = E.pop(); if (E.length) { let i = 0; for (;;) { let j = i * 2 + 1; if (j >= E.length) break; if (j + 1 < E.length && less(E[j + 1], E[j])) j++; if (!less(E[j], e)) break; E[i] = E[j]; i = j; } E[i] = e; } return top; };
  const near = Float64Array.from(great, v => 1 / (1 + .4 * v)); let pull = near; const to = Int32Array.from(down), cost = new Float64Array(C), done = new Uint8Array(C), roots = order.filter(c => !runs(c));
  for (let round = 0; round < ROUNDS; round++) {
    done.fill(0); const reach = (d, way) => { for (let k = 0; k < 8; k++) { const c = D8(d, k); if (c < 0 || done[c] || !land(c) || root[c] !== root[d] || c === root[c] || k > 3 && !(land(D[d * 12 + (k - 4) * 3 + 1]) && land(D[d * 12 + (k - 4) * 3 + 2])) /* not over the corner of a bay */) continue; put([way + (k < 4 ? 1 : 1.42) * ((uneven[c] * pull[c] + uneven[d] * pull[d]) / 2 + Math.max(0, H[d] - H[c]) / 25), c, d, k]); } };
    for (const c of roots) { done[c] = 1; cost[c] = 0; reach(c, 0); }
    while (E.length) { const [way, c, d, k] = take(); if (done[c]) continue; if (k > 3) { const o = d * 12 + (k - 4) * 3, a = D[o + 1], b = D[o + 2]; if (done[a] && done[b] && (to[a] === b || to[b] === a)) continue; } done[c] = 1; to[c] = d; cost[c] = way; reach(c, way); }          // no two go over the same corner
    if (round === ROUNDS - 1) break; const n = new Float64Array(C).fill(1), up = order.filter(c => runs(c)).sort((a, b) => cost[b] - cost[a] || a - b); for (const c of up) n[to[c]] += n[c]; const got = blur(Float64Array.from(n, (v, c) => land(c) ? Math.sqrt(v) - 1 : 0), 0); pull = near.map((v, c) => v / (1 + 1.4 * got[c]));
  }
  for (const c of order) if (runs(c)) down[c] = to[c];
  // Water that has come to the shore goes into the sea there. The recording often lets it run on beside the sea, from one cell of the coast to the next: two and three rivers side by side, and hairpins to a mouth further on
  const wet = c => { for (let k = 0; k < 8; k++) { const m = D8(c, k); if (m >= 0 && !land(m)) return true; } return false; };
  for (const c of order) {
    if (!runs(c)) continue; let far = 0, d = down[c]; while (land(d) && down[d] !== d && wet(d) && far < 9) { far++; d = down[d]; } if (land(d) || far < (cells[c] > 30 ? 2 : 1)) continue;
    let best = -1, most = -2; const o = c * 3, e = down[c] * 3; for (let k = 0; k < 4; k++) { const m = nbr[c * 4 + k]; if (land(m)) continue; let like = 0; for (let i = 0; i < 3; i++) like += (xyz[m * 3 + i] - xyz[o + i]) * (xyz[e + i] - xyz[o + i]); like *= q * q; for (let j = 0; j < 4; j++) if (!land(nbr[m * 4 + j])) like += .2; if (like > most) { most = like; best = m; } }
    if (best >= 0) down[c] = best;
  }
  return down;
}

/** Where each cell's river lies: node (x y z of every cell, changed in place) eased. home: where it would lie without; no node goes further from there than `far` cells, by the sea a quarter of one. */
export function ease(grid, height, down, from, node, cell, { rounds = 9, far = .62 } = {}) {
  const { C, nbr, xyz } = grid, D = corners(grid), home = Float64Array.from(node), P = node, push = new Float64Array(C * 3), wet = c => height[c] <= 0, runs = c => !wet(c) && down[c] !== c, near = .80 * cell, tight = .46 * cell;
  const land = []; for (let c = 0; c < C; c++) if (runs(c)) land.push(c);
  for (let round = 0; round < rounds; round++) {
    push.fill(0);
    for (const c of land) {
      const o = c * 3, t = down[c] * 3, f = from[c] * 3;
      // along the river: to the middle between the one before and the one after; a spring only straight on from the stream it feeds
      if (f < 0) { const x = P[t] - P[o], y = P[t + 1] - P[o + 1], z = P[t + 2] - P[o + 2], d = Math.sqrt(x * x + y * y + z * z), k = d > 1.1 * cell ? .5 * (d - 1.1 * cell) / d : 0; push[o] += x * k; push[o + 1] += y * k; push[o + 2] += z * k; }
      if (f >= 0) for (let e = 0; e < 3; e++) push[o + e] += ((P[f + e] + P[t + e]) / 2 - P[o + e]) * .5;
      // away from what is not of the same line, among the cells around
      for (let q = 0; q < 8; q++) { const m = q < 4 ? nbr[c * 4 + q] : D[c * 12 + (q - 4) * 3]; if (m < 0 || m === c || down[c] === m || down[m] === c) continue; const i = m * 3, x = P[o] - P[i], y = P[o + 1] - P[i + 1], z = P[o + 2] - P[i + 2], d = Math.sqrt(x * x + y * y + z * z); if (d >= near || d < 1e-9) continue; const k = .30 * (near - d) / d; push[o] += x * k; push[o + 1] += y * k; push[o + 2] += z * k; }
      // nor may the river of a cell nearby lie on the way from here to the next, or the two would run side by side
      for (let q = 0; q < 8; q++) {
        const m = q < 4 ? nbr[c * 4 + q] : D[c * 12 + (q - 4) * 3]; if (m < 0 || m === c || m === down[c] || down[m] === c || down[down[c]] === m || wet(m)) continue; const a = m * 3, bx = P[t] - P[o], by = P[t + 1] - P[o + 1], bz = P[t + 2] - P[o + 2], s = clamp(((P[a] - P[o]) * bx + (P[a + 1] - P[o + 1]) * by + (P[a + 2] - P[o + 2]) * bz) / (bx * bx + by * by + bz * bz), 0, 1), x = P[a] - P[o] - bx * s, y = P[a + 1] - P[o + 1] - by * s, z = P[a + 2] - P[o + 2] - bz * s, d = Math.sqrt(x * x + y * y + z * z) || 1e-9;
        // from which side it should be seen is known from where the cells are, not from where they have been pushed to
        const X = xyz, i = c * 3, j = down[c] * 3, ux = X[j] - X[i], uy = X[j + 1] - X[i + 1], uz = X[j + 2] - X[i + 2], side = (X[a] - X[i]) * (uy * X[i + 2] - uz * X[i + 1]) + (X[a + 1] - X[i + 1]) * (uz * X[i] - ux * X[i + 2]) + (X[a + 2] - X[i + 2]) * (ux * X[i + 1] - uy * X[i]);
        const ok = side * ((x * (by * X[i + 2] - bz * X[i + 1]) + y * (bz * X[i] - bx * X[i + 2]) + z * (bx * X[i + 1] - by * X[i]))) > 0, gap = ok ? d : -d; if (gap >= tight) continue; const k = .30 * (tight - gap) / d * (ok ? 1 : -1);
        push[a] += x * k; push[a + 1] += y * k; push[a + 2] += z * k; for (const [v, h] of [[o, 1 - s], [t, s]]) { push[v] -= x * k * h; push[v + 1] -= y * k * h; push[v + 2] -= z * k * h; }
      }
      for (let e = 0; e < 3; e++) push[o + e] += (home[o + e] - P[o + e]) * .10;
    }
    for (const c of land) { const o = c * 3; for (let e = 0; e < 3; e++) P[o + e] += push[o + e]; let x = P[o] - home[o], y = P[o + 1] - home[o + 1], z = P[o + 2] - home[o + 2]; const d = Math.sqrt(x * x + y * y + z * z) / cell, room = wet(down[c]) ? .25 : far; if (d > room) { const k = room / d; P[o] = home[o] + x * k; P[o + 1] = home[o + 1] + y * k; P[o + 2] = home[o + 2] + z * k; } }
  }
}
