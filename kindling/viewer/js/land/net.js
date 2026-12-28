// Which way the water goes between the cells, and where in its cell each piece of river lies, before any line is drawn.
//
// The recording lets a cell drain only to one of the four beside it. Drawn as it is, that gives rivers ruled like paper:
// straight trunks along the net, side rivers like the rungs of a ladder, corners of a right angle. So here small streams may also go
// over a corner, and rather into a neighbour than side by side with it, until they form a tree; and then all places are eased
// together: along a river they pull straight, two rivers push each other apart, and none goes far from its own cell. Great
// rivers keep to the cells that were recorded for them.
import { hash, noise, clamp, smooth } from './noise.js';

const SMALL = 7;                                        // cells of country up to which a stream may choose its way anew

/** For every cell the four over its corners: [the cell, and the two that lie on the other diagonal], -1 where three cells meet. Once per net. */
const seen = new WeakMap();
export function corners(grid) {
  let D = seen.get(grid); if (D) return D; const { C, nbr } = grid; D = new Int32Array(C * 12).fill(-1);
  for (let c = 0; c < C; c++) for (let q = 0; q < 4; q++) { const a = nbr[c * 4 + (q >> 1)], b = nbr[c * 4 + 2 + (q & 1)], o = c * 12 + q * 3; for (let i = 0; i < 4; i++) { const m = nbr[a * 4 + i]; if (m === c || m === b) continue; for (let j = 0; j < 4; j++) if (nbr[b * 4 + j] === m && a !== b) { D[o] = m; D[o + 1] = a; D[o + 2] = b; } } }
  seen.set(grid, D); return D;
}

/** Lets small streams find a better way. down: changed in place; cells: how many cells drain through each; order: every cell after those that drain into it. */
export function tree(grid, height, down, cells, order) {
  const { C, nbr } = grid, D = corners(grid), main = new Int32Array(C).fill(-1), land = c => height[c] > 0;
  for (const c of order) { const d = down[c]; if (d !== c && (main[d] < 0 || cells[c] > cells[main[d]] || cells[c] === cells[main[d]] && c < main[d])) main[d] = c; }
  const leads = (m, c) => { for (let x = m, n = 0; n < 4000; n++) { if (x === c) return true; const d = down[x]; if (d === x || !land(x)) return false; x = d; } return true; };       // does the water of m come by c?
  const crossed = (a, b) => down[a] === b || down[b] === a;
  for (const c of order) {
    const d = down[c]; if (d === c || !land(d) || down[d] === d) continue; const small = cells[c] <= SMALL, side = main[d] !== c && cells[c] < .5 * cells[d]; if (!small && !side) continue;
    const drop = m => (height[c] - height[m]) / (40 + .25 * height[c]); let best = d, most = .55 + clamp(drop(d), -.5, .8) + .5 * hash(c, d, 91);
    const look = (m, long, a, b) => {
      if (m < 0 || m === d || !land(m) || down[m] === m || down[m] === c || height[m] > height[c] + 6 || a >= 0 && (crossed(a, b) || !land(a) || !land(b))) return; const next = down[d] === m;        // next: that is where the water goes anyway, only over the corner
      if (!small && !next) return; const s = (next ? .95 : .25) + clamp(drop(m) * long, -.5, .8) + .5 * hash(c, m, 91) + .35 * smooth(0, 6, cells[m] - cells[c]); if (s > most && !leads(m, c)) { most = s; best = m; }
    };
    if (small) for (let q = 0; q < 4; q++) look(nbr[c * 4 + q], 1, -1, -1); for (let q = 0; q < 4; q++) { const o = c * 12 + q * 3; look(D[o], .71, D[o + 1], D[o + 2]); }
    down[c] = best;
  }
  return down;
}

/** Where each cell's river lies: node (x y z of every cell, changed in place) eased. home: where it would lie without; no node goes further from there than `far` cells, by the sea a quarter of one. */
export function ease(grid, height, down, from, node, cell, { rounds = 4, far = .62 } = {}) {
  const { C, nbr, xyz } = grid, D = corners(grid), home = Float64Array.from(node), P = node, push = new Float64Array(C * 3), wet = c => height[c] <= 0, runs = c => !wet(c) && down[c] !== c, near = .80 * cell, tight = .42 * cell;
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
      // and what goes over a corner needs room between the two cells there
      for (let q = 0; q < 4; q++) if (D[c * 12 + q * 3] === down[c]) for (let w = 1; w < 3; w++) {
        const a = D[c * 12 + q * 3 + w] * 3, bx = P[t] - P[o], by = P[t + 1] - P[o + 1], bz = P[t + 2] - P[o + 2], s = clamp(((P[a] - P[o]) * bx + (P[a + 1] - P[o + 1]) * by + (P[a + 2] - P[o + 2]) * bz) / (bx * bx + by * by + bz * bz), 0, 1), x = P[a] - P[o] - bx * s, y = P[a + 1] - P[o + 1] - by * s, z = P[a + 2] - P[o + 2] - bz * s, d = Math.sqrt(x * x + y * y + z * z) || 1e-9;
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
