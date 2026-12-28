// The dock of a water machine: a cutting in the bank, open to the river, with a boarded floor for the machine and its crew.
//
// The wheels of a design reach to the bottom of its frame, so the frame must stand lower than the river. The hole this
// needs is not dug in the ground's own mesh: `Cut` in shade.js leaves out what of the ground lies inside it.
//
// Metres in the machine's own frame: x downstream, y up from its floor, z across. `s` (1 or -1) tells on which side the river lies.
import { Kit, hash } from './kit.js';
import { X } from './looks.js';

const BACK = 1.0;                                       // m of floor round the frame
/** Where everything of a dock lies. m: from compile, built for 'river'; half: half the river's width; grade: how much its surface falls
 *  for each metre along x (below 0). q runs towards the river, z = s * q. */
export function plan(m, s, half = 9, grade = 0) {
  const w = m.water, c = m.core; let lo = c.lo[2], hi = c.hi[2];
  for (const t of m.stations) if (t.at && t.kind !== 'tend') { lo = Math.min(lo, t.at[2] - .1); hi = Math.max(hi, t.at[2] + .1); }
  const qa = s > 0 ? w.z0 : -w.z1, qb = s > 0 ? w.z1 : -w.z0, back = Math.max((s > 0 ? -lo : hi) + BACK, BACK - qa), front0 = (s > 0 ? hi : -lo) + BACK * .9;           // the ladder comes down on boards, not in the race
  const dry = front0 > qb + .75, front = dry ? front0 : qb + .1, edge = front + 1.1, out = edge + Math.min(.9, half * .5), flare = (out - qa) * .72;
  // qa, qb: the race. front: end of the boards. edge: where the bank meets the water. out: how far the cutting reaches into the river
  return { s, xs: w.xs, xe: w.xe, back, qa, qb, dry, front, edge, out, flare, level: w.level, bed: w.bed, top: w.top, grade, m };
}
/** Is (x, z) of the machine's frame inside the cutting, r metres to spare? */
export function within(d, x, z, r = 0) { const q = z * d.s; if (q < -d.back - r || q > d.out + r) return false; const e = q > d.qa ? (q - d.qa) / (d.out - d.qa) * d.flare : 0; return x > d.xs - e - r && x < d.xe + e + r; }

/** The two convex pieces of the opening as rows of [x0, x1, q]. */
export const rows = d => { const R = []; for (let i = 0; i <= 3; i++) R.push([d.xs, d.xe, -d.back + (d.qa + d.back) * i / 3]); for (let i = 1; i <= 16; i++) { const t = i / 16; R.push([d.xs - d.flare * t, d.xe + d.flare * t, d.qa + (d.out - d.qa) * t]); } return R; };

/** From the top of the ladder to a spot (x, z) down on the boards, as points [x, y, z] of the machine's frame; the first is up on the grass, its y null. */
export function stair(d, x, z) {
  const { s, xs, xe, back, qa, qb, front } = d, q = z * s, up = xe - .8, mid = -back + .6, o = [[up, null, (-back - .75) * s], [up, 0, mid * s]], inner = d.m.core, x0 = inner.lo[0], x1 = inner.hi[0], k = -back + 1.3;
  if (q > k) { const beyond = q > (qa + qb) / 2 && d.dry, side = beyond || x < (x0 + x1) / 2 ? Math.max(xs + .4, Math.min(x, x0 - .35)) : Math.min(xe - .4, Math.max(x, x1 + .35)); o.push([side, 0, mid * s]); if (beyond) o.push([side, 0, (qa - .3) * s], [side, d.top + .08, qa * s], [side, d.top + .08, qb * s], [side, 0, (qb + .3) * s], [side, 0, Math.min(front - .3, Math.max(qb + .3, q)) * s]); else o.push([side, 0, q * s]); }
  return o;
}

/** The dock as a mesh for Yard.mesh. ground(x, z): height of the ground in the machine's frame, as drawn. */
export function dock(d, ground, detail = 1) {
  const k = new Kit(detail), { s, xs, xe, back, qa, qb, front, edge, out, flare, level, bed, top } = d, deep = bed - .3, at = (x, y, q) => [x, y, q * s];
  const face = (P, n, pat, heat = 0) => { const v = P.map((p, i) => k.v(p[0], p[1], p[2], n[0], n[1], n[2], pat[i][0], pat[i][1], pat[i][2] || 0, heat)); k.quad(v[0], v[1], v[2], v[3]); };
  // ---- walls: boards behind posts where it is dry, stone where the river runs
  function wall(a, b, foot, stone, cap = true) {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.ceil(L / .8)), nx = (b[1] - a[1]) / L, nq = -(b[0] - a[0]) / L;      // looks into the dock
    const P = Array.from({ length: n + 1 }, (_, i) => { const t = i / n, x = a[0] + (b[0] - a[0]) * t, q = a[1] + (b[1] - a[1]) * t; return [x, q, ground(x, q * s) + .02, t * L]; });
    for (let i = 0; i < n; i++) {
      const p = P[i], r = P[i + 1], N = [nx, 0, nq * s]; k.mat = stone ? X.earth : X.plank; k.seed = stone ? 0 : i * .37;
      if (stone) { face([at(p[0], foot, p[1]), at(r[0], foot, r[1]), at(r[0], r[2], r[1]), at(p[0], p[2], p[1])], N, [[p[3], foot], [r[3], foot], [r[3], r[2]], [p[3], p[2]]]); continue; }
      { const o = -.05, A = [p[0] + nx * o, p[1] + nq * o], B = [r[0] + nx * o, r[1] + nq * o]; k.mat = X.coal; face([at(A[0], foot, A[1]), at(B[0], foot, B[1]), at(B[0], r[2], B[1]), at(A[0], p[2], A[1])], N, [[p[3], foot], [r[3], foot], [r[3], r[2]], [p[3], p[2]]]); k.mat = X.plank; }          // dark behind the gaps
      const hi = Math.max(p[2], r[2]), rowsN = Math.max(1, Math.round((hi - foot) / .3));                                    // lying boards, each its own piece of wood
      for (let j = 0; j < rowsN; j++) { const f = j / rowsN, g = (j + 1) / rowsN, Y = (e, t) => foot + (e[2] - foot) * t; k.seed = hash(i >> 1, j) * 9; const o = .012 * ((j + (i >> 1)) & 1), X0 = p[0] + nx * o, Q0 = p[1] + nq * o, X1 = r[0] + nx * o, Q1 = r[1] + nq * o; face([at(X0, Y(p, f), Q0), at(X1, Y(r, f), Q1), at(X1, Y(r, g) - .012, Q1), at(X0, Y(p, g) - .012, Q0)], N, [[.1, p[3]], [.1, r[3]], [.1 + (g - f) * (hi - foot), r[3]], [.1 + (g - f) * (hi - foot), p[3]]]); }
    }
    if (stone) {                                                                                          // boulders along its foot and up to the grass
      k.mat = X.ash; const N = Math.ceil(L / .55); for (let i = 0; i < N; i++) for (let j = 0; j < 4; j++) { const t = (i + hash(i, j, 5) * .8) / N, x = a[0] + (b[0] - a[0]) * t, q = a[1] + (b[1] - a[1]) * t, g = ground(x, q * s), y = level - .25 + (g + .05 - level + .25) * (j / 3) - .1 * hash(i, j), r = .2 + .2 * hash(i, j, 2); if (g < level + .12 && j) continue; k.seed = i * .41 + j; k.push().at(at(x + nx * .02, y, q + nq * .02), [0, 1, 0], [nq, 0, -nx * s]).lump(r * 1.25, r * .75, r * .7, .3, 7, 4).pop(); }
    } else for (let i = 0; i <= Math.round(L / 1.9); i++) {
      const t = Math.min(1, i * 1.9 / L), x = a[0] + (b[0] - a[0]) * t + nx * .06, q = a[1] + (b[1] - a[1]) * t + nq * .06, g = ground(x, q * s); k.mat = X.log; k.seed = i * .7; k.hose([at(x, foot, q), at(x, g + .16, q)], .085, 8);
    }
    if (cap && !stone) { k.mat = X.log; k.hose(P.filter((_, i) => i % 2 === 0 || i === n).map(p => at(p[0], p[2] + .05, p[1])), .09, 7); }
  }
  wall([xe, -back], [xs, -back], 0, false); wall([xs, -back], [xs, qa], 0, false); wall([xe, qa], [xe, -back], 0, false);
  wall([xs, qa], [xs - flare, out], deep, true); wall([xe + flare, out], [xe, qa], deep, true);
  { const n = 6, a = xe + flare, b = xs - flare; k.mat = X.earth; for (let i = 0; i < n; i++) { const x0 = a + (b - a) * i / n, x1 = a + (b - a) * (i + 1) / n, g0 = ground(x0, out * s), g1 = ground(x1, out * s); face([at(x0, deep, out), at(x1, deep, out), at(x1, g1, out), at(x0, g0, out)], [0, 0, -s], [[x0, deep], [x1, deep], [x1, g1], [x0, g0]]); } }
  // ---- floors: boards along the stream, on sills; mud and gravel under the water
  const deck = (q0, q1) => { const n = Math.max(1, Math.round((q1 - q0) / .32)), w = (q1 - q0) / n, m = Math.ceil((xe - xs) / 2.4), l = (xe - xs) / m; k.mat = X.plank; for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { k.seed = hash(i, j) * 9; k.push().move(xs + (j + .5) * l, -.035, (q0 + (i + .5) * w) * s).box(l - .012, .05, w - .014, .006, 0).pop(); } };
  deck(-back, qa); if (d.dry) deck(qb, front);
  k.mat = X.earth; k.seed = 0; const bedAt = (x, q) => deep + .07 * Math.sin(x * 1.9 + q * 1.3); { const R = rows(d).slice(3), m = 10; for (let i = 0; i + 1 < R.length; i++) for (let j = 0; j < m; j++) { const p = (r, t) => { const x = r[0] + (r[1] - r[0]) * t; return [x, bedAt(x, r[2]), r[2]]; }, a = p(R[i], j / m), b = p(R[i], (j + 1) / m), c = p(R[i + 1], (j + 1) / m), e = p(R[i + 1], j / m); face([a, b, c, e].map(v => at(...v)), [0, 1, 0], [a, b, c, e].map(v => [v[0], v[2], 0])); } }
  // ---- the planks that keep the river out of the dry part beyond the race, and close its ends
  const fence = (a, b) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]); if (L < .1) return; const u = [(b[0] - a[0]) / L, 0, (b[1] - a[1]) / L * s], n = Math.max(1, Math.round(L / 1.7)); for (let j = 0; j < 3; j++) { k.mat = X.plank; k.seed = j * .77 + L; const h = (top - deep) / 3, y = deep + (j + .5) * h; k.push().at(at((a[0] + b[0]) / 2, y, (a[1] + b[1]) / 2), [0, 1, 0], u).box(L, h - .012, .06, .01, 0).pop(); } k.mat = X.log; for (let i = 0; i <= n; i++) { const t = i / n, x = a[0] + (b[0] - a[0]) * t, q = a[1] + (b[1] - a[1]) * t; k.seed = i; k.hose([at(x, deep, q), at(x, top + .2, q)], .07, 7); } };
  if (d.dry) { fence([xs, front], [xe, front]); fence([xs, qb], [xs, front]); fence([xe, qb], [xe, front]); }
  // a plank over the race, for whoever works beyond it
  if (d.dry) { k.mat = X.plank; for (const i of [0, 1]) { k.seed = i + .4; k.push().move(xs + .22 + i * .27, top + .06, (qa + qb) / 2 * s).box(.255, .05, qb - qa + .5, .008, 2).pop(); } }
  // a ladder up the back wall
  { const x = xe - .8, g = ground(x, -back * s) + .75; k.mat = X.log; k.seed = 2; for (const o of [-.23, .23]) k.hose([at(x + o, 0, -back + .55), at(x + o, g, -back + .14)], .035, 6); k.mat = X.peg; const n = Math.max(2, Math.floor((g - .3) / .3)); for (let i = 1; i <= n; i++) { const t = i / (n + .8); k.hose([at(x - .25, g * t, -back + .55 - .41 * t), at(x + .25, g * t, -back + .55 - .41 * t)], .022, 5); } }
  // ---- the river comes in, a hair under its own surface where the two overlap; a small step down into the race and out of it
  k.mat = X.water; k.seed = 0; const y = x => level + d.grade * (x - (xs + xe) / 2) - .012, f = q => (q - qa) / (out - qa) * flare, lap = out + .4;
  const wet = (l, r, q0, q1) => { const n = Math.max(1, Math.round(q1 - q0)); for (let i = 0; i < n; i++) { const a = q0 + (q1 - q0) * i / n, b = q0 + (q1 - q0) * (i + 1) / n, m = Math.max(1, Math.round((r(b) - l(b)) / 1.4)), p = (q, j) => { const x = l(q) + (r(q) - l(q)) * j / m; return [x, y(x), q]; }; for (let j = 0; j < m; j++) { const V = [p(a, j), p(a, j + 1), p(b, j + 1), p(b, j)]; face(V.map(v => at(...v)), [0, 1, 0], V.map(v => [v[2] * s, v[0], .5]), .5 / 6); } } };
  wet(q => xs - f(q), () => xs, qa, lap); wet(() => xe, q => xe + f(q), qa, lap); if (lap > front) wet(() => xs, () => xe, front, lap);
  for (const [x, n] of [[xs, 1], [xe, 1]]) { const a = Math.max(y(x), level), b = Math.min(y(x), level) - .02; face([at(x, b, qa), at(x, b, qb), at(x, a, qb), at(x, a, qa)], [n, 0, 0], [[qa, b, 1.6], [qb, b, 1.6], [qb, a, 1.6], [qa, a, 1.6]], 1.6 / 6); }
  // light: the deeper in a corner, the darker
  k.bakeShade((x, y, z) => { const q = z * s, g = Math.min(ground(Math.min(xe, Math.max(xs, x)), z) - y, 3); if (g <= 0) return 0; const a = Math.min(q + back, Math.min(x - xs, xe - x) + (q > qa ? f(q) : 0)); return Math.min(1, Math.max(0, .42 * Math.exp(-Math.max(0, a) * 1.1) * Math.min(1, g) + .06 * g)); });
  return k.done();
}
/** A lip of earth on the walls of a dock. From farther off the ground is drawn coarser and may lie above their tops: between the two one would see the sky under
 *  the planet. `fit` raises the lip to the ground as it is drawn, and returns whether anything changed. ground: as for `dock`. */
export function lip(d, ground) {
  const k = new Kit(1), { s, xs, xe, back, qa, out, flare } = d, C = [[xe + flare, out], [xe, qa], [xe, -back], [xs, -back], [xs, qa], [xs - flare, out], [xe + flare, out]]; k.mat = X.earth; k.seed = 0;
  for (let c = 1; c < C.length; c++) {
    const a = C[c - 1], b = C[c], L = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.ceil(L / 1.2)), nx = (b[1] - a[1]) / L, nz = -(b[0] - a[0]) / L * s;
    for (let i = 0; i < n; i++) { const v = [[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]].map(([j, up]) => { const x = a[0] + (b[0] - a[0]) * j / n, z = (a[1] + (b[1] - a[1]) * j / n) * s; return k.v(x, ground(x, z) + up, z, nx, 0, nz, j * L / n, up, 0, 0); }); k.quad(...v); }
  }
  const m = k.done(), low = new Float32Array(m.n); for (let i = 0; i < m.n; i++) low[i] = ground(m.pos[i * 3], m.pos[i * 3 + 2]);
  m.fit = drawn => { let changed = false; for (let i = 0; i < m.n; i++) { const o = i * 3, y = i % 4 < 2 ? low[i] - .02 : low[i] + Math.min(6, Math.max(0, (drawn(m.pos[o], m.pos[o + 2]) || low[i]) - low[i] + .12)); if (Math.abs(m.pos[o + 1] - y) > .02) { m.pos[o + 1] = y; changed = true; } } return changed; };
  return m;
}
/** Heights between the points of such a grid. */
export const over = (d, { N, x0, q0, W, L, g }) => (x, z) => { const a = Math.min(N - 1.001, Math.max(0, (x - x0) / W * (N - 1))), b = Math.min(N - 1.001, Math.max(0, (z * d.s - q0) / L * (N - 1))), i = a | 0, j = b | 0, u = a - i, w = b - j; return (g[j * N + i] * (1 - u) + g[j * N + i + 1] * u) * (1 - w) + (g[j * N + N + i] * (1 - u) + g[j * N + N + i + 1] * u) * w; };
