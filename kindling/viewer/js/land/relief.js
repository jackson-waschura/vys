// What water has made of the hills. Ground rises away from every river to a crest halfway to the next one, so ridges and
// ranges follow the net of rivers; and down those slopes run gullies, each fed by finer ones, with spurs between them.
//
// The slopes are kept on a net of points about 1.6 km apart, worked out once from the courses of the rivers. The gullies
// are a formula of the place and of the way the ground falls there.
import * as exact from '../exact.js';
import { dirs, faceCoords, FACES, RADIUS_KM } from '../grid.js';
import { lie, bare } from './shape.js';
import { noise, clamp, smooth, hash } from './noise.js';

const FINE = 6, RIM = 3, WIDE = .8, R_M = RADIUS_KM * 1000;        // points along a cell; points kept beyond a face's edge; how far a river is felt, in cells
const v = new Float64Array(3), o4 = new Float64Array(4);

/** pts, n, M, PER: the courses, as in rivers.js; above: how high each reach runs over the bottom of the great valleys at its two ends, in cells of distance from them. Between
 *  small streams there are only spurs, therefore, and the crests stand between the great rivers. Fills S.relief: `up` the rise of slopes and crests (m), `all` that and the recorded heights, for the way it falls. */
export function buildRelief(grid, S, { pts, n, M, PER, above }) {
  const K = grid.n * FINE, W = K + 1 + 2 * RIM, step = 2 / K, tan = new Float64Array(W), near = new Float32Array(6 * W * W).fill(9), up = new Float32Array(6 * W * W), all = new Float32Array(6 * W * W); for (let i = 0; i < W; i++) tan[i] = exact.tan((-1 + (i - RIM) * step) * Math.PI / 4);
  // how far, in cells, every point of the net is from a river
  const far = WIDE * S.cell, q = 1 / S.cell, room = Math.ceil(WIDE * FINE * 1.45);
  for (let r = 0; r < n; r++) for (let k = 0; k < M; k++) {
    const p = (r * PER + k + 1) * 3, h0 = above[r * 2] + (above[r * 2 + 1] - above[r * 2]) * k / M, climb = clamp(1.1 - 2 * h0, .42, 1), x = pts[p], y = pts[p + 1], z = pts[p + 2], ex = pts[p + 3] - x, ey = pts[p + 4] - y, ez = pts[p + 5] - z, l2 = 1 / (ex * ex + ey * ey + ez * ez);
    for (let f = 0; f < 6; f++) {
      const F = FACES, o = f * 9, w = x * F[o] + y * F[o + 1] + z * F[o + 2]; if (w < .45) continue; const a = (exact.atan((x * F[o + 3] + y * F[o + 4] + z * F[o + 5]) / w) * 4 / Math.PI + 1) / step + RIM, b = (exact.atan((x * F[o + 6] + y * F[o + 7] + z * F[o + 8]) / w) * 4 / Math.PI + 1) / step + RIM;
      if (a < -room || b < -room || a > W + room || b > W + room) continue; const i0 = Math.max(0, Math.ceil(a - room)), i1 = Math.min(W - 1, Math.floor(a + room)), j0 = Math.max(0, Math.ceil(b - room)), j1 = Math.min(W - 1, Math.floor(b + room));
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
        const A = tan[i], B = tan[j], X = F[o] + F[o + 3] * A + F[o + 6] * B, Y = F[o + 1] + F[o + 4] * A + F[o + 7] * B, Z = F[o + 2] + F[o + 5] * A + F[o + 8] * B, l = 1 / Math.sqrt(X * X + Y * Y + Z * Z), px = X * l - x, py = Y * l - y, pz = Z * l - z;
        let t = (px * ex + py * ey + pz * ez) * l2; t = t < 0 ? 0 : t > 1 ? 1 : t; const dx = px - ex * t, dy = py - ey * t, dz = pz - ez * t, d = Math.sqrt(dx * dx + dy * dy + dz * dz), at = (f * W + j) * W + i; if (d < far && d * q * climb + h0 < near[at]) near[at] = d * q * climb + h0;
      }
    }
  }
  for (let f = 0, at = 0; f < 6; f++) for (let j = 0; j < W; j++) for (let i = 0; i < W; i++, at++) {
    const o = f * 9, F = FACES, A = tan[i], B = tan[j], X = F[o] + F[o + 3] * A + F[o + 6] * B, Y = F[o + 1] + F[o + 4] * A + F[o + 7] * B, Z = F[o + 2] + F[o + 5] * A + F[o + 8] * B, l = 1 / Math.sqrt(X * X + Y * Y + Z * Z), x = X * l, y = Y * l, z = Z * l, c = faceCoords(x, y, z), g = grid.n, cell = c.f * g * g + clamp(Math.floor((c.b + 1) * g / 2), 0, g - 1) * g + clamp(Math.floor((c.a + 1) * g / 2), 0, g - 1);
    lie(S, cell, x, y, z, 900, o4); if (o4[0] <= -.2) continue; const e = rise(Math.min(near[at], WIDE), x * q, y * q, z * q, o4); up[at] = e; all[at] = e + o4[1];
  }
  S.relief = { K, W, up, all };
}
/** Every river's valley, cut into that net before anything finer is laid on it: from the water the ground rises only so steeply, for as far as that takes. So a mountain above a deep river comes down to it as one slope,
 *  with gullies and spurs of its own. (Cut only close by, the valley was a trench of one width through whatever stood there, and round a spring a pit.) D, STRIDE: the numbers of the courses, see rivers.js. Changes S.relief. */
export function carve(grid, S, { D, STRIDE, n, M, R }) {
  const { K, W, up, all } = S.relief, step = 2 / K, tan = new Float64Array(W), top = new Float32Array(6 * W * W).fill(1e9), base = new Float32Array(6 * W * W), hold = new Float32Array(6 * W * W).fill(-1e9), room = 7, F = FACES; for (let i = 0; i < W; i++) tan[i] = exact.tan((-1 + (i - RIM) * step) * Math.PI / 4);
  for (let r = 0; r < n; r++) for (let k = 0; k < M; k += 2) {
    const i = (r * (M + 1) + k) * STRIDE, e = i + 2 * STRIDE, x = D[i], y = D[i + 1], z = D[i + 2], ex = D[e] - x, ey = D[e + 1] - y, ez = D[e + 2] - z, l2 = 1 / (ex * ex + ey * ey + ez * ez || 1e-30);
    for (let f = 0; f < 6; f++) {
      const o = f * 9, w = x * F[o] + y * F[o + 1] + z * F[o + 2]; if (w < .45) continue; const a = (exact.atan((x * F[o + 3] + y * F[o + 4] + z * F[o + 5]) / w) * 4 / Math.PI + 1) / step + RIM, b = (exact.atan((x * F[o + 6] + y * F[o + 7] + z * F[o + 8]) / w) * 4 / Math.PI + 1) / step + RIM; if (a < -room || b < -room || a > W + room || b > W + room) continue;
      const i0 = Math.max(0, Math.ceil(a - room)), i1 = Math.min(W - 1, Math.floor(a + room)), j0 = Math.max(0, Math.ceil(b - room)), j1 = Math.min(W - 1, Math.floor(b + room));
      for (let j = j0; j <= j1; j++) for (let c = i0; c <= i1; c++) {
        const A = tan[c], B = tan[j], X = F[o] + F[o + 3] * A + F[o + 6] * B, Y = F[o + 1] + F[o + 4] * A + F[o + 7] * B, Z = F[o + 2] + F[o + 5] * A + F[o + 8] * B, l = 1 / Math.sqrt(X * X + Y * Y + Z * Z), px = X * l - x, py = Y * l - y, pz = Z * l - z; let t = (px * ex + py * ey + pz * ez) * l2; t = t < 0 ? 0 : t > 1 ? 1 : t; const dx = px - ex * t, dy = py - ey * t, dz = pz - ez * t, d = Math.max(0, Math.sqrt(dx * dx + dy * dy + dz * dz) * R_M - D[i + 6]), w0 = D[i + 4] + (D[e + 4] - D[i + 4]) * t + 2, h = w0 + D[i + 7] * d * (.62 + d * 2.2e-5), at = (f * W + j) * W + c; if (h < top[at]) { top[at] = h; base[at] = w0; } const b_ = w0 + 6 - D[i + 7] * Math.max(0, d - 300) * .9; if (b_ > hold[at]) hold[at] = b_;
      }
    }
  }
  const q = 1 / S.cell; for (let f = 0, at = 0; f < 6; f++) for (let j = 0; j < W; j++) for (let i = 0; i < W; i++, at++) {
    if (top[at] > 1e8) continue; const o = f * 9, A = tan[i], B = tan[j], X = F[o] + F[o + 3] * A + F[o + 6] * B, Y = F[o + 1] + F[o + 4] * A + F[o + 7] * B, Z = F[o + 2] + F[o + 5] * A + F[o + 8] * B, l = 1 / Math.sqrt(X * X + Y * Y + Z * Z), x = X * l, y = Y * l, z = Z * l, c = faceCoords(x, y, z), g = grid.n, cell = c.f * g * g + clamp(Math.floor((c.b + 1) * g / 2), 0, g - 1) * g + clamp(Math.floor((c.a + 1) * g / 2), 0, g - 1);
    lie(S, cell, x, y, z, 900, o4); if (o4[0] <= .02) continue; const now = bare(S, o4, 4000)(up[at]), high = (top[at] - base[at]) * (1 + .5 * noise(x * q * 1.3 + 3, y * q * 1.3, z * q * 1.3 + 9)) /* no two sides alike */, most = base[at] + high, k = 5 + .5 * high, s = Math.max(0, 1 - Math.abs(now - most) / k), low = Math.max((now < most ? now : most) - s * s * k * .25, hold[at]) /* but never away from under a stream that runs higher up */, cut = (low - now) / Math.max(.25, smooth(0, .4, o4[0]));
    if (cut < 0) { up[at] += cut; all[at] += cut; }
  }
}
const BROOK = .62;
/** Metres that a place d cells from the nearest river stands above (or below) what was recorded. */
function rise(d, x, y, z, [, up, , rough]) {
  const t = Math.min(1.5, d * 2.1), high = (rough * .75 + 8) * clamp(1 + 1.1 * noise(x * .17, y * .17, z * .17 + 4), .35, 1.7), crest = 1 + .75 * noise(x * .37 + 9, y * .37, z * .37) + .4 * noise(x * 1.7, y * 1.7 + 9, z * 1.7);
  // the height that was recorded for a cell is that of its brooks: from there down to the great rivers, and up to the crests, no two of them alike
  const by = t * (1.12 - .12 * t) - BROOK; return by > 0 ? high * by * 1.6 * Math.max(.35, crest) : Math.max(high * by, -up * .5 - 5);
}

/** out: [the rise of the slopes in metres; the way the whole ground climbs there, as metres in a metre: x y z; by how much that changes from one point of the net to the next; how fast the way down turns there, over the slope and along it, 1 / metres]. The same on both sides of a face's edge. */
export function slopes(S, x, y, z, out) {
  const { K, W, up, all } = S.relief, rim = (RIM - 1.5) * 2 / K, { f, a, b } = faceCoords(x, y, z), top = Math.max(Math.abs(a), Math.abs(b)); out[0] = out[1] = out[2] = out[3] = out[4] = out[5] = 0;
  if (top < 1 - rim) { patch(f, a, b, 1); }
  else { const F = FACES; let all_ = 0; for (let g = 0; g < 6; g++) { const o = g * 9, w = x * F[o] + y * F[o + 1] + z * F[o + 2]; if (w < .4) continue; const A = exact.atan((x * F[o + 3] + y * F[o + 4] + z * F[o + 5]) / w) * 4 / Math.PI, B = exact.atan((x * F[o + 6] + y * F[o + 7] + z * F[o + 8]) / w) * 4 / Math.PI, k = smooth(0, 2 * rim, 1 + rim - Math.max(Math.abs(A), Math.abs(B))); if (k > 0) { patch(g, A, B, k); all_ += k; } } const k = 1 / all_; out[0] *= k; out[1] *= k; out[2] *= k; out[3] *= k; out[4] *= k; out[5] *= k; }
  return out;
  function patch(f, a, b, share) { const m_ = Math.PI / 2 / K * R_M;
    const u = (a + 1) * K / 2 + RIM, w = (b + 1) * K / 2 + RIM, i = Math.floor(u), j = Math.floor(w), s = u - i, t = w - j, o = (f * W + j) * W + i, s2 = s * s, s3 = s2 * s, t2 = t * t, t3 = t2 * t;
    // cubic splines: smooth enough that not even the slope of the slope shows where the points of the net are
    A[0] = (1 - 3 * s + 3 * s2 - s3) / 6; A[1] = (3 * s3 - 6 * s2 + 4) / 6; A[2] = (-3 * s3 + 3 * s2 + 3 * s + 1) / 6; A[3] = s3 / 6; B[0] = (1 - 3 * t + 3 * t2 - t3) / 6; B[1] = (3 * t3 - 6 * t2 + 4) / 6; B[2] = (-3 * t3 + 3 * t2 + 3 * t + 1) / 6; B[3] = t3 / 6;
    dA[0] = (2 * s - 1 - s2) / 2; dA[1] = (3 * s2 - 4 * s) / 2; dA[2] = (1 + 2 * s - 3 * s2) / 2; dA[3] = s2 / 2; dB[0] = (2 * t - 1 - t2) / 2; dB[1] = (3 * t2 - 4 * t) / 2; dB[2] = (1 + 2 * t - 3 * t2) / 2; dB[3] = t2 / 2; const sr = s2 * (3 - 2 * s), tr = t2 * (3 - 2 * t) /* rounded, or how the slope turns would have an edge along the lines of the net, and the great gullies a ruled one */; cB[0] = 1 - tr; cB[1] = 3 * tr - 2; cB[2] = 1 - 3 * tr; cB[3] = tr;
    let e = 0, gu = 0, gv = 0, curve = 0, uu2 = 0, uv2 = 0, vv2 = 0; for (let n = 0; n < 4; n++) { const q = o + (n - 1) * W - 1, h0 = all[q], h1 = all[q + 1], h2 = all[q + 2], h3 = all[q + 3], h = h0 * A[0] + h1 * A[1] + h2 * A[2] + h3 * A[3]; e += (up[q] * A[0] + up[q + 1] * A[1] + up[q + 2] * A[2] + up[q + 3] * A[3]) * B[n]; gu += (h0 * dA[0] + h1 * dA[1] + h2 * dA[2] + h3 * dA[3]) * B[n]; gv += h * dB[n]; vv2 += h * cB[n]; uu2 += (h0 * (1 - sr) + h1 * (3 * sr - 2) + h2 * (1 - 3 * sr) + h3 * sr) * B[n]; uv2 += (h0 * dA[0] + h1 * dA[1] + h2 * dA[2] + h3 * dA[3]) * dB[n]; }
    curve = uu2 + vv2; { const g2 = gu * gu + gv * gv; const over = uu2 * gv * gv - 2 * uv2 * gu * gv + vv2 * gu * gu, on = uv2 * (gu * gu - gv * gv) + (vv2 - uu2) * gu * gv; out[5] += Math.sqrt(over * over + on * on) / ((g2 + .01) * Math.sqrt(g2 + .01)) / m_ * share; }
    // the two directions of the face's net at this place, and the slope that climbs so much along each
    const F = FACES, k = f * 9, P = exact.tan(a * Math.PI / 4), Q = exact.tan(b * Math.PI / 4), r = 1 / Math.sqrt(1 + P * P + Q * Q), du = (1 + P * P) * r, dv = (1 + Q * Q) * r, m = Math.PI / 2 / K * R_M;       // metres from one point to the next, before the bend of the globe
    const p1 = du * (1 - P * P * r * r), p2 = -du * P * Q * r * r, p3 = -du * P * r * r, q1 = -dv * P * Q * r * r, q2 = dv * (1 - Q * Q * r * r), q3 = -dv * Q * r * r;          // tangents in the face's own axes: u, v, outwards
    const uu = p1 * p1 + p2 * p2 + p3 * p3, vv = q1 * q1 + q2 * q2 + q3 * q3, uv = p1 * q1 + p2 * q2 + p3 * q3, det = 1 / (uu * vv - uv * uv) / m, cu = (gu * vv - gv * uv) * det, cv = (gv * uu - gu * uv) * det, U = cu * p1 + cv * q1, V = cu * p2 + cv * q2, N = cu * p3 + cv * q3;
    out[0] += e * share; out[4] += curve / m * share; out[1] += (F[k + 3] * U + F[k + 6] * V + F[k] * N) * share; out[2] += (F[k + 4] * U + F[k + 7] * V + F[k + 1] * N) * share; out[3] += (F[k + 5] * U + F[k + 8] * V + F[k + 2] * N) * share;
  }
}
/** Do two shapes of one planet have the same slopes in a small square (i, j) of a face, `per` of them along a cell? */
export function sameSlopes(S, T, f, i, j, per) {
  const { W, up, all } = S.relief, a = T.relief, k = FINE / per, i0 = Math.max(0, Math.floor(i * k) + RIM - 2), i1 = Math.min(W - 1, Math.ceil((i + 1) * k) + RIM + 2), j1 = Math.min(W - 1, Math.ceil((j + 1) * k) + RIM + 2);
  for (let y = Math.max(0, Math.floor(j * k) + RIM - 2); y <= j1; y++) for (let x = i0; x <= i1; x++) { const o = (f * W + y) * W + x; if (Math.abs(up[o] - a.up[o]) > .02 || Math.abs(all[o] - a.all[o]) > .02) return false; } return true;
}
const A = new Float64Array(4), B = new Float64Array(4), dA = new Float64Array(4), dB = new Float64Array(4), cB = new Float64Array(4);

const sine = t => { t -= Math.floor(t); if (t > .5) t -= 1; const y = 8 * t - 16 * t * Math.abs(t); return .225 * (y * Math.abs(y) - y) + y; };       // of t turns
const WAVE = [7600, 3400, 1500, 680, 320, 155, 74], DEEP = [.14, .13, .09, .06, .055, .05, .05], CALM = [3.6, 0, 6, .8, 7.5, 1.6, 7.5, 1.6, 7.5, 1.6, 7.5, 1.6, 7.5, 1.6], CELL = 1.6;              // metres from gully to gully; the size of the balls within which a gully runs straight, in such widths
/** The gullies: metres to add to ground that climbs by g (x y z, metres in a metre) at a place, and by `curve` more or less a little further on: along a crest or a valley's bottom, where the slope turns round, there are none. scale: metres below which detail is left out; clear: how far off the next valley's floor is: great spurs end well before it, or they would end in cliffs. */
export function gullies(x, y, z, g1, g2, g3, curve, bend, scale, clear = 1e9) {
  if (clear <= 0) return 0; let sum = 0; const s0 = Math.sqrt(g1 * g1 + g2 * g2 + g3 * g3), round = Math.abs(curve) / (s0 + .01); if (round > 7.5) return 0;
  for (let i = 0; i < WAVE.length; i++) {
    const L = WAVE[i], show = scale > 0 ? smooth(2.2, 4.4, L / scale) : 1; if (show <= 0) break; const fan = 1 / (1 + bend * bend * L * L); const s = Math.sqrt(g1 * g1 + g2 * g2 + g3 * g3); if (s < 1e-5) break;
    const k = 1 / s, turned = i < 5 ? .75 * noise(x * R_M / (L * 2.3) + 11 * i, y * R_M / (L * 2.3) + 5, z * R_M / (L * 2.3)) : 0, k1 = k * (1 - turned * turned * .5), k2 = k * turned /* never dead straight */, sx = (y * g3 - z * g2) * k1 + g1 * k2, sy = (z * g1 - x * g3) * k1 + g2 * k2, sz = (x * g2 - y * g1) * k1 + g3 * k2, f = R_M / (L * CELL), X = x * f + 40 + i * 17, Y = y * f + 40, Z = z * f + 40, I = Math.floor(X - .5), J = Math.floor(Y - .5), H = Math.floor(Z - .5); let C = 0, S = 0, all = 0;
    for (let e = 0; e < 8; e++) { const a = I + (e & 1), b = J + (e >> 1 & 1), c = H + (e >> 2), dx = X - a - .5, dy = Y - b - .5, dz = Z - c - .5; let w = 1 - (dx * dx + dy * dy + dz * dz); if (w <= 0) continue; w *= w; const t = (dx * sx + dy * sy + dz * sz) * CELL + hash(a, b, c + i * 977); C += w * sine(t + .25); S += w * sine(t); all += w; }
    all = 1 / (all || 1); C *= all; S *= all; const m = Math.sqrt(C * C + S * S + .16) * .9; C /= m; S /= m;
    const h = L * DEEP[i] * Math.min(s * s / (s + .007), .6) / (1 + s) * fan /* round a summit the ways down part, and so would the gullies: folds that fan out of one point, as in cloth tied with a string. Great ones begin further off */ * smooth(.15, .75, s / s0) /* where the gullies above have made it level, all ways are down, and finer ones would run in rings */; sum += h * show * smooth(CALM[i * 2], CALM[i * 2 + 1], round) * (C - .15) * smooth(0, Math.min(1300, L * .5 + 100), clear); const turn = -h * 6.2832 / L * S * .8; g1 += sx * turn; g2 += sy * turn; g3 += sz * turn;
  }
  return sum;
}
