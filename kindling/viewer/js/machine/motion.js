// How each rigid piece of a machine moves, as a closed form of one number T (seconds of machine time).
//
// A motion writes a 3 x 4 matrix (three rows of x y z t) for the rest-pose vertices. Being closed forms, they can be
// asked for any T, never drift, and cost nothing when the machine is off screen.
import { v3 } from './kit.js';

export const ROW = 12;
const id = (o, k) => { o.fill(0, k, k + 12); o[k] = o[k + 5] = o[k + 10] = 1; };
function spin(o, k, p, a, ang) {                        // rotation by ang about axis a through p
  const c = Math.cos(ang), s = Math.sin(ang), t = 1 - c, x = a[0], y = a[1], z = a[2];
  const m00 = t * x * x + c, m01 = t * x * y - s * z, m02 = t * x * z + s * y;
  const m10 = t * x * y + s * z, m11 = t * y * y + c, m12 = t * y * z - s * x;
  const m20 = t * x * z - s * y, m21 = t * y * z + s * x, m22 = t * z * z + c;
  o[k] = m00; o[k + 1] = m01; o[k + 2] = m02; o[k + 3] = p[0] - m00 * p[0] - m01 * p[1] - m02 * p[2];
  o[k + 4] = m10; o[k + 5] = m11; o[k + 6] = m12; o[k + 7] = p[1] - m10 * p[0] - m11 * p[1] - m12 * p[2];
  o[k + 8] = m20; o[k + 9] = m21; o[k + 10] = m22; o[k + 11] = p[2] - m20 * p[0] - m21 * p[1] - m22 * p[2];
}
const shift = (o, k, u, s) => { id(o, k); o[k + 3] = u[0] * s; o[k + 7] = u[1] * s; o[k + 11] = u[2] * s; };

/** The pin of a crank: radius r about `centre`, axis a, turning by angle(T). Basis (u, w) as in kit.basis. */
export class Pin {
  constructor(centre, a, u, w, r, angle) { Object.assign(this, { centre, a, u, w, r, angle }); this.p = [0, 0, 0]; }
  at(T, out = this.p) {
    const t = this.angle(T), c = Math.cos(t) * this.r, s = Math.sin(t) * this.r, { centre: C, u, w } = this;
    out[0] = C[0] + u[0] * c + w[0] * s; out[1] = C[1] + u[1] * c + w[1] * s; out[2] = C[2] + u[2] * c + w[2] * s;
    return out;
  }
}
/** Crank and slider: how far from the crank the far end of a rod of length L is, along unit e. */
export const slideAt = (pin, e, L, T) => {
  const p = pin.at(T), C = pin.centre, dx = p[0] - C[0], dy = p[1] - C[1], dz = p[2] - C[2], x = dx * e[0] + dy * e[1] + dz * e[2];
  return x + Math.sqrt(Math.max(1e-6, L * L - (dx * dx + dy * dy + dz * dz - x * x)));
};
/** Lift slowly, fall fast: the shape a cam or a trip gives. x = turns, result 0..1..0 */
export const lift = x => { x -= Math.floor(x); return x < .72 ? .5 - .5 * Math.cos(x / .72 * Math.PI) : x < .86 ? 1 - ((x - .72) / .14) ** 2 : 0; };

export const Motions = {
  still: () => (T, o, k) => id(o, k),
  turn: (p, a, angle) => (T, o, k) => spin(o, k, p, a, angle(T)),
  slide: (u, disp) => (T, o, k) => shift(o, k, u, disp(T)),
  /** Rod modelled lying along e from the crank centre: its near end follows the pin, its far end stays on the line. */
  rod: (pin, e, L) => {
    const a = pin.a, f = v3.cross(a, e), C = pin.centre;
    return (T, o, k) => {
      const p = pin.at(T), y = (p[0] - C[0]) * f[0] + (p[1] - C[1]) * f[1] + (p[2] - C[2]) * f[2];
      spin(o, k, C, a, -Math.asin(Math.max(-1, Math.min(1, y / L))));
      o[k + 3] += p[0] - C[0]; o[k + 7] += p[1] - C[1]; o[k + 11] += p[2] - C[2];
    };
  },
  /** Bellows leather or a spring: the plane at x0 (along u) stays, the plane at x1 moves with disp. */
  stretch: (u, x0, x1, disp) => (T, o, k) => {
    const s = disp(T) / (x1 - x0);
    for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) o[k + i * 4 + j] = (i === j ? 1 : 0) + s * u[i] * u[j]; o[k + i * 4 + 3] = -s * x0 * u[i]; }
  },
  /** A load riding a rope: along the path of points at `speed`, fading in at the far end and out at the drum. */
  ride: (pts, dist, offset) => {
    const len = []; let L = 0;
    for (let i = 1; i < pts.length; i++) { const l = v3.len(v3.sub(pts[i], pts[i - 1])); len.push(l); L += l; }
    return (T, o, k) => {
      let s = dist(T) + offset * L; s -= Math.floor(s / L) * L;
      const z = Math.min(1, s / .5, (L - s) / .5); let i = 0;
      while (i < len.length - 1 && s > len[i]) s -= len[i++];
      const t = s / len[i], a = pts[i], b = pts[i + 1];
      o.fill(0, k, k + 12); o[k] = o[k + 5] = o[k + 10] = Math.max(.001, z);
      for (let j = 0; j < 3; j++) o[k + j * 4 + 3] = a[j] + (b[j] - a[j]) * t;
    };
  }
};
