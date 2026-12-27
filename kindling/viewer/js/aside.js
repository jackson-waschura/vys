// What steps aside in a town: the houses that hide what is being looked at, and the odds and ends in a yard while its machine stands there.
// Both go gradually and as a whole, each for itself: nothing is ever cut through, and nothing stays half gone.
import { M, RELIEF } from './grid.js';
import { FOOT, CAT } from './town.js';

const MOST = 12, NEAR = 110, { abs, min, max, cos, sin, hypot } = Math;               // NEAR: metres from the point looked at up to which anything steps aside
/** For the shaders: how much of a thing has stepped aside, 0..1. `slotOf` is set by town(). Categories of what lies in an empty yard end in .5. */
export const ASIDE_GLSL = /* glsl */`
float slotOf = -1.; uniform vec4 uGone[${MOST}]; uniform float uBusy, uThere[32];
float goneOf(float cat, float idx) { for (int i = 0; i < ${MOST}; i++) { vec4 g = uGone[i]; if (g.x < 0.) break; if (g.x == slotOf && abs(g.y - cat) + abs(g.z - idx) < .01) return g.w; } return 0.; }
float idleOf(float cat, float idx) { return fract(cat) < .4 || uBusy != slotOf ? 1. : 1. - uThere[clamp((int(cat) - 2) * 8 + int(idx + .5), 0, 31)]; }`;

/** Of a plan: all that is tall enough to hide something, as turned boxes. tall(kind): metres at size 1. */
export const tallOnes = (items, up, tall) => items.filter(i => tall(i[0]) * i[5] > 2.4 && FOOT[i[0]]).map(([k, x, z, yaw, size, height, cat, index, , at]) => {
  const f = FOOT[k], c = cos(yaw), s = sin(yaw), a = (f[0] + f[2]) / 2 * size, b = (f[1] + f[3]) / 2 * size, y = (at - up) * RELIEF; return { x: x + c * a + s * b, z: z - s * a + c * b, c, s, u: (f[2] - f[0]) / 2 * size, v: (f[3] - f[1]) / 2 * size, top: y + tall(k) * height, cat, index }; });

/** Does this box hide the spot `to` from `eye`, or stand about the eye itself? [x, y, z] in metres round the seat. more: metres to spare, larger for what is aside already, so that nothing flutters. */
export function hides(b, eye, to, more = 0) {
  const g = .8 + more, local = p => { const x = p[0] - b.x, z = p[2] - b.z; return [b.c * x - b.s * z, b.s * x + b.c * z]; }, [ex, ez] = local(eye), [tx, tz] = local(to);
  if (abs(ex) < b.u + g + 1 && abs(ez) < b.v + g + 1 && eye[1] < b.top + g) return true;                      // it stands about the eye
  if (abs(tx) < b.u && abs(tz) < b.v) return false;                                                             // it is what one looks at
  let lo = 0, hi = 1; for (const [a, d, w] of [[ex, tx - ex, b.u + g], [ez, tz - ez, b.v + g]]) { if (abs(d) < 1e-6) { if (abs(a) > w) return false; continue; } const p = (-w - a) / d, q = (w - a) / d; lo = max(lo, min(p, q)); hi = min(hi, max(p, q)); }
  const y = t => eye[1] + (to[1] - eye[1]) * t; return lo < hi && lo < .97 && min(y(lo), y(hi)) < b.top + g * .5;
}

export class Aside {
  constructor() { this.uniforms = { uGone: { value: new Float32Array(MOST * 4).fill(-1) }, uBusy: { value: -1 }, uThere: { value: new Float32Array(32) } }; this.list = []; this.key = null; this.at = []; this.was = new Float32Array(32); this.eye = [0, 0, 0]; this.to = [0, 0, 0]; this.tick = 0; }
  /** towns: Map uid -> those on screen, {slot, near (km from the middle of its cell), dir, X, Z, plan: {tall}}; at(slot, out): the seat from the eye; look: the point looked at from the eye, in planet radii; dist: metres to it. true: the cloth has to be painted again. */
  update(towns, at, look, dist, dt, shop, still) {
    const { list, eye, to } = this; let paint = false; const look_ = still || dist >= NEAR || this.tick++ % 4 === 0; if (look_) for (const g of list) g.want = false;
    if (dist < NEAR && look_) for (const s of towns.values()) if (s.near < 8 && s.plan?.tall) {
      const o = at(s), dot = (p, q) => (p.x * q.x + p.y * q.y + p.z * q.z) / M; eye[0] = -dot(o, s.X); eye[1] = -dot(o, s.dir); eye[2] = -dot(o, s.Z); to[0] = eye[0] + dot(look, s.X); to[1] = eye[1] + dot(look, s.dir); to[2] = eye[2] + dot(look, s.Z); if (hypot(to[0], to[2]) > 700) continue;
      for (const b of s.plan.tall) { if (min(hypot(b.x - eye[0], b.z - eye[2]), hypot(b.x - to[0], b.z - to[2])) > dist + 14 || !(s.counts[b.cat | 0] * max(1, s.held[b.cat | 0] / (s.counts[b.cat | 0] || 1)) > b.index)) continue; let g = null; for (const e of list) if (e.b === b && e.slot === s.slot) g = e; if (!hides(b, eye, to, g ? 1.6 : 0)) continue; if (g) g.want = true; else if (list.length < MOST) list.push({ b, slot: s.slot, cat: b.cat, index: b.index, much: 0, want: true }); }
    }
    for (let i = list.length - 1; i >= 0; i--) { const g = list[i]; g.much = still ? +g.want : min(1, max(0, g.much + (g.want ? dt : -dt) * 3.2)); if (g.much <= 0 && !g.want) list.splice(i, 1); }
    const G = this.uniforms.uGone.value; for (let i = 0; i < MOST; i++) { const g = list[i]; G[i * 4] = g ? g.slot : -1; if (g) { G[i * 4 + 1] = g.cat; G[i * 4 + 2] = g.index; G[i * 4 + 3] = g.much * g.much * (3 - 2 * g.much); } }
    let sum = 0; for (const g of list) sum += Math.round(g.much * 4) * (1 + g.slot * 97 + g.cat * 13 + g.index); if (sum !== this.sum) { this.sum = sum; paint = true; }      // the shadow goes too, in four steps
    // machines that stand in a yard now
    const U = this.uniforms, s = shop ? towns.get(shop.uid) : null, T = U.uThere.value, key = s ? shop.epoch + '|' + s.slot : ''; if (key !== this.key) { this.key = key; this.at.length = 0; if (s) for (const m of shop.machines) { let best = 18, k = -1; for (let c = 2; c < 6; c++) (s.plan.works?.[c] || []).forEach((w, i) => { const d = hypot(w.x - (m.cx ?? m.x), w.z - (m.cz ?? m.z)); if (d < best && i < 8) { best = d; k = (c - 2) * 8 + i; } }); if (k >= 0) this.at.push([m, k]); } }
    T.fill(0); U.uBusy.value = s ? s.slot : -1; for (const [m, k] of this.at) T[k] = max(T[k], m.there ?? 1); for (let i = 0; i < 32; i++) if (abs(T[i] - this.was[i]) > .06 || T[i] !== this.was[i] && (T[i] === 0 || T[i] === 1)) { this.was[i] = T[i]; paint = true; }
    return paint;
  }
  /** How much is left of a thing, for the probe. */
  left(slot, cat, index) { for (const g of this.list) if (g.slot === slot && g.cat === cat && g.index === index) return 1 - g.much; return 1; }
}
