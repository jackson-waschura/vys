// The shapes that towns, woods and roads are made of. Metres, y up, standing on y = 0, front towards +z.
// Attributes: position; normal; aPart = [part, u, v, pivot]: what a surface is made of (PART), its own flat
// coordinates in metres for windows, planks and shingles, and for moving parts the height of the axle.
import * as THREE from 'three';

export const PART = { wall: 0, roof: 1, wood: 2, stone: 3, ember: 4, flag: 5, wheel: 6, sails: 7, dark: 8, leaf: 9, trunk: 10, hay: 11, cloth: 12, spoil: 13, load: 14, earth: 15, way: 16, plank: 17 };          // way: a road's own surface, u metres from its middle, v metres to where the road takes over; plank: v metres along the bridge

class Shape {
  constructor() { this.p = []; this.n = []; this.a = []; this.pivot = 0; }
  tri(a, b, c, part, uv, smooth) {
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; const l = Math.hypot(x, y, z) || 1; x /= l; y /= l; z /= l;
    [a, b, c].forEach((q, i) => { this.p.push(q[0], q[1], q[2]); this.n.push(...(smooth ? smooth[i] : [x, y, z])); this.a.push(part, uv[i][0], uv[i][1], this.pivot); });
  }
  /** Corners anticlockwise seen from outside. u runs a -> b, v runs a -> d. */
  quad(a, b, c, d, part) {
    const w = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), h = Math.hypot(d[0] - a[0], d[1] - a[1], d[2] - a[2]), w2 = Math.hypot(c[0] - d[0], c[1] - d[1], c[2] - d[2]), o = (w - w2) / 2;
    const u = [[-w / 2, 0], [w / 2, 0], [w / 2 - o, h], [-w / 2 + o, h]];
    this.tri(a, b, c, part, [u[0], u[1], u[2]]); this.tri(a, c, d, part, [u[0], u[2], u[3]]);
  }
  box(x, y, z, w, h, d, part, top = part, taper = 1) {
    const X = w / 2, Z = d / 2, x2 = X * taper, z2 = Z * taper, P = (sx, sz, up) => [x + sx * (up ? x2 : X), y + (up ? h : 0), z + sz * (up ? z2 : Z)];
    this.quad(P(-1, 1), P(1, 1), P(1, 1, 1), P(-1, 1, 1), part); this.quad(P(1, -1), P(-1, -1), P(-1, -1, 1), P(1, -1, 1), part);
    this.quad(P(1, 1), P(1, -1), P(1, -1, 1), P(1, 1, 1), part); this.quad(P(-1, -1), P(-1, 1), P(-1, 1, 1), P(-1, -1, 1), part);
    if (top !== null) this.quad(P(-1, 1, 1), P(1, 1, 1), P(1, -1, 1), P(-1, -1, 1), top);          // null: under a roof, where it would only glint through the joint
  }
  /** Turned body: rings of [radius, y], `sides` around. */
  turned(rings, sides, part, x = 0, z = 0, phase = 0) {
    for (let r = 0; r + 1 < rings.length; r++) for (let i = 0; i < sides; i++) {
      const pt = (k, q) => { const a = (q / sides + phase) * 2 * Math.PI; return [x + Math.sin(a) * rings[k][0], rings[k][1], z + Math.cos(a) * rings[k][0]]; };
      const pp = Array.isArray(part) ? part[r] : part;
      const a = pt(r, i), b = pt(r, i + 1), c = pt(r + 1, i + 1), d = pt(r + 1, i);
      if (rings[r + 1][0] < 1e-3) this.tri(a, b, c, pp, [[i, 0], [i + 1, 0], [i + .5, 3]]);
      else if (rings[r][0] < 1e-3) this.tri(a, c, d, pp, [[i, 0], [i + 1, 1], [i, 1]]);
      else this.quad(a, b, c, d, pp);
    }
  }
  /** Gable roof with its ridge along z. */
  gable(x, y, z, w, h, d, over, part, wall) {
    const X = w / 2, Z = d / 2, O = over, drop = O * h / X, L = X + O, F = Z + O;
    this.quad([x + L, y - drop, z + F], [x + L, y - drop, z - F], [x, y + h, z - F], [x, y + h, z + F], part);
    this.quad([x - L, y - drop, z - F], [x - L, y - drop, z + F], [x, y + h, z + F], [x, y + h, z - F], part);
    const w0 = y - .04; this.tri([x - X, w0, z + Z], [x + X, w0, z + Z], [x, y + h, z + Z], wall, [[-X, 9], [X, 9], [0, 9 + h]]);
    this.tri([x + X, w0, z - Z], [x - X, w0, z - Z], [x, y + h, z - Z], wall, [[-X, 9], [X, 9], [0, 9 + h]]);
    // the thickness of the eaves, so a roof has an edge
    const e = .22;
    this.quad([x - L, y - drop - e, z + F], [x, y + h - e, z + F], [x, y + h, z + F], [x - L, y - drop, z + F], PART.wood);
    this.quad([x, y + h - e, z + F], [x + L, y - drop - e, z + F], [x + L, y - drop, z + F], [x, y + h, z + F], PART.wood);
    this.quad([x, y + h - e, z - F], [x - L, y - drop - e, z - F], [x - L, y - drop, z - F], [x, y + h, z - F], PART.wood);
    this.quad([x + L, y - drop - e, z - F], [x, y + h - e, z - F], [x, y + h, z - F], [x + L, y - drop, z - F], PART.wood);
  }
  /** Hipped roof, ridge along z of length r. */
  hip(x, y, z, w, h, d, over, r, part) {
    const X = w / 2 + over, Z = d / 2 + over, k = r / 2, q = y - over * .5, t = y + h;
    this.quad([x + X, q, z + Z], [x + X, q, z - Z], [x, t, z - k], [x, t, z + k], part); this.quad([x - X, q, z - Z], [x - X, q, z + Z], [x, t, z + k], [x, t, z - k], part);
    const Lh = Math.hypot(X, h);
    this.tri([x - X, q, z + Z], [x + X, q, z + Z], [x, t, z + k], part, [[-X, 0], [X, 0], [0, Lh]]); this.tri([x + X, q, z - Z], [x - X, q, z - Z], [x, t, z - k], part, [[-X, 0], [X, 0], [0, Lh]]);
  }
  beam(a, b, w, part) {
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(...d), t = Math.abs(d[1]) > .9 * l ? [1, 0, 0] : [0, 1, 0];
    let u = [d[1] * t[2] - d[2] * t[1], d[2] * t[0] - d[0] * t[2], d[0] * t[1] - d[1] * t[0]]; const ul = Math.hypot(...u); u = u.map(q => q / ul * w / 2);
    let v = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]].map(q => q / l);
    const P = (e, i, j) => [e[0] + u[0] * i + v[0] * j, e[1] + u[1] * i + v[1] * j, e[2] + u[2] * i + v[2] * j];
    for (const [i, j, k, m] of [[-1, -1, 1, -1], [1, -1, 1, 1], [1, 1, -1, 1], [-1, 1, -1, -1]]) this.quad(P(a, i, j), P(a, k, m), P(b, k, m), P(b, i, j), part);
  }
  /** A tuft: a lumpy ball whose normals are round, so it shades like a knot of wool. */
  knot(x, y, z, rx, ry, part, seed, detail = 0) {
    const g = new THREE.IcosahedronGeometry(1, detail), q = g.attributes.position.array;
    const pt = i => { const a = q[i * 3], b = q[i * 3 + 1], c = q[i * 3 + 2], k = 1 + .17 * Math.sin(a * 5.1 + seed) * Math.cos(b * 4.3 - seed * 2) + .10 * Math.sin(c * 7 + seed * 3); return [[x + a * rx * k, y + b * ry * k, z + c * rx * k], [a, b * .85 + .15, c]]; };
    for (let i = 0; i < q.length / 3; i += 3) { const [a, na] = pt(i), [b, nb] = pt(i + 1), [c, nc] = pt(i + 2); this.tri(a, b, c, part, [[a[0], a[1]], [b[0], b[1]], [c[0], c[1]]], [na, nb, nc]); }
    g.dispose();
  }
  build() {
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.p, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(this.n, 3)); g.setAttribute('aPart', new THREE.Float32BufferAttribute(this.a, 4));
    g.instanceCount = 0;
    return g;
  }
}

const W = PART.wall, R = PART.roof, T = PART.wood, S = PART.stone;
/** One storey of a needle tree, with normals that go round it, so that it is soft to look at. Its boughs reach out in five points, the rim drawn in and up between them, or from above it would be a paving stone. */
const fir = (s, rings, phase) => { const from = s.p.length, sides = 10; s.turned(rings, sides, PART.leaf, 0, 0, phase); for (let i = from; i < s.p.length; i += 3) {
  const l = Math.hypot(s.p[i], s.p[i + 2]), up = l < .05 ? .9 : .42, k = Math.sqrt(1 - up * up) / (l || 1); s.n[i] = l < .05 ? 0 : s.p[i] * k; s.n[i + 1] = l < .05 ? 1 : up; s.n[i + 2] = l < .05 ? 0 : s.p[i + 2] * k;
  if (l > rings[0][0] * .6 && Math.round((Math.atan2(s.p[i], s.p[i + 2]) / (2 * Math.PI) - phase) * sides + sides * 2) % 2) { s.p[i] *= .74; s.p[i + 2] *= .74; s.p[i + 1] += .22; } } };
const chance = seed => () => { seed = Math.imul(seed ^ (seed >>> 15), 0x2c1b3c6d) + 0x6d2b79f5 | 0; const x = Math.imul(seed ^ (seed >>> 12), 0x297a2d39); return ((x ^ (x >>> 15)) >>> 0) / 4294967296; };
/** What is left of a broad tree when its leaves have fallen: the stem goes on up into the crown and forks three times. Each branch is one long triangle on its middle line, which the
 *  shader (TREE_VERT) turns to the eye: aPart = trunk, 100, side -1 or 1 (0 at the tip), half its width. A thing of its own, drawn only where it freezes. */
export function boughs() {
  const s = new Shape(), rnd = chance(77), branch = (a, b, w) => { const l = Math.hypot(b[0], b[2], .8), n = [b[0] / l, .55, b[2] / l]; s.tri(a, a, b, PART.trunk, [[100, -1], [100, 1], [100, 0]], [n, n, n]); for (let i = s.a.length - 12; i < s.a.length; i += 4) s.a[i + 3] = w; };
  const on = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t), rim = (a, h, k) => { const q = Math.sqrt(Math.max(.05, 1 - ((h - 4.6) / 2.75) ** 2)) * 2.55 * k; return [Math.sin(a) * q, h, Math.cos(a) * q]; };
  const main = [[[0, 1.5, 0], rim(.4, 7.2, .8), .5, .26]]; for (let i = 0; i < 6; i++) { const a = i / 6 * 6.2832 + rnd() * .6; main.push([[0, 1.7 + i * .32, 0], rim(a, 3.7 + (i * 5 % 6) * .55, .9), a, .15]); }
  for (const [a, b, turn, w] of main) { branch(a, b, w); for (let k = 0; k < 4; k++) { const f = on(a, b, .34 + k * .17), way = turn + (k & 1 ? 1 : -1) * (.55 + .5 * rnd()), e = rim(way, Math.min(7.1, f[1] + .9 + rnd() * 1.3), .97), t = on(f, e, .62 + .2 * rnd()); branch(f, t, w * .45); for (let q = 0; q < 2; q++) { const g = on(f, t, .45 + q * .3), o = way + (q ? -.6 : .7), h = [g[0] + Math.sin(o) * .62, g[1] + .45 + rnd() * .5, g[2] + Math.cos(o) * .62]; branch(g, h, .032); } } }
  return s.build();
}
const MAKE = {
  hut(s) { s.turned([[2.75, -1], [2.6, 1.75]], 9, W); s.turned([[3.5, 1.35], [2.35, 2.9], [.95, 4.35], [0, 4.95]], 9, R); s.box(0, 0, 2.62, 1.1, 1.75, .25, PART.dark); },
  gable(s) { s.box(0, -1, 0, 6, 3.7, 8.4, W, null); s.gable(0, 2.7, 0, 6, 3.0, 8.4, .62, R, W); s.box(1.75, 3, -2.2, .9, 3.5, .9, S, PART.dark); s.box(-3.9, -1, 1.2, 2.2, 2.8, 4, W); s.quad([-5.4, 1.65, 3.4], [-3, 2.65, 3.4], [-3, 2.65, -1], [-5.4, 1.65, -1], R); },
  hip(s) { s.box(0, -1, 0, 7.6, 4, 9.6, W); s.hip(0, 3, 0, 7.6, 3.1, 9.6, .7, 3.4, R); s.box(0, 3.4, -4.3, 1, 3.8, 1, S, PART.dark); s.box(4.6, -1, 2, 3.6, 3.1, 4.6, W); s.hip(4.9, 2.1, 2, 3.6, 1.6, 4.6, .5, 1.6, R); },
  store(s) { for (const x of [-2, 2]) for (const z of [-2.6, 2.6]) s.box(x, -1, z, .6, 2, .6, S); s.box(0, 1, 0, 5.4, 3.6, 6.8, T, T, 1.08); s.hip(0, 4.6, 0, 5.8, 3.4, 7.2, .9, 1.4, R); s.box(0, 1.3, 3.55, 1.5, 2.1, .3, PART.dark); s.beam([0, .1, 5.6], [0, 1.2, 3.6], .9, T); },
  hall(s) {
    s.box(0, -1, 0, 12, 1.9, 18.5, S); s.box(0, .9, 0, 9.6, 4.2, 16, W); s.hip(0, 4.9, 0, 10, 2.6, 16.4, 1.5, 12, R); s.box(0, 6.4, 0, 5, 1.6, 10.6, W, null); s.gable(0, 8, 0, 5, 3.2, 10.6, 1, R, W);
    s.beam([-1.3, 12.4, 6.3], [1.1, 10.2, 6.3], .24, T); s.beam([1.3, 12.4, 6.3], [-1.1, 10.2, 6.3], .24, T); s.beam([-1.3, 12.4, -6.3], [1.1, 10.2, -6.3], .24, T); s.beam([1.3, 12.4, -6.3], [-1.1, 10.2, -6.3], .24, T);
    for (const x of [-4, -1.4, 1.4, 4]) s.box(x, .9, 9, .5, 4, .5, T); s.box(0, .9, 8.1, 2, 3, .2, PART.dark);
    s.box(6.8, -1, 8, .3, 14.5, .3, T); for (let i = 0; i < 5; i++) s.quad([6.95 + i * .85, 10.1, 8], [7.8 + i * .85, 10.1, 8], [7.8 + i * .85, 13.2, 8], [6.95 + i * .85, 13.2, 8], PART.flag);
  },
  shed(s) { for (const x of [-3.2, 3.2]) for (const z of [-2.4, 2.4]) s.box(x, -1, z, .35, z > 0 ? 4.3 : 3.7, .35, T); s.quad([-4, 3.3, 3.2], [4, 3.3, 3.2], [4, 2.6, -3.2], [-4, 2.6, -3.2], R); s.quad([-4, 2.55, -3.2], [4, 2.55, -3.2], [4, 3.25, 3.2], [-4, 3.25, 3.2], T); s.box(-3.1, -1, 0, .2, 3, 4.8, T); s.box(1.2, -.2, -1.2, 2.2, 1.1, 1, T); s.box(-1.2, -.2, .6, 1, .9, 1, S); s.box(5.2, -.3, .4, 1.4, 1.1, 2.6, PART.load); },
  mill(s) {
    s.box(-3, -1.5, 0, 7, 5.4, 8, W, null); s.gable(-3, 3.9, 0, 7, 3.3, 8, .6, R, W); s.box(1.2, -2.5, 0, 1.3, 3.6, 5.6, S);
    s.pivot = 1.35; const r = 2.9, x0 = 2.1, x1 = 3.5;                                                       // turns about x
    for (let i = 0; i < 12; i++) {
      const a = i / 12 * 2 * Math.PI, b = (i + 1) / 12 * 2 * Math.PI, P = (x, q, k) => [x, 1.35 + Math.sin(q) * k, Math.cos(q) * k];
      for (const x of [x0, x1]) { s.quad(P(x, a, r), P(x, b, r), P(x, b, r - .4), P(x, a, r - .4), PART.wheel); s.quad(P(x, b, r), P(x, a, r), P(x, a, r - .4), P(x, b, r - .4), PART.wheel); }
      s.quad(P(x0, a, r - .75), P(x1, a, r - .75), P(x1, a, r + .15), P(x0, a, r + .15), PART.wheel); s.quad(P(x1, a, r - .75), P(x0, a, r - .75), P(x0, a, r + .15), P(x1, a, r + .15), PART.wheel);
      if (i % 3 === 0) s.beam([2.8, 1.35, 0], P(2.8, a, r - .2), .22, PART.wheel);
    }
    s.beam([.4, 1.35, 0], [3.8, 1.35, 0], .4, PART.wheel); s.pivot = 0;
  },
  windmill(s) {
    s.turned([[3.3, -1], [3, 1.2], [2.15, 9]], 8, [S, W], 0, 0, 1 / 16); s.turned([[2.6, 8.8], [1.7, 10.6], [0, 11.5]], 8, R, 0, 0, 1 / 16); s.box(0, 0, 3, 1.2, 2.1, .4, PART.dark);
    s.pivot = 9.6;                                                                                              // turns about z
    s.beam([0, 9.6, 1.2], [0, 9.6, 3.5], .45, PART.sails);
    for (let i = 0; i < 4; i++) {
      const a = i * Math.PI / 2, c = Math.cos(a), n = Math.sin(a), P = (u, v, z) => [u * c - v * n, 9.6 + u * n + v * c, z];
      s.beam([0, 9.6, 3.3], P(0, 7.4, 3.3), .2, PART.sails);
      const A = P(.12, 1.7, 3.3), B = P(1.7, 1.7, 3.05), C = P(1.7, 7.2, 3.05), D = P(.12, 7.2, 3.3); const part = PART.cloth; s.quad(A, B, C, D, part); s.quad(B, A, D, C, part);
    }
    s.pivot = 0;
  },
  furnace(s) {
    s.turned([[2.5, -1], [2.35, 2.2], [1.25, 4.6], [.95, 8.6], [1.12, 9.2]], 9, [S, S, S, S], 0, -1); s.turned([[1.12, 9.2], [.72, 9.1]], 9, PART.dark, 0, -1);
    s.box(0, 0, 1.35, 1.3, 1.35, .5, S); s.box(0, .15, 1.5, .85, .85, .3, PART.ember);
    for (const x of [-3.6, 3.6]) s.box(x, -1, 3.2, .3, 3.9, .3, T); s.quad([-4.2, 2.75, 4], [4.2, 2.75, 4], [4.2, 3.7, .9], [-4.2, 3.7, .9], R); s.quad([4.2, 2.7, 4], [-4.2, 2.7, 4], [-4.2, 3.65, .9], [4.2, 3.65, .9], T);
    s.box(4.4, -.5, -1.6, 2.6, 1.9, 3, PART.dark, PART.dark, .5); s.box(-4.2, -.4, -1.4, 2, 1.4, 2.4, PART.spoil, PART.spoil, .55);
  },
  headframe(s) { for (const [x, z] of [[-1.7, -1.7], [1.7, -1.7], [-1.7, 1.7], [1.7, 1.7]]) s.beam([x * 1.35, -1, z * 1.35], [x * .3, 9, z * .3], .36, T); for (const y of [2.6, 5.6]) for (const u of [-1, 1]) { const k = 1.35 * 1.7 * (1 - (y + 1) / 10 * .78); s.beam([-k, y, u * k], [k, y, u * k], .25, T); s.beam([u * k, y, -k], [u * k, y, k], .25, T); } s.pivot = 9.1; for (let i = 0; i < 8; i++) { const a = i / 8 * 6.2832, b = (i + 1) / 8 * 6.2832; s.beam([Math.cos(a) * 1.1, 9.1 + Math.sin(a) * 1.1, 0], [Math.cos(b) * 1.1, 9.1 + Math.sin(b) * 1.1, 0], .22, PART.sails); } s.pivot = 0; s.box(5, -1, 0, 4.4, 3.4, 5, W); s.gable(5, 2.4, 0, 4.4, 1.9, 5, .5, R, W); },
  well(s) { s.turned([[1.15, -.5], [1.15, .85], [.85, .85], [.85, .1]], 8, S); s.turned([[.86, .12], [0, .12]], 8, PART.dark); s.box(-1, .8, 0, .16, 1.7, .16, T); s.box(1, .8, 0, .16, 1.7, .16, T); s.gable(0, 2.4, 0, 2.4, .9, 1.9, .2, R, T); },
  stall(s) { for (const x of [-1.5, 1.5]) for (const z of [-1, 1]) s.box(x, 0, z, .12, z > 0 ? 2 : 2.5, .12, T); s.quad([-1.8, 1.9, 1.5], [1.8, 1.9, 1.5], [1.8, 2.6, -1.2], [-1.8, 2.6, -1.2], PART.cloth); s.quad([1.8, 1.87, 1.5], [-1.8, 1.87, 1.5], [-1.8, 2.57, -1.2], [1.8, 2.57, -1.2], PART.cloth); s.box(0, 0, .4, 2.8, .9, .9, T, PART.load); },
  stack(s) { s.turned([[1.5, -.3], [1.7, 1.2], [1.2, 2.3], [0, 3]], 7, PART.hay); },
  pile(s) { for (let i = 0; i < 3; i++) s.beam([-1.4, .3, -.55 + i * .55], [1.4, .3, -.55 + i * .55], .5, T); for (let i = 0; i < 2; i++) s.beam([-1.35, .78, -.27 + i * .55], [1.35, .78, -.27 + i * .55], .48, T); s.beam([-1.3, 1.22, 0], [1.3, 1.22, 0], .46, T); },
  boat(s) { const H = [[-2.7, .75, 0], [-1.4, .55, .72], [1.2, .55, .72], [2.9, .9, 0], [1.2, .55, -.72], [-1.4, .55, -.72]], K = [[-2.1, -.1, 0], [-1.2, -.25, .32], [1, -.25, .32], [2.3, -.1, 0], [1, -.25, -.32], [-1.2, -.25, -.32]]; for (let i = 0; i < 6; i++) { const j = (i + 1) % 6; s.quad(K[i], K[j], H[j], H[i], T); s.quad(H[i], H[j], K[j].map((v, d) => d === 1 ? .1 : v), K[i].map((v, d) => d === 1 ? .1 : v), PART.dark); } s.beam([.3, .1, 0], [.3, 4.6, 0], .13, T); s.tri([.2, 4.4, 0], [-1.9, 1.1, .25], [.2, 1, 0], PART.cloth, [[0, 3], [-2, 0], [0, 0]]); s.tri([.2, 4.4, 0], [.2, 1, 0], [-1.9, 1.1, .25], PART.cloth, [[0, 3], [0, 0], [-2, 0]]); },
  // z runs with the river. What is within .5 m of the middle is stretched from bank to bank; beyond, x is 5 more than the metres past its end (BUILD_VERT). The water that runs over it: FALL_VERT
  weir(s) {
    s.quad([-.5, -.9, 3.6], [.5, -.9, 3.6], [.5, .30, .45], [-.5, .30, .45], S); s.quad([.5, -1, -2.6], [-.5, -1, -2.6], [-.5, .34, -.45], [.5, .34, -.45], S);
    s.quad([-.5, .36, .5], [.5, .36, .5], [.5, .36, -.5], [-.5, .36, -.5], T); s.quad([-.5, -.4, .5], [.5, -.4, .5], [.5, .36, .5], [-.5, .36, .5], T);
    for (const e of [-1, 1]) { s.box(e * 5.3, -2.2, .2, 2.8, 3.25, 5.4, S, S, .9); s.box(e * 4.5, -1, .2, .42, 2.9, .42, T); s.box(e * 4.5, -1, -1.6, .34, 2.5, .34, T); }
  },
  jetty(s) { s.box(4, .45, 0, 9, .25, 2.2, T); for (const x of [0, 4, 8]) for (const z of [-.9, .9]) s.box(x, -2, z, .28, 3.1, .28, T); },
  heap(s) { s.turned([[4.4, -.6], [3, 1.6], [1.1, 3.2], [0, 3.6]], 8, PART.spoil); },
  bush(s) { s.knot(0, .7, 0, 1.15, .95, PART.leaf, 2); },
  // ---- woods and wayside ----
  broad(s) { s.turned([[.42, -.6], [.3, 2]], 3, PART.trunk); s.knot(-.2, 4.7, .1, 2.5, 2.7, PART.leaf, 1); s.knot(1.55, 3.4, .9, 1.75, 1.6, PART.leaf, 4); s.knot(-1.2, 3.2, -1.2, 1.7, 1.5, PART.leaf, 7); },
  conifer(s) { s.turned([[.32, -.6], [.24, 1.7]], 4, PART.trunk); fir(s, [[2.6, 1.1], [2.2, 1.45], [1.15, 3.7]], 0); fir(s, [[2.1, 3.1], [1.75, 3.45], [.75, 5.7]], .07); fir(s, [[1.45, 5.1], [1.15, 5.45], [0, 8.6]], .03); },
  snag(s) { s.beam([0, -.6, 0], [.35, 4.6, .1], .42, PART.trunk); s.beam([.15, 2.4, 0], [1.7, 4.1, .5], .2, PART.trunk); s.beam([.2, 3, 0], [-1.1, 4.7, -.6], .18, PART.trunk); },
  tuft(s) { for (let i = 0; i < 5; i++) { const a = i * 1.2566, c = Math.cos(a), n = Math.sin(a), h = .75 + (i % 3) * .2; s.tri([c * .1 - n * .13, 0, n * .1 + c * .13], [c * .1 + n * .13, 0, n * .1 - c * .13], [c * .5, h, n * .5], PART.leaf, [[0, 0], [0, 0], [0, h]], [[c * .3, .95, n * .3], [c * .3, .95, n * .3], [c * .5, .85, n * .5]]); s.tri([c * .1 + n * .13, 0, n * .1 - c * .13], [c * .1 - n * .13, 0, n * .1 + c * .13], [c * .5, h, n * .5], PART.leaf, [[0, 0], [0, 0], [0, h]], [[c * .3, .95, n * .3], [c * .3, .95, n * .3], [c * .5, .85, n * .5]]); } },
  rock(s) { s.knot(0, .15, 0, .9, .6, PART.stone, 3); },
  cart(s) {
    s.box(0, .85, 0, 3.2, .22, 1.7, T); for (const z of [-.85, .85]) s.box(0, 1.05, z, 3.2, .5, .1, T); s.box(-.1, 1.05, 0, 2.6, .8, 1.4, PART.load, PART.load, .72);
    s.pivot = .7; for (const z of [-1.05, 1.05]) for (let i = 0; i < 8; i++) { const a = i / 8 * 6.2832, b = (i + 1) / 8 * 6.2832; s.beam([-.4 + Math.cos(a) * .7, .7 + Math.sin(a) * .7, z], [-.4 + Math.cos(b) * .7, .7 + Math.sin(b) * .7, z], .16, T); if (i % 2) s.beam([-.4, .7, z], [-.4 + Math.cos(a) * .7, .7 + Math.sin(a) * .7, z], .09, T); } s.pivot = 0;
    s.beam([1.5, .9, .5], [3.6, 1, .45], .1, T); s.beam([1.5, .9, -.5], [3.6, 1, -.45], .1, T);
    s.box(3.7, .75, 0, 1.9, .85, .75, PART.trunk); s.box(4.9, 1.15, 0, .75, .6, .5, PART.trunk); for (const x of [3, 4.4]) for (const z of [-.25, .25]) s.box(x, 0, z, .17, .8, .17, PART.trunk);     // the ox
  }
};
// The same things for when they are a few pixels tall. Same outline, same colours, a tenth of the triangles.
const plain = (s, w, h, d, k, part = W) => { const X = w / 2, Z = d / 2; for (const [a, b] of [[[-X, Z], [X, Z]], [[X, Z], [X, -Z]], [[X, -Z], [-X, -Z]], [[-X, -Z], [-X, Z]]]) s.quad([a[0], k, a[1]], [b[0], k, b[1]], [b[0], k + h, b[1]], [a[0], k + h, a[1]], part); };
const tent = (s, y, w, h, d) => { const X = w / 2, Z = d / 2; s.quad([X, y, Z], [X, y, -Z], [0, y + h, -Z], [0, y + h, Z], R); s.quad([-X, y, -Z], [-X, y, Z], [0, y + h, Z], [0, y + h, -Z], R); s.tri([-X, y, Z], [X, y, Z], [0, y + h, Z], W, [[-X, 9], [X, 9], [0, 9 + h]]); s.tri([X, y, -Z], [-X, y, -Z], [0, y + h, -Z], W, [[-X, 9], [X, 9], [0, 9 + h]]); };
/** What `draw` adds, moved aside: wings keep their place from far off. */
const beside = (s, x, z, draw) => { const from = s.p.length; draw(); for (let i = from; i < s.p.length; i += 3) { s.p[i] += x; s.p[i + 2] += z; } };
/** The trunk of a tree seen from afar: three triangles from the ground up into the crown. Without it the crown hangs in the air. */
const foot = (s, r, y) => s.turned([[r, -.6], [0, y]], 3, PART.trunk);
const LOW = {
  hut(s) { s.turned([[2.7, 0], [2.6, 1.75]], 5, W); s.turned([[3.5, 1.35], [0, 4.95]], 5, R); },
  gable(s) { plain(s, 6, 2.7, 8.4, 0); tent(s, 2.3, 7.2, 3.4, 9.4); beside(s, -3.9, 1.2, () => plain(s, 2.2, 1.8, 4, 0)); s.quad([-5.4, 1.65, 3.4], [-3, 2.65, 3.4], [-3, 2.65, -1], [-5.4, 1.65, -1], R); },
  hip(s) { plain(s, 7.6, 3, 9.6, 0); s.hip(0, 3, 0, 7.6, 3.1, 9.6, .7, 3.4, R); beside(s, 4.6, 2, () => plain(s, 3.6, 2.1, 4.6, 0)); s.hip(4.9, 2.1, 2, 3.6, 1.6, 4.6, .5, 1.6, R); },
  store(s) { plain(s, 5.4, 4.6, 6.8, 0, T); s.hip(0, 4.6, 0, 5.8, 3.4, 7.2, .9, 1.4, R); },
  hall(s) { plain(s, 9.6, 5, 16, 0); s.hip(0, 4.9, 0, 10, 2.6, 16.4, 1.5, 12, R); tent(s, 7.6, 6.4, 3.6, 12); s.quad([6.95, 10.1, 8], [11.2, 10.1, 8], [11.2, 13.2, 8], [6.95, 13.2, 8], PART.cloth); },
  shed(s) { s.quad([-4, 3.3, 3.2], [4, 3.3, 3.2], [4, 2.6, -3.2], [-4, 2.6, -3.2], R); },
  mill(s) { const q = s.p.length; plain(s, 7, 3.9, 8, 0); tent(s, 3.6, 8.2, 3.6, 9); for (let i = q; i < s.p.length; i += 3) s.p[i] -= 3; s.pivot = 1.35; const N = 6; for (let i = 0; i < N; i++) { const a = i / N * 6.2832, b = (i + 1) / N * 6.2832, P = (x, t, k) => [x, 1.35 + Math.sin(t) * k, Math.cos(t) * k]; s.quad(P(2.1, a, 2.9), P(3.5, a, 2.9), P(3.5, b, 2.9), P(2.1, b, 2.9), PART.wheel); } s.pivot = 0; },
  windmill(s) { s.turned([[3, 0], [2.15, 9]], 5, W); s.turned([[2.6, 8.8], [0, 11.5]], 5, R); s.pivot = 9.6; for (let i = 0; i < 4; i++) { const a = i * Math.PI / 2, c = Math.cos(a), n = Math.sin(a), P = (u, v) => [u * c - v * n, 9.6 + u * n + v * c, 3.2]; s.quad(P(0, 1.2), P(1.7, 1.2), P(1.7, 7.2), P(0, 7.2), PART.cloth); s.quad(P(1.7, 1.2), P(0, 1.2), P(0, 7.2), P(1.7, 7.2), PART.cloth); } s.pivot = 0; },
  furnace(s) { s.turned([[2.5, 0], [1.25, 4.6], [1.05, 9.2]], 5, S, 0, -1); s.turned([[1.05, 9.2], [0, 9.1]], 5, PART.dark, 0, -1); },
  headframe(s) { s.turned([[2.3, 0], [.5, 9]], 4, T); plain(s, 4.4, 2.4, 5, 0); tent(s, 2.4, 5, 1.9, 5.6); },
  well(s) { s.turned([[1.15, 0], [1.15, .85], [0, .85]], 5, S); },
  stall(s) { s.quad([-1.8, 1.9, 1.5], [1.8, 1.9, 1.5], [1.8, 2.6, -1.2], [-1.8, 2.6, -1.2], PART.cloth); },
  stack(s) { s.turned([[1.6, 0], [1.2, 2.3], [0, 3]], 4, PART.hay); },
  pile(s) { s.box(0, 0, 0, 2.8, 1.2, 1.5, T); },
  boat(s) { s.quad([-2.6, .7, 0], [.2, .6, .7], [2.8, .8, 0], [.2, .6, -.7], T); s.tri([.2, 4.4, 0], [-1.9, 1.1, .25], [.2, 1, 0], PART.cloth, [[0, 3], [-2, 0], [0, 0]]); s.tri([.2, 4.4, 0], [.2, 1, 0], [-1.9, 1.1, .25], PART.cloth, [[0, 3], [0, 0], [-2, 0]]); },
  heap(s) { s.turned([[4.4, 0], [1.6, 2.8], [0, 3.6]], 5, PART.spoil); },
  bush(s) { s.turned([[.8, 0], [1.1, .8], [0, 1.6]], 4, PART.leaf); },
  broad(s) {
    foot(s, .44, 3.6); const lobe = (x, y, z, rings, sides, phase) => { const from = s.p.length; s.turned(rings, sides, PART.leaf, x, z, phase); for (let i = from; i < s.p.length; i += 3) { const a = s.p[i] - x, b = s.p[i + 1] - y, c = s.p[i + 2] - z, l = Math.hypot(a, b, c) || 1; s.n[i] = a / l; s.n[i + 1] = b / l; s.n[i + 2] = c / l; } };      // lit as if it were round
    lobe(-.1, 3.3, 0, [[2.55, 2.6], [1.95, 5.9], [0, 7.2]], 8, 0); lobe(1.75, 2.2, .95, [[1.6, 2.4], [0, 4.8]], 5, .1);
  },
  conifer(s) { foot(s, .34, 2.6); fir(s, [[2.6, 1.1], [1.15, 3.7]], 0); fir(s, [[2.1, 3.1], [.75, 5.7]], .07); fir(s, [[1.45, 5.1], [0, 8.6]], .03); },
  cart(s) { s.box(0, .5, 0, 3.2, 1.3, 1.7, PART.load, PART.load, .8); s.box(3.7, .4, 0, 2.2, 1.2, .75, PART.trunk); }
};
/** A bridge with its ramps, or a landing for a ferry, as one mesh. Metres: x over the water, z along it, y up from the water's level.
 *  o: {kind, sea, length, half: half the width, deck: height, bed: five heights under it, ramps: two lists of [x, y, z, ground], road: half the width of the road, stone, under: for each landing its places from the land outwards, [x, ground]} */
export function span(o) {
  const s = new Shape(), w = o.half, K = o.stone ? S : T, rail = (a, b) => { for (const y of o.stone ? [] : [.55, 1]) s.beam([a[0], a[1] + y, a[2]], [b[0], b[1] + y, b[2]], .11, T); if (o.stone) wallOf(a, b, -.1, .85, .32); s.box(a[0], a[1] - .2, a[2], o.stone ? .5 : .17, o.stone ? 1.2 : 1.32, o.stone ? .5 : .17, K); };
  const wallOf = (a, b, lo, hi, thick, lo2 = lo) => { const dx = b[0] - a[0], dz = b[2] - a[2], l = Math.hypot(dx, dz) || 1, nx = -dz / l * thick / 2, nz = dx / l * thick / 2, P = (p, k, y) => [p[0] + nx * k, p[1] + y, p[2] + nz * k]; s.quad(P(a, 1, lo), P(b, 1, lo2), P(b, 1, hi), P(a, 1, hi), K); s.quad(P(b, -1, lo2), P(a, -1, lo), P(a, -1, hi), P(b, -1, hi), K); s.quad(P(a, 1, hi), P(b, 1, hi), P(b, -1, hi), P(a, -1, hi), K); };
  if (o.kind !== 'bridge') {                                   // a landing: planks from the bank down to the water, on posts, and two posts to tie up at
    // the deck lies over the ground wherever that is, never falls steeply, and ends low over the water; `under`: [x, ground] along it, landwards first
    for (const [e, under] of o.under.entries()) {
      const n = under.length, y = under.map(p => p[1] + .12); for (let i = n - 2; i >= 0; i--) y[i] = Math.max(y[i], y[i + 1]); for (let i = 1; i < n; i++) y[i] = Math.max(y[i], .5, y[i - 1] - .30 * Math.abs(under[i][0] - under[i - 1][0]));
      for (let i = 0; i + 1 < n; i++) {
        const k = under[i][0] < under[i + 1][0] ? i : i + 1, l = i + i + 1 - k, a = under[k][0], b = under[l][0]; s.quad([a, y[k], w], [b, y[l], w], [b, y[l], -w], [a, y[k], -w], T);
        for (const z of [w, -w]) { wallOf([a, y[k], z], [b, y[l], z], -.28, .02, .14); const last = i === n - 2, x = under[i + 1][0], foot = Math.min(under[i + 1][1], -.4) - 1.2; if (last || i % 2 && under[i + 1][1] < y[i + 1] - .3) s.box(x, foot, z, .24, y[i + 1] - foot + (last ? .9 : 0), .24, T); }
      }
    }
    return plainOf(s);
  }
  // The deck runs straight from L to N, `bed` is the ground under it. Its ramps are the road itself, raised: as wide as the road, on its own line, and
  // looking like it (PART.way), so that nobody can say where one begins and the other ends (layers/flows.js lets its road fade out along the ramp).
  const none = o.ramps.length < 2 || !o.ramps[0].length || !o.ramps[1].length, ends = none ? [[[-o.length / 2, o.deck, 0, o.deck - 1]], [[o.length / 2, o.deck, 0, o.deck - 1]]] : o.ramps, L = ends[0][0], N = ends[1][0], road = o.road || w, span_ = Math.hypot(N[0] - L[0], N[2] - L[2]), n = Math.max(1, Math.min(9, Math.round(span_ / (o.stone ? 9 : 5.5))));
  const line = Array.from({ length: n + 1 }, (_, i) => { const t = i / n; return [L[0] + (N[0] - L[0]) * t, L[1] + (N[1] - L[1]) * t, L[2] + (N[2] - L[2]) * t, i && i < n ? o.bed[Math.round(t * 4)] : i ? N[3] : L[3]]; }), ux = -(N[2] - L[2]) / span_ * w, uz = (N[0] - L[0]) / span_ * w, at = (i, k, y = 0) => [line[i][0] + ux * k, line[i][1] + y, line[i][2] + uz * k];
  /** A strip of the way's surface between two places on its line; u, v as PART.way and PART.plank want them. */
  const strip = (a, b, na, nb, h, va, vb, part) => { const P = (p, q, k) => [p[0] + q[0] * k, p[1], p[2] + q[1] * k], A = P(a, na, h), B = P(b, nb, h), C = P(b, nb, -h), D = P(a, na, -h); s.tri(A, B, C, part, [[h, va], [h, vb], [-h, vb]]); s.tri(A, C, D, part, [[h, va], [-h, vb], [-h, va]]); };
  for (let i = 0; i < n; i++) {
    const j = i + 1, nx = [ux / w, uz / w]; strip(line[i], line[j], nx, nx, w, span_ * i / n + 50, span_ * j / n + 50, o.stone ? PART.way : PART.plank);
    for (const k of [1, -1]) {
      const a = at(i, k), b = at(j, k);
      if (o.stone) { const m = 6, rise = Math.max(.6, Math.min(line[i][1] - .15, 3)); for (let q = 0; q < m; q++) { const t = q / m, u = (q + 1) / m, y = t => -.45 - rise * (1 - Math.sin(t * Math.PI)), p = t => a.map((v, c) => v + (b[c] - v) * t), P = p(t), Q = p(u); wallOf(P, Q, y(t), 0, .4, y(u)); const e = at(i, -k), f = at(j, -k), R = e.map((v, c) => v + (f[c] - v) * t), V = e.map((v, c) => v + (f[c] - v) * u); if (k > 0) s.quad([R[0], R[1] + y(t), R[2]], [V[0], V[1] + y(u), V[2]], [Q[0], Q[1] + y(u), Q[2]], [P[0], P[1] + y(t), P[2]], S); } }
      else { wallOf(a, b, -.5, .02, .22); s.beam([a[0], a[1] - .4, a[2]], [b[0], b[1] - .4, b[2]], .3, T); }
      rail(at(i, k * .95), at(j, k * .95));
    }
    if (i) { const p = line[i], deep = Math.min(p[3], -.4) - 1; if (o.stone) { const yaw = Math.atan2(ux, uz), c = Math.cos(yaw), v = Math.sin(yaw), from = s.p.length; s.box(0, deep, 0, 1.7, p[1] - .5 - deep, w * 2 + 1.1, S, S, .86); for (let q = from; q < s.p.length; q += 3) { const x = s.p[q], z = s.p[q + 2], a = s.n[q], b = s.n[q + 2]; s.p[q] = p[0] + x * c + z * v; s.p[q + 2] = p[2] - x * v + z * c; s.n[q] = a * c + b * v; s.n[q + 2] = -a * v + b * c; } } else { for (const k of [.8, -.8]) { const a = at(i, k); s.beam([a[0], deep, a[2]], [a[0], a[1] - .3, a[2]], .34, T); } const a = at(i, .85, -.55), b = at(i, -.85, -.55); s.beam(a, b, .3, T); } }
  }
  for (const k of [1, -1]) s.box(...at(n, k * .95, -.2), o.stone ? .5 : .17, o.stone ? 1.2 : 1.32, o.stone ? .5 : .17, K);
  for (const i of [0, n]) {                                    // where the deck rests on the bank: a wall under it, and a sill on which the road ends
    const e = i ? 1 : -1, g = line[i][3] - line[i][1] - 1.2, dx = uz / w * e, dz = -ux / w * e, P = (k, y, out) => { const p = at(i, k, y); return [p[0] + dx * out, p[1], p[2] + dz * out]; };
    for (const [y0, y1, out, k] of [[g, -.05, .3, 1.06]]) { const f = [P(-k * e, y0, -out), P(k * e, y0, -out), P(k * e, y1, -out), P(-k * e, y1, -out)], b = [P(-k * e, y0, out), P(k * e, y0, out), P(k * e, y1, out), P(-k * e, y1, out)]; s.quad(b[1], b[0], b[3], b[2], S); s.quad(f[0], f[1], f[2], f[3], S); s.quad(f[1], b[1], b[2], f[2], S); s.quad(b[0], f[0], f[3], b[3], S); s.quad(f[3], f[2], b[2], b[3], K); }
  }
  if (!none) for (const r of ends) {
    const q = [r[0]]; for (let i = 1; i < r.length; i++) { const a = r[i - 1], b = r[i], m = Math.ceil(Math.hypot(b[0] - a[0], b[2] - a[2]) / 2); for (let j = 1; j <= m; j++) q.push(a.map((v, c) => v + (b[c] - v) * j / m)); } if (q.length < 2) continue;
    const far = [0]; for (let i = 1; i < q.length; i++) far.push(far[i - 1] + Math.hypot(q[i][0] - q[i - 1][0], q[i][2] - q[i - 1][2])); const total = far[far.length - 1], side = q.map((p, i) => { const a = q[Math.max(0, i - 1)], b = q[Math.min(q.length - 1, i + 1)], dx = b[0] - a[0], dz = b[2] - a[2], l = Math.hypot(dx, dz) || 1; return [-dz / l, dx / l]; });
    for (let i = 0; i + 1 < q.length; i++) {
      strip(q[i], q[i + 1], side[i], side[i + 1], road, total - far[i], total - far[i + 1], PART.way);
      const out = p => .8 + Math.max(0, p[1] - p[3]) * 1.5, Q = (p, sd, u, y) => [p[0] + sd[0] * u, y, p[2] + sd[1] * u];            // its shoulders fall off to the ground on both sides
      for (const k of [1, -1]) { const a = q[i], b = q[i + 1], ua = road + out(a), ub = road + out(b), va = total - far[i], vb = total - far[i + 1], A = Q(a, side[i], k * road, a[1]), B = Q(b, side[i + 1], k * road, b[1]), C = Q(b, side[i + 1], k * ub, Math.min(b[3], b[1]) - .2), D = Q(a, side[i], k * ua, Math.min(a[3], a[1]) - .2); s.tri(...(k > 0 ? [D, C, B] : [B, C, D]), PART.way, k > 0 ? [[ua, va], [ub, vb], [road, vb]] : [[-road, vb], [-ub, vb], [-ua, va]]); s.tri(...(k > 0 ? [D, B, A] : [A, B, D]), PART.way, k > 0 ? [[ua, va], [road, vb], [road, va]] : [[-road, va], [-road, vb], [-ua, va]]); }
    }
  }
  return plainOf(s);
}
const plainOf = s => { const g = s.build(), o = new THREE.BufferGeometry(); for (const k in g.attributes) o.setAttribute(k, g.attributes[k]); return o; };
/** far: true for the plain version, for things a few pixels tall. */
export function shape(name, far = false) { const s = new Shape(), make = far && LOW[name] || MAKE[name]; make(s); return s.build(); }
/** Lets a finer crown grow out of the coarser one, so that it is never exchanged at once: aTo is where each corner of its leaves lies on the coarser crown, seen from
 *  the middle; the fourth number is 2 for those and 1 for what stays as it is. The corners of the two do not meet: tips of the coarser crown, up to two metres of them, would go at once. So
 *  where they do not, the finer tree carries the coarser crown too (3), which dwindles inside its own while that grows: at the exchange both are the same to the eye. */
export function growFrom(fine, coarse) {
  const leaves = g => { const p = g.attributes.position.array, a = g.attributes.aPart.array, out = []; for (let i = 0; i < p.length / 3; i += 3) if (a[i * 4] > 8.5 && a[i * 4] < 9.5) out.push(Array.from(p.subarray(i * 3, i * 3 + 9))); return out; };
  const T = coarse ? leaves(coarse) : [], p = fine.attributes.position.array, a = fine.attributes.aPart.array, n = p.length / 3, to = new Float32Array(n * 4), mid = 3.9, seen = new Map();
  for (let i = 0; i < n; i++) {
    const o = i * 3, x = p[o], y = p[o + 1], z = p[o + 2], leaf = a[i * 4] > 8.5 && a[i * 4] < 9.5; to.set([x, y, z, coarse && leaf ? 2 : 1], i * 4); if (!coarse || !leaf) continue;
    const key = `${x.toFixed(3)},${y.toFixed(3)},${z.toFixed(3)}`, l = Math.hypot(x, y - mid, z) || 1, d = [x / l, (y - mid) / l, z / l]; let far = seen.get(key) || 0;
    if (!far) for (const t of T) {                          // the farthest side of the coarse crown in this direction
      const e = [t[3] - t[0], t[4] - t[1], t[5] - t[2]], f = [t[6] - t[0], t[7] - t[1], t[8] - t[2]], h = [d[1] * f[2] - d[2] * f[1], d[2] * f[0] - d[0] * f[2], d[0] * f[1] - d[1] * f[0]], det = e[0] * h[0] + e[1] * h[1] + e[2] * h[2]; if (Math.abs(det) < 1e-9) continue;
      const s = [-t[0], mid - t[1], -t[2]], u = (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]) / det; if (u < -1e-4 || u > 1.0001) continue; const q = [s[1] * e[2] - s[2] * e[1], s[2] * e[0] - s[0] * e[2], s[0] * e[1] - s[1] * e[0]], v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det; if (v < -1e-4 || u + v > 1.0001) continue; far = Math.max(far, (f[0] * q[0] + f[1] * q[1] + f[2] * q[2]) / det);
    }
    if (far <= 0) {                                        // under its open rim: straight in to the rim
      let best = 1e9, at = null; for (const t of T) for (let k = 0; k < 9; k += 3) { const r = Math.hypot(t[k] - x, t[k + 1] - y, t[k + 2] - z); if (r < best) { best = r; at = t.slice(k, k + 3); } } if (at) { const r = Math.hypot(at[0], at[2]), w = Math.hypot(x, z) || 1, m = Math.min(1, r * .9 / w); to[i * 4] = x * m; to[i * 4 + 1] = at[1]; to[i * 4 + 2] = z * m; } continue; }
    seen.set(key, far); to[i * 4] = d[0] * far; to[i * 4 + 1] = mid + d[1] * far; to[i * 4 + 2] = d[2] * far;
  }
  const near = t => { let r = 9; for (let i = 0; i < n; i++) if (to[i * 4 + 3] > 1.5) r = Math.min(r, Math.hypot(to[i * 4] - t[0], to[i * 4 + 1] - t[1], to[i * 4 + 2] - t[2])); return r; };
  if (!T.some(t => [0, 3, 6].some(k => near(t.slice(k, k + 3)) > .05))) { fine.setAttribute('aTo', new THREE.BufferAttribute(to, 4)); return fine; }
  const own = coarse.attributes, L = []; for (let i = 0; i < own.position.count; i++) if (own.aPart.array[i * 4] > 8.5 && own.aPart.array[i * 4] < 9.5) L.push(i);
  for (let i = 0; i < n; i++) if (to[i * 4 + 3] > 1.5) { to[i * 4] *= .96; to[i * 4 + 1] = mid + (to[i * 4 + 1] - mid) * .96; to[i * 4 + 2] *= .96; }          // just inside it
  const join = (a, b, k) => { const o = new Float32Array(a.length + L.length * k); o.set(a); o.set(b, a.length); return new THREE.BufferAttribute(o, k); }, P = own.position.array, take = (from, k) => L.flatMap(i => Array.from(from.subarray(i * k, i * k + k)));
  fine.setAttribute('aTo', join(to, L.flatMap(i => [P[i * 3], P[i * 3 + 1], P[i * 3 + 2], 3]), 4)); fine.setAttribute('position', join(p, L.flatMap(i => [P[i * 3] * .5, mid + (P[i * 3 + 1] - mid) * .5, P[i * 3 + 2] * .5]), 3));
  fine.setAttribute('normal', join(fine.attributes.normal.array, take(own.normal.array, 3), 3)); fine.setAttribute('aPart', join(a, take(own.aPart.array, 4), 4)); return fine;
}
/** What is left of a building that has come down: walls broken off at odd heights with the open sky between them, rubble in the middle, and the roof in pieces, lying where it slid.
 *  Each stays on the ground its house had. Kinds that have none here are simply gone. */
/** A length of broken wall from a to b (x, z), some .4 thick, its top a jagged line; low: how high it stands (0..1) at both ends. */
function brokenWall(s, rnd, a, b, most, from, to, part, cap = part, thick = .4) {
  const l = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(2, Math.round(l / .95)), nx = -(b[1] - a[1]) / l * thick / 2, nz = (b[0] - a[0]) / l * thick / 2, top = [];
  for (let i = 0; i <= n; i++) { const t = i / n; top.push(Math.max(.18, most * (from + (to - from) * t) * (.55 + .62 * rnd()) * (1 - .35 * Math.sin(t * Math.PI)))); }
  const P = (i, k, y) => [a[0] + (b[0] - a[0]) * i / n + nx * k, y, a[1] + (b[1] - a[1]) * i / n + nz * k], uv = (i, y) => [l * i / n, y + 20];          // + 20: no windows in it
  for (let i = 0; i < n; i++) { const g = top[i], h = top[i + 1], A = i, B = i + 1;
    s.tri(P(A, 1, -1), P(B, 1, -1), P(B, 1, h), part, [uv(A, -1), uv(B, -1), uv(B, h)]); s.tri(P(A, 1, -1), P(B, 1, h), P(A, 1, g), part, [uv(A, -1), uv(B, h), uv(A, g)]);
    s.tri(P(B, -1, -1), P(A, -1, -1), P(A, -1, g), part, [uv(B, -1), uv(A, -1), uv(A, g)]); s.tri(P(B, -1, -1), P(A, -1, g), P(B, -1, h), part, [uv(B, -1), uv(A, g), uv(B, h)]);
    s.quad(P(A, 1, g), P(B, 1, h), P(B, -1, h), P(A, -1, g), cap); }
  s.quad(P(0, -1, -1), P(0, 1, -1), P(0, 1, top[0]), P(0, -1, top[0]), part); s.quad(P(n, 1, -1), P(n, -1, -1), P(n, -1, top[n]), P(n, 1, top[n]), part);
}
/** Stones and beams heaped up, higher in the middle. */
const rubble = (s, rnd, x, z, rx, rz, h, part) => { const n = 9, rim = [], mid = []; for (let i = 0; i < n; i++) { const a = i / n * 6.2832, k = .8 + .35 * rnd(), q = .42 + .25 * rnd(); rim.push([x + Math.sin(a) * rx * k, -.12, z + Math.cos(a) * rz * k]); mid.push([x + Math.sin(a + .2) * rx * q, h * (.45 + .5 * rnd()), z + Math.cos(a + .2) * rz * q]); } const c = [x + rx * .1, h, z]; for (let i = 0; i < n; i++) { const j = (i + 1) % n; s.quad(rim[i], rim[j], mid[j], mid[i], part); s.tri(mid[i], mid[j], c, part, [[0, 0], [1, 0], [.5, 1]]); } };
/** A piece of roof that lies aslant: its four corners, seen from both sides. */
const slab = (s, a, b, c, d) => { s.quad(a, b, c, d, R); const low = p => [p[0], p[1] - .14, p[2]]; s.quad(low(b), low(a), low(d), low(c), T); for (const [p, q] of [[a, b], [b, c], [c, d], [d, a]]) s.quad(low(p), low(q), q, p, T); };
const boards = (s, rnd, n, w, d, h) => { for (let i = 0; i < n; i++) { const a = rnd() * 6.28, x = (rnd() - .5) * w * .5, z = (rnd() - .5) * d * .5, l = 1.6 + rnd() * 1.6, up = .25 + rnd() * h; s.beam([x - Math.cos(a) * l * .5, .15, z - Math.sin(a) * l * .5], [x + Math.cos(a) * l * .5, up, z + Math.sin(a) * l * .5], .2, T); } };
const square = (w, d, most, part = W, roof = 1) => (s, rnd) => {
  const X = w / 2, Z = d / 2, c = [.95, .55, .28, .7]; brokenWall(s, rnd, [-X, Z], [X, Z], most, c[0], c[1], part); brokenWall(s, rnd, [X, Z], [X, -Z], most, c[1], c[2], part); brokenWall(s, rnd, [X, -Z], [-X, -Z], most, c[2], c[3], part); brokenWall(s, rnd, [-X, -Z], [-X, Z], most, c[3], c[0], part);
  s.quad([-X, .04, Z], [X, .04, Z], [X, .04, -Z], [-X, .04, -Z], PART.earth); rubble(s, rnd, X * .15, -Z * .1, X * .8, Z * .8, .75, PART.stone); boards(s, rnd, 6, w, d, 1.5);
  // one end stands higher than the rest, a gable with its top gone; rafters lean on it, and what is left of the roof lies on them in pieces
  { const g = [[-X, 0], [-X * .55, most * .9], [-X * .12, most * 1.25], [X * .22, most * .7], [X * .5, 0]]; for (let i = 0; i < 4; i++) { const a = g[i], b = g[i + 1], y = .55 * most, z = -Z; for (const [k, u, v] of [[-.2, b, a], [.2, a, b]]) { s.tri([u[0], y - 1, z + k], [v[0], y - 1, z + k], [v[0], y + v[1] * .75, z + k], part, [[u[0], 20], [v[0], 20], [v[0], 22]]); s.tri([u[0], y - 1, z + k], [v[0], y + v[1] * .75, z + k], [u[0], y + u[1] * .75, z + k], part, [[u[0], 20], [v[0], 22], [u[0], 22]]); } s.quad([a[0], y + a[1] * .75, z + .2], [b[0], y + b[1] * .75, z + .2], [b[0], y + b[1] * .75, z - .2], [a[0], y + a[1] * .75, z - .2], part); } }
  for (let i = 0; i < 4; i++) { const x = X * (-.7 + i * .38); s.beam([x + (rnd() - .5), .1, Z * (.1 + .5 * rnd())], [x, most * (1.15 - .2 * i) - .1, -Z * .96], .2, T); }
  if (roof) { slab(s, [X * .72, .30, Z * .72], [X * .78, .42, -Z * .05], [X * .08, 1.05, -Z * .12], [X * .02, .95, Z * .60]); slab(s, [-X * .12, .75, Z * .25], [-X * .10, 1.30, -Z * .50], [-X * .72, 1.55, -Z * .56], [-X * .66, 1.0, Z * .12]); slab(s, [-X * .3, .16, Z * .82], [X * .06, .22, Z * .38], [-X * .46, .35, Z * .16], [-X * .78, .30, Z * .58]); }
};
const round = (r, most, part, roof) => (s, rnd) => { const n = 7, P = i => [Math.sin(i / n * 6.2832) * r, Math.cos(i / n * 6.2832) * r], h = i => .45 + .5 * Math.cos(i / n * 6.2832 + .8); for (let i = 0; i < n; i++) brokenWall(s, rnd, P(i), P(i + 1), most, h(i), h(i + 1), part); rubble(s, rnd, 0, 0, r * .8, r * .8, .7, PART.stone); boards(s, rnd, 4, r * 2, r * 2, 1.3); if (roof) slab(s, [r * .7, .3, r * .6], [r * .8, .3, -r * .5], [-r * .3, 1.4, -r * .4], [-r * .4, 1.2, r * .5]); };
const FALLEN = {
  hut: round(2.6, 1.7, W, 1), gable: square(6, 8.4, 2.7), hip: square(7.6, 9.6, 2.9), store: square(5.4, 6.8, 1.9, T), mill: (s, rnd) => { const from = s.p.length; square(7, 8, 3.4)(s, rnd); for (let i = from; i < s.p.length; i += 3) s.p[i] -= 3; },
  hall(s, rnd) { s.box(0, -1, 0, 12, 1.5, 18.5, S); const from = s.p.length; square(9.6, 16, 3.8)(s, rnd); boards(s, rnd, 7, 9, 15, 2.6); for (let i = from + 1; i < s.p.length; i += 3) s.p[i] += .5; for (const [x, h] of [[-4, 2.2], [-1.4, .9], [4, 3]]) s.box(x, .5, 9, .5, h, .5, T); },
  windmill: round(3, 3.6, S, 0), furnace: round(2.3, 2.4, S, 0),
  shed(s) { for (const [x, z, h] of [[-3.2, -2.4, 3.3], [3.2, -2.4, 1.5], [-3.2, 2.4, 2.1]]) s.box(x, -.6, z, .35, h, .35, T); slab(s, [-3.6, .2, 2.9], [3.6, .15, 2.7], [3.2, .5, -2.2], [-3.1, 2.4, -2.5]); s.box(1.2, -.2, 3.4, 2.2, .7, .8, T); },
  headframe(s, rnd) { for (const [x, z, h] of [[-2.2, -2.2, 4], [2.2, -2.2, 1.4], [-2.2, 2.2, 2.3], [2.2, 2.2, .9]]) s.beam([x, -1, z], [x * .8, h, z * .8], .36, T); rubble(s, rnd, 0, 0, 2.4, 2.2, .8, PART.spoil); boards(s, rnd, 6, 5, 5, 1.8); },
  // the ring of a well outlasts its roof: a stone or two gone, one post left
  well(s, rnd) { const n = 8, h = [.85, .85, .6, .3, .55, .85, .85, .85]; for (let i = 0; i < n; i++) { const P = (k, r) => [Math.sin(k / n * 6.2832) * r, Math.cos(k / n * 6.2832) * r], a = P(i, 1), b = P(i + 1, 1); s.tri([a[0] * 1.15, -.5, a[1] * 1.15], [b[0] * 1.15, -.5, b[1] * 1.15], [b[0] * 1.15, h[(i + 1) % n], b[1] * 1.15], S, [[i, 0], [i + 1, 0], [i + 1, 1]]); s.tri([a[0] * 1.15, -.5, a[1] * 1.15], [b[0] * 1.15, h[(i + 1) % n], b[1] * 1.15], [a[0] * 1.15, h[i], a[1] * 1.15], S, [[i, 0], [i + 1, 1], [i, 1]]);
      s.quad([a[0] * 1.15, h[i], a[1] * 1.15], [b[0] * 1.15, h[(i + 1) % n], b[1] * 1.15], [b[0] * .85, h[(i + 1) % n], b[1] * .85], [a[0] * .85, h[i], a[1] * .85], S); s.quad([b[0] * .85, 0, b[1] * .85], [a[0] * .85, 0, a[1] * .85], [a[0] * .85, h[i], a[1] * .85], [b[0] * .85, h[(i + 1) % n], b[1] * .85], S); }
    s.turned([[.9, .06], [0, .06]], 8, PART.dark); s.box(-1, .5, 0, .16, 1.7, .16, T); s.beam([.9, .1, 1.5], [2.1, .12, .4], .16, T); s.box(1.55, -.1, -.6, .45, .35, .4, S); s.box(1.2, -.12, -1.15, .35, .3, .3, S); }
};
export const hasRuin = name => !!FALLEN[name];
export function fallen(name) { const s = new Shape(); FALLEN[name](s, chance(name.length * 7919 + name.charCodeAt(0))); return s.build(); }
export const SHAPES = Object.keys(MAKE);
