// A small modelling kit: solids are written straight into flat arrays, one mesh per machine, however many parts move.
//
// Every vertex carries  pos (metres, rest pose)  nrm + shade (ambient occlusion)  tag = material, body, heat, block
// and  pat, its place in the material's own space (y runs along the grain), so wood grain and brick courses
// stay put on a turning part. `body` picks the rigid motion that moves the vertex, see motion.js.

const TAU = Math.PI * 2;
export const v3 = {
  add: (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a, k) => [a[0] * k, a[1] * k, a[2] * k],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: a => Math.hypot(a[0], a[1], a[2]),
  unit: a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
};
/** Two directions square to `a`, the same for every part on that axis: angles about an axis start at the first. */
export function basis(a) {
  if (Math.abs(a[0]) > .9) return [[0, 1, 0], [0, 0, 1]];           // x: y, z
  if (Math.abs(a[1]) > .9) return [[0, 0, 1], [1, 0, 0]];           // y: z, x
  if (Math.abs(a[2]) > .9) return [[1, 0, 0], [0, 1, 0]];           // z: x, y
  const u = v3.unit(v3.cross(Math.abs(a[1]) < .8 ? [0, 1, 0] : [1, 0, 0], a));
  return [u, v3.cross(a, u)];
}
/** Repeatable 0..1 from integers. */
export const hash = (a, b = 0, c = 0) => {
  let h = (a * 374761393 + b * 668265263 + c * 1274126177) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};

export class Kit {
  constructor(fine = 1) {
    this.fine = fine;                                                   // under 1: fewer corners on everything round
    this.cap = 4096; this.n = 0;
    this.pos = new Float32Array(this.cap * 3); this.pat = new Float32Array(this.cap * 3);
    this.nrm = new Int8Array(this.cap * 4); this.tag = new Uint8Array(this.cap * 4);
    this.idx = []; this.stack = [];
    this.o = [0, 0, 0]; this.X = [1, 0, 0]; this.Y = [0, 1, 0]; this.Z = [0, 0, 1];
    this.mat = 0; this.body = 0; this.heat = 0; this.block = 0; this.seed = 0;
  }
  // ---- where and what -------------------------------------------------------------------------------------
  push() { this.stack.push([this.o, this.X, this.Y, this.Z, this.mat, this.body, this.heat, this.block, this.seed]); return this; }
  pop() { [this.o, this.X, this.Y, this.Z, this.mat, this.body, this.heat, this.block, this.seed] = this.stack.pop(); return this; }
  /** Put the drawing frame at `o` with its y axis along `up`; `side` fixes x (default from basis()). */
  at(o, up = [0, 1, 0], side) {
    this.o = o; this.Y = v3.unit(up);
    if (side) { this.X = v3.unit(v3.add(side, this.Y, -v3.dot(side, this.Y))); this.Z = v3.cross(this.X, this.Y); }
    else { this.Z = basis(this.Y)[0]; this.X = v3.cross(this.Y, this.Z); }
    return this;
  }
  move(x, y, z) { this.o = this.p(x, y, z); return this; }
  turnY(a) { const c = Math.cos(a), s = Math.sin(a), { X, Z } = this; this.X = v3.add(v3.mul(X, c), Z, -s); this.Z = v3.add(v3.mul(Z, c), X, s); return this; }
  turnX(a) { const c = Math.cos(a), s = Math.sin(a), { Y, Z } = this; this.Y = v3.add(v3.mul(Y, c), Z, s); this.Z = v3.add(v3.mul(Z, c), Y, -s); return this; }
  turnZ(a) { const c = Math.cos(a), s = Math.sin(a), { X, Y } = this; this.X = v3.add(v3.mul(X, c), Y, s); this.Y = v3.add(v3.mul(Y, c), X, -s); return this; }
  p(x, y, z) { const { o, X, Y, Z } = this; return [o[0] + X[0] * x + Y[0] * y + Z[0] * z, o[1] + X[1] * x + Y[1] * y + Z[1] * z, o[2] + X[2] * x + Y[2] * y + Z[2] * z]; }
  d(x, y, z) { const { X, Y, Z } = this; return [X[0] * x + Y[0] * y + Z[0] * z, X[1] * x + Y[1] * y + Z[1] * z, X[2] * x + Y[2] * y + Z[2] * z]; }

  // ---- raw --------------------------------------------------------------------------------------------------
  /** One vertex in local coordinates; (g..) = pattern coordinates, y along the grain. */
  v(x, y, z, nx, ny, nz, gx = x, gy = y, gz = z, heat = this.heat) {
    if (this.n === this.cap) this.grow();
    const i = this.n++, a = i * 3, b = i * 4, { o, X, Y, Z } = this, s = this.seed;
    this.pos[a] = o[0] + X[0] * x + Y[0] * y + Z[0] * z;
    this.pos[a + 1] = o[1] + X[1] * x + Y[1] * y + Z[1] * z;
    this.pos[a + 2] = o[2] + X[2] * x + Y[2] * y + Z[2] * z;
    const l = 127 / (Math.hypot(nx, ny, nz) || 1);
    this.nrm[b] = Math.round((X[0] * nx + Y[0] * ny + Z[0] * nz) * l);
    this.nrm[b + 1] = Math.round((X[1] * nx + Y[1] * ny + Z[1] * nz) * l);
    this.nrm[b + 2] = Math.round((X[2] * nx + Y[2] * ny + Z[2] * nz) * l);
    this.nrm[b + 3] = 127;
    this.tag[b] = this.mat; this.tag[b + 1] = this.body; this.tag[b + 2] = Math.min(255, Math.max(0, heat * 255)); this.tag[b + 3] = this.block;
    this.pat[a] = gx + s * 7.31; this.pat[a + 1] = gy + s * 3.17; this.pat[a + 2] = gz + s * 5.77;
    return i;
  }
  grow() {
    this.cap *= 2;
    for (const k of ['pos', 'pat', 'nrm', 'tag']) { const n = new this[k].constructor(this.cap * (k === 'nrm' || k === 'tag' ? 4 : 3)); n.set(this[k]); this[k] = n; }
  }
  tri(a, b, c) { this.idx.push(a, b, c); }
  quad(a, b, c, d) { this.idx.push(a, b, c, a, c, d); }

  // ---- solids (centred on the frame unless said) --------------------------------------------------------------
  /** Box with chamfered edges. Grain runs along `grain` (0 x, 1 y, 2 z; default the longest side). */
  box(w, h, d, c = .02, grain = -1) {
    if (this.fine < 1) c = 0;
    const s = [w / 2, h / 2, d / 2];
    c = Math.min(c, s[0] * .45, s[1] * .45, s[2] * .45);
    if (grain < 0) grain = w >= h && w >= d ? 0 : h >= d ? 1 : 2;
    const pc = p => grain === 0 ? [p[1], p[0], p[2]] : grain === 1 ? p : [p[0], p[2], p[1]];
    const put = (p, n) => { const g = pc(p); return this.v(p[0], p[1], p[2], n[0], n[1], n[2], g[0], g[1], g[2]); };
    const idx = {};
    for (let a = 0; a < 3; a++) for (const q of [-1, 1]) {
      const u = (a + 1) % 3, w2 = (a + 2) % 3, n = [0, 0, 0]; n[a] = q;
      const r = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => {
        const p = [0, 0, 0]; p[a] = q * s[a]; p[u] = i * (s[u] - c); p[w2] = j * (s[w2] - c);
        const id = put(p, n), key = [0, 0, 0]; key[a] = q; key[u] = i; key[w2] = j;
        idx[a + ':' + key] = id; return id;
      });
      q > 0 ? this.quad(r[0], r[1], r[2], r[3]) : this.quad(r[3], r[2], r[1], r[0]);
    }
    if (c < .002) return this;
    const g = (a, x, y, z) => idx[a + ':' + [x, y, z]];
    const face = (ids, n) => {                       // chamfer faces get their own normals, which catches the light
      const P = ids.map(i => [this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]]);
      const N = this.d(n[0], n[1], n[2]), c1 = v3.cross(v3.sub(P[1], P[0]), v3.sub(P[2], P[0]));
      if (v3.dot(c1, N) < 0) ids.reverse();
      const nv = ids.map(i => this.copy(i, N));
      ids.length === 4 ? this.quad(...nv) : this.tri(...nv);
    };
    for (let a = 0; a < 3; a++) for (const i of [-1, 1]) for (const j of [-1, 1]) {
      const u = (a + 1) % 3, w2 = (a + 2) % 3, k0 = [0, 0, 0], k1 = [0, 0, 0], n = [0, 0, 0];
      k0[u] = k1[u] = i; k0[w2] = k1[w2] = j; k0[a] = -1; k1[a] = 1; n[u] = i; n[w2] = j;
      face([g(u, ...k0), g(u, ...k1), g(w2, ...k1), g(w2, ...k0)], n);
    }
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) face([g(0, x, y, z), g(1, x, y, z), g(2, x, y, z)], [x, y, z]);
    return this;
  }
  copy(i, N) {
    if (this.n === this.cap) this.grow();
    const j = this.n++;
    this.pos.copyWithin(j * 3, i * 3, i * 3 + 3); this.pat.copyWithin(j * 3, i * 3, i * 3 + 3);
    this.tag.copyWithin(j * 4, i * 4, i * 4 + 4);
    const l = 127 / v3.len(N);
    for (let k = 0; k < 3; k++) this.nrm[j * 4 + k] = Math.round(N[k] * l);
    this.nrm[j * 4 + 3] = 127;
    return j;
  }
  /** Box between two points, `w` wide and `d` deep; `side` orients the width. */
  bar(a, b, w, d = w, c = .015, side) {
    const L = v3.len(v3.sub(b, a));
    if (L < 1e-4) return this;
    this.push().at(v3.mul(v3.add(a, b), .5), v3.sub(b, a), side).box(w, L, d, c, 1).pop();
    return this;
  }
  /** Spin a profile [[r, y], ...] about the frame's y axis. Sharp where the profile bends by more than ~35 degrees. */
  lathe(prof, seg = 16, { a0 = 0, arc = TAU, wob = 0, heat, bore = false } = {}) {
    if (this.fine < 1) seg = Math.max(4, Math.round(seg * this.fine));
    // outside is the side away from the axis, whichever way the profile was written
    let A = 0; const E = prof[prof.length - 1], S = prof[0], loop = [...prof, [0, E[1]], [0, S[1]]];
    if (!(S[0] === E[0] && S[1] === E[1])) { for (let i = 0; i < loop.length; i++) { const p = loop[i], q = loop[(i + 1) % loop.length]; A += p[0] * q[1] - q[0] * p[1]; } }
    else for (let i = 0; i + 1 < prof.length; i++) A += prof[i][0] * prof[i + 1][1] - prof[i + 1][0] * prof[i][1];
    if (!bore && (A < -1e-6 || (Math.abs(A) <= 1e-6 && E[0] > S[0]))) prof = [...prof].reverse();
    const m = seg + 1;
    for (let k = 0; k + 1 < prof.length; k++) {
      const [r0, y0] = prof[k], [r1, y1] = prof[k + 1];
      if (Math.abs(r0 - r1) + Math.abs(y0 - y1) < 1e-6) continue;
      const nm = (p, q) => { const x = q[1] - p[1], y = p[0] - q[0], l = Math.hypot(x, y) || 1; return [x / l, y / l]; };
      const n = nm(prof[k], prof[k + 1]);
      let n0 = n, n1 = n;
      if (k > 0) { const q = nm(prof[k - 1], prof[k]); if (q[0] * n[0] + q[1] * n[1] > .8) n0 = [q[0] + n[0], q[1] + n[1]]; }
      if (k + 2 < prof.length) { const q = nm(prof[k + 1], prof[k + 2]); if (q[0] * n[0] + q[1] * n[1] > .8) n1 = [q[0] + n[0], q[1] + n[1]]; }
      const s = this.n, h0 = heat ? heat(prof[k]) : this.heat, h1 = heat ? heat(prof[k + 1]) : this.heat;
      const Rm = Math.max(r0, r1, .05);
      for (let i = 0; i < m; i++) {
        const a = a0 + arc * i / seg, c = Math.cos(a), sn = Math.sin(a), w = wob ? 1 + wob * Math.sin(a * 3 + this.seed * 9 + y0 * 5) : 1;
        this.v(sn * r0 * w, y0, c * r0 * w, sn * n0[0], n0[1], c * n0[0], a * Rm, y0, r0, h0);
        this.v(sn * r1 * w, y1, c * r1 * w, sn * n1[0], n1[1], c * n1[0], a * Rm, y1, r1, h1);
      }
      for (let i = 0; i < seg; i++) { const q = s + i * 2; if (r0 > 1e-5) this.tri(q, q + 2, q + 1); if (r1 > 1e-5) this.tri(q + 1, q + 2, q + 3); }
    }
    return this;
  }
  /** Cylinder along y, chamfered; grain along y. `ends` false leaves it open. */
  cyl(r, h, seg = 14, { r1 = r, c = .012, ends = true } = {}) {
    if (this.fine < 1) return this.lathe(ends ? [[0, -h / 2], [r, -h / 2], [r1, h / 2], [0, h / 2]] : [[r, -h / 2], [r1, h / 2]], seg);
    const H = h / 2; c = Math.min(c, r * .3, h * .3);
    return this.lathe(ends ? [[0, -H], [r - c, -H], [r, -H + c], [r1, H - c], [r1 - c, H], [0, H]] : [[r, -H], [r1, H]], seg);
  }
  tube(r, ri, h, seg = 16, c = .01) {
    const H = h / 2; c = Math.min(c, (r - ri) * .4);
    return this.lathe([[ri, H], [ri, -H], [r - c, -H], [r, -H + c], [r, H - c], [r - c, H], [ri, H]], seg);
  }
  torus(R, r, seg = 20, sides = 7, { a0 = 0, arc = TAU } = {}) {
    if (this.fine < 1) { seg = Math.max(6, Math.round(seg * this.fine)); sides = 3; }
    const s = this.n;
    for (let i = 0; i <= seg; i++) {
      const a = a0 + arc * i / seg, c = Math.cos(a), sn = Math.sin(a);
      for (let j = 0; j <= sides; j++) {
        const b = TAU * j / sides, cb = Math.cos(b), sb = Math.sin(b);
        this.v(sn * (R + cb * r), sb * r, c * (R + cb * r), sn * cb, sb, c * cb, b * r, a * R, 0);
      }
    }
    for (let i = 0; i < seg; i++) for (let j = 0; j < sides; j++) { const q = s + i * (sides + 1) + j, t = q + sides + 1; this.quad(q, t, t + 1, q + 1); }
    return this;
  }
  /** Round bar along a list of world points. */
  hose(pts, r, sides = 7, { ends = true, r1 = r, cap = this.cap2?.[this.mat] } = {}) {
    if (this.fine < 1) sides = 3;
    let N = null; const rings = [], K = pts.length;
    let along = 0;
    this.push(); this.o = [0, 0, 0]; this.X = [1, 0, 0]; this.Y = [0, 1, 0]; this.Z = [0, 0, 1];
    for (let i = 0; i < K; i++) {
      const t = v3.unit(v3.sub(pts[Math.min(K - 1, i + 1)], pts[Math.max(0, i - 1)]));
      if (!N) N = basis(t)[0];
      N = v3.unit(v3.add(N, t, -v3.dot(N, t)));
      const B = v3.cross(t, N), q = r + (r1 - r) * i / (K - 1);
      if (i) along += v3.len(v3.sub(pts[i], pts[i - 1]));
      const s = this.n;
      for (let j = 0; j <= sides; j++) {
        const a = TAU * j / sides, n = v3.add(v3.mul(N, Math.cos(a)), B, Math.sin(a)), p = v3.add(pts[i], n, q);
        this.v(p[0], p[1], p[2], n[0], n[1], n[2], a * r, along, 0);
      }
      rings.push([s, t]);
      if (i) for (let j = 0; j < sides; j++) { const a = rings[i - 1][0] + j, b = s + j; this.quad(a, a + 1, b + 1, b); }
    }
    if (cap !== undefined) this.mat = cap;                    // sawn ends of a log
    if (ends) for (const [i, sg] of [[0, -1], [K - 1, 1]]) {
      const t = v3.mul(rings[i][1], sg), c = this.v(...pts[i], ...t, 0, 0, 0), q = i ? r1 : r, s = this.n;
      const B0 = basis(t);
      for (let j = 0; j <= sides; j++) { const a = TAU * j / sides, p = v3.add(v3.add(pts[i], B0[0], Math.cos(a) * q), B0[1], Math.sin(a) * q); this.v(...p, ...t, Math.cos(a) * q, 0, Math.sin(a) * q); }
      const flip = v3.dot(v3.cross(B0[0], B0[1]), t) < 0;
      for (let j = 0; j < sides; j++) flip ? this.tri(c, s + j + 1, s + j) : this.tri(c, s + j, s + j + 1);
    }
    return this.pop();
  }
  /** Flat ring with an outline: `out(i)` -> [radius, angle] for i < n. y is the thickness. For gears and saw discs.
   *  taper < 1 shrinks the +y face towards the axis (bevel gears). */
  plateau(n, out, ri, h, { taper = 1, rise = 0 } = {}) {
    const H = h / 2, O = [];
    for (let i = 0; i < n; i++) { const [r, a] = out(i); O.push([Math.sin(a) * r, Math.cos(a) * r, r, a]); }
    for (const q of [-1, 1]) {
      const k = q > 0 ? taper : 1, y = q * H, s = this.n;
      for (let i = 0; i <= n; i++) {
        const [x, z, , a0] = O[i % n], a = a0;
        this.v(x * k, y, z * k, 0, q, 0, x, z, y);
        this.v(Math.sin(a) * ri * k, y - q * rise, Math.cos(a) * ri * k, 0, q, 0, Math.sin(a) * ri, Math.cos(a) * ri, y);
      }
      for (let i = 0; i < n; i++) { const a = s + i * 2; q > 0 ? this.quad(a, a + 2, a + 3, a + 1) : this.quad(a, a + 1, a + 3, a + 2); }
    }
    for (let i = 0; i < n; i++) {                                         // the outer wall, faceted
      const A = O[i], B = O[(i + 1) % n], nx = B[1] - A[1], nz = -(B[0] - A[0]), sg = nx * A[0] + nz * A[1] < 0 ? -1 : 1, s = this.n;
      const sl = (1 - taper) * A[2] / h;
      const L = Math.hypot(nx, nz) || 1;
      this.v(A[0], -H, A[1], nx * sg / L, sl, nz * sg / L, A[2], -H, 0); this.v(B[0], -H, B[1], nx * sg / L, sl, nz * sg / L, B[2], -H, L);
      this.v(B[0] * taper, H, B[1] * taper, nx * sg / L, sl, nz * sg / L, B[2], H, L); this.v(A[0] * taper, H, A[1] * taper, nx * sg / L, sl, nz * sg / L, A[2], H, 0);
      this.quad(s, s + 1, s + 2, s + 3);
    }
    if (ri > .001) this.lathe([[ri * taper, H], [ri, -H]], Math.max(10, Math.min(24, n)), { bore: true });
    return this;
  }
  /** Double-sided curved sheet: f(u, v) -> [x, y, z] in the frame, u and v in 0..1. */
  sheet(f, nu = 6, nv = 6, { thick = .012, pu = 1, pv = 1 } = {}) {
    if (this.fine < 1) { nu = Math.max(2, Math.round(nu * this.fine)); nv = Math.max(2, Math.round(nv * this.fine)); }
    const e = 1e-3, N = (u, w) => {
      const a = f(Math.min(1, u + e), w), b = f(Math.max(0, u - e), w), c = f(u, Math.min(1, w + e)), d = f(u, Math.max(0, w - e));
      return v3.unit(v3.cross(v3.sub(a, b), v3.sub(c, d)));
    };
    for (const q of [1, -1]) {
      const s = this.n;
      for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) {
        const u = i / nu, w = j / nv, p = f(u, w), n = N(u, w), t = thick / 2 * q;
        this.v(p[0] + n[0] * t, p[1] + n[1] * t, p[2] + n[2] * t, n[0] * q, n[1] * q, n[2] * q, u * pu, w * pv, 0);
      }
      for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = s + i * (nv + 1) + j, b = a + nv + 1; q > 0 ? this.quad(a, b, b + 1, a + 1) : this.quad(a, a + 1, b + 1, b); }
    }
    return this;
  }
  /** Helical flight about y between radii ri..ro, `pitch` metres per turn, from y0 to y1. */
  helix(ri, ro, pitch, y0, y1, thick = .03, per = 16) {
    const n = Math.max(4, Math.ceil(Math.abs((y1 - y0) / pitch) * per)), sl = Math.abs(pitch) / TAU;
    for (const q of [1, -1]) {
      const s = this.n;
      for (let i = 0; i <= n; i++) {
        const y = y0 + (y1 - y0) * i / n, a = TAU * y / pitch, c = Math.cos(a), sn = Math.sin(a);
        for (const r of [ri, ro]) {
          const t = Math.sign(pitch) * sl / Math.max(.05, r);
          this.v(sn * r, y + q * thick / 2, c * r, -c * t * q, q, sn * t * q, r, a * ro, 0);
        }
      }
      for (let i = 0; i < n; i++) { const a = s + i * 2; (q > 0) === (pitch > 0) ? this.quad(a, a + 1, a + 3, a + 2) : this.quad(a, a + 2, a + 3, a + 1); }
    }
    const s = this.n;                                                    // the outer edge
    for (let i = 0; i <= n; i++) {
      const y = y0 + (y1 - y0) * i / n, a = TAU * y / pitch, c = Math.cos(a), sn = Math.sin(a);
      this.v(sn * ro, y - thick / 2, c * ro, sn, 0, c); this.v(sn * ro, y + thick / 2, c * ro, sn, 0, c);
    }
    for (let i = 0; i < n; i++) { const a = s + i * 2; pitch > 0 ? this.quad(a, a + 2, a + 3, a + 1) : this.quad(a, a + 1, a + 3, a + 2); }
    return this;
  }
  /** Rounded lump, squashed by (sx, sy, sz) and made uneven. */
  lump(sx, sy = sx, sz = sx, rough = .12, seg = 8, rows = 5) {
    if (this.fine < 1) { seg = Math.max(4, Math.round(seg * this.fine)); rows = Math.max(3, Math.round(rows * this.fine)); }
    const s = this.n, k = this.seed * 100 | 0;
    for (let i = 0; i <= rows; i++) for (let j = 0; j <= seg; j++) {
      const t = Math.PI * i / rows, a = TAU * j / seg, q = 1 + rough * (hash(i, j % seg, k) - .5) * 2 * Math.sin(t) + (i === 0 || i === rows ? 0 : 0);
      const x = Math.sin(t) * Math.sin(a), y = Math.cos(t), z = Math.sin(t) * Math.cos(a);
      this.v(x * sx * q, y * sy * q, z * sz * q, x / sx, y / sy, z / sz);
    }
    for (let i = 0; i < rows; i++) for (let j = 0; j < seg; j++) { const a = s + i * (seg + 1) + j, b = a + seg + 1; if (i) this.tri(a, b, a + 1); if (i < rows - 1) this.tri(a + 1, b, b + 1); }
    return this;
  }
  rivet(x, y, z, r = .018) {                     // a small dome facing +y of the frame moved to x, y, z
    this.push().move(x, y, z);
    this.lathe([[r, 0], [r * .8, r * .55], [0, r * .8]], 6);
    return this.pop();
  }

  /** Fake light occlusion: how crowded is the air just off the surface. dens(x, y, z) -> 0..1. */
  bakeShade(dens, from = 0) {
    const { pos, nrm } = this;
    for (let i = from; i < this.n; i++) {
      const a = i * 3, b = i * 4, x = pos[a], y = pos[a + 1], z = pos[a + 2], nx = nrm[b] / 127, ny = nrm[b + 1] / 127, nz = nrm[b + 2] / 127;
      const d = .55 * dens(x + nx * .28, y + ny * .28, z + nz * .28) + .45 * dens(x + nx * .75, y + ny * .75 + .1, z + nz * .75);
      const g = Math.max(0, 1 - Math.max(0, y) / .5) * Math.max(0, .55 - ny * .45) * .5;
      nrm[b + 3] = Math.round(127 * Math.max(.18, 1 - .78 * d) * (1 - g));
    }
  }
  done() {
    const n = this.n, { pos, nrm, idx } = this;
    // wind every triangle to agree with its normals, so no primitive has to care
    for (let t = 0; t < idx.length; t += 3) {
      const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
      const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2], wx = pos[c] - pos[a], wy = pos[c + 1] - pos[a + 1], wz = pos[c + 2] - pos[a + 2];
      const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx, A = idx[t] * 4, B = idx[t + 1] * 4, C = idx[t + 2] * 4;
      if (nx * (nrm[A] + nrm[B] + nrm[C]) + ny * (nrm[A + 1] + nrm[B + 1] + nrm[C + 1]) + nz * (nrm[A + 2] + nrm[B + 2] + nrm[C + 2]) < 0) { const q = idx[t + 1]; idx[t + 1] = idx[t + 2]; idx[t + 2] = q; }
    }
    return { pos: this.pos.slice(0, n * 3), nrm: this.nrm.slice(0, n * 4), tag: this.tag.slice(0, n * 4), pat: this.pat.slice(0, n * 3),
      idx: n > 65535 ? new Uint32Array(this.idx) : new Uint16Array(this.idx), n, tris: this.idx.length / 3 };
  }
}

/** Takes the same calls and models nothing. With it `compile` yields how a machine moves without the cost of its shape,
 *  which build.js has made in a worker. */
export class Ghost extends Kit {
  done() { return { n: 0, tris: 0, pos: [] }; }
}
for (const m of ['at', 'move', 'turnX', 'turnY', 'turnZ', 'push', 'pop', 'box', 'bar', 'lathe', 'cyl', 'tube', 'torus', 'hose', 'plateau', 'sheet', 'helix', 'lump', 'rivet', 'bakeShade']) Ghost.prototype[m] = function () { return this; };

export function tagFloats(t, n, people) {
  // bytes 0..255 are read back as whole numbers; heat and block travel normalised for the fragment shader
  const f = new Float32Array(n * 4);
  for (let i = 0; i < n * 4; i += 4) { f[i] = t[i]; f[i + 1] = t[i + 1]; f[i + 2] = t[i + 2] / 255; f[i + 3] = people ? t[i + 3] : t[i + 3] / 255; }
  return f;
}
