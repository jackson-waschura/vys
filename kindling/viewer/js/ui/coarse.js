// The whole planet at once, some 4 km from point to point: how high it lies and where its shores are. For small pictures and for finding room on the map;
// what stands on the ground asks ctx.land itself. One for the page.
import { faceCoords } from '../grid.js';
const N = 128, all = new WeakMap(), clip = (v, n) => v < 0 ? 0 : v >= n ? n - 1 : v;
export function coarse(ctx) {
  let c = all.get(ctx); if (c) return c; let asked = null, faces = null;
  all.set(ctx, c = { of: null, /** Is there anything to read? Asks for it otherwise, and again for each new land. */ ready() { const src = ctx.land, now = src?.now; if (now && asked !== now) { asked = now; Promise.all([0, 1, 2, 3, 4, 5].map(f => src.tile(f, 0, 0, 0, N, 9))).then(six => { if (six.every(Boolean)) { faces = six; c.of = now; } }, () => {}); } return !!faces; },
    h: 0, coast: 0, /** Sets h (metres) and coast (below 0 at sea, 1 half a cell inland) for a direction. */ read(x, y, z) {
      const p = faceCoords(x, y, z), q = faces[p.f], u = (p.a + 1) * q.n / 2, v = (p.b + 1) * q.n / 2, i = clip(Math.floor(u), q.n), j = clip(Math.floor(v), q.n), s = u - i, t = v - j, o = (j + 1) * q.m + i + 1, m = q.m, mix = k => (k[o] * (1 - s) + k[o + 1] * s) * (1 - t) + (k[o + m] * (1 - s) + k[o + m + 1] * s) * t;
      c.h = mix(q.h); c.coast = q.coast ? mix(q.coast) : c.h / 40; } });
  ctx.land?.early.then(six => { if (six && !faces) { faces = six; c.of = 'early'; } }); return c;
}
