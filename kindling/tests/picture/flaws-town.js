// Flaws found by eye in towns, looked at in the picture itself. Picked up by tools/picture_exam.js; what the plan alone can tell is in town.mjs.
/** Houses round the point looked at: how many are neither there nor gone, and how many hide the spot although they are there. */
const street = B => B.page.evaluate(async () => {
  const { ctx } = window.__kindling, { hides } = await import(new URL('js/aside.js', location.href)), M = 1 / 3e5, f = ctx.view.focus, g = ctx.rig.ground, E = ctx.rig.eye, out = { half: 0, hiding: 0, seen: 0, who: [] }; let s = null, near = 9;
  for (const uid in ctx.data.sites) { const t = ctx.region.town(+uid); if (t) { const d = t.dir.distanceTo(f); if (d < near) { near = d; s = t; } } } if (!s) return out;
  const left = new Map(); for (const kind of ['house', 'works']) ctx.probe.items(kind, i => { const [uid, n] = String(i.id).split(':'); if (+uid === s.uid) left.set(+n, i.alpha); });
  const { groundRadius } = await import(new URL('js/grid.js', location.href)), R = groundRadius(s.up), local = v => { const x = v.x - s.dir.x * R, y = v.y - s.dir.y * R, z = v.z - s.dir.z * R, dot = a => (x * a.x + y * a.y + z * a.z) / M; return [dot(s.X), dot(s.dir), dot(s.Z)]; };
  const eye = local(E), to = local({ x: f.x * g, y: f.y * g, z: f.z * g });
  for (const b of s.plan.tall) { const n = s.plan.items.findIndex(i => i[6] === b.cat && i[7] === b.index), a = left.get(n) ?? 0; if (a > .02 && a < .98 && s.counts[b.cat] > b.index + 1) { out.half++; out.who.push(['half', b.cat, b.index, a, s.counts[b.cat], b.x | 0, b.z | 0]); } if (a > .98) { out.seen++; if (hides(b, eye, to)) { out.hiding++; out.who.push(['hides', b.cat, b.index, a, b.x | 0, b.z | 0, ...eye.map(Math.round), ...to.map(Math.round), s.near]); } } }
  return out;
});
/** Mean colour of the ground of a town round its mark, `at` the pixel where its middle lies, and in a ring beyond, and how rough the ring is. */
const figure = (s, metres, [px, py]) => {
  const { W, H } = s.cam, r = Math.max(5, metres / s.cam.mpp), at = (a, b) => { const c = [0, 0, 0], q = []; let n = 0; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const d = Math.hypot(x - px, y - py); if (d < a * r || d >= b * r) continue; const o = (y * W + x) * 3; for (let k = 0; k < 3; k++) c[k] += s.colour.a[o + k]; q.push(s.colour.a[o] * .3 + s.colour.a[o + 1] * .6 + s.colour.a[o + 2] * .1); n++; } const m = q.reduce((a, b) => a + b, 0) / n; return { c: c.map(v => v / n), rough: Math.sqrt(q.reduce((a, b) => a + (b - m) ** 2, 0) / n) }; };
  const a = at(.4, .9), b = at(1.8, 3.4); return { apart: Math.hypot(...a.c.map((v, k) => v - b.c[k])), rough: b.rough };
};
/** Does the eye find the town? Its ground is a disc of another hue than the country, all the way round, whatever wood, shade and snow lie about. So: the step of hue across the rim in each of eight directions,
 *  and of these the second least (a road or a brook may spoil one). step: of the town; others: of equal discs all over the same picture, the 99th of a hundred. Water does not count. */
const rim = (s, metres, [px, py]) => {
  const { W, H } = s.cam, { a } = s.colour, wet = s.masks.river?.a, w = W + 1, sum = [new Float64Array(w * (H + 1)), new Float64Array(w * (H + 1)), new Float64Array(w * (H + 1))];          // sums over rectangles, so that a smooth value at any point is quick to have
  for (let y = 0; y < H; y++) { const l = [0, 0, 0]; for (let x = 0; x < W; x++) { const o = y * W + x; if (!(wet && wet[o] > 60)) { l[0] += a[o * 3] - a[o * 3 + 2]; l[1] += a[o * 3 + 1] - (a[o * 3] + a[o * 3 + 2]) / 2; l[2]++; } for (let k = 0; k < 3; k++) sum[k][(y + 1) * w + x + 1] = sum[k][y * w + x + 1] + l[k]; } }
  const step = (cx, cy, r) => { const b = Math.max(1, Math.round(r * .12)), v = []; for (let k = 0; k < 8; k++) { const m = [[0, 0, 0], [0, 0, 0]]; [[.5, .65, .8], [1.25, 1.4, 1.55]].forEach((l, z) => { for (const q of l) for (const t of [-.3, 0, .3]) { const g = (k + .5 + t) * Math.PI / 4, x = Math.round(cx + Math.cos(g) * q * r), y = Math.round(cy + Math.sin(g) * q * r), x0 = Math.max(0, x - b), y0 = Math.max(0, y - b), x1 = Math.min(W, x + b + 1), y1 = Math.min(H, y + b + 1); if (x0 >= x1 || y0 >= y1) continue; for (let e = 0; e < 3; e++) m[z][e] += sum[e][y1 * w + x1] - sum[e][y0 * w + x1] - sum[e][y1 * w + x0] + sum[e][y0 * w + x0]; } }); if (m[0][2] > 20 && m[1][2] > 20) v.push([0, 1].map(e => m[0][e] / m[0][2] - m[1][e] / m[1][2])); }
    if (v.length < 6) return null; const c = [0, 1].map(e => v.reduce((p, q) => p + q[e], 0)), n = Math.hypot(...c) || 1; return v.map(q => (q[0] * c[0] + q[1] * c[1]) / n).sort((p, q) => p - q)[1]; };
  let best = { step: -1, r: 0 }; for (const f of [.8, 1, 1.2, 1.4]) { const r = Math.max(6, metres * f / s.cam.mpp), t = step(px, py, r); if (t > best.step) best = { step: t, r }; }
  const l = [], { r } = best, g = Math.max(4, r * .5); for (let y = r * 1.6; y < H - r * 1.6; y += g) for (let x = r * 1.6; x < W - r * 1.6; x += g) if (Math.hypot(x - px, y - py) > r * 3) { const t = step(x, y, r); if (t !== null) l.push(t); } l.sort((p, q) => p - q);
  return { ...best, others: l[Math.floor(l.length * .99)] ?? 0, most: l[l.length - 1] ?? 0, n: l.length };
};
module.exports = { street, figure, rim, jobs: [
  { name: 'nothing cut through', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, site, heading] of [['Brashiog', 2, 30], ['Pazina', 0, 300], ['Brashiog', 2, 200], ['Pazina', 0, 120]]) for (const km of [.012, .021]) {
      await B.go({ site, frame: 370, km, tilt: 78, heading }); const s = await B.take({ masks: ['house'], items: [] }), o = await street(B), at = `${who}, ${km * 1000} m, heading ${heading}`;
      R.add(C.F('houses half gone', 3, o.half, 0, 'houses', JSON.stringify(o)), at, () => [s.colour]); R.add(C.F('houses before the spot looked at', 3, o.hiding, 0, 'houses', JSON.stringify(o)), at, () => [s.colour]);
    } } },
  { name: 'a town is found', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, site] of [['Pazina', 0], ['Lenorel', 9], ['Larorel', 47]]) for (const km of [11, 8, 6, 4]) {
      await B.go({ site, frame: 370, km, tilt: 0 }); const s = await B.take({ masks: ['river'], items: [] }), p = await B.page.evaluate(() => { const { ctx } = window.__kindling, X = ctx.view.focus.clone().multiplyScalar(ctx.rig.ground).sub(ctx.rig.eye).applyMatrix4(ctx.camera.matrixWorldInverse.clone().setPosition(0, 0, 0)).applyMatrix4(ctx.camera.projectionMatrix); return [X.x / 2 + .5, .5 - X.y / 2]; }), f = figure(s, 90, [p[0] * s.cam.W, p[1] * s.cam.H]);
      const e = rim(s, 90, [p[0] * s.cam.W, p[1] * s.cam.H]); if (process.env.TELL) console.log('tell rim', who, km, JSON.stringify(e), f.apart.toFixed(0));
      R.add(C.F('town from the country round it', 3, Math.max(Math.max(e.others, 0) / Math.max(e.step, .1), 3 / Math.max(e.step, .1)), 1, 'x', `its hue steps by ${e.step.toFixed(1)} all round its rim, 99 of 100 of ${e.n} other places by less than ${e.others.toFixed(1)}`), `${who}, ${km} km`, () => [s.colour]);
    } } }
] };
