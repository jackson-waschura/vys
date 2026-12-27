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
module.exports = { street, figure, jobs: [
  { name: 'nothing cut through', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, site, heading] of [['Brashiog', 2, 30], ['Pazina', 0, 300], ['Brashiog', 2, 200], ['Pazina', 0, 120]]) for (const km of [.012, .021]) {
      await B.go({ site, frame: 370, km, tilt: 78, heading }); const s = await B.take({ masks: ['house'], items: [] }), o = await street(B), at = `${who}, ${km * 1000} m, heading ${heading}`;
      R.add(C.F('houses half gone', 3, o.half, 0, 'houses', JSON.stringify(o)), at, () => [s.colour]); R.add(C.F('houses before the spot looked at', 3, o.hiding, 0, 'houses', JSON.stringify(o)), at, () => [s.colour]);
    } } },
  { name: 'a town is found', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, site] of [['Pazina', 0], ['Lenorel', 9], ['Larorel', 47]]) for (const km of [11, 8, 6, 4]) {
      await B.go({ site, frame: 370, km, tilt: 0 }); const s = await B.take({ masks: ['house'], items: [] }), p = await B.page.evaluate(() => { const { ctx } = window.__kindling, X = ctx.view.focus.clone().multiplyScalar(ctx.rig.ground).sub(ctx.rig.eye).applyMatrix4(ctx.camera.matrixWorldInverse.clone().setPosition(0, 0, 0)).applyMatrix4(ctx.camera.projectionMatrix); return [X.x / 2 + .5, .5 - X.y / 2]; }), f = figure(s, 90, [p[0] * s.cam.W, p[1] * s.cam.H]);
      R.add(C.F('town from the country round it', 3, 24 / Math.max(f.apart, .1), 1, 'x', `${f.apart.toFixed(0)} steps of colour apart round ${p.map(v => v.toFixed(2))}; the country is ${f.rough.toFixed(0)} rough`), `${who}, ${km} km`, () => [s.colour]);
    } } }
] };
