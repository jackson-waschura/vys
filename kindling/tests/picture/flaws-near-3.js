// The water in the docks of water machines and the river beside it are one water (machine/inlet.js). Picked up by tools/picture_exam.js; what needs no browser is in yard.mjs.
// No shadows, smoke or flames of machines in these pictures, and no spot with a machine or somebody on it: it is the water that is judged.
/** Lines from the middle of the river into the docks near the focus, two on each side of the race. */
const across = B => B.page.evaluate(() => {
  const { ctx } = window.__kindling, W = ctx.workshop, out = []; for (const m of W?.machines || []) if (m.dock) {
    const d = m.dock, half = d.half ?? 3; for (const at of [-.7, -.35, .35, .7]) { const line = []; for (let i = 0; i <= 16; i++) { const a = d.edge + Math.min(3, half * .7), b = d.qa + (d.edge - d.qa) * .5, q = a + (b - a) * i / 16, wide = Math.min(1, (q - d.qa) / (d.out - d.qa)) * d.flare, e = wide * at, x = at < 0 ? d.xs + e : d.xe + e, z = q * d.s; line.push(q < d.edge && wide * (1 - Math.abs(at)) < 1 ? null : W.site.at(m.x + m.c * x + m.s * z, m.z + m.c * z - m.s * x, [0, 0, 0]).slice()); } /* along the stones it is shallow and one sees the ground */ out.push({ name: m.name, line }); }
  }
  return out;
});
module.exports = { jobs: [{ name: 'one water', rec: 'tot', run: async (B, R, { C }) => {
  await B.go({ site: 2, frame: 370, km: .3, tilt: 0, hour: 11 }); const docks = (await across(B)).filter((_, i) => i % 4 === 0).slice(0, 2).map(d => d.line.find(Boolean)); let seen = 0, mouths = 0, spots = 0, free = 0;
  for (const p of docks) for (const hour of [11, 14, 22]) {
    const l = Math.hypot(...p); await B.go({ lat: Math.asin(p[2] / l) * 180 / Math.PI, lon: Math.atan2(p[1], p[0]) * 180 / Math.PI, frame: 370, km: .05, tilt: 0, heading: 0, hour });
    await B.page.evaluate(() => { const { yard: y, group: g } = window.__kindling.ctx.workshop; g.children.filter(o => o.renderOrder === 20).forEach(o => g.remove(o)); y.shadows = () => { y.u.uShadowOn.value = 0; }; y.shadows(); }); const s = await B.take({ masks: ['machine', 'person'] }), { W, H, a } = s.colour;
    const by = new Map(); for (const { name, line } of await across(B)) {
      const px = await B.call('pixels', line.filter(Boolean)), at = line.map(p => p && px.shift()), c = at.map(q => {
        if (!q || q[0] < 4 || q[1] < 60 || q[0] > W - 4 || q[1] > H - 60) return null; spots++; const m = [0, 0, 0], x = Math.round(q[0]), y = Math.round(q[1]);
        for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) for (const k of ['machine', 'person']) if (s.masks[k].a[(y + j) * W + x + i] > 40) return null; free++;
        for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) for (let k = 0; k < 3; k++) m[k] += a[((y + j) * W + x + i) * 3 + k] / 25; return m; });
      const river = c.slice(0, 4).filter(Boolean), dock = c.slice(-6).filter(Boolean); if (river.length < 2 || dock.length < 3) continue; seen++;
      const mean = L => [0, 1, 2].map(k => L.reduce((s, v) => s + v[k], 0) / L.length), far = (p, q) => p && q ? Math.max(...p.map((v, k) => Math.abs(v - q[k]))) : 0, r = mean(river), d = mean(dock), where = `Brashiog, ${name}, ${hour} h`;
      R.add(C.F('dock water has the colour of its river', 1, far(r, d), 34, 'of 255 apart', `river ${r.map(Math.round)}, dock ${d.map(Math.round)}`), where, () => [s.colour, s.masks.machine]); (by.get(name) || by.set(name, []).get(name)).push(c.slice(2).map((v, i) => far(v, c[i])));
    }
    // a line across the mouth is in every one of them at the same place; a streak of foam is not
    for (const [name, L] of by) if (L.length > 1) { mouths++; R.add(C.F('no line across the mouth of a dock', 1, Math.max(...L[0].map((_, i) => Math.min(...L.map(l => l[i])))), 26, 'of 255 at once', `the largest step within an eighth of the way that all ${L.length} lines have there`), `Brashiog, ${name}, ${hour} h`, () => [s.colour, s.masks.machine]); }
  }
  R.add(C.F('docks were there to look at', 1, Math.max(10 - seen, 5 - mouths), 0, 'too few', `${seen} lines, ${mouths} times two in one mouth, across the mouths of docks seen, ${free} of ${spots} spots free`), 'Brashiog');
} }, { name: 'no hole at a dock', rec: 'tot', run: async (B, R, { marks }) => {
  for (const km of [.06, .12, .3]) for (const heading of [0, 140]) { await B.go({ site: 2, frame: 370, km, tilt: 65, heading, hour: 11 }); await marks(await B.take({ holes: true }), `Brashiog, ${km} km, tilted, towards ${heading}`); }
} }] };
