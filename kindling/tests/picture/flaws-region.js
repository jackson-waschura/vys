// Flaws found by eye in woods, fields and bridges (viewer/js/layers/region.js). Picked up by tools/picture_exam.js.
const NEAR = 220;                              // metres round the point looked at in which trees are counted
/** Trees round the point looked at: how many, and the share of the ground under their crowns, each by its opacity. */
const count = B => B.page.evaluate(R => {
  const { ctx } = window.__kindling, f = ctx.view.focus, M = 3e5; let n = 0, under = 0, all = 0; const what = {};
  ctx.probe.items('tree', t => { all += t.alpha; const x = (t.dir.x - f.x) * M, y = (t.dir.y - f.y) * M, z = (t.dir.z - f.z) * M; if (x * x + y * y + z * z > R * R) return; n += t.alpha; under += t.alpha * Math.PI * t.size[0] ** 2 / 4; what[t.what] = (what[t.what] || 0) + t.alpha; });
  let bridges = 0; ctx.probe.items('bridge', () => bridges++); return { n, all, bridges, under: under / (Math.PI * R * R), what };
}, NEAR);
const triangles = B => B.page.evaluate(() => { const { ctx } = window.__kindling, g = ctx.scene.getObjectByName('region'); let n = 0; g.traverseVisible(o => { const q = o.geometry; if (o.isMesh) n += (q.index ? q.index.count : q.attributes.position?.count || 0) / 3 * (q.isInstancedBufferGeometry ? q.instanceCount : 1); }); return Math.round(n); });

module.exports = { count, triangles, jobs: [
  { name: 'a wood stays one', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, at] of [['forest', { lat: 30.44, lon: 61.773, frame: 372 }], ['Cerpolis', { site: 87, frame: 370 }], ['Pazina', { site: 21, frame: 370 }], ['cube corner', { lat: 35.26, lon: 135, frame: 370 }]]) {
      let was = null, first = null; for (const km of [.84, 1.12, 1.28, 1.48, 1.7, 2, 2.3, 2.65, 3.05, 3.5]) {
        await B.go({ ...at, km, tilt: 0 }); const c = await count(B); if (!first) { first = c; if (c.under < .02) break; }
        if (was) R.add(C.F('trees come evenly', 3, Math.max(was.under, 1e-4) / Math.max(c.under, 1e-4), 1.35, 'times as many trees one small step nearer', `${(c.under * 100).toFixed(1)}% of the ground under crowns, then ${(was.under * 100).toFixed(1)}%`), `${who}, ${km} km`);
        if (km <= 3.1) R.add(C.F('a far wood has its trees', 3, first.under / Math.max(c.under, 1e-4), 2.2, 'times as many trees on the ground as from here', `${(first.under * 100).toFixed(1)}% of the ground under crowns at .84 km, ${(c.under * 100).toFixed(1)}% here`), `${who}, ${km} km`); was = c;
      }
      if (who === 'forest') R.add(C.F('a wood is dense', 3, .25 / Math.max(first.under, 1e-4), 1, 'of what a wood must have at least', `${(first.under * 100).toFixed(1)}% of the ground under crowns`), `${who}, .84 km`);
    }
  } },
  { name: 'the same trees on every phone', rec: 'tot', run: async (B, R, { C }) => {
    const seen = {}; for (const quality of [0, 2, 3]) for (const km of [.9, 4.2]) { await B.go({ site: 7, frame: 370, km, tilt: 0, quality }); const c = seen[quality + '/' + km] = await count(B); if (quality) { const a = seen['0/' + km]; R.add(C.F('trees do not depend on the quality', 1, 100 * Math.abs(c.all - a.all) / Math.max(1, a.all), 2, '% more or fewer', `${a.all.toFixed(0)} trees at quality 0, ${c.all.toFixed(0)} at ${quality}`), `${km} km`); R.add(C.F('bridges do not depend on the quality', 1, Math.abs(c.bridges - a.bridges), 0, 'bridges', `${a.bridges} at quality 0, ${c.bridges} at ${quality}`), `${km} km`); } }
    await B.go({ quality: 0 });
  } },
  { name: 'light enough', rec: 'tot', run: async (B, R, { C }) => {
    for (const [km, quality] of [[.25, 0], [.25, 2], [.6, 2], [1.3, 0]]) { await B.go({ site: 2, frame: 370, km, tilt: 60, heading: 0, quality }); const n = await triangles(B); R.add(C.F('triangles of woods and houses', 9, n, 200000, 'triangles', `${n}`), `Brashiog, ${km} km, tilted, quality ${quality}`); }
    await B.go({ quality: 0 });
  } },
  { name: 'no ruler where a square is missing', rec: 'tot', run: async (B, R, { C }) => {
    // as if every other square of trees never came: near its side the wood must thin out
    await B.go({ lat: 30.44, lon: 61.773, frame: 372, km: 20, tilt: 0 });
    await B.page.evaluate(() => { const { ctx } = window.__kindling, s = ctx.land, old = s.trees; window.__trees = () => { delete s.trees; }; s.trees = function (f, l, i, j, u) { return (i + j) & 1 ? new Promise(() => {}) : old.call(s, f, l, i, j, u); }; });
    await B.call('go', { lat: 30.44, lon: 61.773, frame: 372, km: 1.6, tilt: 0 }, 9000);
    const near = await B.page.evaluate(async () => { const { faceCoords } = await import('./js/grid.js'), n = [0, 0], area = [0, 0]; window.__kindling.ctx.probe.items('tree', t => { const c = faceCoords(t.dir.x, t.dir.y, t.dir.z), a = (c.a + 1) * 256 % 1, b = (c.b + 1) * 256 % 1, d = Math.min(a, 1 - a, b, 1 - b); if (d < .03) n[0] += t.alpha; else if (d > .3) n[1] += t.alpha; }); area[0] = 1 - .94 ** 2; area[1] = .4 ** 2; window.__trees(); return n.map((v, i) => v / area[i]); });
    R.add(C.F('no straight end of a wood', 3, near[0] / Math.max(1, near[1]), .35, 'of the density inside, at the very edge', `${near.map(v => v.toFixed(0)).join(' against ')}`), '1.6 km, every other square missing'); await B.go({ km: 900 });
  } },
  { name: 'autumn is autumn from every height', rec: 'tot', run: async (B, R, { C }) => {
    const box = s => { const { W, H, mpp } = s.cam, x = Math.floor(Math.min(W / 2, 500 / mpp)), y = Math.floor(Math.min(H / 2, 1100 / mpp)), c = [0, 0, 0]; for (let j = -y; j < y; j++) for (let i = -x; i < x; i++) for (let k = 0; k < 3; k++) c[k] += s.colour.a[(Math.floor(H / 2 + j) * W + Math.floor(W / 2 + i)) * 3 + k]; return c.map(v => v / (4 * x * y)); };
    const two = [], at = { site: 87, frame: 370, tilt: 0 }; for (const km of [7.5, 3.5]) { await B.go({ ...at, km }); const s = await B.take({}), c = box(s); two.push([c[0] / c[1], (c[0] + c[1] + c[2]) / 3, s]); }
    R.add(C.F('season of a wood', 3, Math.abs(two[0][0] - two[1][0]), .035, 'red to green', `${two[0][0].toFixed(3)} from 7.5 km, ${two[1][0].toFixed(3)} from 3.5 km, over the same kilometre of wood`), 'Cerpolis', () => two.map(f => f[2].colour));
    R.add(C.F('darkness of a wood', 3, Math.abs(two[0][1] - two[1][1]), 18, 'of 255', `${two[0][1].toFixed(0)} from 7.5 km, ${two[1][1].toFixed(0)} from 3.5 km`), 'Cerpolis', () => two.map(f => f[2].colour));
  } },
  { name: 'snow on fields', rec: 'tot', run: async (B, R, { C, I }) => {
    for (const site of [79, 45]) { await B.go({ site, frame: 370, km: .42, tilt: 0 }); const s = await B.take({ masks: ['field', 'tree', 'house', 'road', 'river', 'works'] }), { W, H } = s.cam, f = s.masks.field; if (!f) continue; const d = I.inside(f, v => v < 128).a, solid = ['tree', 'house', 'road', 'river', 'works'].map(k => s.masks[k]).filter(Boolean), on = [0, 0], by = [0, 0];
      for (let i = 0; i < W * H; i++) { const v = (s.colour.a[i * 3] + s.colour.a[i * 3 + 1] + s.colour.a[i * 3 + 2]) / 3; if (solid.some(m => m.a[i] > 20)) continue; if (f.a[i] > 200) { on[0] += v; on[1]++; } else if (f.a[i] < 5 && d[i] < 40) { by[0] += v; by[1]++; } }
      if (on[1] < 400 || by[1] < 400) continue; const a = on[0] / on[1], b = by[0] / by[1]; if (b < 150) continue; R.add(C.F('fields lie under the same snow', 3, Math.abs(a - b), 14, 'of 255', `${a.toFixed(0)} on the fields, ${b.toFixed(0)} beside them`), `site ${site}, ${s.cam.km.toFixed(2)} km`, () => [s.colour, f]); }
  } }
] };
