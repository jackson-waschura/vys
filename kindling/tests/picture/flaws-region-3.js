// Flaws found by eye in woods, towns and fields, third round (viewer/js/layers/region.js, shaders/region.js, props.js). Picked up by tools/picture_exam.js; what needs no browser is in region-3.mjs.
const { triangles } = require('./flaws-region.js');
const pixels = m => m ? m.a.reduce((n, v) => n + (v > 128), 0) : 0;
/** Mean colour of the pixels that `take` picks. */
const mean = (s, take) => { const c = [0, 0, 0], a = s.colour.a, n = s.cam.W * s.cam.H; let k = 0; for (let i = 0; i < n; i++) if (take(i)) { k++; for (let e = 0; e < 3; e++) c[e] += a[i * 3 + e]; } return { n: k, c: c.map(v => v / Math.max(1, k)) }; };
/** How strongly coloured: 0 for white and grey. */
const dye = c => (Math.max(...c) - Math.min(...c)) / Math.max(1, Math.max(...c));
module.exports = { jobs: [
  // a town's distance was measured from the middle of its cell, so on a slow phone towns by the edge of theirs had no houses
  { name: 'houses on every phone', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, site, frame] of [['Lenorel', 9, 370], ['Rhyniog', 59, 370], ['site 35', 35, 370]]) {
      const got = {}; for (const quality of [2, 0]) { await B.go({ site, frame, km: .25, tilt: 40, heading: 140, hour: 11, quality }); const s = await B.take({ masks: ['house'] }); got[quality] = pixels(s.masks.house); got.s = s; }
      if (got[2] > 300) R.add(C.F('a town has its houses at every quality', 1, 1 - got[0] / got[2], .1, 'of its houses missing at quality 0', `${got[0].toFixed(0)} pixels of houses at quality 0, ${got[2].toFixed(0)} at 2`), who, () => [got.s.colour]);
    } await B.go({ quality: 0 });
  } },
  // one tree: paint from afar, then a card, then a solid thing. Its wood keeps its colour through both changes
  { name: 'a wood keeps its colour', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, at] of [['Pazina', { site: 0, frame: 370 }], ['in winter', { site: 8, frame: 200 }]]) {
      let was = null; for (const km of [5.2, 4.2, 3.4, 2.7, 1.6, 1.1, .75, .55, .4]) { await B.go({ ...at, km, tilt: 0, hour: 11 }); const s = await B.take({ masks: ['tree', 'river', 'house', 'field'] }), { W, H, mpp } = s.cam, x = Math.min(W / 2, 90 / mpp), y = Math.min(H / 2 - 40, 190 / mpp), no = ['river', 'house', 'field'].map(k => s.masks[k]).filter(Boolean);
        const c = mean(s, i => Math.abs(i % W - W / 2) < x && Math.abs(Math.floor(i / W) - H / 2) < y && !no.some(m => m.a[i] > 20)); if (was) { const step = Math.max(...c.c.map((v, e) => Math.abs(v - was.c[e]))); R.add(C.F('a wood changes colour as one comes nearer', 3, step, 16, 'of 255 at one step', `${was.c.map(v => v.toFixed(0))} from ${was.km} km, ${c.c.map(v => v.toFixed(0))} from ${km} km`), `${who}, ${km} km`, () => [was.s.colour, s.colour]); } was = { ...c, km, s }; }
    }
  } },
  // aslant, trees stand to where they are a few pixels tall: paint on the ground looks like cobbles there
  { name: 'far woods stand', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, at, headings] of [['east of Pazina', { lat: 29.40632, lon: 63.12671 }, [0, 180]], ['forest', { lat: 30.44, lon: 61.773 }, [0, 180]], ['Dajashan', { site: 45, frame: 400, km: .07 }, [320]]]) for (const heading of headings) { await B.go({ frame: 370, km: .09, tilt: 68, heading, hour: 14, quality: 2, ...at });
      const got = await B.page.evaluate(() => { const { ctx } = window.__kindling, X = window.__exam, on = ctx.paint.uniforms.uPaintOn, all = X.mask('tree'); on.value = 0; const up = X.mask('tree'); on.value = 1; const W = ctx.renderer.domElement.width, H = ctx.renderer.domElement.height, tall = 16; let worst = [0, 0, 1];          // the worst strip of the picture, not the mean of it: the flaw is a line across the wood
        for (let y = Math.floor(H * .05); y + tall < H * .95; y += tall / 2) { let n = 0, k = 0; for (let i = W * y; i < W * (y + tall); i++) if (all[i] > 128) { n++; if (up[i] > 90) k++; } if (n > W * tall * .08 && k / n < worst[2]) worst = [n, k, k / n, y / H]; } return worst; });
      R.add(C.F('trees far off are flat paint', 3, 1 - got[2], .25, 'of their pixels', `${got[1]} of ${got[0]} pixels of trees in the worst strip stand, ${((got[3] || 0) * 100).toFixed(0)}% from the top`), `${who}, tilted, heading ${heading}`); }
  } },
  // the bare earth of a town lies where its houses are: not across the river, and with no straight edge
  { name: 'trodden earth', rec: 'fake', run: async (B, R, { C }) => {
    for (const [who, site, km] of [['Topioth', 87, 3.87]]) { await B.go({ site, frame: 399, km, tilt: 0, hour: 11 });
      const p = await B.page.evaluate(site => { const { ctx } = window.__kindling, X = window.__exam, s = ctx.region.town(site), it = s.plan.items.filter(i => s.counts[i[6]] > i[7] && i[0] !== 'jetty' && i[0] !== 'boat'); let far = 0; for (const i of it) far = Math.max(far, Math.hypot(i[1], i[2])); const P = [], q = []; for (let a = 0; a < 48; a++) for (const r of [.25, .45, .65, .85]) { const x = Math.cos(a / 48 * 6.2832) * far * r, z = Math.sin(a / 48 * 6.2832) * far * r, d = Math.min(...it.map(i => Math.hypot(i[1] - x, i[2] - z))); q.push(d); P.push(ctx.region.place(site, x, z, ctx.view.focus.clone()).toArray()); } return { at: X.pixels(P), d: q }; }, site);
      const s = await B.take({ masks: ['house', 'field', 'road', 'river', 'tree'] }), W = s.cam.W, solid = Object.values(s.masks).filter(Boolean), v = [[], []]; p.at.forEach((q, i) => { if (!q) return; const o = Math.round(q[1]) * W + Math.round(q[0]); if (o < 0 || o * 3 >= s.colour.a.length || solid.some(m => m.a[o] > 10)) return; const a = s.colour.a, c = a[o * 3] - a[o * 3 + 1]; if (p.d[i] > 75) v[0].push(c); else if (p.d[i] < 16) v[1].push(c); });
      const m = a => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length); if (v[0].length > 8) R.add(C.F('bare earth where no house is', 3, m(v[0]), 14, 'of 255 redder than green', `${m(v[0]).toFixed(0)} at ${v[0].length} spots farther than 75 m from any house, ${m(v[1]).toFixed(0)} at ${v[1].length} by the doors`), `${who}, ${km} km`, () => [s.colour]); }
  } },
  // where the ground is white, roofs and trees are too, and the other way round
  { name: 'one snow for all', rec: 'tot', run: async (B, R, { C }) => {
    for (const site of [9, 45, 79, 21, 7]) { await B.go({ site, frame: 370, km: .4, tilt: 0, hour: 11 }); const s = await B.take({ masks: ['tree', 'house', 'field', 'road', 'river', 'works'] }), all = Object.values(s.masks).filter(Boolean), h = s.masks.house; if (!h) continue;
      const g = mean(s, i => !all.some(m => m.a[i] > 10)), r = mean(s, i => h.a[i] > 200); if (g.n < 2000 || r.n < 300) continue; const light = c => (c[0] + c[1] + c[2]) / 3, white = light(g.c) > 165 && dye(g.c) < .14;
      if (white) R.add(C.F('roofs without snow on white ground', 3, dye(r.c), .42, 'dyed', `ground ${g.c.map(v => v.toFixed(0))}, houses ${r.c.map(v => v.toFixed(0))}`), `site ${site}`, () => [s.colour]); }
  } },
  { name: 'light enough near towns', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, site, km] of [['Brashiog', 2, .3], ['Lenorel', 9, .08], ['Pazina', 0, .175]]) { await B.go({ site, frame: 370, km, tilt: 60, heading: 300, hour: 11, quality: 2 }); const n = await triangles(B); R.add(C.F('triangles of woods and houses near a town', 9, n, 200000, 'triangles', `${n}`), `${who}, ${km} km`); } await B.go({ quality: 0 });
  } }
] };
