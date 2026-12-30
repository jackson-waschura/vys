// Flaws found by eye in the fourth round: roads torn open where two pieces of them meet, roads that glow in the snow by night, signs of floods as large as rivers, roads painted over landing stages. Picked up by tools/picture_exam.js. The holes were widest with a baked book of roads (tools/bake_roads.mjs, then --books folder): it writes points down in steps of 9 mm, and two that lay close became one.
const { along } = require('./flaws-flows-3.js');
/** Walks along every road of a town, from `from` to `to` metres off its square: the longest stretch in the picture on which no road is drawn, and where. Only the roads between towns are drawn meanwhile, flat white: a street or a footpath of the town in the gap is no road. */
const holes = (B, site, from, to) => B.page.evaluate(([site, from, to]) => {
  const { ctx } = window.__kindling, X = window.__exam, C = X.cam(), M = 1 / 300000, off = []; ctx.scene.traverse(o => { if (o.visible && (o.isMesh || o.isPoints || o.isLine) && o.renderOrder !== 1.5) off.push(o); }); for (const o of off) o.visible = false; const road = X.mask('road'), a = road.a || road; for (const o of off) o.visible = true; let most = 0, where = '', looked = 0;
  for (const { way: W, back } of ctx.roads.of(site)) { let gap = 0; for (let m = from; m < Math.min(to, W.length); m += 1) {
    const s = back ? W.length - m : m; let i = 1; while (i < W.n - 1 && W.s[i] < s) i++; if (W.kind[i] || W.kind[i - 1]) { gap = 0; continue; } const t = (s - W.s[i - 1]) / (W.s[i] - W.s[i - 1] || 1), p = [0, 1, 2].map(e => W.dir[(i - 1) * 3 + e] + (W.dir[i * 3 + e] - W.dir[(i - 1) * 3 + e]) * t), g = X.pixels([p])[0]; if (!g || g[0] < 3 || g[1] < 3 || g[0] > C.W - 4 || g[1] > C.H - 4) { gap = 0; continue; }
    looked++; let on = 0; for (let y = -1; y < 2; y++) for (let x = -1; x < 2; x++) on = Math.max(on, a[(Math.round(g[1]) + y) * C.W + Math.round(g[0]) + x]); if (on < 60) { if (++gap > most) { most = gap; where = `${Math.round(m)} m from the square`; } } else gap = 0; } }
  return { most, where, looked };
}, [site, from, to]);
/** How many pixels the sign of the flood changes within 45 of where it stands, and how far it reaches across. */
const sign = B => B.page.evaluate(() => {
  const { ctx } = window.__kindling, X = window.__exam, C = X.cam(), q = ctx.flows.signs.find(x => x.e.kind === 'flood' || x.e.kind === 15), l = [], R = 45; if (!q) return { n: 0, across: 0 }; ctx.scene.traverse(m => { if (m.isMesh && m.visible && m.renderOrder === 7) l.push(m); });
  const a = X.colour(); for (const m of l) m.visible = false; const b = X.colour(); for (const m of l) m.visible = true; let n = 0, x0 = 1e9, x1 = -1, y0 = 1e9, y1 = -1; const u = Math.round(q.px ?? q.x), v = Math.round(q.py ?? q.y);
  for (let y = Math.max(0, v - R); y < Math.min(C.H, v + R); y++) for (let x = Math.max(0, u - R); x < Math.min(C.W, u + R); x++) { const o = (y * C.W + x) * 3; if (Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2]) < 45) continue; n++; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  return { n, across: n ? Math.max(x1 - x0, y1 - y0) + 1 : 0 };
});
module.exports = { holes, jobs: [
  ...[['tot', 370, [15, 35, 2]], ['inv7', 403, [17]], ['denokene', 480, [0, 35]], ['molorel', 480, [162]]].map(([rec, frame, sites]) => ({ name: `a road is whole up to the square, ${rec}`, rec, run: async (B, R, T) => {
    for (const site of sites) for (const km of [.81, .52, .3, .15]) { await B.go({ site, frame, km, tilt: 0, hour: 11 }); const h = await holes(B, site, 12, 320), where = `town ${site}, ${km} km`; if (h.looked < 20) continue; R.add(T.C.F('no hole in a road near a town', 5, h.most, 3, 'm', `${h.looked} m looked at, ${h.where}`), where); }
  } })),
  { name: 'by night a road does not outshine the snow', rec: 'inv7', run: async (B, R, T) => {
    for (const hour of [22, 1]) { await B.go({ site: 85, frame: 403, km: .12, tilt: 60, heading: 220, hour }); const a = await along(B, { step: 3 }); if (a.n < 8) continue; R.add(T.C.F('a road through snow is no lighter than the snow', 4, a.road / Math.max(1, a.ground), 1.06, 'times as light', `road ${a.road.toFixed(0)}, snow ${a.ground.toFixed(0)} of 255, ${a.n} places`), `town 85, ${hour} h`); }
  } },
  { name: 'the sign of a flood is small', rec: 'tot', run: async (B, R, T) => {
    for (const km of [330, 160, 60]) { await B.go({ site: 59, frame: 370, km, tilt: 0, hour: 11 }); const s = await sign(B); R.add(T.C.F('a sign on the map is no larger than a word', 4, s.across, 48, 'px across', `${s.n} px changed`), `Rhyniog, ${km} km`); R.add(T.C.F('and it can be seen', 4, 40 - s.n, 0, 'px too few', `${s.n} px changed`), `Rhyniog, ${km} km`); }
  } }
] };
