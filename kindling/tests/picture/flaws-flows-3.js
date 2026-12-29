// Flaws found by eye in the roads by night and from afar, in the strokes that stand for loads, and in towns not told of yet. Picked up by tools/picture_exam.js.
/** Follow the roads in the picture: the picture with them and without. For every place on a road that lies free: how far its colour is from the ground without it (0..255, the strongest within three
 *  pixels across), its light and that of the ground round it, and how many pixels across are changed by the loads. what: all that is drawn on the roads. */
const along = (B, o = {}) => B.page.evaluate(o => {
  const { ctx } = window.__kindling, X = window.__exam, C = X.cam(), T = ctx.THREE, M = 1 / 300000, v = new T.Vector3(), line = [], loads = [], others = []; ctx.scene.traverse(m => { if (!m.visible || !m.isMesh) return; if (m.renderOrder === 1.5) line.push(m); else if (m.renderOrder === 6.2) loads.push(m); else if (m.renderOrder >= 2.9) others.push(m); });
  for (const m of others) m.visible = false; const all = X.colour(), U = loads[0]?.material.uniforms, z = U?.uStitch.value.z; if (U) U.uStitch.value.z = 0; const bare = X.colour(); if (U) U.uStitch.value.z = z; for (const m of [...line, ...loads]) m.visible = false; const none = X.colour(); for (const m of [...line, ...loads, ...others]) m.visible = true;
  const at = (a, x, y) => { const i = (y * C.W + x) * 3; return [a[i], a[i + 1], a[i + 2]]; }, off = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]), light = c => .3 * c[0] + .55 * c[1] + .15 * c[2], firm = [], road = [], ground = [], wide = []; let tip = 0;
  ctx.roads.each(r => { if (r.show < .9 || o.use && r.use < o.use) return; const W = r.way; let from = 0; for (let s = o.step / 2; s < W.length; s += o.step) {
    let i = from + 1; while (i < W.n - 1 && W.s[i] < s) i++; from = i - 1; if (W.kind[i]) continue; const t = (s - W.s[i - 1]) / (W.s[i] - W.s[i - 1] || 1), p = [0, 1, 2].map(e => W.dir[(i - 1) * 3 + e] + (W.dir[i * 3 + e] - W.dir[(i - 1) * 3 + e]) * t), q = [0, 1, 2].map(e => p[e] + W.dir[i * 3 + e] - W.dir[(i - 1) * 3 + e]), g = X.pixels([p, q]); if (!g[0] || !g[1]) continue;
    const [x, y] = g[0], l = Math.hypot(g[1][0] - x, g[1][1] - y) || 1, nx = -(g[1][1] - y) / l, ny = (g[1][0] - x) / l; if (x < 12 || y < 12 || x > C.W - 13 || y > C.H - 13 || o.free && !o.free.every(([a, b, c]) => Math.hypot(x - a, y - b) > c)) continue;
    let best = 0, n = 0, first = null, last = null; for (let k = -4; k <= 4; k += .5) { const a = Math.round(x + nx * k), b = Math.round(y + ny * k); if (Math.abs(k) <= 3) best = Math.max(best, off(at(bare, a, b), at(none, a, b))); if (off(at(all, a, b), at(bare, a, b)) > 26) { first ??= k; last = k; } }
    firm.push(best); if (first !== null) wide.push(last - first + 1); const c = at(all, Math.round(x), Math.round(y)), e = at(none, Math.round(x), Math.round(y)); road.push(light(c)); ground.push(light(e)); n++;
  } });
  const mid = a => a.length ? a.sort((x, y) => x - y)[a.length >> 1] : 0, sum = a => a.reduce((x, y) => x + y, 0) / (a.length || 1); return { n: firm.length, firm: mid(firm), road: sum(road), ground: sum(ground), wide: mid(wide), loads: wide.length };
}, { step: 40, ...o });

module.exports = { along, jobs: [
  { name: 'by night a road lies in the light of its town', rec: 'tot', run: async (B, R, T) => {
    for (const site of [2, 59, 9]) for (const [km, tilt, hour] of [[.15, 50, 23], [.6, 40, 23], [1.5, 0, 23], [.6, 40, 19.5]]) {
      await B.go({ site, frame: 370, km, tilt, hour }); const a = await along(B, { step: 5 }), where = `town ${site}, ${km} km, tilt ${tilt}, ${hour} h`; if (a.n < 8) continue;
      R.add(T.C.F('a road is not darker than the ground beside it by night', 6, 1 - a.road / Math.max(1, a.ground), .1, 'of the light missing', `${a.n} places, road ${a.road.toFixed(0)}, ground ${a.ground.toFixed(0)} of 255`), where);
    } } },
  ...[['tot', 2, 370], ['khumavel', 54, 480]].map(([rec, site, frame]) => ({ name: `a road stays as firm on the way down, ${rec}`, rec, run: async (B, R, T) => {
    const was = []; for (const km of [45, 28.8, 19, 12.5, 9.4, 6, 4, 2.5, 1.7]) { await B.go({ site, frame, km, tilt: 0, hour: 11 }); const a = await along(B, { step: Math.max(20, km * 12) }); if (a.n >= 8) was.push([km, a.firm, a.n]); }
    for (let i = 1; i < was.length - 1; i++) { const up = Math.max(...was.slice(0, i).map(e => e[1])), down = Math.max(...was.slice(i + 1).map(e => e[1])); R.add(T.C.F('a road does not fade out and come back', 3, 1 - was[i][1] / Math.min(up, down), .3, 'of its strength gone', was.map(e => `${e[0]} km ${e[1].toFixed(0)}`).join(', ')), `town ${site}, ${was[i][0]} km`); }
  } })),
  { name: 'loads are strokes no wider than the road', rec: 'khumavel', run: async (B, R, T) => {
    for (const km of [450, 60, 15]) { await B.go({ site: 54, frame: 440, km, tilt: 0, hour: 11 }); const a = await along(B, { step: Math.max(20, km * 3) }); if (a.loads < 8) continue; R.add(T.C.F('a load is no wider than its road', 3, a.wide, 2.5, 'px', `${a.loads} places with a load`), `${km} km`); R.add(T.C.F('loads do not run together', 3, a.loads / a.n, .3, 'of the road under loads', `${a.n} places`), `${km} km`); }
  } },
  { name: 'a town not told of yet stands nowhere', rec: 'tot', run: async (B, R, T) => {
    await B.go({ site: 2, frame: 370, km: 60, tilt: 0 }); const got = await B.page.evaluate(() => {
      const X = window.__exam, { ctx } = window.__kindling, { data, bus, flows } = ctx, where = () => { const q = flows.towns.find(t => t.uid === 2); return q ? q.dir.toArray() : null; }, was = where(), keep = data.sites[2]; delete data.sites[2]; bus.emit('data', { name: 'sites' }); ctx.app; X.colour(); return { was, keep: JSON.stringify(keep) }; });
    await B.call('beat', 40); const gone = await B.page.evaluate(() => { const q = window.__kindling.ctx.flows.towns.find(t => t.uid === 2); return q ? q.dir.toArray() : null; });
    await B.page.evaluate(k => { const { data, bus } = window.__kindling.ctx; data.sites[2] = JSON.parse(k); bus.emit('data', { name: 'sites' }); }, got.keep); await B.call('beat', 40); const back = await B.page.evaluate(() => { const q = window.__kindling.ctx.flows.towns.find(t => t.uid === 2); return q ? q.dir.toArray() : null; });
    const m = (a, b) => a && b ? Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 300000 : a === b ? 0 : 1e6; R.add(T.C.F('a town never stands where it is not', 1, gone ? m(gone, got.was) : 0, 1, 'm', gone ? 'drawn before its place is known' : 'not drawn until its place is known'), 'town 2'); R.add(T.C.F('and then stands in its own place', 1, m(back, got.was), 1, 'm', ''), 'town 2');
  } }
] };
