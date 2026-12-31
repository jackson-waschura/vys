// More flaws found by eye in woods, wayside and towns (viewer/js/layers/region.js). Picked up by tools/picture_exam.js; what needs no browser is in region.mjs.
/** Of the trees in the lowest, middle and highest third of the ground in the picture: how many pixels, and the share of them that stand and are not paint. */
const stand = B => B.page.evaluate(() => {
  const { ctx } = window.__kindling, X = window.__exam, W = ctx.renderer.domElement.width, H = ctx.renderer.domElement.height, on = ctx.paint.uniforms.uPaintOn, was = on.value, all = X.mask('tree'); on.value = 0; const up = X.mask('tree'); on.value = was;
  const top = Math.floor(H * .1), out = [[0, 0], [0, 0], [0, 0]]; for (let j = top; j < H; j++) { const b = out[2 - Math.floor((j - top) / (H - top) * 3)]; for (let i = 0; i < W; i++) { const o = j * W + i; if (all[o] > 110) { b[0]++; if (up[o] > 110) b[1]++; } } } return out.map(([n, s]) => ({ n, share: n ? s / n : 1 }));
});
module.exports = { jobs: [
  { name: 'near trees stand', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, site] of [['Rhyniog', 59], ['Brashiog', 2]]) for (const km of [.3, .5, .75]) {
      await B.go({ site, frame: 370, km, tilt: 45, heading: 0 }); const [low, mid, high] = await stand(B), note = [low, mid, high].map(b => `${(b.share * 100).toFixed(0)}%`).join(', ') + ' of the trees stand, from below upwards';
      if (low.n > 400) { R.add(C.F('the nearest trees stand', 3, 1 - low.share, .06, 'of their pixels are flat paint', note), `${who}, ${km} km, tilted`); R.add(C.F('no nearer tree lies while farther ones stand', 3, high.share - low.share, .05, 'more of the far ones stand', note), `${who}, ${km} km, tilted`); }
    }
  } },
  { name: 'nothing grows on a road', rec: 'tot', run: async (B, R, { C }) => {
    for (const [who, at] of [['bridge below Brashiog', { lat: 27.469, lon: 60.49951 }], ['Rhyniog', { site: 59 }]]) {
      await B.go({ ...at, frame: 370, km: 3, tilt: 0 }); const way = await B.page.evaluate(() => { const { ctx } = window.__kindling, f = ctx.view.focus; let near = 9, p = null; ctx.roads.each(r => { const D = r.way.dir; for (let i = 0; i < D.length; i += 3) { const d = Math.abs(Math.hypot(D[i] - f.x, D[i + 1] - f.y, D[i + 2] - f.z) - 4e2 / 3e5); if (d < near) { near = d; p = [D[i], D[i + 1], D[i + 2]]; } } }); return p && { lat: Math.asin(p[2]) * 180 / Math.PI, lon: Math.atan2(p[1], p[0]) * 180 / Math.PI }; });          // on a road some 400 m off: when the land is mended roads move, and this once looked at none
      await B.go({ ...(way || at), frame: 370, km: .08, tilt: 30 }); const got = await B.page.evaluate(() => {
        const { ctx } = window.__kindling, g = ctx.scene.getObjectByName('region'), M = 1 / 3e5, seg = [], p = [], E = ctx.view.eye; ctx.roads.each(r => { const D = r.way.dir, h = ctx.roads.half(r.use), f = ctx.view.focus; for (let i = 3; i < D.length; i += 3) { const a = [D[i - 3], D[i - 2], D[i - 1]], e = [D[i] - a[0], D[i + 1] - a[1], D[i + 2] - a[2]], ee = e[0] ** 2 + e[1] ** 2 + e[2] ** 2 || 1e-30, t = Math.max(0, Math.min(1, ((f.x - a[0]) * e[0] + (f.y - a[1]) * e[1] + (f.z - a[2]) * e[2]) / ee)); if (Math.hypot(a[0] + e[0] * t - f.x, a[1] + e[1] * t - f.y, a[2] + e[2] * t - f.z) < 200 * M) seg.push([a, e, ee, h]); } });
        let all = 0, on = 0; g.traverse(o => { const u = o.material?.uniforms; if (!u?.uWild?.value || !o.visible) return; const A = o.geometry.attributes.aT.data.array; for (let k = 0; k < o.geometry.instanceCount; k++) { all++; p[0] = A[k * 8] + u.uAt.value.x + E.x; p[1] = A[k * 8 + 1] + u.uAt.value.y + E.y; p[2] = A[k * 8 + 2] + u.uAt.value.z + E.z; for (const [a, e, ee, h] of seg) { const x = p[0] - a[0], y = p[1] - a[1], z = p[2] - a[2], t = Math.max(0, Math.min(1, (x * e[0] + y * e[1] + z * e[2]) / ee)); if (Math.hypot(x - e[0] * t, y - e[1] * t, z - e[2] * t) / M < h - .1) { on++; break; } } } }); return { all, on, seg: seg.length };
      });
      R.add(C.F('grass on a road', 5, got.on, 0, 'tufts and stones', `${got.on} of ${got.all}, by ${got.seg} stretches of road`), who); R.add(C.F('a road was there to look at', 0, got.seg ? 0 : 1, 0, 'roads missing', `${got.seg} stretches`), who);
    }
  } },
  { name: 'water falls at a weir', rec: 'tot', run: async (B, R, { C }) => {
    await B.go({ site: 59, frame: 370, km: .4, tilt: 0, hour: 11 }); const w = await B.page.evaluate(() => { const { ctx } = window.__kindling, s = ctx.region.town(59), e = s?.plan.items.find(i => i[0] === 'weir' && s.counts[i[6]] > i[7]); if (!e) return null; const p = ctx.region.place(59, e[1], e[2], s.dir.clone()); return { lat: Math.asin(p.z) * 180 / Math.PI, lon: Math.atan2(p.y, p.x) * 180 / Math.PI, x: e[1], z: e[2], yaw: e[3] }; });
    if (!w) return; await B.go({ lat: w.lat, lon: w.lon, frame: 370, km: .06, tilt: 0, hour: 11 }); const s = await B.take({}), at = await B.page.evaluate(w => { const { ctx } = window.__kindling, X = window.__exam; return X.pixels([-14, 2.5, 4].flatMap(d => [-1, 0, 1].map(k => ctx.region.place(59, w.x + Math.sin(w.yaw) * d + Math.cos(w.yaw) * k, w.z + Math.cos(w.yaw) * d - Math.sin(w.yaw) * k, ctx.view.focus.clone()).toArray()))); }, w);
    const pale = at.map(q => { if (!q) return 0; let v = 0, n = 0; for (let j = -6; j <= 6; j++) for (let i = -6; i <= 6; i++) { const o = (Math.round(q[1]) + j) * s.cam.W + Math.round(q[0]) + i; if (o >= 0 && o * 3 < s.colour.a.length) { v += s.colour.a[o * 3]; n++; } } return v / n; }), mean = a => a.reduce((x, y) => x + y, 0) / a.length;
    R.add(C.F('foam below a weir', 5, mean(pale.slice(0, 3)) + 25 - mean(pale.slice(3)), 0, 'of 255 too dark', `red ${mean(pale.slice(0, 3)).toFixed(0)} above it, ${mean(pale.slice(3)).toFixed(0)} below`), 'Rhyniog', () => [s.colour]);
  } }
] };
