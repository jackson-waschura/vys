// Flaws found by eye in the roads, in what goes on them and in the signs on the map. Picked up by tools/picture_exam.js.
const metres = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 300000;
const carts = async B => new Map((await B.take({ colour: false, items: ['cart'] })).items.filter(t => t.alpha > .05).map(t => [t.id, t.dir]));
const farthest = (a, b) => { let far = 0, n = 0; for (const [id, d] of a) if (b.has(id)) { n++; far = Math.max(far, metres(d, b.get(id))); } return [far, n]; };
const over = async (B, site, frame, o) => { await B.go({ site, frame, km: 3, tilt: 0 }); const at = await B.call('home', site); await B.go({ ...at, frame, tilt: 0, ...o }); return at; };

const reach = r => Math.hypot(r.x1 - r.x0 + 1, r.y1 - r.y0 + 1);
/** The longest strip of grass, in metres, that is 1 to 5 m wide with a road on either side: twin tracks. A fork has a short one. */
function strips(s, T) {
  const { W, H } = s.cam, m = s.masks.road, px = s.cam.mpp, road = new Uint8Array(W * H); for (let i = 0; i < W * H; i++) if (m.a[i] > 110) road[i] = 1;
  const grass = new Uint8Array(W * H), least = 1 / px, most = 5 / px, run = (from, step, n) => { let last = -1; for (let k = 0; k < n; k++) if (road[from + k * step]) { const gap = k - last - 1; if (last >= 0 && gap >= least && gap <= most) for (let q = last + 1; q < k; q++) grass[from + q * step] = 1; last = k; } };
  for (let y = 0; y < H; y++) run(y * W, 1, W); for (let x = 0; x < W; x++) run(x, W, H); return Math.max(0, ...T.I.regions({ W, H, a: grass }, v => v > 0).list.map(reach)) * px;
}

/** How much of a road can be seen on either side of a crossing and over it, whatever lies on it or hides it: the picture with roads and bridges less the one
 *  without. Trees are taken away. [the longest stretch in metres on which nothing is seen, metres looked at, river seen through the road there 0..1] */
const crossing = B => B.page.evaluate(() => {
  const { ctx, app } = window.__kindling, X = window.__exam, C = X.cam(), T = ctx.THREE, M = 1 / 300000, L = ctx.land.now, f = ctx.view.focus; let way = null, at = null, near = 1e9; const v = new T.Vector3(), text = m => m.material?.vertexShader || '';
  ctx.roads.each(r => { if (r.show > .5) for (const c of r.way.crossings) { const d = Math.hypot(c.place[0] - f.x, c.place[1] - f.y, c.place[2] - f.z) / M; if (!c.sea && d < near) { near = d; way = r.way; at = c; } } });
  if (!way || near > 60) return null; const roads = [], trees = []; ctx.scene.traverse(o => { if (!o.visible) return; const t = text(o); if (o.renderOrder === 1.5 || /uX, uY, uZ/.test(t)) roads.push(o); else if (/tallOf|uWild/.test(t) || o.renderOrder >= 2.9) trees.push(o); });
  for (const o of trees) o.visible = false; const A = X.colour(), dust = roads.filter(o => o.renderOrder === 1.5); for (const o of dust) o.visible = false; const P = X.colour(); for (const o of roads) o.visible = false; const Z = X.colour(); for (const o of [...roads, ...trees]) o.visible = true;
  let gap = 0, most = 0, seen = 0, earth = 0; const half = at.half + 14; for (let s = Math.max(0, at.s - half); s < Math.min(way.length, at.s + half); s += .5) {
    let i = 1; while (i < way.n - 1 && way.s[i] < s) i++; const t = (s - way.s[i - 1]) / (way.s[i] - way.s[i - 1] || 1), r = 1 + 2 * M * (way.up[i - 1] + (way.up[i] - way.up[i - 1]) * t); v.set(0, 0, 0); for (let e = 0; e < 3; e++) v.setComponent(e, (way.dir[i * 3 - 3 + e] + (way.dir[i * 3 + e] - way.dir[i * 3 - 3 + e]) * t) * r);
    v.project(ctx.camera); const x = Math.round((v.x + 1) / 2 * C.W), y = Math.round((1 - v.y) / 2 * C.H); if (x < 2 || y < 2 || x > C.W - 3 || y > C.H - 3) continue; seen += .5; if (Math.abs(s - at.s) < at.half) { const o = (y * C.W + x) * 3; earth = Math.max(earth, Math.abs(A[o] - P[o]) + Math.abs(A[o + 1] - P[o + 1]) + Math.abs(A[o + 2] - P[o + 2])); } let d = 0; for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const o = ((y + b) * C.W + x + a) * 3; d = Math.max(d, Math.abs(A[o] - Z[o]) + Math.abs(A[o + 1] - Z[o + 1]) + Math.abs(A[o + 2] - Z[o + 2])); }
    if (d < 8) most = Math.max(most, gap += .5); else gap = 0; }
  return { gap: most, seen, kind: at.kind, over: at.deck - at.level, earth };
});
/** The crossing nearest to a place, within 3 km: when the land is mended a river may shift, and the road over it. */
const beside = async (B, at) => { await B.call('go', { ...at, km: 3, tilt: 0 }, 250000); return { ...at, ...await B.page.evaluate(() => {
  const { ctx } = window.__kindling, f = ctx.view.focus; let near = 3 / 300, p = null; ctx.roads.each(r => { if (r.show > .5) for (const c of r.way.crossings) { const d = Math.hypot(c.place[0] - f.x, c.place[1] - f.y, c.place[2] - f.z); if (!c.sea && d < near) { near = d; p = c.place; } } }); if (!p) return {};
  const D = 180 / Math.PI; return { lat: Math.asin(p[2]) * D, lon: Math.atan2(p[1], p[0]) * D };
}) }; };
/** The light of lamps round a point of the picture: how much redder than blue the brightest spot is, 0..255, and how bright. */
const lamplight = (s, x, y, r, T) => { let warm = 0, bright = 0; const R = T.I.blur(s.colour, 1, 3, 0).a, G = T.I.blur(s.colour, 1, 3, 1).a, Z = T.I.blur(s.colour, 1, 3, 2).a, { W, H } = s.colour; for (let j = Math.max(0, y - r); j < Math.min(H, y + r); j++) for (let i = Math.max(0, x - r); i < Math.min(W, x + r); i++) { const o = j * W + i; warm = Math.max(warm, R[o] - Z[o]); bright = Math.max(bright, R[o] * .3 + G[o] * .55 + Z[o] * .15); } return [warm, bright]; };

/** Length and width in metres of each whole cart as it is drawn, whichever way it goes: along and across the long axis of its own pixels. What the viewer says of it is not asked. */
const drawnCarts = (s, T) => {
  const m = s.masks.cart, { W, H } = s.cam, out = []; if (!m) return out; const g = T.I.regions(m, v => v > 110), edge = r => r.x0 < 3 || r.y0 < 3 || r.x1 > W - 4 || r.y1 > H - 4;
  // one cart is every patch that reaches within 5 m of where it stands: from high up the shafts are finer than a pixel, and the ox is a patch of its own
  const all = s.items.filter(t => t.kind === 'cart' && t.alpha > .05); for (const t of all) {
    if (t.alpha < .95 || all.some(o => o !== t && Math.hypot(o.px - t.px, o.py - t.py) < 16 * t.ppm)) continue; const mine = new Set(), R = 5 * t.ppm, own = [t];
    for (let y = Math.max(0, Math.floor(t.py - R)); y < Math.min(H, t.py + R); y++) for (let x = Math.max(0, Math.floor(t.px - R)); x < Math.min(W, t.px + R); x++) { const id = g.labels[y * W + x]; if (id && Math.hypot(x - t.px, y - t.py) < R) mine.add(id); }
    const l = g.list.filter(r => mine.has(r.id)); if (!l.length || l.some(edge)) continue;
    const P = []; let mx = 0, my = 0; for (const r of l) for (let y = r.y0; y <= r.y1; y++) for (let x = r.x0; x <= r.x1; x++) if (g.labels[y * W + x] === r.id) { P.push([x, y]); mx += x; my += y; } if (P.length < 8) continue; mx /= P.length; my /= P.length;
    let xx = 0, xy = 0, yy = 0; for (const [x, y] of P) { xx += (x - mx) ** 2; xy += (x - mx) * (y - my); yy += (y - my) ** 2; } const a = Math.atan2(2 * xy, xx - yy) / 2, c = Math.cos(a), q = Math.sin(a), span = f => { const v = P.map(f); return (Math.max(...v) - Math.min(...v) + 1) / own[0].ppm; };
    out.push({ id: own[0].id, long: span(([x, y]) => x * c + y * q), wide: span(([x, y]) => y * c - x * q) });
  } return out;
};
const middle = l => [...l].sort((a, b) => a - b)[l.length >> 1];

module.exports = { strips, crossing, jobs: [
  ...[['tot', 'a brook', { lat: 27.00296, lon: 59.71779, frame: 370 }, [0, 180]], ['tot', 'a river', { lat: -62.76138, lon: -160.20258, frame: 370 }, [60, 240]]].map(([rec, name, at, ways]) => ({ name: `a road goes over ${name} from every height`, rec, run: async (B, R, T) => {
    at = await beside(B, at); for (const heading of ways) for (const [km, tilt] of [[.06, 55], [.113, 55], [.16, 50], [.22, 50], [.3, 50], [.45, 40], [.9, 0], [1.5, 0], [3, 0]]) {
      await B.call('go', { ...at, km, tilt, heading, hour: 13 }, 250000);                    // the many roads of a crowded planet take their time
      const c = await crossing(B), where = `${name}, ${km} km, tilt ${tilt}, heading ${heading}`; if (!c) { R.add(T.C.F('a road crosses here', 5, 1, 0, 'crossings', 'none found'), where); continue; }
      R.add(T.C.F('no gap in a road at the water', 5, c.gap, 1.5, 'm', `${c.kind}, ${c.seen} m looked at`), where); R.add(T.C.F('the road lies above the water', 5, -c.over, -.5, 'm', c.kind), where); if (km < .2) R.add(T.C.F('a bridge shows its own deck near by', 3, c.earth, 12, 'of 765', 'how much the road paints over it'), where);
    } } })),
  { name: 'a town keeps its lamps on the way down', rec: 'tot', run: async (B, R, T) => {
    const at = await over(B, 2, 370, { km: 120, hour: 23 }), D = Math.PI / 180, dir = [Math.cos(at.lat * D) * Math.cos(at.lon * D), Math.cos(at.lat * D) * Math.sin(at.lon * D), Math.sin(at.lat * D)]; let was = null; for (const km of [120, 85, 60, 42, 30, 21, 15, 10, 7, 5, 3.5, 2.5, 1.8, 1.3]) {
      await B.go({ ...at, frame: 370, km, tilt: 0, hour: 23 }); await B.page.evaluate(() => { const o = window.__kindling.ctx.opts; o.was = o.trade; o.trade = false; }); await B.call('beat', 0); const s = await B.take({}), [p] = await B.call('pixels', [dir]), q = p.x === undefined ? p : [p.x, p.y], [w, b] = lamplight(s, Math.round(q[0]), Math.round(q[1]), 26, T); await B.page.evaluate(() => { const o = window.__kindling.ctx.opts; o.trade = o.was; });
      if (process.env.TELL) console.log('lamp', km, w.toFixed(0), b.toFixed(0)); if (was) R.add(T.C.F('a town does not go dark as one comes down', 3, 1 - w / was[0], .35, 'of its light', `${was[0].toFixed(0)} then ${w.toFixed(0)}`), `Brashiog at night, ${km} km`, () => [s.colour]); R.add(T.C.F('a town shines at night', 3, 70 - w, 0, 'short of warm light', ''), `Brashiog at night, ${km} km`, () => [s.colour]); was = [w, b]; }
    await B.go({ ...at, frame: 370, km: 120, tilt: 0, hour: 11 });
  } },
  { name: 'signs stay small on the way down, and none is a blot', rec: 'tot', run: async (B, R, T) => {
    const at = await over(B, 2, 370, { km: 9 }), big = () => B.page.evaluate(() => { const l = window.__kindling.ctx.flows.signs.filter(x => x.word > .1); return [Math.max(0, ...l.map(x => x.r)), l.length]; }); for (const km of [20, 9, 6, 4.3, 2.6, 2]) { await B.go({ ...at, frame: 370, km, tilt: 0 }); const [r, n] = await big(); R.add(T.C.F('a ring does not grow with the town', 2, 2 * r, 80, 'px', `${n} signs`), `Brashiog, ${km} km`); if (km < 5) R.add(T.C.F('no ring among the houses', 3, n, 0, 'signs', ''), `Brashiog, ${km} km`); }
    for (const [frame, km] of [[376, 90], [376, 35]]) { const at = await over(B, 90, frame, { km }), D = Math.PI / 180, [p] = await B.call('pixels', [[Math.cos(at.lat * D) * Math.cos(at.lon * D), Math.cos(at.lat * D) * Math.sin(at.lon * D), Math.sin(at.lat * D)]]), q = p.x === undefined ? p : [p.x, p.y], shot = async m => { await B.page.evaluate(m => { window.__kindling.ctx.opts.marks = m; }, m); await B.call('beat', 0); return (await B.take({})).colour; }, a = await shot(true), b = await shot(false); let n = 0; for (let i = 0; i < a.W * a.H; i++) if (Math.abs(a.a[i * 3] - b.a[i * 3]) + Math.abs(a.a[i * 3 + 1] - b.a[i * 3 + 1]) + Math.abs(a.a[i * 3 + 2] - b.a[i * 3 + 2]) > 60 && Math.hypot(i % a.W - q[0], Math.floor(i / a.W) - q[1]) < 60) n++;
      await B.page.evaluate(() => { window.__kindling.ctx.opts.marks = true; }); R.add(T.C.F('a sign is drawn in lines, not as a blot', 2, n, 650, 'px covered', 'town mark included'), `Cysiog, moment ${frame}, ${km} km`, () => [a, b]); }
  } },
  { name: 'carts keep their hour', rec: 'tot', run: async (B, R, T) => {
    const at = await over(B, 7, 370, { km: .9 }), a = await carts(B); await B.go({ ...at, frame: 370, km: 40 }); for (let i = 0; i < 40; i++) await B.call('idle', 100); await B.go({ ...at, frame: 370, km: .9 }); const [far, n] = farthest(a, await carts(B));
    R.add(T.C.F('a cart stands where its hour puts it', 1, n ? far : 999, 3, 'm', `${n} of ${a.size} carts found again after a look from 40 km`), 'town 7, 0.9 km');
    for (const km of [.9, 2, 2.8]) { await B.go({ ...at, frame: 370, km }); const p = await carts(B); for (let i = 0; i < 10; i++) await B.call('idle', 100); await B.call('beat', 0); const [d, k] = farthest(p, await carts(B)); if (k) R.add(T.C.F('a cart walks', 2, d, 1.8, 'm/s', `${k} carts seen from ${km} km`), `town 7, ${km} km`); }
  } },
  // Carts are small and on the move: hardly ever in a picture taken for something else. The viewer that drew them 50 m long is the one that had them in every picture.
  { name: 'carts are life-size from every height', rec: 'tot', run: async (B, R, T) => {
    const got = new Map([[.12, []], [.3, []], [.7, []]]), D = 180 / Math.PI, K = ['cart', 'road', 'bridge', 'river', 'sea']; const sharp = dpr => B.page.evaluate(dpr => { const { app } = window.__kindling; app.opts.dpr = dpr; app.resize(); }, dpr); await sharp(3);
    for (const site of [7, 2, 15, 35]) { const home = await over(B, site, 370, { km: .9, hour: 13 }), seen = (await B.take({ colour: false, items: ['cart'] })).items.filter(t => t.alpha > .8).slice(0, 4);
      for (const [km, l] of got) for (const one of seen) {
        let at = one; for (let go = 0; go < 3 && at; go++) {                                   // it walks on while one comes down to it
          await B.go({ ...home, frame: 370, km, tilt: 0, hour: 13, lat: Math.asin(at.dir[2]) * D, lon: Math.atan2(at.dir[1], at.dir[0]) * D }); const s = await B.take({ masks: K, items: ['cart', 'road'], heights: ['cart'] }), c = drawnCarts(s, T);
          if (c.length) { if (process.env.KEEP && km === .7) T.I.png(`${process.env.KEEP}-${site}-${l.length}.png`, s.colour); l.push(...c); R.add([T.C.lifelike(s.items, s.cam), T.C.dry(s), T.C.standing(s), T.C.onRoad(s)].flat().filter(Boolean), `town ${site}, ${km} km`, () => [s.colour]); break; }
          at = s.items.find(t => t.kind === 'cart' && t.id === one.id);
        } } }
    await sharp(1); const TRUE = { long: 6.9, wide: 2.26 };
    for (const [km, l] of got) { if (process.env.TELL) console.log('carts', km, l.length, l.map(c => `${c.long.toFixed(2)}x${c.wide.toFixed(2)}`).join(' ')); R.add(T.C.F('enough carts to measure', 0, l.length < 3 ? 1 : 0, 0, 'heights', `${l.length} whole carts`), `four towns, ${km} km`); if (!l.length) continue;
      for (const k of ['long', 'wide']) { const v = middle(l.map(c => c[k])), r = v / TRUE[k]; R.add(T.C.F(`a cart is drawn life-size: ${k}`, 2, Math.max(r, 1 / r), k === 'long' ? 1.15 : 1.35, 'x', `the middle one of ${l.length} is ${v.toFixed(2)} m, a cart is ${TRUE[k]} m`), `four towns, ${km} km`); } }
  } },
  { name: 'loads are stitches', rec: 'tot', run: async (B, R, T) => {
    await over(B, 2, 370, { km: 60 }); const s = await B.take({ masks: ['trade'] }), m = s.masks.trade, all = T.I.regions(m, v => v >= 215).list.map(reach).sort((a, b) => a - b), mid = all[all.length >> 1] || 0;
    R.add(T.C.F('loads are dashes along the line, no dots like villages', 2, mid ? 5.5 / mid : 9, .7, 'of a dash', `${all.length} loads, the middle one ${mid.toFixed(1)} px long`), 'Brashiog, 60 km', () => [s.colour, m]);
  } },
  { name: 'signs are small and have their word', rec: 'tot', query: { bare: null }, run: async (B, R, T) => {
    for (const km of [700, 90, 30]) {
      await over(B, 2, 370, { km }); for (let i = 0; i < 12; i++) await B.call('idle', 100); await B.call('beat', 30); await B.page.waitForTimeout(200);
      const [big, seen, words] = await B.page.evaluate(() => { const l = window.__kindling.ctx.flows.signs || []; return [l.length ? Math.max(...l.filter(x => x.word > .1).map(x => x.r), 0) : 999, l.filter(x => x.word > .16).length, [...document.querySelectorAll('.name.on')].filter(e => e.style.fontStyle === 'italic').map(e => e.textContent)]; });
      R.add(T.C.F('no ring is wider than a third of a phone', 2, 2 * big, 412 / 3, 'px', `${seen} signs`), `Brashiog, ${km} km`); R.add(T.C.F('a sign has its word', 0, seen && !words.length ? 1 : 0, 0, 'signs', words.join(', ') || 'none'), `Brashiog, ${km} km`);
    }
  } },
  { name: 'one road until it forks', rec: 'inv7', run: async (B, R, T) => {
    for (const [site, km] of [[23, .3], [23, .6], [23, .9], [0, .3], [0, .6], [4, .3], [4, .6], [36, .6]]) { await over(B, site, 380, { km }); const s = await B.take({ masks: ['road'] }), q = strips(s, T); if (process.env.TELL) console.log('strip', site, km, q.toFixed(1)); R.add(T.C.F('no twin tracks', 3, q, 30, 'm', 'the longest narrow strip of grass between two roads'), `site ${site}, ${km} km`, () => [s.colour, s.masks.road]); }
  } }
] };
