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

module.exports = { strips, jobs: [
  { name: 'carts keep their hour', rec: 'tot', run: async (B, R, T) => {
    const at = await over(B, 7, 370, { km: .9 }), a = await carts(B); await B.go({ ...at, frame: 370, km: 40 }); for (let i = 0; i < 40; i++) await B.call('idle', 100); await B.go({ ...at, frame: 370, km: .9 }); const [far, n] = farthest(a, await carts(B));
    R.add(T.C.F('a cart stands where its hour puts it', 1, n ? far : 999, 3, 'm', `${n} of ${a.size} carts found again after a look from 40 km`), 'town 7, 0.9 km');
    for (const km of [.9, 2, 2.8]) { await B.go({ ...at, frame: 370, km }); const p = await carts(B); for (let i = 0; i < 10; i++) await B.call('idle', 100); await B.call('beat', 0); const [d, k] = farthest(p, await carts(B)); if (k) R.add(T.C.F('a cart walks', 2, d, 1.8, 'm/s', `${k} carts seen from ${km} km`), `town 7, ${km} km`); }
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
