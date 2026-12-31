// What stands in water or beside it, and which no other job comes across: boats under way, bridges with both their ends, and rivers in their beds. Picked up by tools/picture_exam.js.
// Every job says how many it found and fails when there are too few: a check that nothing came up to has seen nothing.
const D = 180 / Math.PI, deg = d => ({ lat: Math.asin(Math.max(-1, Math.min(1, d[2]))) * D, lon: Math.atan2(d[1], d[0]) * D });
/** Where the roads that are now drawn cross water: 'sea', 'ferry' or 'bridge', the most travelled first. from, to, middle: directions; none twice. */
const crossings = (B, kind) => B.page.evaluate(kind => {
  const { ctx } = window.__kindling, out = new Map(); ctx.roads.each(r => { const w = r.way; for (const c of w.crossings) { if ((c.sea ? 'sea' : c.kind) !== kind || out.has(c.id)) continue; const at = s => { let i = 1; while (i < w.n - 1 && w.s[i] < s) i++; return [0, 1, 2].map(e => w.dir[i * 3 + e]); }; out.set(c.id, { use: r.use || 0, length: c.length, half: c.half || 0, from: at(c.s), to: at(c.s + (c.sea ? c.length : 0)), middle: at(c.s + (c.sea ? c.length / 2 : 0)) }); } }); return [...out.values()].sort((a, b) => b.use - a.use);
}, kind);
const between = (a, b, t) => { const p = a.map((v, i) => v + (b[i] - v) * t), l = Math.hypot(...p); return p.map(v => v / l); };
/** Boats: from 1.1 km along the ways over the sea, from landing to landing; then down on each of a few. near: [lat, lon] in the middle of a crossing with much trade. */
const boats = (frame, near, least) => async (B, R, { C, I, save }) => {
  const found = [], K = ['boat', 'sea', 'river']; let looked = 0;
  for (const [lat, lon] of near) {
    await B.call('go', { frame, lat, lon, km: 12, tilt: 0, hour: 12 }, 280000); const list = (await crossings(B, 'sea')).map(c => { const m = deg(c.middle); return { c, d: Math.hypot(m.lat - lat, (m.lon - lon) * Math.cos(lat / D)) }; }).sort((a, b) => a.d - b.d); if (!list.length) continue; const { c } = list[0], km = c.length / 1000, all = [];
    for (const t of [0, .35 / km, .9 / km, .5, 1 - .35 / km, 1]) { if (t > 1 || t < 0) continue; await B.go({ frame, ...deg(between(c.from, c.to, t)), km: 1.1, tilt: 0 }); const s = await B.take({ masks: K, items: ['boat'] }); looked++; R.add(C.standing(s), `${C.dist(1100)}, on the way over`, () => [s.colour]); for (const i of s.items) if (i.alpha > .5 && i.px > 9 && i.py > 9 && i.px < s.cam.W - 9 && i.py < s.cam.H - 9) all.push({ t, dir: await B.call('spot', i.px, i.py) }); }
    // the first and the last, those by the shore, and one or two on the way
    for (const i of [...new Set([0, 1, all.length >> 1, all.length - 2, all.length - 1])]) if (all[i]) found.push(all[i]);
  }
  let seen = 0; for (const f of found) { await B.go({ frame, ...deg(f.dir), km: .06, tilt: 0 }); const s = await B.take({ masks: K, items: ['boat'], heights: ['boat', 'river'] }), here = s.items.filter(t => t.alpha > .5 && t.px > 9 && t.py > 9 && t.px < s.cam.W - 9 && t.py < s.cam.H - 9); if (!here.length) continue; const l = C.boats(s); if (l.length) seen++; R.add([C.told(s), C.lifelike(s.items, s.cam), C.standing(s), l].flat(), '60 m', () => [s.colour, s.masks.boat, s.masks.sea]); if (seen < 4) save(`boat-${seen}`, s.colour); }
  R.add(C.F('boats are there to be judged', 3, Math.max(0, least - seen), 0, 'too few', `${seen} judged from 60 m; ${found.length} picked out of ${looked} pictures`), `${near.length} crossings`);
};
/** Bridges from 130 m, each where it stands; the river there and a little up and down it against its banks. at: [[site, km]..] to find them round */
const bridges = (frame, sites, most, least) => async (B, R, { C, save }) => {
  const list = [], n = { deck: 0, high: 0, bank: 0 }; for (const site of sites) { await B.call('go', { site, frame, km: 12, tilt: 0, hour: 12 }, 280000); const h = await B.call('home', site), here = await crossings(B, 'bridge'); for (const c of here) { const p = deg(c.middle), d = Math.hypot(p.lat - h.lat, (p.lon - h.lon) * Math.cos(h.lat / D)) * 300 / D; if (!list.some(q => q.p.lat === p.lat && q.p.lon === p.lon)) list.push({ p, d, c }); } }
  const SEE = { masks: ['sea', 'river', 'road', 'bridge'], items: ['bridge'], heights: ['all', 'river', 'bridge'] };
  for (const { p } of list.sort((a, b) => a.d - b.d).slice(0, most)) { await B.go({ frame, ...p, km: .13, tilt: 0 }); const s = await B.take(SEE), d = C.decks(s), h = C.deckHigh(s), b = C.banks(s); if (d.length) n.deck++; if (h) n.high++; if (b) n.bank++; R.add([d, h, b].flat().filter(Boolean), `bridge at ${p.lat.toFixed(4)}, ${p.lon.toFixed(4)}`, () => [s.colour, s.masks.road, s.masks.river, s.masks.bridge]); }
  R.add(C.F('bridges are there to be judged', 5, Math.max(0, least - Math.min(n.deck, n.high)), 0, 'too few', `${list.length} known, ends of ${n.deck} and height of ${n.high} judged`), `${sites.length} towns`); R.add(C.F('banks are there to be judged', 4, Math.max(0, least - n.bank), 0, 'too few', `${n.bank} places`), `${sites.length} towns`);
};
module.exports = { jobs: [
  { name: 'boats on their way tot', rec: 'tot', run: boats(370, [[-56.44196, 69.24471]], 3) },
  { name: 'boats on their way denokene', rec: 'denokene', run: boats(480, [[44.52839, -73.41906]], 3) },
  { name: 'bridges and banks tot', rec: 'tot', run: bridges(370, [2, 59], 6, 3) },
  { name: 'bridges and banks denokene', rec: 'denokene', run: bridges(480, [4, 39], 6, 3) },
] };
