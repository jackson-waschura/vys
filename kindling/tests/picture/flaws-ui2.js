// Flaws found by eye in what is laid over the map: machines without a mark of their own, an event shown where nothing is, a map of water that
// looks like the sea, a road that ends at nothing, a legend that cannot be seen. Picked up by tools/picture_exam.js.
const { screen, beats } = require('./flaws-ui.js'), PANELS = { bare: null };
const LEGEND = `(() => { const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true }); return [...document.querySelectorAll('.legend [data-c], .legend .scale span')].map(e => { c.fillStyle = getComputedStyle(e).getPropertyValue('--c').trim(); c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data].slice(0, 3); }); })()`;
const off = (a, o, c) => Math.hypot(a[o] - c[0], a[o + 1] - c[1], a[o + 2] - c[2]), wait = (B, ms) => B.page.waitForTimeout(ms);
const lum = ([r, g, b]) => { const f = v => (v /= 255) <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; return .2126 * f(r) + .7152 * f(g) + .0722 * f(b); }, contrast = (a, b) => (Math.max(lum(a), lum(b)) + .05) / (Math.min(lum(a), lum(b)) + .05);
const phone = run => async (B, R, T) => { await B.page.setViewportSize({ width: 412, height: 915 }); await wait(B, 150); for (let i = 0; i < 3; i++) await B.page.evaluate(() => document.querySelector('.pane [aria-label^="Close"]')?.click()); await beats(B, 3); await run(B, R, T); };
const choose = async (B, o) => { await B.page.evaluate(o => window.__kindling.ctx.measure.choose(o), o); await beats(B, 6); await B.call('settle'); await beats(B, 2); };
/** Which step of the legend a pixel has, or -1. */
const step = (s, x, y, L, far = 30) => { x = Math.round(x); y = Math.round(y); if (x < 0 || y < 0 || x >= s.W || y >= s.H) return -1; let b = far, k = -1; L.forEach((c, i) => { const d = off(s.a, (y * s.W + x) * 3, c); if (d < b) { b = d; k = i; } }); return k; };

/** Down among the houses every machine that is drawn carries its power, and the middle of the town is free. */
async function machines(B, R, { C, save }) {
  const pics = [];
  for (const p of [{ km: 3.2, tilt: 0 }, { km: 2, tilt: 0 }, { km: .6, tilt: 30 }, { km: .25, tilt: 55 }]) {
    await B.go({ site: 2, frame: 370, hour: 15, ...p }); await choose(B, 'power'); const s = await screen(B), L = await B.page.evaluate(LEGEND), where = `Brashiog, ${p.km} km, tilted ${p.tilt}`; pics.push(s);
    const at = await B.page.evaluate(() => { const { ctx } = window.__kindling, v = new ctx.THREE.Vector3(), out = [], put = (d, up) => { v.set(...d); v.normalize().multiplyScalar(ctx.surface.radius(v) + up / 300000).project(ctx.camera); return [(v.x + 1) / 2 * ctx.view.w, (1 - v.y) / 2 * ctx.view.h, v.z]; }; ctx.probe.items('machine', m => { if (m.alpha > .5) out.push(put([...m.dir], 2)); }); const h = new ctx.THREE.Vector3(); ctx.home(2, h); return { list: out, home: put(h.toArray(), 0), pins: ctx.measure.pins?.() || null, town: ctx.measure.here('power').value }; });
    const seen = at.list.filter(([x, y, z]) => z < 1 && x > 30 && x < 382 && y > 230 && y < 740), marked = seen.filter(([x, y]) => { let n = 0; for (let dy = -75; dy <= 12; dy += 2) for (let dx = -14; dx <= 14; dx += 2) if (step(s, x + dx, y + dy, L, 22) >= 0) n++; return n >= 12 || at.pins?.some(q => Math.hypot(q.x - x, q.footY - y) < 16 && q.value < at.town * .004 && q.alpha > .8); });
    if (seen.length) R.add(C.F('every machine carries its power', 0, seen.length - marked.length, 0, 'machines unmarked', `${marked.length} of ${seen.length} machines in the picture have a mark in a colour of the legend`), where, () => [s]);
    const over = await B.page.evaluate(() => { const l = [...document.querySelectorAll('.name.on')].map(e => [e.textContent, e.getBoundingClientRect()]), out = []; l.forEach(([a, p], i) => l.forEach(([b, q], j) => { if (j > i && p.left < q.right - 1 && p.right > q.left + 1 && p.top < q.bottom - 3 && p.bottom > q.top + 3) out.push(`"${a}" and "${b}"`); })); return out; });
    R.add(C.F('no word lies on another', 0, over.length, 0, 'pairs', over.join(', ') || 'none'), where, () => [s]);
    let n = 0; for (let dy = -9; dy <= 9; dy += 3) for (let dx = -9; dx <= 9; dx += 3) if (step(s, at.home[0] + dx, at.home[1] + dy, L, 22) >= 0) n++; R.add(C.F('the middle of the town is free', 0, p.tilt || p.km > 3 ? 0 : n, 24, 'of 49 spots', `${n} of 49 spots on the square are covered`), where, () => [s]);
    if (at.pins) { const sum = at.pins.reduce((a, q) => a + q.value, 0); R.add(C.F('the machines do not make more than their town', 0, Math.max(0, sum / at.town - 1.001), 0, 'too much', `${sum.toFixed(3)} of ${at.town.toFixed(3)} kW are shown`), where); }
  }
  save('machines', ...pics);
  // far off: no disc hides another
  for (const km of [900, 400, 150]) {
    await B.go({ site: 2, frame: 370, km, tilt: 0, hour: 10 }); await choose(B, 'power'); const s = await screen(B), l = await B.page.evaluate(() => { const { ctx } = window.__kindling; return ctx.measure.discs?.() || ctx.flows.towns.filter(q => q.seen && q.disc > 0).map(q => ({ x: q.x, y: q.y, r: q.disc, open: 0 })); });
    let bad = 0, n = 0; l.forEach((a, i) => l.forEach((b, j) => { if (j <= i) return; n++; const d = (a.r + b.r - Math.hypot(a.x - b.x, a.y - b.y)) / (2 * Math.min(a.r, b.r)); if (d > .12 && Math.min(a.open, b.open) < .5) bad++; })); R.add(C.F('no disc hides another', 0, bad, 0, 'pairs', `${bad} of ${n} pairs of full discs lie on each other`), `${km} km over Brashiog`, () => [s]);
  }
  await choose(B, null);
}
/** An event is shown with the town that its title names in sight, and time stands still once it has happened. */
async function events(B, R, { C, save }) {
  const list = await B.page.evaluate(() => { const D = window.__kindling.ctx.data, t = Object.entries(D.sites); return D.events.filter(e => e.site_uid < 0 && e.cell >= 0 && / (at|near) /.test(e.title)).map(e => { const s = t.find(([, s]) => e.title.includes(s.name)); return s && [e.id, e.title, s[1].name, +s[0], (e.step - D.step0) / D.stepsPerFrame]; }).filter(Boolean); }), pics = [];
  const flood = list.find(x => x[1] === 'Flood at Rhyniog') || list[0]; for (const [id, title, name, uid, t] of [flood, ...list.filter(x => x !== flood).slice(-2)]) {
    await B.go({ site: 2, frame: 370, km: 300, tilt: 0 }); await B.page.evaluate(async id => { const { ctx } = window.__kindling, k = await import(new URL('./js/ui/kit.js', location.href)); k.world(ctx).goEvent(ctx.data.eventById.get(id)); }, id);
    for (let i = 0; i < 60; i++) { for (let j = 0; j < 8; j++) await B.call('idle', 60); if (!await B.page.evaluate(t => { const { ctx } = window.__kindling; return ctx.rig.flight || ctx.clock.t < t || ctx.clock.playing && ctx.clock.t < t + 6; }, t)) break; }
    await B.call('settle'); await beats(B, 8); const s = await screen(B); pics.push(s);
    const o = await B.page.evaluate(uid => { const { ctx } = window.__kindling, q = ctx.flows.towns.find(q => q.uid === uid), top = document.querySelector('.sheet .pane')?.getBoundingClientRect().top ?? 760; return { t: ctx.clock.t, playing: ctx.clock.playing, x: q?.x ?? -99, y: q?.y ?? -99, top, names: [...document.querySelectorAll('.name.on')].map(e => e.textContent), signs: ctx.flows.signs.map(x => [x.e.id, x.px, x.py]), words: [...document.querySelectorAll('.name.on')].map(e => { const r = e.getBoundingClientRect(); return [e.textContent, r.left, r.top, r.right, r.bottom]; }) }; }, uid);
    R.add(C.F('the town in the title is in the picture', 0, o.x > 8 && o.x < 404 && o.y > 60 && o.y < o.top - 8 && o.names.includes(name) ? 0 : 1, 0, 'missing', `${name} at ${o.x.toFixed(0)}, ${o.y.toFixed(0)}; named: ${o.names.join(', ') || 'nothing'}`), title, () => [s]);
    const sign = o.signs.find(x => x[0] === id); R.add(C.F('the event can still be seen', 0, !o.playing && o.t >= t - .1 && o.t < t + 1.2 && sign && sign[1] > 0 && sign[1] < 412 && sign[2] > 0 && sign[2] < o.top ? 0 : 1, 0, 'gone', `it happened at frame ${t.toFixed(1)}, shown is ${o.t.toFixed(1)}, ${o.playing ? 'running on' : 'standing'}; its sign is ${sign ? 'at ' + sign.slice(1).map(v => v.toFixed(0)) : 'gone'}`), title, () => [s]);
    const W = { flood: 'Flood', drought: 'Drought', fire: 'Wildfire', eruption: 'Eruption', quake: 'Earthquake' }, w = sign && o.words.find(x => Object.values(W).includes(x[0]) && title.startsWith(x[0])); if (w) { const d = Math.hypot(Math.max(w[1] - sign[1], 0, sign[1] - w[3]), Math.max(w[2] - sign[2], 0, sign[2] - w[4])); R.add(C.F('the word stands beside its sign', 0, d, 34, 'px', `"${w[0]}" is ${d.toFixed(0)} px from the middle of its sign`), title, () => [s]); }
  }
  save('events', ...pics); await B.page.evaluate(() => { document.querySelector('.pane [aria-label^="Close"]')?.click(); }); await beats(B, 3);
}
/** On the map of water no land looks like the sea, its colours are the legend's, and rivers stand out. */
async function water(B, R, { C, save }) {
  const pics = [];
  await B.go({ site: 2, frame: 370, km: 60, tilt: 0, hour: 10 }); await choose(B, 'water'); await B.take({ masks: ['sea', 'river'], colour: false });
  let S = null;                                                  // the sea, from where there is enough of it; near by there may be none in the picture
  for (const km of [150, 900, 30]) {
    await B.go({ site: 2, frame: 370, km, tilt: 0, hour: 10 }); await beats(B, 4); const s = await screen(B), m = await B.take({ masks: ['sea', 'river', 'road', 'townmark'], colour: false }), L = await B.page.evaluate(LEGEND), where = `${km} km over Brashiog`; pics.push(s);
    for (const k of ['river', 'road', 'townmark']) { const a = m.masks[k].a; if (a.filter(x => x > 9).length > .6 * a.length) a.fill(0); }          // near by, the probe paints these kinds all over the picture: then they say nothing
    const sea = [], land = [], river = []; for (let y = 250; y < 740; y += 2) for (let x = 6; x < 406; x += 2) { const i = y * 412 + x, q = [...s.a.subarray(i * 3, i * 3 + 3)]; if (m.masks.road.a[i] > 9 || m.masks.townmark.a[i] > 9) continue; if (m.masks.sea.a[i] > 250) sea.push(q); else if (m.masks.river.a[i] > 200) river.push(q); else if (m.masks.sea.a[i] < 5 && m.masks.river.a[i] < 5) land.push(q); }
    if (land.length < 100) { R.add(C.F('no land looks like the sea', 0, 1, .03, 'of the land', `no land found: sea ${sea.length} river ${river.length} land ${land.length}; ${Object.entries(m.masks).map(([k, v]) => k + ' ' + v.a.filter(x => x > 9).length)}`), where, () => [s]); continue; }
    const mid = l => [0, 1, 2].map(k => C.median(l.map(q => q[k]))); if (sea.length > 60 || !S) S = mid(sea);
    const like = land.filter(q => Math.hypot(...q.map((v, k) => v - S[k])) < 45).length / land.length;
    R.add(C.F('no land looks like the sea', 0, like, .03, 'of the land', `${(100 * like).toFixed(0)} % of the land has the colour of the sea, ${S.map(Math.round)}; the land is ${mid(land).map(Math.round)}`), where, () => [s]);
    const fit = q => { const n = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); }, a = n(q); let b = 9; for (let i = 0; i + 1 < L.length; i++) for (let t = 0; t <= 1; t += .1) { const c = n(L[i].map((v, k) => v + (L[i + 1][k] - v) * t)); b = Math.min(b, Math.hypot(...a.map((v, k) => v - c[k]))); } return b; };          // light and shade aside
    R.add(C.F('the land has the colours of the legend', 0, C.median(land.filter((_, i) => i % 9 === 0).map(fit)), .10, 'of 1 off in hue', 'half the land is farther off'), where, () => [s]);
    if (river.length > 20) R.add(C.F('rivers stand out on the map of water', 0, 1.9 - contrast(mid(river), mid(land)), 0, 'of contrast missing', `river ${mid(river).map(Math.round)} on land ${mid(land).map(Math.round)}: ${contrast(mid(river), mid(land)).toFixed(2)} to 1`), where, () => [s]);
  }
  save('water', ...pics); await choose(B, null);
}
/** Where people live there is a mark, however few, and a name as soon as there is room. */
async function few(B, R, { C, save }) {
  const pics = [];
  for (const km of [900, 480, 250]) {
    await B.go({ lat: 28, lon: 62, frame: 370, km, tilt: 0, hour: 10 }); await B.go({ site: 55, frame: 370, km, tilt: 0, hour: 10 }); await beats(B, 4); const s = await screen(B); pics.push(s);
    const l = await B.page.evaluate(() => { const spots = [...document.querySelectorAll('.speck')].filter(e => +getComputedStyle(e).opacity > .3).map(e => { const r = e.getBoundingClientRect(); return [(r.left + r.right) / 2, (r.top + r.bottom) / 2]; }), names = [...document.querySelectorAll('.name.on')].map(e => e.textContent), D = window.__kindling.ctx.data; return window.__kindling.ctx.flows.towns.filter(q => q.seen && q.pop >= .5 && q.face > .2 && q.x > 20 && q.x < 392 && q.y > 170 && q.y < 740).map(q => ({ name: D.sites[q.uid].name, pop: q.pop, mark: q.show > .6 || spots.some(p => Math.hypot(p[0] - q.x, p[1] - q.y) < 2), named: names.includes(D.sites[q.uid].name) })); }), no = l.filter(q => !q.mark), un = l.filter(q => !q.named);
    R.add(C.F('every place with people has a mark', 0, no.length, 0, 'places', no.length ? no.map(q => `${q.name} (${q.pop.toFixed(1)} people)`).join(', ') : `all ${l.length}`), `${km} km over Braniog`, () => [s]);
    if (km < 500) R.add(C.F('every place is named where there is room', 0, l.length <= 8 ? un.length : 0, 0, 'places', un.length ? un.map(q => `${q.name} (${q.pop.toFixed(1)} people)`).join(', ') : `all ${l.length}`), `${km} km over Braniog`, () => [s]);
  }
  save('few', ...pics);
}
/** Every step of a legend can be seen, and the legend says how it is at the place looked at. */
async function legend(B, R, { C }) {
  await B.go({ site: 2, frame: 370, km: 30, tilt: 0, hour: 10 });
  for (const o of ['power', 'goods', 'heat', 'water']) {
    await choose(B, o); const s = await screen(B), l = await B.page.evaluate(() => [...document.querySelectorAll('.legend .sizes b')].map(e => { const r = e.getBoundingClientRect(); return [(r.left + r.right) / 2, (r.top + r.bottom) / 2, r.height / 2]; })), worst = l.map(([x, y, h]) => { const at = v => { const i = (Math.round(v) * s.W + Math.round(x)) * 3; return [...s.a.subarray(i, i + 3)]; }, c = at(y); let b = 1; for (let d = h - 1; d <= h + 5; d++) b = Math.max(b, contrast(c, at(y - d))); return b; });
    if (l.length) R.add(C.F('every step of the legend can be seen', 0, 2.2 - Math.min(...worst), 0, 'of contrast missing', worst.map(v => v.toFixed(1)).join(', ')), o, () => [s]);
    const [text, true_] = await B.page.evaluate(o => { const { ctx } = window.__kindling, n = { heat: 'temp', water: 'moist' }[o], f = ctx.view.focus; const c = n && ctx.grid.locate(f.x, f.y, f.z), a = n && ctx.view.a.field(n); return [document.querySelector('.legend').innerText, n ? ctx.data.lut[n][a[c]] : 0]; }, o), n = (text.replace(/\u2212/g, '-').match(/(?:Here|Brashiog): (-?[\d.]+)/) || [])[1];
    R.add(C.F('the legend says how much it is here', 0, n === undefined ? 1 : 0, 0, 'missing', `"${text.split('\n').pop()}"`), o, () => [s]); if (o === 'heat' && n !== undefined) R.add(C.F('the figure is true', 0, Math.abs(n - true_), 2.5, 'degrees', `${n} for ${true_.toFixed(1)}`), o);
  }
  await choose(B, null);
}
module.exports = { jobs: [['machines', machines], ['events', events], ['water', water], ['few', few], ['legend', legend]].map(([name, run]) => ({ name, query: PANELS, run: phone(run) })) };
