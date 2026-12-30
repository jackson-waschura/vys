// Flaws found by eye in the names on the map and in the card of the time band: the greatest towns nameless in the crowd, pale names on cloud and snow,
// peoples' names on the land of others, the land of a people cut out with straight sides, a little map of coarse blocks. Picked up by tools/picture_exam.js.
const fs = require('fs'), { screen, beats } = require('./flaws-ui.js'), PANELS = { bare: null }, wait = (B, ms) => B.page.waitForTimeout(ms);
const S3 = process.env.SEED3 || '';                      // a recording of seed 3, where there is one: SEED3=folder
const quietRoads = B => { for (let i = B.errors.length; i--;) if (/^never settled.*"not":\["flows"\]/.test(B.errors[i])) B.errors.splice(i, 1); };          // no name waits for the roads of a crowded planet
const phone = run => async (B, R, T) => { await B.page.setViewportSize({ width: 412, height: 915 }); await wait(B, 150); for (let i = 0; i < 3; i++) await B.page.evaluate(() => document.querySelector('.pane [aria-label^="Close"]')?.click()); await beats(B, 3); await run(B, R, T); quietRoads(B); };
const choose = async (B, o) => { await B.page.evaluate(o => window.__kindling.ctx.measure.choose(o), o); await beats(B, 8); await B.call('settle'); await beats(B, 6); await wait(B, 350); };
const lum = (r, g, b) => { const f = v => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; return .2126 * f(r) + .7152 * f(g) + .0722 * f(b); };
/** The picture with the names, and the same without them. */
async function both(B) { const s = await screen(B), hide = v => B.page.evaluate(v => { for (const e of document.querySelectorAll('.name, .lead')) e.style.visibility = v; }, v); await hide('hidden'); await wait(B, 60); const o = await screen(B); await hide(''); return [s, o]; }

/** Whoever is greater than a town with a name has a name too, and no name lies on another or on a spot. */
const great = places => async (B, R, { C, save }) => {
  const pics = [];
  for (const { overlays = [null], ...p } of places) { await B.go({ tilt: 0, ...p }); for (const o of overlays) {
    await choose(B, o); const s = await screen(B), at = `frame ${p.frame}, ${p.km} km, ${o || 'no measure'}`; pics.push(s);
    const g = await B.page.evaluate(() => { const { ctx } = window.__kindling, box = e => { const r = e.getBoundingClientRect(); return [r.left, r.top + 3, r.right, r.bottom - 3]; }, names = [...document.querySelectorAll('.name.on')].filter(e => !e.classList.contains('watts')).map(e => ({ t: e.textContent, b: box(e) })), hard = [...document.querySelectorAll('.when, .legend, .dock, .slot *')].filter(e => e.children.length || e.tagName === 'BUTTON').map(box);
      const over = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1], T = ctx.flows.towns.filter(q => q.seen && q.face > .3 && q.pop > 4 && q.x > 14 && q.x < innerWidth - 14 && q.y > 14 && q.y < innerHeight - 14).map(q => ({ name: ctx.data.sites[q.uid].name, pop: q.pop, r: Math.max(q.r, q.disc || 0), x: q.x, y: q.y })).filter(q => !hard.some(h => over(h, [q.x - 9, q.y - 9, q.x + 9, q.y + 9])) && !document.elementFromPoint(q.x, q.y)?.closest('.legend, .dock, .when, button'));
      const has = q => names.some(n => n.t === q.name), least = Math.min(...T.filter(has).map(q => q.pop)), clash = []; names.forEach((a, i) => { names.forEach((b, j) => { if (j < i && over(a.b, b.b)) clash.push(`${a.t} and ${b.t}`); }); for (const q of T) if (over(a.b, [q.x - q.r + 1, q.y - q.r + 1, q.x + q.r - 1, q.y + q.r - 1])) clash.push(`${a.t} on the spot of ${q.name}`); });
      return { n: T.length, mute: T.filter(q => !has(q)).map(q => [q.name, Math.round(q.pop), q.pop > least]), clash }; });
    const lost = g.mute.filter(m => m[2] || m[1] > 70); R.add(C.F('the great towns are named first', 0, lost.length, 0, 'greater ones nameless', lost.map(m => `${m[0]} (${m[1]})`).join(', ') || `${g.n - g.mute.length} of ${g.n} named`), at, () => [s]);
    R.add(C.F('most marks have a name', 0, g.n ? g.mute.length / g.n : 0, .3, 'of them nameless', g.mute.map(m => `${m[0]} (${m[1]})`).join(', ')), at, () => [s]); R.add(C.F('names lie on nothing', 0, g.clash.length, 0, 'clashes', g.clash.join(', ')), at, () => [s]);
  } }
  save('great', ...pics); await choose(B, null);
};
/** Round every letter there is something dark enough to read it by, whatever lies under it. */
const firm = places => async (B, R, { C, save }) => {
  const pics = [];
  for (const { overlay = null, ...p } of places) {
    await B.go({ tilt: 0, ...p }); await choose(B, overlay); const [s, o] = await both(B), at = `frame ${p.frame}, ${p.km} km`; pics.push(s);
    const names = await B.page.evaluate(() => [...document.querySelectorAll('.name.on')].map(e => { const r = e.getBoundingClientRect(); return { t: e.textContent, o: +getComputedStyle(e).opacity, c: getComputedStyle(e).color.match(/[\d.]+/g).slice(0, 3).map(Number), b: [r.left, r.top, r.right, r.bottom].map(Math.round) }; })), W = s.W, L = (a, x, y) => { const i = (y * W + x) * 3; return lum(a[i], a[i + 1], a[i + 2]); };
    for (const n of names) {
      let all = 0, bad = 0, ground = []; for (let y = Math.max(2, n.b[1]); y < Math.min(s.H - 2, n.b[3]); y++) for (let x = Math.max(2, n.b[0]); x < Math.min(W - 2, n.b[2]); x++) { const l = L(s.a, x, y); ground.push(L(o.a, x, y)); const k = (y * W + x) * 3; if (Math.hypot(s.a[k] - n.c[0], s.a[k + 1] - n.c[1], s.a[k + 2] - n.c[2]) > 34) continue; let low = 1, by = 0; for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) { const q = L(s.a, x + i, y + j); low = Math.min(low, q); if (Math.abs(i) < 2 && Math.abs(j) < 2) by = Math.max(by, Math.abs(q - L(o.a, x + i, y + j))); } if (by < .1) continue; /* that is pale ground, and no letter */ all++; if ((l + .05) / (low + .05) < 4.5) bad++; }
      if (all < 12) continue;          // so small that no point is wholly letter
      R.add(C.F('names can be read on any ground', 0, bad / all, .45, 'of the letters too pale', `${n.t}, over ground of ${C.median(ground).toFixed(2)}, opacity ${n.o}`), at, () => [s, o]);
    }
  }
  save('firm', ...pics); await choose(B, null);
};
/** Whose wash lies on a point: it pulls the ground, as it is without the measure, towards one of the dyes. null: nobody's. */
const whose = (W, o, plain, dyes) => { const hue = ([r, g, b]) => { const y = (r + g + b) / 3; return [r - y, g - y, b - y]; }, at = (a, i) => { const q = [0, 0, 0]; for (const d of [0, -3, 3, -W * 3, W * 3]) for (let k = 0; k < 3; k++) q[k] += a[i + d + k] / 5; return q; }, H = dyes.map(([n, d]) => [n, hue(d)]);
  return (x, y) => { const i = (y * W + x) * 3, u = hue(at(o.a, i)), v = hue(at(plain.a, i)); if (Math.hypot(u[0] - v[0], u[1] - v[1], u[2] - v[2]) < 9) return null; let best = null, low = -2; for (const [n, h] of H) { const c = (u[0] * h[0] + u[1] * h[1] + u[2] * h[2]) / (Math.hypot(...u) * Math.hypot(...h) + 1e-6); if (c > low) { low = c; best = n; } } return low > .75 ? best : null; }; };
const dyesOf = B => B.page.evaluate(() => { const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true }); return [...document.querySelectorAll('.legend .swatch')].map(e => { c.fillStyle = getComputedStyle(e).backgroundColor; c.fillRect(0, 0, 1, 1); return [e.parentNode.querySelector('.lnk').textContent.replace(/^the /i, ''), [...c.getImageData(0, 0, 1, 1).data].slice(0, 3)]; }); });
/** The name of a people lies on its own colour, or on nobody's with a line into it; never on another's. */
async function atlas(B, R, { C, save }) {
  const pics = [];
  for (const p of [{ lat: 8.383, lon: 173.4375, frame: 440, km: 900 }, { lat: 8.383, lon: 173.4375, frame: 440, km: 450 }, { lat: 8.383, lon: 173.4375, frame: 300, km: 900 }, { lat: 5, lon: 176, frame: 440, km: 700 }]) {
    await B.go({ tilt: 0, hour: 13, ...p }); await choose(B, 'power'); const [, plain] = await both(B);          // the same paled ground without a dye
    await choose(B, 'folk'); const [s, o] = await both(B), at = `frame ${p.frame}, ${p.km} km`; pics.push(s);
    const g = await B.page.evaluate(() => { const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true }); return { dyes: [...document.querySelectorAll('.legend .swatch')].map(e => { c.fillStyle = getComputedStyle(e).backgroundColor; c.fillRect(0, 0, 1, 1); return [e.parentNode.querySelector('.lnk').textContent.replace(/^the /i, ''), [...c.getImageData(0, 0, 1, 1).data].slice(0, 3)]; }), names: [...document.querySelectorAll('.name.realm.on')].map(e => { const r = e.getBoundingClientRect(), l = e.previousElementSibling; return { t: e.textContent, lead: !!l?.classList.contains('lead') && !l.hidden, b: [r.left + 4, r.top + 5, r.right - 4, r.bottom - 5] }; }) }; });
    const own = whose(s.W, o, plain, g.dyes);
    for (const n of g.names) { let all = 0, mine = 0, other = 0; const who = {}; for (let y = Math.round(n.b[1]); y < n.b[3]; y += 2) for (let x = Math.round(n.b[0]); x < n.b[2]; x += 2) { const w = own(x, y); all++; if (w === n.t) mine++; else if (w) { other++; who[w] = (who[w] || 0) + 1; } }
      R.add(C.F("no people's name lies on another's land", 0, other / all, .08, 'of it', `${n.t}: ${(100 * mine / all).toFixed(0)} % on its own, ${(100 * other / all).toFixed(0)} % on that of ${Object.keys(who).join(', ') || 'others'}`), at, () => [s, o]);
      R.add(C.F("a people's name is on its land or leads to it", 0, n.lead ? 0 : 1 - mine / all, .4, 'of it outside', `${n.t}: ${(100 * mine / all).toFixed(0)} % on its own${n.lead ? ', with a line' : ''}`), at, () => [s, o]); }
  }
  save('atlas', ...pics); await choose(B, null);
}
/** How much of the border between any two in the map m (names, or null) lies in pieces that keep within .6 of a point of a straight line for 30 points and more. */
function ruled(m, W, H) {
  const L = []; for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) { const a = m[y * W + x]; if (a === null) continue; const r = m[y * W + x + 1], u = m[(y + 1) * W + x]; if (r !== null && r !== a) L.push([x + .5, y]); if (u !== null && u !== a) L.push([x, y + .5]); }
  const best = new Float32Array(L.length); for (let a = 0; a < 90; a++) { const ux = Math.cos(a * Math.PI / 90), uy = Math.sin(a * Math.PI / 90), rows = new Map(); L.forEach(([x, y], i) => { const k = Math.floor((y * ux - x * uy) / .6); if (!rows.has(k)) rows.set(k, []); rows.get(k).push([x * ux + y * uy, i]); });
    for (const [k, v] of rows) { const w = v.concat(rows.get(k + 1) || []).sort((p, q) => p[0] - q[0]); for (let from = 0, i = 1; i <= w.length; i++) if (i === w.length || w[i][0] - w[i - 1][0] > 2.5) { const l = w[i - 1][0] - w[from][0]; for (let j = from; j < i; j++) if (l > best[w[j][1]]) best[w[j][1]] = l; from = i; } } }
  return { n: L.length, share: L.length ? best.filter(l => l > 30).length / L.length : 0, longest: Math.max(0, ...best) };
}
/** The borders between two peoples bend like borders: no long stretch of one is straight as a ruler. */
async function borders(B, R, { C, save }) {
  const pics = [];
  for (const p of [{ lat: 4.5, lon: 176.5, frame: 440, km: 450 }, { lat: 9.5, lon: 172.5, frame: 440, km: 450 }]) {
    await B.go({ tilt: 0, hour: 13, ...p }); await choose(B, 'power'); const [, plain] = await both(B);          // the same paled ground without a dye
    await choose(B, 'folk'); const [, o] = await both(B); pics.push(plain, o); const W = o.W, own = whose(W, o, plain, await dyesOf(B)), m = new Array(W * o.H).fill(null), X0 = 4, Y0 = 165, Y1 = 755; for (let y = Y0; y < Y1; y++) for (let x = X0; x < W - 4; x++) m[y * W + x] = own(x, y);
    // a river or a road through a land is no border: whose most of the points round about are
    const raw = m.slice(); for (let y = Y0 + 8; y < Y1 - 8; y++) for (let x = X0 + 8; x < W - 12; x++) { const n = new Map(); let top = null, most = 0; for (let j = -8; j <= 8; j += 2) for (let i = -8; i <= 8; i += 2) { const q = raw[(y + j) * W + x + i], c = (n.get(q) || 0) + 1; n.set(q, c); if (c > most) { most = c; top = q; } } m[y * W + x] = top; }
    const { share, longest, n } = ruled(m, W, o.H); R.add(C.F('borders of peoples are not ruled lines', 0, share, .42, 'of them ruled', `${(share * 100).toFixed(0)} % of ${n} points lie in straight pieces of 30 px and more, the longest ${longest.toFixed(0)} px`), `${p.lat}, ${p.lon}, ${p.km} km`, () => [o]);
  }
  save('borders', ...pics); await choose(B, null);
}
/** The card of the time band: its picture is as sharp as the screen, has shores and no steps, and leaves the view free. */
async function card(B, R, { C, save }) {
  const pics = [];
  for (const [km, f] of [[1.5, .35], [1.5, .8], [300, .5]]) {
    await B.go({ site: 2, frame: 370, km, tilt: km < 9 ? 30 : 0, hour: 13 }); await beats(B, 6); const at = `${km} km, pulled to ${f * 100} %`;
    const b = await B.page.evaluate(() => { const r = document.querySelector('.weave').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }); await B.page.mouse.move(b[0] + b[2] * .3, b[1] + b[3] / 2); await B.page.mouse.down(); await B.page.mouse.move(b[0] + b[2] * f, b[1] + b[3] / 2, { steps: 4 }); for (let i = 0; i < 12; i++) { await beats(B, 3); await wait(B, 120); } await B.page.mouse.move(b[0] + b[2] * f + 1, b[1] + b[3] / 2); await beats(B, 6); await wait(B, 300);
    const s = await screen(B); pics.push(s); const g = await B.page.evaluate(() => { const c = document.querySelector('.preview canvas'), p = document.querySelector('.preview').getBoundingClientRect(); if (!c || c.hidden || !c.width) return { area: p.width * p.height / innerWidth / innerHeight }; const a = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, W = c.width, H = c.height, css = c.getBoundingClientRect().width; let run = 0; const jump = (i, j) => Math.abs(a[i] - a[j]) + Math.abs(a[i + 1] - a[j + 1]) + Math.abs(a[i + 2] - a[j + 2]) > 110 && a[i + 3] > 250 && a[j + 3] > 250;
      for (let y = 1; y < H; y++) for (let x = 0, n = 0; x < W; x++) { const i = (y * W + x) * 4; n = jump(i, i - W * 4) ? n + 1 : 0; run = Math.max(run, n); } for (let x = 1; x < W; x++) for (let y = 0, n = 0; y < H; y++) { const i = (y * W + x) * 4; n = jump(i, i - 4) ? n + 1 : 0; run = Math.max(run, n); }
      let blank = 0, all = 0; for (let i = 3; i < a.length; i += 4) { all++; if (!a[i]) blank++; } return { area: p.width * p.height / innerWidth / innerHeight, sharp: W / css / devicePixelRatio, run: run * css / W, blank: blank / all }; });
    await B.page.mouse.up(); R.add(C.F('the card of time leaves the view free', 0, g.area, .085, 'of the screen'), at, () => [s]); R.add(C.F('the picture on the card is as sharp as the screen', 0, 1 - (g.sharp || 0), .02, 'short', `${g.sharp?.toFixed(2)} points a pixel`), at, () => [s]); R.add(C.F('shores on the card have no steps', 0, g.run ?? 99, 12, 'px ruled straight'), at, () => [s]);
  }
  save('card', ...pics);
}
const K = { lat: 8.383, lon: 173.4375, frame: 440, hour: 13 }, jobs = [['great', great([{ ...K, km: 900, overlays: ['power', 'folk', 'heat', null] }, { ...K, km: 1400 }, { ...K, km: 450, overlays: [null, 'power'] }, { ...K, km: 300, hour: 0 }]), 'khumavel'], ['firm', firm([{ site: 2, frame: 370, km: 900, hour: 13 }, { site: 2, frame: 370, km: 450, hour: 13 }]), 'tot'], ['firm-rindiz', firm([{ lat: -.89, lon: 107.81, frame: 420, km: 250, hour: 13 }]), 'rindiz'], ['atlas', atlas, 'khumavel'], ['borders', borders, 'khumavel'], ['card', card, 'tot']];
if (fs.existsSync(S3)) jobs.push(['great-3', great([{ lat: 32.22, lon: 102.19, frame: 400, km: 900, hour: 13 }]), S3], ['firm-3', firm([{ lat: 32.22, lon: 102.19, frame: 400, km: 900, hour: 13 }]), S3]);
module.exports = { ruled, jobs: jobs.map(([name, run, rec]) => ({ name: `names-${name}`, rec, query: PANELS, run: phone(run) })) };
