// Flaws found by eye in the panels, in the measures laid over the map, and in the exam itself. Picked up by tools/picture_exam.js.
const PANELS = { bare: null };                // these pictures are taken with the panels, as a person sees them
const wait = (B, ms) => B.page.waitForTimeout(ms);
/** Let the viewer's own clock run for a while; the panels move by it. */
const beats = async (B, n = 12, ms = 40) => { for (let i = 0; i < n; i++) { await B.call('idle', ms); await wait(B, 15); } await B.call('beat', ms); };
const idle = async (B, n) => { for (let i = 0; i < n; i++) { await B.call('idle', 40); await wait(B, 15); } };
const { inflateSync } = require('zlib');
/** A screenshot, panels and all, as the exam's own kind of picture. */
async function screen(B) {
  const b = await B.page.screenshot(); let at = 8, W, H, n; const parts = []; while (at < b.length) { const len = b.readUInt32BE(at), type = b.toString('latin1', at + 4, at + 8), d = b.subarray(at + 8, at + 8 + len); if (type === 'IHDR') { W = d.readUInt32BE(0); H = d.readUInt32BE(4); n = d[9] === 6 ? 4 : 3; } else if (type === 'IDAT') parts.push(d); at += len + 12; }
  const z = inflateSync(Buffer.concat(parts)), row = W * n, out = new Uint8Array(W * H * 3), cur = new Uint8Array(row), old = new Uint8Array(row);
  for (let y = 0; y < H; y++) { const f = z[y * (row + 1)]; for (let x = 0; x < row; x++) { const v = z[y * (row + 1) + 1 + x], a = x >= n ? cur[x - n] : 0, u = old[x], c = x >= n ? old[x - n] : 0, p = a + u - c, pa = Math.abs(p - a), pb = Math.abs(p - u), pc = Math.abs(p - c); cur[x] = v + [0, a, u, (a + u) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? u : c][f]; } for (let x = 0; x < W; x++) for (let k = 0; k < 3; k++) out[(y * W + x) * 3 + k] = cur[x * n + k]; old.set(cur); }
  return { W, H, a: out };
}
const near = (a, o, c) => Math.hypot(a[o] - c[0], a[o + 1] - c[1], a[o + 2] - c[2]);

/** Every check begins on the phone with nothing open. */
const phone = run => async (B, R, T) => { await B.page.setViewportSize({ width: 412, height: 915 }); await wait(B, 150); for (let i = 0; i < 3; i++) await B.page.evaluate(() => document.querySelector('.pane [aria-label^="Close"]')?.click()); await idle(B, 3); await run(B, R, T); };
/** Buttons that the lower edge of an open card cuts through, or hides just below it although the card has room to grow. */
async function cards(B, R, { C }) {
  await B.go({ site: 2, frame: 370, km: 2, tilt: 0 });
  const ids = await B.page.evaluate(() => { const e = window.__kindling.ctx.data.events.filter(e => e.text && e.cell >= 0).sort((a, b) => a.text.length - b.text.length), q = f => e[Math.floor(f * (e.length - 1))].id, hit = e.find(x => x.title === 'The earthquake hits Brashiog'); return [...(hit ? [hit.id] : []), q(0), q(.5), q(.97), q(1)]; });
  for (const [W, H] of [[412, 915], [412, 780], [360, 640]]) {
    await B.page.setViewportSize({ width: W, height: H }); await wait(B, 120); await idle(B, 4);
    for (const id of ids) for (const how of ['tapped in the story', 'opened by itself']) {
      await B.page.evaluate(([id, quiet]) => { const b = window.__kindling.ctx.bus; b.emit('select', { kind: 'event', id, quiet }); }, [id, how !== 'tapped in the story']); await idle(B, 8); await wait(B, 420);
      const cut = await B.page.evaluate(() => { const box = document.querySelector('.sheet .scroll'), dock = document.querySelector('.dock').getBoundingClientRect().top; if (!box) return [['no card at all', 99]]; const low = Math.min(box.getBoundingClientRect().bottom, dock); return [...box.querySelectorAll('.btn')].slice(0, 2).map(b => [b.textContent, b.getBoundingClientRect().bottom + 6 - low]).filter(x => x[1] > 0); });
      const sky = await B.page.evaluate(() => document.querySelector('.sheet .pane').getBoundingClientRect().top / innerHeight);
      const pic = cut.length ? await screen(B) : null, at = `${W}x${H}, event ${id} ${how}`; R.add(C.F('main buttons of a card are whole', 0, cut.length, 0, 'buttons', cut.length ? `"${cut[0][0]}" is cut ${cut[0][1].toFixed(0)} px too low` : 'all whole'), at, () => [pic]);
      R.add(C.F('the planet stays in sight over a card', 0, .24 - sky, 0, 'of the screen too little', `${(sky * 100).toFixed(0)} % of the screen left`), at);
    }
  }
}
/** What is written on the tape of seasons: no number may be crossed by a stitch, touch another, or be cut by an edge. */
async function tape(B, R, { C }) {
  await B.go({ site: 2, frame: 370, km: 2, tilt: 0 });
  await B.page.evaluate(() => {
    const P = CanvasRenderingContext2D.prototype, L = window.__tape = { text: [], line: [] }, on = c => c.canvas.closest?.('.tape'), was = { t: P.fillText, m: P.moveTo, l: P.lineTo, c: P.clearRect }; let p = [0, 0];
    P.clearRect = function (...a) { if (on(this)) L.text = [], L.line = []; return was.c.apply(this, a); };
    P.fillText = function (s, x, y) { if (on(this)) { const m = this.measureText(s), dx = this.textAlign === 'center' ? -m.width / 2 : 0; L.text.push([s, x + dx, y - m.actualBoundingBoxAscent, x + dx + m.width, y + m.actualBoundingBoxDescent]); } return was.t.apply(this, arguments); };
    P.moveTo = function (x, y) { if (on(this)) p = [x, y]; return was.m.apply(this, arguments); }; P.lineTo = function (x, y) { if (on(this)) L.line.push([Math.min(p[0], x) - 1, Math.min(p[1], y) - 1, Math.max(p[0], x) + 1, Math.max(p[1], y) + 1]); return was.l.apply(this, arguments); };
  });
  for (const [W, H] of [[412, 915], [360, 640], [1280, 800]]) {
    await B.page.setViewportSize({ width: W, height: H }); await screen(B); await wait(B, 150); await idle(B, 3); let bad = 0, few = 0, n = 0, worst = null;
    for (let t = 2; t < 520; t += 3.37) {
      const r = await B.page.evaluate(t => { const { ctx } = window.__kindling; ctx.clock.pause(); ctx.clock.seek(t); window.__exam.idle(20); const { text, line } = window.__tape, w = document.querySelector('.tape').clientWidth, hit = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1], out = []; text.forEach(([s, ...b], i) => { if (b[0] < -.5 || b[2] > w + .5) out.push(`${s} is cut by the edge`); if (line.some(l => hit(b, l))) out.push(`${s} is crossed by a stitch`); if (hit(b, [w / 2 - 2, parseFloat(getComputedStyle(document.querySelector('.tape'), '::after').top) || 0, w / 2 + 2, 99])) out.push(`${s} lies under the red line of now`); if (text.some((o, j) => j > i && hit(b, o.slice(1)))) out.push(`${s} touches another`); }); return { out, n: text.length }; }, t);
      n++; bad += r.out.length; if (!r.n) few++; if (r.out.length && !worst) worst = { t, note: r.out[0], pic: await screen(B) };
    }
    R.add(C.F('year numbers can be read', 0, bad, 0, 'numbers', worst ? `${worst.note} at frame ${worst.t.toFixed(0)}` : `clear at ${n} moments`), `${W}x${H}`, () => [worst.pic]); R.add(C.F('there are year numbers', 0, few, 0, 'moments without', `${few} of ${n}`), `${W}x${H}`);
  }
}
/** A square taken out of the ground must be counted, and a whole ground must not be. */
async function holes(B, R, { C }) {
  for (const p of [{ site: 2, km: 30, tilt: 0 }, { site: 2, km: 2, tilt: 65 }]) {
    await B.go({ frame: 370, ...p }); const count = async () => { const s = await B.take({ holes: true, masks: [] }); let n = 0; for (let i = 0; i < s.holes.a.length; i += 3) if (s.holes.a[i] > 225 && s.holes.a[i + 1] < 40 && s.holes.a[i + 2] > 225) n++; s.n = n; return s; }, all = 412 * 915;
    await B.page.evaluate(() => { window.__ground = window.__kindling.ctx.scene.getObjectByName('ground'); window.__ground.visible = false; }); const s = await count(); await B.page.evaluate(() => { window.__ground.visible = true; });
    R.add(C.F('the exam sees a missing ground', 0, .4 - s.n / all, 0, 'of the picture unseen', `with the ground taken away ${(100 * s.n / all).toFixed(1)} % of the picture counts as a hole`), `${p.km} km, tilted ${p.tilt}`, () => [s.colour, s.holes]);
  }
}
/** What a measure looks like: the colours in the picture must be those of its legend, more must look like more, and it must be there at all. */
const LEGEND = `(() => { const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true }), l = [...document.querySelectorAll('.legend [data-c], .legend .scale span')]; const L = l.map(e => { c.fillStyle = getComputedStyle(e).getPropertyValue('--c').trim(); c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data].slice(0, 3); }); return document.querySelector('.legend .sizes') ? L.flatMap((a, i) => i ? [.25, .5, .75, 1].map(t => a.map((v, k) => L[i - 1][k] + (v - L[i - 1][k]) * t)) : [a]) : L; })()`;          // sizes and lines have every colour between two steps
const choose = async (B, o) => { await B.page.evaluate(async o => { const { ctx } = window.__kindling; if (ctx.measure) return ctx.measure.choose(o); const by = (q, t) => [...document.querySelectorAll(q)].find(b => b.textContent === t), wait = () => new Promise(r => setTimeout(r, 60)); by('.dock nav button', 'View').click(); await wait(); by('.chip', { heat: 'Temperature', goods: 'Goods moving', power: 'Machines at work', null: 'Cloth only' }[o]).click(); await wait(); by('.dock nav button', 'View').click(); }, o); await beats(B, 6); await B.call('settle'); await beats(B, 2); };
async function measures(B, R, { C, save }) {
  const pics = [];
  for (const [o, name] of [['power', 'machine power'], ['goods', 'goods moving']]) for (const km of [900, 200, 60]) {
    await B.go({ site: 2, frame: 370, km, tilt: 0, hour: 10 }); await choose(B, o); const colours = await B.page.evaluate(LEGEND), s = await screen(B), L = await B.page.evaluate(() => { const b = document.querySelector('.legend').getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; }), n = colours.map(() => 0);
    for (let y = 0; y < 760; y++) for (let x = 0; x < s.W; x++) { if (x > L[0] - 9 && x < L[2] + 9 && y > L[1] - 9 && y < L[3] + 9) continue; const q = (y * s.W + x) * 3; let b = 1e9, k = -1; colours.forEach((c, i) => { const d = near(s.a, q, c); if (d < b) { b = d; k = i; } }); if (b < 26) n[k]++; }
    const seen = n.filter(v => v >= 25).length; pics.push(s); R.add(C.F(`${name} shows the colours of its legend`, 0, 2 - seen, 0, 'colours missing', `${seen} of ${colours.length} legend colours are in the picture (${n.join(', ')} px)`), `${km} km over Brashiog`, () => [s]);
    const says = await B.page.evaluate(o => { const L = window.__kindling.ctx.measure?.legend(o); return L && [document.querySelector('.legend').textContent, L.marks.map(m => [m.value, +m.label.replace(/,/g, '')])]; }, o), unit = says && (/^[^,]*, kg/.test(says[0]) ? .001 : /MW/.test(says[0]) ? 1000 : 1);
    R.add(C.F(`the legend of ${name} tells the truth`, 0, says && says[1].every(([v, n]) => Math.abs(n * unit / v - 1) < .02) ? 0 : 1, 0, 'wrong', says ? `"${says[0]}" for ${says[1].map(x => x[0].toPrecision(2)).join(', ')}` : 'it is the same for every planet'), `${km} km`, () => [s]);
    const it = await B.page.evaluate(o => window.__kindling.ctx.measure?.items(o) || [], o), W = it.slice().sort((a, b) => a.value - b.value), wrong = W.filter((q, i) => i && q.px < W[i - 1].px - 1e-6).length; R.add(C.F(`more ${name} is drawn larger`, 0, W.length > 2 && W[W.length - 1].px >= 1.8 * W[0].px && !wrong ? 0 : 1, 0, 'wrong', W.length ? `${W.length} marks from ${W[0].px.toFixed(1)} px for ${W[0].value.toPrecision(2)} to ${W[W.length - 1].px.toFixed(1)} px for ${W[W.length - 1].value.toPrecision(2)}` : 'nothing is drawn for it'), `${km} km`, () => [s]);
  }
  save('marks', ...pics); await choose(B, null);
}
/** Over open sea the colour must be one that the legend has for the temperature there. */
async function heat(B, R, { C, save }) {
  const pics = [];
  for (const [km, lat] of [[900], [900, 60], [900, -50], [150]]) {
    await B.go(lat === undefined ? { site: 2, frame: 370, km, tilt: 0, hour: 10 } : { lat, lon: 20, frame: 370, km, tilt: 0, hour: 10 }); await choose(B, 'heat'); const s = await screen(B), m = await B.take({ masks: ['sea', 'river', 'road', 'trade', 'townmark'], colour: false }), stops = await B.page.evaluate(LEGEND); pics.push(s);
    const pts = []; for (let y = 250; y < 700; y += 9) for (let x = 60; x < 352; x += 9) if (m.masks.sea.a[y * 412 + x] > 250) pts.push([x, y]); if (pts.length < 40) continue;
    const temp = await B.page.evaluate(l => { const { ctx } = window.__kindling, a = ctx.view.a.field('temp'), f = ctx.data.manifest.fields.find(x => x.name === 'temp'), D = window.__exam; return l.map(([x, y]) => { const d = D.spot(x, y); return d ? f.lo + (f.hi - f.lo) * a[ctx.grid.locate(...d)] / 255 : null; }); }, pts), want = await B.page.evaluate(l => { const f = window.__kindling.ctx.measure?.heatAt; return f ? l.map(t => t === null ? null : f(t)) : null; }, temp);
    // without a scale to ask, the nearest colour anywhere between two neighbours of the legend counts
    const any = q => { let b = 1e9; for (let i = 0; i + 1 < stops.length; i++) for (let t = 0; t <= 1; t += .1) b = Math.min(b, near(s.a, q, stops[i].map((v, k) => v + (stops[i + 1][k] - v) * t))); return b; };
    const off = pts.map(([x, y], i) => { const q = (y * 412 + x) * 3; return want ? want[i] ? near(s.a, q, want[i]) : 0 : any(q); }); R.add(C.F('the heat of the sea can be read', 0, C.median(off), 34, 'of 442', `half the sea is farther than ${C.median(off).toFixed(0)} from the colour the legend has for it`), `${km} km, ${lat === undefined ? 'Brashiog' : 'latitude ' + lat}`, () => [s]);
  }
  save('heat', ...pics); await choose(B, null);
  const at = await B.page.evaluate(() => { window.__kindling.ctx.measure?.choose('heat'); const l = [...document.querySelectorAll('.legend [data-at]')].map(e => { const r = e.getBoundingClientRect(); return [+e.dataset.at, (r.left + r.right) / 2]; }); return l; });
  if (at.length > 2) { const k = (at[at.length - 1][1] - at[0][1]) / (at[at.length - 1][0] - at[0][0]); R.add(C.F('the scale is even', 0, Math.max(...at.map(([v, x]) => Math.abs(x - at[0][1] - (v - at[0][0]) * k))), 2, 'px', `${at.length} marks from ${at[0][0]} to ${at[at.length - 1][0]}`), 'temperature'); } else R.add(C.F('the scale is even', 0, 99, 2, 'px', 'the scale has blocks of any width'), 'temperature');
}
module.exports = { LEGEND, screen, beats, jobs: [
  { name: 'cards', query: PANELS, run: phone(cards) }, { name: 'tape', query: PANELS, run: phone(tape) }, { name: 'holes', query: PANELS, run: phone(holes) }, { name: 'measures', query: PANELS, run: phone(measures) }, { name: 'heat', query: PANELS, run: phone(heat) }
] };
