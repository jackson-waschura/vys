// Flaws found by eye in the words round the map: a figure that contradicts its line, lines like strings of beads, titles broken over several lines,
// a heading that names a town one cannot see, names written over the sky, peoples of one colour, a scale that ends too soon. Picked up by tools/picture_exam.js.
const { screen, beats } = require('./flaws-ui.js'), PANELS = { bare: null }, wait = (B, ms) => B.page.waitForTimeout(ms);
// The roads of a recording that brings none along are sought for minutes, and flows is not at rest before. No name or legend waits for them, so that is no error here.
const phone = (run, roads) => async (B, R, T) => { await B.page.setViewportSize({ width: 412, height: 915 }); await wait(B, 150); for (let i = 0; i < 3; i++) await B.page.evaluate(() => document.querySelector('.pane [aria-label^="Close"]')?.click()); await beats(B, 3); await run(B, R, T); if (!roads) for (let i = B.errors.length; i--;) if (/^never settled.*"not":\["flows"\]/.test(B.errors[i])) B.errors.splice(i, 1); };
const choose = async (B, o) => { await B.page.evaluate(o => window.__kindling.ctx.measure.choose(o), o); await beats(B, 8); await B.call('settle'); await beats(B, 6); };
const lab = rgb => { const [r, g, b] = rgb.map(v => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4), f = t => t > .008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116, x = f((.4124 * r + .3576 * g + .1805 * b) / .95047), y = f(.2126 * r + .7152 * g + .0722 * b), z = f((.0193 * r + .1192 * g + .9505 * b) / 1.08883); return [116 * y - 16, 500 * (x - y), 200 * (y - z)]; };
const far = (a, b) => { const p = lab(a), q = lab(b); return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]); };

/** The figure for the road at a town and the colour of that road say the same, and the line has one colour from end to end. */
async function goods(B, R, { C, save }) {
  const pics = [];
  for (const km of [8, 2, 1.5]) {
    await B.go({ site: 2, frame: 370, km, tilt: 0, hour: 13 }); await choose(B, 'goods'); const s = await screen(B), where = `Brashiog, ${km} km`; pics.push(s);
    const g = await B.page.evaluate(() => {
      const { ctx } = window.__kindling, c = document.createElement('canvas').getContext('2d', { willReadFrequently: true }), inks = [...document.querySelectorAll('.legend [data-c]')].map(e => { c.fillStyle = getComputedStyle(e).getPropertyValue('--c').trim(); c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data].slice(0, 3); }), figures = [...document.querySelectorAll('.legend .sizes > span')].map(e => +e.textContent.replace(/,/g, ''));
      const most = new Map(ctx.measure.items('goods').map(i => [i.id, i.value])), names = [...document.querySelectorAll('.name.on, .legend, .when, .dock')].map(e => e.getBoundingClientRect()), lines = [];
      for (const [key, w] of most) { const l = ctx.roads.pieces.get(key)?.line; if (!l) continue; const dirs = [], n = l.n; for (let i = 0; i < n; i++) { const r = Math.hypot(l.p[i * 3], l.p[i * 3 + 1], l.p[i * 3 + 2]); dirs.push([l.p[i * 3] / r, l.p[i * 3 + 1] / r, l.p[i * 3 + 2] / r]); } const p = window.__exam.pixels(dirs), out = []; for (let i = 1; i < n; i++) { if (!p[i] || !p[i - 1]) continue; const d = Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); for (let t = 0; t < d && d < 3000; t += 1) { const x = p[i - 1][0] + (p[i][0] - p[i - 1][0]) * t / d, y = p[i - 1][1] + (p[i][1] - p[i - 1][1]) * t / d; if (x > 4 && y > 4 && x < 408 && y < 750 && !names.some(r => x > r.left - 4 && x < r.right + 4 && y > r.top - 4 && y < r.bottom + 4)) out.push([x, y]); } } if (out.length) lines.push([w, out]); }
      return { inks, figures, lines, text: document.querySelector('.legend .now').textContent };
    });
    const m = g.text.match(/: ([\d.,]+) (kg|t)/), says = m ? +m[1].replace(/,/g, '') * (m[2] === 't' ? 1000 : 1) : NaN, unit = /\bt\b/.test(await B.page.evaluate(() => document.querySelector('.legend b').textContent)) ? 1000 : 1, F = g.figures.map(v => v * unit), ink = v => { let i = 0; while (i < F.length - 2 && v > F[i + 1]) i++; const t = Math.min(1, Math.max(0, Math.log(v / F[i]) / Math.log(F[i + 1] / F[i]))); return g.inks[i].map((c, k) => c + (g.inks[i + 1][k] - c) * t); };
    const best = g.lines.sort((a, b) => b[1].length - a[1].length)[0]; if (best) { const rest = g.lines.slice(1).flatMap(l => l[1]); best[1] = best[1].filter(([x, y]) => !rest.some(([a, b]) => Math.hypot(a - x, b - y) < 9)); }          // where two roads join one line lies over the other, and each has its own colour
    if (process.env.TELL) console.log('tell goods', km, g.lines.length, best?.[1].length); if (!best || best[1].length < 40) { R.add(C.F('goods have a line', 0, 1, 0, 'missing', 'none in the picture'), where, () => [s]); continue; }
    // the line is three pixels wide with a dark rim: of the nine pixels at a point the lightest is its middle
    const px = best[1].map(([x, y]) => { let m = null; for (let v = -1; v < 2; v++) for (let u = -1; u < 2; u++) { const i = ((Math.round(y) + v) * s.W + Math.round(x) + u) * 3, q = [...s.a.subarray(i, i + 3)]; if (!m || q[0] + q[1] + q[2] > m[0] + m[1] + m[2]) m = q; } return m; }), mid = [0, 1, 2].map(k => C.median(px.map(q => q[k]))), odd = px.filter(q => far(q, mid) > 6).length / px.length;
    if (process.env.TELL) console.log('tell odd', km, px.map((q, i) => far(q, mid) > 6 ? `${best[1][i].map(Math.round)}:${q}` : '').filter(Boolean).join(' '));
    R.add(C.F('the figure and the line of goods agree', 0, far(mid, ink(says)), 9, 'of colour', `"${g.text}"; the line is rgb ${mid}, the legend has ${ink(says).map(Math.round)} for that`), where, () => [s]);
    R.add(C.F('a line of goods has one colour', 0, odd, .04, 'of its length', `${(100 * odd).toFixed(0)} % of ${px.length} px differ from the rest`), where, () => [s]);
  }
  save('goods', ...pics); await choose(B, null);
}
/** With a legend open the date and the legend's title keep to one line each, and nothing is cut off. */
async function lines(B, R, { C, save }) {
  const pics = [];
  for (const [W, H] of [[412, 915], [360, 640]]) for (const km of [900, 14]) for (const o of ['folk', 'goods', 'heat', 'water', 'power', null]) {
    await B.page.setViewportSize({ width: W, height: H }); await B.go({ ...(km > 100 ? { lat: 8.4, lon: 173.4 } : { site: await B.page.evaluate(() => { const D = window.__kindling.ctx.data; return +Object.entries(D.sites).filter(([, s]) => s.ended_step === null).sort((a, b) => b[1].name.length - a[1].name.length)[0][0]; }) }), frame: 440, km, tilt: 0, hour: 13 }); await choose(B, o);
    const l = await B.page.evaluate(() => [...document.querySelectorAll('.when > div, .legend > b, .legend .now')].filter(e => e.offsetWidth && e.textContent).map(e => { const r = document.createRange(); r.selectNodeContents(e); const tops = new Set([...r.getClientRects()].map(q => Math.round(q.top / 9))); return [e.textContent, e.classList.contains('now') ? 1 : tops.size, e.scrollWidth - e.clientWidth]; })), bad = l.filter(x => x[1] > 1 || x[2] > 1), s = bad.length || W > 400 ? await screen(B) : null; if (W > 400 && km < 100) pics.push(s);
    R.add(C.F('each line of the heading is one line', 0, bad.length, 0, 'broken or cut', bad.map(x => `"${x[0]}" ${x[1] > 1 ? `on ${x[1]} lines` : `cut by ${x[2]} px`}`).join(', ') || l.map(x => x[0]).join(' | ')), `${W}x${H}, ${km} km, ${o}`, () => [s]);
  }
  save('heading', ...pics.slice(0, 5)); await B.page.setViewportSize({ width: 412, height: 915 }); await choose(B, null);
}
/** A town named in the heading is on the screen. */
async function heading(B, R, { C, save }) {
  const pics = [];
  for (const km of [20, 14, 7, 3.5]) {
    await B.go({ lat: 8.4, lon: 173.4, frame: 440, km, tilt: 0, hour: 13 }); await beats(B, 6); const s = await screen(B); pics.push(s);
    const q = await B.page.evaluate(() => { const { ctx } = window.__kindling, t = document.querySelector('.when').innerText, n = (t.match(/ at ([^,\n]+)/) || [])[1], q = n && ctx.flows.towns.find(q => ctx.data.sites[q.uid].name === n); return { n, x: q?.x, y: q?.y }; });
    R.add(C.F('the heading names only what is in the picture', 0, !q.n || q.x > 0 && q.x < 412 && q.y > 0 && q.y < 768 ? 0 : 1, 0, 'names', q.n ? `${q.n} lies at ${q.x?.toFixed(0)}, ${q.y?.toFixed(0)}` : 'no town named'), `over the strait by Latton, ${km} km`, () => [s]);
  }
  save('heading2', ...pics);
}
/** No name over the sky, and no word twice side by side. */
async function sky(B, R, { C, save }) {
  const pics = [];
  for (const [frame, km] of [[480, 3000], [480, 2000], [477, 2500], [440, 2000], [300, 2500], [200, 3000]]) {
    await B.go({ site: 0, frame, km, tilt: 0, hour: 14 }); await beats(B, 14); const s = await screen(B); pics.push(s);
    const l = await B.page.evaluate(() => [...document.querySelectorAll('.name.on')].map(e => { const r = e.getBoundingClientRect(); return { t: e.textContent, event: e.style.fontStyle === 'italic', x: (r.left + r.right) / 2, y: (r.top + r.bottom) / 2, off: [[r.left + 2, r.top + 4], [r.right - 2, r.top + 4], [r.left + 2, r.bottom - 4], [r.right - 2, r.bottom - 4]].filter(([x, y]) => !window.__exam.spot(x, y)).length }; }));
    const off = l.filter(x => x.off), two = l.filter((a, i) => l.some((b, j) => j < i && a.t === b.t && Math.hypot(a.x - b.x, a.y - b.y) < 160));
    R.add(C.F('no name stands in the sky', 0, off.length, 0, 'names', off.map(x => x.t).join(', ') || `all ${l.length} on the planet`), `frame ${frame}, ${km} km`, () => [s]); R.add(C.F('no word twice side by side', 0, two.length, 0, 'words', two.map(x => x.t).join(', ')), `frame ${frame}, ${km} km`, () => [s]);
  }
  save('sky', ...pics);
}
/** On the map of the peoples: those listed have dyes an eye can tell apart, and each has its name on its own land. */
async function peoples(B, R, { C, save }) {
  const pics = [];
  for (const [frame, km] of [[440, 900], [440, 400], [300, 900], [200, 900]]) {
    await B.go({ lat: 8.4, lon: 173.4, frame, km, tilt: 0, hour: 13 }); await choose(B, 'folk'); const s = await screen(B), where = `frame ${frame}, ${km} km`; pics.push(s);
    const g = await B.page.evaluate(() => { const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true }); return { list: [...document.querySelectorAll('.legend .swatch')].map(e => { c.fillStyle = getComputedStyle(e).backgroundColor; c.fillRect(0, 0, 1, 1); return [e.parentNode.querySelector('.lnk').textContent, [...c.getImageData(0, 0, 1, 1).data].slice(0, 3)]; }), names: [...document.querySelectorAll('.name.on')].map(e => e.textContent) }; });
    let low = 99, who = ''; g.list.forEach((a, i) => g.list.forEach((b, j) => { if (j < i) { const d = far(a[1], b[1]); if (d < low) { low = d; who = `${a[0]} rgb ${a[1]} and ${b[0]} rgb ${b[1]}`; } } }));
    if (g.list.length > 1) R.add(C.F('peoples can be told apart', 0, 20 - low, 0, 'too alike', `${who}: ${low.toFixed(0)} apart`), where, () => [s]);
    const there = g.list.filter(([n]) => g.names.includes(n.replace(/^the /i, ''))); R.add(C.F('peoples are named on the map', 0, g.list.length ? Math.max(0, Math.min(2, g.list.length) - there.length) : 0, 0, 'names missing', `${there.map(x => x[0]).join(', ') || 'none'} of ${g.list.map(x => x[0]).join(', ')}`), where, () => [s]);
  }
  save('peoples', ...pics); await choose(B, null);
}
/** The scale of temperature reaches the figure it gives, or says that it stands for more. */
async function scale(B, R, { C, save }) {
  const pics = [];
  for (const [lat, lon, km] of [[8.4, 173.4, 900], [8.4, 173.4, 60], [84, 0, 900]]) {
    await B.go({ lat, lon, frame: 440, km, tilt: 0, hour: 13 }); await choose(B, 'heat'); const s = await screen(B); pics.push(s); const g = await B.page.evaluate(() => { const n = t => +t.replace(/\u2212/g, '-').replace('+', ''), l = [...document.querySelectorAll('.legend [data-at]')].map(e => e.textContent); return { here: n((document.querySelector('.legend .now').textContent.match(/: ([^ ]+)/) || [])[1] || ''), last: n(l[l.length - 1]), more: /\+/.test(l[l.length - 1]), l }; });
    R.add(C.F('the scale reaches what it reports', 0, g.more ? 0 : Math.max(0, g.here - g.last), 0, 'degrees', `here ${g.here}, scale ${g.l.join(' ')}`), `${lat}, ${lon}, ${km} km`, () => [s]);
  }
  save('scale', ...pics); await choose(B, null);
}
module.exports = { jobs: [['goods', goods, 'tot'], ['lines', lines, 'khumavel'], ['heading', heading, 'khumavel'], ['sky', sky, 'inv7'], ['peoples', peoples, 'khumavel'], ['scale', scale, 'khumavel']].map(([name, run, rec]) => ({ name: `words-${name}`, rec, query: PANELS, run: phone(run, name === 'goods') })) };
