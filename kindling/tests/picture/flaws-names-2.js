// Names and signs of events under every way of moving the map: slid slowly and fast, from on high and back, turned, while time runs and while it is pulled, on a phone and on a desk. Picked up by tools/picture_exam.js.
// flaws-names.js asks of each sheet of letters; here it is asked of the place: a name that goes out on one side of its town and comes up on the other within a tenth of a second, while the first still fades, is one name, that changes sides.
const { beats } = require('./flaws-ui.js'), N = 240;
/** Moves the map for n pictures of 33 ms and writes down, picture by picture, every name that is on: [picture, left, top, width, height, x and y of what it belongs to, number of the sheet of letters]. Runs in the page. */
const journey = (B, how, n = N, warm = 60) => B.page.evaluate(async ([how, n, warm]) => {
  const { ctx } = window.__kindling, X = window.__exam, g = ctx.rig, real = performance.now.bind(performance); let t = Math.max(real(), window.__late || 0); performance.now = () => t; const log = {}, away = {}, small = [], ids = new Map(), t0 = ctx.clock.t, d0 = g.dist; let work = 0; const words = new Map(), great = [0, 0, {}], had = new Set();
  const slide = (x, y) => { const m = X.cam().mpp / 3e5; g.focus.addScaledVector(g.right, x * m).addScaledVector(g.up.clone().addScaledVector(g.focus, -g.up.dot(g.focus)).normalize(), y * m).normalize(); const f = g.fwd; f.addScaledVector(g.focus, -f.dot(g.focus)).normalize(); }, zoom = k => { g.goal = g.dist = g.dist * k; };
  const ways = { slow: () => slide(1.3, .4), down: () => slide(-.5, 1.2), back: () => slide(-1.6, -.2), fast: () => slide(9, -4), dive: () => zoom(.995), climb: () => zoom(1.005), land: () => zoom(.984), lift: () => zoom(1.016), turn: () => g.swing(.006), rock: i => slide(1.5 * Math.cos(i / 6), 1.2 * Math.cos(i / 6)), stand: () => {}, time: () => {}, pull: i => ctx.clock.seek(t0 - i * .25), scrub: i => ctx.clock.seek(t0 - 25 * (1 - Math.cos(i / 30))), 'stop and go': i => { if (i % 40 < 25) slide(3, 1); } };
  try {
    for (let i = -warm; i < n; i++) {
      if (i === 0 && how === 'time') ctx.clock.play(); if (i >= 0) ways[how](i); window.__late = t += 33; const a = real(); X.idle(33); if (i >= 0) work += real() - a; if (i % 20 === 0) await new Promise(f => setTimeout(f, 0)); if (i < 0) continue;
      const towns = new Map(ctx.flows.towns.filter(q => q.seen).map(q => [ctx.data.sites[q.uid]?.name, q])), hard = [...document.querySelectorAll('.dock, .legend, .when, .sheet .pane')].map(e => e.getBoundingClientRect()), under = q => q.x < 4 || q.y < 4 || q.x > innerWidth - 4 || q.y > innerHeight - 4 || hard.some(h => q.x > h.left - 4 && q.x < h.right + 4 && q.y > h.top - 4 && q.y < h.bottom + 4);
      for (const [k, q] of towns) if (under(q)) (away[k] ||= []).push(i); const pins = ctx.opts.overlay === 'power' ? ctx.measure.pins() : []; for (const p of pins) if (under(p)) (away['kW ' + p.name] ||= []).push(i);
      // while time is pulled a name goes with its town, and a word with its event
      if (/pull|scrub/.test(how)) { for (const k of Object.keys(log)) if (!/^(sign|people|kW) /.test(k) && !(towns.get(k)?.pop > 5)) (away[k] ||= []).push(i); for (const [k, id] of words) if (!ctx.flows.signs.some(s => String(s.e.id) === id && s.word > .3)) (away[k] ||= []).push(i); }
      const inner = q => q.pop > 20 && 300 * q.px < 260 && q.x > 70 && q.x < innerWidth - 70 && q.y > 130 && q.y < innerHeight - 190 && !under(q), top = [...towns].filter(q => q[0] && !under(q[1])).sort((a, b) => b[1].pop - a[1].pop).slice(0, 3).filter(q => inner(q[1])), on = new Set([...document.querySelectorAll('.name.on')].map(e => e.textContent)); for (const k of on) had.add(k); for (const [k, q] of top) { if (!had.has(k) || q.face < .35) continue; great[0]++; if (!on.has(k)) { great[1]++; great[2][k] = (great[2][k] || 0) + 1; } }
      for (const e of document.querySelectorAll('.name.on')) {
        const b = e.getBoundingClientRect(), realm = e.classList.contains('realm'), word = e.style.fontStyle === 'italic', x = b.left + b.width / 2, y = b.top + b.height / 2; const sheet = ids.get(e) ?? (ids.set(e, ids.size), ids.size - 1); let q = null, k = e.textContent;          // several things happen at one town: the word tells which is its own; the nearest sign may be another's, and then it would seem to leap
        if (e.dataset.pin) { k = 'kW ' + e.dataset.pin; for (const p of pins) if (p.name === e.dataset.pin && (!q || Math.hypot(p.x - x, p.y - y) < Math.hypot(q.x - x, q.y - y))) q = p; } else if (e.classList.contains('watts')) continue; else if (word) { let low = 90; const own = e.dataset.event, mine = own === undefined ? ctx.flows.signs : ctx.flows.signs.filter(s => String(s.e.id) === own); if (own !== undefined) low = 1 / 0; for (const s of mine) { const l = Math.hypot(s.px - x, s.py - y); if (l < low) { low = l; q = { x: s.px, y: s.py }; } } k = `sign ${k} #${sheet}`; if (own !== undefined) words.set(k, own); } else if (!realm) q = towns.get(k); else k = 'people ' + k;
        (log[k] ||= []).push([i, b.left, b.top, b.width, b.height, q ? q.x : null, q ? q.y : null, sheet]); const s = parseFloat(getComputedStyle(e).fontSize); if (i % 60 === 0 && s < 13) small.push([k, s]);
      }
    }
  } finally { delete performance.now; if (ctx.clock.playing) ctx.clock.pause(); }
  return { log, away, small, great, km: [d0 * 300, g.dist * 300], work: work / n, W: innerWidth, H: innerHeight };
}, [how, n, warm]);
/** What a reader would mind: `blink`: out, though its town was in sight, and back within 3 s, or on for less than a second in the middle of the journey; `leap`: it moved otherwise than its town by more than 3 px (what goes over to
 *  another side comes up there anew and does not leap); `sides`: how often each changed sides; `lie`: pairs that lay on each other, for how many pictures at a stretch. */
function read({ log, away = {} }, n = N, slid = true) {
  const blink = [], leap = [], sides = {}, at = {}, lie = {};
  for (const [k, l] of Object.entries(log)) {
    const gone = (a, b) => (away[k] || []).some(i => i > a && i < b); let from = 0;
    for (let i = 1; i <= l.length; i++) { const p = l[i - 1], q = l[i]; if (q && q[0] === p[0]) continue; if (!q || q[0] - p[0] > 3) { if (q && q[0] - p[0] < 90 && !gone(p[0], q[0])) blink.push([k, p[0], q[0] - p[0]]); if (l[from][0] > 3 && p[0] < n - 4 && p[0] - l[from][0] < 29 && !gone(p[0], p[0] + 12)) blink.push([k, l[from][0], l[from][0] - p[0] - 1]); from = i; continue; }
      if ((q[5] === null || p[5] === null) && q[7] === p[7]) { const d = Math.hypot(q[1] - p[1], q[2] - p[2]); if (d > 24) leap.push([k, q[0], d, 'px']); continue; }
      const d = Math.hypot(q[1] - p[1] - q[5] + p[5], q[2] - p[2] - q[6] + p[6]); if (q[7] !== p[7]) (sides[k] ||= []).push([q[0], Math.round(d)]); else if (d > (slid ? 3 : 9)) leap.push([k, q[0], d]); }
    for (const [i, x, y, w, h] of l) (at[i] ||= []).push([k, x + 2, y + 3, x + w - 2, y + h - 3]);
  }
  const now = {}; for (let i = 0; i < n; i++) { const o = at[i] || [], here = new Set(); o.forEach((a, m) => { for (let j = 0; j < m; j++) { const b = o[j]; if (a[0] !== b[0] && a[1] < b[3] && a[3] > b[1] && a[2] < b[4] && a[4] > b[2]) here.add(a[0] + ' and ' + b[0]); } }); for (const k of Object.keys(now)) if (!here.has(k)) delete now[k]; for (const k of here) { now[k] = (now[k] || 0) + 1; lie[k] = Math.max(lie[k] || 0, now[k]); } }
  return { blink, leap, sides, lie, shown: Object.keys(log).length };
}
const worst = o => Object.entries(o).sort((a, b) => (b[1].length ?? b[1]) - (a[1].length ?? a[1]))[0], HOW = { slow: 'slid slowly', down: 'slid slowly down', back: 'slid slowly back', fast: 'slid fast', dive: 'going down', climb: 'going up', land: 'coming down to the houses', lift: 'rising from the houses', turn: 'turned', rock: 'under a trembling hand', time: 'while time runs', pull: 'while time is pulled', scrub: 'while time is pulled to and fro', stand: 'at rest', 'stop and go': 'moved by fits and starts' };
const sheets = async (B, W, H) => { await B.page.setViewportSize({ width: W, height: H }); await B.page.waitForTimeout(200); await B.page.evaluate(() => document.querySelector('.slot-modal')?.click()); await beats(B, 3); };
const moved = (W, H, places) => async (B, R, { C }) => {
  await sheets(B, W, H);
  for (const { who, hows, overlay = null, ...p } of places) for (const how of hows) {
    await B.go({ tilt: 0, hour: 12, overlay: null, ...p }); if (overlay) { await B.page.evaluate(o => window.__kindling.ctx.measure.choose(o), overlay); await beats(B, 40); }
    const g = await journey(B, how), r = read(g, N, !['dive', 'climb', 'turn', 'land', 'lift'].includes(how)), at = `${who}, ${p.km} km, ${W} x ${H}, ${HOW[how]}`; if (overlay) await B.page.evaluate(() => window.__kindling.ctx.measure.choose(null));
    if (process.env.TELL) console.log('tell', at, 'shown', r.shown, overlay === 'power' ? `kW ${Object.keys(g.log).filter(k => k.startsWith('kW ')).length}` : '', 'work', g.work.toFixed(2), 'blink', JSON.stringify(r.blink), 'leap', JSON.stringify(r.leap.slice(0, 6)), 'sides', JSON.stringify(r.sides), 'lie', JSON.stringify(r.lie), 'great', JSON.stringify(g.great));
    const by = {}; for (const b of r.blink) (by[b[0]] ||= []).push(b); const b = worst(by), s = worst(r.sides), l = worst(r.lie);
    if (overlay === 'power') R.add(C.F('there were figures of power to look at', 0, Object.keys(g.log).some(k => k.startsWith('kW ')) ? 0 : 1, 0, 'missing', Object.keys(g.log).join(', ')), at);
    R.add(C.F('there were names to look at', 0, r.shown ? 0 : 1, 0, 'missing', `${r.shown} names`), at);
    R.add(C.F('no name goes out and is back at once, or flashes up', 3, r.blink.length / Math.max(1, r.shown), .1, 'of the names', b ? `${b[0]} at picture ${b[1].map(b => `${b[1]} (${b[2] > 0 ? `out for ${b[2]}` : `on for ${-b[2]}`})`).join(', ')}; ${r.blink.length} in all, of ${r.shown}` : `${r.shown} names`), at);
    R.add(C.F('names and signs move with the ground', 3, r.leap.length, 0, 'leaps', r.leap.length ? `${r.leap[0][0]} by ${r.leap[0][2].toFixed(1)} px at picture ${r.leap[0][1]}` : `${r.shown} names`), at);
    R.add(C.F('a name keeps its side', 3, s ? s[1].length : 0, how === 'rock' ? 1 : how === 'turn' ? 3 : 2, 'changes', s ? `${s[0]}: ${s[1].map(q => `${q[1]} px at ${q[0]}`).join(', ')}; ${Object.keys(r.sides).length} of ${r.shown} changed` : `${r.shown} names`), at);
    R.add(C.F('names do not lie on each other for longer than they take to fade', 0, l ? l[1] : 0, 9, 'pictures', l ? l[0] : ''), at);
    if (!['fast', 'pull'].includes(how)) R.add(C.F('the greatest keep their names on the way', 0, g.great[1] / Math.max(1, g.great[0]), .1, 'of the way nameless', Object.entries(g.great[2]).map(q => `${q[0]} for ${q[1]} pictures`).join(', ')), at);
    R.add(C.F('names are large enough', 0, g.small.length, 0, 'names', g.small.map(s => `${s[0]} ${s[1]} px`).join(', ')), at);
  }
};
/** The same view, reached by sliding, from above, from below and by turning: nearly the same names, and the great ones all. */
const ways = (W, H, places) => async (B, R, { C }) => {
  await sheets(B, W, H);
  for (const { who, ...p } of places) {
    const got = []; for (const by of ['straight', 'slid', 'from above', 'from below', 'turned']) {
      await B.go({ tilt: 0, hour: 12, overlay: null, ...p }); await B.page.evaluate(() => { const { ctx } = window.__kindling, g = ctx.rig; window.__stand = { f: g.focus.clone(), w: g.fwd.clone(), d: g.dist }; });
      got.push([by, await B.page.evaluate(async by => { const { ctx } = window.__kindling, X = window.__exam, g = ctx.rig, S = window.__stand, real = performance.now.bind(performance); let t = Math.max(real(), window.__late || 0); performance.now = () => t; const beat = async n => { for (let i = 0; i < n; i++) { window.__late = t += 33; X.idle(33); if (i % 20 === 0) await new Promise(f => setTimeout(f, 0)); } };
        try { const n = 90, set = k => { g.focus.copy(S.f); g.fwd.copy(S.w); g.at.copy(S.f); g.dist = g.goal = S.d; if (by === 'slid') { g.focus.addScaledVector(g.right, k * n * 2.5 * X.cam().mpp / 3e5).normalize(); } if (by === 'from above') g.dist = g.goal = S.d * (1 + k * 1.2); if (by === 'from below') g.dist = g.goal = S.d / (1 + k * 1.2); g.square?.(); if (by === 'turned') g.swing(k * .9); };
          if (by !== 'straight') { set(1); await beat(40); for (let i = n; i >= 0; i--) { set(i / n); await beat(1); } } await beat(90); return [...document.querySelectorAll('.name.on')].filter(e => e.style.fontStyle !== 'italic').map(e => [e.textContent, ctx.flows.towns.find(q => ctx.data.sites[q.uid]?.name === e.textContent)?.pop || 0]).sort((a, b) => b[1] - a[1]); } finally { delete performance.now; } }, by)]); }
    const first = got[0][1].map(q => q[0]); for (const [by, l] of got.slice(1)) { const o = l.map(q => q[0]), same = first.filter(n => o.includes(n)).length, all = new Set([...first, ...o]).size, top = first.slice(0, Math.ceil(first.length / 2)), miss = top.filter(n => !o.includes(n)), at = `${who}, ${p.km} km, ${W} x ${H}, ${by}`; if (process.env.TELL) console.log('tell ways', at, same, all, miss.join());
      R.add(C.F('the same names by another way', 0, all ? 1 - same / all : 1, .25, 'of them others', `${first.filter(n => !o.includes(n)).join(', ') || 'none'} missing, ${o.filter(n => !first.includes(n)).join(', ') || 'none'} more`), at); R.add(C.F('the great names by every way', 0, miss.length, 0, 'missing', miss.join(', ') || `${top.length} great ones`), at); }
  }
};
const phone = [412, 915], desk = [1366, 768], own = { shot: null, bare: null }, K = { who: 'site 124', site: 124, frame: 480 }, T = { who: 'Brashiog', site: 2, frame: 370 }, D = { who: 'site 1', site: 1, frame: 440 };
module.exports = { read, journey, jobs: [
  { name: 'names while moving khumavel', rec: 'khumavel', query: own, run: moved(...phone, [{ ...K, km: 700, hows: ['slow', 'fast', 'dive', 'climb', 'turn', 'rock', 'time', 'pull', 'scrub', 'stop and go'] }, { ...K, km: 2400, hows: ['slow', 'climb'] }]) },
  { name: 'names while moving tot', rec: 'tot', query: own, run: moved(...phone, [{ ...T, km: 700, hows: ['fast', 'climb', 'turn', 'rock', 'time'] }, { ...T, km: 60, hows: ['down', 'dive', 'climb'] }, { ...T, km: 6, hows: ['slow', 'climb'] }]) },
  { name: 'names while moving denokene', rec: 'denokene', query: own, run: moved(...phone, [{ ...D, km: 900, hows: ['slow', 'climb', 'turn', 'rock', 'time'] }, { ...D, km: 250, hows: ['down', 'dive'] }]) },
  { name: 'figures of power while moving tot', rec: 'tot', query: own, run: moved(...phone, [{ ...T, km: 1.2, tilt: 30, overlay: 'power', hows: ['back', 'slow', 'turn', 'rock'] }, { ...T, km: .6, overlay: 'power', hows: ['back', 'climb'] }]) },
  { name: 'names near the ground tot', rec: 'tot', query: own, run: moved(...phone, [{ ...T, km: 3, tilt: 60, hows: ['slow', 'turn', 'land'] }, { ...T, km: .12, tilt: 60, hows: ['lift'] }, { ...T, km: 1.5, tilt: 72, hows: ['slow', 'rock'] }]) },
  { name: 'names on a desk khumavel', rec: 'khumavel', view: { W: 1366, H: 768, dpr: 1 }, query: own, run: moved(...desk, [{ ...K, km: 700, hows: ['slow', 'fast', 'climb', 'turn', 'rock', 'time'] }]) },
  { name: 'peoples while moving khumavel', rec: 'khumavel', query: own, run: moved(...phone, [{ who: 'the strait', lat: 8.383, lon: 173.4375, frame: 440, km: 900, overlay: 'folk', hows: ['slow', 'down', 'climb', 'rock'] }]) },
  { name: 'names by other ways', rec: 'khumavel', query: own, run: ways(...phone, [{ ...K, km: 700 }, { ...K, km: 300 }]) },
] };
