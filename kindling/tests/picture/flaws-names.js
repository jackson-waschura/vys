// Names on the map while the hand moves it slowly: they go along with their towns and do not blink. Picked up by tools/picture_exam.js.
// The pages of the other jobs are set to `shot`, where every picture is laid out anew and nothing is remembered; so this one is opened as the owner opens it. The names keep time by performance.now():
// that is set by hand here, 33 ms for a picture, or a slow machine would see other names than a quick one. It never runs backwards from one journey to the next: the names would wait for it and nothing would be laid.
const { beats } = require('./flaws-ui.js');
/** Move the map so many pixels in each picture, for so many pictures. Of every name: when it was on, and where its town was. */
const pan = (B, dx, dy, n) => B.page.evaluate(async ([dx, dy, n]) => {
  const { ctx } = window.__kindling, X = window.__exam, g = ctx.rig, real = performance.now.bind(performance); let t = Math.max(real(), window.__late || 0); performance.now = () => t; const out = {}, at = {}, ids = new Map(); try {
    const step = (x, y) => { const m = X.cam().mpp / 3e5; g.focus.addScaledVector(g.right, x * m).addScaledVector(g.up.clone().addScaledVector(g.focus, -g.up.dot(g.focus)).normalize(), y * m).normalize(); const f = g.fwd; f.addScaledVector(g.focus, -f.dot(g.focus)).normalize(); };
    for (let i = -60; i < n; i++) { if (i >= 0) step(dx, dy); window.__late = t += 33; X.idle(33); if (i % 20 === 0) await new Promise(f => setTimeout(f, 0)); if (i < 0) continue;
      for (const e of document.querySelectorAll('.name')) { if (!e.classList.contains('on')) continue; if (!ids.has(e)) ids.set(e, ids.size); const k = e.textContent + '#' + ids.get(e);          // two floods are two signs, not one that leaps
         const b = e.getBoundingClientRect(); (out[k] ||= []).push([i, Math.round(b.left), Math.round(b.top), Math.round(b.width), Math.round(b.height)]); }
      for (const q of ctx.flows.towns) if (q.seen) (at[q.name || ctx.data.sites[q.uid]?.name] ||= []).push([i, Math.round(q.x), Math.round(q.y)]); } } finally { delete performance.now; }
  return { out, at, W: innerWidth, H: innerHeight };
}, [dx, dy, n]);
/** How often a name that was there goes out and is back within 3 s: `blinks`; and how often one leaps by more than its own height while it is on. */
function judge({ out }, n) {
  const blink = [], leap = []; let shown = 0; for (const [name, l] of Object.entries(out)) { shown++; for (let i = 1; i < l.length; i++) { const gap = l[i][0] - l[i - 1][0]; if (gap > 1 && gap < 90) blink.push([name, l[i - 1][0], gap]); if (gap === 1 && Math.hypot(l[i][1] - l[i - 1][1], l[i][2] - l[i - 1][2]) > 12) leap.push([name, l[i][0], Math.hypot(l[i][1] - l[i - 1][1], l[i][2] - l[i - 1][2])]); }
    // on for less than a second in the middle of the journey: nobody can read that
    let a = 0; for (let i = 1; i <= l.length; i++) if (i === l.length || l[i][0] - l[i - 1][0] > 1) { if (l[a][0] > 3 && l[i - 1][0] < n - 4 && i - a < 30) blink.push([name, l[a][0], a - i]); a = i; } }
  return { blink, leap, shown };
}
/** Of the name that blinks most: where it stood beside its town, each time it came. */
const sides = g => { const { blink } = judge(g, 300), n = blink[0]?.[0]; if (!n) return []; const l = g.out[n], p = g.at[n.replace(/#.*/, '')] || [], o = []; for (let i = 0; i < l.length; i++) if (!i || l[i][0] - l[i - 1][0] > 1) { const q = p.find(e => e[0] === l[i][0]); o.push([l[i][0], ...(q ? [l[i][1] - q[1], l[i][2] - q[2], q[1], q[2]] : [l[i][1], l[i][2]])]); } return o.slice(0, 14); };
const slowly = places => async (B, R, { C }) => {
  await B.page.setViewportSize({ width: 412, height: 915 }); await B.page.waitForTimeout(150); await B.page.evaluate(() => document.querySelector('.slot-modal')?.click()); await beats(B, 3);
  // the card of welcome lies over half the map, and names keep clear of it: behind it they come and go, and nobody looks
  const open = await B.page.evaluate(() => document.querySelector('.slot-modal')?.childElementCount || 0); R.add(C.F('the map lies open', 0, open, 0, 'cards over it'), '');
  for (const [who, p, heights] of places) for (const km of heights) for (const [dx, dy] of [[1.3, .4], [-.5, 1.2]]) {
    await B.go({ ...p, km, tilt: 0, hour: 12, overlay: null }); const N = 300, g = await pan(B, dx, dy, N), { blink, leap, shown } = judge(g, N), where = `${who}, ${km} km, ${dx},${dy} px a picture`; let steps = Object.values(g.at).reduce((m, l) => Math.max(m, Math.hypot(l[l.length - 1][1] - l[0][1], l[l.length - 1][2] - l[0][2])), 0);
    if (process.env.TELL) console.log('tell names', where, 'shown', shown, 'moved', Math.round(steps), 'blink', JSON.stringify(blink), 'leap', JSON.stringify(leap.slice(0, 5)), 'sides', JSON.stringify(sides(g)));
    R.add(C.F('names were there while the map moved', 0, shown >= 1 && steps > 150 ? 0 : 1, 0, 'missing', `${shown} names, the map moved ${Math.round(steps)} px`), where); const by = {}; for (const b of blink) (by[b[0]] ||= []).push(b); const worst = Object.entries(by).sort((a, b) => b[1].length - a[1].length)[0];
    R.add(C.F('a name does not blink while the map moves slowly', 3, worst ? worst[1].length : 0, 1, 'times', worst ? `${worst[0]} at picture ${worst[1].map(b => `${b[1]} (${b[2] > 0 ? `out for ${b[2]}` : `on for ${-b[2]}`})`).join(', ')} of ${N}; ${blink.length} in all` : `${shown} names`), where);
    R.add(C.F('a name goes along with the map', 3, leap.length, 0, 'leaps', leap.length ? `${leap[0][0]} leaps ${leap[0][2].toFixed(0)} px at picture ${leap[0][1]}` : `${shown} names`), where);
  }
};
module.exports = { judge, pan, jobs: [
  { name: 'names while panning tot', rec: 'tot', query: { shot: null, bare: null }, run: slowly([['Brashiog', { site: 2, frame: 370 }, [900, 200, 45]], ['Lenorel', { site: 9, frame: 370 }, [90]]]) },
  { name: 'names while panning denokene', rec: 'denokene', query: { shot: null, bare: null }, run: slowly([['site 1', { site: 1, frame: 440 }, [900, 250]]]) },
  { name: 'names while panning khumavel', rec: 'khumavel', query: { shot: null, bare: null }, run: slowly([['site 124', { site: 124, frame: 480 }, [700, 150]]]) },
] };
