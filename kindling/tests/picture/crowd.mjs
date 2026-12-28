// The people of real towns, watched by several visitors who come by different ways. No browser. The picture exam runs it;
// by itself: node tests/picture/crowd.mjs [recording:frame ...] [--towns 2,7]. "ok" or "FAIL" for every check; exit code 1 if something fails.
//   whichever way one comes, in a picture    a still picture shows everybody at the same spot, whatever was looked at before
//   whichever way one comes, on the move     whoever has been away finds everybody where those who stayed see them
//   nobody follows the camera                a look 150 m aside and back takes nobody away and puts nobody elsewhere (while looking aside, those out of the picture are not listed)
//   nobody jumps                             no faster than a run, unless unseen
import { yards } from '../picture_yards.mjs';
const args = process.argv.slice(2), only = args.includes('--towns') ? args.splice(args.indexOf('--towns'), 2)[1].split(',').map(Number) : args.length ? null : [0, 2, 9, 7, 78, 96]; if (!args.length) args.push('tot:370', 'inv7');
const got = { still: [], live: [], aside: [], jump: [] }, n = { towns: 0, people: 0 }, map = v => new Map(v.items('person').map(t => [t.id, t]));
/** How many of a are not within `far` metres in b, and the farthest. Those on their way in or out of a door do not count. */
const apart = (a, b, far, sure = 0) => { let away = 0, gone = 0, most = 0; const who = []; for (const [id, t] of a) { if (t.alpha < sure) continue; const o = b.get(id); if (!o) { gone++; continue; } const d = Math.hypot(t.x - o.x, t.z - o.z); most = Math.max(most, d); if (d > far) { away++; who.push(`${id} ${t.what} ${d.toFixed(0)} m`); } } return { away, gone, most, all: a.size, text: `${away} of ${a.size} elsewhere, by up to ${most.toFixed(1)} m, ${gone} not there (${who.slice(0, 9).join(', ')})` }; };
for await (const { place, show } of yards(args, { only })) {
  n.towns++;
  { // ---- pictures
    const pose = async (v, ways) => { for (const [north, km] of ways) { v.look(north, km); for (let i = 0; i < 25; i++) await v.step(.016); await v.settle(); for (let i = 0; i < 25; i++) await v.step(.016); } v.view.time = 100; await v.step(0); return map(v); };
    const v = await show(1, true), first = await pose(v, [[0, .12]]); n.people += first.size;
    for (const [name, ways] of [['again', [[0, 9], [0, .12]]], ['by way of 120 m north', [[0, 9], [120, .12], [0, .12]]], ['by way of 120 m south', [[0, 9], [-120, .12], [0, .12]]], ['by way of the evening', [['hour', 20], ['hour', 11]]]]) {
      if (ways[0][0] === 'hour') { for (const [, h] of ways) { v.view.hour = h; await pose(v, [[0, .12]]); } } const p = ways[0][0] === 'hour' ? map(v) : await pose(v, ways), d = apart(first, p, .3); if (d.away + d.gone || p.size !== first.size) got.still.push([d.away + d.gone + Math.abs(p.size - first.size), `${place}, ${name}: ${d.text}`]);
    } v.close();
    const w = await show(1, true, { north: 120 }), p = await pose(w, [[120, .12], [0, .12]]), d = apart(first, p, .3); if (d.away + d.gone) got.still.push([d.away + d.gone, `${place}, a visitor who came from the north: ${d.text}`]); w.close();
  }
  // ---- three who watch the same minutes: one stays, one goes far off and comes back, one looks aside
  const all = []; for (const north of [0, 0, 0]) all.push(await show(1, false, { north })); const [stays, goes, looks] = all, go = async s => { for (let i = 0; i < s * 20; i++) { for (const v of all) { v.view.time = clock; await v.step(.05); } clock += .05; watch(); } };
  let clock = 1000, last = null, worst = [0, '']; const watch = () => { const now = map(stays); if (last) for (const [id, t] of now) { const o = last.get(id); if (o && t.alpha > .3 && o.alpha > .3) { const d = Math.hypot(t.x - o.x, t.z - o.z) / .05; if (d > worst[0]) worst = [d, `${place}: ${id} (${o.what}, then ${t.what}) goes ${d.toFixed(1)} m/s`]; } } last = now; };
  await go(20); goes.look(0, 9); await go(20); looks.look(150); goes.look(120); await go(15); goes.look(0); await go(15);
  { const a = map(stays), d = apart(a, map(goes), 3, .99); if (d.away + d.gone) got.live.push([(d.away + d.gone) / d.all, `${place}: ${d.text}`]); const e = apart(a, map(looks), 1, .99); if (e.away) got.aside.push([e.away / e.all, `${place}, while looking aside: ${e.text}`]); }
  looks.look(0); await go(20); { const e = apart(map(stays), map(looks), 1, .99); if (e.away + e.gone) got.aside.push([(e.away + e.gone) / e.all, `${place}, after looking aside: ${e.text}`]); const d = apart(map(stays), map(goes), 3, .99); if (d.away + d.gone) got.live.push([(d.away + d.gone) / d.all, `${place}, 20 s later: ${d.text}`]); }
  if (worst[0] > 4) got.jump.push(worst); for (const v of all) v.close();
}
let bad = 0; const say = (check, L, limit, unit, value) => { L.sort((a, b) => b[0] - a[0]); const v = value(L), fail = v > limit; bad += fail; console.log(`${fail ? 'FAIL' : 'ok  '} ${check}: ${+v.toFixed(3)} ${unit}, at most ${limit}${L.length ? '; ' + L.slice(0, 5).map(e => e[1]).join('; ') : ''}`); }, sum = L => L.reduce((s, e) => s + e[0], 0), top = L => L[0]?.[0] || 0;
say('whichever way one comes, in a picture', got.still, 0, 'people', sum); say('whichever way one comes, on the move', got.live, .1, 'of the people of a town', top); say('nobody follows the camera', got.aside, .1, 'of the people of a town', top); say('nobody jumps', got.jump, 4, 'm/s', top);
console.log(`looked at ${JSON.stringify(n)}`); process.exit(bad ? 1 : 0);
