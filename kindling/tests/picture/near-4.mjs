// The yard of the nearest town and its people, when the land changes, when the ground is not drawn yet, and in tall windows. No browser. The picture exam runs it; by itself:
// node tests/picture/near-4.mjs [recording:frame] [--towns 59]. One line for every check, "ok" or "FAIL"; exit code 1 if something fails.
//   a change of the land far off moves nobody      no machine is set up again, and everybody walks on from where they are
//   a change of the land near by moves nobody far  who stands on ground that is still dry and free stays there, and walks on
//   docks wait for the river                       nothing of the yard is drawn while the ground round the town is still a coarse stand-in; then it comes gently, and stays while finer ground is on its way
//   nothing is cut off while it can be seen        machines are gone, by their fading, before the yard is cleared: in windows of every height
import { yards, THREE, M, faceCoords } from '../picture_yards.mjs';
const args = process.argv.slice(2), only = args.includes('--towns') ? args.splice(args.indexOf('--towns'), 2)[1].split(',').map(Number) : [59]; if (!args.length) args.push('tot:370');
const bad = { far: [], near: [], wait: [], cut: [] }, n = { towns: 0, machines: 0, people: 0, pictures: 0 }, seen = {};
for await (const { place, source, G, w, show } of yards(args, { only })) {
  const L = await show(1, false), { ctx, step, view } = L, W = () => ctx.workshop; for (let i = 0; i < 200; i++) await step(.03); n.towns++; const first = source.record, C = G.C;
  /** Raise the land round a direction, and watch the people until the new land has been here for a while. Places are told on the planet, not in the frame of the yard. */
  const edit = async (dir, wide, high) => {
    const z = Float32Array.from(first.z); let k = 0; for (let c = 0; c < C; c++) { const a = Math.acos(Math.max(-1, Math.min(1, G.xyz[c * 3] * dir[0] + G.xyz[c * 3 + 1] * dir[1] + G.xyz[c * 3 + 2] * dir[2]))) * 300; if (a < wide) { z[c] += high * (1 - a / wide); k++; } }
    const at = () => { const o = new Map(), v = new THREE.Vector3(); for (const p of L.items('person')) if (p.alpha > .5 && p.what !== 'at a machine') { W().site.at(p.x, p.z, A); o.set(p.id, [...A]); } return o; }, A = [0, 0, 0];
    const seat = W().site.seat.dir, was = new Map(W().machines.map(m => [m.name, m])), before = source.now; let last = at(), jumps = 0, most = 0, least = last.size, after = 0, vanished = 0; source.set({ ...first, z, height: Int16Array.from(z), key: `edit ${dir} ${high}` }); n.people += last.size; n.machines += was.size;
    for (let i = 0; i < 6000 && after < 160; i++) { await step(.03); n.pictures++; if (source.now !== before && !W()?.busy) after++; const now = W() ? at() : new Map(); least = Math.min(least, now.size); for (const [id, a] of last) { const b = now.get(id); if (!b) { vanished++; continue; } const e = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / M; most = Math.max(most, e); if (e > .6) jumps++; } last = now; }
    return { k, moved: W() ? Math.hypot(...seat.map((v, i) => v - W().site.seat.dir[i])) / M : 1e9, jumps, most, vanished, built: W() ? W().machines.filter(m => was.get(m.name) !== m).length : was.size, came: source.now !== before, had: was.size };
  };
  const o = await edit(w.dir.map(v => -v), 30, 400); if (!o.came || o.jumps || o.vanished > 6 || o.built) bad.far.push(`${place}: ${o.came ? '' : 'the new land never came, '}${o.jumps} jumps, the farthest ${o.most.toFixed(1)} m, ${o.vanished} times somebody vanished, ${o.built} of ${o.had} machines set up again`);
  // near by: a hill some 12 km to the west, whose foot reaches the town: in most towns the seat moves by some metres
  const side = new THREE.Vector3(...w.dir), east = new THREE.Vector3(-w.dir[1], w.dir[0], 0).normalize(); side.addScaledVector(east, -12 / 300).normalize(); const q = await edit(side.toArray(), 13, 60);
  if (!q.came || q.moved < 100 && (q.jumps > 2 || q.vanished > 10))          /* in a few towns the hill turns the river and the whole town goes with it */  bad.near.push(`${place}: ${q.jumps} jumps, the farthest ${q.most.toFixed(1)} m, ${q.vanished} times somebody vanished, ${q.built} of ${q.had} machines set up again`); seen.near = `${q.k} cells raised, seat moved ${q.moved.toFixed(0)} m, ${q.built} of ${q.had} machines anew`;
  L.close(); source.set(first); await new Promise(ok => { const f = () => source.settled && source.record === first ? ok() : setTimeout(f, 20); f(); });

  // the ground drawn: one square that still lacks its finer quarters, then the fine one
  const f = faceCoords(...w.dir), sq = level => { const s = 2 ** level; return { face: f.f, level, i: Math.floor((f.a + 1) / 2 * s), j: Math.floor((f.b + 1) / 2 * s), born: 1 }; }, here = sq(4), part = (Math.floor((f.a + 1) / 2 * 32) & 1) + 2 * (Math.floor((f.b + 1) / 2 * 32) & 1); const squares = { list: [here], quad: [part], count: 1, tick: 1, missing: 1 };
  const Q = await show(1, false, { globe: { up: () => w.up, version: 1, squares } }); let most = 0, big = 0, last = 0; const alpha = () => Math.max(0, ...Q.items('machine').map(m => m.alpha), ...Q.items('person').map(m => m.alpha));
  const turn = async k => { for (let i = 0; i < k; i++) { squares.tick++; await Q.step(.03); const a = alpha(); big = Math.max(big, a - last); last = a; most = Math.max(most, a); } };
  await turn(150); if (most > .02) bad.wait.push(`${place}: up to ${most.toFixed(2)} of it over ground that is not there yet`); squares.list[0] = sq(12); squares.quad[0] = -1; squares.missing = 0; big = 0; await turn(200); if (last < .9) bad.wait.push(`${place}: ${last.toFixed(2)} when the ground is there`); if (big > .3) bad.wait.push(`${place}: comes in with a jump of ${big.toFixed(2)}`);
  squares.missing = 1; squares.list[0] = here; squares.quad[0] = part; most = 1; for (let i = 0; i < 60; i++) { await turn(1); most = Math.min(most, last); } if (most < .9) bad.wait.push(`${place}: goes again (${most.toFixed(2)}) while finer ground is on its way`);
  Q.close();

  for (const h of [600, 915, 1200, 1440, 2160]) {
    const T = await show(1, false); T.view.h = h; T.view.w = h * .6; const strength = () => { const l = T.items('machine'); return l.length ? Math.max(...l.map(m => m.alpha)) : 0; }; let km = 1.2, last = 0, cut = 0, saw = 0;
    for (; km < 9; km *= 1.02) { T.look(0, km); await T.step(.03); await T.step(.03); const s = strength(); saw = Math.max(saw, s); if (last - s > .12) cut = Math.max(cut, last - s); last = s; } if (cut) bad.cut.push(`${place}, ${h} px high: ${cut.toFixed(2)} of their strength in one picture`); if (h > 900 && saw < .5) bad.cut.push(`${place}, ${h} px high: no machines at all`);
    // and coming in: the yard is being set up before there is anything to be seen of it
    T.look(0, 9); await T.step(.03); const px = km => h / (2 * Math.tan(20 * Math.PI / 180) * km * 1000) * 5; let from = 0; for (km = 9; km > 1 && !from; km /= 1.02) { T.look(0, km); for (let i = 0; i < 14; i++) await T.step(.01); if (T.ctx.workshop) from = km; } if (px(from) > 2.7) bad.cut.push(`${place}, ${h} px high: set up only when 5 m are ${px(from).toFixed(1)} px`);
    T.close();
  }
}
let fail = 0; for (const [name, l] of [['a change of the land far off moves nobody', bad.far], ['a change of the land near by moves nobody far', bad.near], ['docks wait for the river', bad.wait], ['nothing is cut off while it can be seen', bad.cut]]) { if (l.length) fail = 1; console.log(`${l.length ? 'FAIL' : 'ok  '} ${name}${l.length ? `: ${l.length} times; ${l.slice(0, 6).join('; ')}` : ''}`); }
console.log(`looked at ${JSON.stringify({ ...n, ...seen })}`); if (!n.machines || !n.people) fail = 1; process.exit(fail);
