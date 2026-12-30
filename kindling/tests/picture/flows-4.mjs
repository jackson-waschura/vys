// What ways.js makes of the land's lines, on a small made-up way. No browser, no recording. By itself: node tests/picture/flows-4.mjs
//   a piece of road knows which way the road goes on     also when the land puts two points in one spot where two pieces meet
//   what goes on a road stays when the land is made anew and the road is the same line; a road that did change comes in gently
//   where one lands from a boat the road ends at the boards
// One line for every check, "ok" or "FAIL"; exit code 1 if something fails.
import path from 'node:path'; import { fileURLToPath, pathToFileURL } from 'node:url';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), js = path.resolve(process.env.VIEWER || path.join(root, 'viewer/js')), { Ways } = await import(pathToFileURL(path.join(js, 'ways.js'))), { M } = await import(pathToFileURL(path.join(js, 'grid.js')));
let bad = 0; const say = (ok, what) => { if (!ok) bad++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); };
/** A straight road to the east of 200 m in two pieces that meet at 100 m, with a second point `hair` metres behind the joint. */
const road = (hair, { north = 0, crossings = [] } = {}) => {
  const s = [0, 25, 50, 75, 100, 100 + hair, 125, 150, 175, 200], n = s.length, dir = new Float64Array(n * 3); s.forEach((m, i) => { const a = m * M, b = north * M; dir[i * 3] = Math.cos(a) * Math.cos(b); dir[i * 3 + 1] = Math.sin(b); dir[i * 3 + 2] = Math.sin(a) * Math.cos(b); });
  return { from: 0, to: 1, length: 200, n, dir, s: Float64Array.from(s), up: new Float32Array(n), kind: new Uint8Array(n), crossings, pieces: [{ key: 'one', s: 0, len: 100 }, { key: 'two', s: 100, len: 100 }] };
};
const data = { sites: [], S: {}, manifest: {} }, make = () => { const w = new Ways(data, { on: () => () => {}, now: null }); const p = w.pair(1, 2); p.show = p.use = .5; w.list = [p]; return [w, p]; };
for (const hair of [0, 4e-12, .004, 25]) {
  const [w, p] = make(); w.lay(p, road(hair), true); w.sort(); let worst = Infinity; for (const { line: l } of w.pieces.values()) for (const [q, i] of [[l.pre, 0], [l.post, l.n - 1]]) if (q) worst = Math.min(worst, Math.hypot(q[0] - l.p[i * 3], q[1] - l.p[i * 3 + 1], q[2] - l.p[i * 3 + 2]) / M);
  say(worst > .4, `two points ${hair} m apart where two pieces meet: the next point that tells the direction is ${worst.toPrecision(3)} m off (at least .4)`);
}
{
  const [w, p] = make(); w.lay(p, road(3), true); p.alive = .8; w.lay(p, road(3), true); say(p.alive === .8, `a new land, the same road: what goes on it stays (${p.alive} of .8)`);
  p.alive = .8; w.lay(p, road(3, { north: 40 }), true); say(p.alive === 0, `a new land, the road 40 m farther north: what goes on it goes out and comes in on the new one (${p.alive})`);
}
{
  const c = { id: 's1', kind: 'ferry', sea: true, s: 100, length: 25, deck: 0, level: 0, place: [1, 0, 0], to: [1, 0, 0], dir: [0, 0, 1] }, [w, p] = make(); w.lay(p, road(3, { crossings: [c] }), true); w.sort(); const l = w.pieces.get('two')?.line, g = l?.gaps?.[0];
  say(!!g && g[0] <= 0 && g[1] >= 25, `a boat from 100 m to 125 m: no road is painted there (${g ? g.map(x => x.toFixed(1)).join(' to ') + ' m of the second piece' : 'nothing said'})`);
}
process.exit(bad ? 1 : 0);
