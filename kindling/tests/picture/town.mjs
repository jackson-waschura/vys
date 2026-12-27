// How a town reads from above, measured on its plan in Node: node tests/picture/town.mjs [recording: runs/tot] [most towns]
//   short     a path must run into the worn earth of its yard, not stop in the grass before it
//   round     nobody walks far round: from a yard to the hearth, and between the ends of what is seen of a path
//   stub      a street ends at a house, not in the open
//   bare      in every yard something stands, whether its machine is drawn or not
//   bank      where a river runs by, machines have their yards at it, whichever way it runs
//   aside     what hides the point looked at, or stands about the eye, steps aside (viewer/js/aside.js); what one looks at does not
// Prints a line for each check, `FAIL` first where it failed; exit code 1 if one did. A line of JSON with --json.
import fs from 'node:fs'; import zlib from 'node:zlib'; import { registerHooks } from 'node:module';
const vendor = new URL('../../viewer/vendor/three.module.js', import.meta.url).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
const { Grid } = await import('../../viewer/js/grid.js'), { Land, seats, Roads } = await import('../../viewer/js/land/index.js'), T = await import('../../viewer/js/town.js');
const args = process.argv.slice(2).filter(a => a !== '--json'), dir = args[0] || new URL('../../runs/tot', import.meta.url).pathname, most = +(args[1] || 27); if (!fs.existsSync(dir + '/manifest.json')) { console.log('no recording here: ' + dir); process.exit(0); }
const { hides, tallOnes, Aside } = await import('../../viewer/js/aside.js'), m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), C = G.C; let raw = fs.readFileSync(dir + '/' + m.land.at(-1).path); try { raw = zlib.gunzipSync(raw); } catch { /* plain */ }
const a = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
if (raw.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
const land = new Land(G, { key: 'x', height, z, river: new Uint8Array(a, 3 * C, C), down }), sites = JSON.parse(fs.readFileSync(dir + '/sites.json')), S = seats(sites), roads = new Roads(land), dist = Math.hypot;
const checks = {}, add = (name, value, limit, where) => { const c = checks[name] ||= { looked: 0, failed: 0, worst: -1e9, limit }; c.looked++; if (!(value <= limit)) c.failed++; if (value > c.worst) { c.worst = +value.toFixed(2); c.where = where; } };
/** How far out in a painted yard a spot is, as PAINT_FRAG has it: opaque up to about .72, gone at 1. */
const inYard = (t, x, z) => { const c = Math.cos(t[3]), s = Math.sin(t[3]), p = c * (x - t[1]) - s * (z - t[2]), q = s * (x - t[1]) + c * (z - t[2]); return ((2 * p / t[4]) ** 4 + (2 * q / t[5]) ** 4) ** .25; };
const long = p => p.slice(1).reduce((s, q, i) => s + dist(q[0] - p[i][0], q[1] - p[i][1]), 0);
let towns = 0, paths = 0; const river = []; const ratios = [];
for (const [uid, n] of [...S].slice(0, most)) {
  const g = roadsBy(n), p = T.plan(land, n, uid, g); if (!p) continue; towns++; const name = `${sites[uid].name} (${uid})`, yards = p.paint.filter(t => (t[0] === 'yard' || t[0] === 1) && t[6] >= 2 && t[6] < 6);
  const lines = p.streets.filter(s => s.cat === 0).flatMap(s => s.pts.slice(1).map((q, i) => [s.pts[i], q, q[3], s.width / 2]));
  const on = (q, homes) => dist(q[0], q[1]) < 15 || lines.some(([a, b, o, w]) => { if (o >= homes) return false; const x = b[0] - a[0], z = b[1] - a[1], t = Math.max(0, Math.min(1, ((q[0] - a[0]) * x + (q[1] - a[1]) * z) / (x * x + z * z || 1))); return dist(a[0] + x * t - q[0], a[1] + z * t - q[1]) < w + .3; });
  for (const s of p.streets) if (s.cat >= 2) {
    paths++; const e = s.pts.at(-1), i = s.pts[0][3], where = `${name}, cat ${s.cat} no ${i} at ${e.slice(0, 2).map(Math.round)}`;
    if (s.cat < 6) { const y = yards.find(t => t[6] === s.cat && t[7] === i); add('short: from the middle of the yard to where the path ends', inYard(y, e[0], e[1]), .74, where); }
    else { const y = p.paint.find(t => (t[0] === 'pit' || t[0] === 3) && t[7] === 0); add('short: path to the pit', dist(2 * (e[0] - y[1]) / y[4], 2 * (e[1] - y[2]) / y[4]), .97, where); }
    for (const homes of [12, 30, 90]) { let k = s.pts.length - 1; while (k > 0 && !on(s.pts[k], homes)) k--; const seen = s.pts.slice(k), l = long(seen), straight = dist(seen[0][0] - e[0], seen[0][1] - e[1]); if (l > 45) { add('round: what is seen of a path against the straight line', l / straight, 1.75, where + ` with ${homes} homes, ${Math.round(l)} m`); ratios.push(l / straight); } }
  }
  // from every yard on foot to the hearth, by whatever streets and paths there will be
  if (p.shore) add('bare: a path to the water with nothing at its end', p.items.some(i => i[6] === 0 && i[7] <= 9 && dist(i[1] - p.shore.x, i[2] - p.shore.z) < 9) ? 0 : 1, 0, name);
  if (land.seat(n).reach >= 0) river.push([p.works[2].filter(w => w.level !== undefined).length, name]);
  p.works.slice(2, 6).forEach((l, c) => l.forEach((w, i) => { const s = p.streets.find(s => s.cat === c + 2 && s.pts[0][3] === i); add('round: a yard has its path', s ? 0 : 1, 0, `${name} cat ${c + 2} no ${i}`); if (!s) return; const W = p.walk, r = T.route(p, [w.gate[0], w.gate[1]], [0, 0]), l = long(r), d = dist(w.gate[0], w.gate[1]); add('round: from a yard to the hearth against the straight line', (l - 25) / d, 1.7, `${name} cat ${c + 2} no ${i}, ${Math.round(l)} m for ${Math.round(d)}`); void W; }));
  const solid = p.items.filter(i => i[6] < 2 && T.FOOT[i[0]] && !['bush', 'boat', 'stall', 'well'].includes(i[0]));
  for (const homes of [8, 14, 25, 60, 120]) for (const s of p.streets) if (s.cat === 0 && s.kind === 'lane') {
    let e = 0; while (e + 1 < s.pts.length && s.pts[e + 1][3] < homes - .5) e++; if (!e) continue; const q = s.pts[e]; if (lines.some(([a, b, o]) => o < homes && (dist(a[0] - q[0], a[1] - q[1]) < 1 || dist(b[0] - q[0], b[1] - q[1]) < 1) && !(s.pts[e] === b))) continue;
    let near = 1e9; for (const h of solid) if (h[6] === 0 ? h[7] < homes : h[7] * 12 + 6 < homes) near = Math.min(near, dist(h[1] - q[0], h[2] - q[1])); if (near < 1e8) add('stub: metres from the end of a street to a house', near, 17, `${name} with ${homes} homes at ${q.slice(0, 2).map(Math.round)}`);
  }
  for (const t of yards) { let full = 0, empty = 0; for (const i of p.items) if (i[6] === t[6] && i[7] === t[7] && inYard(t, i[1], i[2]) < 1.05) full++; for (const i of p.idle || []) if (i[6] === t[6] && i[7] === t[7]) empty++; add('bare: things missing in a yard, machine or not', 1 - full - (empty >= 2), 0, `${name} cat ${t[6]} no ${t[7]}`); add('bare: things missing in a yard without its machine', 2 - empty - full, 0, `${name} cat ${t[6]} no ${t[7]}`); }
}
function roadsBy(n) { const g = T.roadsBy(roads, n); for (;;) { const r = g.next(); if (r.done) return r.value; } }
ratios.sort((a, b) => a - b);
add('bank: towns by a river without room for three mills, of a hundred', 100 * river.filter(r => r[0] < 3).length / (river.length || 1), 15, river.filter(r => r[0] < 3).map(r => r[1]).join(', '));
{ // a hall 20 m long and 11 m high, turned a little; the eye behind it, over it, in it, beside it; and what steps aside goes all the way
  const [b] = tallOnes([['hall', 0, 0, .3, .8, 1, 0, 3, .5, 10]], 10, () => 11), ask = (name, eye, to, want) => add('aside: ' + name, hides(b, eye, to) === want ? 0 : 1, 0, `${eye} to ${to}`);
  ask('a hall between the eye and the spot', [0, 6, 40], [0, 0, -25], true); ask('the eye over the hall and beyond', [0, 40, 25], [0, 0, -25], false); ask('the eye in the hall', [2, 4, 2], [40, 0, 0], true); ask('a hall beside the line', [30, 5, 40], [30, 0, -30], false); ask('the hall is what one looks at', [0, 5, 40], [0, 0, 0], false);
  const A = new Aside(), V = (x, y, z) => ({ x, y, z }), s = { uid: 7, slot: 2, near: 0, dir: V(0, 1, 0), X: V(1, 0, 0), Z: V(0, 0, 1), counts: [9], held: [9], plan: { tall: [b], works: [] } }, M = 1 / 300000, go = (x, dt) => A.update(new Map([[7, s]]), () => V(-x * M, -6 * M, -40 * M), V(0, -6 * M, -65 * M), 70, dt, null, false), left = () => A.left(2, b.cat, b.index);
  for (let i = 0; i < 3; i++) go(0, .03); add('aside: comes by and by', left() > .3 && left() < 1 ? 0 : 1, 0, 'after a tenth of a second: ' + left()); for (let i = 0; i < 40; i++) go(0, .03); add('aside: is gone altogether', left(), 0, 'after a second'); for (let i = 0; i < 60; i++) go(60, .03); add('aside: is back altogether', 1 - left(), 0, 'after the eye went on');
}
if (process.argv.includes('--json')) console.log(JSON.stringify({ recording: dir.split('/').at(-1), towns, paths, middle: +(ratios[ratios.length >> 1] || 0).toFixed(2), checks }));
else for (const k in checks) { const c = checks[k]; console.log(`${c.failed ? 'FAIL' : 'good'} ${k}: ${c.failed} of ${c.looked}, worst ${c.worst}, limit ${c.limit}${c.failed ? ', ' + c.where : ''}`); }
process.exit(Object.values(checks).some(c => c.failed) ? 1 : 0);
