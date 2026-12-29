// Streets of a town, by how many houses stand: node tests/picture/streets.mjs [recording: runs/tot] [most towns] [--json]
//   end       a street that is seen goes to a door, or on as another street: never on into the grass
//   door      from every house a path leads to a street that is there, or to the square
//   cut       what is seen of a street at a whole number of houses is seen fully: a tenth of a piece looked like a sawn off end
//   pair      no two streets run side by side with a strip of grass between them
//   steep     an ore wagon gets to the pit, whose winding gear stands on level ground
// Prints a line for each check, `FAIL` first where it failed; exit code 1 if one did.
import fs from 'node:fs'; import zlib from 'node:zlib'; import { registerHooks } from 'node:module';
const vendor = new URL('../../viewer/vendor/three.module.js', import.meta.url).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
const { Grid } = await import('../../viewer/js/grid.js'), { Land, seats, Roads } = await import('../../viewer/js/land/index.js'), T = await import('../../viewer/js/town.js');
const args = process.argv.slice(2).filter(a => a !== '--json'), dir = args[0] || new URL('../../runs/tot', import.meta.url).pathname, most = +(args[1] || 1e9); if (!fs.existsSync(dir + '/manifest.json')) { console.log('no recording here: ' + dir); process.exit(0); }
const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), C = G.C; let raw = fs.readFileSync(dir + '/' + m.land.at(-1).path); try { raw = zlib.gunzipSync(raw); } catch { /* plain */ }
const a = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
if (raw.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
const land = new Land(G, { key: 'x', height, z, river: new Uint8Array(a, 3 * C, C), down }), sites = JSON.parse(fs.readFileSync(dir + '/sites.json')), S = seats(sites), roads = new Roads(land), dist = Math.hypot;
const checks = {}, add = (name, value, limit, where) => { const c = checks[name] ||= { looked: 0, failed: 0, worst: -1e9, limit }; c.looked++; if (!(value <= limit)) c.failed++; if (value > c.worst) { c.worst = +value.toFixed(2); c.where = where; } };
let towns = 0, streets = 0; const M = 2;
const off = (p, a, b) => { const x = b[0] - a[0], z = b[1] - a[1], t = Math.max(0, Math.min(1, ((p[0] - a[0]) * x + (p[1] - a[1]) * z) / (x * x + z * z || 1))); return dist(a[0] + x * t - p[0], a[1] + z * t - p[1]); }, near = (p, l) => l.reduce((m, [a, b]) => Math.min(m, off(p, a, b)), 1e9);
for (const [uid, n] of [...S].slice(0, most)) {
  const g = T.roadsBy(roads, n); let r; do r = g.next(); while (!r.done); const p = T.plan(land, n, uid, r.value); if (!p) continue; towns++; const name = `${sites[uid].name} (${uid})`, ways = p.streets.filter(s => s.cat === 0 && s.kind !== 'path'), steps = p.streets.filter(s => s.door); streets += ways.length;
  const landing = p.streets.find(s => s.cat === 0 && s.kind === 'path' && !s.door);
  for (const s of [...ways, ...steps]) for (const q of s.pts) if (q[3] < 1e8) add('cut: a stretch that begins between two houses', Math.abs(q[3] - Math.round(q[3])), 0, name);
  for (const homes of [3, 8, 14, 25, 60, 120]) {
    const N = Math.min(homes, p.homes), barns = Math.round(N / 12), there = s => (s.cat ? barns : N) > s.pts.at(-1)[3], seen = ways.map(s => ({ s, l: s.pts.slice(1).map((b, i) => [s.pts[i], b]).filter(e => e[1][3] < N) })).filter(w => w.l.length), out = steps.filter(there), all = seen.flatMap(w => w.l), where = q => `${name} with ${N} homes at ${q.slice(0, 2).map(Math.round)}`;
    for (const { s, l } of seen) {
      const q = l.at(-1)[1]; if (dist(q[0], q[1]) < 15) continue; const goes = near(q, seen.filter(w => w.s !== s).flatMap(w => w.l)) < 1, d = goes ? 0 : out.reduce((m, o) => Math.min(m, dist(o.pts[0][0] - q[0], o.pts[0][1] - q[1])), 99); add('end: metres from where a street ends to the path to a door', d, 1.5, where(q));
      const rest = seen.filter(w => w.s !== s).flatMap(w => w.l); let run = 0, most = 0, at = q; for (const [a, b] of l) { const m = dist(a[0] - b[0], a[1] - b[1]), k = Math.ceil(m / 3); for (let i = 1; i <= k; i++) { const c = [a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k], e = dist(c[0], c[1]) < 16 ? 0 : near(c, rest); run = e > 4 && e < 9.5 ? run + m / k : 0; if (run > most) { most = run; at = c; } } } add('pair: metres a street runs beside another with grass between', most, 32, where(at));
    }
    for (const [x, z, , cat, index] of p.doors) { if (index >= (cat ? barns : N)) continue; const o = out.find(o => o.cat === cat && o.pts[0][3] === index && dist(o.pts.at(-1)[0] - x, o.pts.at(-1)[1] - z) < 3), q = o?.pts[0]; add('door: metres of grass between the path from a door and a street', !o ? 99 : dist(q[0], q[1]) < 14 ? 0 : near(q, all), 1.5, where([x, z]) + `, ${cat ? 'store' : 'house'} ${index}`); }
  }
  for (const s of p.streets) if (s.cat === 7) for (let i = 1; i < s.pts.length; i++) { const a = s.pts[i - 1], b = s.pts[i], d = dist(a[0] - b[0], a[1] - b[1]); if (d > 3) add('steep: the way to the pit, as drawn', M * Math.abs(a[2] - b[2]) / d, .62, `${name} at ${b.slice(0, 2).map(Math.round)}`); }
  for (const i of p.items) if (i[0] === 'headframe') { const F = T.FOOT.headframe, c = Math.cos(i[3]), z = Math.sin(i[3]), h = [[0, 1], [2, 1], [2, 3], [0, 3]].map(([a, b]) => land.height(...T.at(p, i[1] + (c * F[a] + z * F[b]) * i[4], i[2] + (c * F[b] - z * F[a]) * i[4]))); add('steep: metres the ground differs under the winding gear', Math.max(...h) - Math.min(...h), 2, name); }
}
if (process.argv.includes('--json')) console.log(JSON.stringify({ recording: dir.split('/').at(-1), towns, streets, checks }));
else for (const k in checks) { const c = checks[k]; console.log(`${c.failed ? 'FAIL' : 'good'} ${k}: ${c.failed} of ${c.looked}, worst ${c.worst}, limit ${c.limit}${c.failed ? ', ' + c.where : ''}`); }
process.exit(Object.values(checks).some(c => c.failed) ? 1 : 0);
