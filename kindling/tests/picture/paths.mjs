// Paths of a town, by how many houses stand: node tests/picture/paths.mjs [recording: runs/tot] [most towns] [--json]
//   loose     however few or many live there, each path that is seen hangs together with the square: over itself and over the
//             streets that are seen at that count, never over a road or lane that is not there yet
//   spike     no path turns back on itself at a point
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
let towns = 0, paths = 0; const HOMES = [1, 1.5, 2, 3, 4, 5, 7, 12, 30, 90], SQUARE = 14;
/** Metres between two stretches of a line: they are straight, so it is at an end of one of them, or they cross. */
const off = (p, a, b) => { const x = b[0] - a[0], z = b[1] - a[1], t = Math.max(0, Math.min(1, ((p[0] - a[0]) * x + (p[1] - a[1]) * z) / (x * x + z * z || 1))); return dist(a[0] + x * t - p[0], a[1] + z * t - p[1]); };
const side = (a, b, p) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]), cross = (a, b, c, d) => side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;
const gap = (s, t) => cross(s.a, s.b, t.a, t.b) ? 0 : Math.min(off(s.a, t.a, t.b), off(s.b, t.a, t.b), off(t.a, s.a, s.b), off(t.b, s.a, s.b));
/** The spot d metres along a line from its point i, forwards or back. */
const step = (l, i, d, by) => { let k = i; while (l[k + by]) { const a = l[k], b = l[k + by], m = dist(b[0] - a[0], b[1] - a[1]); if (m >= d) return [a[0] + (b[0] - a[0]) * d / m, a[1] + (b[1] - a[1]) * d / m]; d -= m; k += by; } return null; };
for (const [uid, n] of [...S].slice(0, most)) {
  const g = T.roadsBy(roads, n); let r; do r = g.next(); while (!r.done); const p = T.plan(land, n, uid, r.value); if (!p) continue; towns++; const name = `${sites[uid].name} (${uid})`;
  const all = p.streets.flatMap(s => s.pts.slice(1).map((b, i) => ({ s, a: s.pts[i], b, on: b[3] }))), trails = p.streets.filter(s => s.cat >= 2); paths += trails.length;
  for (const homes of HOMES) {
    const streets = all.filter(e => e.s.cat === 0 && homes - e.on >= .5), got = new Set(), todo = [], take = e => { if (!got.has(e)) { got.add(e); todo.push(e); } }; for (const e of streets) if (off([0, 0], e.a, e.b) < SQUARE) take(e);
    while (todo.length) { const e = todo.pop(); for (const f of streets) if (!got.has(f) && gap(e, f) < 1) take(f); }
    // each path alone, as if its yard were the only one: another yard's path may not be there either
    for (const s of trails) { const own = all.filter(e => e.s === s); let near = 1e9; for (const e of own) { near = Math.min(near, off([0, 0], e.a, e.b) - SQUARE); for (const f of got) if (near > 1) near = Math.min(near, gap(e, f)); } add('loose: metres of grass between a path and what leads to the square', Math.max(0, near), 1, `${name}, cat ${s.cat} no ${s.pts[0][3]} with ${homes} homes, begins at ${s.pts[0].slice(0, 2).map(Math.round)}`); }
  }
  for (const s of trails) for (let i = 1; i < s.pts.length - 1; i++) { const q = s.pts[i], a = step(s.pts, i, 5, -1), b = step(s.pts, i, 5, 1); if (!a || !b || dist(q[0], q[1]) < SQUARE) continue; const t = Math.abs(Math.atan2(side(a, q, b), (q[0] - a[0]) * (b[0] - q[0]) + (q[1] - a[1]) * (b[1] - q[1]))) * 180 / Math.PI; add('spike: degrees a path turns within ten metres', t, 100, `${name}, cat ${s.cat} no ${s.pts[0][3]} at ${q.slice(0, 2).map(Math.round)}`); }
}
if (process.argv.includes('--json')) console.log(JSON.stringify({ recording: dir.split('/').at(-1), towns, paths, checks }));
else for (const k in checks) { const c = checks[k]; console.log(`${c.failed ? 'FAIL' : 'good'} ${k}: ${c.failed} of ${c.looked}, worst ${c.worst}, limit ${c.limit}${c.failed ? ', ' + c.where : ''}`); }
process.exit(Object.values(checks).some(c => c.failed) ? 1 : 0);
