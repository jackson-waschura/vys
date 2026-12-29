// Finds the roads of a recording once and writes them down, so that a phone need not seek them for minutes: viewer/js/land/book.js.
//
//   node tools/bake_roads.mjs <recording folder> [--out roads.bin] [--minutes 0]
//
// For every terrain of the history: the roads round every town that stands at that time, and all that trade ever used. The file is packed with gzip; the
// manifest must name it as `roads`. tools/build_artifact.py does both. It takes about a second for each town and road, so minutes for a long history.
// --minutes: write what there is after so long; the viewer seeks the rest itself. A book belongs to the program that wrote it: one that does not fit is not used.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import zlib from 'node:zlib';
import { Data } from '../viewer/js/data.js'; import { Bus } from '../viewer/js/bus.js'; import { Grid } from '../viewer/js/grid.js'; import { Ways } from '../viewer/js/ways.js';
import { Land } from '../viewer/js/land/land.js'; import { seats } from '../viewer/js/land/seats.js'; import { Roads } from '../viewer/js/land/roads.js'; import { landName, writeBook } from '../viewer/js/land/book.js'; import { roadsBy } from '../viewer/js/town.js';

const args = process.argv.slice(2), opt = (n, d) => { const i = args.indexOf('--' + n); return i < 0 ? d : args.splice(i, 2)[1]; }, limit = +opt('minutes', 0) * 60000, to = opt('out'), dir = args[0]; if (!dir) { console.error('usage: node tools/bake_roads.mjs <recording folder> [--out file] [--minutes N]'); process.exit(2); }
const server = http.createServer((q, r) => { const f = path.join(dir, decodeURIComponent(q.url.split('?')[0])); if (!fs.existsSync(f)) { r.writeHead(404).end(); return; } r.end(fs.readFileSync(f)); }); server.keepAliveTimeout = 3.6e6; await new Promise(ok => server.listen(0, '127.0.0.1', ok));
const t0 = Date.now(), until = async f => { let v; while (!(v = f())) await new Promise(r => setTimeout(r, 3)); return v; }, data = new Data(new Bus(), { memoryMB: 300 }); await data.open(`http://127.0.0.1:${server.address().port}/`); await until(() => Object.keys(data.sites).length);
const grid = new Grid(data.n), S = seats(data.sites), ways = new Ways(data, { on: () => () => {} }, { now: true }), L = data.manifest.land, late = () => limit && Date.now() - t0 > limit, run = g => { let r; do r = g.next(); while (!r.done); return r.value; };
/** A Map that knows what it was asked for. */
class Asked extends Map { constructor(m) { super(m); this.used = new Set(); } get(k) { const v = super.get(k); if (v !== undefined) this.used?.add(k); return v; } set(k, v) { this.used?.add(k); return super.set(k, v); } }
const KINDS = ['legs', 'detours', 'trails', 'pieces'], found = Object.fromEntries(KINDS.map(k => [k, new Map()])), names = [], check = []; let land = null, roads = null, short = 0;
const digest = (k, l) => k === 'pieces' ? l.key : k === 'trails' ? `${l.cost.toFixed(1)} ${l.p ? l.p.map(p => `${Math.round(p.x * 1e8)},${Math.round(p.y * 1e8)},${Math.round(p.z * 1e8)}`).join(' ') : ''}` : `${l.cost.toFixed(1)} ${l.path}`;
for (let k = 0; k < L.length && !late(); k++) {
  const from = L[k].frame, end = k + 1 < L.length ? L[k + 1].frame : data.frames, rec = await until(() => { const l = data.land(from); return l && l.index === k && l; }), here = { height: rec.z || rec.height, down: rec.down || null, key: rec.key }, next = new Land(grid, here), name = landName(here.height, here.down), same = names.indexOf(name), no = same < 0 ? names.length : same; roads = new Roads(next, roads, land && next.changed(land)); land = next;
  // who stands and who trades while this land lasts
  const towns = new Set(), pairs = new Set(), frames = new Set([from, end - 1]); for (let f = from; f < end; f += 4) frames.add(f);
  for (const f of [...frames].sort((a, b) => a - b)) { const a = await until(() => { data.focus(f, 1, 0); return data.frame(f); }), v = { t: f, a, b: a, mix: 0 }; do { ways.tell(v, .1); if (ways.lacking) await new Promise(r => setTimeout(r, 2)); } while (ways.lacking); ways.tell(v, .1); for (let r = 0; r < a.sites.n; r++) towns.add(Math.round(a.sites.at(r, data.S.uid))); for (const p of ways.list) { pairs.add(p.key); towns.add(p.a); towns.add(p.b); } }
  const seat = [...towns].map(u => S.get(u)).filter(s => s !== undefined && !land.seat(s)?.drowned), list = [...pairs].map(p => p.split('-').map(u => S.get(+u))).filter(p => p.every(s => s !== undefined && !land.seat(s)?.drowned));
  const all = () => { for (const s of seat) { if (late()) return false; run(roadsBy(roads, s)); } for (const [a, b] of list) { if (late()) return false; roads.way(a, b); } return true; }; const whole = all();
  // once more with everything known, to see what is needed: most trails were only tried
  for (const q of KINDS) roads[q] = new Asked(roads[q]); for (const q of KINDS) roads[q].used.clear(); roads.ways.clear(); roads.stems.clear(); roads.fans.clear(); if (whole) { all(); for (const q of KINDS) for (const key of roads[q].used) { const l = Map.prototype.get.call(roads[q], key), d = digest(q, l), M = found[q], e = (M.get(key) || M.set(key, []).get(key)), was = e.find(x => x.d === d); if (!was) e.push({ key, l, d, in: [no, no] }); else { const I = was.in; let has = false; for (let i = 0; i < I.length; i += 2) if (no >= I[i] && no <= I[i + 1]) has = true; if (!has) if (I[I.length - 1] === no - 1) I[I.length - 1] = no; else I.push(no, no); } } } else short++;
  if (same < 0) { names.push(name); const c = []; for (let i = 0; i < 40; i++) { const o = Math.floor(i * grid.C / 40) * 3, [x, y, z] = [grid.xyz[o], grid.xyz[o + 1], grid.xyz[o + 2]]; c.push(x, y, z, +land.height(x, y, z).toFixed(2)); } for (let i = 0; i < Math.min(40, seat.length); i++) { const d = land.seat(seat[i]).dir; c.push(d[0], d[1], d[2], +land.height(d[0], d[1], d[2]).toFixed(2)); } check.push(c); }
  for (const q of KINDS) roads[q] = new Map(roads[q]); console.log(`land ${k + 1} of ${L.length}, from moment ${from}: ${seat.length} towns, ${list.length} roads, ${KINDS.map(q => `${found[q].size} ${q}`).join(', ')}; ${((Date.now() - t0) / 60000).toFixed(1)} min`);
}
const entries = Object.fromEntries(KINDS.map(k => [k, [...found[k].values()].flat()])), book = writeBook(names, entries, check), file = to || path.join(dir, 'roads.bin'), zip = zlib.gzipSync(book, { level: 9 }); fs.writeFileSync(file, zip);
console.log(`${file}: ${(zip.length / 1e6).toFixed(2)} MB (${(book.length / 1e6).toFixed(1)} unpacked)${short ? `, ${short} lands not finished` : ''}`); process.exit(0);
