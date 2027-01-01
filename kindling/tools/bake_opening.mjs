// Writes down the finished first view of a recording: viewer/js/land/opening.js. Takes a few seconds.
//
//   node tools/bake_opening.mjs <recording folder> [--out opening.bin]      write it; the manifest must name it as `opening` (tools/build_artifact.py does both)
//   node tools/bake_opening.mjs <recording folder> --check file             make everything anew and compare every number with the file; exit code 1 where one differs
import fs from 'node:fs'; import path from 'node:path'; import zlib from 'node:zlib'; import { register } from 'node:module';
const args = process.argv.slice(2), opt = n => { const i = args.indexOf('--' + n); return i < 0 ? null : args.splice(i, 2)[1]; }, check = opt('check'), to = opt('out'), dir = args[0]; if (!dir) { console.error('usage: node tools/bake_opening.mjs <recording folder> [--out opening.bin | --check opening.bin]'); process.exit(2); }
// the page's import map says where three.js is; Node has none
register('data:text/javascript,' + encodeURIComponent(`export const resolve = (s, c, next) => s === 'three' ? { url: ${JSON.stringify(new URL('../viewer/vendor/three.module.js', import.meta.url).href)}, shortCircuit: true } : next(s, c);`));
const { Squares, N, BASE, PT } = await import('../viewer/js/layers/squares.js'), { Work } = await import('../viewer/js/land/worker.js'), { decodeLand } = await import('../viewer/js/worker.js'), { seats } = await import('../viewer/js/land/seats.js'), { landName } = await import('../viewer/js/land/book.js'), { Opening, writeOpening, EACH } = await import('../viewer/js/land/opening.js');

const plain = b => b[0] === 0x1f && b[1] === 0x8b ? zlib.gunzipSync(b) : b, read = f => plain(fs.readFileSync(path.join(dir, f))), man = JSON.parse(read('manifest.json')), n = man.n_face;
const rec = decodeLand(new Uint8Array(read(man.land[0].path)), 6 * n * n), sites = JSON.parse(read(man.sites || 'sites.json')), height = Float32Array.from(rec.z || rec.height), down = rec.down || null;
const W = new Work(); W.build({ n, land: { height, down, key: rec.key }, version: 1 }); const land = W.land, S = seats(sites), name = landName(height, down);
const squares = new Squares({ now: land, grid: land.grid, early: Promise.resolve(null), on: () => () => {}, touched: () => true, tile: () => new Promise(() => {}) }, { slots: 96, points: 64, towns: () => S.values() }), made = [];
for (let face = 0; face < 6; face++) for (let j = 0; j < 1 << BASE; j++) for (let i = 0; i < 1 << BASE; i++) made.push(W.tile({ version: 1, face, level: BASE, i, j, n: N }));
for (const q of made) if (!squares.put(q)) throw new Error('no room for a square');
for (const k in made[0]) if (ArrayBuffer.isView(made[0][k]) && k !== 'rgba' && !EACH.includes(k)) throw new Error(`a square has \`${k}\`, which viewer/js/land/opening.js does not know`);
const laid = made.map(q => { const t = [...squares.map.values()].find(t => t.face === q.face && t.i === q.i && t.j === q.j), o = t.at * PT * 4; return { t, R: t.at < 0 ? new Float32Array(0) : squares.R.slice(o, o + t.n * PT * 4), segs: t.segs || new Int32Array(0) }; });
const stood = [...new Set(S.values())].filter(s => s >= 0), dirs = stood.flatMap(s => [...land.seat(s).dir]);

if (check) {
  const O = new Opening(new Uint8Array(plain(fs.readFileSync(check))), name); let off = 0, all = 0; const same = (what, a, b) => { all += a.length; let n = a.length === b.length ? 0 : 1; for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) n++; if (n) { off += n; console.log(`${what}: ${n} numbers differ`); } };
  if (O.count !== made.length) { console.log('another number of squares'); off++; }
  else made.forEach((q, k) => { const p = O.tile(k), { t, R, segs } = laid[k], at = `square ${q.face}/${q.level}/${q.i}/${q.j}`, other = a => a.filter((_, i) => i % 4 > 1);
    same(at + ' place', [q.face, q.level, q.i, q.j, q.n, q.m, q.scale, t.lo, q.hi], [p.face, p.level, p.i, p.j, p.n, p.m, p.scale, p.lo, p.hi]); for (const k of EACH) same(`${at} ${k}`, q[k], p[k]); same(at + ' growth', other(q.rgba), other(p.rgba));
    same(at + ' rivers', R, p.laid.R); same(at + ' stretches', segs, p.laid.segs); same(at + ' facts', [t.joins, t.wide, t.shore], [p.laid.joins, p.laid.wide, p.laid.shore]); });
  same('lakes', land.rivers.lakes, O.lakes); same('towns', dirs, stood.flatMap(s => [...O.seat(s)?.dir || []]));
  console.log(off ? `${off} of ${all} numbers differ` : `all ${all} numbers are the same`); process.exit(off ? 1 : 0);
}
const cat = (T, l) => { const out = new T(l.reduce((s, a) => s + a.length, 0)); let o = 0; for (const a of l) { out.set(a, o); o += a.length; } return out; }, ends = l => { let s = 0; return Int32Array.from([0, ...l.map(a => s += a.length)]); }, grown = k => cat(Uint8Array, made.map(q => q.rgba.filter((_, i) => i % 4 === k)));
const book = writeOpening({ land: name, squares: made.map(q => [q.face, q.level, q.i, q.j, q.scale]) }, {
  lakes: Float64Array.from(land.rivers.lakes), seat: Int32Array.from(stood), dir: Float64Array.from(dirs), growth: cat(Uint8Array, [grown(2), grown(3)]), starts: ends(laid.map(l => l.R)), segAt: ends(laid.map(l => l.segs)), rivers: cat(Float32Array, laid.map(l => l.R)), segs: cat(Int32Array, laid.map(l => l.segs)),
  facts: Float64Array.from(laid.flatMap(({ t }, k) => [t.lo, made[k].hi, t.joins, t.wide, t.shore ? 1 : 0])) }, made, N + 3);
const zip = zlib.gzipSync(book, { level: 9 }), file = to || path.join(dir, 'opening.bin'); fs.writeFileSync(file, zip); console.log(`${file}: ${(zip.length / 1e6).toFixed(2)} MB (${(book.length / 1e6).toFixed(1)} unpacked), ${made.length} squares, ${laid.reduce((s, l) => s + l.segs.length / 2, 0)} stretches of river, ${stood.length} places for towns`); process.exit(0);
