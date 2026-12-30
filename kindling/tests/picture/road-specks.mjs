// No road has a stretch without length: node tests/picture/road-specks.mjs [recording: runs/molorel, else runs/tot] [uid of the first town] [most towns]
//   Two points of a road lay a millimetre apart. Written down in the book of roads (steps of 9 mm, land/book.js) they became one point, which has no
//   direction, and the road was not drawn for some ten metres on either side of it: at Rajazashan (molorel, 162) it ended in the grass 24 m from the square and began again.
//   speck     metres between two points of a road that follow each other, as found
//   book      the same, as read from the book: that is what a phone is given
//   turn      and there no point is a step back from where the road goes
// Prints a line for each check, `FAIL` first where it failed; exit code 1 if one did.
import fs from 'node:fs'; import zlib from 'node:zlib';
const { Grid } = await import('../../viewer/js/grid.js'), { Land } = await import('../../viewer/js/land/land.js'), { seats } = await import('../../viewer/js/land/seats.js'), { Roads } = await import('../../viewer/js/land/roads.js'), { writeBook, Book } = await import('../../viewer/js/land/book.js'), { roadsBy } = await import('../../viewer/js/town.js');
const args = process.argv.slice(2), runs = new URL('../../runs/', import.meta.url).pathname, dir = args[0] || ['molorel', 'tot'].map(n => runs + n).find(d => fs.existsSync(d + '/manifest.json')), first = +(args[1] || 162), most = +(args[2] || 6); if (!dir || !fs.existsSync(dir + '/manifest.json')) { console.log('no recording here: ' + dir); process.exit(0); }
const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), C = G.C; let raw = fs.readFileSync(dir + '/' + m.land.at(-1).path); try { raw = zlib.gunzipSync(raw); } catch { /* plain */ }
const a = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
if (raw.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
const land = new Land(G, { key: 'x', height, z, river: new Uint8Array(a, 3 * C, C), down }), S = seats(JSON.parse(fs.readFileSync(dir + '/sites.json'))), roads = new Roads(land), all = [...S], at = Math.max(0, all.findIndex(e => e[0] === first)), R = 300000;
for (const [, n] of [...all.slice(at), ...all.slice(0, at)].slice(0, most)) { const g = roadsBy(roads, n); let r; do r = g.next(); while (!r.done); }
const pieces = [...roads.pieces].map(([key, l]) => ({ key, l, in: [0, 0] })), book = new Book(writeBook(['x'], { legs: [], detours: [], trails: [], pieces }, [[]])), checks = {};
const add = (name, bad, value, where, least) => { const c = checks[name] ||= { looked: 0, failed: 0, worst: least ? 1e9 : -1e9 }; c.looked++; if (bad) c.failed++; if (least ? value < c.worst : value > c.worst) { c.worst = value; c.where = where; } };
const look = (name, P, key) => { const go = i => [0, 1, 2].map(k => (P.dir[i * 3 + k] - P.dir[i * 3 - 3 + k]) * R); for (let i = 1; i < P.n; i++) { const d = go(i), l = Math.hypot(...d); if (P.kind[i] === P.kind[i - 1]) add(`${name}: metres between two points`, !(l > .25), l, `${key}, ${Math.round(P.s[i])} m along`, true); if (i > 1 && P.kind[i] === 0) { const b = go(i - 1), t = (d[0] * b[0] + d[1] * b[1] + d[2] * b[2]) / (l * Math.hypot(...b)); add(`${name}: turn between two stretches, 1 straight on, below 0 back`, !(t > -.2), t === t ? t : -2, `${key}, ${Math.round(P.s[i])} m along`, true); } } };
for (const { key, l } of pieces) { look('speck, as found', l, key); look('book, as a phone gets it', book.find('pieces', key, 0), key); }
for (const k in checks) { const c = checks[k]; console.log(`${c.failed ? 'FAIL' : 'good'} ${k}: ${c.failed} of ${c.looked}, least ${c.worst.toFixed(4)}${c.failed ? ', ' + c.where : ''}`); }
process.exit(Object.values(checks).some(c => c.failed) ? 1 : 0);
