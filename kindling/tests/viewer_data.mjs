// Runs the viewer's real data path (data.js, worker.js, grid.js) in Node against a recording and its check.json.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { Data } from '../viewer/js/data.js';
import { Grid, locate, dirs, faceCoords } from '../viewer/js/grid.js';
import { Bus } from '../viewer/js/bus.js';

const dir = process.argv[2], sha = a => createHash('sha256').update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)).digest('hex');
let slow = 0, aborted = 0, encode = false, lose = null;
const server = http.createServer((q, r) => {
  const f = path.join(dir, q.url);
  if (lose?.test(q.url)) { q.socket.destroy(); return; }
  if (!fs.existsSync(f)) { r.writeHead(404).end(); return; }
  if (encode && f.endsWith('.bin')) r.setHeader('content-encoding', 'gzip');     // a server that lets the browser unzip
  r.on('close', () => { if (!r.writableFinished) aborted++; });
  setTimeout(() => r.end(fs.readFileSync(f)), slow);
});
await new Promise(ok => server.listen(0, '127.0.0.1', ok));
const url = `http://127.0.0.1:${server.address().port}/`;
const check = JSON.parse(fs.readFileSync(path.join(dir, 'check.json')));
const until = async (f, ms = 10000) => { const t = Date.now(); let v; while (!(v = f())) { if (Date.now() - t > ms) throw new Error('timeout: ' + f); await new Promise(r => setTimeout(r, 2)); } return v; };
const open = async (opts) => { const bus = new Bus(), d = new Data(bus, opts); await d.open(url); return d; };
const get = (d, i) => until(() => { d.focus(i, 1, 0); return d.frame(i); });

// grid: same cells, neighbours and directions as core/grid.py
const n = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'))).n_face, g = new Grid(n);
check.points.forEach((p, i) => assert.equal(locate(...p, n), check.locate[i]));
for (const [c, ...v] of check.xyz) v.forEach((x, k) => assert.ok(Math.abs(g.xyz[c * 3 + k] - x) < 1e-6));
for (const [c, ...v] of check.nbr) assert.deepEqual([...g.nbr.subarray(c * 4, c * 4 + 4)], v);
for (let c = 0; c < g.C; c++) assert.equal(g.locate(...g.xyz.subarray(c * 3, c * 3 + 3)), c);

// sampling is exact at centres and continuous across every edge and corner
const val = Float32Array.from({ length: g.C }, (_, c) => Math.sin(g.xyz[c * 3] * 7) + g.xyz[c * 3 + 1] * 3 + Math.cos(g.xyz[c * 3 + 2] * 9));
for (let c = 0; c < g.C; c += 37) assert.ok(Math.abs(g.sample(val, ...g.xyz.subarray(c * 3, c * 3 + 3)) - val[c]) < 1e-5);
let worst = 0;
for (let f = 0; f < 6; f++) for (let k = 0; k <= 400; k++) for (const [a, b, da, db] of [[1, k / 200 - 1, 1, 0], [-1, k / 200 - 1, -1, 0], [k / 200 - 1, 1, 0, 1], [k / 200 - 1, -1, 0, -1]]) {
  const e = 1e-7, p = dirs(f, a - da * e, b - db * e), q = dirs(f, a + da * e, b + db * e);
  worst = Math.max(worst, Math.abs(g.sample(val, ...p) - g.sample(val, ...q)));
}
assert.ok(worst < 1e-3, `seam jump ${worst}`);

// frames: bytes and tables identical to what Python wrote, in play order and at random
for (const enc of [false, true]) {
  encode = enc;
  const d = await open();
  const F = d.manifest.fields.length;
  for (const i of Object.keys(check.hashes).map(Number).sort((a, b) => (a * 7919 % 101) - (b * 7919 % 101))) {
    const f = await get(d, i), h = check.hashes[i];
    assert.equal(f.i, i); assert.equal(f.raw.length, F * d.C);
    assert.equal(sha(f.raw), h.fields, `fields of frame ${i}`);
    assert.deepEqual([f.sites.n, f.people.n], h.n);
    assert.equal(sha(f.sites.rows), h.sites); assert.equal(sha(f.people.rows), h.people);
    if (f.sites.n) assert.equal(f.sites.find(f.sites.at(f.sites.n - 1, d.S.uid)), f.sites.n - 1);
  }
  for (const [i, name, c, b, v] of check.samples) {
    const f = await get(d, i);
    assert.equal(f.field(name)[c], b);
    assert.ok(Math.abs(d.value(name, b) - v) <= Math.abs(v) * 1e-5 + 1e-6, `${name} ${b}: ${d.value(name, b)} vs ${v}`);
  }
  const last = await until(() => { const l = d.land(d.frames - 1); return l && l.index === d.manifest.land.length - 1 && l; });
  check.land.forEach((h, k) => assert.equal(last.height[k * 97], h));
  d.dispose();
}
encode = false;

// keyframes: after a while every chunk has one, whole and identical
{
  const d = await open();
  const chunks = d.manifest.chunks.length;
  await until(() => { d.focus(0, 1, 0); return d.keys.size === chunks; });
  for (const f of d.keys.values()) if (check.hashes[f.i]) { assert.equal(sha(f.raw), check.hashes[f.i].fields); assert.equal(sha(f.sites.rows), check.hashes[f.i].sites); }
  for (let i = 0; i < d.frames; i += 3) assert.ok(Math.abs(d.nearest(i).i - i) < d.perChunk);
  d.dispose();
}
// memory: a small budget is respected while scrubbing, and the playhead's chunk is never thrown away
{
  const d = await open({ memoryMB: 12 });
  let peak = 0;
  for (let k = 0; k < 60; k++) { const i = (k * 137) % d.frames; await get(d, i); peak = Math.max(peak, d.stats.bytes + d.keyBytes); assert.ok(d.frame(i)); }
  const one = Math.max(...[...d.chunks.values()].map(c => c.bytes));
  assert.ok(peak <= 12 * 2 ** 20 + 3 * one, `peak ${peak}`);
  assert.ok(d.stats.evicted > 0);
  console.log(JSON.stringify({ peakMB: +(peak / 2 ** 20).toFixed(1), evicted: d.stats.evicted, seamJump: +worst.toExponential(1) }));
  d.dispose();
}
// scrubbing over a slow link does not queue up everything it passed
{
  slow = 60;
  const d = await open();
  for (let i = 0; i < d.frames; i += 2) { d.focus(i, 1, 0); d.frame(i); if (i % 20 === 0) await new Promise(r => setTimeout(r, 5)); assert.ok(d.jobs.size <= 4); }
  const t = Date.now();
  await get(d, d.frames - 2);
  assert.ok(Date.now() - t < 1500, 'the frame under the playhead comes first');
  d.dispose();
  slow = 0;
}
// a live recording grows: a half-written chunk is read, then read again when more frames are appended;
// then history is rewritten from an earlier frame and nothing old survives
{
  const { gzipSync, gunzipSync } = await import('node:zlib');
  const tmp = fs.mkdtempSync(path.join(dir, 'live-')), m = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json')));
  const P = m.frames_per_chunk, FC = m.fields.length * g.C, raw = gunzipSync(fs.readFileSync(path.join(dir, m.chunks[1])));
  const cut = k => { let o = 0; for (; k; k--) { o += FC; o += 2 + raw.readUInt16LE(o) * m.site_fields.length * 4; o += 2 + raw.readUInt16LE(o) * m.person_fields.length * 4; } return o; };
  const put = (n, junk) => {
    fs.writeFileSync(path.join(tmp, m.chunks[1]), gzipSync(Buffer.concat([raw.subarray(0, cut(n - P)), Buffer.alloc(junk)])));     // junk = a frame still being written
    fs.writeFileSync(path.join(tmp, 'manifest.json'), JSON.stringify({ ...m, n_frames: n, chunks: m.chunks.slice(0, 2), land: m.land.slice(0, 1), why: null }));
  };
  for (const f of [m.chunks[0], m.land[0].path, 'events.json', 'designs.json', 'cast.json', 'sites.json']) fs.copyFileSync(path.join(dir, f), path.join(tmp, f));
  const sub = path.basename(tmp), bus = new Bus(), d = new Data(bus);
  put(P + 4, 999);
  await d.open(url + sub);
  assert.equal((await get(d, P + 3)).i, P + 3);
  assert.equal(d.frame(P + 4), null);
  put(P + 9, 0);
  let grown = 0; bus.on('grow', e => { grown = e.n; });
  d.grow(P + 8);
  await until(() => grown === P + 9);
  const f = await get(d, P + 1);
  assert.equal(sha(f.raw), sha((await get(d, P + 1)).raw));
  assert.equal((await get(d, P + 8)).i, P + 8);
  const old = d.frame(P + 8);
  put(P + 3, 0);
  d.grow(P + 2);
  assert.ok(!d.chunks.has(1), 'rewritten chunk forgotten at once');
  await until(() => d.frames === P + 3);
  assert.notEqual((await get(d, P + 2)), old);
  assert.equal(d.frame(P + 8), null);
  d.dispose();
  fs.rmSync(tmp, { recursive: true });
}
// land: where the water goes and heights to 1/256 m in new files; steady rivers in old ones, whichever year is asked for first
{
  const { gzipSync } = await import('node:zlib');
  const tmp = fs.mkdtempSync(path.join(dir, 'land-')), m = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'))), C = g.C;
  for (const f of [...m.chunks, 'events.json', 'designs.json', 'cast.json', 'sites.json']) fs.copyFileSync(path.join(dir, f), path.join(tmp, f));
  const file = (name, river, { lift = 0, more } = {}) => {
    const b = Buffer.alloc(C * (more ? 6 : 4));
    for (let c = 0; c < C; c++) { b.writeInt16LE(c % 900 - 100 + lift, c * 2); b[C * 2 + c] = 7; b[C * 3 + c] = river; if (more) { b[C * 4 + c] = c % 5 === 4 ? 255 : c % 5; b.writeInt8(c % 256 - 128, C * 5 + c); } }
    fs.writeFileSync(path.join(tmp, name), gzipSync(b));
  };
  const write = land => fs.writeFileSync(path.join(tmp, 'manifest.json'), JSON.stringify({ ...m, why: null, land }));
  const at = (d, i) => until(() => { const l = d.land(i); return l && l.index === d.landIndex(i) && l; });
  const start = async opts => { const d = new Data(new Bus()); await d.open(url + path.basename(tmp), opts); return d; };
  const flow = b => .1 * 1e5 ** ((b - 1) / 254);

  file('land_00000.bin', 90, { more: true }); file('land_00040.bin', 99, { more: true, lift: 500 });
  write([{ frame: 0, path: 'land_00000.bin', steady: true }, { frame: 40, path: 'land_00040.bin', steady: true }]);
  let d = await start();
  const a = await at(d, 0), b = await at(d, 41);
  assert.ok(a.down instanceof Int32Array && a.z instanceof Float32Array && a.height instanceof Int16Array && a.key !== b.key);
  for (let c = 0; c < C; c++) {
    assert.equal(a.down[c], c % 5 === 4 ? -1 : g.nbr[c * 4 + c % 5]);
    assert.equal(a.z[c], c % 900 - 100 + (c % 256 - 128) / 256);
  }
  assert.deepEqual([a.river[5], b.river[5], b.height[5] - a.height[5]], [90, 99, 500]);
  d.dispose();

  const land = [[0, 100], [8, 140], [40, 60], [100, 200, 500], [120, 180, 500]].map(([frame, river, lift]) => { const p = `land_${String(frame).padStart(5, '0')}.bin`; file(p, river, { lift }); return { frame, path: p }; });
  write(land);
  const want = Math.round(1 + 254 * Math.log((flow(100) * 8 + flow(140) * 32 + flow(60) * 60) / 100 / .1) / Math.log(1e5));
  for (const first of [0, 41, 121]) {
    d = await start({ frame: first });
    for (const i of [first, 0, 10, 60]) { const l = await at(d, i); assert.equal(l.down, null); assert.equal(l.river[3], i > 100 ? l.river[3] : want); }
    const x = await at(d, 101), y = await at(d, 130);
    assert.ok(x.river[3] === y.river[3] && x.river[3] > 180 && x.river[3] < 200 && x.z[7] === x.height[7]);
    d.dispose();
  }
  // still being made, by a simulation that writes the old format: the first year's rivers, then no more changes
  globalThis.location = { href: url };
  Data.prototype.connect = () => {};
  write(land.slice(0, 1));
  d = await start({ live: true });
  assert.equal((await at(d, 0)).river[3], 100);
  for (const n of [2, 3]) {
    write(land.slice(0, n));
    d.apply(JSON.parse(fs.readFileSync(path.join(tmp, 'manifest.json'))));
    await until(() => [0, 8, 40].slice(0, n).every(i => d.land(i)?.index === d.landIndex(i) && d.land(i).river[3] === 140));
  }
  d.dispose();
  fs.rmSync(tmp, { recursive: true });
}
// a part that cannot be fetched is known to be gone, so that playing passes over it, and comes back when it can be had again
{
  lose = /chunk_00001|events/;
  const d = await open(), P = d.perChunk;
  await until(() => { d.focus(P + 2, 1, 0); d.frame(P + 2); return d.gone(P + 2); });
  assert.ok(!d.gone(0) && d.frame(P + 2) === null && d.nearest(P + 2), 'the rest is still there');
  lose = null;
  assert.equal((await get(d, P + 2)).i, P + 2);
  assert.ok(!d.gone(P + 2));
  await until(() => d.events.length > 0);                 // a side file lost to a broken connection is asked for again
  d.dispose();
}
console.log('viewer data path ok');
server.close(); server.closeAllConnections();
process.exit(0);
