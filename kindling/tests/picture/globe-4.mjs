// What was wrong with the ground when looked at with a phone in the hand, checked in plain Node: skirts long enough for steep country, squares that come in order,
// room round the pictures of the dye, one air for everything, the same groves in the shader as in land/wood.js. node tests/picture/globe-4.mjs [viewer] [runs]
import fs from 'node:fs'; import zlib from 'node:zlib'; import { registerHooks } from 'node:module'; import path from 'node:path';
const here = path.dirname(new URL(import.meta.url).pathname), root = path.resolve(process.argv[2] || here + '/../../viewer'), runs = path.resolve(process.argv[3] || here + '/../../runs'), vendor = 'file://' + root + '/vendor/three.module.js';
registerHooks({ resolve: (n, c, x) => n === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : x(n, c) });
const u = f => 'file://' + root + '/js/' + f, S = await import(u('layers/squares.js')), { Grid, faceCoords } = await import(u('grid.js')), { Land } = await import(u('land/index.js')), Bake = await import(u('shaders/globe-bake.js')), Common = await import(u('shaders/globe-common.js')), Noise = await import(u('land/noise.js'));
let bad = 0; const ok = (good, what, says) => { if (!good) bad++; console.log(good ? 'ok  ' : 'FAIL', what + ':', says); }, D = Math.PI / 180, M = 1 / 300000;
function open(name) {
  const dir = runs + '/' + name; if (!fs.existsSync(dir + '/manifest.json')) return null; const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), grid = new Grid(m.n_face), C = grid.C; let b = fs.readFileSync(`${dir}/${m.land.at(-1).path}`); if (b[0] === 0x1f) b = zlib.gunzipSync(b);
  const a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), to = b.length >= 6 * C ? new Uint8Array(a, 4 * C, C) : [9], down = to.every(v => v <= 4) ? Int32Array.from(to, (q, c) => q < 4 ? grid.nbr[c * 4 + q] : -1) : null; return { grid, height, land: new Land(grid, { height, z: Float32Array.from(height), down, key: dir }) };
}
const source = ({ grid, land }, tile) => ({ grid, now: land, early: Promise.resolve(null), on: f => { queueMicrotask(() => f(land, null)); return () => {}; }, touched: () => true, forget() {}, tile: tile || ((f, l, i, j, n) => Promise.resolve(land.tile(f, l, i, j, n))) });
const key = (f, l, i, j) => ((f * 16 + l) * 32768 + i) * 32768 + j, at = (la, lo) => [Math.cos(la * D) * Math.cos(lo * D), Math.cos(la * D) * Math.sin(lo * D), Math.sin(la * D)];

// ---- skirts: at every edge of a square the ground of the coarser neighbour lies no lower than the skirt hangs
const mol = open('molorel'), tot = open('tot');
if (mol) {
  const { land } = mol, sq = new S.Squares(source(mol), { slots: 700, points: 200 }), d = at(56.093, 49.836), c = { ...faceCoords(...d) }, N = S.N; let torn = 0, n = 0, worst = 0;
  const put = (l, i, j) => { for (let k = S.BASE; k <= l; k++) { const I = i >> l - k, J = j >> l - k; if (!sq.map.has(key(c.f, k, I, J))) sq.put(land.tile(c.f, k, I, J, N)); } return sq.map.get(key(c.f, l, i, j)); };
  sq.lowest = 99; sq.lending = 99; sq.eye = { x: d[0] * 1.01, y: d[1] * 1.01, z: d[2] * 1.01 }; sq.near ||= new Float64Array(20).fill(1); 
  for (const l of [9, 10, 11, 12]) { const L = 1 << l, I = Math.floor((c.a + 1) / 2 * L), J = Math.floor((c.b + 1) / 2 * L); for (let j = J - 4; j <= J + 4; j++) for (let i = I - 4; i <= I + 4; i++) { const t = put(l, i, j), up = t.up; sq.count = 0; sq.held = 0; sq.row(t, t, -1, i, j); const long = sq.info[S.INFO * 4 * (sq.count - 1 | 0) + 19] / (2 * M); let e = 0;
    for (let k = 0; k <= N; k++) for (const [x, y] of [[k, 0], [k, N], [0, k], [N, k]]) e = Math.max(e, Math.abs(Math.max(0, t.h[(y + 1) * (N + 3) + x + 1]) - Math.max(0, sq.on(up, (i & 1) * N / 2 + x / 2, (j & 1) * N / 2 + y / 2)))); n++; if (e > long) torn++; worst = Math.max(worst, e / long); } }
  ok(!torn, 'skirts hang as deep as the ground beside them', `${torn} of ${n} squares in the mountains at 56.09, 49.84 are open below their edge; the worst gap is ${worst.toFixed(2)} of the skirt`);

}

// ---- the bed of a river near its mouth lies under the sea and is a river still
if (tot) { const f = at(-62.76138, -160.20258), c = { ...faceCoords(...f) }; let stairs = 0, beds = 0; for (const l of [9, 11, 13, 15]) { const L = 1 << l, I = Math.floor((c.a + 1) / 2 * L), J = Math.floor((c.b + 1) / 2 * L), inland = 2 * tot.grid.n / L / S.N; for (let j = J - 1; j <= J + 1; j++) for (let i = I - 1; i <= I + 1; i++) { const q = tot.land.tile(c.f, l, i, j, S.N); for (let o = 0; o < q.h.length; o++) if (q.coast[o] > 0 && q.h[o] < 0) { beds++; if (S.shoreline(q.h, q.coast, o, inland) > 0) stairs++; } } }
  ok(beds > 20 && !stairs, 'a river below the level of the sea is no sea', `${stairs} of ${beds} points in the bed at -62.76, -160.20 count as open sea`); }

// ---- bands of a river that fold over each other are a dark hair across it
for (const [rec, la, lo] of [[tot, -62.76138, -160.20258], [mol, -41.143, 169.421]]) if (rec) {
  const d = at(la, lo), g = 1 + Math.max(0, rec.land.height(...d)) * 2 / 3e5 + .08 / 300, E = { x: d[0] * g, y: d[1] * g, z: d[2] * g }, sq = new S.Squares(source(rec), { slots: 2500, points: 300, towns: () => [] }), near = new Float64Array(S.DEEPEST + 1); for (let l = 0; l < S.DEEPEST; l++) near[l] = S.spacing(l) / 3e5 / (3.4 * 2 * Math.tan(19 * Math.PI / 180) / 915);
  const see = (x, y, z, r) => Math.hypot(x, y, z) - r < .4 / 300, breath = () => new Promise(ok => setTimeout(ok, 0)); await breath(); sq.take(400); await breath(); sq.take(400);
  for (let i = 0; i < 80; i++) { sq.choose(E, see, near, .1, true); await breath(); sq.take(400); if (i > 3 && !sq.missing && !sq.come.length) break; } sq.choose(E, see, near, .1, true);
  let n = 0, folds = 0, worst = 0; const R = sq.R, L = S.PT * 4; for (let k = 0; k < sq.segs; k++) { const a = sq.seg[k * 2] * L, b = a + L, half = R[a + 3], v = [0, 1, 2].map(i => (R[b + i] - R[a + i]) * 3e5); if (half < 4) continue; n++;
    const l = Math.hypot(...v), back = Math.max(...[-1, 1].map(y => -[0, 1, 2].reduce((o, i) => o + (v[i] + (R[b + 4 + i] - R[a + 4 + i]) * y * half) * v[i], 0) / l)); if (back > .01) { folds++; worst = Math.max(worst, back); } }
  ok(n > 20 && !folds, 'the bands of a river lie side by side', `${folds} of ${n} at ${la}, ${lo} fold over the one before, by ${worst.toFixed(2)} m at most`); }

// ---- squares that come before their coarser ones wait for them
if (tot) {
  const later = [], sq = new S.Squares(source(tot, () => new Promise(() => {})), { slots: 200, points: 50 }), d = at(20, 30), c = { ...faceCoords(...d) }, L = 1 << 6, I = Math.floor((c.a + 1) / 2 * L), J = Math.floor((c.b + 1) / 2 * L); sq.tick = 10;
  for (const l of [6, 5, 4, 3, 2]) { const q = tot.land.tile(c.f, l, I >> 6 - l, J >> 6 - l, S.N), k = key(c.f, l, q.i, q.j), e = { k, q, tick: 10, urgency: 1 }; sq.come.push(e); sq.wanted.set(k, e); }
  for (let i = 0; i < 5; i++) sq.take(1); const have = [2, 3, 4, 5, 6].filter(l => sq.map.has(key(c.f, l, I >> 6 - l, J >> 6 - l)));
  ok(have.length === 5, 'squares that come in the wrong order are not lost', `of five that came finest first ${have.length} are there`);
  ok(typeof sq.scout === 'function', 'the squares below the eye are sent for all at once', sq.scout ? 'by scout()' : 'one level after the other');
}

// ---- the scratch pictures of the dye reach as far past the edge of a face as its lines are bent
{ const made = [], fake = { flat: r => { made.push(r); return { texture: {}, dispose() {} }; }, plain: () => ({ uniforms: {}, dispose() {} }), faces: r => ({ texture: {} }) }; let wide = 0; const res = 1024; try { const src = fs.readFileSync(root + '/js/shaders/globe-bake.js', 'utf8'), w = src.match(/const wider = (res => .*?);/); wide = w ? new Function('return ' + w[1])()(res) : 0; } catch { wide = 0; }
  const need = .035 / (Math.PI / 2) * res; ok(wide >= need, 'the dye knows what lies past the edge of a face', `its lines are bent by up to ${need.toFixed(0)} points and it has ${wide}`); }

// ---- the air: what stands on the ground is as hazy as the ground, near things are clear, and the height of the eye does not matter
{ const g = Common.AIR_GLSL, body = g?.match(/\{(.*)\}/s)?.[1], air = body && new Function('dist', 'ndv', 'thick', 'const exp = Math.exp, max = Math.max; ' + body.replace(/float /g, 'let ').replace(/(\d)\.(?!\d)/g, '$1.0'));
  ok(!!air, 'one law of air for the ground and what stands on it', air ? 'airBefore' : 'there are two');
  if (air) { const a = air(.15 / 300, .3, 1), b = air(40 / 300, .3, 1), c = air(250 / 300, 1, 1), d = air(60 / 300, .15, 1); ok(a < .02, 'a tree 150 m off is clear', `${(a * 100).toFixed(1)} % air`); ok(d > .15 && d > b, 'far flat country lies in haze', `${(d * 100).toFixed(0)} % at 60 km, ${(b * 100).toFixed(0)} % at 40 km from higher up`); ok(c < .15, 'land seen from above keeps its colour', `${(c * 100).toFixed(0)} % air from 250 km`); } }

// ---- the groves the shader asks for are those of land/wood.js
if (Bake.groveTable) {
  const T = Bake.groveTable().image.data, tex = (x, y, k) => T[(y * 256 + x) * 4 + k], fade = x => x * x * x * (x * (x * 6 - 15) + 10); let worst = 0;
  const ask = (x, y, z) => { const F = [x, y, z].map(Math.floor), I = F.map(v => v & 255), f = [x - F[0], y - F[1], z - F[2]], U = f.map(fade); let s = 0; for (let c = 0; c < 8; c++) { const e = [c >> 1 & 1, c & 1, c >> 2], w = e.map((v, k) => v ? U[k] : 1 - U[k]), q = Math.trunc(tex(I[0], I[1], c & 3)) + I[2] + (c >> 2), g = [0, 1, 2].map(k => tex(q & 255, 256 + (q >> 8), k)); s += w[0] * w[1] * w[2] * (g[0] * (f[0] - e[0]) + g[1] * (f[1] - e[1]) + g[2] * (f[2] - e[2])); } return s; };
  const own = Noise.noise || Noise.grad || Noise.noise3; if (own) for (let i = 0; i < 4000; i++) { const p = [Math.sin(i * 1.7) * 90, Math.cos(i * 2.3) * 90, Math.sin(i * .77 + 2) * 90]; worst = Math.max(worst, Math.abs(ask(...p) - own(...p))); }
  ok(own && worst < 1e-4, 'woods from high are the woods from near', own ? `the noise of the shader and of the land differ by ${worst.toExponential(1)} at most` : 'noise not found');
} else ok(false, 'woods from high are the woods from near', 'the shader only knows them where the ground has a point');
// ---- another planet in the same page has its own heights for its colours, and one that is dug in keeps them
if (mol && tot) {
  const { LandSource } = await import(u('land/index.js')), L = new LandSource(tot.grid, { workers: 0 }), a = Float32Array.from(tot.height), dug = a.map((v, i) => i % 7 ? v : v + 900), high = []; L.send = () => {};
  for (const height of [a, dug, a.map((v, i) => a[(i * 7 + 4321) % a.length] * 1.6)]) { L.build({ height, key: high.length }); high.push(L.high.map(v => Math.round(v))); }
  ok(String(high[0]) === String(high[1]) && String(high[0]) !== String(high[2]), 'a second planet is coloured by its own heights', high.join(' | '));
}
process.exit(bad ? 1 : 0);
