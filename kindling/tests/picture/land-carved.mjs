// Does a brook begin on the open slope? They began in a ditch with a blunt end. Plain Node, no browser.
//   node tests/picture/land-carved.mjs [recording folder...]          (left out: runs/tot)
//   VIEWER=<folder of another viewer>: the same questions to other code. Prints one line of JSON, and a line for all that is worse than allowed (LAWS, at the end).
import fs from 'node:fs'; import zlib from 'node:zlib';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
const { Grid } = await import(at('js/grid.js')), { Land, M } = await import(at('js/land/index.js'));
const KM = 300000, DEG = Math.PI / 180, r2 = v => Math.round(v * 100) / 100, unit = v => { const l = Math.hypot(...v); return v.map(e => e / l); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * KM, where = p => [Math.asin(p[2]) / DEG, Math.atan2(p[1], p[0]) / DEG].map(v => +v.toFixed(2)).join(','), grids = {};
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grids[m.n_face] ||= new Grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } }, { path } = m.land.at(-1), b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  return { G, height, z, down, key: path, sites: JSON.parse(fs.readFileSync(dir + '/sites.json')) };
}
function ask(r) {
  const L = new Land(r.G, r), R = L.rivers, N = M + 1, o = { springs: 0, pits: 0, at: {} }, note = (k, p, v) => { const l = o.at[k] ||= []; l.push([where(p), r2(v)]); l.sort((a, b) => b[1] - a[1]); l.length = Math.min(l.length, 6); };
  const near = (q, k) => { const a = (q * (M + 3) + k + 1) * 3, p = [...R.pts.subarray(a, a + 3)], t = [0, 1, 2].map(i => R.pts[a + 3 + i] - p[i]), l = Math.hypot(...t), c = [p[1] * t[2] - p[2] * t[1], p[2] * t[0] - p[0] * t[2], p[0] * t[1] - p[1] * t[0]]; return [p, (back, side) => unit(p.map((e, i) => e - t[i] / l * back / KM + c[i] / l * side / KM))]; };
  for (let q = 0; q < R.n; q++) {
    if (R.main[q] >= 0) continue; o.springs++; const [p, at] = near(q, 0), h = (b, s) => L.height(...at(b, s), 20);
    // how much higher than the water the slope is on both sides of a spring, and behind it: the lesser of the two
    const pit = Math.min((h(0, 90) + h(0, -90)) / 2, (h(110, 60) + h(110, 0) + h(110, -60)) / 3) - R.level[q * N]; if (pit > 6) { o.pits++; note('pits', p, pit); }
  }
  o.pitted = r2(o.pits / o.springs * 100); return o;
}
const args = process.argv.slice(2), out = {}; for (const dir of args.length ? args : [new URL('../../runs/tot', import.meta.url).pathname]) { const t = Date.now(), n = dir.split('/').filter(Boolean).pop(); out[n] = ask(read(dir)); console.error(n, JSON.stringify(out[n]), Date.now() - t, 'ms'); }
const LAWS = { 'springs in a ditch or a pit: more than 6 of 100': o => o.pitted > 6 };
const wrong = Object.entries(out).flatMap(([n, o]) => Object.entries(LAWS).filter(([, f]) => f(o)).map(([say]) => `FAIL ${n}: ${say}`));
console.log(JSON.stringify(out)); if (wrong.length) console.log(wrong.join('\n')); process.exit(wrong.length ? 1 : 0);
