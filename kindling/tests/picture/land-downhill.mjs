// Does water run downhill, and does its valley run down with it? The whole planet, every river, where the pictures stand at a handful. Plain Node, no browser.
//   node tests/picture/land-downhill.mjs [recording folder...]          (left out: runs/tot)
//   VIEWER=<folder of another viewer>: the same questions to other code. Prints one line of JSON, and a line for all that is worse than allowed (LAWS, at the end).
// Written because rivers whose valley climbed and fell by 3 m got past every other check (sabotage.js, `uphill`).
import fs from 'node:fs'; import zlib from 'node:zlib';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
const { Grid } = await import(at('js/grid.js')), { Land, newWater, M } = await import(at('js/land/index.js'));
const KM = 300000, DEG = Math.PI / 180, r2 = v => Math.round(v * 100) / 100, unit = v => { const l = Math.hypot(...v); return v.map(e => e / l); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * KM, where = p => [Math.asin(p[2]) / DEG, Math.atan2(p[1], p[0]) / DEG].map(v => +v.toFixed(2)).join(','), grids = {};
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grids[m.n_face] ||= new Grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } }, { path } = m.land.at(-1), b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  return { G, height, z, down, key: path, sites: JSON.parse(fs.readFileSync(dir + '/sites.json')) };
}
function ask(r) {
  const L = new Land(r.G, r), R = L.rivers, N = M + 1, q = new Float64Array(8), w = newWater(), o = { rivers: 0, points: 0, climbs: 0, climb: 0, told: 0, under: 0, high: 0, dug: 0, edges: 0, stretches: 0, up: 0, at: {} }, note = (k, p, v) => { const l = o.at[k] ||= []; l.push([where(p), r2(v)]); l.sort((a, b) => b[1] - a[1]); l.length = Math.min(l.length, 6); };
  const step = Math.max(1, Math.round(R.n / 1500)); let bank = [];
  for (let z = 0; z < R.n; z += step) {
    const end = R.end[z] >= 2 ? R.mouth[z] - 1.5 : M - 1.5; let low = 1e9, floor = 1e9; if (end < 6) continue; o.rivers++;
    for (let u = 2; u <= end; u += .5) {
      L.along(z, u, q); const p = [q[0], q[1], q[2]], s = [p[1] * q[5] - p[2] * q[4], p[2] * q[3] - p[0] * q[5], p[0] * q[4] - p[1] * q[3]], beside = m => unit(p.map((e, i) => e + s[i] * m / KM));
      // the level the river has, and the level the land tells there
      if (q[6] - low > .05) { o.climbs++; o.climb = Math.max(o.climb, r2(q[6] - low)); note('climbs', p, q[6] - low); } low = Math.min(low, q[6]);
      L.water(...p, w); if (w.kind === 'river' && w.reach === z) o.told = Math.max(o.told, r2(Math.abs(w.level - q[6])));
      // the ground a few metres from the water, on the lower side: how much higher than the water
      const g = Math.min(L.height(...beside(q[7] + 9)), L.height(...beside(-q[7] - 9))) - q[6]; bank.push(g); o.points++; if (g > 3) o.high++; if (g < -.1) { o.under++; note('under', p, -g); }
      if (u > 2) { o.stretches++; const d = Math.abs(g - floor); if (d > 1.2) { o.up++; note('up', p, d); } } floor = g;
    }
  }
  // the very edge of the water, a metre from it, three metres up the river from each point of its course: there the next stretch, lower already, had dug the bank away, and no place between the points showed it
  for (let z = 0; z < R.n; z += step) { const end = R.end[z] >= 2 ? R.mouth[z] : M; for (let k = 1; k <= M; k++) { const u = k - 3 / R.len[z] * M; if (u < .1 || u > end - .1) continue; L.along(z, u, q); const p = [q[0], q[1], q[2]], s = [p[1] * q[5] - p[2] * q[4], p[2] * q[3] - p[0] * q[5], p[0] * q[4] - p[1] * q[3]], up = q[6], half = q[7];
    for (const side of [1, -1]) { const b = unit(p.map((e, i) => e + s[i] * side * (half + 1) / KM)); L.water(...b, w); if (w.kind) continue; o.edges++; const g = L.height(...b) - up; if (g < -.1) { o.dug++; note('dug', p, -g); } } } }
  o.dug = r2(o.dug / o.edges * 100);
  bank.sort((a, b) => a - b); o.bank = [.01, .1, .5, .9, .99].map(f => r2(bank[Math.floor(f * bank.length)])); o.high = r2(o.high / o.points * 100); o.under = r2(o.under / o.points * 100); o.up = r2(o.up / o.stretches * 100); return o;
}
const args = process.argv.slice(2), out = {}; for (const dir of args.length ? args : [new URL('../../runs/tot', import.meta.url).pathname]) { const t = Date.now(), n = dir.split('/').filter(Boolean).pop(); out[n] = ask(read(dir)); console.error(n, JSON.stringify(out[n]), Date.now() - t, 'ms'); }
// "Enough" first: a planet without rivers has nothing to say about them
const LAWS = {
  'hardly a river was there to look at': o => o.rivers < 100, 'water climbs': o => o.climbs > 0, 'the land tells another level than the river has': o => !(o.told < .1),
  'the valley does not run down with its river: more than 5 of 100 banks stand over 3 m above the water': o => o.high > 5, 'banks lie under the water: more than 1 of 100': o => o.under > 1, 'banks are dug away where one stretch of a river becomes the next: more than half of one in 100': o => !(o.dug <= .5),
};
const wrong = Object.entries(out).flatMap(([n, o]) => Object.entries(LAWS).filter(([, f]) => f(o)).map(([say]) => `FAIL ${n}: ${say}`));
console.log(JSON.stringify(out)); if (wrong.length) console.log(wrong.join('\n')); process.exit(wrong.length ? 1 : 0);
