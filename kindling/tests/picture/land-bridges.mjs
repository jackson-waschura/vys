// Do bridges fit their water, and do roads bend where they come to a town? A brook of 3 m used to have a bridge of 26, and beside towns roads turned hard corners in the open meadow. Plain Node, no browser.
//   node tests/picture/land-bridges.mjs [recording folder...]          (left out: runs/tot)
//   VIEWER=<folder of another viewer>: the same questions to other code. Prints one line of JSON, and a line for all that is worse than allowed (LAWS, at the end).
import fs from 'node:fs'; import zlib from 'node:zlib';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
const { Grid } = await import(at('js/grid.js')), { Land, Roads, seats } = await import(at('js/land/index.js'));
const KM = 300000, DEG = Math.PI / 180, r2 = v => Math.round(v * 100) / 100, unit = v => { const l = Math.hypot(...v); return v.map(e => e / l); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * KM, where = p => [Math.asin(p[2]) / DEG, Math.atan2(p[1], p[0]) / DEG].map(v => +v.toFixed(5)).join(','), grids = {};
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grids[m.n_face] ||= new Grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } }, { path } = m.land.at(-1), b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  return { G, height, z, down, key: path, sites: JSON.parse(fs.readFileSync(dir + '/sites.json')) };
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], bend = (x, p, y) => Math.acos(Math.max(-1, Math.min(1, dot(unit(p.map((e, k) => e - x[k])), unit(y.map((e, k) => e - p[k])))))) / DEG;
function ask(r) {
  const L = new Land(r.G, r), S = seats(r.sites), roads = new Roads(L), live = Object.keys(r.sites).map(Number).filter(u => r.sites[u].ended_step == null && !L.seat(S.get(u)).drowned), dir = u => L.seat(S.get(u)).dir, seen = new Set(), known = new Set(), W = { dir: new Float64Array(3) };
  const o = { ways: 0, bridges: 0, long: 0, longer: 0, low: 0, lowest: 99, wet: 0, km: 0, corners: 0, sharpest: 0, at: {} }, note = (k, p, v) => { const l = o.at[k] ||= []; l.push([where(p), r2(v)]); l.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])); l.length = Math.min(l.length, 8); }, over = [];
  for (const a of live) for (const b of live.filter(b => b !== a).sort((b, c) => dist(dir(a), dir(b)) - dist(dir(a), dir(c))).slice(0, 4)) {
    if (dist(dir(a), dir(b)) > 9e4 || known.has(b + '-' + a)) continue; known.add(a + '-' + b); const w = roads.way(S.get(a), S.get(b)); if (!w) continue; o.ways++;
    const point = s => { let a = 0, b = w.n - 1; while (b - a > 1) { const m = a + b >> 1; if (w.s[m] <= s) a = m; else b = m; } const t = (s - w.s[a]) / (w.s[b] - w.s[a] || 1); return [0, 1, 2].map(k => w.dir[a * 3 + k] + (w.dir[b * 3 + k] - w.dir[a * 3 + k]) * t); };
    for (const c of w.crossings) if (c.kind === 'bridge' && !seen.has(c.id)) {
      // how wide the water is where the bridge goes over, and whether both its ends stand on dry ground
      seen.add(c.id); o.bridges++; const p = m => unit([0, 1, 2].map(k => c.place[k] + c.dir[k] * m / KM)), wide = [-1, 1].map(e => { let m = 0; while (m < 60 && L.water(...p(e * m), W).kind) m += .25; return m; }), more = c.length - wide[0] - wide[1]; over.push(more); if (more > 6 + .25 * (wide[0] + wide[1])) { o.long++; note('long', c.place, c.length); } o.longer = Math.max(o.longer, r2(more));
      for (const e of [-1, 1]) if (L.water(...p(e * c.length / 2), W).kind || W.bank < .8) { o.wet++; note('wet', c.place, W.bank); } o.lowest = Math.min(o.lowest, r2(c.deck - c.level)); if (c.deck - c.level < 1) { o.low++; note('low', c.place, c.deck - c.level); }
    }
    // within 400 m of a town: turns of more than 40 degrees in 16 m
    for (const [from, to] of [[0, Math.min(400, w.length / 2)], [Math.max(w.length / 2, w.length - 400), w.length]]) { let skip = -99; for (let s = from + 9; s < to - 9; s += 2) { o.km += .002; const p = point(s), key = p.map(v => Math.round(v * KM / 6)).join(), g = bend(point(s - 8), p, point(s + 8)); if (g > 40 && s - skip > 20 && !seen.has(key)) { skip = s; for (let e = 0; e < 27; e++) seen.add(p.map((v, k) => Math.round(v * KM / 6) + Math.floor(e / 3 ** k) % 3 - 1).join()); o.corners++; o.sharpest = Math.max(o.sharpest, Math.round(g)); note('corners', p, g); } } }
  }
  o.km = r2(o.km); o.more = r2(over.sort((a, b) => a - b)[over.length >> 1] || 0); return o;
}
const args = process.argv.slice(2), out = {}; for (const dir of args.length ? args : [new URL('../../runs/tot', import.meta.url).pathname]) { const t = Date.now(), n = dir.split('/').filter(Boolean).pop(); out[n] = ask(read(dir)); console.error(n, JSON.stringify(out[n]), Date.now() - t, 'ms'); }
const LAWS = {
  'bridges much longer than their water is wide': o => o.long > 0, 'the end of a bridge stands in the water': o => o.wet > 0, 'a deck less than a metre above the water': o => o.low > 0,
  'hard corners in the roads beside towns': o => o.corners > 0,
};
const wrong = Object.entries(out).flatMap(([n, o]) => Object.entries(LAWS).filter(([, f]) => f(o)).map(([say]) => `FAIL ${n}: ${say}`));
console.log(JSON.stringify(out)); if (wrong.length) console.log(wrong.join('\n')); process.exit(wrong.length ? 1 : 0);
