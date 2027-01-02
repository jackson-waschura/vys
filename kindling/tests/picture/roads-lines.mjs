// The lines of roads: no sharp corner in an open meadow, and no two roads that creep along beside each other for hundreds of metres instead of being one that forks. Plain Node, no browser.
//   node tests/picture/roads-lines.mjs            looks at runs/tot and runs/inv7, whichever is there; VIEWER=<folder of another viewer>: the same questions to other code
// Every line is a true road of that year: the towns that traded, by number. Ends with 1 when something is worse than LAWS allow.
import fs from 'node:fs'; import zlib from 'node:zlib';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href, { Grid } = await import(at('js/grid.js')), { Land, seats, Roads } = await import(at('js/land/index.js')), K = 300000;
const PLACES = { tot: { frame: 370, pairs: '2-35 2-59 3-9 9-33 9-45 9-47 9-79 35-55 35-59' }, inv7: { frame: 400, pairs: '2-32 2-45 32-44 32-45 32-67 32-87 32-106 45-87' } };
const LAWS = { corner: 40, twins: 160 };            // degrees within 16 m, on dry land away from a town's own square; metres that two roads run 5 to 60 m beside each other before they part or meet: more is a fork narrower than some 20 degrees
function read(dir, frame) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), C = G.C, b = (b => { try { return zlib.gunzipSync(b); } catch { return b; } })(fs.readFileSync(dir + '/' + m.land.filter(l => l.frame <= frame).at(-1).path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), f = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += f[c] / 256; } return { land: new Land(G, { height, z, down, key: 'x' }), seat: seats(JSON.parse(fs.readFileSync(dir + '/sites.json'))) };
}
const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) * K, deg = p => [Math.asin(p[2]), Math.atan2(p[1], p[0])].map(v => +(v * 180 / Math.PI).toFixed(5)).join(',');
const on = (w, s) => { s = Math.max(0, Math.min(w.length, s)); let a = 0, b = w.n - 1; while (b - a > 1) { const m = a + b >> 1; if (w.s[m] <= s) a = m; else b = m; } const t = (s - w.s[a]) / (w.s[b] - w.s[a] || 1); return [0, 1, 2].map(k => w.dir[a * 3 + k] * (1 - t) + w.dir[b * 3 + k] * t); };
const wet = (w, s) => { for (let i = 0; i < w.n; i++) if (w.kind[i] === 2 && (w.s[i] > s - 25 && w.s[i] < s + 25 || i + 1 < w.n && w.kind[i + 1] === 2 && w.s[i] <= s && w.s[i + 1] >= s)) return true; return false; };          // near a point at sea, or between two of them: a ship's lane has a point only every few hundred metres
let bad = 0;
for (const [name, { frame, pairs }] of Object.entries(PLACES)) {
  const dir = new URL(`../../runs/${name}`, import.meta.url).pathname; if (!fs.existsSync(dir + '/manifest.json')) { console.log(name, 'is not here'); continue; }
  const { land, seat } = read(dir, frame), R = new Roads(land), S = [], corners = [], seen = new Set(), by = new Map(), cell = 70 / K, key = (x, y, z) => x + ',' + y + ',' + z; let roads = 0;
  for (const p of pairs.split(' ')) {
    const w = R.way(...p.split('-').map(u => seat.get(+u)).sort((a, b) => a - b), 60); if (!w) { console.log(name, p, 'no road'); continue; } roads++;
    for (const q of w.pieces) {
      if (seen.has(q.key)) continue; seen.add(q.key); let worst = 0, place = null;
      for (let s = Math.max(30, q.s); s < Math.min(w.length - 30, q.s + q.len); s += 2) { const a = on(w, s - 8), b = on(w, s), c = on(w, s + 8), x = b.map((e, k) => e - a[k]), y = c.map((e, k) => e - b[k]), g = Math.acos(Math.min(1, (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) / Math.hypot(...x) / Math.hypot(...y))) * 180 / Math.PI; if (g > worst && !wet(w, s)) { worst = g; place = b; } }
      if (worst > 20) corners.push([Math.round(worst), p, deg(place)]);
      for (let s = 0; s < q.len; s += 10) { if (wet(w, q.s + s)) continue; const a = on(w, q.s + s), b = on(w, q.s + s + 3), l = dist(a, b) || 1, h = key(...a.map(e => Math.floor(e / cell))); (by.get(h) || by.set(h, []).get(h)).push(S.length); S.push({ p: a, d: a.map((e, k) => (b[k] - e) * K / l), key: q.key }); }
    }
  }
  const twins = new Map(); S.forEach(e => {
    const [x, y, z] = e.p.map(v => Math.floor(v / cell)), near = new Map(); for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) for (const j of by.get(key(x + a, y + b, z + c)) || []) { const o = S[j]; if (o.key === e.key) continue; const v = o.p.map((q, k) => (q - e.p[k]) * K), l = v[0] * e.d[0] + v[1] * e.d[1] + v[2] * e.d[2]; if (Math.abs(l) > 8 || Math.abs(o.d[0] * e.d[0] + o.d[1] * e.d[1] + o.d[2] * e.d[2]) < .9) continue; const d = Math.sqrt(Math.max(0, v[0] ** 2 + v[1] ** 2 + v[2] ** 2 - l * l)); if (d < (near.get(o.key) ?? 60)) near.set(o.key, d); }
    let d = 60, who = null; for (const [k, v] of near) if (v > 5 && v < d) { d = v; who = k; } if (who) { const k = [e.key, who].sort().join('  '), t = twins.get(k) || { m: 0, p: e.p, from: new Set() }; t.m += 10; t.from.add(e.key); twins.set(k, t); }
  });
  const list = [...twins.values()].map(t => ({ m: t.m / t.from.size, p: deg(t.p) })).filter(t => t.m > 100).sort((a, b) => b.m - a.m), km = S.length / 100, rate = list.reduce((s, t) => s + t.m, 0) / km; corners.sort((a, b) => b[0] - a[0]);
  const say = (law, value, more) => { const f = !(value <= LAWS[law]); if (f) bad++; console.log(`${f ? 'WRONG' : 'right'} ${name} ${law} ${value.toFixed(1)} (at most ${LAWS[law]}) ${more}`); };
  say('corner', corners[0]?.[0] || 0, `${roads} roads, ${km.toFixed(0)} km; sharpest: ${corners.slice(0, 3).map(c => `${c[0]} deg on ${c[1]} at ${c[2]}`).join('; ')}`); say('twins', list[0]?.m || 0, `metres at the longest; ${rate.toFixed(1)} m on a kilometre of road; ${list.slice(0, 3).map(t => `${t.m} m at ${t.p}`).join('; ')}`);
}
process.exit(bad ? 1 : 0);
