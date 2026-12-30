// Do rivers run as water runs? What eyes found wrong with their lines from 50 to 1000 km: two side by side along a coast, hairpins, spokes of a wheel, ruled sticks joined at corners. Plain Node, no browser.
//   node tests/picture/land-rivers.mjs [recording folder...]          (left out: runs/tot, and runs/denokene and runs/inv7 where they are)
//   VIEWER=<folder of another viewer>: the same questions to other code. The land before this was mended fails every one of them on one recording or another.
// Prints one line of JSON, and a line for all that is worse than allowed (LAWS, at the end).
import fs from 'node:fs'; import zlib from 'node:zlib';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
const { Grid } = await import(at('js/grid.js')), { Land, M, seats } = await import(at('js/land/index.js')), { lie, cellAt } = await import(at('js/land/shape.js'));
const KM = 300000, DEG = Math.PI / 180, r2 = v => Math.round(v * 100) / 100, unit = v => { const l = Math.hypot(...v); return v.map(e => e / l); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * KM, where = p => [Math.asin(p[2]) / DEG, Math.atan2(p[1], p[0]) / DEG].map(v => +v.toFixed(2)).join(','), grids = {};
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grids[m.n_face] ||= new Grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } }, { path } = m.land.at(-1), b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  return { G, height, z, down, key: path, sites: JSON.parse(fs.readFileSync(dir + '/sites.json')) };
}
/** Every river from its spring to its mouth, or to the greater one it joins: a point every 200 m or so. */
function stems(L) {
  const R = L.rivers, Q = new Float64Array(8), out = [];
  for (let q = 0; q < R.n; q++) {
    if (R.end[q] === 0) continue; const line = []; let z = q; while (R.main[z] >= 0) { line.push(z); z = R.main[z]; } line.push(z); const P = [], S = { q, P, s: [0], end: R.end[q], into: R.end[q] === 1 ? R.next[q] : -1, of: new Set(line) };
    for (const z of line.reverse()) for (let k = 0; k <= (z === q && R.end[z] === 2 ? R.mouth[z] : M); k += .5) { L.along(z, k, Q, 600); const p = [Q[0], Q[1], Q[2]]; if (P.length) { const d = dist(P.at(-1), p); if (d < 20) continue; S.s.push(S.s.at(-1) + d); } P.push(p); }
    out.push(S);
  }
  return out;
}
function ask(r) {
  const L = new Land(r.G, r), R = L.rivers, all = stems(L), o = { km: 0, beside: 0, hairpins: 0, stars: 0, sticks: 0, corners: 0, shore: 0, town: 0, straight: 0, crossings: R.crossings, at: {} }, note = (k, p, v) => { const l = o.at[k] ||= []; l.push([where(p), r2(v)]); l.sort((a, b) => b[1] - a[1]); l.length = Math.min(l.length, 5); }, l4 = new Float64Array(4);
  const B = 1100 / KM, bin = new Map(), slot = p => (Math.floor(p[0] / B) * 8192 + Math.floor(p[1] / B)) * 8192 + Math.floor(p[2] / B); all.forEach((S, n) => S.P.forEach((p, i) => { const k = slot(p); (bin.get(k) || bin.set(k, []).get(k)).push([n, i]); }));
  all.forEach((S, n) => {
    const { P, s } = S, len = s.at(-1); if (!(len > 1500)) return; o.km += len / 1000; const back = (i, m) => { let a = i; while (a > 0 && s[i] - s[a] < m) a--; return a; }, on = (i, m) => { let b = i; while (b < P.length - 1 && s[b] - s[i] < m) b++; return b; };
    let run = 0, hair = -1e9, stick = -1e9, turn = -1e9;
    for (let i = 0; i < P.length; i++) {
      // another river at the same side for kilometres, less than 700 m off. Where the two are about to meet it must be so
      const p = P[i], u = unit(P[on(i, 400)].map((v, e) => v - P[back(i, 400)][e])); let near = false; for (let c = 0; c < 27 && !near; c++) for (const [m, j] of bin.get(slot([p[0] + (c % 3 - 1) * B, p[1] + ((c / 3 | 0) % 3 - 1) * B, p[2] + ((c / 9 | 0) - 1) * B])) || []) {
        const T = all[m]; if (m === n || dist(T.P[j], p) > 700) continue; if (S.into >= 0 && T.of.has(S.into) && len - s[i] < 2500 || T.into >= 0 && S.of.has(T.into) && T.s.at(-1) - T.s[j] < 2500) continue;
        const v = unit(T.P[Math.min(T.P.length - 1, j + 2)].map((v, e) => v - T.P[Math.max(0, j - 2)][e])); if (Math.abs(dot(u, v)) > .87) { near = true; break; }
      }
      const d = i ? s[i] - s[i - 1] : 0; if (near) run += d; if (!near || i === P.length - 1) { if (run > 3000) { o.beside += run / 1000; note('beside', p, run / 1000); } run = 0; }
      // there and back again: 6 km of water that come no further than 1.5
      { const a = back(i, 3000), b = on(i, 3000); if (s[i] - s[a] >= 3000 && s[b] - s[i] >= 3000 && dist(P[a], P[b]) < 1500 && s[i] - hair > 6000) { hair = s[i]; o.hairpins++; note('hairpins', p, dist(P[a], P[b]) / 1000); } }
      // a stick: 3 km ruled, in open country. A corner: ruled for more than a kilometre on both sides and turned within half of one
      lie(L.shape, cellAt(r.G, ...p), ...p, 900, l4); const a = back(i, 1500), b = on(i, 1500); if (s[i] - s[a] >= 1500 && s[b] - s[i] >= 1500) {
        const w = unit(P[b].map((v, e) => v - P[a][e])); let m = 0; for (let e = a; e <= b; e++) { const x = P[e].map((v, k) => v - P[a][k]), k = dot(x, w); m = Math.max(m, Math.sqrt(Math.max(0, dot(x, x) - k * k)) * KM); } if (m < 45 && l4[3] < 200) { o.sticks += d / 1000; if (s[i] - stick > 3000) { stick = s[i]; note('sticks', p, 45 - m); } }
        const flat = (a, b) => { const w = unit(P[b].map((v, e) => v - P[a][e])); let m = 0; for (let e = a; e <= b; e++) { const x = P[e].map((v, k) => v - P[a][k]), k = dot(x, w); m = Math.max(m, Math.sqrt(Math.max(0, dot(x, x) - k * k)) * KM); } return m; }, x = back(i, 250), y = on(i, 250), g = Math.acos(Math.max(-1, Math.min(1, dot(unit(P[x].map((v, e) => v - P[a][e])), unit(P[b].map((v, e) => v - P[y][e])))))) / DEG; if (g > 40 && s[i] - turn > 1000 && flat(a, x) < 18 && flat(y, b) < 18) { turn = s[i]; o.corners++; note('corners', p, g); }
      }
    }
    // the way beside the sea before the mouth
    if (S.end === 2) { let first = -1; for (let i = 0; i < P.length; i += 2) { const p = P[i]; lie(L.shape, cellAt(r.G, ...p), ...p, 900, l4); if (l4[0] < .5) { if (first < 0) first = i; } else first = -1; } if (first >= 0) { const w = (len - s[first]) / 1000; if (w > 9) { o.shore++; note('shore', P[first], w); } } }
    // spokes: three side streams or more come in within a kilometre
    const joins = all.filter(T => T.into >= 0 && S.of.has(T.into)).map(T => { const e = T.P.at(-1); let j = 0, d = 1e9; for (let i = 0; i < P.length; i++) { const x = dist(P[i], e); if (x < d) { d = x; j = i; } } return s[j]; }).sort((a, b) => a - b); for (let i = 2; i < joins.length; i++) if (joins[i] - joins[i - 2] < 1000) { o.stars++; let j = 0; while (s[j] < joins[i]) j++; note('stars', P[j], joins[i] - joins[i - 2]); i += 2; }
  });
  // ruled lines beside towns: how much of the river within 1.2 km of the seat stays within 2 m of a straight line
  const S = seats(r.sites), Q = new Float64Array(8), most = []; for (const u of Object.keys(r.sites)) { const w = L.seat(S.get(+u)); if (!w || w.reach < 0) continue; const P = []; for (let m = -1200; m <= 1200; m += 25) { const k = w.u + m / R.len[w.reach] * M; if (k < 0 || k > M) continue; L.along(w.reach, k, Q); P.push([Q[0], Q[1], Q[2]]); } let best = 0; for (let a = 0; a < P.length; a++) for (let b = a + 4; b < P.length; b++) { const w = unit(P[b].map((v, e) => v - P[a][e])), d = dist(P[a], P[b]); if (d <= best) continue; let ok = true; for (let e = a; e <= b && ok; e++) { const x = P[e].map((v, k) => v - P[a][k]), k = dot(x, w); ok = Math.sqrt(Math.max(0, dot(x, x) - k * k)) * KM < 2; } if (ok) best = d; else break; } most.push(best); if (best > 450) { o.town++; note('town', P[P.length >> 1], best); } }
  most.sort((a, b) => a - b); o.straight = Math.round(most[most.length >> 1] || 0); o.towns = most.length; for (const k of ['km', 'beside', 'sticks']) o[k] = Math.round(o[k]); return o;
}
const args = process.argv.slice(2), out = {}; for (const dir of args.length ? args : ['tot', 'denokene', 'inv7'].map(n => new URL('../../runs/' + n, import.meta.url).pathname).filter(d => fs.existsSync(d + '/manifest.json'))) { const t = Date.now(), n = dir.split('/').filter(Boolean).pop(); out[n] = ask(read(dir)); console.error(n, JSON.stringify(out[n]), Date.now() - t, 'ms'); }
const LAWS = {
  'rivers cross': o => o.crossings > 0, 'a river that turns and runs back beside itself': o => o.hairpins > 0,
  'spokes of a wheel: three streams come in at one place': o => o.stars > 2 + o.km * 2e-5, 'rivers ruled for 3 km in open country: more than 3 m of each km': o => o.sticks > o.km * .003,
  'corners between ruled pieces: more than 3.5 on 1000 km': o => o.corners > o.km * .0035, 'rivers beside each other for kilometres: more than 5 m of each km': o => o.beside > o.km * .005,
};
const wrong = Object.entries(out).flatMap(([n, o]) => Object.entries(LAWS).filter(([, f]) => f(o)).map(([say]) => `FAIL ${n}: ${say}`));
console.log(JSON.stringify(out)); if (wrong.length) console.log(wrong.join('\n')); process.exit(wrong.length ? 1 : 0);
