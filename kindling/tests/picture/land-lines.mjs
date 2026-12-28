// Does the land look like land, or like the net of cells it was worked out on? What eyes found in the lines of rivers, ridges, lakes and roads. Plain Node, no browser.
//   node tests/picture/land-lines.mjs [--only net,ridges,springs,lines,lakes,roads] [recording folder...]          (left out: runs/tot)
//   VIEWER=<folder of another viewer>: the same questions to other code. The land before this was mended fails every one of them.
// Prints one line of JSON, and a line for all that is worse than allowed (LAWS, at the end).
import fs from 'node:fs'; import zlib from 'node:zlib';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
const { Grid } = await import(at('js/grid.js')), { Land, newWater, seats, Roads, M } = await import(at('js/land/index.js')), { hash } = await import(at('js/land/noise.js'));
const KM = 300000, DEG = Math.PI / 180, N = M + 1, r2 = v => Math.round(v * 100) / 100, unit = v => { const l = Math.hypot(...v); return v.map(e => e / l); }, dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * KM, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const step = (p, d, m) => unit([0, 1, 2].map(i => p[i] + d[i] * m / KM)), where = p => [Math.asin(p[2]) / DEG, Math.atan2(p[1], p[0]) / DEG].map(v => +v.toFixed(4)).join(','), grids = {};
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grids[m.n_face] ||= new Grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } }, { path } = m.land.at(-1), b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  return { G, height, z, down, key: path, sites: JSON.parse(fs.readFileSync(dir + '/sites.json')) };
}
const cellDir = (r, c) => [...r.G.xyz.subarray(c * 3, c * 3 + 3)], axes = (r, c) => { const p = cellDir(r, c), x = unit(cellDir(r, r.G.nbr[c * 4]).map((v, e) => v - p[e])); return [p, x, cross(p, x)]; };
const course = (R, r, k) => { const o = (r * (M + 3) + k + 1) * 3; return [R.pts[o], R.pts[o + 1], R.pts[o + 2]]; };

const PARTS = {
  /** Do rivers run along the net of cells? By chance a third of their length lies within 15 degrees of one of its two directions. And how do side streams come in: square, or leaning down the river? */
  net(r, L) {
    const R = L.rivers; let on = 0, all = 0, square = 0, sides = 0;
    for (let q = 0; q < R.n; q++) {
      const c = R.cellOf[q], p = cellDir(r, c), ax = [0, 1, 2, 3].map(k => unit(cellDir(r, r.G.nbr[c * 4 + k]).map((v, e) => v - p[e])));
      for (let k = 0; k < M; k += 6) { const a = course(R, q, k), b = course(R, q, k + 6), u = unit(b.map((v, e) => v - a[e])), w = dist(a, b); all += w; if (Math.max(...ax.map(x => dot(x, u))) > Math.cos(15 * DEG)) on += w; }
      if (R.end[q] === 1) { const z = R.next[q], u = unit(course(R, q, M - 8).map((v, e) => v - course(R, q, M)[e])), j = Math.round(R.join[q]), m = R.main[z], v = unit(course(R, z, Math.min(M, j + 8)).map((v, e) => v - (m >= 0 ? course(R, m, M - 8) : course(R, z, 0))[e])), g = Math.acos(Math.max(-1, Math.min(1, -dot(u, v)))) / DEG; sides++; if (g > 72) square++; }
    }
    return { along: r2(on / all), square: r2(square / sides), sides, crossings: R.crossings };
  },
  /** Is mountain country corrugated iron: does the same height come again after every cell? How alike heights are one cell apart along the net, less how alike they are half a cell apart: about 0 where one ridge
   *  after the other stands on the net, well below where great valleys and their spurs differ. The roughest country only. */
  ridges(r, L) {
    const S = L.shape, pick = Array.from({ length: r.G.C }, (_, c) => c).filter(c => r.height[c] > 150 && [0, 1, 2, 3].every(q => r.height[r.G.nbr[c * 4 + q]] > 60)).sort((a, b) => S.rough[b] - S.rough[a]).slice(0, 500), n = 64, w = 16; let sum = 0, all = 0;
    for (const c of pick) { const [p, x, y] = axes(r, c); for (const d of [x, y]) { const h = Array.from({ length: n + 1 }, (_, i) => L.height(...step(p, d, (i / n - .5) * 4 * S.cellM), 1500)), s = h.map((_, i) => { let t = 0, k = 0; for (let e = Math.max(0, i - w); e <= Math.min(n, i + w); e++) { t += h[e]; k++; } return h[i] - t / k; }), v = s.reduce((a, e) => a + e * e, 0), like = lag => { let t = 0; for (let i = 0; i + lag <= n; i++) t += s[i] * s[i + lag]; return t * (n + 1) / (n + 1 - lag) / v; }; sum += like(16) - like(8); all++; } }
    return { again: r2(sum / all) };
  },
  /** Does a river begin in a trench, or behind a cliff? Metres that the ground 60 and 200 m beside the first and the third hundredth of small rivers stands above the water; and how wide the valley's say is there against further down. */
  springs(r, L) {
    const R = L.rivers, Q = new Float64Array(8); let steps = 0; const deep = [], late = [], wide = [], stride = R.data.length / (R.n * N);
    for (let q = 0; q < R.n; q += 5) { if (R.main[q] >= 0 || L.shape.rough[R.cellOf[q]] < 80) continue; const side = u => { L.along(q, u, Q); const p = [Q[0], Q[1], Q[2]], n = cross(p, [Q[3], Q[4], Q[5]]); let h = 0; for (const m of [-200, -60, 60, 200]) h += Math.max(0, L.height(...step(p, n, m)) - Q[6]) / 4; return h; }; for (const u of [.02, 1, 2, 3, 5, 8]) { L.along(q, u, Q); const p = [Q[0], Q[1], Q[2]], n = cross(p, [Q[3], Q[4], Q[5]]); let was = null; for (let m = -1500; m <= 1500; m += 25) { const h = L.height(...step(p, n, m)); if (was !== null && Math.abs(h - was) > 40 && Math.abs(L.height(...step(p, n, m - 12.5)) - h) > 36) steps++; was = h; } } deep.push(side(.3)); late.push(side(9)); wide.push(R.data[q * N * stride + 3] / R.data[(q * N + 12) * stride + 3]); }
    const mid = l => l.sort((a, b) => a - b)[l.length >> 1]; return { deep: r2(mid(deep)), steps, worst: r2(deep[Math.floor(deep.length * .9)]), later: r2(mid(late)), wide: r2(mid(wide)), looked: deep.length };
  },
  /** Lines as drawn: teeth, where one swings to and fro by more than a third of a pixel within some 14 pixels; and side streams that run on over the water of a greater river although they are no more than a line. */
  lines(r, L) {
    const R = L.rivers, o = { metres: 0, teeth: 0, sides: 0, over: 0 }, big = Array.from({ length: R.n }, (_, q) => q).filter(q => R.end[q] === 1 && R.half[R.next[q] * N + 6] > 9).slice(0, 70), Q = new Float64Array(8); let len = 0;
    for (const q of big) for (const level of [8, 9, 10, 11]) {
      const e = course(R, q, M - 3), F = r.G, f = faceOf(e), W = 2 ** level, i = Math.min(W - 1, Math.floor((f.a + 1) / 2 * W)), j = Math.min(W - 1, Math.floor((f.b + 1) / 2 * W)), t = L.tile(f.f, level, i, j, 32), { start, reach, dir, data } = t.rivers, px = t.scale / 3;
      for (let k = 0; k < reach.length; k++) {
        const P = []; for (let p = start[k]; p < start[k + 1]; p++) P.push([dir[p * 3], dir[p * 3 + 1], dir[p * 3 + 2]]); let turn = 0, since = 1e9, off = 0; for (let p = 1; p < P.length; p++) len += dist(P[p], P[p - 1]) / px;
        for (let p = 1; p < P.length - 1; p++) { const a = P[p - 1], b = P[p], c = P[p + 1], ab = dist(a, b), bc = dist(b, c); since += ab / px; if (ab < px * .3 || bc < px * .3) continue; const g = dot(cross(b.map((v, i) => v - a[i]), c.map((v, i) => v - b[i])), b) * KM * KM / ab / bc; if (Math.abs(g) < .22) continue; if (turn && Math.sign(g) !== turn && since < 7) o.teeth++; turn = Math.sign(g); since = 0; }
        const id = reach[k], z = R.next[id]; if (R.end[id] !== 1 || R.half[id * N + M] > t.scale * .3 || R.half[z * N + 6] < t.scale * .35 || data[(start[k + 1] - 1) * 4 + 3] < M - 3) continue; o.sides++; const p = P.at(-1); let d = 1e9; for (let u = -40; u <= 40; u++) { L.along(z, Math.max(0, Math.min(M, R.join[id] + u / 20)), Q); d = Math.min(d, dist(p, [Q[0], Q[1], Q[2]])); } if (d < R.half[z * N + 6] * .55) o.over++;
      }
    }
    o.teeth = r2(o.teeth / len * 1000); o.over = r2(o.over / o.sides); delete o.metres; return o;
  },
  /** Is a lake one water? Around every lake, on a net of points a fortieth of its size apart: what lies lower than its water, without being joined to it. */
  lakes(r, L) {
    const K = L.rivers.lakes, o = { lakes: 0, puddles: 0, low: 0, at: null }, n = 120, w = newWater();
    for (let i = 0; i < K.length && o.lakes < 24; i += 5) {
      if (hash(i, 3) < .3 && K.length > 200) continue; const p = [K[i], K[i + 1], K[i + 2]], x = unit(cross(p, [.3, .5, .81])), y = cross(p, x), s = K[i + 3] * KM * 3 / n, wet = new Uint8Array(n * n); o.lakes++;
      for (let v = 0; v < n; v++) for (let u = 0; u < n; u++) { const q = step(step(p, x, (u - n / 2) * s), y, (v - n / 2) * s), a = step(step(p, x, (u - n / 2) * s * 9), y, (v - n / 2) * s * 9); if (!(u % 3) && !(v % 3) && L.height(...a) < 0 && L.water(...a, w).kind === '') { o.low++; o.at ||= where(a); } L.water(...q, w); if (w.kind === 'lake' || w.kind === '' && w.level === K[i + 4] && w.bank > 60 && w.height < K[i + 4] - .3 && w.bank < K[i + 3] * KM * .3) wet[v * n + u] = 1; }
      const go = []; for (let c = 0; c < n * n; c++) if (wet[c] && (c < n * 3 || c >= n * (n - 3) || c % n < 3 || c % n > n - 4)) { go.push(c); wet[c] = 2; }          // (another lake's edge)
      for (let k = 0; k < K.length; k += 5) { const d = [K[k] - p[0], K[k + 1] - p[1], K[k + 2] - p[2]], u = Math.round(dot(d, x) * KM / s + n / 2), v = Math.round(dot(d, y) * KM / s + n / 2); if (Math.hypot(...d) < .1 && u >= 0 && v >= 0 && u < n && v < n) { go.push(v * n + u); wet[v * n + u] = 2; } } while (go.length) { const c = go.pop(); for (let e = 0; e < 25; e++) { const d = e % 5 - 2 + ((e / 5 | 0) - 2) * n; if (wet[c + d] === 1) { wet[c + d] = 2; go.push(c + d); } } } let left = 0; for (let c = 0; c < n * n; c++) if (wet[c] === 1) left++; if (left > 2) { o.puddles++; o.at ||= where(p); }
    }
    return o;
  },
  /** Country roads between every town and those near it: corners, looked at from as far off as eyes do (over 40 m and over 160 m to each side), with nothing there to go round and no town within 200 m (there the bridge often stands beside the market); and what no cart could climb. */
  roads(r, L) {
    const inTown = p => live.some(u => dist(p, seat(u).dir) < 200), S = seats(r.sites), roads = new Roads(L), live = Object.keys(r.sites).filter(u => r.sites[u].ended_step == null).map(Number), seat = u => L.seat(S.get(u)), far = (a, b) => dist(seat(a).dir, seat(b).dir), pairs = new Map(), o = { ways: 0, km: 0, corners: 0, sticks: 0, steep: 0, cliff: 0, worst: 0, at: {} }, known = new Set(), note = (k, p, v) => { const l = o.at[k] ||= []; const q = l.find(e => dist(e[2], p) < 600); if (q) { if (v > q[0]) { q[0] = v; q[1] = where(p); } } else l.push([v, where(p), p]); l.sort((a, b) => b[0] - a[0]); l.length = Math.min(l.length, 5); };
    for (const a of live) live.filter(b => b !== a && !seat(b).drowned && !seat(a).drowned).sort((b, c) => far(a, b) - far(a, c)).slice(0, 4).forEach(b => far(a, b) < 9e4 && pairs.set(Math.min(a, b) + '-' + Math.max(a, b), [a, b]));
    for (const [a, b] of pairs.values()) {
      const w = roads.way(S.get(a), S.get(b)); if (!w) continue; o.ways++; const P = [], U = [], K = [], G = 10; for (let s = 0, i = 1; s < w.length; s += G) { while (i < w.n - 1 && w.s[i] < s) i++; const t = (s - w.s[i - 1]) / (w.s[i] - w.s[i - 1] || 1); P.push([0, 1, 2].map(e => w.dir[i * 3 - 3 + e] + (w.dir[i * 3 + e] - w.dir[i * 3 - 3 + e]) * t)); U.push(w.up[i - 1] + (w.up[i] - w.up[i - 1]) * t); K.push(Math.max(w.kind[i], w.kind[i - 1]) + 4 * w.pieces.findIndex(q => s < q.s + q.len)); }
      const turn = (i, k) => { const u = unit(P[i].map((v, e) => v - P[i - k][e])), v = unit(P[i + k].map((x, e) => x - P[i][e])); return Math.acos(Math.min(1, dot(u, v))) / DEG; }, wide = P.map((_, i) => i >= 16 && i < P.length - 16 ? turn(i, 16) : 0), tight = P.map((_, i) => i >= 4 && i < P.length - 4 ? turn(i, 4) : 0);
      for (let i = 1; i < P.length; i++) {
        if ((K[i] & 3) === 2 || (K[i - 1] & 3) === 2 || K[i] < 0) continue; const key = w.pieces[K[i] >> 2].key + '/' + Math.round((i * G - w.pieces[K[i] >> 2].s) / G); if (known.has(key)) continue; known.add(key); o.km += G / 1000; const g = Math.abs(U[i] - U[i - 1]) / G; if (g > .3 && (K[i] & 3) !== 1) { o.steep += G; if (g > .4) o.cliff += G; o.worst = Math.max(o.worst, r2(g)); note('steep', P[i], r2(g)); }
        const top = (l, n) => { for (let e = Math.max(0, i - n); e <= Math.min(l.length - 1, i + n); e++) if (l[e] > l[i] || l[e] === l[i] && e < i) return false; return true; }, calm = n => { for (let e = Math.max(0, i - n); e <= Math.min(K.length - 1, i + n); e++) if ((K[e] & 3) === 2) return false; return true; };
        if (tight[i] > 38 && top(tight, 6) && calm(5) && !inTown(P[i])) { o.corners++; note('corners', P[i], Math.round(tight[i])); }
        // a stick: hundreds of metres ruled straight on both sides of a corner of more than 35 degrees
        if (wide[i] > 35 && top(wide, 20) && calm(20) && !inTown(P[i]) && i >= 40 && i < P.length - 40) { const flat = (a, b) => { const u = unit(P[b].map((v, e) => v - P[a][e])); let m = 0; for (let e = a; e <= b; e++) { const x = P[e].map((v, k) => v - P[a][k]), k = dot(x, u); m = Math.max(m, Math.sqrt(Math.max(0, dot(x, x) - k * k)) * KM); } return m; }; if (flat(i - 40, i - 10) < 3 && flat(i + 10, i + 40) < 3) { o.sticks++; note('sticks', P[i], Math.round(wide[i])); } }
      }
    }
    o.km = Math.round(o.km); for (const k in o.at) o.at[k] = o.at[k].map(e => e.slice(0, 2)); return o;
  }
};
const { faceCoords } = await import(at('js/grid.js')), faceOf = p => faceCoords(p[0], p[1], p[2]);
const args = process.argv.slice(2), k = args.indexOf('--only'), only = k >= 0 ? args.splice(k, 2)[1].split(',') : Object.keys(PARTS), out = {};
for (const dir of args.length ? args : [new URL('../../runs/tot', import.meta.url).pathname]) { const r = read(dir), L = new Land(r.G, r), o = out[dir.split('/').filter(Boolean).pop()] = {}; for (const p of only) { const t = Date.now(); o[p] = PARTS[p](r, L); console.error(p, JSON.stringify(o[p]).slice(0, 1200), Date.now() - t, 'ms'); } }
const LAWS = {
  net: { 'rivers run along the net of cells: more than 44 % of their length within 15 degrees of it (33 by chance)': o => o.along > .44, 'more than 27 % of side streams come in at a right angle': o => o.square > .27, 'rivers cross': o => o.crossings > 0 },
  ridges: { 'mountain country is corrugated: the same height comes again after every cell': o => o.again > -.25 },
  springs: { 'small rivers begin in a trench, on average more than 3.5 m below the ground beside them': o => o.deep > 3.5, 'cliffs beside springs': o => o.steps > o.looked * .08 },
  lines: { 'thin rivers are drawn with teeth: more than 0.6 on 1000 pixels': o => o.teeth > .6, 'side streams run on over the water of the greater river': o => o.over > .05 },
  lakes: { 'puddles beside a lake, or land below the sea': o => o.puddles > 0 || o.low > 0 },
  roads: { 'hard corners in open country: more than 5 on 100 km': o => o.corners > o.km * .05, 'straight sticks joined at corners: more than 2 on 100 km': o => o.sticks > o.km * .02, 'more than 0.25 % of the roads climbs more than 4 in 10': o => o.cliff > o.km * 2.5, 'steeper than 8 in 10': o => o.worst > .8 },
};
const wrong = Object.entries(out).flatMap(([n, o]) => Object.entries(o).flatMap(([p, v]) => Object.entries(LAWS[p] || {}).filter(([, f]) => f(v)).map(([say]) => `FAIL ${n}, ${p}: ${say}`)));
console.log(JSON.stringify(out)); if (wrong.length) console.log(wrong.join('\n')); process.exit(wrong.length ? 1 : 0);
