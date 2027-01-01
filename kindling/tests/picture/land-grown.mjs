// Did water shape this land? What eyes found wrong with great rivers seen from orbit, with their mouths, and with level places on mountainsides. Plain Node, no browser.
//   node tests/picture/land-grown.mjs [--only corners,mouths,banks,rims] [recording folder...]          (left out: runs/tot and runs/fake)
//   VIEWER=<folder of another viewer>: the same questions to other code. The land before this was mended fails `mouths` on runs/tot and runs/fake, and `corners` on runs/tot; before rivers opened into the sea `banks` failed everywhere; `rims` it passes: that one only stands guard.
// Mountains like fur and egg-shaped pits have no number here: none was found that tells the old land from the new, one has to look.
// Prints one line of JSON, and a line for all that is worse than allowed (LAWS, at the end).
import fs from 'node:fs'; import zlib from 'node:zlib';
import { createRequire } from 'node:module'; const IMAGE = createRequire(import.meta.url)('./image.js');
/** Along the edge of the water: sharp corners between two stretches that are each as straight as a ruler for `arm` metres. */
function ruled(wet, mpp, arm, I) {
  const { W, H } = wet, on = (x, y) => x >= 0 && y >= 0 && x < W && y < H && wet.a[y * W + x] >= 128, L = Math.round(arm / mpp), out = [], seen = new Uint8Array(W * H), D = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
  for (const g of I.regions(wet, v => v >= 128).list) { if (g.n < 400) continue; let x = -1, y = -1; for (let j = g.y0; j <= g.y1 && x < 0; j++) for (let i = g.x0; i <= g.x1; i++) if (on(i, j)) { x = i; y = j; break; }
    const l = [], x0 = x, y0 = y; let d = 0; for (let n = 0; n < 9000; n++) { if (!seen[y * W + x]) seen[y * W + x] = 1; l.push([x, y]); let k = 0; for (; k < 8; k++) { const q = (d + 5 + k) % 8; if (on(x + D[q][0], y + D[q][1])) { d = q; x += D[q][0]; y += D[q][1]; break; } } if (k === 8 || n > 4 && x === x0 && y === y0) break; }
    for (let i = L; i < l.length - L; i++) { const [c, a, b] = [l[i], l[i - L], l[i + L]]; if ([a, b, c].some(p => p[0] < 6 || p[1] < 6 || p[0] > W - 7 || p[1] > H - 7)) continue; const u = [a[0] - c[0], a[1] - c[1]], v = [b[0] - c[0], b[1] - c[1]], p = Math.hypot(...u), q = Math.hypot(...v); if (p < L * .8 || q < L * .8) continue; const turn = 180 - Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / p / q))) * 180 / Math.PI; if (turn < 60 || turn > 125) continue;
      let bend = 0; for (let k = 1; k < L; k++) { const s = l[i - k], t = l[i + k]; bend = Math.max(bend, Math.abs((s[0] - c[0]) * u[1] - (s[1] - c[1]) * u[0]) / p, Math.abs((t[0] - c[0]) * v[1] - (t[1] - c[1]) * v[0]) / q); } if (bend < 1.6 && !out.some(o => Math.hypot(o.x - c[0], o.y - c[1]) < L)) out.push({ x: c[0], y: c[1], turn }); } }
  return out;
}
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
const { Grid } = await import(at('js/grid.js')), { Land, M, newWater } = await import(at('js/land/index.js')), { lie, cellAt } = await import(at('js/land/shape.js'));
const KM = 300000, DEG = Math.PI / 180, r2 = v => Math.round(v * 100) / 100, unit = v => { const l = Math.hypot(...v); return v.map(e => e / l); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * KM;
const step = (p, d, m) => unit([0, 1, 2].map(i => p[i] + d[i] * m / KM)), where = p => [Math.asin(p[2]) / DEG, Math.atan2(p[1], p[0]) / DEG].map(v => +v.toFixed(2)).join(','), grids = {};
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grids[m.n_face] ||= new Grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } }, { path } = m.land.at(-1), b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  return { G, height, z, down, key: path };
}
const cellDir = (r, c) => [...r.G.xyz.subarray(c * 3, c * 3 + 3)], round = p => { const h = Math.hypot(p[0], p[1]), x = [-p[1] / h, p[0] / h, 0]; return [x, cross(p, x)]; };

const PARTS = {
  /** Two sides of a rectangle: places on the great rivers where 45 km on either side go nearly straight, each along one of the two directions of the map's net, and turn a corner of 60 to 120 degrees. */
  corners(r, L) {
    const R = L.rivers, Q = new Float64Array(8), LEG = 45, o = { km: 0, corners: 0, at: [] };
    for (let q = 0; q < R.n; q++) {
      if (R.main[q] < 0 || R.km2[R.cellOf[q]] < 2500 || R.next[q] >= 0 && R.end[q] === 0) continue; const P = [];       // from where a great river ends up its main stem
      for (let z = q; z >= 0 && R.km2[R.cellOf[z]] > 1200; z = R.main[z]) for (let k = M - 2; k >= 0; k -= 2) { L.along(z, k, Q); P.push([[Q[0], Q[1], Q[2]], R.cellOf[z]]); }
      const s = [0]; for (let i = 1; i < P.length; i++) s.push(s[i - 1] + dist(P[i][0], P[i - 1][0]) / 1000); o.km += s.at(-1) || 0; let last = -1e9;
      for (let i = 0; i < P.length; i++) {
        let a = i, b = i; while (a > 0 && s[i] - s[a] < LEG) a--; while (b < P.length - 1 && s[b] - s[i] < LEG) b++; if (s[i] - s[a] < LEG || s[b] - s[i] < LEG || s[i] - last < LEG) continue; const [p, c] = P[i], u = unit(P[a][0].map((v, e) => v - p[e])), v = unit(P[b][0].map((v, e) => v - p[e])), g = Math.acos(dot(u, v)) / DEG; if (g < 60 || g > 120 || dist(P[a][0], p) < LEG * 850 || dist(P[b][0], p) < LEG * 850) continue;
        const ax = [0, 1, 2, 3].map(k => unit(cellDir(r, r.G.nbr[c * 4 + k]).map((w, e) => w - cellDir(r, c)[e]))), along = w => Math.max(...ax.map(x => dot(x, w))) > Math.cos(18 * DEG); if (!along(u) || !along(v)) continue; last = s[i]; o.corners++; if (o.at.length < 6) o.at.push(where(p));
      }
    }
    o.km = Math.round(o.km); return o;
  },
  /** Fingers of land in the sea with a river down their middle: how far rivers run where the coast, left alone, has sea. */
  mouths(r, L) {
    const R = L.rivers, Q = new Float64Array(8), l = new Float64Array(4), o = { mouths: 0, fingers: 0, km: 0, at: [] };
    for (let q = 0; q < R.n; q++) { if (R.end[q] === 2) o.mouths++; const end = R.end[q] === 2 ? R.mouth[q] : M; let run = 0; for (let u = 0; u <= end; u += .5) { L.along(q, u, Q); lie(L.shape, cellAt(r.G, Q[0], Q[1], Q[2]), Q[0], Q[1], Q[2], 0, l); if (l[0] < 0) run += R.len[q] / M / 2; } if (run < 700) continue; o.fingers++; o.km += run / 1000; if (o.at.length < 6) o.at.push(where([Q[0], Q[1], Q[2]])); }
    o.km = Math.round(o.km); return o;
  },
  /** Banks cut off with a ruler: along the edge of the water, some six half widths round the mouth of every river over 12 m wide, corners between two edges that are each straight for one and two thirds of its half width. The exam asks its pictures in another way (corners in flaws-sabotage.js). */
  banks(r, L) {
    const R = L.rivers, Q = new Float64Array(8), S = 144, PER = 12, o = { mouths: 0, ruled: 0, at: [] }, w = newWater(); for (let q = 0; q < R.n; q++) {
      if (R.end[q] !== 2) continue; L.along(q, R.mouth[q] - .5, Q); if (Q[7] < 6) continue; o.mouths++; const mpp = Q[7] / PER, a = new Uint8Array(S * S); let e = 0; const c = {}; let lo = R.mouth[q] - 1, hi = R.mouth[q]; for (let i = 0; i < 8; i++) { const u = (lo + hi) / 2; L.along(q, u, Q); L.look(Q[0], Q[1], Q[2], 0, null, c); if (c.coast < 0) hi = u; else lo = u; } L.along(q, hi, Q); const at = [Q[0], Q[1], Q[2]], [x, y] = round(at);
      for (let j = 0; j < S; j++) for (let i = 0; i < S; i++, e++) { const d = unit([0, 1, 2].map(k => at[k] + (x[k] * (i - S / 2) - y[k] * (j - S / 2)) * mpp / KM)); L.wet(d[0], d[1], d[2], w); a[e] = w.kind ? 255 : 0; }
      if (ruled({ W: S, H: S, a }, mpp, 20 * mpp, IMAGE).length) { o.ruled++; if (o.at.length < 6) o.at.push(where(at)); }
    }
    return o;
  },
  /** Rings: the edge of a level place for a town, seen as a small crater on a mountainside. Ground that lies higher in at least 7 of 8 directions 500 m off, or lower in as many, by more than 25 m, and turns back within the next 500 m. */
  rims(r, L) {
    const R = L.rivers, o = { places: 0, rings: 0, at: [] }; for (let i = 0; i < R.spot.length; i += 9) { if (R.spotOn[i] >= 0 || !R.spot[i] && !R.spot[i + 1] || L.shape.rough[i / 9] < 150) continue; o.places++; const p = [...R.spot.subarray(i, i + 3)], [x, y] = round(p), H = m => Array.from({ length: 8 }, (_, a) => L.height(...step(p, [0, 1, 2].map(e => x[e] * Math.cos(a * Math.PI / 4) + y[e] * Math.sin(a * Math.PI / 4)), m), 80)), h = L.height(...p, 80), a = H(320), b = H(620), up = a.filter((v, k) => v - h > 20 && b[k] < v - 5).length, low = a.filter((v, k) => h - v > 20 && b[k] > v + 5).length; if (up > 4 || low > 4) { o.rings++; if (o.at.length < 6) o.at.push(where(p)); } }
    return o;
  }
};
const args = process.argv.slice(2), k = args.indexOf('--only'), only = k >= 0 ? args.splice(k, 2)[1].split(',') : Object.keys(PARTS), out = {};
for (const dir of args.length ? args : ['tot', 'fake'].map(n => new URL('../../runs/' + n, import.meta.url).pathname).filter(d => fs.existsSync(d + '/manifest.json'))) { const r = read(dir), L = new Land(r.G, r), o = out[dir.split('/').filter(Boolean).pop()] = {}; for (const p of only) { const t = Date.now(); o[p] = PARTS[p](r, L); console.error(p, JSON.stringify(o[p]), Date.now() - t, 'ms'); } }
const LAWS = {
  corners: { 'great rivers draw two sides of a rectangle: more than one such corner on 5000 km': o => o.corners > o.km / 5000 + 1 },
  mouths: { 'land heaped up in the sea round rivers: more than 5 fingers on 1000 mouths': o => o.fingers > o.mouths * .005 },
  banks: { 'river banks cut off with a ruler where they meet the sea: more than one mouth in 25': o => o.ruled > o.mouths / 25 },
  rims: { 'level places look like craters': o => o.rings > o.places * .02 },
};
const wrong = Object.entries(out).flatMap(([n, o]) => Object.entries(o).flatMap(([p, v]) => Object.entries(LAWS[p] || {}).filter(([, f]) => f(v)).map(([say]) => `FAIL ${n}, ${p}: ${say}`)));
console.log(JSON.stringify(out)); if (wrong.length) console.log(wrong.join('\n')); process.exit(wrong.length ? 1 : 0);
