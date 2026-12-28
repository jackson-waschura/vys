// Ground and rivers without a browser: which squares and stretches of river the globe would draw, against where the land has its water.
//   node tests/picture/globe.mjs [recording ...]      ends with a code other than 0 when something is wrong. SQUARES=<another layers/squares.js> asks other code.
import fs from 'node:fs'; import zlib from 'node:zlib'; import path from 'node:path'; import { registerHooks } from 'node:module';
const root = path.resolve(import.meta.dirname, '../..'), url = f => new URL('file://' + path.resolve(root, f)), vendor = url('viewer/vendor/three.module.js').href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
const home = url(process.env.SQUARES || 'viewer/js/layers/squares.js'), S = await import(home), { Grid, dirs } = await import(new URL('../grid.js', home)), { Land, seats, newWater } = await import(new URL('../land/index.js', home));
const { Squares, N, DEEPEST, spacing, shoreline } = S, PT = S.PT || 3, R_M = 300000, K = 1 / R_M; let bad = 0; const say = (ok, what) => { if (!ok) bad++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function open(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), C = G.C; let b = fs.readFileSync(`${dir}/${m.land[m.land.length - 1].path}`); if (b[0] === 0x1f) b = zlib.gunzipSync(b);
  const a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), low = new Uint8Array(a, 5 * C, C); void low; if (to.every(v => v <= 4)) down = Int32Array.from(to, (q, c) => q < 4 ? G.nbr[c * 4 + q] : -1); }
  let sites = {}; try { sites = JSON.parse(fs.readFileSync(dir + '/sites.json')); } catch { /* none */ }
  return { G, land: new Land(G, { height, z: Float32Array.from(height), down, key: dir }), sites };
}
/** What the layer asks of a LandSource, answered at once. */
const source = (G, land) => ({ grid: G, now: land, early: Promise.resolve(null), on(f) { queueMicrotask(() => f(land, null)); return () => {}; }, touched: () => true, forget() {}, tile: (f, l, i, j, n) => Promise.resolve(land.tile(f, l, i, j, n)) });

/** Looking straight down on `d` from km: the picture's planes, as layers/globe.js has them. */
async function look(sq, land, d, km, W = 412, H = 800) {
  const up = Math.max(0, land.height(...d)), r = 1 + up * 2 * K, eye = r + km * 1000 * K, E = { x: d[0] * eye, y: d[1] * eye, z: d[2] * eye }, right = unit(cross([.31, .2, .93], d)), top = cross(d, right), ty = Math.tan(19 * Math.PI / 180), tx = ty * W / H, back = d;
  const plane = (x, y, z) => { const l = Math.hypot(x, y, z); return [0, 1, 2].map(i => (right[i] * x + top[i] * y - back[i] * z) / l); }, planes = [plane(1, 0, tx), plane(-1, 0, tx), plane(0, 1, ty), plane(0, -1, ty), plane(0, 0, 1)], reach = Math.acos(1 / eye) + .002;
  const see = (x, y, z, r, c, half, hi, C, slack) => { const a = dot(c, [E.x, E.y, E.z]) / eye; if (Math.acos(Math.min(1, a)) - half > reach + (hi > 1 ? Math.acos(1 / hi) : 0)) return false; for (const p of planes) { if (p[0] * x + p[1] * y + p[2] * z < -r) return false; if (C && Math.max(...[0, 3, 6, 9].map(o => p[0] * C[o] + p[1] * C[o + 1] + p[2] * C[o + 2])) < -slack) return false; } return true; };
  const near = new Float64Array(DEEPEST + 1), px = 2 * ty / H; for (let l = 0; l <= DEEPEST; l++) near[l] = spacing(l) * K / (3.4 * px); near[DEEPEST] = 0;
  for (let i = 0; i < 60; i++) { sq.choose(E, see, near, .1, true); await new Promise(ok => setTimeout(ok, 0)); sq.take(400); if (i > 3 && !sq.missing && !sq.come.length) break; } sq.choose(E, see, near, .1, true);
  const at = (x, y) => { const v = [0, 1, 2].map(i => right[i] * (x / W * 2 - 1) * tx + top[i] * (1 - y / H * 2) * ty - back[i]), b = E.x * v[0] + E.y * v[1] + E.z * v[2], vv = dot(v, v); let g = r, d = null; for (let i = 0; i < 6; i++) { const q = b * b - vv * (eye * eye - g * g); if (q < 0) return null; const s = (-b - Math.sqrt(q)) / vv; d = unit([E.x + v[0] * s, E.y + v[1] * s, E.z + v[2] * s]); g = 1 + Math.max(0, land.height(...d)) * 2 * K; } return d; };          // where the pixel's ray meets the ground, hills and all
  return { at, W, H, E };
}
/** Is a direction inside one of the drawn squares? */
function covered(sq, d) { const { faceCoords } = look, q = faceCoords(...d); for (let k = 0; k < sq.count; k++) { const t = sq.list[k], o = k * S.INFO * 4, I = sq.info; if (t.face !== q.f) continue; const a = I[o + 12], b = I[o + 13], s = I[o + 14], e = 1e-6; if (q.a >= a - e && q.a <= a + s + e && q.b >= b - e && q.b <= b + s + e) return true; } return false; }
{ const g = await import(new URL('../grid.js', home)); look.faceCoords = g.faceCoords; }
/** Metres by which a direction lies inside the water of a drawn stretch of river; below 0 outside. */
function wetBy(sq, d) { let best = -1e9; const R = sq.R, L = PT * 4; for (let k = 0; k < sq.segs; k++) { const p = sq.seg[k * 2], t = sq.list[sq.seg[k * 2 + 1]], P = [0, 1].map(e => unit([0, 1, 2].map(i => R[(p + e) * L + i] + t.c[i]))), a = P[0].map((v, i) => (v - d[i]) * R_M), b = P[1].map((v, i) => (v - P[0][i]) * R_M), l2 = dot(b, b) || 1, s = Math.max(0, Math.min(1, -dot(a, b) / l2)), h = R[p * L + 3] + (R[(p + 1) * L + 3] - R[p * L + 3]) * s; best = Math.max(best, h - Math.hypot(...a.map((v, i) => v + b[i] * s))); } return best; }

const recs = process.argv.slice(2).length ? process.argv.slice(2) : ['tot', 'fake', 'khumavel'].map(r => path.join(root, 'runs', r)); let first = true;
for (const dir of recs) {
  if (!fs.existsSync(dir + '/manifest.json')) continue; const { G, land, sites } = open(dir), name = path.basename(dir), numbers = [...seats(sites).values()], sq = new Squares(source(G, land), { slots: 1200, points: 160, towns: () => numbers }); await new Promise(ok => setTimeout(ok, 0)); sq.take(400); await new Promise(ok => setTimeout(ok, 0)); sq.take(400);
  if (first) {                                                    // the grid of squares is the same on every planet
    first = false; let holes = 0, looks = 0, where = ''; for (const c of [[1, 1, 1], [-1, 1, 1], [1, -1, -1], [1, .02, 1]]) for (const km of [99.8, 18, 5.76, 1.84, 1.04, .25]) { const v = await look(sq, land, unit(c), km); looks++; let n = 0; for (let y = 1; y < v.H; y += 7) for (const x of [.5, 3, 8, 14, v.W - 14, v.W - 8, v.W - 3, v.W - .5]) { const d = v.at(x, y); if (d && !covered(sq, d)) n++; } for (let x = 1; x < v.W; x += 7) for (const y of [.5, 5, v.H - 5, v.H - .5]) { const d = v.at(x, y); if (d && !covered(sq, d)) n++; } if (n) { holes += n; where = `${km} km over ${c}`; } }
    say(!holes, `no holes at the picture's edge near the corners of the cube: ${holes} spots without ground in ${looks} pictures ${where}`);
    // the pen line of the shore belongs to the shore alone: in no triangle beside it may the way to the shore, told by its slope, come near nothing
    let ghosts = 0, tris = 0; const m = N + 3; for (let c = 0; c < G.C && tris < 40000; c += 7) { const o = c * 3, h = land.height(G.xyz[o], G.xyz[o + 1], G.xyz[o + 2]), nb = G.nbr[c * 4]; if (h > 0 === land.height(G.xyz[nb * 3], G.xyz[nb * 3 + 1], G.xyz[nb * 3 + 2]) > 0) continue; const f = look.faceCoords(G.xyz[o], G.xyz[o + 1], G.xyz[o + 2]), l = 6, L = 2 ** l, i = Math.floor((f.a + 1) / 2 * L), j = Math.floor((f.b + 1) / 2 * L), q = land.tile(f.f, l, i, j, N), v = k => shoreline(q.h, q.coast, k, 2 * G.n / L / N);
      for (let y = 1; y <= N; y++) for (let x = 1; x <= N; x++) { const k = y * m + x, a = v(k), b = v(k + 1), d = v(k + m); if (a < 0 !== b < 0 || a < 0 !== d < 0) continue; if (a > 0) continue; tris++; const slope = Math.hypot(b - a, d - a); if (slope > 1e-3 && Math.min(-a, -b, -d) / slope < .16) { const e = v(k + m + 1), w = [k - 1, k - m, k - m + 1, k + m - 1].map(v); if (e < 0 && w.every(z => z < 0)) ghosts++; } } }
    say(ghosts / tris < .002, `no second line beside the shore: ${ghosts} of ${tris} triangles would draw one`);
  }
  // a shore has no teeth: the slope that shades the land is no steeper at a point in the water than at the land beside it
  { const { DataUtils } = await import('three'), G1 = N + 1, f = DataUtils.fromHalfFloat; let teeth = 0, n = 0; for (const t of sq.map.values()) { const o = t.slot * G1 * G1 * 4, s = (x, y) => { const k = o + (y * G1 + x) * 4; return Math.hypot(f(sq.A[k]), f(sq.A[k + 1])); }, sea = (x, y) => sq.P[o + (y * G1 + x) * 4 + 3] % 4096 >= 2045; for (let y = 1; y < N; y++) for (let x = 1; x < N; x++) { if (!sea(x, y)) continue; let most = -1; for (let v = -1; v <= 1; v++) for (let u = -1; u <= 1; u++) if (!sea(x + u, y + v)) most = Math.max(most, s(x + u, y + v)); if (most < 0) continue; n++; if (s(x, y) > most * 1.6 + .02) teeth++; } }
    say(teeth <= n * .03, `${name}: the shore has no teeth: at ${teeth} of ${n} points in the water beside it the ground is far steeper than on land`); }
  // rivers with towns on them, close up: is all their water in the picture?
  const R = land.rivers, W = newWater(), wide = numbers.map(i => ({ i, r: R.spotOn[i * 3], u: R.spotOn[i * 3 + 1] })).filter(p => p.r >= 0).map(p => ({ ...p, w: R.half[p.r * 25 + Math.floor(p.u)] })).sort((a, b) => b.w - a.w).filter((p, k, l) => !l.slice(0, k).some(q => q.r === p.r)).slice(0, 5), Q = new Float64Array(8); let lack = 0, all = 0, at = '';
  for (const p of wide) for (const off of [0, .7, 1.1]) for (const km of [.25, .141, .08]) {
    land.along(p.r, p.u, Q); const side = unit(cross([Q[0], Q[1], Q[2]], [Q[3], Q[4], Q[5]])), d = unit([0, 1, 2].map(i => Q[i] + side[i] * p.w * off * K)), v = await look(sq, land, d, km); let n = 0; for (let y = 10; y < v.H; y += 48) for (let x = 8; x < v.W; x += 44) { const e = v.at(x, y); land.water(...e, W); if (W.kind !== 'river' || W.bank > -2.5 || W.half < 6) continue; all++; if (wetBy(sq, e) < 0) n++; } if (n) { lack += n; at = `${p.w.toFixed(0)} m from middle to bank, from ${km} km, ${off} of that beside the middle`; }
  }
  say(lack <= all * .002, `${name}: rivers are whole however close one comes: ${lack} of ${all} spots of water are missing ${at}`);
  { let blunt = 0, springs = 0; const L = PT * 4; for (const t of sq.map.values()) { if (!t.segs) continue; for (let p = t.at; p < t.at + t.n; p++) { const o = p * L, r = land.rivers.reachOf[sq.R[o + 11]]; if (land.rivers.main[r] >= 0 || sq.R[o + 7] > 60) continue; springs++; if (!(sq.R[o + 15] < 200) && !land.rivers.lakes.length) blunt++; if (sq.R[o + 15] < 200 && sq.R[o + 3] > .5 * Math.max(3, land.rivers.half[r * 25])) blunt++; } } say(springs > 0 && !blunt, `${name}: rivers begin as a trickle: ${blunt} of ${springs} springs start at full width`); }
  if (sq.rankAt) { let worst = 1; for (let r = 0; r < R.n; r++) if (R.end[r] === 0 && R.next[r] >= 0) { const a = sq.rankAt(land, r, 24), b = sq.rankAt(land, R.next[r], 0); worst = Math.max(worst, a / b, b / a); } say(worst < 1.05, `${name}: the ink of a river has no steps from one stretch to the next: ${worst.toFixed(2)} times`); const low = Math.min(...numbers.map(i => R.spotOn[i * 3] < 0 ? 99 : sq.rankAt(land, R.spotOn[i * 3], R.spotOn[i * 3 + 1]))); say(low >= 12, `${name}: every river with a town counts as one ${low.toFixed(0)} m from middle to bank`); } else say(false, `${name}: rivers have no rank`);
}
// land that was raised and is lowered again, by a god or because time goes back: is there ground everywhere in the picture, at once and later?
if (fs.existsSync(path.join(root, 'runs/tot/manifest.json'))) {
  const { G, sites } = open(path.join(root, 'runs/tot')), X = G.xyz, c = Math.floor([...seats(sites).values()][0] / 3), m = JSON.parse(fs.readFileSync(path.join(root, 'runs/tot/manifest.json'))); let b = fs.readFileSync(path.join(root, 'runs/tot', m.land.at(-1).path)); if (b[0] === 0x1f) b = zlib.gunzipSync(b);
  const h0 = Float32Array.from(new Int16Array(b.buffer.slice(b.byteOffset, b.byteOffset + 2 * G.C))), made = am => { const z = Float32Array.from(h0); for (let i = 0; i < G.C; i++) z[i] += am * Math.exp(-.5 * (Math.acos(Math.min(1, dot([X[i * 3], X[i * 3 + 1], X[i * 3 + 2]], [X[c * 3], X[c * 3 + 1], X[c * 3 + 2]]))) * 300 / 12) ** 2); return new Land(G, { height: Int16Array.from(z), z, down: null, key: 'edit' + am }); };
  const flat = made(0), d = [X[c * 3], X[c * 3 + 1], X[c * 3 + 2]], gaps = (sq, v) => { let n = 0; for (let y = 4; y < v.H; y += 12) for (let x = 4; x < v.W; x += 12) { const e = v.at(x, y); if (e && !covered(sq, e)) n++; } return n; };
  for (const [am, km] of [[600, 3], [600, 6], [-600, 6]]) {
    const src = { ...source(G, made(am)), on(f) { this.tell = f; queueMicrotask(() => f(this.now, null)); return () => {}; } }; src.tile = (f, l, i, j, n) => Promise.resolve(src.now.tile(f, l, i, j, n)); const sq = new Squares(src, { slots: 1200, points: 160 }); await new Promise(ok => setTimeout(ok, 0)); sq.take(400); await new Promise(ok => setTimeout(ok, 0)); sq.take(400);
    const before = gaps(sq, await look(sq, src.now, d, km)); src.now = flat; src.tell(flat, null); const after = gaps(sq, await look(sq, flat, d, km)); let v; for (let i = 0; i < 4; i++) v = await look(sq, flat, d, km); const late = gaps(sq, v);
    say(!before && !late && after < 12, `ground everywhere after ${am} m of land went, from ${km} km: spots without any ${before} before, ${after} at once, ${late} later, of 2278`);
  }
}
process.exit(bad ? 1 : 0);
