// Checks the land module (viewer/js/land) as geometry, without a browser. node viewer_land.mjs [recording...]
// ALL=1: every land of it, not only the first and the last. Prints one line of JSON: for every land {name, ...measures}, and `random` lands made here. test_viewer_land.py says what is allowed.
import fs from 'node:fs';
import zlib from 'node:zlib';
import { Grid, dirs } from '../viewer/js/grid.js';
import { Land, newWater, seats, Roads, M, trees, cover, grove, soft } from '../viewer/js/land/index.js';
import { noise, hash } from '../viewer/js/land/noise.js';
import { cut } from '../viewer/js/land/rivers.js';

const KM = 300000, grids = {}, grid = n => grids[n] ||= new Grid(n), len = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * KM, unit = v => { const l = Math.hypot(...v); return v.map(e => e / l); };
let seed = 7; const rnd = () => hash(seed++, 99), away = () => unit([rnd() - .5, rnd() - .5, rnd() - .5]);
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } };
  const lands = m.land.map(({ path }) => { const b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null; if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), f = new Int8Array(a, 5 * C, C); down = new Int32Array(C); for (let c = 0; c < C; c++) { z[c] += f[c] / 256; down[c] = to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1; } } return { height, z, down, key: path }; });
  let sites = {}; try { sites = JSON.parse(fs.readFileSync(dir + '/sites.json')); } catch { /* none */ } return { G, lands, sites };
}
const random = (G, s, sea) => ({ key: 'random' + s, height: Int16Array.from({ length: G.C }, (_, c) => { const [x, y, z] = G.xyz.subarray(c * 3, c * 3 + 3); let v = 0, a = 1, f = 1.7; for (let i = 0; i < 6; i++) { v += a * noise(x * f + s * 13.7, y * f + s * 3.1, z * f - s * 5.3); a *= .55; f *= 2.1; } return Math.round((v - sea) * 2200 + (hash(c, s) - .5) * 60); }) });

function rivers(L, thorough) {
  const R = L.rivers, o = { reaches: R.n, uphill: 0, jumpLevel: 0, jumpWidth: 0, jumpPlace: 0, joinAngle: 0, crossings: 0, notSubset: 0, dryMouths: 0, shallowBanks: 0, looked: 0 }, a = new Float64Array(8), b = new Float64Array(8);
  for (let r = 0; r < R.n; r++) {
    const m = r * (M + 1); for (let k = 1; k <= R.mouth[r]; k++) { if (R.level[m + k] > R.level[m + k - 1] || R.level[m + k] === R.level[m + k - 1] && R.level[m + k] > .001) o.uphill++; if (k <= M) o.jumpWidth = Math.max(o.jumpWidth, Math.abs(R.half[m + k] / R.half[m + k - 1] - 1) * (R.half[m + k] > 3 ? 1 : 0)); }
    if (R.next[r] >= 0 && R.end[r] < 2) {
      const z = R.next[r], j = R.join[r]; L.along(r, M, a); L.along(z, j, b); const d = len(a, b); o.jumpPlace = Math.max(o.jumpPlace, R.end[r] === 0 ? d : d - b[7]); o.jumpLevel = Math.max(o.jumpLevel, b[6] - a[6], R.end[r] === 0 ? a[6] - b[6] : 0);
      if (R.end[r] === 0) { const p = [...a]; L.along(z, 0, b); L.along(r, M - 1e-3, a); const u = unit([p[0] - a[0], p[1] - a[1], p[2] - a[2]]); L.along(z, 1e-3, a); const v = unit([a[0] - b[0], a[1] - b[1], a[2] - b[2]]); o.joinAngle = Math.max(o.joinAngle, Math.acos(Math.min(1, u[0] * v[0] + u[1] * v[1] + u[2] * v[2])) * 57.3); o.jumpWidth = Math.max(o.jumpWidth, Math.abs(p[7] / b[7] - 1)); }
    }
    if (R.end[r] === 2) { L.along(r, R.mouth[r], a); const e = {}; L.look(a[0], a[1], a[2], 0, null, e); if (e.coast > 0) o.dryMouths++; }
  }
  // coarser lines are points of the finest one, and how far they stray from it
  const stray = []; for (let i = 0; i < 40; i++) { const r = Math.floor(rnd() * R.n), F = L.line(r, 0); for (let q = 1; q <= 5; q++) { const l = L.line(r, q), s = (F.n - 1) / (l.n - 1); for (let k = 0; k < l.n; k++) for (let e = 0; e < 3; e++) if (l.p[k * 3 + e] !== F.p[k * s * 3 + e]) o.notSubset++; for (let k = 0; k < l.n - 1; k++) for (let t = 0; t < s; t++) { const x = [0, 1, 2].map(e => l.p[k * 3 + e] + (l.p[k * 3 + 3 + e] - l.p[k * 3 + e]) * t / s), y = F.p.subarray((k * s + t) * 3, (k * s + t) * 3 + 3); stray[q] = Math.max(stray[q] || 0, len(x, y)); } } } o.stray = stray.slice(1).map(v => +v.toFixed(1));
  // no fine line crosses another, or itself: looked at closely in a seventh of the planet
  if (thorough) {
    const P = [], who = []; for (let r = 0; r < R.n; r++) { const at = R.cellOf[r] * 3, X = L.grid.xyz; if (X[at] * .6 + X[at + 1] * .5 + X[at + 2] * .62 < .72) continue; const lv = Math.max(0, Math.floor(Math.log2(R.len[r] / R.waves[r] / 9 / (R.len[r] / M / L.steps(r))))), l = L.line(r, lv), last = R.end[r] === 1 ? 1 - (40 + 9 * R.half[R.next[r] * (M + 1) + R.join[r]]) / R.len[r] : R.end[r] >= 2 ? R.mouth[r] / M : 1; for (let i = 0; i + 1 < l.n; i++) { if ((i + 1) / (l.n - 1) > last) break; P.push(l.p.subarray(i * 3, i * 3 + 6)); who.push(r); } }
    const B = 2.2e-3, map = new Map(), box = new Float64Array(12), key = (x, y, z) => (x + 900) * 4194304 + (y + 900) * 2048 + z + 900; o.segments = P.length;
    P.forEach((p, i) => { const x = Math.floor((p[0] + p[3]) / 2 / B - .5), y = Math.floor((p[1] + p[4]) / 2 / B - .5), z = Math.floor((p[2] + p[5]) / 2 / B - .5); box.set(p, 0); for (let e = 0; e < 8; e++) for (const j of map.get(key(x + (e & 1), y + (e >> 1 & 1), z + (e >> 2))) || []) { if (who[j] === who[i] && i - j < 2) continue; const q = P[j]; if (Math.abs(q[0] - p[0]) + Math.abs(q[1] - p[1]) + Math.abs(q[2] - p[2]) > .006) continue; box.set(q, 6); if (cut(box, 0, 6)) o.crossings++; } const k = key(Math.floor((p[0] + p[3]) / 2 / B), Math.floor((p[1] + p[4]) / 2 / B), Math.floor((p[2] + p[5]) / 2 / B)), l = map.get(k); if (l) l.push(i); else map.set(k, [i]); });
  }
  // the ground beside it is higher than the water, its bed is lower
  const w = newWater(); for (let i = 0; i < 400; i++) { const r = Math.floor(rnd() * R.n), u = rnd() * (R.mouth[r] - 3) + 1; L.along(r, u, a); const x = [a[0], a[1], a[2]]; L.water(...x, w); if (w.kind !== 'river') continue; o.looked++; if (w.height >= w.level) o.shallowBanks++; for (const s of [-1, 1]) { const d = s * (w.half + 4) / KM, n = [x[1] * w.dir[2] - x[2] * w.dir[1], x[2] * w.dir[0] - x[0] * w.dir[2], x[0] * w.dir[1] - x[1] * w.dir[0]], y = unit(x.map((e, q) => e + n[q] * d)), lv = w.level, h = L.height(...y); L.water(...y); if (!L.waterNear.kind && h < lv) o.shallowBanks++; } }
  return o;
}
function ground(L) {
  const o = { seam: 0, drawn: 0, drawn99: 0, wrongSide: 0 }, G = L.grid, v = new Float64Array(3), u = new Float64Array(3);
  // walk along the edges and round the corners of the cube: a step of 2 mm changes next to nothing, wherever the grid changes face
  for (let f = 0; f < 6; f++) for (let i = 0; i < 300; i++) { const t = i < 8 ? (i & 1 ? 1 : -1) * (1 - 1e-6 * i) : rnd() * 2 - 1, e = i & 2 ? 1 : -1, d = 5e-9; if (i & 4) { dirs(f, t, e * (1 - d), v); dirs(f, t, e * (1 + d), u); } else { dirs(f, e * (1 - d), t, v); dirs(f, e * (1 + d), t, u); } o.seam = Math.max(o.seam, Math.abs(L.height(v[0], v[1], v[2]) - L.height(u[0], u[1], u[2])), Math.abs(L.height(v[0], v[1], v[2], 400) - L.height(u[0], u[1], u[2], 400))); }
  // what is drawn close up (a point every 1.8 m, straight in between) against what one stands on, on dry ground round towns
  const off = [], R = L.rivers; for (let q = 0; q < 14; q++) { const c = Math.floor(rnd() * G.C * 3), s = L.seat(c).dir; if (!s[0] && !s[1]) { continue; } const lv = 13, W = 2 ** lv, K = 32, at = dirOf(s), i = Math.floor((at[1] + 1) / 2 * W), j = Math.floor((at[2] + 1) / 2 * W), T = L.tile(at[0], lv, i, j, K); for (let y = 0; y < K; y += 3) for (let x = 0; x < K; x += 3) { const o = (y + 1) * T.m + x + 1, h = (T.h[o] + T.h[o + 1] + T.h[o + T.m] + T.h[o + T.m + 1]) / 4; dirs(at[0], -1 + (i + (x + .5) / K) * 2 / W, -1 + (j + (y + .5) / K) * 2 / W, v); const w = L.water(v[0], v[1], v[2]); if (!w.kind && w.bank > 1.5) off.push(Math.abs(h - w.height)); } }
  off.sort((a, b) => a - b); o.drawn = off.at(-1) || 0; o.drawn99 = off[Math.floor(off.length * .99)] || 0; for (let c = 0; c < G.C; c++) { const h = L.source[c], g = L.height(G.xyz[c * 3], G.xyz[c * 3 + 1], G.xyz[c * 3 + 2], 800); if (h > 0 !== g > 0 && L.water(G.xyz[c * 3], G.xyz[c * 3 + 1], G.xyz[c * 3 + 2]).kind !== 'lake') o.wrongSide++; } o.wrongSide /= G.C; return o;
}
import { faceCoords } from '../viewer/js/grid.js';
const dirOf = d => { const c = faceCoords(d[0], d[1], d[2]); return [c.f, c.a, c.b]; };
function towns(L) {
  const o = { places: 0, wetPlaces: 0, nearWater: 1e9, together: 0, farFromMiddle: 0, uneven: 0 }, G = L.grid, w = newWater();
  for (let c = 0; c < G.C; c += 3) if (L.source[c] > 0) { const p = [0, 1, 2].map(n => L.spot(c, n).dir); p.forEach((d, n) => { o.places++; L.water(d[0], d[1], d[2], w); if (w.kind) o.wetPlaces++; else o.nearWater = Math.min(o.nearWater, w.bank); if (n && len(d, p[n - 1]) < 500) o.together++; }); o.farFromMiddle = Math.max(o.farFromMiddle, len(p[0], G.xyz.subarray(c * 3)) / 1000);
    if (c % 15 === 0 && !w.kind) { const d = p[0], h = L.height(d[0], d[1], d[2]); let worst = 0; for (let i = 0; i < 6; i++) { const q = unit([d[0] + (hash(c, i) - .5) * 1e-3, d[1] + (hash(c, i, 1) - .5) * 1e-3, d[2] + (hash(c, i, 2) - .5) * 1e-3]); L.water(q[0], q[1], q[2], w); if (!w.kind && w.bank > 12) worst = Math.max(worst, Math.abs(w.height - h) / Math.max(20, len(q, d))); } o.uneven = Math.max(o.uneven, worst); } }
  return o;
}
function roads(L, sites) {
  const o = { ways: 0, none: 0, km: 0, bridge: 0, ford: 0, ferry: 0, wet: 0, skew: 0, lowDecks: 0, wetEnds: 0, differs: 0, detour: 0, steps: 0 }, G = L.grid, land = []; for (let c = 0; c < G.C; c++) if (L.source[c] > 0) land.push(c);
  let S = [...new Set(seats(sites).values())]; if (S.length < 30) S = Array.from({ length: 60 }, () => land[Math.floor(rnd() * land.length)] * 3); S = S.slice(0, 90);
  const pairs = []; for (let i = 0; i < S.length && pairs.length < 30; i++) { const a = L.seat(S[i]).dir; const near = S.filter(s => s !== S[i]).map(s => [len(a, L.seat(s).dir), s]).sort((x, y) => x[0] - y[0]).slice(0, 2); for (const [d, s] of near) if (d < 70000) pairs.push([S[i], s, d]); }
  const A = new Roads(L), B = new Roads(L), w = newWater(), t = performance.now(), W = pairs.map(([a, b]) => A.way(a, b)); o.msEach = (performance.now() - t) / Math.max(1, pairs.length);
  pairs.reverse().forEach(([a, b], i) => { const x = B.way(b, a), y = W[W.length - 1 - i]; if (!!x !== !!y || x && (x.n !== y.n || x.length !== y.length || x.dir.some((e, k) => e !== y.dir[k]) || x.up.some((e, k) => e !== y.up[k]))) o.differs++; });
  pairs.reverse(); W.forEach((x, i) => {
    if (!x) { o.none++; return; } o.ways++; o.km += x.length / 1000; o.detour = Math.max(o.detour, x.length / Math.max(8000, pairs[i][2]));
    for (let k = 0; k < x.n; k++) { const d = x.dir.subarray(k * 3, k * 3 + 3); if (k) { const s = len(d, x.dir.subarray(k * 3 - 3, k * 3)); if (s > (x.kind[k] === 2 && x.kind[k - 1] === 2 ? 420 : 60) || !(s >= 0)) o.steps++; } if (x.kind[k] || i % 2) continue; L.water(d[0], d[1], d[2], w); if (w.kind && x.kind[k - 1] !== 2 && x.kind[k + 1] !== 2) o.wet++; }
    for (const c of x.crossings) { o[c.kind]++; if (c.sea) continue; const p = c.place, e = c.dir; L.water(p[0], p[1], p[2], w); if (w.kind !== 'river') { o.wetEnds++; continue; } o.skew = Math.max(o.skew, Math.abs(e[0] * w.dir[0] + e[1] * w.dir[1] + e[2] * w.dir[2])); if (c.kind === 'bridge' && c.deck < w.level + 1.2) o.lowDecks++; for (const s of [-.5, .5]) { const q = unit([0, 1, 2].map(n => p[n] + e[n] * s * c.length / KM)); L.water(q[0], q[1], q[2], w); if (w.kind) o.wetEnds++; else if (c.kind === 'bridge' && c.deck < w.height) o.lowDecks++; } }
  });
  return o;
}
function answers(G, rec, L) {                    // the same to the last digit whatever was asked before, and after a journey to another thread
  const p = Array.from({ length: 1500 }, () => { const c = Math.floor(rnd() * G.C * 3), d = L.seat(c).dir; return rnd() < .5 && d[0] ? unit([d[0] + (rnd() - .5) * 1e-3, d[1] + (rnd() - .5) * 1e-3, d[2] + (rnd() - .5) * 1e-3]) : away(); }), q = p.map(d => L.height(...d)), L2 = Land.from(G, structuredClone(new Land(G, rec).pack())); let bad = 0; for (let i = p.length - 1; i >= 0; i--) if (L2.height(...p[i]) !== q[i]) bad++; return bad;
}
function speed(L) { const p = Array.from({ length: 20000 }, away), o = {}; for (const s of [1500, 100, 0]) { const t = performance.now(); for (const d of p) L.height(d[0], d[1], d[2], s); o['us' + s] = +((performance.now() - t) * 1000 / p.length).toFixed(1); } return o; }

const out = [], check = (name, G, rec, sites, thorough) => { const t = performance.now(), L = new Land(G, rec), ms = performance.now() - t; L.source = rec.z || rec.height; const o = { name, ms: Math.round(ms), rivers: rivers(L, thorough), ground: ground(L), towns: towns(L), roads: roads(L, sites) }; if (thorough) { o.answers = answers(G, rec, L); o.speed = speed(L); } o.all = Math.round(performance.now() - t); out.push(o); return L; };
for (const dir of process.argv.slice(2)) {
  const { G, lands, sites } = read(dir), name = dir.split('/').at(-1), n = lands.length, use = process.env.ALL ? lands.map((_, i) => i) : [...new Set([0, n - 1])]; let before = null, was = null;
  for (const i of use) {
    const L = check(name + ' ' + i, G, lands[i], sites, i === 0), o = out.at(-1);
    if (before) { const ch = L.changed(before), N = G.n * 4; let same = 0; o.changed = ch.reduce((a, b) => a + b) / ch.length; for (let k = 0; k < 4000; k++) { const d = away(), c = faceCoords(...d), p = (c.f * N + Math.min(N - 1, Math.floor((c.b + 1) * N / 2))) * N + Math.min(N - 1, Math.floor((c.a + 1) * N / 2)); if (!ch[p]) same = Math.max(same, Math.abs(L.height(...d) - before.height(...d))); } o.unseenChange = same; let ways = 0; const D = was.down, E = lands[i].down; for (let c = 0; c < G.C; c++) if (D && E && D[c] !== E[c]) ways++; o.newWays = ways; let moved = 0; for (let c = 0; c < G.C; c++) if (before.source[c] > 0 && L.source[c] > 0) moved = Math.max(moved, len(L.spot(c).dir, before.spot(c).dir)); o.seatsMoved = moved; }
    before = L; was = lands[i];
  }
}
for (const [n, s, sea] of [[48, 1, 0], [48, 2, .4], [16, 4, .1]]) check('random' + s, grid(n), random(grid(n), s, sea), {}, s === 1);
// woods: afar and near by they cover what was recorded
const wood = []; for (const F of [.05, .2, .5, .8]) for (const s of [0, 300, 9000]) { let t = 0; for (let i = 0; i < 12000; i++) t += cover(F, grove(...away(), s), soft(s)); wood.push(+(t / 12000 - F).toFixed(3)); }
console.log(JSON.stringify({ lands: out, wood }));
