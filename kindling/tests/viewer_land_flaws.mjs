// The flaws people found in the picture of the land, each as a number that would show it again. node viewer_land_flaws.mjs [recording...]
// LAND=<folder of another land/index.js>: the same questions to other code (that is how each was seen to fail before it was mended).
// Prints one line of JSON: {lands: [{name, ...}], edit, source}. test_viewer_land.py says what is allowed.
import fs from 'node:fs';
import zlib from 'node:zlib';
import { Worker } from 'node:worker_threads';
const home = process.env.LAND ? new URL('file://' + process.env.LAND + '/') : new URL('../viewer/js/land/', import.meta.url), old = !!process.env.LAND;
const { Grid, dirs, faceCoords } = await import(new URL('../grid.js', home)), { Land, newWater, seats, Roads, wayAt, M, trees, cover, grove, soft, LandSource } = await import(new URL('index.js', home)), { noise, hash } = await import(new URL('noise.js', home));

const KM = 300000, sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], hyp = v => Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), len = (a, b) => hyp(sub(a, b)) * KM, unit = v => { const l = hyp(v); return [v[0] / l, v[1] / l, v[2] / l]; }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], step = (p, d, m) => unit([p[0] + d[0] * m / KM, p[1] + d[1] * m / KM, p[2] + d[2] * m / KM]);
const grids = {}, grid = n => grids[n] ||= new Grid(n); let seed = 7; const rnd = () => hash(seed++, 77), r2 = v => Math.round(v * 100) / 100;
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } };
  const lands = m.land.map(({ path }) => { const b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null; if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), f = new Int8Array(a, 5 * C, C); down = new Int32Array(C); for (let c = 0; c < C; c++) { z[c] += f[c] / 256; down[c] = to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1; } } return { height, z, down, key: path }; });
  let sites = {}; try { sites = JSON.parse(fs.readFileSync(dir + '/sites.json')); } catch { /* none */ } return { G, lands, sites };
}
const random = (G, s, sea) => ({ key: 'random' + s, height: Int16Array.from({ length: G.C }, (_, c) => { const [x, y, z] = G.xyz.subarray(c * 3, c * 3 + 3); let v = 0, a = 1, f = 1.7; for (let i = 0; i < 6; i++) { v += a * noise(x * f + s * 13.7, y * f + s * 3.1, z * f - s * 5.3); a *= .55; f *= 2.1; } return Math.round((v - sea) * 2200 + (hash(c, s) - .5) * 60); }) });
const dry = d => d && !d.drowned && (d.dir[0] || d.dir[1] || d.dir[2]);

/** Tears and cliffs in the ground, by walking out from towns' places and along rivers. */
function ground(L) {
  const o = { looked: 0, cuts: 0, cliffs: 0, rims: 0, steps: 0 }, C = L.grid.C;
  // steps in the ground: straight out from rivers, and wherever 7 m make much of a difference, is it one single step?
  const R = L.rivers, at = new Float64Array(8); for (let t = 0; t < 1500; t++) {
    const r = Math.floor(rnd() * R.n); L.along(r, rnd() * R.mouth[r], at); const p = [at[0], at[1], at[2]], d = cross(p, [at[3], at[4], at[5]]), side = rnd() < .5 ? 1 : -1, up = m => L.height(...step(p, d, m * side)); let before = null;
    for (let m = 100; m < 1500; m += 7) { const h = up(m); if (before !== null && Math.abs(h - before) > 2.5) { let lo = m - 7, hi = m, a = before, b = h; for (let k = 0; k < 7; k++) { const mid = (lo + hi) / 2, g = up(mid); if (Math.abs(g - a) > Math.abs(b - g)) { hi = mid; b = g; } else { lo = mid; a = g; } } if (Math.abs(b - a) > .8) { L.water(...step(p, d, m * side), W); if (W.bank > 12) o.steps++; } } before = h; }
  }
  for (let t = 0; t < 260; t++) {
    const s = L.seat(Math.floor(rnd() * C * 3)); if (!dry(s)) continue; o.looked++; const e = unit(cross(s.dir, [.3, .5, .81])), n = cross(s.dir, e); let cut = 0, cliff = 0;
    for (let a = 0; a < 6; a++) {
      const w = (a + rnd()) * Math.PI / 3, d = [0, 1, 2].map(i => e[i] * Math.cos(w) + n[i] * Math.sin(w)); let before = null;
      for (let m = 40; m < 950; m += 6) { const p = step(s.dir, d, m), h = L.height(...p); if (before !== null && Math.abs(h - before) > 3) { L.water(...p, W); if (W.bank > 12) { cliff = Math.max(cliff, Math.abs(h - before) / 6); let q = before, worst = 0; for (let k = 1; k <= 6; k++) { const g = L.height(...step(s.dir, d, m - 6 + k)); worst = Math.max(worst, Math.abs(g - q)); q = g; } cut = Math.max(cut, worst); } } before = h; }
    }
if (cut > 1.2 && cut > cliff * 1.3 /* a tear, not just a steep mountainside: those are cliffs, counted next */) o.cuts++; if (cliff > 1) o.cliffs++;
    // a round crater: the ground rises at the same distance all round
    const h0 = L.height(...s.dir), at = []; for (let a = 0; a < 16; a++) for (let m = 250; m < 1100; m += 15) { const w = a * Math.PI / 8, d = [0, 1, 2].map(i => e[i] * Math.cos(w) + n[i] * Math.sin(w)), h = L.height(...step(s.dir, d, m)), q = L.height(...step(s.dir, d, m + 60)); if (q - h > 60 * .16) { at.push(m); break; } } if (at.length > 11) { at.sort((x, y) => x - y); const mid = at[at.length >> 1]; if (at.filter(m => Math.abs(m - mid) < mid * .12).length > 11 && mid > 250 /* (250: no rim, the side of a valley that begins nearer) */) o.rims++; }
  }
  return o;
}
const W = newWater();
function rivers(L) {
  const R = L.rivers, o = { falls: 0, kinks: 0, looked: 0, dams: 0 }, a = new Float64Array(8), b = new Float64Array(8), c = new Float64Array(8), across = (p, q) => cross(p, q); let even = 0, spread = 0;
  for (let r = 0; r < R.n; r++) for (let k = 0; k < R.mouth[r]; k++) o.falls = Math.max(o.falls, (R.level[r * (M + 1) + k] - R.level[r * (M + 1) + k + 1]) / (R.len[r] / M));
  for (let t = 0; t < 700; t++) {
    const r = Math.floor(rnd() * R.n), u = rnd() * (R.mouth[r] - 1.2) + .1; L.along(r, u, a); const p = [a[0], a[1], a[2]], n = across(p, [a[3], a[4], a[5]]); o.looked++;
    let below = 0; for (const s of [-1, 1]) { let low = 0; for (const m of [12, 25, 45]) { const q = step(p, n, s * (a[7] * 1.2 + m)); L.water(...q, W); if (!W.kind && W.reach === r && W.height < a[6] - .7) low++; } if (low > 1) below = 1; } o.dams += below;
  }
  // no river bends tighter than half its width, nowhere, and not where it joins another
  for (let r = 0; r < R.n; r++) { const h = R.half[r * (M + 1) + M]; if (h < 9 && !(R.end[r] === 1 && r % 5 === 0)) continue; const g = Math.max(8, h * .6), du = g / R.len[r] * M, end = R.end[r] >= 2 ? R.mouth[r] : M; let worst = 1e9; for (let u = R.end[r] === 1 && h < 9 ? Math.max(du, M - 20 * du) : du; u + du <= end; u += du) { L.along(r, u - du, a); L.along(r, u, b); L.along(r, u + du, c); const w = Math.acos(Math.min(1, dot(unit(sub(b, a)), unit(sub(c, b))))); worst = Math.min(worst, g / (w + 1e-6) / b[7]); } if (worst < 1) o.kinks++; o.bent = (o.bent || 0) + 1; }
  // the bends of small rivers: no two alike. How much the lengths of successive bends differ, against their mean
  for (let t = 0; t < 60; t++) { const r = Math.floor(rnd() * R.n); if (R.half[r * (M + 1) + M] > 12 || R.mouth[r] < M) continue; const l = L.line(r, 0), at = []; let way = 0, last = 0, tall = 0; for (let i = 8; i < l.n - 8; i += 2) { const P = l.p, q = j => [P[j * 3], P[j * 3 + 1], P[j * 3 + 2]], x = q(i - 2), y = q(i), z = q(i + 2); way += len(x, y); const s = Math.sign(dot(cross(sub(y, x), sub(z, y)), y)); if (s && s !== last) { if (last) at.push(way); last = s; } } const g = at.slice(1).map((v, i) => v - at[i]).filter(v => v > 25); if (g.length < 12) continue; const m = g.reduce((x, y) => x + y) / g.length; spread += Math.sqrt(g.reduce((x, y) => x + (y - m) ** 2, 0) / g.length) / m; even++; } o.bends = r2(spread / Math.max(1, even)); o.bendsOf = even;
  return o;
}
/** What is drawn of a river against the ground it is drawn on, square by square. */
function drawn(L) {
  const o = { points: 0, sunk: 0, worst: 0, squares: 0, empty: 0, megabytes: 0 }, N = [[0, 128], [2, 32], [4, 32], [6, 32], [8, 32], [10, 32], [12, 32]]; let v = new Float64Array(3);
  for (const [level, n] of N) for (let t = 0; t < 8; t++) {
    const r = Math.floor(rnd() * L.rivers.n), a = L.along(r, rnd() * L.rivers.mouth[r], new Float64Array(8)), c = { ...faceCoords(a[0], a[1], a[2]) }, w = 2 ** level, i = Math.min(w - 1, Math.floor((c.a + 1) / 2 * w)), j = Math.min(w - 1, Math.floor((c.b + 1) / 2 * w)), T = L.tile(c.f, level, i, j, n); let S = T.rivers; o.squares++;
    if (!S) { const l = L.line(r, level > 8 ? 0 : 3), D = [], A = []; for (let k = 0; k < l.n; k++) { D.push(l.p[k * 3], l.p[k * 3 + 1], l.p[k * 3 + 2]); A.push(l.s[k * 2], l.s[k * 2 + 1], l.s[k * 2], 0); } S = { dir: D, data: A, start: [0, l.n], reach: [r] }; } else { if (!S.reach.length) o.empty++; o.megabytes = Math.max(o.megabytes, r2((S.dir.byteLength + S.data.byteLength) / 1e6)); }
    for (let k = 0; k < S.reach.length; k++) for (let q = S.start[k]; q + 1 < S.start[k + 1]; q++) {
      const x = [0, 1, 2].map(e => (S.dir[q * 3 + e] + S.dir[q * 3 + 3 + e]) / 2), up = (S.data[q * 4] + S.data[q * 4 + 4]) / 2, f = faceCoords(...x); if (f.f !== c.f) continue; const x_ = ((f.a + 1) / 2 * w - i) * n, y_ = ((f.b + 1) / 2 * w - j) * n; if (!(x_ > 0 && y_ > 0 && x_ < n && y_ < n)) continue; const g = Math.floor(x_), e = Math.floor(y_), s = x_ - g, z = y_ - e, p = (e + 1) * T.m + g + 1, h = T.h, on = s + z <= 1 ? h[p] + (h[p + 1] - h[p]) * s + (h[p + T.m] - h[p]) * z : h[p + T.m + 1] + (h[p + T.m] - h[p + T.m + 1]) * (1 - s) + (h[p + 1] - h[p + T.m + 1]) * (1 - z);
      o.points++; if (on > up + .3) { o.sunk++; o.worst = Math.max(o.worst, r2(on - up)); }
    }
  }
  return o;
}
function roads(L, sites) {
  const o = { ways: 0, none: 0, km: 0, wet: 0, cuts: 0, steep: 0, steepest: 0, off: 0, corners: 0, back: 0, twice: 0, beside: 0 }, land = []; for (let s = 0; s < L.grid.C * 3; s += 3) if (dry(L.seat(s))) land.push(s);
  let S = [...new Set(seats(sites).values())].filter(s => dry(L.seat(s))); if (S.length < 12) { const a = L.seat(land[Math.floor(land.length * .4)]).dir; S = land.map(s => [len(a, L.seat(s).dir), s]).sort((x, y) => x[0] - y[0]).slice(0, 90).filter((_, i) => i % 3 === 0).map(x => x[1]); }
  const pairs = new Set(); for (const s of S.slice(0, 40)) S.filter(t => t !== s).map(t => [len(L.seat(s).dir, L.seat(t).dir), t]).sort((x, y) => x[0] - y[0]).slice(0, 3).forEach(([d, t]) => { if (d < 60000) pairs.add(Math.min(s, t) + '-' + Math.max(s, t)); });
  const A = new Roads(L), at = { dir: new Float64Array(3), ahead: new Float64Array(3) }, all = [...pairs].slice(0, 45).map(k => A.way(...k.split('-').map(Number))), done = new Set(), pts = []; let n = 0;
  for (const w of all) {
    if (!w) { o.none++; continue; } o.ways++; const X = w.crossings.filter(c => !c.sea); for (let i = 1; i < X.length; i++) if (X[i].reach === X[i - 1].reach && X[i].s - X[i - 1].s < 4000 && !w.crossings.some(c => c.sea && c.s > X[i - 1].s && c.s < X[i].s)) o.back++;
    for (const p of w.pieces) {
      if (done.has(p.key)) continue; done.add(p.key); o.km += p.len / 1000; let up = null, near = null, ahead = null, place = null;
      for (let s = p.s + .75; s < p.s + p.len; s += 1.5) {
        wayAt(w, s, at); n++; if (at.kind) { up = near = ahead = null; continue; } L.water(...at.dir, W); if (W.kind) o.wet++;
        // (round a spring, u = 0, one may walk without crossing anything)
        const side = W.reach >= 0 && W.bank < 6 && W.u > 0 ? Math.sign(dot(cross(W.dir, sub(at.dir, L.along(W.reach, W.u))), at.dir)) * (W.reach + 1) : 0; if (side && near === -side) o.cuts++; near = side || null;
        const by = X.some(c => Math.abs(c.s - s) < c.length / 2 + 45); if (!by && Math.abs(W.height - at.up) > .5) o.off++; if (up !== null && !by) { const g = Math.abs(at.up - up) / 1.5; if (g > .25) o.steep++; o.steepest = Math.max(o.steepest, r2(g)); } up = at.up;
        if (Math.round((s - p.s) / 1.5) % 6 === 0) { const d = [...at.ahead]; const shore = w.crossings.some(c => c.sea && (Math.abs(c.s - s) < 60 || Math.abs(c.s + c.length - s) < 60)); if (ahead && !shore && dot(d, ahead) < .5) o.corners++; ahead = d; if (Math.round((s - p.s) / 1.5) % 24 === 0) pts.push([...at.dir, p.key, w]); }
      }
    }
    // does it come back to where it has been?
    const own = []; for (let s = 0; s < w.length; s += 40) { wayAt(w, s, at); if (!at.kind) own.push([...at.dir, s]); } let hit = 0; for (let i = 0; i < own.length; i++) for (let j = i + 1; j < own.length; j++) { if (own[j][3] - own[i][3] < 600) continue; if (len(own[i], own[j]) < 60) { hit++; break; } } if (hit > 4) o.twice++;
  }
  // roads that run beside each other instead of being one: 25 to 220 m apart, going the same way
  const map = new Map(), B = 1e-3, key = (x, y, z) => x * 1e8 + y * 1e4 + z; pts.forEach((p, i) => { const k = key(...p.slice(0, 3).map(v => Math.floor(v / B))); (map.get(k) || map.set(k, []).get(k)).push(i); }); let side = 0;
  for (const p of pts) { const [x, y, z] = p.map ? p.slice(0, 3).map(v => Math.floor(v / B)) : 0; let near = 1e9; for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (let k = -1; k < 2; k++) for (const q of map.get(key(x + i, y + j, z + k)) || []) if (pts[q][4] !== p[4]) near = Math.min(near, len(p, pts[q])); if (near > 25 && near < 220) side++; } o.beside = r2(side / pts.length); o.steep = r2(o.steep / n * 100); o.off = r2(o.off / n * 100); o.km = Math.round(o.km); return o;
}
/** One mountain is raised by hand: what is far from it stays as it was, to the metre. */
function edit(G) {
  const a = random(G, 1, 0), L = new Land(G, a), o = { places: 0, moved: 0, drowned: 0, keys: 0, sameKeys: 0, staleKeys: 0 }; let c = -1; for (let i = 0; i < G.C && c < 0; i++) if (a.height[i] > 150 && a.height[i] < 500 && Array.from(G.nbr.subarray(i * 4, i * 4 + 4)).every(n => a.height[n] > 100) && Math.abs(G.xyz[i * 3 + 2]) < .5) c = i;
  const z = a.height.slice(); z[c] += 900; for (const n of G.nbr.subarray(c * 4, c * 4 + 4)) z[n] += 350; const K = new Land(G, { key: 'raised', height: z }), mid = [...G.xyz.subarray(c * 3, c * 3 + 3)], cell = G.cell_km * 1000;
  for (let s = 0; s < G.C * 3; s++) { const p = L.seat(s), q = K.seat(s); if (!dry(p) || !dry(q) || len(p.dir, mid) < cell * 10.5) continue; o.places++; if (len(p.dir, q.dir) > .5) o.moved++; }
  const ch = K.changed(L); o.changed = r2(ch.reduce((x, y) => x + y) / ch.length * 100);
  // a road's piece has a new name when, and only when, it looks different
  const near = []; for (let s = 0; s < G.C * 3; s += 3) if (dry(L.seat(s)) && dry(K.seat(s)) && len(L.seat(s).dir, mid) < cell * 20 && len(L.seat(s).dir, mid) > cell * 10.5) near.push(s); const P = new Roads(L), Q = new Roads(K, P, ch), F = new Roads(K), look = (w, p) => { const at = { dir: new Float64Array(3), ahead: new Float64Array(3) }, l = []; for (let i = 0; i <= 8; i++) { const s = p.s + p.len * (p.turn ? 1 - i / 8 : i / 8); wayAt(w, s, at); l.push(...at.dir, at.up / KM); } return l; }, seen = new Map(); o.differs = 0;
  for (let i = 1; i < Math.min(near.length, 9); i++) { const x = P.way(near[i - 1], near[i]), y = Q.way(near[i - 1], near[i]), f = F.way(near[i - 1], near[i]); if (!x || !y) continue; if (!f || f.length !== y.length || f.dir.some((e, k) => e !== y.dir[k])) o.differs++; for (const p of x.pieces) seen.set(p.key, look(x, p)); for (const p of y.pieces) { o.keys++; const s = seen.get(p.key); if (s) { o.sameKeys++; if (look(y, p).some((e, k) => Math.abs(e - s[k]) * KM > .2)) o.staleKeys++; } } }
  const under = a.height.slice(); under.fill(-500, 0, G.C >> 1); const D = new Land(G, { key: 'under', height: under }); const s = D.seat(30); o.drowned = s && s.drowned && Math.abs(hyp(s.dir) - 1) < 1e-9 ? 1 : 0; o.nobody = L.seat(undefined) === null && L.seat(-4) === null ? 1 : 0; return o;
}

// ---- the source with its workers, as a page has it -----------------------------------------------------------------------
const hire = () => { const w = new Worker(`globalThis.WorkerGlobalScope = Object; globalThis.self = globalThis; const { parentPort, workerData } = require('node:worker_threads'), wait = []; globalThis.postMessage = (m, t) => parentPort.postMessage(m, t); parentPort.on('message', data => globalThis.onmessage ? globalThis.onmessage({ data }) : wait.push(data)); import(workerData).then(() => { for (const data of wait) globalThis.onmessage({ data }); });`, { eval: true, workerData: String(new URL('worker.js', home)) }), o = { onmessage: null, onerror: null, postMessage: (m, t) => w.postMessage(m, t), terminate: () => w.terminate() }; w.on('message', data => o.onmessage?.({ data })); w.on('error', e => o.onerror?.(e)); return o; };
const wait = ms => new Promise(f => setTimeout(f, ms));
async function source(G) {
  const o = {}, t0 = performance.now(), A = random(G, 1, 0), raise = k => { const h = A.height.slice(); let c = 40; while (h[c] < 200) c++; h[c] += 100 * k; return { key: 'edit' + k, height: h }; }, S = new LandSource(G, { workers: 2, make: hire, keep: 8 }), shown = []; S.on(L => shown.push(L.key));
  S.set(A); const early = await S.early; o.early = early.length; o.earlyBefore = S.now === null; const p = S.tile(0, 0, 0, 0, 64, 0), first = await p; o.first = first.h.length > 0; const same = S.now.tile(0, 0, 0, 0, 128).h; o.sameEarly = early[0].h.every((h, i) => Math.abs(h - same[i]) < .01);
  // edits come faster than lands are built: some are shown on the way, the last one always, and squares go on arriving
  const nulls = []; let tiles = 0; const ask = async i => { const t = await S.tile(i % 6, 6, i % 64, i * 7 % 64); if (!t) nulls.push(i); tiles++; }; const jobs = []; for (let k = 1; k <= 14; k++) { S.set(raise(k)); for (let i = 0; i < 12; i++) jobs.push(ask(k * 12 + i)); await wait(60); } while (!S.settled) await wait(20); await Promise.all(jobs); o.edits = 14; o.shown = shown.length; o.last = shown.at(-1); o.nulls = nulls.length; o.tiles = tiles;
  // what is asked for again more urgently comes sooner; what is forgotten does not come
  const order = [], q = Array.from({ length: 60 }, (_, i) => { const p = S.tile(2, 7, i, 5, 32, 100 + i); p.then(t => { if (t) order.push(i); }); return p; }); S.tile(2, 7, 55, 5, 32, 0); S.forget(q[50]); o.forgot = await q[50] === null; await Promise.all(q); o.raised = order.indexOf(55); o.held = r2(S.held / 1e6);
  o.none = await S.way(3 * G.C + 5, 7) === null; const w = S.trees(1, 9, 200, 200); o.trees = (await w).n >= 0; S.dispose(); o.after = await S.tile(0, 0, 0, 0) === null;
  // a worker whose land is gone already answers with nothing, even before the page has heard of the new one: the square must be asked for again
  let refuse = 2; const late = () => { const w = hire(), post = w.postMessage.bind(w); w.postMessage = (q, l) => { if (q.do === 'tile' && q.level === 9 && refuse-- > 0) { setTimeout(() => w.onmessage({ data: { id: q.id, r: null } })); return; } post(q, l); }; return w; };
  const Q = new LandSource(G, { workers: 2, make: late }); Q.set(A); while (!Q.settled) await wait(20); o.lateAnswer = !!await Q.tile(0, 9, 3, 3); Q.dispose(); o.ms = Math.round(performance.now() - t0); return o;
}
/** The trees of a square against the shares of ground `cover` promises, and thinned. */
function woods(L) { let worst = 0, thin = 0, n = 0; for (let c = 100; c < L.grid.C && n < 6; c += 611) { const s = L.seat(c * 3); if (!dry(s)) continue; const q = { ...faceCoords(...s.dir) }, i = Math.floor((q.a + 1) * 256), j = Math.floor((q.b + 1) * 256), T = trees(L, q.f, 9, i, j); if (T.n < 3500) continue; n++; for (const F of [.1, .4, .8]) { let want = 0, got = 0, tenth = 0; const m = Math.floor(T.n / 10); for (let k = 0; k < T.n; k++) { want += cover(F, grove(T.dir[k * 3], T.dir[k * 3 + 1], T.dir[k * 3 + 2]), soft()); if (T.least[k] < F) { got++; if (k < m) tenth++; } } worst = Math.max(worst, Math.abs(want - got) / T.n); thin = Math.max(thin, Math.abs(tenth * 10 - got) / T.n); } } return { squares: n, worst: r2(worst), thin: r2(thin) }; }

/** Water and the ground beside it. above: where a river stands over a metre higher than the ground 1, 3 or 6 m from its edge; dry: where its line runs on and there is no water; bay: where it runs on through the sea; low: places for towns that lie below the water going by. */
function banks(L) {
  const R = L.rivers, S = R.spot, q = new Float64Array(8), o = { looked: 0, above: 0, dry: 0, bay: 0, places: 0, low: 0, worst: 0, where: [] }, at = (x, y, z) => { const l = Math.sqrt(x * x + y * y + z * z); return L.water(x / l, y / l, z / l, W); }, tell = (...a) => { if (o.where.length < 6) o.where.push(a.join(' ')); };
  for (let r = 0; r < R.n; r++) { const end = R.end[r] >= 2 ? R.meets?.[r] || R.mouth[r] : 24; let bay = 0; for (let u = .125; u < end; u += .25) {
    L.along(r, u, q); const [x, y, z, a, b, c, level, half] = q; at(x, y, z); o.looked++; if (W.kind === 'sea' && u < end - 1 && R.end[r] === 2 && u > 1 && (end - u) * R.len[r] / 24 > R.half[r * 25 + Math.ceil(end)] * 13 /* so far a mouth opens its banks (`firths`): there river and sea are one water */) { if (++bay === 2) { o.bay++; tell('bay', r, u); } } else bay = 0; if (!W.kind) { o.dry++; tell('dry', r, u); } if (W.reach !== r || W.kind !== 'river') continue; let most = 0;
    for (const side of [-1, 1]) for (const m of [1, 3, 6]) { const w = side * (half + m) / 3e5; at(x + (y * c - z * b) * w, y + (z * a - x * c) * w, z + (x * b - y * a) * w); if (!W.kind) most = Math.max(most, level - W.height); } if (most > o.worst) o.worst = most; if (most > 1) { o.above++; tell('above', r, u, most.toFixed(1)); }
  } }
  for (let i = 0; i < S.length; i += 3) { if (!S[i] && !S[i + 1] && !S[i + 2]) continue; o.places++; at(S[i], S[i + 1], S[i + 2]); if (W.kind || W.reach >= 0 && W.bank < 600 && W.height < W.level) { o.low++; tell('low', i / 3, (W.level - W.height).toFixed(2)); } }
  return o;
}
/** The ground beside streams, 60 to 480 m off in six directions: no wall as steep as 250 per cent over 30 m, no crease where the slope changes by 200. Behind a hairpin the hillside had both: nobody's ground there, and the walls of some far valley showed through. */
function scoops(L) {
  const R = L.rivers, q = new Float64Array(8), o = { looked: 0, walls: 0, creases: 0, worst: 0, where: [] }, tell = (...a) => { if (o.where.length < 6) o.where.push(a.join(' ')); }, h = new Float64Array(15);
  for (let r = 0; r < R.n; r++) for (let k = 1; k <= 24 && k < R.gone[r]; k++) {
    L.along(r, k, q); const [x, y, z] = q, l = Math.hypot(x, y) || 1, ex = -y / l, ey = x / l, nx = -z * ey, ny = z * ex, nz = x * ey - y * ex;
    for (let w = 0; w < 6; w++) { const g = w * Math.PI / 3 + k, c = Math.cos(g), s = Math.sin(g), dx = ex * c + nx * s, dy = ey * c + ny * s, dz = nz * s;
      const at = i => { const d = (60 + i * 30) / 3e5, X = x + dx * d, Y = y + dy * d, Z = z + dz * d, n = Math.sqrt(X * X + Y * Y + Z * Z); return L.height(X / n, Y / n, Z / n); }; let rough = false; o.looked++; for (let i = 0; i < 15; i += 2) { h[i] = at(i); if (i && Math.abs(h[i] - h[i - 2]) > 40) rough = true; } if (!rough) continue;          // most ground is gentle, and the rest costs as much again
      for (let i = 1; i < 15; i += 2) h[i] = at(i);
      for (let i = 1; i < 15; i++) { if (!(h[i] > 1 && h[i - 1] > 1)) continue; const up = Math.abs(h[i] - h[i - 1]) / 30, turn = i > 1 && h[i - 2] > 1 ? Math.abs(h[i] - 2 * h[i - 1] + h[i - 2]) / 30 : 0; o.worst = Math.max(o.worst, up, turn); if (up > 2.5) o.walls++; if (turn > 2) o.creases++; if (up > 2.5 || turn > 2) tell(r, k, w, 60 + i * 30, up.toFixed(1), turn.toFixed(1)); } } }
  return o;
}

const out = { lands: [] }, only = process.env.ONLY?.split(','), look = (name, G, rec, sites) => { seed = 7; const L = new Land(G, rec), o = { name }; for (const [k, f] of Object.entries({ ground, rivers, banks, scoops, drawn, roads })) if (!only || only.includes(k)) o[k] = f(L, sites); if (!old && !only) o.woods = woods(L); out.lands.push(o); };
for (const dir of process.argv.slice(2)) { const { G, lands, sites } = read(dir); look(dir.split('/').at(-1), G, lands.at(-1), sites); }
look('random1', grid(48), random(grid(48), 1, 0), {}); if (!only || only.includes('roads')) { // two places with a brook between them at the shore: a road once went through it
  const G = grid(48), L = new Land(G, random(G, 2, 0)), w = new Roads(L).way(5814, 5817), at = { dir: new Float64Array(3), ahead: new Float64Array(3) }; out.brook = 0; for (let s = .75; s < w.length; s += 1.5) { wayAt(w, s, at); if (!at.kind && L.water(...at.dir, W).kind) out.brook++; }
}
if (!old && !only) { out.edit = edit(grid(48)); out.source = await source(grid(24)); }
console.log(JSON.stringify(out));
