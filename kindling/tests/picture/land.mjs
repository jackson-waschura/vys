// The land and the camera, asked what the eyes that looked at the picture found wrong with them. Plain Node, no browser.
//   node tests/picture/land.mjs [--only camera,squares,valleys,...] [recording folder...]          (left out: runs/tot)
//   VIEWER=<folder of another viewer>: the same questions to other code, which is how each was seen to fail before it was mended
// Prints one line of JSON, {recording: {part: numbers}}, and a line for all that is worse than allowed (LAWS, at the end).
// The exam (tools/picture_exam.js) and tests/test_picture_land.py run it
import fs from 'node:fs'; import zlib from 'node:zlib'; import { registerHooks } from 'node:module'; import { Worker } from 'node:worker_threads';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: at('vendor/three.module.js'), shortCircuit: true, format: 'module' } : next(name, ctx) });
globalThis.window ||= { addEventListener() {}, removeEventListener() {} }; globalThis.document ||= { body: {} };
const THREE = await import(at('vendor/three.module.js')), { Grid, groundRadius, dirs } = await import(at('js/grid.js')), { CameraRig } = await import(at('js/camera.js')), LAND = await import(at('js/land/index.js')), { Land, newWater, seats, Roads, M } = LAND, { hash } = await import(at('js/land/noise.js'));
const KM = 300000, DEG = Math.PI / 180, r2 = v => Math.round(v * 100) / 100, V = (...a) => new THREE.Vector3(...a);
let seed = 5; const rnd = () => hash(seed++, 41);
const grids = {}, grid = n => grids[n] ||= new Grid(n), dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * KM, unit = v => { const l = Math.hypot(...v); return v.map(e => e / l); }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** From p, m metres in the direction d along the ground. */
const step = (p, d, m) => unit([0, 1, 2].map(i => p[i] + d[i] * m / KM));
const from = (lat, lon) => { const a = lat * DEG, o = lon * DEG; return [Math.cos(a) * Math.cos(o), Math.cos(a) * Math.sin(o), Math.sin(a)]; };
const where = p => [Math.asin(p[2]) / DEG, Math.atan2(p[1], p[0]) / DEG].map(v => +v.toFixed(4)).join(',');
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = grid(m.n_face), C = G.C, unzip = b => { try { return zlib.gunzipSync(b); } catch { return b; } }, { path } = m.land.at(-1), b = unzip(fs.readFileSync(dir + '/' + path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (b.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  return { G, height, z, down, key: path, sites: JSON.parse(fs.readFileSync(dir + '/sites.json')) };
}
const high = r => Array.from({ length: r.G.C }, (_, c) => c).sort((a, b) => r.height[b] - r.height[a]);
const cellDir = (r, c) => [...r.G.xyz.subarray(c * 3, c * 3 + 3)];

// the land's own worker, in Node's kind of worker
const hire = `globalThis.WorkerGlobalScope = Object; globalThis.self = globalThis; const { parentPort, workerData } = require('node:worker_threads'), wait = []; globalThis.postMessage = (m, t) => parentPort.postMessage(m, t); parentPort.on('message', data => globalThis.onmessage ? globalThis.onmessage({ data }) : wait.push(data)); import(workerData).then(() => { for (const data of wait) globalThis.onmessage({ data }); });`;
const make = () => { const w = new Worker(hire, { eval: true, workerData: at('js/land/worker.js') }), o = { postMessage: (m, t) => w.postMessage(m, t), terminate: () => w.terminate() }; w.on('message', data => o.onmessage({ data })); w.on('error', e => { console.error(e); o.onerror?.(e); }); return o; };

const PARTS = {
  /** Two roads side by side, hard corners, fords like steps, cart roads like stairs. Between every town and the nearest others, and PAIRS=<file {links: [[uid, uid]..]}>. */
  roads(r, L) {
    const S = seats(r.sites), roads = new Roads(L), live = Object.keys(r.sites).filter(u => r.sites[u].ended_step == null).map(Number), seat = u => L.seat(S.get(u)), far = (a, b) => dist(seat(a).dir, seat(b).dir), pairs = new Map(), add = (a, b) => pairs.set(Math.min(a, b) + '-' + Math.max(a, b), [a, b]);
    if (process.env.PAIRS) JSON.parse(fs.readFileSync(process.env.PAIRS)).links.forEach(l => add(...l)); else for (const a of live) live.filter(b => b !== a && !seat(b).drowned && !seat(a).drowned).sort((b, c) => far(a, b) - far(a, c)).slice(0, 4).forEach(b => far(a, b) < 9e4 && add(a, b));
    const o = { ways: 0, km: 0, beside: 0, longest: 0, metres: 0, over40: 0, over60: 0, fords: 0, stepped: 0, steep: 0, worst: 0, at: {} }, note = (k, p, v) => { const l = o.at[k] ||= []; l.push([v, where(p)]); l.sort((a, b) => b[0] - a[0]); l.length = Math.min(l.length, 6); }, all = [], known = new Set(), fords = new Set();
    for (const [a, b] of pairs.values()) {
      const w = roads.way(S.get(a), S.get(b)); if (!w) continue; o.ways++; let i = 1; const P = i => [...w.dir.subarray(i * 3, i * 3 + 3)], point = s => { s = Math.max(0, Math.min(w.length, s)); i = 1; { let a = 0, b = w.n - 1; while (b - a > 1) { const m = a + b >> 1; if (w.s[m] <= s) a = m; else b = m; } i = b; } const t = (s - w.s[i - 1]) / (w.s[i] - w.s[i - 1] || 1), A = P(i - 1), B = P(i); return { p: A.map((x, k) => x + (B[k] - x) * t), up: w.up[i - 1] + (w.up[i] - w.up[i - 1]) * t, kind: Math.max(w.kind[i - 1], w.kind[i]) }; };
      for (const c of w.crossings) if (c.kind === 'ford' && !fords.has(c.id)) { fords.add(c.id); o.fords++; let g = 0; for (const side of [-1, 1]) for (let m = 0; m < 24; m += 2) g = Math.max(g, Math.abs(point(c.s + side * (c.half + m + 2)).up - point(c.s + side * (c.half + m)).up) / 2, Math.abs(L.height(...unit(point(c.s + side * (c.half + m + 2)).p)) - L.height(...unit(point(c.s + side * (c.half + m)).p))) / 2); if (g > .3) o.stepped++; note('ford', c.place, r2(g)); }
      for (const q of w.pieces) {
        if (known.has(q.key)) continue; known.add(q.key); let before = null, skip = 0; for (let s = q.s; s < q.s + q.len; s += 6) {
          const { p, up, kind } = point(s); if (kind === 2) { before = null; continue; } o.km += .006; if (skip-- <= 0 && s > 12 && s < w.length - 12) { const x = point(s - 8).p, y = point(s + 8).p, u = unit(p.map((e, k) => e - x[k])), v = unit(y.map((e, k) => e - p[k])), t = Math.acos(Math.min(1, u[0] * v[0] + u[1] * v[1] + u[2] * v[2])) / DEG; if (t > 40) { o.over40++; if (t > 60) o.over60++; note('corner', p, Math.round(t)); skip = 3; } }
          if (before) { const g = Math.abs(up - before.up) / 6; if (g > .3) { o.steep += 6; o.worst = Math.max(o.worst, r2(g)); note('steep', p, r2(g)); } } const y = point(s + 6).p; all.push({ p, d: unit(y.map((e, k) => e - p[k])), key: q.key, s, w: o.ways, kind }); before = { up };
        } } }
    const B = 40 / KM, bin = new Map(), slot = (x, y, z) => x + ',' + y + ',' + z; for (const e of all) { const k = slot(...e.p.map(v => Math.floor(v / B))); (bin.get(k) || bin.set(k, []).get(k)).push(e); }
    // how near is the nearest other road that goes the same way, and is not the very same line? A run of such points is a pair of roads
    let run = 0, last = null; const end = () => { if (run > 90) { o.beside++; o.metres += run; o.longest = Math.max(o.longest, run); note('beside', last.p, run); } run = 0; };
    for (const e of all) { let near = 1e9; const c = e.p.map(v => Math.floor(v / B)); for (let i = 0; i < 27; i++) for (const q of bin.get(slot(c[0] + i % 3 - 1, c[1] + (i / 3 | 0) % 3 - 1, c[2] + (i / 9 | 0) - 1)) || []) { if (q.key === e.key || q.w === e.w || Math.abs(e.d[0] * q.d[0] + e.d[1] * q.d[1] + e.d[2] * q.d[2]) < .94) continue; const x = [0, 1, 2].map(k => q.p[k] - e.p[k]), a = x[0] * e.d[0] + x[1] * e.d[1] + x[2] * e.d[2], side = Math.sqrt(Math.max(0, x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - a * a)) * KM; if (Math.abs(a) * KM < 5 && side < near) near = side; } if (last && (last.key !== e.key && last.w !== e.w || Math.abs(e.s - last.s) > 20)) end(); if (near > 3.5 && near < 26) run += 6; else end(); last = e; } end();
    o.km = Math.round(o.km); return o;
  },
  /** Is the green beside small rivers a sausage: as wide at the spring as further down, and as wide everywhere? Is there a crease where the valley's side meets the land? */
  valleys(r, L) {
    const R = L.rivers, o = { looked: 0, spring: 0, even: 0, crease: 0 }, a = new Float64Array(8), b = new Float64Array(8), e = {}, springs = [], evens = [], mid = l => l.sort((x, y) => x - y)[l.length >> 1];
    const across = (r, u) => { L.along(r, u, a); L.along(r, u + .3, b); const p = [a[0], a[1], a[2]], t = unit([0, 1, 2].map(i => b[i] - a[i])), n = cross(p, t); return m => step(p, n, m); };
    for (let q = 0; q < R.n && o.looked < 220; q += 7) {
      if (R.main[q] >= 0 || R.half[q * (M + 1) + M] > 6 || R.mouth[q] < M) continue; o.looked++; const wide = u => { const at = across(q, u); let n = 0; for (let m = -900; m <= 900; m += 25) { L.look(...at(m), 0, null, e); if (e.valley > .5) n += 25; } return n; };
      const w = [.4, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22].map(wide), low = w.slice(5), mean = low.reduce((x, y) => x + y) / low.length; if (mean < 60) continue; springs.push((w[0] + w[1]) / 2 / mean); evens.push(Math.sqrt(low.reduce((x, y) => x + (y - mean) ** 2, 0) / low.length) / mean);
    }
    // a crease: where a river's say over the land ends, the slope used to break at one line, all round it. So walk across many valleys, measure the way in shares of that distance, and add up how the slope turns there and just before
    const turn = new Float64Array(61), stride = R.data.length / (R.n * (M + 1)); let n = 0; for (let q = 0; q < R.n; q += 3) { if (R.mouth[q] < M || R.half[q * (M + 1) + M] > 12) continue; for (const u of [6, 12, 18]) { const at = across(q, u), rim = R.data[(q * (M + 1) + u) * stride + 3]; for (const side of [-1, 1]) { n++; const h = Array.from({ length: 62 }, (_, i) => L.height(...at(side * i / 50 * rim))); for (let i = 1; i < 61; i++) turn[i] += (h[i - 1] - 2 * h[i] + h[i + 1]) / (rim / 50); } } }
    const by = k => (turn[k] + turn[k + 1]) / 2 / n; o.crease = +Math.max(...[44, 46, 48, 50, 52].map(k => Math.abs(by(k + 2) - by(k)))).toFixed(4); o.spring = r2(mid(springs)); o.even = r2(mid(evens)); return o;
  },
  /** Do bigger rivers swing like a sine wave: seven bends in a row of one length? And how much do the bends of one river differ, as a share of the middle one? */
  wiggle(r, L) {
    const R = L.rivers, o = { looked: 0, alike: 0, spread: 0 }, all = [], b = new Float64Array(8);
    for (let q = 0; q < R.n; q++) {
      if (R.half[q * (M + 1) + M] < 8 || R.mouth[q] < M) continue; const n = 900, P = []; for (let i = 0; i <= n; i++) { L.along(q, i / n * M, b); P.push([b[0], b[1], b[2]]); } const bends = []; let s = 0, last = 0, sign = 0;
      for (let i = 8; i <= n - 8; i++) { const u = [0, 1, 2].map(k => P[i][k] - P[i - 8][k]), v = [0, 1, 2].map(k => P[i + 8][k] - P[i][k]), c = cross(u, v), g = Math.sign(c[0] * P[i][0] + c[1] * P[i][1] + c[2] * P[i][2]); s += dist(P[i], P[i - 1]); if (g !== sign) { if (sign && s - last > 60) bends.push(s - last); last = s; sign = g; } }
      const l = bends.slice(1, -1); if (l.length < 7) continue; o.looked++; const cv = w => { const m = w.reduce((x, y) => x + y) / w.length; return Math.sqrt(w.reduce((x, y) => x + (y - m) ** 2, 0) / w.length) / m; }; all.push(cv(l)); let same = false; for (let k = 0; k + 7 <= l.length; k++) if (cv(l.slice(k, k + 7)) < .12) same = true; o.alike += same;
    }
    o.alike = r2(o.alike / o.looked); o.spread = r2(all.sort((x, y) => x - y)[all.length >> 1]); return o;
  },
  /** Do mountains stand out? How steep the highest twentieth of the land is and the lower half; how far apart in height two places 4 km from each other are up there; and which share of the land lies above the two heights where the colours change. */
  async mountains(r, L) {
    const cells = high(r).filter(c => r.height[c] > 0), pick = (from, to) => Array.from({ length: 60 }, (_, i) => cells[Math.floor(cells.length * (from + (to - from) * i / 60))]), o = {};
    const steep = l => { let s = 0, n = 0; for (const c of l) { const p = cellDir(r, c), x = unit(cross(p, [.3, .5, .81])), y = cross(p, x), g = []; for (let i = 0; i < 49; i++) g.push(L.height(...step(step(p, x, (i % 7 - 3) * 500), y, ((i / 7 | 0) - 3) * 500))); for (let i = 0; i < 49; i++) { if (i % 7 < 6) { s += Math.abs(g[i + 1] - g[i]) / 500; n++; } if (i < 42) { s += Math.abs(g[i + 7] - g[i]) / 500; n++; } } } return +(s / n).toFixed(3); };
    o.high = steep(pick(0, .05)); o.low = steep(pick(.5, 1)); let sum = 0, n = 0; for (const c of pick(0, .05)) { const p = cellDir(r, c), x = unit(cross(p, [.3, .5, .81])), y = cross(p, x); for (let i = 0; i < 24; i++) { const q = step(step(p, x, (rnd() - .5) * 4000), y, (rnd() - .5) * 4000), t = rnd() * 6.28; sum += (L.height(...q) - L.height(...step(step(q, x, Math.cos(t) * 4000), y, Math.sin(t) * 4000))) ** 2; n++; } } o.rise = Math.round(Math.sqrt(sum / n));
    const own = new LAND.LandSource(r.G, { workers: 1, make }); own.set(r); for (let i = 0; i < 400 && !own.now; i++) await new Promise(f => setTimeout(f, 50)); o.pale = own.high || null; o.above = own.high ? own.high.map(m => r2(cells.filter(c => r.height[c] > m).length / cells.length)) : null; own.dispose(); return o;
  },
  /** Gods lift the land while the camera moves and squares are still arriving. When all is quiet, does every square show the land there is?
   *  Whether a square is on its way at the very moment is not left to the speed of the machine: a gate stands between the workers and the page, and lets the news of the new land through only when
   *  squares of the old one, of just the ground that changed, both have come and are not yet taken in (`late`) and are still under way, to arrive after it (`flight`). */
  async squares(r, L) {
    const { Squares } = await import(at('js/layers/squares.js')), gate = { shut: false, news: null, held: [] }, pass = f => { f(); }, asker = new Map(), alive = (t, q) => !t.done && t.q.do === 'tile' && ['face', 'level', 'i', 'j', 'n'].every(k => t.q[k] === q[k]);          // whose answer it is: a square that was forgotten and asked for again is another one, and its old answer is thrown away anyhow
    const gated = () => { const w = make(), o = { postMessage: (m, t) => { if (m.do === 'tile') asker.set(m.id, [...source.asked.values()].find(t => alive(t, m) && source.line.indexOf(t) < 0)); w.postMessage(m, t); }, terminate: () => w.terminate() }; w.onmessage = e => { const go = () => o.onmessage(e), q = source.jobs.get(e.data.id)?.q; if (!gate.shut || !q) go(); else if (q.do === 'build') gate.news = go; else if (q.do === 'tile') gate.held.push({ q, go, r: e.data.r, t: asker.get(e.data.id) }); else go(); }; w.onerror = e => o.onerror?.(e); return o; };
    const source = new LAND.LandSource(r.G, { workers: 2, make: gated }), S = new Squares(source, { slots: 640 }), o = { squares: 0, wrong: 0, old: 0, kept: 0, names: 0, gods: 0, late: 0, flight: 0 }, pause = ms => new Promise(f => setTimeout(f, ms)), town = Object.values(r.sites).find(s => r.height[s.cell] > 5), p = cellDir(r, town.cell), e1 = unit(cross([0, 0, 1], p)), e2 = cross(p, e1), eye = {}, near = Array.from({ length: 16 }, (_, l) => 2.2 / 2 ** l); let turn = 0, moving = false;
    const picture = async most => { if (moving) turn += .05; ['x', 'y', 'z'].forEach((a, i) => { eye[a] = p[i] * 1.004 + (e1[i] * (1 - Math.cos(turn)) + e2[i] * Math.sin(turn)) * .02; }); S.choose(eye, (x, y, z, rr) => Math.hypot(x, y, z) - rr < 1.5, near, 1 / 60, false); S.take(most ?? (moving ? 1 : 9)); S.ease(1 / 60); await pause(16); }, until = async (f, n = 9000, most) => { while (!f() && n--) await picture(most); return f(); };
    source.set(r); await until(() => source.now && S.calm); moving = true; let z = Float32Array.from(r.z);
    const touched = [town.cell, ...r.G.nbr.subarray(town.cell * 4, town.cell * 4 + 4)], lift = e => { z = Float32Array.from(z); for (const c of touched) z[c] += 40; source.set({ ...r, z, height: Int16Array.from(z), key: 'god' + e }); };
    const other = q => { const n = source.now.tile(q.face, q.level, q.i, q.j, 32); return q.h.some((v, i) => Math.abs(v - n.h[i]) > .5); };          // does this square, as it came, show another land than there is now?
    let last = null; { const hear = S.changed.bind(S); S.changed = c => { last = c; if (gate.shut) { o.gods++; o.late += S.come.filter(e => other(e.q)).length; } hear(c); }; }
    lift(0); await until(() => last);                                          // after the first one the ground there is wanted anew: the next finds it on its way
    for (let e = 1; e < 6 || e < 16 && (o.flight < 12 || o.late < 12); e++) {          // five times, and on until enough were caught on their way
      const same = q => source.touched(last, q); gate.shut = true;
      await until(() => S.come.some(c => same(c.q)) && gate.held.some(h => same(h.q)) || (gate.held.length > 1 && !S.come.some(c => same(c.q)) && pass(gate.held.splice(Math.max(0, gate.held.findIndex(h => same(h.q))), 1)[0].go), false), 300, 0);          // 0: nothing is taken in
      moving = false; lift(e); await until(() => gate.news, 2000, 0); gate.news?.(); gate.news = null; await picture(0);          // the eye rests until the news is there: whatever it leaves is forgotten, and nothing would be on its way any more
      // those that come after the news and are of the land before: what does the source give out for them in the end? (whether the camera still looks there does not matter: it is kept for who comes back)
      const asked = []; for (const h of gate.held.splice(0)) { const { t } = h; if (t && !t.done && source.asked.get(t.key) === t && h.r && other(h.r)) { o.flight++; asked.push(t.p); } h.go(); }
      moving = true; gate.shut = false; for (let i = 0; i < 70; i++) await picture(); for (const p of asked) { let q = 0; p.then(v => { q = v; }); await until(() => q !== 0, 2000); if (q && other(q)) o.kept++; }
    }
    moving = false; await until(() => S.calm && source.settled); for (let i = 0; i < 20; i++) await picture(); const now = source.now;
    for (const t of S.map.values()) { const q = now.tile(t.face, t.level, t.i, t.j, 32); let d = 0; for (let i = 0; i < q.h.length; i++) d = Math.max(d, Math.abs(q.h[i] - t.h[i])); o.squares++; if (d > .5) { if (!t.stale) o.wrong++; else if (t.drawn > S.tick - 3) o.old++; } }
    for (const t of source.asked.values()) if (t.done && t.at && t.q.do === 'tile') { const a = (await t.p).rivers.reach, b = now.tile(t.at.face, t.at.level, t.at.i, t.at.j, 32).rivers.reach; if (a.length !== b.length || a.some((e, i) => e !== b[i])) o.names++; }
    S.dispose(); source.dispose(); return o;
  },
  /** Is the point looked at to be seen, whatever hills stand round it? And in the middle of what the panels leave free? */
  camera(r, L) {
    const o = { looked: 0, hidden: 0, off: 0 }, surface = { radius: v => { const w = L.water(v.x, v.y, v.z, W); return groundRadius(w.kind === 'lake' ? Math.max(w.level, w.height) : w.height); } };
    const rigOf = () => { const rig = new CameraRig(new THREE.PerspectiveCamera(), surface, { style: {}, addEventListener() {}, removeEventListener() {}, getBoundingClientRect: () => ({ left: 0, top: 0 }) }, { emit() {} }); rig.resize(412, 915); return rig; }, W = newWater(), places = [from(-7.5166, -152.8125), ...high(r).slice(0, 40).map(c => cellDir(r, c))];
    for (const p of places) for (const km of [2.4, 1.04, .589, .2]) for (const tilt of [35, 55, 78]) {
      const rig = rigOf(); rig.jump({ dir: V(...step(p, unit(cross(p, [.3, .5, .81])), rnd() * 3000)), height_km: km, tilt: tilt * DEG, heading: rnd() * 6 }); for (let i = 0; i < 60; i++) rig.update(1 / 30); o.looked++;
      const F = rig.focus.clone().multiplyScalar(surface.radius(rig.focus)), q = V(); let under = 0; for (let k = 2; k < 40; k++) { q.copy(F).lerp(rig.eye, k / 40); const g = surface.radius(q.clone().normalize()); under = Math.max(under, (g - q.length()) / rig.dist); } if (under > .004) o.hidden++;
    }
    for (const km of [250, 20, 2, .4, .08]) { const rig = rigOf(); Object.assign(rig.inset, { top: 56, bottom: 545 }); rig.jump({ dir: V(...places[0]), height_km: km }); for (let i = 0; i < 200; i++) rig.update(1 / 30); const v = rig.focus.clone().multiplyScalar(rig.ground).sub(rig.eye), t = Math.tan(rig.fov / 2 * DEG) * -v.dot(rig.back), y = (1 - v.dot(rig.up) / t) / 2 * 915 + rig.shift.y; o.off = Math.max(o.off, r2(Math.abs(y - (56 + 915 - 545) / 2))); }
    return o;
  }
};
const args = process.argv.slice(2), k = args.indexOf('--only'), only = k >= 0 ? args.splice(k, 2)[1].split(',') : Object.keys(PARTS), out = {};
for (const dir of args.length ? args : [new URL('../../runs/tot', import.meta.url).pathname]) { const r = read(dir), L = new Land(r.G, r), o = out[dir.split('/').filter(Boolean).pop()] = {}; for (const p of only) { seed = 5; const t = Date.now(); o[p] = await PARTS[p](r, L); console.error(p, JSON.stringify(o[p]).slice(0, 1500), Date.now() - t, 'ms'); } }
// what is allowed. Before each was mended, the old land failed every one of these but "steep", which only keeps what there was
const LAWS = {
  camera: { 'the place looked at is behind a hill': o => o.hidden > o.looked * .01, 'it is not in the middle of what the panels leave free': o => o.off > 3 },
  squares: { 'nothing was changed while squares were on their way, so nothing was tried': o => !(o.squares > 300 && o.gods > 4 && o.late > 4 && o.flight > 4), 'squares show a land that is no more': o => o.wrong || o.old || o.kept || o.names },
  valleys: { 'the green is wide at the spring': o => o.spring > .2, 'it is as wide everywhere': o => o.even < .36, 'a crease runs along the end of the valley': o => o.crease > .005 },
  wiggle: { 'big rivers swing like a sine wave': o => o.alike > .5 || o.spread < .33 },
  mountains: { 'steep': o => o.high < 3.5 * o.low, 'mountains rise too little': o => o.rise < 370, 'the colours of the heights are not for the heights of this planet': o => !(o.above && o.above[0] > .2 && o.above[0] < .5 && o.above[1] > .01 && o.above[1] < .1) },
  roads: { 'two roads side by side (where roads part in a round bend some metres of it are fair)': o => o.metres > o.km * 7 || o.longest > 400, 'hard corners': o => o.over60 || o.over40 > 4, 'fords like steps': o => o.stepped > o.fords * .25, 'roads like stairs': o => o.steep > o.km * 2.5 || o.worst > .75 }
};
const wrong = Object.entries(out).flatMap(([n, o]) => Object.entries(o).flatMap(([p, v]) => Object.entries(LAWS[p] || {}).filter(([, f]) => f(v)).map(([say]) => `FAIL ${n}, ${p}: ${say}`)));
console.log(JSON.stringify(out)); if (wrong.length) console.log(wrong.join('\n')); process.exit(wrong.length ? 1 : 0);
