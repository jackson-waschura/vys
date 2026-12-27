// Machines, docks and the ways of people as geometry, without a browser. node viewer_near.mjs [recording...]
// Prints one line of JSON; test_viewer_near.py says what is allowed.
import fs from 'node:fs';
import zlib from 'node:zlib';
import { Grid } from '../viewer/js/grid.js';
import { Land, Roads, seats } from '../viewer/js/land/index.js';
import { Site, PLACE } from '../viewer/js/machine/site.js';
import { compile, sortOf } from '../viewer/js/machine/compile.js';
import { beside } from '../viewer/js/machine/crew.js';
import { plan as docked, dock, stair, within } from '../viewer/js/machine/pit.js';
import { makeLooks } from '../viewer/js/machine/looks.js';
import { Kit } from '../viewer/js/machine/kit.js';
import { readTrain } from '../viewer/js/machine/train.js';
let Town = {}; try { Town = await import('../viewer/js/town.js'); } catch { /* the older plan */ }
if (Town.route) { Site.route = Town.route; Site.foot = Town.FOOT; }

const len = Math.hypot, rnd = (a, b) => { const x = Math.sin(a * 127.1 + b * 311.7) * 43758.5; return x - Math.floor(x); };
function read(dir) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), C = G.C, b = (z => { try { return zlib.gunzipSync(z); } catch { return z; } })(fs.readFileSync(dir + '/' + m.land.at(-1).path)), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), json = f => { try { return JSON.parse(fs.readFileSync(`${dir}/${f}.json`)); } catch { return null; } };
  return { land: new Land(G, LANDS(G, C, a, height)), sites: json('sites') || {}, designs: json('designs') || [], mats: json('mats') || m.mats || [] };
}
/** A land file as data.js reads it. */
function LANDS(G, C, a, height) {
  const z = Float32Array.from(height); let down = null; if (a.byteLength >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), f = new Int8Array(a, 5 * C, C); down = new Int32Array(C); for (let c = 0; c < C; c++) { z[c] += f[c] / 256; down[c] = to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1; } } return { height, z, down, key: 1 };
}
const out = { machines: { looked: 0, grips: 0, reach: [], wade: 0, wetSort: 0, wheelsDry: 0, still: 0 }, docks: { towns: 0, river: 0, none: 0, looked: 0, offLevel: 0, bend: 0, back: 0, apart: 99, crewInRiver: 0, wallsLow: 0, broken: 0, away: 0 }, ways: { asked: 0, none: 0, wet: 0, walls: 0, jump: 0 } };
for (const dir of process.argv.slice(2)) {
  const { land, sites, designs, mats } = read(dir), looks = makeLooks(mats), S = seats(sites), mills = [];
  for (const d of designs) {
    const sort = sortOf(d), m = compile(d, looks, .5, new Kit(.5), readTrain(d), sort === 'water' ? 'river' : 'dry'); out.machines.looked++;
    if (sort === 'water') { mills.push(m); if (!m.water) out.machines.wheelsDry++; } else if (m.water) out.machines.wetSort++;
    for (const s of m.stations) { if (!s.centre || s.kind === 'stoke') continue; const h = s.centre[1] - (s.kind === 'capstan' ? s.y || 0 : s.at[1]), r = s.r || 0; out.machines.grips++; if (s.wade) out.machines.wade++; if (s.kind === 'crank' && (h + r > 2.05 || h < .3) || s.kind !== 'crank' && (h < .4 || h > 1.75)) out.machines.reach.push([d.id, s.kind, +h.toFixed(2), +r.toFixed(2)]); }
  }
  let k = 0; const roads = Town.roadsBy && new Roads(land), all = n => { const g = Town.roadsBy(roads, n); for (;;) { const r = g.next(); if (r.done) return r.value; } };
  for (const [uid, i] of [...S].slice(0, 30)) {
    const seat = land.seat(i); if (!seat || seat.drowned) continue; const plan = roads ? Town.plan(land, i, uid, all(i)) : null, T = new Site(land, uid, seat, plan), D = [0, 1, 2].map(n => T.dock(n)).filter(Boolean), o = out.docks; T.counts = [60, 5, 3, 3, 3, 3, 30, 1]; o.towns++; if (seat.reach >= 0) { o.river++; if (!D.length) o.none++; }
    const boxes = [];
    D.forEach((e, n) => {
      o.away = Math.max(o.away, len(e.x, e.z)); for (const q of D.slice(0, n)) o.apart = Math.min(o.apart, len(q.x - e.x, q.z - e.z)); if (!mills.length) return; const m = mills[k++ % mills.length], yaw = Math.atan2(-e.fz, e.fx), side = Math.sin(yaw) * e.nx + Math.cos(yaw) * e.nz > 0 ? 1 : -1, d = docked(m, side, e.half, e.grade), mid = (d.xs + d.xe) / 2, c = Math.cos(yaw), s = Math.sin(yaw), x = e.x - e.nx * d.edge - e.fx * mid, z = e.z - e.nz * d.edge - e.fz * mid, y = T.rise(e.level, e.x, e.z) - m.water.level, to = (a, b) => [x + c * a + s * b, z + c * b - s * a], g = (a, b) => T.y(...to(a, b)) - y; o.looked++;
      o.offLevel = Math.max(o.offLevel, ...[-6, 0, 6].map(a => Math.abs(T.rise(T.water(...to(mid + a, d.edge * side)).level, ...to(mid + a, d.edge * side)) - y - (m.water.level + e.grade * a))));
      o.bend = Math.max(o.bend, ...[d.xs - d.flare, d.xe + d.flare].map(a => Math.abs(T.water(...to(a, d.edge * side)).bank))); o.back = Math.max(o.back, d.edge + d.back); if (g(mid, -d.back * side) < .8) o.wallsLow++; const mesh = dock(d, g, .5); if (mesh.pos.some(v => !(Math.abs(v) < 40))) o.broken++;
      for (const st of m.stations) { const q = beside(m, st, d); if (!q) continue; if (!within(d, q[0], q[1], .1) || q[1] * side > d.front + .1) o.crewInRiver++; for (const p of stair(d, q[0], q[1]).slice(1)) if (!within(d, p[0], p[2], .05)) o.crewInRiver++; }
      const v = (d.out - d.back) / 2 * side, p = to(mid, v); boxes.push({ x: p[0], z: p[1], c, s, u: (d.xe - d.xs) / 2 + d.flare, v: (d.out + d.back) / 2, m });
    });
    if (!plan) continue; const W = T.walls(boxes), doors = T.solid().filter(b => b.cat === 0 && b.door && /hut|gable|hip|hall/.test(b.kind) && T.counts[0] > b.index).map(b => T.clear([b.ox + b.s * b.door, b.oz + b.c * b.door], W, .35)), w = out.ways;
    for (let n = 0; n < 40; n++) {
      const a = doors[Math.floor(rnd(n, uid) * doors.length)], b = doors[Math.floor(rnd(n, uid + .5) * doors.length)]; if (!a || a === b) continue; w.asked++; const L = T.way(...a, ...b, W); if (!L) { w.none++; continue; }
      let p = [...a, null]; for (const q of L) { const n = Math.ceil(len(q[0] - p[0], q[1] - p[1]) / .7) || 1; for (let j = 1; j < n; j++) { const x = p[0] + (q[0] - p[0]) * j / n, z = p[1] + (q[1] - p[1]) * j / n; if (T.bank(x, z) < 0 && p[2] === null && q[2] === null) w.wet++; if (W.some(o => Math.abs(o.c * (x - o.x) - o.s * (z - o.z)) < o.u && Math.abs(o.s * (x - o.x) + o.c * (z - o.z)) < o.v)) w.walls++; } p = q; } if (len(p[0] - b[0], p[1] - b[1]) > .6) w.jump++;
    }
  }
}
out.machines.reach = { n: out.machines.reach.length, some: out.machines.reach.slice(0, 5) };
console.log(JSON.stringify(out));
