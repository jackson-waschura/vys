// Which roads there are and what goes on them (viewer/js/ways.js), measured on a recording: node tests/viewer_flows.mjs <recording> [frame]
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import assert from 'node:assert/strict';
import { Data } from '../viewer/js/data.js'; import { Bus } from '../viewer/js/bus.js'; import { Grid, M, groundRadius } from '../viewer/js/grid.js';
import { LandSource, wayAt, newWater } from '../viewer/js/land/index.js'; import { Ways, Line } from '../viewer/js/ways.js';

const dir = process.argv[2], server = http.createServer((q, r) => { const f = path.join(dir, q.url); if (!fs.existsSync(f)) { r.writeHead(404).end(); return; } r.end(fs.readFileSync(f)); }); await new Promise(ok => server.listen(0, '127.0.0.1', ok));
const until = async (f, ms = 120000) => { const t = Date.now(); let v; while (!(v = f())) { if (Date.now() - t > ms) throw new Error('timeout: ' + f); await new Promise(r => setTimeout(r, 3)); } return v; };
const data = new Data(new Bus(), { memoryMB: 900 }); await data.open(`http://127.0.0.1:${server.address().port}/`); await until(() => Object.keys(data.sites).length);
const get = i => until(() => { data.focus(i, 1, 0); return data.frame(i); }), T = Math.min(data.frames - 2, +process.argv[3] || Math.round(data.frames * .9)), grid = new Grid(data.n), source = new LandSource(grid, { workers: 0 });
source.set(await until(() => data.land(T))); await until(() => source.now); await until(() => { data.focus(T, 1, 0); return data.keys.size * data.perChunk >= data.frames; });
const land = source.now, view = async t => { const i = Math.floor(t), a = await get(i), b = t > i ? await get(i + 1) : a; return { t, a, b, mix: t - i }; }, state = w => w.list.map(p => `${p.key} ${p.show.toFixed(5)} ${p.use.toFixed(5)}`).sort().join('\n');

// the same moment has the same roads, whichever way one came to it
const one = new Ways(data, source, { now: true }), two = new Ways(data, source, { now: true }), here = await view(T + .4);
for (const t of [0, Math.min(40, T), T / 2, T - 1, T, T + .4]) one.tell(await view(t), .1); for (const t of [data.frames - 1, T + 1, Math.max(0.5, T - 30.5), T + .4]) two.tell(await view(t), .1);
for (const w of [one, two]) do { w.tell(here, .1); await new Promise(r => setTimeout(r, 2)); } while (w.lacking); one.tell(here, .1); two.tell(here, .1);          // both have read the twelve years before
assert.ok(one.list.length > 0, 'there are roads'); assert.equal(state(one), state(two), 'roads depend on the way through time');
// and none comes or goes at one blow
const old = new Map(); let leap = 0; for (let t = Math.max(0, T - 20); t <= T; t += .1) { one.tell(await view(Math.round(t * 10) / 10), .1); const now = new Map(one.list.map(p => [p.key, p.show])); if (old.size) for (const k of new Set([...old.keys(), ...now.keys()])) leap = Math.max(leap, Math.abs((now.get(k) || 0) - (old.get(k) || 0))); old.clear(); for (const [k, v] of now) old.set(k, v); }
assert.ok(leap < .3, `a road changes by ${leap.toFixed(2)} of its strength in a tenth of a frame`);

// their lines, all of them
one.tell(here, .1); const s = land.seat(one.seat.get(one.list[0].a)).dir, look = { x: s[0], y: s[1], z: s[2], dist: 9, eye: { x: s[0] * 1e3, y: s[1] * 1e3, z: s[2] * 1e3 } };
for (const p of one.list) { const w = await source.way(one.seat.get(p.a), one.seat.get(p.b)); if (w) one.lay(p, w, one.seat.get(p.a) < one.seat.get(p.b)); else one.none(p); } one.sort(); const have = one.list.filter(p => p.way); assert.ok(have.length > one.list.length * .7, `${one.list.length - have.length} of ${one.list.length} roads have no way`);
for (const p of have) for (const [uid, i] of [[p.from, 0], [p.to, p.way.n - 1]]) { const q = land.seat(one.seat.get(uid)).dir, d = p.way.dir; assert.ok(Math.hypot(q[0] - d[i * 3], q[1] - d[i * 3 + 1], q[2] - d[i * 3 + 2]) / M < 1, 'a road ends at the seats of its towns, in the right order'); }
// from afar points are left out: none that would be missed
let worst = 0, kept = 0, all = 0; for (const q of one.pieces.values()) for (const least of [2, 30, 200]) { const l = q.line, ix = [...l.points(least)].filter(i => l.worth[i] >= least); all += l.n; kept += ix.length; for (let k = 1; k < ix.length; k++) { const a = ix[k - 1], b = ix[k], P = i => [l.p[i * 3], l.p[i * 3 + 1], l.p[i * 3 + 2]], A = P(a), u = P(b).map((v, d) => v - A[d]), uu = u[0] ** 2 + u[1] ** 2 + u[2] ** 2; for (let i = a + 1; i < b; i++) { const w = P(i).map((v, d) => v - A[d]), t = Math.max(0, Math.min(1, (w[0] * u[0] + w[1] * u[1] + w[2] * u[2]) / uu)); worst = Math.max(worst, Math.hypot(...w.map((v, d) => v - u[d] * t)) / M / least); } } }
assert.ok(worst <= 1.001, `a point ${worst.toFixed(2)} times as far off as allowed was left out`);
// a cart keeps to the right on dry ground or a deck; a boat has water under it
const at = { dir: new Float64Array(3), ahead: new Float64Array(3), up: 0, kind: 0 }, wat = newWater(); let wet = 0, dry = 0, carts = 0, boats = 0, off = 0; const bad = [];
for (const p of have) { const W = p.way, seas = one.seas(p), cross = W.crossings.filter(c => !c.sea).map(c => [c.s - c.length / 2 - 8, c.s + c.length / 2 + 8]);
  for (let x = 60; x < W.length - 60; x += 7) { const sea = seas.find(q => x > q.a && x < q.b), shore = Math.min(1e9, ...seas.map(q => Math.min(Math.abs(x - q.a), Math.abs(x - q.b)))); if (shore < (sea ? 6 : 3)) continue; wayAt(W, x, at); const D = at.dir, A = at.ahead, c = [A[1] * D[2] - A[2] * D[1], A[2] * D[0] - A[0] * D[2], A[0] * D[1] - A[1] * D[0]], k = (sea ? 5 : 1.2) * M, v = D.map((e, d) => e + c[d] * k), l = Math.hypot(...v); land.water(v[0] / l, v[1] / l, v[2] / l, wat);
    if (sea) { boats++; if (!wat.kind) { dry++; } } else { carts++; if (wat.kind && !cross.some(([a, b]) => x > a && x < b)) { wet++; bad.push(`${p.key} at ${x} m, ${wat.kind}`); } if (!at.kind && !cross.some(([a, b]) => x > a - 60 && x < b + 60)) off = Math.max(off, Math.abs(wat.height - at.up)); } } }
assert.equal(wet, 0, `carts in water at ${wet} of ${carts} places: ${bad.slice(0, 4).join('; ')}`);
// every road goes over the water: a deck well above it from bank to bank, no step or cliff up to it
let low = 1e9, stairs = 0; const same = new Map(); for (const p of have) { const W = p.way; for (const c of W.crossings) { const was = same.get(c.id); if (!c.sea) { assert.ok(!was || was.deck === c.deck && was.length === c.length, `two ways see two bridges at ${c.id}`); same.set(c.id, c); } assert.notEqual(c.kind, 'ford', `${p.key} wades at ${c.id}`); if (c.kind !== 'bridge') continue; low = Math.min(low, c.deck - c.level);
  for (let i = 1; i < W.n; i++) { if (Math.abs(W.s[i] - c.s) > c.length / 2 + 40) continue; assert.ok(W.s[i] > W.s[i - 1], 'points in order'); if (Math.abs(W.s[i] - c.s) < c.length / 2 - .1) assert.ok(W.kind[i] === 1 && W.up[i] > c.level + 1, `${p.key} dips into the water at ${c.id}`); else stairs = Math.max(stairs, Math.abs(W.up[i] - W.up[i - 1]) / Math.max(W.s[i] - W.s[i - 1], .5)); } } }
assert.ok(low > 1 && stairs < .8, `lowest deck ${low.toFixed(2)} m, steepest ramp ${stairs.toFixed(2)}`);
console.log(JSON.stringify({ roads: one.list.length, ways: have.length, pieces: one.pieces.size, crossings: one.crossings.size, points: [kept, all], leap: +leap.toFixed(3), carts, boats, 'boats aground': dry, 'cart off the line of the road, m': +off.toFixed(2) })); process.exit(0);
