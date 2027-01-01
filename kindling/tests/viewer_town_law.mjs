// A town, its roads, its trees and the ground go together: no house or works in a road, no tree in works or where a machine stands, no works off the ground.
// node tests/viewer_town_law.mjs <recording> [how many towns | town,a,b: this town and the road between two others that comes by]. Plain Node. Each of them decides by itself where things go, and all of it is right only if the town
// is set down where its plan was laid: so the land changes here while a plan is on its way, as it does when a recording is opened at a late moment.
import fs from 'node:fs'; import zlib from 'node:zlib'; import { registerHooks } from 'node:module'; import assert from 'node:assert/strict'; import { pathToFileURL } from 'node:url';
const vendor = new URL('../viewer/vendor/three.module.js', import.meta.url).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
const { Grid, M, RELIEF, faceCoords } = await import('../viewer/js/grid.js'), { Land, LandSource, Roads, seats, trees, newWater } = await import('../viewer/js/land/index.js'), T = await import('../viewer/js/town.js'), { berth } = await import('../viewer/js/machine/site.js'), { BODY, asked, seated } = await import('../viewer/js/layers/region.js');
const HOUSES = new Set(['hut', 'gable', 'hip', 'store', 'hall']), WORKS = new Set(['shed', 'mill', 'windmill', 'furnace', 'headframe']), ROAD = 3, SLACK = .3, hyp = Math.hypot;          // ROAD: metres from the middle to the edge of the widest road
const unit = v => { const l = hyp(...v); return v.map(e => e / l); }, seg = (a, b, h) => { const l = hyp(b[0] - a[0], b[1] - a[1]) || 1e-6; return { x: (a[0] + b[0]) / 2, z: (a[1] + b[1]) / 2, c: (b[0] - a[0]) / l, s: -(b[1] - a[1]) / l, u: l / 2, v: h }; };
const boxOf = (k, x, z, y, s) => { const f = T.FOOT[k], c = Math.cos(y), n = Math.sin(y), a = (f[0] + f[2]) / 2 * s, b = (f[1] + f[3]) / 2 * s; return { x: x + c * a + n * b, z: z - n * a + c * b, c, s: n, u: (f[2] - f[0]) / 2 * s, v: (f[3] - f[1]) / 2 * s }; };

/** What is wrong in a town set down at `at` {dir, X, Z}. lines: its roads, [[x, z, up, kind, number]..] each in metres of the plan. */
export function judge(land, plan, at, lines) {
  const W = newWater(), out = { houses: 0, works: 0, trees: 0, inRoad: [], off: [], treeIn: [] }, put = (x, z) => unit([0, 1, 2].map(e => at.dir.toArray()[e] + (at.X.toArray()[e] * x + at.Z.toArray()[e] * z) * M)), true_ = (x, z) => T.foot(plan, put(x, z), [0, 0]);
  const road = []; for (const P of lines) for (let i = 1; i < P.length; i++) if (P[i][3] !== 2 && P[i][4] === P[i - 1][4] + 1) road.push(seg(P[i - 1], P[i], ROAD));          // not its bridges
  const solid = [];
  for (const [k, x, z, yaw, size, height, cat, index, , up] of plan.items) {
    const house = HOUSES.has(k), works = WORKS.has(k); if (!house && !works) continue; const [a, b] = true_(x, z), box = boxOf(k, a, b, yaw, size); house ? out.houses++ : out.works++;
    for (const r of road) if (Math.abs(r.x - a) < r.u + 30 && Math.abs(r.z - b) < r.u + 30 && T.meets(box, r, -SLACK)) { out.inRoad.push([k, cat, index, Math.round(x), Math.round(z)]); break; }
    if (!works) continue; solid.push([box, k]); land.water(...put(x, z), W); let lift = (up - Math.max(0, W.kind === 'lake' ? W.level : W.height)) * RELIEF;          // as region.js tells the pictures: walls go on below the floor, and a mill is dug into its bank
    if (lift > 0) lift = Math.max(0, lift - (k === 'mill' ? 1.5 : 1) * height - .12 * BODY[k][0] * Math.max(size, .4) * RELIEF); else if (k === 'mill') lift = Math.min(0, lift + .6); if (Math.abs(lift) > SLACK) out.off.push([k, +lift.toFixed(2), Math.round(x), Math.round(z)]);
  }
  for (const d of plan.docks || []) if (d) solid.push([berth(d), 'dock']);          // machines stand where the land says
  const clear = new T.Cleared(plan), N = 512, R = 700, had = new Set();
  for (let a = -R; a <= R; a += 100) for (let b = -R; b <= R; b += 100) { const c = faceCoords(...unit([0, 1, 2].map(e => plan.dir[e] + (plan.X[e] * a + plan.Z[e] * b) * M))); had.add([c.f ?? c.face, Math.floor((c.a + 1) / 2 * N), Math.floor((c.b + 1) / 2 * N)].join()); }
  const D = at.dir, X = at.X, Z = at.Z, near = 20;
  for (const q of had) { const [f, i, j] = q.split(',').map(Number), t = trees(land, f, 9, i, j, true);
    for (const g of [t, t.young]) for (let k = 0; k < g.n; k++) {
      if (g.least[k] > .99) continue; const d = [g.dir[k * 3], g.dir[k * 3 + 1], g.dir[k * 3 + 2]], [a, b] = T.foot(plan, d, [0, 0]); if (Math.abs(a) > R || Math.abs(b) > R) continue; const big = g.size[k] ** 2 * (3 - 2 * g.size[k]), tall = 7 + 11 * big, r = .12 * .6 * tall;
      const hit = solid.find(([s]) => Math.abs(s.x - a) < near && Math.abs(s.z - b) < near && T.meets(s, { x: a, z: b, c: 1, s: 0, u: r, v: r }, -SLACK)); out.trees++; if (!hit) continue;
      const dx = (d[0] - D.x) / M, dy = (d[1] - D.y) / M, dz = (d[2] - D.z) / M; if (!clear.at(dx * X.x + dy * X.y + dz * X.z, dx * Z.x + dy * Z.y + dz * Z.z, null, 1 + .3 * tall)) out.treeIn.push([hit[1], Math.round(a), Math.round(b)]); } }
  return out;
}
/** The record of the land at one of the moments of a recording. */
export function record(dir, m, G, which) {
  const C = G.C; let raw = fs.readFileSync(dir + '/' + m.land.at(which).path); try { raw = zlib.gunzipSync(raw); } catch { /* plain */ }
  const a = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
  if (raw.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  return { key: String(which), height, z, river: new Uint8Array(a, 3 * C, C), down };
}
/** A way as a town's plan sees it. */
export const lineOf = (plan, w) => { const P = [], d = plan.dir; for (let i = 0; i < w.n; i++) { const q = w.dir.subarray(i * 3, i * 3 + 3); if (hyp(q[0] - d[0], q[1] - d[1], q[2] - d[2]) < 700 * M) P.push([...T.foot(plan, q, [0, 0]).slice(0, 2), w.up[i], w.kind[i], i]); } return P; };

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const dir = process.argv[2], one = process.argv[3]?.includes(',') ? process.argv[3].split(',').map(Number) : null, most = one ? 1 : +(process.argv[3] || 12), m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), sites = JSON.parse(fs.readFileSync(dir + '/sites.json')), S = [...seats(sites)], first = new Land(G, record(dir, m, G, 0)), last = new Land(G, record(dir, m, G, -1)), roads = new Roads(last);
  const moved = n => { const a = first.seat(n), b = last.seat(n); return !a || !b || b.drowned ? -1 : hyp(...b.dir.map((v, i) => v - a.dir[i])) / M; }, L = S.map(([uid, n]) => [uid, n, moved(n)]).filter(l => l[2] >= 0).sort((a, b) => b[2] - a[2]), pick = one ? L.filter(l => l[0] === one[0]) : [...new Set([...L.filter(l => l[2] > 2).slice(0, most >> 1), ...L.filter(l => l[2] < .1)])].slice(0, most);          // half of them such as the change of the land moved
  // the page as it opens: the first land stands, the towns are asked for, and the last land comes before their plans do
  const source = new LandSource(G, { workers: 0 }), P = pick.map(([uid, n]) => ({ uid, seat: n, land: null, wait: null, plan: null, at: null })), ask = () => { for (const p of P) asked(p, source, p.uid, 1, r => { p.at = seated(r); }); };
  source.set(record(dir, m, G, 0)); await new Promise(go => source.on(go)); if (m.land.length > 1) { source.set(record(dir, m, G, -1)); ask(); await new Promise(go => { let k = 0; source.on(() => { if (k++) go(); }); }); } ask(); while (P.some(p => p.wait)) await Promise.all(P.map(p => p.wait));
  const sum = { towns: 0, moved: 0, houses: 0, works: 0, trees: 0, inRoad: 0, off: 0, treeIn: 0 }, bad = [];
  for (const [i, p] of P.entries()) {
    if (!p.plan) continue; sum.towns++; if (pick[i][2] > 2) sum.moved++; const me = last.seat(p.seat).dir, far = n => hyp(...last.seat(n).dir.map((v, e) => v - me[e])), ways = L.filter(l => l[1] !== p.seat && far(l[1]) < .2).sort((a, b) => far(a[1]) - far(b[1])).slice(0, 5).map(l => roads.way(p.seat, l[1])).concat(one ? [roads.way(...one.slice(1).map(u => S.find(s => s[0] === u)[1]))] : []).filter(Boolean);
    assert.ok(hyp(...p.at.dir.toArray().map((v, e) => v - me[e])) / M < .01, `${sites[p.uid]?.name || p.uid} stands ${(hyp(...p.at.dir.toArray().map((v, e) => v - me[e])) / M).toFixed(1)} m from its place`);
    const r = judge(last, p.plan, p.at, ways.map(w => lineOf(p.plan, w))); for (const k of ['houses', 'works', 'trees']) sum[k] += r[k]; for (const k of ['inRoad', 'off', 'treeIn']) { sum[k] += r[k].length; if (r[k].length) bad.push([k, sites[p.uid]?.name, r[k][0]]); }
  }
  source.dispose(); console.log(JSON.stringify(sum)); assert.deepEqual([sum.inRoad, sum.off, sum.treeIn], [0, 0, 0], 'houses in roads, works off the ground, trees in works: ' + JSON.stringify(bad.slice(0, 5))); process.exit(0);
}
