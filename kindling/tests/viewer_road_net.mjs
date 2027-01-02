// All roads of a recording as one net: two that go the same way are one road, which parts once. No two beside each other for hundreds of metres, none that part and meet again and again, no thin loops.
// node tests/viewer_road_net.mjs runs/<recording> [..]: every road that trade ever used there. Plain Node, 1 to 10 minutes each. `viewer_town_law.mjs --all` asks the same of all recordings, before a release.
// VIEWER=<folder of another viewer>: the same questions to other code. Ends with 1 when something is worse than LAWS allow.
import fs from 'node:fs'; import path from 'node:path'; import { registerHooks } from 'node:module'; import { pathToFileURL } from 'node:url';
const KM = 300000;
/** double: metres of road that run beside another, 2.5 to 60 m off and at less than 25 degrees to it, for more than 200 m at a stretch, on each kilometre (two roads that fork at 17 degrees or more have none).
 *  eyes: places on 1000 km where two roads part by more than 8 m and are one again within 600 m. loops: the same within 5 km, whatever lies between (a way round a hill is one). back: where one road comes back beside itself. */
export const LAWS = { double: 2.5, eyes: 5.5, loops: 13, back: 1 };

/** ways: what `Roads.way` gives, each with `by`, its name. */
export function net(ways, { near = 60, least = 200 } = {}) {
  const keys = new Map(), P = [], S = [], runs = [], where = i => { const e = S[i], l = Math.hypot(e.x, e.y, e.z); return [Math.asin(e.z / l), Math.atan2(e.y, e.x)].map(v => (v * 180 / Math.PI).toFixed(4)).join(','); };
  const seq = ways.map(w => w.pieces.map(q => {          // each piece once, as points 10 m apart; a way is a row of them
    let k = keys.get(q.key); if (k === undefined) {
      keys.set(q.key, k = P.length); const n = Math.max(1, Math.round(q.len / 10)), from = S.length; let j = 0;
      for (let i = 0; i <= n; i++) { const m = q.s + q.len * (q.turn ? n - i : i) / n; while (j < w.n - 2 && w.s[j + 1] < m) j++; while (j > 0 && w.s[j] > m) j--; const t = Math.min(1, Math.max(0, (m - w.s[j]) / (w.s[j + 1] - w.s[j] || 1))), at = e => (w.dir[j * 3 + e] * (1 - t) + w.dir[j * 3 + 3 + e] * t) * KM; S.push({ x: at(0), y: at(1), z: at(2), sea: w.kind[j] === 2 || w.kind[j + 1] === 2, p: k }); }
      for (let i = from; i < S.length; i++) { const a = S[Math.max(from, i - 1)], b = S[Math.min(S.length - 1, i + 1)], l = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z) || 1; S[i].u = [(b.x - a.x) / l, (b.y - a.y) / l, (b.z - a.z) / l]; } P.push({ from, to: S.length - 1, len: q.len });
    } return [k, q.turn]; })), W = (ways.length >> 5) + 1, on = P.map(() => new Uint32Array(W)); seq.forEach((q, i) => { for (const [k] of q) on[k][i >> 5] |= 1 << (i & 31); });
  // what lies beside each point: the nearest road that is another (beside), which ways go through the same spot (same), and which at least close by (by)
  const cell = near + 15, H = new Map(), slot = (x, y, z) => (x * 73856093 ^ y * 19349663 ^ z * 83492791) | 0; S.forEach((e, i) => { if (e.sea) return; const h = slot(Math.floor(e.x / cell), Math.floor(e.y / cell), Math.floor(e.z / cell)); (H.get(h) || H.set(h, []).get(h)).push(i); });
  const beside = new Float32Array(S.length).fill(1e9), same = [], by = [];
  S.forEach((e, i) => { const s = same[i] = on[e.p].slice(), b = by[i] = on[e.p].slice(), seen = new Map(), X = Math.floor(e.x / cell), Y = Math.floor(e.y / cell), Z = Math.floor(e.z / cell); if (e.sea) return;
    for (let q = 0; q < 27; q++) for (const j of H.get(slot(X + q % 3 - 1, Y + Math.floor(q / 3) % 3 - 1, Z + Math.floor(q / 9) - 1)) || []) { const o = S[j]; if (o.p === e.p) continue; const x = e.x - o.x, y = e.y - o.y, z = e.z - o.z, l = x * o.u[0] + y * o.u[1] + z * o.u[2]; if (l > 6 || l < -6) continue; const d = Math.sqrt(Math.max(0, x * x + y * y + z * z - l * l)); if (!(d >= (seen.get(o.p)?.[0] ?? 1e9))) seen.set(o.p, [d, Math.abs(o.u[0] * e.u[0] + o.u[1] * e.u[1] + o.u[2] * e.u[2])]); }
    for (const [p, [d, c]] of seen) { if (d < 8) for (let w = 0; w < W; w++) { b[w] |= on[p][w]; if (d < 2.5) s[w] |= on[p][w]; } if (d > 2.5 && d < near && c > .9 && d < beside[i]) beside[i] = d; } });
  const counted = new Uint8Array(S.length), places = new Map(), pairs = new Set(), back = new Map();
  seq.forEach((Q, w) => {
    let run = [], gap = 0, s = 0; const close = () => { if (run.length * 10 > least) { const fresh = run.filter(i => !counted[i]); for (const i of fresh) counted[i] = 1; if (fresh.length > run.length / 2) runs.push({ m: run.length * 10, off: Math.round(run.reduce((a, i) => a + beside[i], 0) / run.length), road: ways[w].by, at: where(run[run.length >> 1]) }); } run = []; };
    const with_ = new Uint32Array(W), left = new Map(), line = [];
    for (const [k, turn] of Q) for (let r = P[k], i0 = 0, n = r.to - r.from; i0 <= n; i0++) {
      const i = turn ? r.to - i0 : r.from + i0, e = S[i]; if (i0) s += r.len / n; if (i0 || !line.length) line.push(i);
      if (beside[i] < near) { run.push(i); gap = 0; } else if (run.length && (gap += 10) > 30) close();
      for (let x = 0; x < W; x++) {
        for (let b = same[i][x] & ~with_[x]; b; b &= b - 1) { const o = x * 32 + 31 - Math.clz32(b & -b); if (o === w) continue; const l = left.get(o); if (!l) continue; left.delete(o); if (s - l.s > 5000) continue; const A = S[l.i], key = [A, e].map(q => [q.x, q.y, q.z].map(v => Math.round(v / 60)).join()).sort().join('|'), was = places.get(key); pairs.add(Math.min(w, o) * 1e5 + Math.max(w, o)); if (!was || was.m > s - l.s) places.set(key, { m: Math.round(s - l.s), roads: ways[w].by + ' and ' + ways[o].by, at: where(l.i), to: where(i) }); }
        const gone = with_[x] & ~by[i][x]; for (let b = gone; b; b &= b - 1) left.set(x * 32 + 31 - Math.clz32(b & -b), { s, i }); with_[x] = with_[x] & ~gone | same[i][x]; } } close();
    for (let a = 0; a < line.length; a++) for (let b = a + 12; b < Math.min(line.length, a + 200); b++) { const A = S[line[a]], B = S[line[b]], d = Math.hypot(A.x - B.x, A.y - B.y, A.z - B.z); if (A.sea || B.sea) continue; if (d > 600) b += 20; else if (d < 60 && d < (b - a) * 10 / 6) { const m = S[line[a + b >> 1]], key = [m.x, m.y, m.z].map(v => Math.round(v / 250)).join(); if (!back.has(key)) back.set(key, { m: (b - a) * 10, road: ways[w].by, at: where(line[a]) }); } }
  });
  const km = P.reduce((a, p) => a + p.len, 0) / 1000, L = [...places.values()].sort((a, b) => a.m - b.m); return { km, double: runs.reduce((a, r) => a + r.m, 0), pairs: pairs.size, eyes: L.filter(l => l.m < 600).length, loops: L.length, back: back.size, runs: runs.sort((a, b) => b.m - a.m), places: L, turns: [...back.values()] };
}
/** Which laws it breaks. Of a few roads none is measured by the kilometre. */
export function broken(r) { const per = Math.max(r.km, 1500); return [['double', r.double / per], ['eyes', r.eyes * 1000 / per], ['loops', r.loops * 1000 / per], ['back', r.back]].filter(([k, v]) => !(v <= LAWS[k])).map(([k, v]) => `${k} ${v.toFixed(1)} (at most ${LAWS[k]})`); }
export const tell = r => `${r.km.toFixed(0)} km | ${(r.double / 1000).toFixed(1)} km beside another road (longest ${r.runs[0]?.m || 0} m), ${r.pairs} pairs meet again after parting, at ${r.loops} places, ${r.eyes} of them thin; ${r.back} come back beside themselves`;

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const home = process.env.VIEWER ? pathToFileURL(path.resolve(process.env.VIEWER) + '/') : new URL('../viewer/', import.meta.url), vendor = new URL('vendor/three.module.js', home).href; registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
  const { Grid } = await import(new URL('js/grid.js', home)), { Land, Roads, seats } = await import(new URL('js/land/index.js', home)), { record, history } = await import('./viewer_town_law.mjs'); let bad = 0;
  for (const dir of process.argv.slice(2).map(d => path.resolve(d))) {
    const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), S = seats(JSON.parse(fs.readFileSync(dir + '/sites.json'))), land = new Land(G, record(dir, m, G, -1)), roads = new Roads(land), dry = u => { const s = S.has(u) && land.seat(S.get(u)); return s && !s.drowned; }, { pairs } = await history(dir), ways = [];
    for (const k of pairs.keys()) { const [a, b] = k.split('-').map(Number); if (!dry(a) || !dry(b)) continue; const w = roads.way(S.get(a), S.get(b)); if (w) ways.push(Object.assign(w, { by: k })); }
    const r = net(ways), b = broken(r); if (b.length) bad = 1; console.log(`${b.length ? 'WRONG' : 'right'} ${path.basename(dir)}: ${ways.length} roads, ${tell(r)}${b.length ? ' | ' + b.join(', ') : ''}`); for (const l of [...r.runs.slice(0, b.length ? 5 : 2), ...r.places.slice(0, b.length ? 5 : 2), ...r.turns.slice(0, 2)]) console.log('    ' + JSON.stringify(l));
  } process.exit(bad);
}
