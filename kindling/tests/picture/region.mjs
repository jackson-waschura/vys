// Woods, wayside, seasons and bridges, asked without a browser what eyes found wrong with them (viewer/js/layers/region.js, props.js, shaders/season.js).
//   node tests/picture/region.mjs [recording folder]            VIEWER=<folder of another viewer>: the same questions to other code
import fs from 'node:fs'; import zlib from 'node:zlib'; import { registerHooks } from 'node:module';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: at('vendor/three.module.js'), shortCircuit: true, format: 'module' } : next(name, ctx) });
globalThis.window ||= { addEventListener() {}, removeEventListener() {} }; globalThis.document ||= { body: {} };
const THREE = await import('three'), { Grid } = await import(at('js/grid.js')), { Land, seats, Roads } = await import(at('js/land/index.js')), Region = await import(at('js/layers/region.js')), { span, shape, PART } = await import(at('js/props.js'));
const M = 1 / 300000; let bad = 0; const say = (what, ok, note) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}: ${note}`); if (!ok) bad++; }, dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / M;

// a tree stands on the ground in each of its shapes, and what is drawn of it from afar has the outline of the near one
for (const k of ['broad', 'conifer']) for (const far of [0, 1, 2]) { const g = shape(k, far); g.computeBoundingBox(); const b = g.boundingBox, whole = shape(k, 0); whole.computeBoundingBox(); say(`${k}, ${['near', 'farther', 'far'][far]}, stands on the ground`, b.min.y <= 0, `begins ${b.min.y.toFixed(2)} m above it`); say(`${k}, ${['near', 'farther', 'far'][far]}, is as tall`, Math.abs(b.max.y / whole.boundingBox.max.y - 1) < .12, `${b.max.y.toFixed(1)} m`); }

// grass and stones stay where they are when the middle of the view crosses the edge of a face of the cube
if (Region.wildPlaces) {
  const set = c => { const m = new Map(); for (const [d, i, j, f] of Region.wildPlaces(c, 130, 5.2)) m.set(`${f}/${i}/${j}`, [...d]); return m; }, at = (la, lo) => { la *= Math.PI / 180; lo *= Math.PI / 180; return { x: Math.cos(la) * Math.cos(lo), y: Math.cos(la) * Math.sin(lo), z: Math.sin(la) }; };
  for (const [what, la, lo] of [['an edge', -33.891289, -135], ['a corner', 35.2644, 135], ['inside a face', 10, 12], ['the pole', 89.99999, 3]]) {
    const d = 1e-7 * 180 / Math.PI * 3, a = set(at(la, lo - d)), b = set(at(la, lo + d)), c = at(la, lo), near = [...a].filter(([, p]) => dist(p, [c.x, c.y, c.z]) < 125), kept = near.filter(([k, p]) => b.has(k) && dist(p, b.get(k)) < .01).length, here = near.length / (Math.PI * 125 ** 2) * 5.2 ** 2;
    say(`the same tufts on both sides, ${what}`, near.length > 1000 && kept === near.length, `${kept} of ${near.length} places stay`); say(`grass is as thick, ${what}`, here > .9 && here < 1.55, `${here.toFixed(2)} times as thick as in the middle of a face`);
  }
} else say('the same tufts on both sides', false, 'the grid of the grass belongs to the face under the middle of the picture');

// leaves turn in autumn, not in spring
try {
  const { fallOf, falling } = await import(at('js/shaders/season.js')); for (const [name, z, lo, hi, want] of [['northern spring', .7, .02, .3, 0], ['northern autumn', .7, .47, .73, 1], ['southern spring', -.7, .52, .8, 0], ['southern autumn', -.7, -.03, .23, 1], ['the equator', 0, 0, 1, 0]]) { let far = 0; for (let p = lo; p <= hi; p += .02) far = Math.max(far, Math.abs(falling(z, fallOf(p * 52, {})) - want)); say(`leaves in ${name}`, far < .05, `${far.toFixed(2)} away from ${want ? 'all may turn' : 'none turns'}`); }
  let jump = 0; for (let p = 0; p < 3; p += .005) jump = Math.max(jump, Math.abs(falling(.7, fallOf(p * 52, {})) - falling(.7, fallOf((p + .005) * 52, {})))); say('leaves turn by and by', jump < .12, `${jump.toFixed(2)} in two hundredths of a season`);
} catch (e) { say('leaves know spring from autumn', false, 'they go by how warm it is alone'); }

// where a bridge begins the road is as wide as it was, on the same line, and ends on the ground
const dir = process.argv[2] || new URL('../../runs/tot', import.meta.url).pathname;
if (fs.existsSync(dir + '/manifest.json')) {
  const m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), C = G.C; let raw = fs.readFileSync(dir + '/' + m.land.at(-1).path); try { raw = zlib.gunzipSync(raw); } catch { /* plain */ }
  const a = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null; if (raw.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
  const land = new Land(G, { key: 'x', height, z, river: new Uint8Array(a, 3 * C, C), down }), S = seats(JSON.parse(fs.readFileSync(dir + '/sites.json'))), roads = new Roads(land), all = [...S.values()].filter(s => land.seat(s) && !land.seat(s).drowned).slice(0, 30), seen = new Set(); let wide = 0, high = 0, n = 0, where = ''; const half = 2.5;
  for (const p of all) for (const q of all) { if (p >= q || n >= 25 || dist(land.seat(p).dir, land.seat(q).dir) > 5e4) continue; const w = roads.way(p, q); if (!w) continue; for (const c of w.crossings) {
    if (c.kind !== 'bridge' || seen.has(c.id)) continue; seen.add(c.id); n++; const Y = new THREE.Vector3(...c.place), X = new THREE.Vector3(...c.dir); X.addScaledVector(Y, -X.dot(Y)).normalize(); const o = Region.spec(c, X, Y, new THREE.Vector3().crossVectors(X, Y), land, [w], half), g = span(o), P = g.attributes.position, N = g.attributes.normal, A = g.attributes.aPart;
    for (const r of o.ramps) { const first = r[0], last = r.at(-1); let foot = 0; for (let i = 0; i < P.count; i++) { if (N.getY(i) < .9 || ![PART.earth, PART.way].includes(A.getX(i)) || A.getX(i) === PART.way && Math.abs(A.getY(i)) > half + .01) continue; const x = P.getX(i), zz = P.getZ(i); if (Math.sign(x) !== Math.sign(first[0]) || Math.abs(x) <= Math.abs(first[0]) + .6) continue;
      let off = 1e9; for (let k = 1; k < r.length; k++) { const ex = r[k][0] - r[k - 1][0], ez = r[k][2] - r[k - 1][2], t = Math.max(0, Math.min(1, ((x - r[k - 1][0]) * ex + (zz - r[k - 1][2]) * ez) / (ex * ex + ez * ez))); off = Math.min(off, Math.hypot(x - r[k - 1][0] - ex * t, zz - r[k - 1][2] - ez * t)); } if (off > wide) { wide = off; where = c.id; } if (Math.hypot(x - last[0], zz - last[2]) < half + .1) foot = Math.max(foot, off); }
      if (Math.abs(foot - half) > .12) { wide = Math.max(wide, half + Math.abs(foot - half)); where = c.id; } high = Math.max(high, Math.abs(last[1] - last[3])); }
  } }
  say('a bridge is reached on the road', n > 0 && wide < half + .12, `${n} bridges, the approach lies ${wide.toFixed(2)} m from the middle at most or at its foot, the road ${half} (${where})`); say('a ramp ends on the ground', high < .35, `${high.toFixed(2)} m above it at most`);
}
process.exit(bad ? 1 : 0);
