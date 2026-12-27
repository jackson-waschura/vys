// Things that stand in towns, woods and over rivers (viewer/js/layers/region.js, props.js), measured without a browser:
// true sizes, the same outline near and far, bridges clear of the water with their feet on dry ground. node tests/viewer_region.mjs <recording>
import fs from 'node:fs'; import zlib from 'node:zlib'; import { registerHooks } from 'node:module'; import assert from 'node:assert/strict';
const vendor = new URL('../viewer/vendor/three.module.js', import.meta.url).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
const THREE = await import('three'), { Grid } = await import('../viewer/js/grid.js'), { Land, seats, Roads } = await import('../viewer/js/land/index.js'), { spec } = await import('../viewer/js/layers/region.js'), { span, shape } = await import('../viewer/js/props.js');

// how tall and how wide each shape is, in metres: [least height, most, most width]
const SIZE = { hut: [4, 6.5, 8], gable: [5, 8, 10], hip: [5, 8.5, 12], store: [6, 9.5, 11], hall: [10, 15, 20], shed: [2.5, 5, 10], mill: [7, 10, 11], windmill: [12, 19, 16], furnace: [8, 11, 11], well: [2, 4, 3], stall: [2, 3, 4], boat: [3, 5, 6], cart: [1.5, 2.5, 7] };      // chimneys, flags and sails with them
const box = g => { g.computeBoundingBox(); const s = g.boundingBox.getSize(new THREE.Vector3()); return [s.y, Math.max(s.x, s.z)]; }, out = { shapes: {}, bridges: 0, landings: 0 };
for (const k in SIZE) {
  const [lo, hi, wide] = SIZE[k], a = box(shape(k)), b = box(shape(k, true)); out.shapes[k] = [...a, ...b].map(v => +v.toFixed(1));
  assert.ok(a[0] >= lo && a[0] <= hi && a[1] <= wide, `${k} is ${out.shapes[k]}`);
  assert.ok(Math.abs(b[1] / a[1] - 1) < .25 || a[1] < 3 || k === 'furnace', `${k} changes its width from afar: ${out.shapes[k]}`); assert.ok(b[0] <= a[0] + .1 && (a[0] < 5 || b[0] / a[0] > .7), `${k} changes its height from afar: ${out.shapes[k]}`);
}
for (const f of ['layers/region.js', 'shaders/region.js', 'props.js', 'paint.js']) assert.ok(!/larger\(|from '.*course\.js'/.test(fs.readFileSync(new URL('../viewer/js/' + f, import.meta.url), 'utf8')), f + ' enlarges things');

const dir = process.argv[2], m = JSON.parse(fs.readFileSync(dir + '/manifest.json')), G = new Grid(m.n_face), C = G.C, e = m.land[m.land.length - 1]; let raw = fs.readFileSync(dir + '/' + e.path); try { raw = zlib.gunzipSync(raw); } catch { /* plain */ }
const a = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height); let down = null;
if (raw.length >= 6 * C) { const to = new Uint8Array(a, 4 * C, C), fine = new Int8Array(a, 5 * C, C); down = Int32Array.from({ length: C }, (_, c) => to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1); for (let c = 0; c < C; c++) z[c] += fine[c] / 256; }
const land = new Land(G, { key: 'x', height, z, river: new Uint8Array(a, 3 * C, C), down }), S = seats(JSON.parse(fs.readFileSync(dir + '/sites.json'))), roads = new Roads(land), all = [...S.values()].slice(0, 40), seen = new Map();
for (let i = 0; i < all.length && seen.size < 40; i++) for (let j = 0; j < i; j++) { const p = land.seat(all[i])?.dir, q = land.seat(all[j])?.dir; if (!p || !q || Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) > .25) continue; const w = roads.way(all[i], all[j]); if (w) for (const c of w.crossings) if (!c.sea && c.kind !== 'ford' && !seen.has(c.id)) seen.set(c.id, [c, w]); }
for (const [id, [c, w]] of seen) {
  const Y = new THREE.Vector3(...c.place), X = new THREE.Vector3(...c.dir); X.addScaledVector(Y, -X.dot(Y)).normalize(); const o = spec(c, X, Y, new THREE.Vector3().crossVectors(X, Y), land, [w], 2.5), p = span(o).attributes.position.array;
  assert.ok(p.length && p.every(Number.isFinite), id + ' has a broken mesh'); if (c.kind !== 'bridge') { out.landings++; continue; } out.bridges++;
  assert.ok(o.deck > 1, `${id}: the deck is ${o.deck.toFixed(2)} m above the water`); assert.ok(o.bed[2] < -.3, `${id} has no water under it`); assert.equal(o.ramps.length, 2);
  for (const r of o.ramps) { const f = r[r.length - 1]; assert.ok(r.length > 0 && f[3] > 0, `${id}: a ramp ends in the water`); assert.ok(Math.abs(f[1] - f[3]) < .35, `${id}: a ramp ends ${(f[1] - f[3]).toFixed(2)} m above the ground`); }
}
console.log(JSON.stringify(out));
