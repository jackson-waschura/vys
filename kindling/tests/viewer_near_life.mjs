// A town lives through a day without a browser: the very layers machines.js and people.js, on a made-up screen, on the land of a
// recording. Looks at every machine and person every so often and says where they were wrong. node viewer_near_life.mjs recording [towns]
import fs from 'node:fs';
import zlib from 'node:zlib';
import { registerHooks } from 'node:module';
const vendor = new URL('../viewer/vendor/three.module.js', import.meta.url).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
const nothing = () => new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === 'style' ? {} : nothing(), set: () => true, apply: () => nothing() });
globalThis.document = { createElement: () => nothing(), querySelector: () => null, body: nothing() }; globalThis.requestAnimationFrame = f => setTimeout(f, 0);
const THREE = await import('three'), { Grid, M, groundRadius } = await import('../viewer/js/grid.js'), { LandSource, seats, Roads } = await import('../viewer/js/land/index.js'), { Probe } = await import('../viewer/js/probe.js'), Town = await import('../viewer/js/town.js'), { sortOf } = await import('../viewer/js/machine/compile.js');
const machines = await import('../viewer/js/layers/machines.js'), people = await import('../viewer/js/layers/people.js');

const [dir, count = '6', hours = '24', bridges = 'all'] = process.argv.slice(2), json = f => JSON.parse(fs.readFileSync(`${dir}/${f}.json`)), man = json('manifest'), designs = json('designs'), sites = json('sites'), G = new Grid(man.n_face), C = G.C;
const raw = fs.readFileSync(dir + '/' + man.land.at(-1).path), b = (() => { try { return zlib.gunzipSync(raw); } catch { return raw; } })(), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), height = new Int16Array(a, 0, C), z = Float32Array.from(height), river = new Uint8Array(a, C * 3, C); let down = null;
if (b.length >= 6 * C) { const to = new Uint8Array(a, C * 4, C), f = new Int8Array(a, C * 5, C); down = new Int32Array(C); for (let c = 0; c < C; c++) { z[c] += f[c] / 256; down[c] = to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1; } }
const table = (cols, rows) => ({ n: rows.length, stride: cols.length, at: (r, c) => rows[r][c], find: id => rows.findIndex(r => r[0] === id) }), names = l => Object.fromEntries(l.map((n, i) => [n, i])), S = names(man.site_fields), P = names(man.person_fields);
const some = { water: [], wind: [], fire: [], crew: [] }; for (const d of designs) some[sortOf(d)].push(d);
const source = new LandSource(G, { workers: 0 }), land = { height, z, river, down, key: 1 }; source.set(land); await new Promise(ok => { const off = source.on(() => ok()); void off; });
if (Town.roadsBy && !source.town) { const roads = new Roads(source.now), kept = new Map(); source.town = async (n, uid) => { if (!kept.has(n)) { const g = Town.roadsBy(roads, n); let r; do r = g.next(); while (!r.done); kept.set(n, Town.plan(source.now, n, uid, r.value)); } return kept.get(n); }; }
const out = { towns: 0, looks: 0, people: 0, machines: 0, asked: 0, sunk: 0, wet: 0, inWall: 0, turned: 0, jumps: [], bad: [], mean: { walking: 0, seats: 0 }, stepMs: 0, worstMs: 0, decks: 0, docks: 0, apart: 0, aside: 0, over: 0 };
const say = s => { if (out.bad.length < 12) out.bad.push(s); };
const picked = [...seats(sites)].filter(([, n]) => { const s = source.now.seat(n); return s && !s.drowned; }).slice(0, +count);
for (const [uid, n] of picked) {
  const seat = source.now.seat(n), k = uid, d4 = [some.water[k % (some.water.length || 1)], some.water[(k * 7 + 3) % (some.water.length || 1)], some.wind[k % (some.wind.length || 1)], some.crew[k % (some.crew.length || 1)], some.fire[k % (some.fire.length || 1)]].filter(Boolean).filter((d, i, l) => l.indexOf(d) === i);
  const row = new Array(man.site_fields.length).fill(0); row[S.uid] = uid; row[S.cell] = sites[uid].cell; row[S.pop] = 300; row[S.folk] = .3; row[S.fed] = 1; row[S.warm] = 1; row[S.head_uid] = -1; d4.forEach((d, i) => { row[S['d' + i]] = d.id; row[S['n' + i]] = 2; });
  const cast = Array.from({ length: 30 }, (_, i) => { const q = new Array(man.person_fields.length).fill(0); q[P.uid] = 1000 + i; q[P.cell] = sites[uid].cell; q[P.site_uid] = uid; q[P.job] = i % 10; q[P.health] = .9; q[P.leader_uid] = 1000; q[P.rank] = i ? 1 : 5; q[P.age_years] = 20 + i; return q; });
  const frame = { sites: table(man.site_fields, [row]), people: table(man.person_fields, cast), field: () => null }, focus = new THREE.Vector3(...seat.dir), eye = focus.clone().multiplyScalar(groundRadius(seat.up) + 120 * M);
  const view = { a: frame, b: frame, mix: 0, land, focus, time: 1000, t: 0, hour: 5, exact: true, w: 412, h: 915, sun: focus.clone() }, probe = new Probe(), renderer = { initRenderTarget() {}, getRenderTarget: () => null, setRenderTarget() {}, clear() {}, render() {}, autoClear: true };
  const ctx = { scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(), renderer, data: { S, P, sites, designs, mats: man.mats || json('materials'), designById: new Map(designs.map(d => [d.id, d])), cast: {}, lut: {} }, bus: { on: () => () => {}, emit() {} }, rig: { dist: 120 * M, fov: 40, eye, focus, right: new THREE.Vector3(1, 0, 0), up: new THREE.Vector3(0, 1, 0) }, surface: { radius: () => groundRadius(seat.up) }, view, grid: G, opts: { quality: 3 }, app: { opts: {}, headSpeed: 0 }, clock: { playing: false }, upload: { take: () => true }, land: source, probe };
  const cross = new Map(); if (bridges !== 'none' && Town.roadsBy) { const g = Town.roadsBy(new Roads(source.now), n); let r; do r = g.next(); while (!r.done); for (const { way } of r.value) for (const c of way.crossings) cross.set(c.id, { ...c, show: 1 }); } ctx.roads = { crossings: cross };
  const A = machines.create(ctx), B = people.create(ctx); for (let i = 0; i < 4000 && !(A.ready() && B.ready() && ctx.workshop?.machines.length && ctx.crew); i++) { A.update(view, .016); B.update(view, .016); await new Promise(r => setTimeout(r, 0)); }
  const W = ctx.workshop; if (!W) { say(`town ${uid}: no yard`); continue; } out.towns++; const due = d4.length * 2; out.asked += due; if (W.machines.length < due) say(`town ${uid}: ${W.machines.length} of ${due} machines: ${W.machines.map(m => m.name)}`); const was = new Map(), dt = .05, look = 10, T = W.site;
  for (const m of W.machines) { const at = new THREE.Vector3(m.cx, 0, m.cz).applyMatrix4(W.group.matrix).normalize(), d = T.at(m.cx, m.cz, [0, 0, 0]); out.aside = Math.max(out.aside, Math.hypot(at.x - d[0], at.y - d[1], at.z - d[2]) / M); if (m.dock) out.docks++; out.machines++; if (m.fast > .02) out.turned++; for (const q of W.machines) if (q !== m && Math.hypot(q.cx - m.cx, q.cz - m.cz) < 7) { out.apart++; say(`town ${uid}: ${m.name} in ${q.name}`); } if (!m.dock) for (const [u, v] of [[-3, -2], [3, -2], [-3, 2], [3, 2]]) if (T.bank(m.cx + m.c * u + m.s * v, m.cz + m.c * v - m.s * u) < .5) { out.wet++; say(`town ${uid}: ${m.name} in water`); break; } }
  // the hours go by in jumps, a minute of each is lived
  for (let h = 5; h < 5 + +hours; h += 1.5) { view.hour = h % 24; for (let s = 0; s < 1200; s++) { view.time += dt; const t0 = performance.now(); A.update(view, dt); B.update(view, dt); const ms = performance.now() - t0; out.stepMs += ms; if (s > 5) out.worstMs = Math.max(out.worstMs, ms); if (s % 60 === 0) await new Promise(r => setTimeout(r, 0)); if (s % look) continue; out.looks++;
      const walls = T.walls([]), e = [0, 0]; probe.items('person', it => {
        const p = new THREE.Vector3(...it.dir); W.local(p, e); const [x, zz] = e, id = it.id; out.people++; if (it.alpha < .3) { was.delete(id); return; } const inside = W.machines.find(m => { const u = x - m.box.x, w = zz - m.box.z; return Math.abs(m.c * u - m.s * w) < m.box.u - (m.dock ? 0 : 1.7) && Math.abs(m.s * u + m.c * w) < m.box.v - (m.dock ? 0 : 1.7); }), place = `town ${uid} hour ${view.hour} ${id} ${it.what} at ${x.toFixed(1)} ${zz.toFixed(1)}`;
        if (it.what === 'at a machine') out.mean.seats++; if (it.what === 'walk') out.mean.walking++; if (it.what[0] === 'o') { out.decks++; if (T.bank(x, zz) < 0 && !W.machines.some(m => m.dock && Math.hypot(x - m.cx, zz - m.cz) < 16)) out.over++; }
        if (T.bank(x, zz) < 0 && !inside?.dock && it.what[0] !== 'o') { out.wet++; say(place + ' in water'); }
        for (const b of walls) { const u = x - b.x, w = zz - b.z; if (Math.abs(b.c * u - b.s * w) < b.u - .1 && Math.abs(b.s * u + b.c * w) < b.v - .1) { out.inWall++; say(`${place} in ${b.kind}`); } }
        if (inside && it.what === 'walk' && !inside.dock) { out.inWall++; say(`${place} in machine ${inside.name}`); }
        if (Math.abs(it.up) > .3 && it.what[0] !== 'o') { out.sunk++; say(`${place} up ${it.up.toFixed(2)}`); }
        const o = was.get(id); if (o && o[3] === out.looks - 1) { const v = Math.hypot(x - o[0], zz - o[1]) / (dt * look); if (v > 2.6) { out.jumps.push(+v.toFixed(1)); say(`${place} went ${v.toFixed(1)} m/s from ${o[2]}`); } } was.set(id, [x, zz, it.what, out.looks]);
      }); }
    was.clear(); }
  A.dispose(); B.dispose();
}
out.stepMs = +(out.stepMs / Math.max(1, out.looks * 10)).toFixed(2); out.worstMs = +out.worstMs.toFixed(1); out.jumps = { n: out.jumps.length, most: Math.max(0, ...out.jumps) }; console.log(JSON.stringify(out, null, 1)); process.exit(0);
