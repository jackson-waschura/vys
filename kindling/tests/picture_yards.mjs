// Real towns with the layers machines.js and people.js put up in them, without a browser: for tests/picture/near.mjs and crowd.mjs.
// for await (const { place, uid, plan, counts, source, forest, G, show } of yards(['tot:370'], { only: [uids] or null })) ..
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { registerHooks } from 'node:module';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), use = f => import(pathToFileURL(path.join(ROOT, 'viewer/js', f)).href), vendor = pathToFileURL(path.join(ROOT, 'viewer/vendor/three.module.js')).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
const nothing = () => new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === 'style' ? {} : nothing(), set: () => true, apply: () => nothing() });
globalThis.document = { createElement: () => nothing(), querySelector: () => null, body: nothing() }; globalThis.requestAnimationFrame = f => setTimeout(f, 0);
const THREE = await import('three'), { Grid, M, groundRadius, faceCoords } = await use('grid.js'), { LandSource, seats, Roads } = await use('land/index.js'), { Probe } = await use('probe.js'), Town = await use('town.js'), { decodeChunk } = await use('worker.js'), { hash } = await use('land/noise.js'), { within } = await use('machine/pit.js');
const unzip = f => { const b = fs.readFileSync(f); return b[0] === 31 && b[1] === 139 ? zlib.gunzipSync(b) : b; };
const machines = await use('layers/machines.js'), people = await use('layers/people.js'), { sortOf } = await use('machine/compile.js');
export { Town, within, faceCoords, hash, M, THREE };
/** args: recording:frame .. */
export async function* yards(args, { only = null } = {}) {
for (const a of args) {
  const [name, at] = a.split(':'), dir = name.startsWith('/') ? name : path.join(ROOT, 'runs', name); if (!fs.existsSync(dir + '/manifest.json')) continue;
  const json = f => JSON.parse(fs.readFileSync(`${dir}/${f}.json`)), man = json('manifest'), designs = json('designs'), sites = json('sites'), G = new Grid(man.n_face), C = G.C, frame = Math.min(at ?? 1e9, man.n_frames - 1), per = man.frames_per_chunk;
  const raw = unzip(`${dir}/${man.land.filter(l => l.frame <= frame).pop().path}`), b = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length), height = new Int16Array(b, 0, C), z = Float32Array.from(height), river = new Uint8Array(b, C * 3, C); let down = null;
  if (raw.length >= 6 * C) { const to = new Uint8Array(b, C * 4, C), f = new Int8Array(b, C * 5, C); down = new Int32Array(C); for (let c = 0; c < C; c++) { z[c] += f[c] / 256; down[c] = to[c] < 4 ? G.nbr[c * 4 + to[c]] : -1; } }
  const F = man.fields.length, k = frame % per, D = decodeChunk(new Uint8Array(unzip(`${dir}/${man.chunks[Math.floor(frame / per)]}`)), F, C, man.site_fields.length, man.person_fields.length, k + 1), names = l => Object.fromEntries(l.map((q, i) => [q, i])), S = names(man.site_fields), P = names(man.person_fields);
  const table = (rows, at, stride) => { const r = rows.subarray(at[k] * stride, at[k + 1] * stride), n = r.length / stride, find = id => { for (let i = 0; i < n; i++) if (r[i * stride] === id) return i; return -1; }; return { n, stride, rows: r, at: (i, c) => r[i * stride + c], find }; };
  const field = q => { const i = man.fields.findIndex(x => x.name === q); return i < 0 ? null : D.fields.subarray(D.at[k] + i * C, D.at[k] + (i + 1) * C); }, now = { i: frame, sites: table(D.sites, D.siteAt, man.site_fields.length), people: table(D.people, D.personAt, man.person_fields.length), field }, forest = field('forest');
  const lut = Object.fromEntries(man.fields.map(f => [f.name, Float32Array.from({ length: 256 }, (_, i) => f.lo + (f.hi - f.lo) * i / 255)])), source = new LandSource(G, { workers: 0 }), land = { height, z, river, down, key: 1 }; source.set(land); await new Promise(ok => { if (source.now) ok(); else source.on(() => ok()); });
  const seat = seats(sites), byId = new Map(designs.map(d => [d.id, d])); let roads = null;
  for (let r = 0; r < now.sites.n; r++) {
    const uid = now.sites.at(r, S.uid), num = seat.get(uid), s = source.now.seat(num); if (!s || s.drowned || only && !only.includes(uid)) continue; const place = `${path.basename(dir)}, frame ${frame}, ${sites[uid].name} (${uid})`;
    const plan = await source.town(num, uid), pop = now.sites.at(r, S.pop), W = [0, 0, 0, 0]; for (let i = 0; i < 6; i++) { const q = now.sites.at(r, S['n' + i]), d = byId.get(now.sites.at(r, S['d' + i])); if (q > 0 && d) W[['water', 'wind', 'fire', 'crew'].indexOf(sortOf(d))] += [0, 1, 2, 2][q] ?? 3; }
    const home = pop > 0 ? Math.max(1, Math.round(Town.homes(pop))) : 0, counts = [home, home / 12, ...W.map((q, i) => Math.min(plan.works[i + 2].length, q)), Math.min(260, pop * .3), 1]; roads ||= new Roads(source.now);
    const cross = new Map(); { const g = Town.roadsBy(roads, num); let q; do q = g.next(); while (!q.done); for (const { way } of q.value) for (const c of way.crossings) cross.set(c.id, { ...c, show: 1 }); }
    /** The town as a device of this quality shows it. shot: a still picture. globe: a stand-in for ctx.globe. north: metres from the seat to what is looked at. look(north, km) goes elsewhere. */
    const show = async (quality, shot, { north = 0, hour = 11, time = 1000, globe = null } = {}) => {
      const focus = new THREE.Vector3(...s.dir), eye = focus.clone().multiplyScalar(groundRadius(s.up) + 120 * M), heard = {}, bus = { on: (e, f) => { (heard[e] ||= []).push(f); return () => {}; }, emit: (e, x) => { for (const f of heard[e] || []) f(x); } }, probe = new Probe();
      const view = { a: now, b: now, mix: 0, land, focus, time, t: frame, hour, exact: true, w: 412, h: 915, sun: focus.clone() }, renderer = { initRenderTarget() {}, getRenderTarget: () => null, setRenderTarget() {}, clear() {}, render() {}, autoClear: true };
      const ctx = { scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(), renderer, data: { S, P, sites, designs, mats: man.mats || json('materials'), designById: byId, cast: {}, lut }, bus, globe, rig: { dist: 120 * M, fov: 40, eye, focus, right: new THREE.Vector3(1, 0, 0), up: new THREE.Vector3(0, 1, 0) }, surface: { radius: () => groundRadius(s.up) }, view, grid: G, opts: { quality }, app: { opts: { shot }, headSpeed: 0 }, clock: { playing: false }, upload: { take: () => true }, land: source, probe, roads: { crossings: cross }, region: { town: () => ({ plan, counts }) } };
      const look = (n, km = .12) => { const Z = plan.Z, d = Z.x === undefined ? Z : [Z.x, Z.y, Z.z]; focus.set(...s.dir.map((v, i) => v - d[i] * n * M)).normalize(); eye.copy(focus).multiplyScalar(groundRadius(s.up) + km * 1000 * M); ctx.rig.dist = km * 1000 * M; }; look(north);
      const A = machines.create(ctx), B = people.create(ctx), step = dt => { view.time += dt; A.update(view, dt); B.update(view, dt); return new Promise(q => setTimeout(q, 0)); }, items = kind => { const L = []; probe.items(kind, t => { const e = [0, 0]; ctx.workshop.local(new THREE.Vector3(...(t.dir.toArray?.() || t.dir)), e); L.push({ id: String(t.id), what: t.what, x: e[0], z: e[1], up: t.up, alpha: t.alpha }); }); return L; };
      const settle = async () => { for (let i = 0; i < 3000 && !(A.ready() && B.ready() && ctx.workshop && ctx.crew); i++) await step(.016); }; await settle(); for (let i = 0; i < 8; i++) await step(.016); return { ctx, view, bus, step, items, look, settle, close() { A.dispose(); B.dispose(); } };
    };
    yield { place, uid, plan, counts, source, forest, G, w: s, show };
  }
  source.dispose();
}
}
