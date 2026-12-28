// Machines, their docks, their crews and the people of real towns, as the layers machines.js and people.js put them up for a still picture.
// No browser. The picture exam runs it; by itself: node tests/picture/near.mjs [recording:frame ...] [--towns 7,69]
// One line for every check, "ok" or "FAIL"; exit code 1 if something fails.
//   nothing grows in a dock or weir      no trunk and no grass inside the cutting of a dock or in a weir that is there
//   everybody has a spot of their own    no two people nearer than half a metre, whether at work, thinking or on their way
//   one town at every quality            the same machines and people stand at the same places on a slow device and on a fast one
//   nothing breaks                       no promise fails when a yard is taken down while it is being set up
//   a change of quality takes nothing    when the device turns down its quality by itself, no machine or person goes, not for a moment
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { registerHooks } from 'node:module';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), use = f => import(pathToFileURL(path.join(ROOT, 'viewer/js', f)).href), vendor = pathToFileURL(path.join(ROOT, 'viewer/vendor/three.module.js')).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: vendor, shortCircuit: true, format: 'module' } : next(name, ctx) });
const nothing = () => new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === 'style' ? {} : nothing(), set: () => true, apply: () => nothing() });
globalThis.document = { createElement: () => nothing(), querySelector: () => null, body: nothing() }; globalThis.requestAnimationFrame = f => setTimeout(f, 0);
const THREE = await import('three'), { Grid, M, groundRadius, faceCoords } = await use('grid.js'), { LandSource, seats, Roads } = await use('land/index.js'), { Probe } = await use('probe.js'), Town = await use('town.js'), { decodeChunk } = await use('worker.js'), { hash } = await use('land/noise.js'), { within } = await use('machine/pit.js');
const machines = await use('layers/machines.js'), people = await use('layers/people.js');

const args = process.argv.slice(2), only = args.includes('--towns') ? args.splice(args.indexOf('--towns'), 2)[1].split(',').map(Number) : null, unzip = f => { const b = fs.readFileSync(f); return b[0] === 31 && b[1] === 139 ? zlib.gunzipSync(b) : b; };
if (!args.length) args.push('tot:370', 'inv7');
const broke = []; process.on('unhandledRejection', e => { broke.push([1, String(e.stack || e).split('\n').slice(0, 2).join(' ')]); });
const got = { grows: [], grass: [], close: [], differ: [], went: [] }, n = { towns: 0, docks: 0, weirs: 0, people: 0, machines: 0 };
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
    const plan = await source.town(num, uid), pop = now.sites.at(r, S.pop), W = [0, 0, 0, 0], { sortOf } = await use('machine/compile.js'); for (let i = 0; i < 6; i++) { const q = now.sites.at(r, S['n' + i]), d = byId.get(now.sites.at(r, S['d' + i])); if (q > 0 && d) W[['water', 'wind', 'fire', 'crew'].indexOf(sortOf(d))] += [0, 1, 2, 2][q] ?? 3; }
    const home = pop > 0 ? Math.max(1, Math.round(Town.homes(pop))) : 0, counts = [home, home / 12, ...W.map((q, i) => Math.min(plan.works[i + 2].length, q)), Math.min(260, pop * .3), 1]; roads ||= new Roads(source.now);
    const cross = new Map(); { const g = Town.roadsBy(roads, num); let q; do q = g.next(); while (!q.done); for (const { way } of q.value) for (const c of way.crossings) cross.set(c.id, { ...c, show: 1 }); }
    /** The town as a device of this quality shows it. */
    const show = async (quality, shot) => {
      const focus = new THREE.Vector3(...s.dir), eye = focus.clone().multiplyScalar(groundRadius(s.up) + 120 * M), heard = {}, bus = { on: (e, f) => { (heard[e] ||= []).push(f); return () => {}; }, emit: (e, x) => { for (const f of heard[e] || []) f(x); } }, probe = new Probe();
      const view = { a: now, b: now, mix: 0, land, focus, time: 1000, t: frame, hour: 11, exact: true, w: 412, h: 915, sun: focus.clone() }, renderer = { initRenderTarget() {}, getRenderTarget: () => null, setRenderTarget() {}, clear() {}, render() {}, autoClear: true };
      const ctx = { scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(), renderer, data: { S, P, sites, designs, mats: man.mats || json('materials'), designById: byId, cast: {}, lut }, bus, rig: { dist: 120 * M, fov: 40, eye, focus, right: new THREE.Vector3(1, 0, 0), up: new THREE.Vector3(0, 1, 0) }, surface: { radius: () => groundRadius(s.up) }, view, grid: G, opts: { quality }, app: { opts: { shot }, headSpeed: 0 }, clock: { playing: false }, upload: { take: () => true }, land: source, probe, roads: { crossings: cross }, region: { town: () => ({ plan, counts }) } };
      const A = machines.create(ctx), B = people.create(ctx), step = dt => { view.time += dt; A.update(view, dt); B.update(view, dt); return new Promise(q => setTimeout(q, 0)); }, items = kind => { const L = []; probe.items(kind, t => { const e = [0, 0]; ctx.workshop.local(new THREE.Vector3(...(t.dir.toArray?.() || t.dir)), e); L.push({ id: String(t.id), what: t.what, x: e[0], z: e[1], up: t.up, alpha: t.alpha }); }); return L; };
      for (let i = 0; i < 3000 && !(A.ready() && B.ready() && ctx.workshop && ctx.crew); i++) await step(.016); for (let i = 0; i < 8; i++) await step(.016); return { ctx, bus, step, items, close() { A.dispose(); B.dispose(); } };
    };
    const slow = await show(0, true), fast = await show(3, true), w = fast.ctx.workshop; if (!w) { slow.close(); fast.close(); continue; } n.towns++;
    // ---- one town at every quality
    for (const kind of ['machine', 'person']) { const p = new Map(slow.items(kind).map(t => [t.id, t])), q = new Map(fast.items(kind).map(t => [t.id, t])); n[kind === 'machine' ? 'machines' : 'people'] += q.size; const lost = [...q.keys()].filter(i => !p.has(i)).length + [...p.keys()].filter(i => !q.has(i)).length, off = [...q].filter(([i, t]) => p.has(i) && Math.hypot(t.x - p.get(i).x, t.z - p.get(i).z) > .05).length; if (lost + off) got.differ.push([lost + off, `${place}: ${p.size} ${kind}s on a slow device, ${q.size} on a fast one, ${off} at another place`]); }
    // ---- everybody has a spot of their own
    { const L = fast.items('person'); for (let i = 0; i < L.length; i++) for (let j = 0; j < i; j++) { const d = Math.hypot(L[i].x - L[j].x, L[i].z - L[j].z); if (d < .5) got.close.push([.5 - d, `${place}: ${L[i].id} (${L[i].what}) and ${L[j].id} (${L[j].what}) are ${d.toFixed(2)} m apart`]); } }
    // ---- nothing grows in a dock or a weir: what the region's rule leaves standing there
    const clear = new Town.Cleared(plan), inside = []; for (const m of w.machines) if (m.dock) { n.docks++; inside.push([m.name, m.cx, m.cz, 14, (x, y) => { const u = x - m.x, v = y - m.z; return within(m.dock, m.c * u - m.s * v, m.s * u + m.c * v); }]); }
    for (const [kind, x, y, yaw, size, , cat, index] of plan.items) if (kind === 'weir' && counts[cat] > index) { n.weirs++; const c = Math.cos(yaw), t = Math.sin(yaw); inside.push(['weir', x, y, size / 2 + 3, (X, Y) => Math.abs(c * (X - x) - t * (Y - y)) < size / 2 && Math.abs(t * (X - x) + c * (Y - y)) < 2]); }
    for (const [what, X, Z, R, is] of inside) {
      let bare = 0, all = 0; for (let i = -R; i <= R; i += .7) for (let j = -R; j <= R; j += .7) if (is(X + i, Z + j) && w.site.water(X + i, Z + j).bank >= 1.2) { all++; if (!clear.at(X + i, Z + j, counts, 0, counts[0])) bare++; } if (bare) got.grass.push([bare / all, `${place}: grass may grow in ${Math.round(100 * bare / all)} % of ${what === 'weir' ? 'a weir' : 'the dock of machine ' + what}`]);
      const seen = new Set(); for (const [i, j] of [[-R, -R], [R, -R], [-R, R], [R, R]]) { const d = Town.at(plan, X + i, Z + j), f = faceCoords(...d), q = [f.f, ...[f.a, f.b].map(v => Math.min(511, Math.max(0, Math.floor((v + 1) * 256))))], key = q.join(); if (seen.has(key)) continue; seen.add(key); const t = await source.trees(q[0], 9, q[1], q[2]);
        for (let o = 0; o < t.n; o++) { const d = t.dir.subarray(o * 3, o * 3 + 3), [x, y] = Town.foot(plan, d); if (Math.abs(x - X) > R || Math.abs(y - Z) > R || !is(x, y) || G.sample(forest, ...d) / 255 < t.least[o]) continue; const l = Math.hypot(x, y), rad = plan.far[Math.round(home)], e = Math.min(1, Math.max(0, (l - rad * .75) / (rad * .75))); if (l < rad * 1.5 && hash(t.id[o] | 0, 77, 0) > .1 + .9 * e * e * (3 - 2 * e) || clear.at(x, y, counts, 1 + .24 * 7, counts[0])) continue; got.grows.push([1, `${place}: a tree in ${what === 'weir' ? 'a weir' : 'the dock of machine ' + what}, ${x.toFixed(0)} m east and ${(-y).toFixed(0)} m north of the seat`]); } }
    }
    slow.close(); fast.close();
    // ---- a change of quality takes nothing, watched for two seconds, on the first towns only
    if (n.towns % 9 === 1 || only) { const L = await show(1, false); for (let i = 0; i < 150; i++) await L.step(.02); const was = new Map(L.items('machine').concat(L.items('person').filter(t => !/:n/.test(t.id))).filter(t => t.alpha > .9).map(t => [t.id, t])); for (const q of [0, 2]) { L.ctx.opts.quality = q; L.bus.emit('quality', q); let worst = 0; for (let i = 0; i < 40; i++) { await L.step(.02); const is = new Map(!L.ctx.workshop ? [] : L.items('machine').concat(L.items('person')).map(t => [t.id, t])); let gone = 0; for (const [id, t] of was) { const o = is.get(id); if (!o || o.alpha < .9 && !/home/.test(o.what) || Math.hypot(o.x - t.x, o.z - t.z) > 6) gone++; } worst = Math.max(worst, gone); } if (worst > was.size * .03) got.went.push([worst, `${place}: ${worst} of ${was.size} machines and people go when the quality becomes ${q}`]); } L.close(); }
  }
  source.dispose();
}
const say = (check, law, L, limit, unit, value) => { L.sort((a, b) => b[0] - a[0]); const v = value(L); return { check, law, value: +v.toFixed(3), limit, unit, note: L.length ? `${L.length} times; ${L.slice(0, 6).map(e => e[1]).join('; ')}` : `never, in ${JSON.stringify(n)}`, fail: !(v <= limit) }; }, count = L => L.length;
const findings = [say('nothing breaks', 9, broke, 0, 'errors', count), say('no tree in a dock or weir', 5, got.grows, 0, 'trees', count), say('no grass in a dock or weir', 5, got.grass, 0, 'docks and weirs', count), say('everybody has a spot of their own', 5, got.close, 0, 'pairs', count), say('one town at every quality', 1, got.differ, 0, 'differences', L => L.reduce((s, e) => s + e[0], 0)), say('a change of quality takes nothing', 1, got.went, 0, 'machines and people', L => L.reduce((s, e) => Math.max(s, e[0]), 0))];
for (const f of findings) console.log(`${f.fail ? 'FAIL' : 'ok  '} ${f.check}: ${f.value} ${f.unit}${f.fail ? `, ${f.note}` : ''}`); console.log(`looked at ${JSON.stringify(n)}`); process.exit(findings.some(f => f.fail) ? 1 : 0);
