// The real machines of the nearest town, turning, with their water, fire and dust; at true size, on the ground.
//
// Which machines stand here comes from the recording (site fields d0..d5, n0..n5); how each is built and how fast its
// parts turn from designs.json; how hard it is working now from its measured power at the nearest test conditions, the
// weather in the cell, and the speed of its river, by the simulation's own rule. A town with hundreds of machines shows
// at most a dozen, each kind at least once, and the same ones on every device: its quality only says how finely they are
// modelled, how sharp their shadows are and how many wisps make up their smoke.
//
// Where they stand is worked out in machine/site.js from the land and the town's plan alone. Neither the camera nor the
// device nor what was looked at before has a say: they only decide whether a machine is drawn, and it comes and goes point by point.
//
// For people.js, ctx.workshop (null when no yard is up):
//   epoch                  changes whenever a machine came or went
//   busy                   are there more to come?
//   uid group yard site    town, the metre frame (x east, y up, z south), its light (machine/shade.js), its ground (machine/site.js)
//   shift                  when `site` is another for the same town: from metres in the frame before to those in this one (Matrix4)
//   machines [{design, m, x, y, z, yaw, r, fast, row, kind, dock}]
//   height(x, z)           metres of the ground in this frame, terraces under machines included
//   local(dir, out)        unit vector on the planet -> [x, z]
//   eye focus dist         camera, focus point and distance in metres in this frame
//   px                     points of the screen to a metre at that distance
//   landed                 0..1: is the ground round the town drawn as fine as it will be from here? Until then nothing of the yard is shown, or docks lie beside a river that is still a coarse stand-in
import * as THREE from 'three';
import * as Town from '../town.js';
import { M, RADIUS_KM, faceCoords } from '../grid.js';
import { LandSource, seats } from '../land/index.js';
import { Yard, Cut } from '../machine/shade.js';
import { Puffs } from '../machine/puffs.js';
import { Ground } from '../machine/ground.js';
import { build, digging } from '../machine/build.js';
import { conditions, sortOf } from '../machine/compile.js';
import { makeLooks, dye } from '../machine/looks.js';
import { soil, drive } from '../machine/show.js';
import { Site, PLACE, MANY, wanted as listed, copies, alike } from '../machine/site.js';
import { coarse } from '../machine/landed.js';
import { plan as docked, lip } from '../machine/pit.js';
import { Inlets, sheet } from '../machine/inlet.js';
export { GIRTH } from '../machine/site.js';

const TIER = [
  { detail: .55, shadow: 512, lamps: 2, puffs: 260, px: 256 },
  { detail: .75, shadow: 1024, lamps: 3, puffs: 420, px: 256 },
  { detail: 1, shadow: 1536, lamps: 4, puffs: 700, px: 384 },
  { detail: 1.25, shadow: 2048, lamps: 4, puffs: 900, px: 512 }];
const FAR = 1.12, FLAT = 5.4, SPARE = 3, ROWS = MANY + SPARE, LAMPS = 4, SEEN = [2.6, 4.4];             // how much farther off a yard is set up than it begins to show; m of level ground; rows for those that go while others come; px of 5 m
const FLOW = [.1, 1e4];                                                // m3/s at river byte 1 and 255 (history/observe.py)
const cl = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = cl((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };

export function create(ctx) {
  const { scene, data, bus, rig, view, grid } = ctx, S = data.S, P = data.P, still = () => ctx.app.opts.shot;
  const v = new THREE.Vector3(), ax = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], origin = new THREE.Vector3(), sun = new THREE.Vector3();
  const group = new THREE.Group(); group.name = 'yard'; group.visible = false; group.matrixAutoUpdate = false; scene.add(group);
  let looks = null, T, yard, ground, puffs, cut, parts = [], machines = [], free = [], uid = -1, key = '', epoch = 0, job = 0, busy = false, tick = 0, W = null, site = null, failed = new Map(), inlets = null, cloth = '', laid = [], masked = null, moved = 0, places = null, veil = 0, next = -1, landed = false, here = 0, shaken = true;
  const lamps = Array.from({ length: LAMPS }, () => ({ x: 0, y: 0, z: 0, power: 0 }));
  const source = ctx.land ||= new LandSource(grid); if (Town.route) { Site.route = Town.route; Site.foot = Town.FOOT; } Site.crossings = () => ctx.roads?.crossings;

  function kit() {
    looks = looks || makeLooks(data.mats); cloth = JSON.stringify(data.mats); T = TIER[ctx.opts.quality]; yard = new Yard(ctx.renderer, looks, { shadow: T.shadow, lamps: LAMPS, machineRows: ROWS }); free = spare();
    ground = new Ground(yard, group, { size: 26, n: 14, px: T.px, tiles: ROWS }); cut = new Cut(scene); inlets = new Inlets(scene, yard); puffs = new Puffs(yard, group, { most: 1300 });
  }
  const spare = () => Array.from({ length: ROWS }, (_, i) => ROWS - 1 - i);
  /** Finer or coarser, but nothing goes: what is modelled already stays as it is until its machine leaves. */
  function requality() { if (!yard) return; T = TIER[ctx.opts.quality]; yard.sharp(T.shadow); smoke(); }
  function clear() { parts.forEach(p => p.dispose()); machines.forEach(m => { m.pit?.dispose(); m.pit = null; if (ground) { ground.begin(m.row); ground.end(); } });          // the paint too, or it lies in the next town
     parts = []; machines = []; free = spare(); puffs?.clear(); ground?.count(0); cut?.begin(); cut?.end(); W = ctx.workshop = site = null; group.visible = false; job++; busy = false; key = ''; uid = -1; veil = here = 0; landed = false; }
  function scrap() { clear(); cut?.dispose(); cut = null; inlets?.dispose(); inlets = null; puffs?.dispose(); ground?.dispose(); yard?.dispose(); yard = null; }

  // ---- frame ----------------------------------------------------------------------------------------------------
  const inYard = (p, out) => { v.copy(p).sub(origin); out[0] = v.dot(ax[0]) / M / site.R0; out[1] = v.dot(ax[1]) / M; out[2] = v.dot(ax[2]) / M / site.R0; return out; };
  function local(dir, out) { const k = 1 / (dir.x * ax[1].x + dir.y * ax[1].y + dir.z * ax[1].z) / M; out[0] = dir.dot(ax[0]) * k; out[1] = dir.dot(ax[2]) * k; return out; }
  /** The ground with the terraces machines stand on. */
  function height(x, z) {
    let y = site.y(x, z);
    for (let i = 0; i < machines.length; i++) { const m = machines[i]; if (m.dock || m.leaving) continue; const q = Math.max(Math.abs(x - m.cx) / m.flat, Math.abs(z - m.cz) / m.flat, Math.sqrt((x - m.cx) ** 2 + (z - m.cz) ** 2) / (m.flat * 1.2)); if (q < 1.6) y += (m.y - .04 - y) * (1 - smooth(1, 1.6, q)); }
    return y;
  }

  /** Kilometres from the eye at which the first of a yard is to be seen, in this window: a tall one shows it from farther off. */
  const reach = () => 5 * view.h / (2 * Math.tan(rig.fov * Math.PI / 360) * SEEN[0]) / 1000;

  // ---- who is near ------------------------------------------------------------------------------------------------
  /** Where the towns of the recording stand: uid -> seat. */
  function towns() { if (!places) { places = new Map(); if (source.now) for (const [id, n] of seats(data.sites)) places.set(id, { n, seat: null }); } return places; }
  function seatOf(id) { const t = towns().get(id); return t ? t.seat ||= source.now.seat(t.n) : null; }
  function nearest() {
    const t = view.a.sites, f = view.focus; let best = -1, bd = Math.cos(reach() * FAR / RADIUS_KM);
    for (let r = 0; r < t.n; r++) { const s = seatOf(t.at(r, S.uid)); if (!s || s.drowned) continue; const d = s.dir[0] * f.x + s.dir[1] * f.y + s.dir[2] * f.z + (t.at(r, S.uid) === uid ? 1e-10 : 0); if (d > bd) { bd = d; best = r; } }
    return best;
  }
  /** What stands in the town of row r, in an order that hardly changes from year to year: by design, first ones before seconds. */
  function wanted(r) {
    const t = view.a.sites, kinds = [];
    for (let i = 0; i < 6; i++) { const k = t.at(r, S['n' + i]), d = data.designById.get(t.at(r, S['d' + i])); if (k > 0 && d && !same(failed.get(d.id), d)) kinds.push({ d, k, sort: sortOf(d) }); }
    return listed(kinds, site?.seat.reach >= 0);
  }
  const slotKey = r => { let s = ''; for (let i = 0; i < 6; i++) { const n = view.a.sites.at(r, S['n' + i]); if (n > 0) { const d = view.a.sites.at(r, S['d' + i]); s += `${d}x${data.designById.has(d) ? copies(n) : '?'} `; } } return s; };          // ?: the frame was here before the drawing

  /** The list of designs is read again whenever a live planet has grown, mostly with nothing new in it: then nothing here changes. Only a machine whose own drawing is another now is taken down and built again. */
  const same = (a, b) => a === b || !!a && !!b && a.id === b.id && JSON.stringify(a) === JSON.stringify(b);
  function redrawn() {
    if (yard && JSON.stringify(data.mats) !== cloth) { looks = null; failed.clear(); scrap(); return; }
    for (const p of parts) { const d = data.designById.get(p.design.id); if (same(p.design, d)) p.design = d; } if (laid.some(d => !same(d, data.designById.get(d.id)))) moved++;
  }

  // ---- setting up the yard -----------------------------------------------------------------------------------------------
  /** Make what stands here agree with row r of the recording: what is right stays, the rest comes and goes. */
  async function lay(r) {
    const mine = ++job, id = view.a.sites.at(r, S.uid), hue = view.a.sites.at(r, S.folk), stop = () => mine !== job || !yard; let land = source.now, seat = seatOf(id); busy = true;
    // a yard takes as long as ten pictures to set up, so it is spread over them; true when it is no longer wanted
    const rest = async () => { if (!still()) await new Promise(requestAnimationFrame); return stop(); };
    const now = slotKey(r); key = now + moved;
    if (uid !== id || !site || site.land !== land) {
      let plan = null; if (source.town) { land = null; /* or 32 MB of an old one would live until the answer comes */ plan = await source.town(towns().get(id).n, id, 0); if (stop()) return; land = source.now; seat = seatOf(id); } else plan = ctx.region?.town(id)?.plan;
      if (uid !== id) { const k = key; clear(); job = mine; busy = true; uid = id; key = k; }
      if (await rest()) return; const as = !!site && still_(seat, site.seat) && alike(plan, given);
      if (as && !shaken) { site.land = land; site.seat = seat; }         // the land changed somewhere else: here all is as it was, and nobody notices
      else {
        const s = new Site(land, id, seat, plan), had = !!site; given = plan; shaken = land !== source.now; site = s; back.copy(group.matrix);
        ax[0].fromArray(s.X); ax[1].fromArray(s.Y); ax[2].fromArray(s.Z); origin.copy(ax[1]).multiplyScalar(s.R0); // a metre along the ground is measured at sea level (`Site.at`), so it is drawn that little longer up here: without it all would stand .2 m beside its place in a high town
        group.matrix.makeBasis(...ax).setPosition(origin).scale(v.set(M * s.R0, M, M * s.R0)); group.matrixWorldNeedsUpdate = true;
        if (had) { shift = new THREE.Matrix4().copy(group.matrix).invert().multiply(back); for (const m of machines) { stay(m, shift); if (!as || Math.abs(s.exact(m.cx, m.cz) - m.at0) > .05) m.stale = true; } for (const p of parts) refill(p); smoke(); }
      }
    }
    dye(hue, dyeRgb); yard.u.uDye.value.setRGB(...dyeRgb.map(x => Math.pow(x, 2.2) * .8)); weather(true);
    W = ctx.workshop = { epoch: ++epoch, uid, group, yard, site, shift, machines, height, local, get busy() { return busy; }, eye: W?.eye || [0, 0, 0], focus: W?.focus || [0, 0, 0], dist: W?.dist || 100, px: W?.px || 1, landed: W?.landed || 0 }; group.visible = masked === null || masked === 'machine' || masked === 'person';
    const list = wanted(r); laid = list.map(w => w.design); const name = w => `${w.design.id}:${w.kind}${w.n}`, want = new Map(list.map(w => [name(w), w]));
    for (const p of parts) if (!same(p.design, data.designById.get(p.design.id))) for (const m of p.all) m.stale = true;
    for (const m of machines) if (m.stale || !want.has(m.name)) { if (!m.leaving) { m.leaving = true; W.epoch = ++epoch; } } else { m.leaving = false; want.delete(m.name); }
    if (still()) sweep(true);
    // shapes arrive one by one, nearest first
    const f = local(rig.focus, [0, 0]), todo = [];
    for (const [k, w] of want) { if (w.kind === 'water') for (const it of site.docking(w.n)) if (await rest()) return; let s = w.kind === 'water' ? site.dock(w.n) : null; const wet = !!s; s ||= site.yard(PLACE[w.kind], w.n); if (s) todo.push([{ ...w, wet }, s, k, Math.hypot(s.x - f[0], s.z - f[1])]); if (await rest()) return; }
    for (const [L, s, k] of todo.sort((a, b) => a[3] - b[3])) {
      const { wet } = L, mode = wet ? 'river' : 'dry'; let part = parts.find(p => p.mode === mode && same(p.design, L.design));
      if (!part) {
        let m; try { m = await build(L.design, looks, T.detail, rest, mode); } catch (e) { if (stop()) return; console.warn('machine', L.design.id, e); failed.set(L.design.id, L.design); continue; }
        if (stop()) return; const bytes = m.mesh.n * 38 + m.mesh.idx.byteLength;
        while (!ctx.upload.take(bytes)) { await new Promise(requestAnimationFrame); if (stop()) return; }
        if (await rest()) return; part = yard.mesh(group, m.mesh, ROWS); part.design = L.design; part.mode = mode; part.m = m; part.all = []; parts.push(part);
      }
      if (await rest()) return; while (!free.length) { await new Promise(requestAnimationFrame); if (stop()) return; sweep(); }
      const it = frame(L, part, s, k); if (it.dock) { const here = site, g = await digging(it.dock, (x, z) => here.exact(it.x + it.c * x + it.s * z, it.z + it.c * z - it.s * x) - it.y, T.detail, rest); if (stop()) return; it.pit = yard.mesh(group, g, 1); edge(it, here); }
      it.row = free.pop();  machines.push(it); part.all.push(it); refill(part); smoke(); dress(it);
      W.epoch = ++epoch; if (await rest()) return;
    }
    if (mine === job) busy = false;
  }
  /** What stands in the yard keeps its place on the planet when the seat of the town, and with it the frame of the yard, moves. */
  function stay(m, by) { v.set(m.x, m.y, m.z).applyMatrix4(by); m.x = v.x; m.y = v.y; m.z = v.z; v.set(m.cx, 0, m.cz).applyMatrix4(by); m.cx = v.x; m.cz = v.z; m.yaw += Math.atan2(-by.elements[2], by.elements[0]); m.c = Math.cos(m.yaw); m.s = Math.sin(m.yaw); }
  const back = new THREE.Matrix4(), dyeRgb = [0, 0, 0], still_ = (a, b) => a.up === b.up && a.dir[0] === b.dir[0] && a.dir[1] === b.dir[1] && a.dir[2] === b.dir[2]; let given = null, shift = null;          // the plan as it was handed over
  /** Did the ground of this town change? */
  function quake(changed) { if (!site || shaken) return; if (!changed) { shaken = true; return; } for (let i = 0; i < 25 && !shaken; i++) { const p = site.at((i % 5 - 2) * 260, (Math.floor(i / 5) - 2) * 260), { f, a, b } = faceCoords(p[0], p[1], p[2]), L = 1024, k = x => Math.min(L - 1, Math.max(0, Math.floor((x + 1) / 2 * L))); shaken = source.touched(changed, { face: f, level: 10, i: k(a), j: k(b) }); } }
  /** Place L's machine at s: a stretch of bank from site.dock, or a yard. */
  function frame(L, part, s, name) {
    const m = part.m, it = { name, nr: L.design.id * 8 + L.copy, design: L.design, m, kind: L.kind, part, there: 0, come: still() ? 1 : 0, leaving: false, stale: false, fast: -1, fire: 0, frost: 0, goal: 0, rows: null, dock: null, top: m.core.hi[1] };
    if (m.water && L.wet) {
      const yaw = it.yaw = Math.atan2(-s.fz, s.fx), side = Math.sin(yaw) * s.nx + Math.cos(yaw) * s.nz > 0 ? 1 : -1, d = it.dock = docked(m, side, s.half, s.grade), mid = (d.xs + d.xe) / 2;
      it.x = s.x - s.nx * d.edge - s.fx * mid; it.z = s.z - s.nz * d.edge - s.fz * mid; it.y = site.rise(s.level, s.x, s.z) - m.water.level; it.cx = it.x + s.fx * mid; it.cz = it.z + s.fz * mid;
    } else {
      const c = Math.cos(s.yaw), n = Math.sin(s.yaw), b = [m.core.lo[0], m.core.hi[0], m.core.lo[2], m.core.hi[2]], mx = (b[0] + b[1]) / 2, mz = (b[2] + b[3]) / 2; it.yaw = s.yaw; it.x = s.x - (c * mx + n * mz); it.z = s.z - (c * mz - n * mx); it.cx = s.x; it.cz = s.z; it.flat = Math.max(4, Math.min(FLAT, Math.hypot(b[1] - b[0], b[3] - b[2]) / 2 + .9));
      let y = -1e9; for (let i = 0; i < 9; i++) y = Math.max(y, site.exact(s.x + (i % 3 - 1) * it.flat * .7, s.z + (Math.floor(i / 3) - 1) * it.flat * .7)); it.y = y + .04;
    }
    it.r = Math.hypot(m.core.hi[0] - m.core.lo[0], m.core.hi[2] - m.core.lo[2]) / 2 * .92 + .2; it.c = Math.cos(it.yaw); it.s = Math.sin(it.yaw); it.at0 = site.exact(it.cx, it.cz); it.lights = m.lights.map(l => ({ ...l, of: it, near: 0 })); return it;
  }
  /** The lip of a dock goes where the dock goes. */
  function edge(it, here) {
    const at = (x, z) => [it.x + it.c * x + it.s * z, it.z + it.c * z - it.s * x], p = it.pit, m = lip(it.dock, (x, z) => here.exact(...at(x, z)) - it.y), l = yard.mesh(p.mesh, m, 1), { count, dispose } = p;
    l.geo.setAttribute('iPlace', p.place); l.geo.setAttribute('iMisc', p.misc); p.count = n => { count(n); l.count(n); }; const wet = it.wet = inlets.add(sheet(it.dock, (x, z) => here.water(...at(x, z)).bank)); p.dispose = () => { wet?.dispose(); l.dispose(); dispose.call(p); };
    const drawn = (x, z) => { const [a, b] = at(x, z), q = here.at(a, b); return here.rise(ctx.globe.up(q[0], q[1], q[2]), a, b) - it.y; }; p.fit = () => { if (ctx.globe?.up && m.fit(drawn)) l.geo.attributes.position.needsUpdate = true; };
  }
  /** What lies inside the docks is left out of the ground. */
  const rel = new THREE.Vector3(), along = new THREE.Vector3(), over = new THREE.Vector3();
  function holes() {
    if (!cut?.mesh) cut = new Cut(scene); if (!inlets.river) inlets = new Inlets(scene, yard); cut.begin(); const k = 1 / M / site.R0, on = masked === null && group.visible;
    for (const m of machines) if (m.wet) m.wet.mesh.visible = on && m.there > 0;
    if (on) for (const m of machines) if (m.pit && m.there > 0) { rel.set(m.x, m.y, m.z).applyMatrix4(group.matrix).sub(rig.eye); along.copy(ax[0]).multiplyScalar(m.c).addScaledVector(ax[2], -m.s).multiplyScalar(k); over.copy(ax[0]).multiplyScalar(m.s).addScaledVector(ax[2], m.c).multiplyScalar(k * m.dock.s); cut.add(rel, along, over, m.dock, m.there); if (m.wet) pour(m); }
    cut.end();
  }
  /** The water of m's dock, from where the eye is now (`rel`). */
  function pour(m) {
    const u = m.wet.u, k = M * site.R0; u.uAt.value.copy(rel); u.uDown.value.copy(ax[0]).multiplyScalar(m.c * k).addScaledVector(ax[2], -m.s * k); u.uOut.value.copy(ax[0]).multiplyScalar(m.s * k).addScaledVector(ax[2], m.c * k);
    u.uUpward.value.copy(ax[1]).multiplyScalar(M); u.uSpot.value.set(m.x, m.y, m.z, m.there); u.uTurn.value.set(m.c, m.s, .04 * M, m.nr % 97 * 13);
  }
  /** Write the instances of one shape again. */
  function refill(part) {
    part.all.forEach((it, i) => { part.place.array.set([it.x, it.y, it.z, it.yaw], i * 4); part.misc.array.set([it.row, 1, it.there, 0], i * 4); it.slot = i; if (it.pit) { it.pit.place.array.set([it.x, it.y, it.z, it.yaw]); it.pit.misc.array.set([it.row, 1, it.there, 0]); it.pit.place.needsUpdate = it.pit.misc.needsUpdate = true; it.pit.count(it.there > 0 ? 1 : 0); } });
    part.place.needsUpdate = part.misc.needsUpdate = true; part.count(part.all.length);
  }
  function smoke() { let wish = 0; for (const it of machines) for (const e of it.m.emitters) wish += Puffs.wish(e); puffs.share = Math.min(T.puffs > 400 ? 1 : .7, T.puffs / Math.max(1, wish)); puffs.clear(); for (const it of machines) { const { x, y, z, c, s } = it; it.rows = it.m.emitters.map(e => puffs.add(e, x + c * e.at[0] + s * e.at[2], y + e.at[1], z + c * e.at[2] - s * e.at[0], c * e.dir[0] + s * e.dir[2], e.dir[1], c * e.dir[2] - s * e.dir[0])); } }
  /** The trodden earth under a dry machine. */
  function dress(it) {
    ground.count(ROWS); if (it.dock) { ground.begin(it.row); ground.end(); } else { const { x, z, c, s } = it; ground.begin(it.row); soil(ground, it.m, (a, b) => [x - it.cx + c * a + s * b, z - it.cz + c * b - s * a], it.yaw, it.nr % 97 + uid * .1); ground.end(); }
    for (const m of machines) if (!m.dock && (m === it || !it.dock && Math.hypot(m.cx - it.cx, m.cz - it.cz) < 26)) ground.shape(height, m.row, m.cx, m.cz);
    seat(it);
  }
  /** Take away what has gone. */
  function sweep(all = false) {
    for (let i = machines.length - 1; i >= 0; i--) { const m = machines[i]; if (!m.leaving || !all && m.come > 0) continue; machines.splice(i, 1); m.part.all.splice(m.part.all.indexOf(m), 1); refill(m.part); if (m.pit) { m.pit.dispose(); m.pit = null; /* it knows the land */ } ground.begin(m.row); ground.end(); free.push(m.row); smoke(); if (!m.part.all.length) { m.part.dispose(); parts.splice(parts.indexOf(m.part), 1); } W && (W.epoch = ++epoch); }
  }

  // ---- working conditions ----------------------------------------------------------------------------------------------
  const env = { water: 1, wind: 7, temp: 15, snow: 0, ice: 0 };
  function weather() {
    const s = data.sites[uid], row = view.a.sites.find(uid), cell = row >= 0 ? view.a.sites.at(row, S.cell) : s?.cell, land = view.land; if (cell === undefined || !land) return;
    const get = n => { const a = view.a.field(n), b = view.b.field(n), l = data.lut[n]; return a && l ? l[a[cell]] * (1 - view.mix) + l[(b || a)[cell]] * view.mix : 0; };
    env.temp = get('temp'); env.ice = get('ice'); env.wind = 6.5 + 2.5 * Math.sin(view.time * .11 + uid) + 1.2 * Math.sin(view.time * .31); env.snow = smooth(2, 11.4, get('snow'));
    // the simulation's own rule for the speed of a river (nature/water.py, river_speed)
    const b = land.river?.[cell] || 0, flow = b ? FLOW[0] * (FLOW[1] / FLOW[0]) ** ((b - 1) / 254) : 0, d = land.down?.[cell] ?? -1, X = grid.xyz, h = land.height; let slope = .002;
    if (d >= 0) { const a = Math.acos(cl(X[cell * 3] * X[d * 3] + X[cell * 3 + 1] * X[d * 3 + 1] + X[cell * 3 + 2] * X[d * 3 + 2], -1, 1)) * RADIUS_KM; slope = cl((h[cell] - Math.max(h[d], 0)) / a / 1000, 2e-4, .08); }
    env.water = cl((Math.max(flow, 1e-3) / 20) ** .14 * (slope / .006) ** .3 * smooth(.15, 2, flow) * cl(1.15 - 1.3 * env.ice, 0, 1), 0, 6);
  }
  function seat(it) {
    const c = conditions(it.design, it.dock ? env.water : 0, env.wind, env.temp), D = it.m.drive, crewOnly = D.crew && !D.water && !D.wind && !D.fire, awake = view.hour > 6.2 && view.hour < 19.2;
    it.goal = !it.m.moving || c.share < .02 ? 0 : Math.pow(cl(c.share, 0, 1), .6) * (crewOnly && !awake ? 0 : 1);
    it.goalFire = D.fire ? 1 : 0; it.goalFrost = env.temp <= -4 || env.ice > .6 ? 1 : 0;
    if (it.fast < 0) { it.fast = it.goal; it.fire = it.goalFire; it.frost = it.goalFrost; it.T = view.time * it.fast; }            // turned as far as if it had been watched all along
  }

  // ---- being asked what is drawn ---------------------------------------------------------------------------------------------
  const dir = [0, 0, 0], seen = { kind: 'machine', id: '', what: '', dir, up: 0, size: [0, 0, 0], yaw: 0, alpha: 1, mark: false };
  const unasked = ctx.probe?.register('machines', { kinds: ['machine'],
    items(kind, visit) {
      if (!W || !group.visible || !site) return;
      for (const m of machines) { const a = m.there; if (a <= 0) continue; const c = m.m.core; site.at(m.cx, m.cz, dir); seen.id = `${uid}:${m.name}`; seen.what = m.dock ? 'water mill, machine ' + m.design.id : `${m.kind} machine ${m.design.id}`; seen.up = m.dock ? 0 : m.y - height(m.cx, m.cz); seen.size[0] = c.hi[0] - c.lo[0]; seen.size[1] = c.hi[1] - Math.min(0, c.lo[1]); seen.size[2] = c.hi[2] - c.lo[2]; seen.yaw = Math.atan2(m.c, m.s); seen.alpha = a; visit(seen); }
    },
    mask(kind) { masked = kind; if (yard) dressed(); } });
  function dressed() { const on = masked === null; if (cut?.mesh) cut.aside(!on); yard.u.uWhite.value = on ? 0 : 1; group.visible = !!W && (on || masked === 'machine' || ctx.probe.masked === 'person');              // the people are in this group
     ground.mesh.visible = puffs.mesh.visible = on; for (const p of parts) p.mesh.visible = p.all.length > 0 && (on || masked === 'machine'); for (const m of machines) if (m.pit) { m.pit.mesh.visible = on && m.there > 0; if (m.wet) m.wet.mesh.visible = m.pit.mesh.visible; } }

  // ---- every frame -------------------------------------------------------------------------------------------------------
  const foot = new THREE.Vector3(), byNear = (a, b) => a.near - b.near, order = [];
  const offs = [bus.on('quality', requality), bus.on('data', e => { if (e.name === 'mats') { looks = null; failed.clear(); scrap(); } if (e.name === 'designs') redrawn(); if (e.name === 'sites' || e.name === 'grow') places = null; }), source.on((land, changed) => { places = null; moved++; quake(changed); })];
  let known = 0;
  return {
    update(vw, dt) {
      const dist = rig.dist / M / 1000;                                        // km
      if (!view.a || !source.now || !data.designs.length || !data.mats.length || dist > reach() * FAR * (group.visible ? 1.08 : 1)) { if (group.visible || machines.length || busy) clear(); uid = -1; return; }
      if (!yard) kit();
      if (tick++ % 12 === 0 || uid < 0 && !busy) {
        const n = Object.keys(data.sites).length; if (n !== known) { known = n; places = null; }
        const r = nearest(); next = r < 0 ? -1 : view.a.sites.at(r, S.uid);
        const there = uid >= 0 && view.a.sites.find(uid) >= 0;
        if (r < 0) { if (uid >= 0 && !view.exact && there) return; }           // while scrubbing, wait for the frame itself
        else if (next === uid) { if ((!busy || still()) && view.exact && slotKey(r) + moved !== key && source.settled) lay(r); }
        // nor is a yard set up for a town that is gone again in a moment
        else if ((veil <= 0 || still() || uid < 0) && !(ctx.app.headSpeed > 2 && !ctx.clock.playing) && !(busy && uid < 0 && !still())) lay(r);
        if (site && uid >= 0 && !still()) { weather(); for (const m of machines) seat(m); }
      }
      if (still() && site && uid >= 0) { weather(); for (const m of machines) seat(m); }                    // the wind of this very second, not of some pictures ago
      if (!W) return;
      veil = still() ? 1 : cl(veil + (next === uid ? dt : -dt) * 2.5, 0, 1); if (veil <= 0 && next !== uid) { clear(); return; }
      // once the fine ground has been here the yard stays, while still finer ground comes under a camera that goes on down
      if (!landed && uid === W.uid && (still() || tick % 3 === 0)) { landed = !coarse(ctx.globe, site.at(0, 0)); for (const m of machines) if (landed && m.dock) landed = !coarse(ctx.globe, site.at(m.cx, m.cz)); }
      here = still() ? +landed : cl(here + (landed ? dt : -dt) * 2, 0, 1); W.landed = here * here * (3 - 2 * here);
      const u = yard.u, time = view.time % 3600;
      inYard(rig.eye, W.eye); const f2 = local(rig.focus, f0); W.focus[0] = f2[0]; W.focus[1] = site.y(f2[0], f2[1]); W.focus[2] = f2[1]; W.dist = dist * 1000; W.px = view.h / (2 * Math.tan(rig.fov * Math.PI / 360) * W.dist);
      u.uEye.value.set(W.eye[0], W.eye[1], W.eye[2]); u.uTime.value = time; u.uSnow.value += (env.snow - u.uSnow.value) * Math.min(1, still() ? 1 : dt * 2); u.uFlow.value = (u.uFlow.value + dt * Math.min(2, env.water / 1.6)) % 3600;
      sun.set(view.sun.dot(ax[0]), view.sun.dot(ax[1]), view.sun.dot(ax[2])); yard.daylight(sun);
      const e = 1 - Math.exp(-dt * 1.4), B = yard.bones, dark = 1 - smooth(.25, .6, yard.day), far = smooth(SEEN[0], SEEN[1], W.px * 5) * veil * W.landed; let gone = false; order.length = 0; ground.fade(far);
      for (const m of machines) {
        m.come = still() ? 1 : cl(m.come + (m.leaving ? -dt : dt) * 1.6, 0, 1); if (m.leaving && m.come <= 0) gone = true; const t = far * m.come;
        if (Math.abs(t - m.there) > .01 || t !== m.there && (t === 0 || t === 1)) { m.there = t; m.part.misc.array[m.slot * 4 + 2] = t; m.part.misc.needsUpdate = true; if (m.pit) { m.pit.misc.array[2] = t; m.pit.misc.needsUpdate = true; m.pit.count(t > 0 ? 1 : 0); } }
        m.fast += (m.goal - m.fast) * e; m.fire += (m.goalFire - m.fire) * e; m.frost += (m.goalFrost - m.frost) * e; m.T += dt * m.fast; if (still()) { m.fast = m.goal; m.fire = m.goalFire; m.frost = m.goalFrost; m.T = time * m.fast; }          // one picture alone: by the clock, not by how many came before
       
        B.state(m.row, m.T, m.fast, .15 + .85 * m.fire, m.frost); m.m.pose(m.T, B.data, B.at(m.row));
        drive(puffs, m.rows, m.m, m.T, time + m.nr % 97 * 3.1, m.fast * t, m.fire * t, m.frost, dark);
        for (const l of m.lights) { if (l.torch && dark < .02) continue; l.near = Math.hypot(m.x - W.focus[0], m.z - W.focus[2]); order.push(l); }
      }
      if (gone) sweep(); B.send(); holes(); if (still()) { for (const m of machines) m.pit?.fit?.(); } else if (machines.length) machines[tick % machines.length].pit?.fit?.();
      order.sort(byNear); const n = Math.min(order.length, T.lamps);
      for (let i = 0; i < n; i++) { const l = order[i], m = l.of, q = lamps[i]; q.x = m.x + m.c * l.at[0] + m.s * l.at[2]; q.y = m.y + l.at[1]; q.z = m.z + m.c * l.at[2] - m.s * l.at[0]; q.power = l.power * (l.torch ? dark : m.fire) * 1.6 * m.there; }
      yard.fires(lamps, n, time);
      puffs.u.uRight.value.set(rig.right.dot(ax[0]), rig.right.dot(ax[1]), rig.right.dot(ax[2])); puffs.u.uUp.value.set(rig.up.dot(ax[0]), rig.up.dot(ax[1]), rig.up.dot(ax[2]));
      puffs.u.uWind.value.set(env.wind * .11, 0, env.wind * .05); puffs.send();
      if (masked !== null) dressed();
      if (W.dist < 900 && masked === null) yard.shadows(W.focus[0], W.focus[1], W.focus[2], cl(W.dist * .62, 9, 90)); else u.uShadowOn.value = 0;
    },
    pick(ray) {
      if (!W || !group.visible) return null;
      let best = null; const o = v.copy(ray.origin).sub(origin), ox = o.dot(ax[0]) / M, oy = o.dot(ax[1]) / M, oz = o.dot(ax[2]) / M, dx = ray.dir.dot(ax[0]), dy = ray.dir.dot(ax[1]), dz = ray.dir.dot(ax[2]), k = 2 * Math.tan(rig.fov * Math.PI / 360) / view.h;
      for (const m of machines) {
        if (m.there < .3) continue; const px = m.cx - ox, py = m.y + m.top * .45 - oy, pz = m.cz - oz, t = px * dx + py * dy + pz * dz; if (t <= 0) continue;
        const q = Math.max(0, Math.hypot(px - dx * t, py - dy * t, pz - dz * t) - Math.max(m.r, m.top * .5) * .85) / (k * t);
        if (q < ray.radius && (!best || q < best.distance)) best = { kind: 'design', id: m.design.id, distance: q };
      }
      return best;
    },
    /** Everything needed near the ground, for app.js to build the shaders of ahead of time; people.js wears the same cloth. */
    warm() {
      if (!data.designs.length || !data.mats.length) return []; if (!yard) kit();
      const none = new THREE.BufferGeometry(), on = (mat, target = null) => [new THREE.Mesh(none, mat), target];
      return [...(cut?.mesh ? [on(cut.mat)] : []), ...(inlets.mat ? [on(inlets.mat)] : []), on(yard.machineMat), on(yard.material(yard.bones, { PEOPLE: 1 })), ...(yard.target ? [on(yard.machineDepth, yard.target), on(yard.depthMaterial(yard.bones, { PEOPLE: 1 }), yard.target)] : [])];
    },
    ready() { return rig.dist / M / 1000 > reach() * FAR || !view.a || !data.designs.length || !data.mats.length || !!source.now && !busy && tick > 2 && (next < 0 || uid === next); },
    dispose() { offs.forEach(f => f()); unasked?.(); scrap(); scene.remove(group); }
  };
}
const f0 = [0, 0];
