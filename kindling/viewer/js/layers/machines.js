// The nearest settlement's workshop yard: its real machines, turning, with their water, fire and dust.
//
// Which machines stand here comes from the recording (site fields d0..d5, n0..n5); how each is built and how fast its
// parts turn from designs.json; how hard it is working now from its measured power at the nearest test conditions and
// the weather in the cell. The strength of the stream and of the wind are not recorded per cell, so they are estimated
// here (see `weather`). A town with hundreds of machines shows at most a dozen, each kind at least once.
//
// For people.js, ctx.workshop (null when no yard is up):
//   epoch                  changes whenever the yard is rebuilt
//   uid group yard         site, the metre frame (x east, y up, z south), its light (machine/shade.js)
//   machines [{design, m, x, y, z, yaw, fast, row, kind}]
//   height(x, z)           metres of the ground in this frame, terraces included
//   local(dir, out)        unit vector on the planet -> [x, z]
//   eye focus dist         camera, focus point and distance in metres in this frame
//   reach                  radius in metres of the shadowed part
import * as THREE from 'three';
import { M } from '../grid.js';
import { anchorAt } from '../app.js';
import { Yard } from '../machine/shade.js';
import { Puffs } from '../machine/puffs.js';
import { Ground } from '../machine/ground.js';
import { build } from '../machine/build.js';
import { conditions } from '../machine/compile.js';
import { makeLooks, dye } from '../machine/looks.js';
import { soil, drive } from '../machine/show.js';

const TIER = [
  { most: 5, copies: 2, detail: .55, shadow: 512, lamps: 2, puffs: 260, px: 256 },
  { most: 7, copies: 2, detail: .75, shadow: 1024, lamps: 3, puffs: 420, px: 256 },
  { most: 10, copies: 3, detail: 1, shadow: 1536, lamps: 4, puffs: 700, px: 384 },
  { most: 12, copies: 3, detail: 1.25, shadow: 2048, lamps: 4, puffs: 900, px: 512 }];
const FAR = 1.6, FLAT = 6.2;             // km from which a yard is drawn; m of level ground round a machine
/** Rough radius of the things a town is made of (town.js), for keeping out of their way. */
export const GIRTH = { hut: 3, gable: 4.1, hip: 4.9, store: 3.9, hall: 8, shed: 3.8, mill: 4.8, windmill: 3.2, furnace: 2.8, headframe: 2.6, well: 1.2, stall: 1.7, stack: 1.5, pile: 1.3, heap: 3.6 };
const cl = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = cl((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };

export function create(ctx) {
  const { scene, data, bus, rig, surface, view, grid } = ctx, S = data.S;
  const v = new THREE.Vector3(), ax = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], origin = new THREE.Vector3(), sun = new THREE.Vector3();
  const group = new THREE.Group(); group.name = 'yard'; group.visible = false; scene.add(group);
  let looks = null, T, yard, ground, puffs, parts = [], machines = [], uid = -1, key = '', epoch = 0, job = 0, busy = false, tick = 0, W = null, failed = null;
  const lamps = Array.from({ length: 4 }, () => ({ x: 0, y: 0, z: 0, power: 0 }));

  function kit() {
    looks = looks || makeLooks(data.mats); T = TIER[ctx.opts.quality];
    yard = new Yard(ctx.renderer, looks, { shadow: T.shadow, lamps: T.lamps, machineRows: T.most });
    ground = new Ground(yard, group, { size: 40, n: 20, px: T.px, tiles: T.most }); puffs = new Puffs(yard, group, { most: T.puffs, share: T.puffs > 400 ? 1 : .7 });
  }
  function clear() { parts.forEach(p => p.dispose()); parts = []; machines = []; puffs?.clear(); ground?.count(0); W = ctx.workshop = null; group.visible = false; job++; busy = false; key = ''; }
  function scrap() { clear(); puffs?.dispose(); ground?.dispose(); yard?.dispose(); yard = null; uid = -1; }

  // ---- frame ----------------------------------------------------------------------------------------------------
  function local(dir, out) { const k = surface.radius(dir); v.copy(dir).multiplyScalar(k).sub(origin); out[0] = v.dot(ax[0]) / M; out[1] = v.dot(ax[2]) / M; return out; }
  const d0 = new THREE.Vector3();
  const bare = (x, z) => { d0.copy(ax[1]).addScaledVector(ax[0], x * M).addScaledVector(ax[2], z * M).normalize(); const r = surface.radius(d0); return (d0.multiplyScalar(r).sub(origin)).dot(ax[1]) / M; };
  function height(x, z) {
    let y = bare(x, z);
    for (let i = 0; i < machines.length; i++) { const m = machines[i], q = Math.max(Math.abs((x - m.cx)) / m.flat, Math.abs((z - m.cz)) / m.flat, Math.hypot(x - m.cx, z - m.cz) / (m.flat * 1.2)); if (q < 1.6) y += (m.y - y) * (1 - smooth(1, 1.6, q)); }
    return y;
  }

  // ---- who is near ------------------------------------------------------------------------------------------------
  function nearest() {
    const t = view.a.sites, f = view.focus, x = grid.xyz; let best = -1, bd = -2;
    for (let r = 0; r < t.n; r++) {
      const o = r * t.stride, c = t.rows[o + S.cell] * 3, d = x[c] * f.x + x[c + 1] * f.y + x[c + 2] * f.z + (t.rows[o] === uid ? 1e-9 : 0);
      if (d > bd) { bd = d; best = r; }
    }
    return best >= 0 && bd > Math.cos(2.2 / 300) ? best : -1;               // about two kilometres from the middle of the town
  }
  const slotKey = r => { let s = ''; for (let i = 0; i < 6; i++) { const n = view.a.sites.at(r, S['n' + i]); if (n > 0) s += `${view.a.sites.at(r, S['d' + i])}x${Math.min(T.copies, Math.ceil(Math.log2(n + 1)))} `; } return s; };

  /** Metres to spare round (x, z) for a machine of about five metres' radius. */
  function room(town, x, z, used) {
    let d = 9; for (const u of used) d = Math.min(d, Math.hypot(u[0] - x, u[1] - z) - 13);
    if (town) for (const i of town.plan.items) { const r = GIRTH[i[0]]; if (r) d = Math.min(d, Math.hypot(i[1] - x, i[2] - z) - r - 5); }
    return d;
  }

  // ---- building the yard -----------------------------------------------------------------------------------------------
  async function lay(r) {
    clear(); const mine = ++job; busy = true;
    // a yard takes as long as ten pictures to set up, so it is spread over them; true when it is no longer wanted
    const rest = async () => { if (!ctx.app.opts.shot) await new Promise(requestAnimationFrame); return mine !== job || !yard; };
    const t = view.a.sites, cell = t.at(r, S.cell), place = new THREE.Vector3(), town = ctx.region?.town(t.at(r, S.uid));
    uid = t.at(r, S.uid); key = slotKey(r) + view.land?.key; const hue = t.at(r, S.folk);
    if (town) place.copy(town.dir); else grid.dir(cell, place);
    const R = surface.radius(place); anchorAt(group, place, R); group.matrix.extractBasis(...ax); origin.setFromMatrixPosition(group.matrix); group.matrix.scale(v.set(M, M, M)); group.matrixWorldNeedsUpdate = true;
    // the kinds of machine, commonest first; each gets one place before any gets a second
    const kinds = []; for (let i = 0; i < 6; i++) { const n = t.at(r, S['n' + i]), d = data.designById.get(t.at(r, S['d' + i])); if (n > 0 && d) kinds.push({ d, n, copies: Math.min(T.copies, Math.ceil(Math.log2(n + 1))) }); }
    kinds.sort((a, b) => b.n - a.n); const want = [], used = [], count = {};
    for (let c = 0; c < T.copies; c++) for (const k of kinds) if (c < k.copies && want.length < T.most) want.push([k, c]);
    const list = [], xy = [0, 0];
    for (const [k, c] of want) {
      const kind = ctx.region?.kindOf(k.d) || 'crew', n = count[kind] = (count[kind] ?? -1) + 1, y = ctx.region?.yard(uid, k.d.id, n); let x, z, yaw;
      if (used.length && await rest()) return;
      if (y) {
        local(ctx.region.place(uid, y.x, y.z, place) || place, xy); yaw = y.yaw; let best = -1e9;
        // beside the house that keeps it, wherever there is most room; mills stay on the bank, their tail race towards the water
        for (let q = 0; q < (kind === 'water' ? 3 : 10); q++) {
          const a = q * .628, f = kind === 'water' ? [12, -12, 0][q] : Math.cos(a) * 11.5, s = kind === 'water' ? [-1.5, -1.5, -13][q] : Math.sin(a) * 11.5;
          const X = xy[0] + Math.sin(yaw) * f + Math.cos(yaw) * s, Z = xy[1] + Math.cos(yaw) * f - Math.sin(yaw) * s, spare = Math.min(3, room(town, X, Z, used)) + f * .02;
          if (spare > best) { best = spare; x = X; z = Z; }
        }
        if (best < -2.5) continue;
      } else { const a = list.length * 2.4 + uid; x = Math.cos(a) * (18 + list.length * 3); z = Math.sin(a) * (18 + list.length * 3); yaw = a; if (room(town, x, z, used) < -3) continue; }
      used.push([x, z]); list.push({ design: k.d, copy: c, kind, x, z, yaw });
    }
    dye(hue, dyeRgb); yard.u.uDye.value.setRGB(...dyeRgb.map(x => Math.pow(x, 2.2) * .8));
    // shapes arrive one by one, nearest first
    const f = local(rig.focus, [0, 0]); list.sort((a, b) => Math.hypot(a.x - f[0], a.z - f[1]) - Math.hypot(b.x - f[0], b.z - f[1]));
    W = ctx.workshop = { epoch: ++epoch, uid, group, yard, machines, height, local, bare, eye: [0, 0, 0], focus: [0, 0, 0], dist: 100, reach: 30, water: 1 };
    group.visible = true;
    for (const L of list) {
      let part = parts.find(p => p.design === L.design);
      if (!part) {
        let m; try { m = await build(L.design, looks, T.detail, rest); } catch (e) { if (failed !== L.design.id) console.warn('machine', L.design.id, e); failed = L.design.id; continue; }
        if (mine !== job || !yard) return;
        const bytes = m.mesh.n * 38 + m.mesh.idx.byteLength;
        while (!ctx.upload.take(bytes)) { await new Promise(requestAnimationFrame); if (mine !== job || !yard) return; }
        if (await rest()) return; part = yard.mesh(group, m.mesh, T.copies); part.design = L.design; part.m = m; part.n = 0; parts.push(part);
      }
      if (await rest()) return; const row = add(L, part);
      // the ground it stands on reaches under its neighbours
      for (let i = 0; i <= row; i++) if (i === row || Math.hypot(machines[i].cx - L.x, machines[i].cz - L.z) < 40) { if (await rest()) return; ground.shape(height, i, machines[i].cx, machines[i].cz); }
      ground.count(machines.length); W.epoch = ++epoch;
    }
    if (mine === job) busy = false;
  }
  const dyeRgb = [0, 0, 0];
  function add(L, part) {
    const m = part.m, row = machines.length, c = Math.cos(L.yaw), s = Math.sin(L.yaw), w = m.water, b = [Math.min(m.core.lo[0], w ? w.xs - 1.2 : 9), Math.max(m.core.hi[0], w ? w.xe + .8 : -9), Math.min(m.core.lo[2], w ? w.z0 - .3 : 9), Math.max(m.core.hi[2], w ? w.z1 + .3 : -9)];
    const mx = (b[0] + b[1]) / 2, mz = (b[2] + b[3]) / 2, flat = Math.max(FLAT, Math.hypot(b[1] - b[0], b[3] - b[2]) / 2 + .9), x = L.x - (c * mx + s * mz), z = L.z - (c * mz - s * mx);
    let y = -1e9; for (let i = 0; i < 9; i++) y = Math.max(y, bare(L.x + (i % 3 - 1) * flat * .7, L.z + (Math.floor(i / 3) - 1) * flat * .7));
    const it = { design: L.design, m, kind: L.kind, x, y: y + .04, z, yaw: L.yaw, cx: L.x, cz: L.z, flat, r: Math.hypot(b[1] - mx, b[3] - mz) * .92 + .2, top: m.core.hi[1], row, T: row * 7.7, fast: -1, fire: 0, frost: 0, goal: 0, c, s, rows: null, part }; it.lights = m.lights.map(l => ({ ...l, of: it, near: 0 }));
    machines.push(it);
    const p = part.place.array, q = part.misc.array, o = part.n * 4; p[o] = x; p[o + 1] = it.y; p[o + 2] = z; p[o + 3] = L.yaw; q[o] = row; q[o + 1] = 1; q[o + 2] = row * .37 % 1; q[o + 3] = 0;
    part.place.needsUpdate = part.misc.needsUpdate = true; part.count(++part.n);
    it.rows = m.emitters.map(e => puffs.add(e, x + c * e.at[0] + s * e.at[2], it.y + e.at[1], z + c * e.at[2] - s * e.at[0], c * e.dir[0] + s * e.dir[2], e.dir[1], c * e.dir[2] - s * e.dir[0]));
    ground.begin(row); soil(ground, m, (a, b) => [x - L.x + c * a + s * b, z - L.z + c * b - s * a], L.yaw, row + uid * .1);
    const plan = ctx.region?.town(uid)?.plan; if (plan?.river) { const h = plan.bank, d = L.x * h.x + L.z * h.z, side = d < 0 ? -1 : 1; ground.wipe(-h.x * side, -h.z * side, Math.abs(d) - plan.river.half - .2); }
    ground.end();
    seat(it); return row;
  }

  // ---- working conditions ----------------------------------------------------------------------------------------------
  const env = { water: 1, wind: 7, temp: 15, snow: 0 };
  function weather() {
    const s = data.sites[uid], row = view.a.sites.find(uid), cell = row >= 0 ? view.a.sites.at(row, S.cell) : s?.cell; if (cell === undefined) return;
    const get = n => { const a = view.a.field(n), b = view.b.field(n), l = data.lut[n]; return a && l ? l[a[cell]] * (1 - view.mix) + l[(b || a)[cell]] * view.mix : 0; };
    const river = (view.land?.river?.[cell] || 0) / 255;
    env.temp = get('temp'); env.water = env.temp <= -4 ? 0 : .8 + 1.9 * Math.sqrt(river); env.wind = 6.5 + 2.5 * Math.sin(view.time * .11 + uid) + 1.2 * Math.sin(view.time * .31);
    env.snow = smooth(3, 60, get('snow'));
  }
  function seat(it) {
    const c = conditions(it.design, it.kind === 'water' ? env.water : 0, env.wind, env.temp), D = it.m.drive, crewOnly = D.crew && !D.water && !D.wind && !D.fire, awake = view.hour > 6.2 && view.hour < 19.2;
    it.goal = !it.m.moving || c.share < .02 ? 0 : Math.pow(cl(c.share, 0, 1), .6) * (crewOnly && !awake ? 0 : 1);
    it.goalFire = D.fire ? 1 : 0; it.goalFrost = env.temp <= -4 ? 1 : 0;
    if (it.fast < 0) { it.fast = it.goal; it.fire = it.goalFire; it.frost = it.goalFrost; }
  }

  // ---- every frame -------------------------------------------------------------------------------------------------------
  const inYard = (p, out) => { v.copy(p).sub(origin); out[0] = v.dot(ax[0]) / M; out[1] = v.dot(ax[1]) / M; out[2] = v.dot(ax[2]) / M; return out; };
  const foot = new THREE.Vector3(), byNear = (a, b) => a.near - b.near, order = [];
  const offs = [bus.on('quality', () => scrap()), bus.on('data', e => { if (e.name === 'designs' || e.name === 'mats') { looks = null; scrap(); } })];

  return {
    update(vw, dt) {
      const dist = rig.dist / M / 1000;                                        // km
      if (!view.a || !view.land || !data.designs.length || !data.mats.length || dist > FAR * (group.visible ? 1.15 : 1)) { if (group.visible || machines.length || busy) clear(); uid = -1; return; }
      if (!yard) kit();
      if (tick++ % 12 === 0 || uid < 0) {
        const r = nearest();
        if (r < 0) { if (uid >= 0 && !view.exact) return; if (uid >= 0) clear(); uid = -1; return; }           // while scrubbing, wait for the frame itself
        const id = view.a.sites.at(r, S.uid);
        // nor is a yard set up for a town that is gone again in a moment
        if (id !== uid && ctx.app.headSpeed > 2 && !ctx.clock.playing) { if (uid >= 0) clear(); uid = -1; return; }
        if (id !== uid) lay(r); else if (!busy && view.exact && slotKey(r) + view.land?.key !== key) lay(r);
        weather(); for (const m of machines) seat(m);
      }
      if (!W) return;
      const u = yard.u, time = view.time % 3600;
      inYard(rig.eye, W.eye); inYard(foot.copy(rig.focus).multiplyScalar(surface.radius(rig.focus)), W.focus); W.dist = dist * 1000;
      u.uEye.value.set(W.eye[0], W.eye[1], W.eye[2]); u.uTime.value = time; u.uSnow.value += (env.snow - u.uSnow.value) * Math.min(1, dt * 2);
      sun.set(view.sun.dot(ax[0]), view.sun.dot(ax[1]), view.sun.dot(ax[2])); yard.daylight(sun);
      const e = 1 - Math.exp(-dt * 1.4), B = yard.bones, dark = 1 - smooth(.25, .6, yard.day); order.length = 0;
      for (const m of machines) {
        m.fast += (m.goal - m.fast) * e; m.fire += (m.goalFire - m.fire) * e; m.frost += (m.goalFrost - m.frost) * e; m.T += dt * m.fast;
        B.state(m.row, m.T, m.fast, .15 + .85 * m.fire, m.frost); m.m.pose(m.T, B.data, B.at(m.row));
        drive(puffs, m.rows, m.m, m.T, time + m.row * 3.1, m.fast, m.fire, m.frost, dark);
        for (const l of m.lights) { if (l.torch && dark < .02) continue; l.near = Math.hypot(m.x - W.focus[0], m.z - W.focus[2]); order.push(l); }
      }
      B.send();
      order.sort(byNear); const n = Math.min(order.length, T.lamps);
      for (let i = 0; i < n; i++) { const l = order[i], m = l.of, q = lamps[i]; q.x = m.x + m.c * l.at[0] + m.s * l.at[2]; q.y = m.y + l.at[1]; q.z = m.z + m.c * l.at[2] - m.s * l.at[0]; q.power = l.power * (l.torch ? dark : m.fire) * 1.6; }
      yard.fires(lamps, n, time);
      puffs.u.uRight.value.set(rig.right.dot(ax[0]), rig.right.dot(ax[1]), rig.right.dot(ax[2])); puffs.u.uUp.value.set(rig.up.dot(ax[0]), rig.up.dot(ax[1]), rig.up.dot(ax[2]));
      puffs.u.uWind.value.set(env.wind * .11, 0, env.wind * .05); puffs.send();
      W.reach = cl(W.dist * .62, 9, 90);
      if (W.dist < 900) yard.shadows(W.focus[0], W.focus[1], W.focus[2], W.reach); else u.uShadowOn.value = 0;
    },
    pick(ray) {
      if (!W || !group.visible) return null;
      let best = null; const o = v.copy(ray.origin).sub(origin), ox = o.dot(ax[0]) / M, oy = o.dot(ax[1]) / M, oz = o.dot(ax[2]) / M, dx = ray.dir.dot(ax[0]), dy = ray.dir.dot(ax[1]), dz = ray.dir.dot(ax[2]), k = 2 * Math.tan(rig.fov * Math.PI / 360) / view.h;
      for (const m of machines) {
        const px = m.cx - ox, py = m.y + m.top * .45 - oy, pz = m.cz - oz, t = px * dx + py * dy + pz * dz; if (t <= 0) continue;
        const q = Math.max(0, Math.hypot(px - dx * t, py - dy * t, pz - dz * t) - Math.max(m.r, m.top * .5) * .85) / (k * t);
        if (q < ray.radius && (!best || q < best.distance)) best = { kind: 'design', id: m.design.id, distance: q };
      }
      return best;
    },
    /** Everything needed near the ground, for app.js to build the shaders of ahead of time; people.js wears the same cloth. */
    warm() {
      if (!data.designs.length || !data.mats.length) return []; if (!yard) kit();
      const none = new THREE.BufferGeometry(), on = (mat, target = null) => [new THREE.Mesh(none, mat), target];
      return [on(yard.machineMat), on(yard.material(yard.bones, { PEOPLE: 1 })), ...(yard.target ? [on(yard.machineDepth, yard.target), on(yard.depthMaterial(yard.bones, { PEOPLE: 1 }), yard.target)] : [])];
    },
    ready() { return dist() > FAR || !view.a || !data.designs.length || !data.mats.length || (!busy && tick > 2); },
    dispose() { offs.forEach(f => f()); scrap(); scene.remove(group); }
  };
  function dist() { return rig.dist / M / 1000; }
}
