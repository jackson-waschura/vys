// Between orbit and workshop: towns that grow and fall to ruin, their fields, pits, mills and smoke; rivers with
// water in them; woods. From far away towns, trees and carts are drawn larger than life (course.js `larger`), so a
// town is something to look at from 60 km up, and they shrink to true size by the time you stand in the street.
//
// How a town is drawn. town.js decides once where everything could stand. Each frame one row of numbers per visible
// town goes to the GPU (homes, stores, water works, crops, how warm, how wealthy, ...), and the vertex shader raises,
// ruins or hides each thing by comparing its index with those numbers. Playing, scrubbing and seasons therefore cost
// one small texture. Machines set the works: a design that gives more power in flowing water gets a mill by the
// river, one that gives more in wind a sail tower, one that burns fuel a furnace, the rest a crew shed.
//
// For other layers, ctx.region:
//   K                                how much larger than life things are now (1 below about 700 m)
//   town(uid)                        {slot, uid, dir, K, radius (m), hearth {x, z}, plan (town.js layout)} or null if not on screen
//   place(uid, x, z, out)            unit vector of a spot x (east), z (south) metres from the site's middle, true size
//   home(uid, out)                   unit vector of the hearth, on screen or not
//   yard(uid, design, copy)          {x, z, yaw, kind: 'water'|'wind'|'fire'|'crew'} the paved yard kept for a machine
//   kindOf(design)                   the same classification
//   stats
import * as THREE from 'three';
import { M, RELIEF, RADIUS_KM, groundRadius, faceCoords, dirs } from '../grid.js';
import { shared } from '../shaders/globe-common.js';
import { courses, larger, hash, Course } from '../course.js';
import { laying, hearthOf, homes, CAT, MAX, KIND, PAINT } from '../town.js';
import { shape, SHAPES } from '../props.js';
import * as G from '../shaders/region.js';
import { eased } from './ground.js';

/** Math.hypot, but quick and without leaving anything behind for the garbage collector. */
const span3 = (x, y, z = 0) => Math.sqrt(x * x + y * y + z * z);

const NEAR = [350, 500, 1000, 1600];     // metres within which a tree is drawn in full, by quality
const COLS = 10, STEP = 12;
const TIER = [
  { towns: 28, items: 5000, trees: 4500, reach: .7, tufts: 700, river: 1 },
  { towns: 44, items: 9000, trees: 7000, reach: .85, tufts: 1600, river: 1 },
  { towns: 72, items: 16000, trees: 13000, reach: 1.1, tufts: 3600, river: 1.4 },
  { towns: 96, items: 26000, trees: 20000, reach: 1.35, tufts: 5200, river: 1.8 }];
// how far a shape reaches from its middle, how tall it is (for its shadow; negative = stretched along x), and its chimney
const BODY = { hut: [3, 4.6], gable: [4.1, 5.6], hip: [4.9, 6], store: [3.9, 7.4], hall: [7.4, 11], shed: [3.8, 3.2], mill: [4.6, 6.6], windmill: [3, 11], furnace: [2.6, 9], headframe: [2.4, 9], well: [1.2, 1.9], stall: [1.7, 2], stack: [1.5, 1.9], pile: [1.3, 1], boat: [1.6, 1.2], bridge: [1, -1], weir: [1, -1], jetty: [0, 0], heap: [3.6, 1.9], bush: [1.1, 1.2] };
const LIGHT = new Set(['stall', 'stack', 'pile', 'boat', 'bush']);          // gone with the people, never a ruin
const FLUE = { hut: [0, 4.6, 0, .8], gable: [1.75, 6.5, -2.2, .9], hip: [0, 7.2, -4.3, 1], hall: [0, 11, 0, 1], furnace: [0, 9.3, -1, 2], shed: null };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), mixf = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };

/** What moves a machine, from what the workshop measured under different water, wind and fuel. */
export function kindOf(d) {
  if (!d) return 'crew';
  const p = d.power || [], still = Math.max(p[0] || 0, 1);
  if (Math.max(p[1] || 0, p[2] || 0) > still * 1.3) return 'water';
  if (Math.max(p[3] || 0, p[4] || 0) > still * 1.3) return 'wind';
  return Math.max(...(d.fuel || [0])) > 0 ? 'fire' : 'crew';
}

export function create(ctx) {
  const { scene, data, grid, tex, view, rig, surface, bus } = ctx, sh = shared(ctx), course = courses(ctx, sh.uniforms.uNoise.value), ground = eased(grid);
  const cellKm = grid.cell_km, S = data.S, group = new THREE.Group(); group.name = 'region'; scene.add(group);
  const F = n => data.manifest.fields.find(x => x.name === n) || { lo: 0, hi: 1 }, lohi = n => { const f = F(n); return new THREE.Vector2(f.lo, f.hi); };
  let T = TIER[ctx.opts.quality];
  const SLOTS = 96;
  const rows = new Float32Array(SLOTS * COLS * 4), siteTex = new THREE.DataTexture(rows, COLS, SLOTS, THREE.RGBAFormat, THREE.FloatType);
  siteTex.minFilter = siteTex.magFilter = THREE.NearestFilter; siteTex.needsUpdate = true;
  const U = {
    ...tex.uniforms, ...sh.uniforms, uRight: { value: rig.right }, uUp: { value: rig.up }, uSite: { value: siteTex }, uTime: { value: 0 }, uEyeH: { value: 900 }, uPxM: { value: 1 },
    uTemp: { value: lohi('temp') }, uSnowR: { value: lohi('snow') }, uEyeHi: { value: new THREE.Vector3() }, uEyeLo: { value: new THREE.Vector3() }, uK: { value: 1 }, uCell: { value: cellKm * 1000 }, uShow: { value: 0 }, uLook: { value: new THREE.Vector4(0, 0, 0, 0) }
  };
  const stats = { towns: 0, items: 0, trees: 0, rebuilds: 0, layoutMs: 0, treeMs: 0 };
  const make = (geo, vertexShader, fragmentShader, order, extra = {}, own = {}) => {
    const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({ uniforms: { ...U, ...own }, vertexShader, fragmentShader, ...extra }));
    m.frustumCulled = false; m.renderOrder = order; m.visible = false; group.add(m); return m;
  };
  const soft = { transparent: true, depthWrite: false };

  // ---- buffers: one per shape, plus paint, shadows + glow, smoke ---------------------------------------------------
  const attrs = (geo, buf, stride) => { ['aA', 'aB', 'aC', 'aV'].slice(0, stride / 4).forEach((n, i) => geo.setAttribute(n, new THREE.InterleavedBufferAttribute(buf, 4, i * 4))); };
  class Pool {
    constructor(geo, stride = STEP, cap = 256, far = null) { this.geo = geo; this.far = far; this.stride = stride; this.n = 0; this.alloc(cap); }
    alloc(cap) {
      const old = this.a; this.a = new Float32Array(cap * this.stride); if (old) this.a.set(old.subarray(0, this.n * this.stride));
      this.buf = new THREE.InstancedInterleavedBuffer(this.a, this.stride).setUsage(THREE.DynamicDrawUsage); attrs(this.geo, this.buf, this.stride); if (this.far) attrs(this.far, this.buf, this.stride);
      if (old) { this.geo.dispose(); this.far?.dispose(); } this.geo._maxInstanceCount = undefined; if (this.far) this.far._maxInstanceCount = undefined;
    }
    room(k) { const need = (this.n + k) * this.stride; if (need > this.a.length) this.alloc(Math.ceil(need / this.stride * 1.6)); }
    done(mesh) { this.geo.instanceCount = this.n; if (this.far) this.far.instanceCount = this.n; mesh.visible = this.n > 0; if (this.n) { this.buf.clearUpdateRanges(); this.buf.addUpdateRange(0, this.n * this.stride); this.buf.needsUpdate = true; } }
  }
  const solid = new THREE.ShaderMaterial({ defines: { OPENS: 1 }, uniforms: U, vertexShader: G.BUILD_VERT, fragmentShader: G.BUILD_FRAG, side: THREE.FrontSide });
  const pools = {}, meshes = {};
  for (const k of KIND) { const g = shape(k); pools[k] = new Pool(g, STEP, 256, shape(k, true)); const m = meshes[k] = new THREE.Mesh(g, solid); m.frustumCulled = false; m.renderOrder = 3; m.visible = false; group.add(m); }
  const plane = (w, h) => { const p = new THREE.PlaneGeometry(1, 1, w, h), g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', p.attributes.position); g.setIndex(p.index); g.instanceCount = 0; return g; };
  const paintPool = new Pool(plane(3, 2), STEP, 1024, plane(1, 1)), paintMesh = make(paintPool.geo, G.PAINT_VERT, G.PAINT_FRAG, 1.2, { ...soft, side: THREE.DoubleSide });
  const shadePool = new Pool(plane(1, 1), STEP, 1024), shadeMesh = make(shadePool.geo, G.SHADE_VERT, G.SHADE_FRAG, 1.6, { ...soft, side: THREE.DoubleSide });
  const glowGeo = plane(1, 1), glowMesh = make(glowGeo, G.GLOW_VERT, G.GLOW_FRAG, 5, { ...soft, side: THREE.DoubleSide, blending: THREE.AdditiveBlending });
  const puff = new THREE.InstancedBufferGeometry(); { const p = [], ix = []; for (let i = 0; i < 12; i++) { p.push(-1, -1, i, 1, -1, i, 1, 1, i, -1, 1, i); ix.push(i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3); } puff.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); puff.setIndex(ix); puff.instanceCount = 0; }
  const smokePool = new Pool(puff, 16, 256), smokeMesh = make(puff, G.SMOKE_VERT, G.SMOKE_FRAG, 6, { ...soft, side: THREE.DoubleSide });

  // ---- every site there ever was -----------------------------------------------------------------------------------------
  let past = [];                       // sites with an end, for ruins: {uid, cell, end (frame)}
  const born = new Map();              // cell -> true: where towns ever stood, for the way roads leave
  function census() {
    past = []; const before = new Set(born.keys()), apart = new Map(twin); born.clear(); twin.clear(); const held = new Map();
    for (const k in data.sites) {
      const s = data.sites[k]; born.set(s.cell, true); let h = held.get(s.cell); if (!h) held.set(s.cell, h = []);
      // two towns that ever stood in one cell at the same time keep apart; one founded after the other fell rises on its ruins
      let n = 0; for (const o of h) if ((o.ended_step ?? Infinity) > (s.founded_step ?? 0) && (s.ended_step ?? Infinity) > (o.founded_step ?? 0)) n++;
      if (n) twin.set(+k, n); h.push(s); if (s.ended_step !== null && s.ended_step !== undefined) past.push({ uid: +k, cell: s.cell, end: (s.ended_step - data.step0) / data.stepsPerFrame, pop: 0, asked: false }); }
    // a town that appears may turn the streets of its neighbours: those plans are looked over, one by one, while the old ones stand
    if (before.size !== born.size || [...born.keys()].some(c => !before.has(c))) census_++;
    for (const uid of new Set([...apart.keys(), ...twin.keys()])) if (apart.get(uid) !== twin.get(uid)) { const s = byUid.get(uid); if (s) release(s); for (const k of plans.keys()) if (k.startsWith(uid + ':')) plans.delete(k); }
  }
  let census_ = 0, eraLand = null, eraCensus = -1, eraKey = '';
  /** What a plan depends on: the land, and where towns ever stood. */
  const era = () => { if (eraLand !== view.land.key || eraCensus !== census_) { eraLand = view.land.key; eraCensus = census_; eraKey = `${eraLand}|${census_}`; } return eraKey; };
  const kinds = new Map(), kind = id => { let k = kinds.get(id); if (k === undefined) { const d = data.designById.get(id); k = kindOf(d); if (d) kinds.set(id, k); } return k; };
  const smelts = id => { const e = data.designById.get(id)?.effect; if (!e) return 0; for (const r of e) if (r[4] > .1 || r[0] > .1 && r[4] > 0) return 1; return 0; };
  // what struck a town: raids, fires and quakes leave holes that are mended over a couple of years
  const HARM = { 13: .30, 14: .5, 15: .22, 18: .4, 23: .35, 24: .55, 30: .8, 31: .35 }, BURN = { 14: .5, 18: .8, 23: .7, 24: .9, 30: .8 };
  let harm = [];
  const ledger = () => { const num = e => typeof e.kind === 'number' ? e.kind : data.manifest.names.events.indexOf(e.kind); harm = data.events.filter(e => HARM[num(e)] && e.cell >= 0).map(e => ({ kind: num(e), cell: e.cell, uid: e.site_uid, t: (e.step - data.step0) / data.stepsPerFrame, mag: e.mag || .3 })); };

  // ---- plans ---------------------------------------------------------------------------------------------------------------
  const plans = new Map(), v = new THREE.Vector3(), X = new THREE.Vector3(), Y = new THREE.Vector3(), Z = new THREE.Vector3(), O = new Float64Array(6);
  const twin = new Map();              // uid -> how many older sites stood in its cell in its own time
  /** East (X), up (Y) and south (Z) at a site. A second town in one cell stands a little way off. */
  function basis(cell, uid) {
    grid.dir(cell, Y); X.set(-Y.y, Y.x, 0).normalize(); Z.crossVectors(X, Y);
    const k = twin.get(uid); if (!k) return;
    const a = k * 2.4 + cell, d = .3 * cellKm / RADIUS_KM; Y.addScaledVector(X, Math.cos(a) * d).addScaledVector(Z, Math.sin(a) * d).normalize(); X.set(-Y.y, Y.x, 0).normalize(); Z.crossVectors(X, Y);
  }
  /** Where everything stands in a town, worked out on the spot if need be. */
  function plan(uid, cell) {
    const old = plans.get(`${uid}:${cell}`); if (old && old.land === era()) return old;
    const g = planning(uid, cell); for (;;) { const r = g.next(); if (r.done) return r.value; }
  }
  let sketch = null;                   // the plan being drawn: {key, land, steps}
  /** The same without keeping a picture waiting: null until it is ready. One town at a time; `ms` is what this picture can give. */
  function planSoon(uid, cell, ms) {
    const key = `${uid}:${cell}`, old = plans.get(key); if (old && old.land === era()) return old;
    if (!sketch || sketch.land !== era()) sketch = { key, land: era(), steps: planning(uid, cell) };
    if (sketch.key !== key && sketch.asked > tick - 3) return null;       // still busy with one that is wanted too
    if (sketch.key !== key) sketch = { key, land: era(), steps: planning(uid, cell) };
    sketch.asked = tick;
    for (const until = performance.now() + ms; ;) { const r = sketch.steps.next(); if (r.done) { sketch = null; return r.value; } if (performance.now() > until) return null; }
  }
  /** The river that runs through the middle of a town, in the frame that basis() has just set, or null. */
  function streamOf(uid, cell, land) {
    if (land.river[cell] < 60 || twin.get(uid) || !course.riverRun(course.rivers(land), cell, O, 0)) return null;
    v.set(O[0], O[1], O[2]); return { angle: Math.atan2(v.dot(Z), v.dot(X)), half: Course.halfWidth(land.river[cell]) };
  }
  function* planning(uid, cell) {
    const key = `${uid}:${cell}`, land = view.land, age = era(); let t0 = performance.now(), ms = 0; basis(cell, uid);
    const rest = () => { ms += performance.now() - t0; }, on = () => { t0 = performance.now(); };
    // roads leave a cell towards its neighbours; the likeliest are those with other towns that way
    const out = [];
    for (let q = 0; q < 4; q++) { let c = cell, near = 0; for (let i = 1; i <= 9; i++) { c = grid.nbr[c * 4 + q]; if (land.height[c] <= 0) break; if (born.has(c)) { near = 10 - i; break; } if (i < 5) near += .1; } const c1 = grid.nbr[cell * 4 + q]; if (land.height[c1] <= 0) near = -1; course.node(c1, born.has(c1), O, 0); v.set(O[0], O[1], O[2]).sub(Y); out.push({ a: Math.atan2(v.dot(Z), v.dot(X)), near }); }
    out.sort((a, b) => b.near - a.near);
    const river = streamOf(uid, cell, land);
    let coast = false; for (let q = 0; q < 4; q++) { const c1 = grid.nbr[cell * 4 + q], side = q < 2 ? 2 : 0; if (land.height[c1] <= 0 || land.height[grid.nbr[c1 * 4 + side]] <= 0 || land.height[grid.nbr[c1 * 4 + side + 1]] <= 0) coast = true; }      // little room there
    // a new land often has the same river running through the same town: then it stands as it stood
    const arms = out.filter(o => o.near >= 0).map(o => o.a), same = `${arms}|${river?.angle}|${river?.half}|${coast}`, old = plans.get(key);
    if (old && old.same === same) { old.land = age; return old; }
    const steps = laying(uid, arms, river); let p;
    for (;;) { const r = steps.next(); if (r.done) { p = r.value; break; } rest(); yield; on(); }
    rest(); yield; on();
    // to buffers: per shape, slot left empty
    p.same = same; p.coast = coast; p.land = age; p.by = new Map(); p.shade = []; p.smoke = [];
    let i = 0;
    for (const [k, x, z, yaw, size, height, cat, index, seed] of p.items) {
      const b = BODY[k], lod = k === 'hall' || k === 'bridge' || k === 'weir' ? 0 : hash(uid, i++, 5) * (cat === CAT.home ? .98 : cat === CAT.store ? .7 : .35);
      const row = [x, z, yaw, 0, size, height, cat + (LIGHT.has(k) ? .25 : 0), index, seed, lod, b[0], b[1]];
      let list = p.by.get(k); if (!list) p.by.set(k, list = []); list.push(row);
      if (i % 100 === 99) { rest(); yield; on(); }
      if (b[1] > 0) p.shade.push(row);
      const f = FLUE[k]; if (f && (k !== 'hut' && k !== 'gable' && k !== 'hip' || hash(uid, i, 9) < .42)) p.smoke.push([...row, ...f]);
    }
    rest(); yield; on();
    p.ground = p.paint.map(([type, x, z, yaw, len, wid, cat, index, seed]) => [x, z, yaw, 0, len, wid, cat, index, seed, 0, PAINT[type], 0]);
    rest(); yield; on();
    const out_ = Float64Array.from(p.ground.filter(g => g[10] === PAINT.field), g => span3(g[0], g[1])).sort();                      // how far out the fields lie, nearest first
    p.eaten = Array.from(p.far, r => { let a = 0, b = out_.length; while (a < b) { const m = a + b >> 1; if (out_[m] < r + 12) a = m + 1; else b = m; } return a; });
    p.ground.sort((a, b) => order(a[10]) - order(b[10]));
    rest(); yield; on();
    // the fields again, nearest first as they are ploughed, for the trees that keep out of them: middle, turn, half sizes, how far out
    const fields = p.ground.filter(g => g[10] === PAINT.field).sort((a, b) => a[7] - b[7]), F = p.fields = new Float32Array(fields.length * 8);
    fields.forEach((g, i) => { const l = g[4] * .5 + 3, w = g[5] * .5 + 3; F.set([g[0], g[1], Math.cos(g[2]), Math.sin(g[2]), l, w, g[7], span3(l, w)], i * 8); }); p.wide = 0; for (let i = 0; i < F.length; i += 8) p.wide = Math.max(p.wide, span3(F[i], F[i + 1]) + F[i + 7]);
    rest(); stats.layoutMs = Math.max(stats.layoutMs * .9, ms);
    plans.set(key, p); if (plans.size > 260) plans.delete(plans.keys().next().value);
    return p;
  }
  const order = t => t === PAINT.field ? 0 : t === PAINT.pit ? 1 : t === PAINT.street ? 2 : 3;

  // ---- which towns are on screen --------------------------------------------------------------------------------------------
  const slots = Array.from({ length: SLOTS }, (_, i) => ({ slot: i, uid: -1, cell: -1, plan: null, seen: 0, near: 0, q: 1, lod: 1, dir: new THREE.Vector3(), X: new THREE.Vector3(), Z: new THREE.Vector3(), r: 1, K: 1, radius: 0, fade: 0, peak: 0, ended: null, wind: [0, 0], hue: [0, 0, 0], hearth: null, room: new Float32Array(8) }));
  const byUid = new Map(), cand = []; let candN = 0, tick = 0, dirty = false, waitingPlans = false;
  const offer = (uid, cell, near, weight, ended) => { const c = cand[candN] ||= {}; c.uid = uid; c.cell = cell; c.near = near; c.rank = near - weight; c.ended = ended; candN++; };
  const far = Math.min(75, 7.2 * cellKm), nearFade = far * .55;
  /** Does anybody live in this cell now? */
  function settled(cell) { const t = view.a.sites; for (let r = 0; r < t.n; r++) if (t.rows[r * t.stride + S.cell] === cell) return true; return false; }
  function choose(dist) {
    candN = 0; tick++;
    const h = view.height_km, reachKm = Math.min(Math.sqrt(2 * RADIUS_KM * (h + 1.5)) + 6, dist * 3.2 + cellKm * 1.2), reach = Math.cos(Math.min(1.5, reachKm / RADIUS_KM)), f = rig.focus, xyz = grid.xyz;
    if (dist < far) {
      for (const fr of view.b === view.a ? [view.a] : [view.a, view.b]) {
        const t = fr.sites;
        for (let r = 0; r < t.n; r++) {
          const o = r * t.stride, c = t.rows[o + S.cell] * 3, dot = f.x * xyz[c] + f.y * xyz[c + 1] + f.z * xyz[c + 2];
          if (dot < reach) continue;
          if (fr !== view.a && view.a.sites.find(t.rows[o]) >= 0) continue;
          offer(t.rows[o], t.rows[o + S.cell], Math.acos(Math.min(1, dot)) * RADIUS_KM, Math.log(1 + t.rows[o + S.pop]) * .06 * dist, null);
        }
      }
      for (const p of past) {
        if (view.t < p.end - 1 || view.t > p.end + 260 || view.a.sites.find(p.uid) >= 0) continue;
        const c = p.cell * 3, dot = f.x * xyz[c] + f.y * xyz[c + 1] + f.z * xyz[c + 2];
        if (dot >= reach && !settled(p.cell)) offer(p.uid, p.cell, Math.acos(Math.min(1, dot)) * RADIUS_KM, 0, p);
      }
    }
    // the nearest ones win when there are more than we may draw
    const max = Math.min(T.towns, SLOTS);
    if (candN > max) { cand.length = candN; cand.sort((a, b) => a.rank - b.rank); }
    const n = Math.min(candN, max);
    let planned = 0; waitingPlans = false;
    for (let i = 0; i < n; i++) {
      const c = cand[i]; let s = byUid.get(c.uid);
      if (s && s.cell !== c.cell) { release(s); s = null; }
      if (!s) {
        s = null; for (const x of slots) if (x.uid < 0) { s = x; break; }
        if (!s) continue;
        const p = ctx.app.opts.shot ? plan(c.uid, c.cell) : planSoon(c.uid, c.cell, planned++ ? 0 : 4); if (!p) { waitingPlans = true; continue; }
        s.plan = p; s.uid = c.uid; s.cell = c.cell; s.fade = ctx.app.opts.shot ? 1 : 0; s.peak = 0; s.peakAt = -1; s.lod = 0; byUid.set(c.uid, s); dirty = true;
        basis(c.cell, c.uid); s.dir.copy(Y); s.X.copy(X); s.Z.copy(Z);
        const lat = Math.abs(Y.z), a = (lat < .5 ? Math.PI : 0) + (hash(c.uid, 3) - .5) * 1.4; s.wind[0] = Math.cos(a); s.wind[1] = Math.sin(a);
      } else if (s.plan.land !== era()) { const p = ctx.app.opts.shot ? plan(c.uid, c.cell) : planSoon(c.uid, c.cell, planned++ ? 0 : 4); if (!p) waitingPlans = true; else if (p !== s.plan) { s.plan = p; dirty = true; } }
      s.seen = tick; s.near = c.near; s.ended = c.ended;
    }
    for (const s of slots) if (s.uid >= 0 && s.seen !== tick) release(s);
    stats.towns = byUid.size;
  }
  function release(s) { byUid.delete(s.uid); s.uid = -1; s.plan = null; rows[s.slot * COLS * 4 + 3] = 0; dirty = true; }

  /** The most people this place held within living memory, so that a shrunken town keeps its empty houses. */
  function peakOf(s) {
    let p = 0;
    for (const fr of data.keys.values()) { if (fr.i > view.t) continue; const r = fr.sites.find(s.uid); if (r >= 0) p = Math.max(p, fr.sites.at(r, S.pop) * Math.exp((fr.i - view.t) / 90)); }
    if (s.ended && !s.ended.pop) {
      const last = Math.max(0, Math.ceil(s.ended.end) - 1), fr = data.frame(last), r = fr ? fr.sites.find(s.uid) : -1;            // asks for the last frame it lived in
      if (r >= 0) s.ended.pop = fr.sites.at(r, S.pop); else if (fr) s.ended.pop = 60;
    }
    return s.ended ? Math.max(p, s.ended.pop) : p;
  }

  // ---- the row of numbers ------------------------------------------------------------------------------------------------------
  const works = new Float32Array(4), WORK = { water: 0, wind: 1, fire: 2, crew: 3 }, rgb = [0, 0, 0], rgb2 = [0, 0, 0];
  const lut = n => data.lut[n], cellv = (n, c) => { const l = lut(n), a = view.a.field(n), b = view.b.field(n); return mixf(l[a[c]], l[b[c]], view.mix); };
  const byte = (n, c) => { const a = view.a.field(n), b = view.b.field(n); return mixf(a[c], b[c], view.mix) / 255; };
  const E = rig.eye; let peaks = 0;                                       // how many towns may look through the past in this picture
  function state(s, dist, dt) {
    const a = view.a.sites, b = view.b.sites, ra = a.find(s.uid), rb = b.find(s.uid), m = view.mix, o = s.slot * COLS * 4, c = s.cell;
    const get = col => mixf(ra >= 0 ? a.at(ra, col) : 0, rb >= 0 ? b.at(rb, col) : 0, m), one = col => ra >= 0 && rb >= 0 ? mixf(a.at(ra, col), b.at(rb, col), m) : ra >= 0 ? a.at(ra, col) : rb >= 0 ? b.at(rb, col) : 0;
    const pop = get(S.pop), fed = one(S.fed), warm = one(S.warm), power = one(S.power), wealth = smooth(.02, .45, power / Math.max(60, pop)), key = Math.floor(view.t / 4);
    if ((s.peakAt !== key || !s.peak) && (peaks-- > 0 || ctx.app.opts.shot)) { s.peakAt = key; s.peak = Math.max(1, peakOf(s)); } else if (!s.peak) { rows[o + 3] = s.K = s.radius = 0; s.q = s.r = 1; return; }
    works.fill(0); let ore = 0;
    for (let i = 0; i < 6; i++) {
      for (let f = 0; f < 2; f++) {
        const t = f ? b : a, r = f ? rb : ra; if (r < 0) continue;
        const d = t.at(r, S['d' + i]); if (d < 0) continue;
        const n = t.at(r, S['n' + i]) * (f ? m : 1 - m), k = kind(d); works[WORK[k]] += n; if (k === 'fire') ore += n * smelts(d);
      }
    }
    const some = n => n <= 0 ? 0 : Math.pow(n, .58);
    const now = homes(pop), was = Math.max(now, homes(s.peak)), live = now > 0 ? now : 0, base = live > 0 ? live : was;                 // counts are kept at their peak when all have gone
    const share = live > 0 ? was / live : 1, gone = live > 0 ? 0 : 1;
    // for an empty place the counts are 0 but the shader needs a peak: hold a hair of homes and a huge share
    const cnt = gone ? 1e-3 : 1, shr = gone ? was / 1e-3 : share;
    const farm = byte('farm', c), P = s.plan;
    const temp = cellv('temp', c), trend = lut('temp')[view.b.field('temp')[c]] - lut('temp')[view.a.field('temp')[c]];
    let hurt = 0, burnt = 0;
    for (let i = 0; i < harm.length; i++) {
      const e = harm[i], age = view.t - e.t; if (age < -.01 || age > 40) continue;
      if (e.uid !== s.uid) { const x = grid.xyz, d = (x[e.cell * 3] * s.dir.x + x[e.cell * 3 + 1] * s.dir.y + x[e.cell * 3 + 2] * s.dir.z); if (d < Math.cos(cellKm * 1.6 / RADIUS_KM) || e.uid >= 0) continue; }
      hurt = Math.max(hurt, HARM[e.kind] * (.4 + .6 * e.mag) * Math.exp(-age / 7)); burnt = Math.max(burnt, (BURN[e.kind] || 0) * Math.exp(-age / 9));
    }
    const meals = Math.max(Math.exp(-((view.hour - 7.2) ** 2) / 1.6), Math.exp(-((view.hour - 18.4) ** 2) / 3));                 // hearths are fed in the morning and for the evening meal
    const cap = (P.coast ? .33 : .42) * cellKm * 1000 / (2 * P.half + 260), Kg = larger(dist), K = Math.pow(Math.pow(Kg, -4) + Math.pow(cap, -4), -.25), q = clamp(Kg / K, 1, 2.3);
    s.fade = Math.min(1, s.fade + dt * 1.6); const fade = s.fade * smooth(far, nearFade, dist);
    s.q = q; s.K = K * fade; s.radius = P.far[Math.min(MAX.home, Math.round(gone ? was * .6 : now))]; s.pop = pop;
    sh.folkColor(one(S.folk), rgb);
    const metres = Math.max(0, ground(view.land.height, s.dir.x, s.dir.y, s.dir.z)), R = 1 + metres * RELIEF * M;
    s.r = R; s.metres = metres;
    const w = (i, x, y, z, ww) => { const k = o + i * 4; rows[k] = x; rows[k + 1] = y; rows[k + 2] = z; rows[k + 3] = ww; };
    w(0, s.dir.x * R - E.x, s.dir.y * R - E.y, s.dir.z * R - E.z, s.K);
    w(1, s.X.x, s.X.y, s.X.z, metres); w(2, s.dir.x, s.dir.y, s.dir.z, q);
    const ruinWorks = gone ? .35 : 1;
    w(3, base * cnt, Math.min(MAX.store, base / 12 * (.5 + .5 * fed)) * cnt, Math.min(P.works[2].length, some(works[0])) * ruinWorks, Math.min(P.works[3].length, some(works[1])) * ruinWorks);
    w(4, Math.min(P.works[4].length, some(works[2])), Math.min(P.works[5].length, some(works[3])), Math.min(MAX.field, (pop / 6.5 + P.eaten[Math.round(Math.min(MAX.home, now))]) * (.35 + 1.1 * farm) * (.6 + .4 * fed)), P.pit ? Math.min(3, .75 * Math.pow(ore, .45)) : 0);
    w(5, rgb[0], rgb[1], rgb[2], warm * (.55 + .45 * fed) * (gone ? 0 : 1));
    w(6, shr, s.ended ? clamp((view.t - s.ended.end) / 240, 0, 1) : 0, wealth, (.34 + .66 * smooth(17, 0, temp)) * (.62 + .38 * meals) * warm * (gone ? 0 : 1));
    // more of something than was sent to the GPU: send again, with room to spare
    for (let i = 0; i < 8; i++) if (rows[o + 12 + i] * shr > s.room[i]) { dirty = true; break; }
    w(7, temp, trend, byte('snow', c), s.radius); w(8, fed, byte('moist', c), hurt, burnt); w(9, s.wind[0], s.wind[1], byte('ash', c) + byte('dirt', c) * .4, fade * smooth(far * .8, far * .35, dist));
  }

  // ---- filling the buffers ----------------------------------------------------------------------------------------------------------
  const list = [];
  function fill() {
    dirty = false; stats.rebuilds++;
    for (const k of KIND) pools[k].n = 0; paintPool.n = shadePool.n = smokePool.n = 0;
    list.length = 0; for (const s of slots) if (s.uid >= 0) list.push(s);
    list.sort((a, b) => a.near - b.near);
    let left = T.items; stats.items = 0;
    const put = (pool, src, slot, maxLod, room) => {
      pool.room(src.length); const st = pool.stride; let n = pool.n;
      for (const r of src) { if (r[9] > maxLod || r[7] >= room[r[6] | 0]) continue; const o = n++ * st; for (let j = 0; j < st; j++) pool.a[o + j] = r[j]; pool.a[o + 3] = slot; }
      const k = n - pool.n; pool.n = n; return k;
    };
    for (const s of list) {
      const thin = 1.75 / Math.pow(s.lod, 1.6 * smooth(14, 90, rows[s.slot * COLS * 4 + 12])), budget = left > 900 ? 1 : left > 0 ? .4 : .12, max = Math.min(thin, s.near > view.height_km * 2.2 + 3 ? .5 : 2) * budget;
      for (let i = 0, o = s.slot * COLS * 4; i < 8; i++) s.room[i] = rows[o + 12 + i] * rows[o + 24] * 1.3 + 5;
      for (const [k, src] of s.plan.by) left -= put(pools[k], src, s.slot, max, s.room);
      put(paintPool, s.plan.ground, s.slot, 9, s.room); put(shadePool, s.plan.shade, s.slot, max, s.room); put(smokePool, s.plan.smoke, s.slot, max * .8, s.room);
    }
    for (const k of KIND) { pools[k].done(meshes[k]); stats.items += pools[k].n; }
    paintPool.done(paintMesh); shadePool.done(shadeMesh); smokePool.done(smokeMesh);
    attrs(glowGeo, shadePool.buf, STEP); glowGeo._maxInstanceCount = undefined; glowGeo.instanceCount = shadePool.n; glowMesh.visible = shadePool.n > 0;
  }

  // ---- woods -------------------------------------------------------------------------------------------------------------------------------
  // A lattice of 2^15 steps per cube face (14.4 m). Level L keeps one tree of each 2^L x 2^L block, and the one it keeps
  // is always one that the level below had too, so rising through the levels only ever takes trees away.
  const N0 = 32768;
  /** Is this spot inside one of the town's fields, as large as the town is drawn now? */
  function ploughed(s, p) {
    if (!(s.K > 0)) return false;
    const u = (p[0] * s.X.x + p[1] * s.X.y + p[2] * s.X.z) / (M * s.K), w = (p[0] * s.Z.x + p[1] * s.Z.y + p[2] * s.Z.z) / (M * s.K), n = rows[(s.slot * COLS + 4) * 4 + 2];
    const F = s.plan.fields; if (u * u + w * w > s.plan.wide * s.plan.wide) return false;
    for (let i = 0; i < F.length && F[i + 6] < n; i += 8) {
      const dx = u - F[i], dz = w - F[i + 1], r = F[i + 7]; if (dx > r || dx < -r || dz > r || dz < -r) continue;
      const c = F[i + 2], q = F[i + 3]; if (Math.abs(c * dx - q * dz) < F[i + 4] && Math.abs(q * dx + c * dz) < F[i + 5]) return true;
    }
    return false;
  }
  class Scatter {
    constructor(names, defines, tall, wild) {
      this.wild = wild; this.cap = 0; this.sets = [0, 1].map(() => ({ level: -99, pools: null, at: new THREE.Vector3(), n: 0 }));
      this.kinds = names.map((name, i) => {
        const g = shape(name), far = wild ? null : shape(name, true), geo2 = plane(1, 1), own = { uAt: { value: new THREE.Vector3() }, uFocus: { value: new THREE.Vector3() }, uScale: { value: 1 }, uThin: { value: 0 }, uReach: { value: 1 }, uWild: { value: wild ? 1 : 0 }, uFade: { value: 0 }, uTall: { value: tall[i] }, uGeo: { value: null }, uGeoRes: { value: 1 } };
        const mesh = make(g, G.TREE_VERT, G.TREE_FRAG, 3, { defines: { ...defines[i] }, side: wild ? THREE.DoubleSide : THREE.FrontSide }, own);
        const shade = wild ? null : make(geo2, G.TREE_SHADE_VERT, G.TREE_SHADE_FRAG, 1.7, { ...soft, defines: { ...defines[i] }, side: THREE.DoubleSide }, own);
        let wood = null; if (far) { wood = new THREE.Mesh(far, mesh.material); wood.renderOrder = mesh.renderOrder; wood.frustumCulled = false; wood.visible = false; mesh.parent.add(wood); }
        return { g, far, geo2, own, mesh, shade, wood, buf: [null, null], n: [0, 0], near: [0, 0], from: -1 };
      });
      this.live = 0; this.job = null;
    }
    resize(cap) {
      if (cap === this.cap) return; this.cap = cap; this.job = null; this.sets[0].level = this.sets[1].level = -99;
      for (const k of this.kinds) for (let i = 0; i < 2; i++) k.buf[i] = new THREE.InstancedInterleavedBuffer(new Float32Array(cap * 8), 8).setUsage(THREE.DynamicDrawUsage);
      this.bind(0);
    }
    bind(i) {
      this.live = i;
      for (const k of this.kinds) { k.from = -1; for (const g of [k.g, k.geo2]) { g.setAttribute('aT', new THREE.InterleavedBufferAttribute(k.buf[i], 4, 0)); g.setAttribute('aU', new THREE.InterleavedBufferAttribute(k.buf[i], 4, 4)); g._maxInstanceCount = undefined; } }
    }
    /** Start gathering plants around the focus. span: metres to cover. */
    start(level, span) {
      const { f, a, b } = faceCoords(rig.focus.x, rig.focus.y, rig.focus.z), cells = N0 / 2 ** level, i0 = Math.floor((a + 1) / 2 * cells), j0 = Math.floor((b + 1) / 2 * cells), half = Math.ceil(span / (RADIUS_KM * 1000 * Math.PI / 2 / cells));
      const set = this.sets[1 - this.live]; set.level = level; set.at.copy(rig.focus); set.span = span; set.version = dyn; set.t = view.t; set.k = larger(rig.dist * RADIUS_KM);
      this.job = { set, buf: 1 - this.live, f, i0, j0, half, j: 0, level, n: this.kinds.map(() => 0), cells };
    }
    /** Look at some more of the lattice; true when a finished set has just been shown. */
    work(budget) {
      const J = this.job; if (!J) return false;
      const g = grid.n, P = grid.padIndex, p = g + 2, fa = view.a.field('forest'), fb = view.b.field('forest'), ma = view.a.field('moist'), at = J.set.at;
      const until = performance.now() + budget; let checks = 0;
      for (; J.j <= J.half * 2; J.j++, J.i = -J.half) for (let i = J.i ?? -J.half; i <= J.half; i++) {
        if ((++checks & 31) === 0 && performance.now() > until) { J.i = i; return false; }
        const jj = J.j & 1 ? (J.j + 1) >> 1 : -(J.j >> 1);                             // from the middle outwards
        if (i * i + jj * jj > J.half * J.half) continue;
        let I = J.i0 + i, Q = J.j0 + jj, up = J.level + 1;
        const pick = hash(I >> 1, (Q >> 1) + J.f * 70001, up), stays = Math.floor(pick * 4) === (I & 1) + (Q & 1) * 2;
        for (let l = J.level; l > 0; l--) { const h = Math.floor(hash(I, Q + J.f * 70001, l) * 4); I = I * 2 + (h & 1); Q = Q * 2 + (h >> 1); }
        const s1 = hash(I, Q + J.f * 70001, 0), s2 = hash(I, Q + J.f * 70001, 101), s3 = hash(I, Q + J.f * 70001, 202);
        const den = J.level < 0 ? J.cells : N0, ga = (I + .1 + s1 * .8) / den * 2 - 1, gb = (Q + .1 + s2 * .8) / den * 2 - 1;
        if (!this.wild) {                                       // no wood here now or in the next frame: do not even send it
          const u = clamp((ga + 1) * g / 2 + .5, 0, g + .999), w = clamp((gb + 1) * g / 2 + .5, 0, g + .999), iu = Math.min(g, u | 0), iw = Math.min(g, w | 0), o = (J.f * p + iw) * p + iu;
          const c0 = P[o], c1 = P[o + 1], c2 = P[o + p], c3 = P[o + p + 1], most = Math.max(fa[c0], fa[c1], fa[c2], fa[c3], fb[c0], fb[c1], fb[c2], fb[c3]) / 255;
          const hedge = Math.max(ma[c0], ma[c1], ma[c2], ma[c3]) / 255 * .10;             // a few trees stand in hedges wherever it is not dry
          if (Math.max(most < .04 ? 0 : most * 1.3 + .12, hedge) < (s3 * 7.31) % 1) continue;
        }
        dirs(J.f, ga, gb, O, 0);
        const lat = Math.abs(O[2]), cold = lat * 1.25 + Math.max(0, ground(view.land.height, O[0], O[1], O[2])) / 3800, k = this.kinds.length > 1 && (this.wild ? s1 < .018 : cold + (hash(I >> 5, Q >> 5, 7) - .5) * .5 + (s1 - .5) * .22 > .62) ? 1 : 0;
        const n = J.n[k]; if (n >= this.cap) continue;
        // the town whose clearing it might stand in
        let slot = -1, md = 1e9;
        for (const s of slots) if (s.uid >= 0) { const dx = s.dir.x - O[0], dy = s.dir.y - O[1], dz = s.dir.z - O[2], d = Math.sqrt(dx * dx + dy * dy + dz * dz) / M; if (d < md) { md = d; slot = s.slot; } }
        if (md > cellKm * 600) slot = -1;
        if (slot >= 0 && !this.wild && ploughed(slots[slot], O)) continue;
        const A = this.kinds[k].buf[J.buf].array, o = n * 8;
        A[o] = O[0] - at.x; A[o + 1] = O[1] - at.y; A[o + 2] = O[2] - at.z; A[o + 3] = s3; A[o + 4] = slot; A[o + 5] = md; A[o + 6] = this.wild ? 1e4 : (stays ? 1 : -1) * waterside(O); A[o + 7] = s1 * 6.283;
        J.n[k]++;
      }
      this.kinds.forEach((k, i) => { const b = k.buf[J.buf]; k.geo2.instanceCount = k.n[J.buf] = J.n[i]; k.near[J.buf] = this.wild ? J.n[i] : this.front(b.array, J.n[i]); b.clearUpdateRanges(); b.addUpdateRange(0, Math.max(1, J.n[i]) * 8); b.needsUpdate = true; });
      this.bind(J.buf); this.job = null; J.set.n = J.n.reduce((a, b) => a + b, 0);
      return true;
    }
    /** Bring the trees within NEAR metres of the middle to the front of the list: those are drawn in full. Returns how many. */
    front(A, n) {
      const r = NEAR[ctx.opts.quality] * M, t = this.swap ||= new Float32Array(8); let k = 0;
      for (let i = 0; i < n; i++) { const o = i * 8; if (span3(A[o], A[o + 1], A[o + 2]) > r) continue; if (i !== k) { t.set(A.subarray(o, o + 8)); A.copyWithin(o, k * 8, k * 8 + 8); A.set(t, k * 8); } k++; }
      return k;
    }
    show(scale, thin, reachM, fade) {
      const set = this.sets[this.live], on = set.level > -99 && fade > .01;
      for (const k of this.kinds) {
        const n = k.n[this.live], near = k.far && plainTrees ? 0 : k.near[this.live];
        k.g.instanceCount = near; k.mesh.visible = on && near > 0; if (k.shade) k.shade.visible = on && n > 0;
        if (k.wood) {
          k.wood.visible = on && n > near; k.far.instanceCount = n - near;
          if (k.from !== near) { k.from = near; const b = k.buf[this.live]; k.far.setAttribute('aT', new THREE.InterleavedBufferAttribute(b, 4, near * 8)); k.far.setAttribute('aU', new THREE.InterleavedBufferAttribute(b, 4, near * 8 + 4)); k.far._maxInstanceCount = undefined; }
        }
        if (!on) continue;
        const u = k.own; u.uAt.value.set(set.at.x - E.x, set.at.y - E.y, set.at.z - E.z); u.uFocus.value.set(rig.focus.x - E.x, rig.focus.y - E.y, rig.focus.z - E.z);
        u.uScale.value = scale; u.uThin.value = thin; u.uReach.value = reachM * M; u.uFade.value = fade;
      }
      return on;
    }
  }
  const woods = new Scatter(['broad', 'conifer'], [{}, { CONIFER: 1 }], [7, 8]), wild = new Scatter(['tuft', 'rock'], [{}, {}], [.7, .7], true);
  let dyn = 0, globeMat = null, plainTrees = false, plainTowns = false;
  /** Trees keep out of the sea and lakes as the globe paints them, if its baked heights can be read. */
  function baked() {
    const m = ctx.globe?.land; if (!m || m === globeMat || m.packed) return; globeMat = m;
    for (const s of [woods, wild]) for (const k of s.kinds) { k.own.uGeo = m.uGeo; k.own.uGeoRes = m.uGeoRes; for (const x of [k.mesh, k.shade]) if (x) { x.material.uniforms.uGeo = m.uGeo; x.material.uniforms.uGeoRes = m.uGeoRes; x.material.defines.BAKED = 1; x.material.needsUpdate = true; } }
    U.uGeo = m.uGeo; U.uGeoRes = m.uGeoRes; for (const x of [paintMesh, shadeMesh, riverMesh]) { x.material.uniforms.uGeo = U.uGeo; x.material.uniforms.uGeoRes = U.uGeoRes; }
    for (const x of [solid, paintMesh.material, shadeMesh.material, riverMesh.material]) { x.defines = { ...x.defines, BAKED: 1 }; x.needsUpdate = true; }
  }
  function grow(dist) {
    const fade = smooth(26, 13, dist), k = larger(dist), lv = Math.max(0, Math.log2(k)), level = Math.floor(lv) + 1, thin = lv + 1 - level, reach = Math.max(950, 1250 * Math.min(k, 1.28 * dist + .7)) * T.reach;
    if (fade > 0) {
      const set = woods.sets[woods.live], moved = set.level > -99 ? set.at.distanceTo(rig.focus) / M : 1e9;
      const job = woods.job, want = set.level !== level || moved > reach * .16 || Math.abs(set.t - view.t) > 3 || set.version !== dyn || k < 4 && Math.abs(Math.log(k / set.k)) > .3;      // fields are drawn larger from afar, and trees make way for them
      if (want && (!job || job.level !== level || job.set.at.distanceTo(rig.focus) / M > reach * .4)) woods.start(level, reach * 1.22);
      const t0 = performance.now();
      if (woods.job) { woods.work(ctx.app.opts.shot ? 1e9 : 2); stats.treeMs = Math.max(stats.treeMs * .98, performance.now() - t0); }
      stats.trees = woods.sets[woods.live].n;
    }
    // while a coarser or finer set is still being gathered, the old one shows all it has
    const have = woods.sets[woods.live].level;
    woods.show(1.75 * k, have === level ? thin : have < level ? 1 : 0, reach, fade);
    const close = smooth(.42, .2, dist);
    if (close > 0) {
      const set = wild.sets[wild.live], moved = set.level > -99 ? set.at.distanceTo(rig.focus) / M : 1e9, r = 105 * Math.sqrt(T.reach);
      if ((set.level < -50 || moved > 18 || set.version !== dyn) && !wild.job) wild.start(Math.log2(Math.sqrt(Math.PI * r * r * 1.5625 / (T.tufts * .97)) / 14.4), r * 1.25);
      if (wild.job) wild.work(ctx.app.opts.shot ? 1e9 : 1.5);
      wild.show(1, 0, r, close);
    } else wild.show(1, 0, 1, 0);
  }

  // ---- rivers --------------------------------------------------------------------------------------------------------------------------------
  const stripGeo = new THREE.BufferGeometry(); let riverAt = new THREE.Vector3(9, 9, 9), riverKey = null;
  const riverMesh = make(stripGeo, G.RIVER_VERT, G.RIVER_FRAG, 1.4, { ...soft, side: THREE.DoubleSide });
  // Two sets of banks: one on screen, one being laid a little at a time.
  // first, after, step: where the rivers near here run, for trees; river points in a hash of 700 m boxes, and the way from each to the next
  const MAXV = 24000, HN = 16384, banks = [0, 1].map(() => {
    const p = new Float32Array(MAXV * 3), lo = new Float32Array(MAXV * 3), ac = new Float32Array(MAXV * 3), s = new Float32Array(MAXV * 4), ix = new Uint16Array(MAXV * 3);
    return { p, lo, ac, s, ix, at: { position: new THREE.BufferAttribute(p, 3), aLo: new THREE.BufferAttribute(lo, 3), aAcross: new THREE.BufferAttribute(ac, 3), aS: new THREE.BufferAttribute(s, 4) }, index: new THREE.BufferAttribute(ix, 1), first: new Int32Array(HN).fill(-1), after: new Int32Array(MAXV / 2), step: new Float32Array(MAXV / 2 * 3) };
  });
  let bank = 0, laying_ = null;
  const showBanks = () => { const b = banks[bank]; for (const n in b.at) stripGeo.setAttribute(n, b.at[n]); stripGeo.setIndex(b.index); };
  showBanks(); stripGeo.setDrawRange(0, 0);
  const per0 = Math.round(clamp(cellKm * 1000 / 170, 8, 56)), FINE = 4, line = new Float64Array((per0 * FINE * 1.35 + 4) * 3), path = new Float64Array(line.length), RA = new Float64Array(3), RB = new Float64Array(3);
  const BOX = 700 * M, hk = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & (HN - 1);
  /** Distance to the nearest river in units of that river's half width. */
  function waterside(p) {
    const x = Math.floor(p[0] / BOX), y = Math.floor(p[1] / BOX), z = Math.floor(p[2] / BOX); let best = 1e4; const rv = banks[bank], { first, after, step } = rv;
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) for (let e = first[hk(x + i, y + j, z + k)]; e >= 0; e = after[e]) {
      const o = e * 6; let ax = rv.p[o] - p[0], ay = rv.p[o + 1] - p[1], az = rv.p[o + 2] - p[2]; const bx = step[e * 3], by = step[e * 3 + 1], bz = step[e * 3 + 2], l = bx * bx + by * by + bz * bz, t = l > 0 ? clamp(-(ax * bx + ay * by + az * bz) / l, 0, 1) : 0;
      ax += bx * t; ay += by * t; az += bz * t; const d = Math.sqrt(ax * ax + ay * ay + az * az) / M / (rv.s[e * 8 + 2] * 1.4 + 4); if (d < best) best = d;
    }
    return best + 1e-3;
  }
  /** Lay the banks around the focus; yields after each stretch of river, and shows them when all are done. */
  function* rivers() {
    const rv = banks[1 - bank], { first, after, step } = rv, here = era(); first.fill(-1);
    const land = view.land, map = course.rivers(land), xyz = grid.xyz, reach = Math.cos(Math.max(40, cellKm * 3) / RADIUS_KM * T.river), f = rig.focus.clone(), fineIn = Math.cos(cellKm * 2.1 / RADIUS_KM); let nv = 0, ni = 0;
    for (let c = 0; c < grid.C; c++) {
      const to = map.next[c]; if (to < 0 || f.x * xyz[c * 3] + f.y * xyz[c * 3 + 1] + f.z * xyz[c * 3 + 2] < reach) continue;
      // close to the eye the bends are drawn in full, further off a stretch every couple of hundred metres will do
      const per = per0 * (f.x * xyz[c * 3] + f.y * xyz[c * 3 + 1] + f.z * xyz[c * 3 + 2] > fineIn ? FINE : 1), PRE = Math.round(per * .3);
      if (nv + (per + PRE + 1) * 2 > MAXV) break;
      const pre = map.from[c] < 0 && born.has(c) ? PRE : 0;
      course.riverRun(map, c, RA, 0); course.riverRun(map, to, RB, 0);
      course.thread(xyz, c * 3, xyz, to * 3, RA, 0, RB, 0, .5, per + 1, true, line, pre * 3, born.has(c), born.has(to));
      // a town at the head of its river has the spring above it, not in its market place
      for (let i = 0; i < pre; i++) for (let d = 0; d < 3; d++) line[i * 3 + d] = xyz[c * 3 + d] + RA[d] * (i - pre) / per;
      const n = pre + per;
      const h0 = Course.halfWidth(land.river[c]), h1 = land.height[to] <= 0 ? h0 * 1.6 + 10 : Course.halfWidth(land.river[to]);
      for (let i = 0; i <= n; i++) {                                     // the bends
        const t = (i - pre) / per, x = line[i * 3], y = line[i * 3 + 1], z = line[i * 3 + 2], q = i < n ? i : i - 1;
        let ax = line[q * 3 + 3] - line[q * 3], ay = line[q * 3 + 4] - line[q * 3 + 1], az = line[q * 3 + 5] - line[q * 3 + 2];
        let cx = y * az - z * ay, cy = z * ax - x * az, cz = x * ay - y * ax; const l = span3(cx, cy, cz) || 1; cx /= l; cy /= l; cz /= l;
        const half = mixf(h0, h1, Math.max(0, t)), quiet = (born.has(c) ? smooth(0, .12, Math.abs(t)) : 1) * (born.has(to) ? smooth(0, .12, 1 - t) : 1) * Math.sin(clamp(Math.min(Math.abs(t) * 8, (1 - t) * 8), 0, 1) * Math.PI / 2);
        const g = 1 / (M * Math.max(420, half * 26)), w = (course.noise(x * g, y * g, z * g) * 1.2 + course.noise(x * g * 2.3 + 3, y * g * 2.3, z * g * 2.3) * .5) * Math.max(70, half * 3.2) * M * quiet;
        path[i * 3] = x + cx * w; path[i * 3 + 1] = y + cy * w; path[i * 3 + 2] = z + cz * w;
      }
      // near the eye, water takes a corner in a long curve; it keeps to its line where it runs through a town
      if (per > per0) for (let k = 0; k < 40; k++) for (let i = 1; i < n; i++) {
        const t = (i - pre) / per, w = .5 * (born.has(c) ? smooth(.03, .16, Math.abs(t)) : 1) * (born.has(to) ? smooth(.03, .16, 1 - t) : 1) * smooth(0, .05, Math.min(1, Math.abs(t), 1 - t) + (born.has(c) || born.has(to) ? 0 : .01)); if (w <= 0) continue;
        for (let d = 0; d < 3; d++) { const o = i * 3 + d; path[o] += ((path[o - 3] + path[o + 3]) / 2 - path[o]) * w; }
      }
      for (let i = 0; i <= n; i++) {                                     // the banks, square to the way the water really runs
        const t = (i - pre) / per, X0 = path[i * 3], Y0 = path[i * 3 + 1], Z0 = path[i * 3 + 2], p = Math.max(0, i - 1) * 3, q = Math.min(n, i + 1) * 3, half = mixf(h0, h1, Math.max(0, t));
        let ax = path[q] - path[p], ay = path[q + 1] - path[p + 1], az = path[q + 2] - path[p + 2];
        if (i === 0) { ax = RA[0]; ay = RA[1]; az = RA[2]; } else if (i === n) { ax = RB[0]; ay = RB[1]; az = RB[2]; }
        let cx = Y0 * az - Z0 * ay, cy = Z0 * ax - X0 * az, cz = X0 * ay - Y0 * ax; const l = span3(cx, cy, cz) || 1; cx /= l; cy /= l; cz /= l;
        // the spring starts as a thread; the mouth fades into the sea, a side stream into the main one
        const a = land.height[to] <= 0 ? smooth(1, .72, t) : map.from[to] !== c ? smooth(1, .965, t) : 1, thin = pre ? smooth(-.3, .02, t) * .9 + .1 : map.from[c] < 0 ? smooth(0, .5, t) * .85 + .15 : 1;
        // a side stream that joins inside a town: how far in, in sixteenths, for the shader to hide while the town is drawn larger than life
        const side = map.from[to] !== c && born.has(to) ? Math.floor(smooth(.45, .7, t) * 16) * 2 : 0;
        for (const sd of [-1, 1]) {
          const o = nv * 3; rv.p[o] = X0; rv.p[o + 1] = Y0; rv.p[o + 2] = Z0; rv.lo[o] = X0 - rv.p[o]; rv.lo[o + 1] = Y0 - rv.p[o + 1]; rv.lo[o + 2] = Z0 - rv.p[o + 2]; rv.ac[o] = cx; rv.ac[o + 1] = cy; rv.ac[o + 2] = cz;
          rv.s[nv * 4] = sd; rv.s[nv * 4 + 1] = (t - map.down[c]) * cellKm; rv.s[nv * 4 + 2] = half * thin; rv.s[nv * 4 + 3] = a + side; nv++;
        }
        { const e = (nv - 2) >> 1, o = e * 6, h = hk(Math.floor(rv.p[o] / BOX), Math.floor(rv.p[o + 1] / BOX), Math.floor(rv.p[o + 2] / BOX)); after[e] = first[h]; first[h] = e; if (i > 0) for (let d = 0; d < 3; d++) step[e * 3 - 3 + d] = rv.p[o + d] - rv.p[o - 6 + d]; step[e * 3] = step[e * 3 + 1] = step[e * 3 + 2] = 0; }
        if (i < n) { const e = nv - 2; rv.ix[ni++] = e; rv.ix[ni++] = e + 1; rv.ix[ni++] = e + 3; rv.ix[ni++] = e; rv.ix[ni++] = e + 3; rv.ix[ni++] = e + 2; }
      }
      yield;
    }
    for (const n in rv.at) { const a = rv.at[n]; a.clearUpdateRanges(); a.addUpdateRange(0, nv * a.itemSize); a.needsUpdate = true; }
    rv.index.clearUpdateRanges(); rv.index.addUpdateRange(0, ni); rv.index.needsUpdate = true;
    if (riverKey !== here) dyn++;                      // the woods make way for the new banks
    bank = 1 - bank; showBanks(); stripGeo.setDrawRange(0, ni); riverKey = here; riverAt.copy(f);
  }

  // ---- for others ----------------------------------------------------------------------------------------------------------------------------
  const CATNAME = { water: 2, wind: 3, fire: 4, crew: 5 };
  const api = ctx.region = {
    K: 1, stats, kindOf,
    town: uid => byUid.get(uid) || null,
    /** Is the town laid out for the land as it lies now? Until then it stands as it stood before. */
    settled(uid) { const s = byUid.get(uid); return !s || s.plan.land === era(); },
    /** Where the heart of a town is, on screen or not: a town by a river stands a little off the middle of its cell. */
    home(uid, out) {
      const cell = byUid.get(uid)?.cell ?? data.sites[uid]?.cell; if (cell === undefined) return null;
      if (!view.land || !view.a) return grid.dir(cell, out);
      let h = plans.get(`${uid}:${cell}`)?.hearth; if (!h) { basis(cell, uid); h = hearthOf(uid, streamOf(uid, cell, view.land)); } return api.place(uid, h.x, h.z, out);
    },
    place(uid, x, z, out) { const s = byUid.get(uid), cell = s ? s.cell : data.sites[uid]?.cell; if (cell === undefined) return null; basis(cell, uid); return out.copy(Y).addScaledVector(X, x * M).addScaledVector(Z, z * M).normalize(); },
    yard(uid, design, copy = 0) {
      const cell = byUid.get(uid)?.cell ?? data.sites[uid]?.cell; if (cell === undefined || !view.land) return null;
      const p = plans.get(`${uid}:${cell}`) || plan(uid, cell), k = kindOf(data.designById.get(design)), own = p.works[CATNAME[k]], w = own.length ? own : p.works[5];
      const y = w[copy % Math.max(1, w.length)]; return y ? { x: y.x, z: y.z, yaw: y.yaw, kind: k } : null;
    }
  };

  const offs = [bus.on('data', e => { if (e.name === 'sites') { census(); dyn++; } if (e.name === 'events') ledger(); if (e.name === 'designs') kinds.clear(); }), bus.on('land', () => { dyn++; }),
    bus.on('quality', q => { T = TIER[q]; woods.resize(T.trees); wild.resize(T.tufts); dirty = true; riverKey = null; laying_ = null; })];
  census(); ledger(); woods.resize(T.trees); wild.resize(T.tufts);
  let hadTowns = 0, early = 0;
  /** While still high above: lay out the town nearest to the focus that has no plan yet, so that coming down does not have to. */
  function prepare() {
    const t = view.a.sites, x = grid.xyz, f = rig.focus; let best = -1, bd = .97;
    for (let r = 0; r < t.n; r++) { const c = t.rows[r * t.stride + S.cell] * 3, d = x[c] * f.x + x[c + 1] * f.y + x[c + 2] * f.z; if (d > bd) { const p = plans.get(`${t.rows[r * t.stride]}:${c / 3}`); if (!p || p.land !== era()) { bd = d; best = r; } } }
    if (best >= 0) planSoon(t.at(best, S.uid), t.at(best, S.cell), 2.5); else course.rivers(view.land);
  }

  return {
    update(vw, dt) {
      if (!view.a || !view.land || !tex.ready) { group.visible = false; return; }
      const dist = rig.dist * RADIUS_KM; group.visible = dist < Math.max(far, 26);
      if (!group.visible) { api.K = larger(dist); if (dist < 400 && (sketch || ++early % 8 === 0)) prepare(); return; }
      if (tick % 60 === 0) baked();
      U.uTime.value = view.time % 3600; U.uEyeH.value = view.height_km; U.uPxM.value = 2 * Math.tan(rig.fov * Math.PI / 360) / (view.h * view.dpr) / M;
      api.K = U.uK.value = larger(dist);
      { const l = U.uLook.value, r = rig.ground, d = dist * 1000; l.set(rig.focus.x * r - E.x, rig.focus.y * r - E.y, rig.focus.z * r - E.z, smooth(110, 60, d)); }
      const hi = U.uEyeHi.value, lo = U.uEyeLo.value; hi.set(Math.fround(E.x), Math.fround(E.y), Math.fround(E.z)); lo.set(E.x - hi.x, E.y - hi.y, E.z - hi.z);
      // few-pixel things need few triangles; a little slack so the switch does not flutter
      { const r = NEAR[ctx.opts.quality] / 1000; plainTrees = dist > (plainTrees ? r * .9 : r); } { const far = dist > (plainTowns ? 13 : 14.5); if (far !== plainTowns) { plainTowns = far; for (const k of KIND) meshes[k].geometry = far ? pools[k].far : pools[k].geo; paintMesh.geometry = far ? paintPool.far : paintPool.geo; } }
      choose(dist); peaks = 1;
      for (const s of slots) if (s.uid >= 0) {
        state(s, dist, dt);
        // how thinned out a far town may be sent; steps wide enough that the shader has long faded what is dropped
        const need = s.q < 1.12 ? 1 : s.q < 1.5 ? 1.12 : s.q < 2.1 ? 1.5 : 2.1; if (need !== s.lod) { s.lod = need; dirty = true; }
      }
      siteTex.needsUpdate = byUid.size > 0;
      if (dirty && (ctx.app.opts.shot || ctx.upload.take(400000))) fill();
      if (byUid.size !== hadTowns) { hadTowns = byUid.size; dyn++; }
      grow(dist);
      U.uShow.value = smooth(33, 20, dist); riverMesh.visible = U.uShow.value > .01;
      if (riverMesh.visible) {
        const away = riverAt.distanceTo(rig.focus) * RADIUS_KM, room = Math.max(9, cellKm * .8);
        if (laying_ && (laying_.era !== era() || laying_.at.distanceTo(rig.focus) * RADIUS_KM > room * 4)) laying_ = null;
        if (!laying_ && (riverKey !== era() || away > room)) laying_ = { era: era(), at: rig.focus.clone(), steps: rivers() };
        if (laying_) { const until = performance.now() + (riverKey === null || away > 40 ? 5 : 2.5); do if (laying_.steps.next().done) { laying_ = null; break; } while (ctx.app.opts.shot || performance.now() < until); }
      }
      smokeMesh.visible = smokeMesh.visible && smokePool.n > 0 && dist < 30; if (dist < 30 && smokePool.n) smokeMesh.visible = true;
      glowMesh.visible = shadePool.n > 0 && view.day < .98;
    },
    pick(ray) {
      const vw = ray.view, d = rig.dist * RADIUS_KM; if (d > 420 || !vw.a) return null;
      const t = vw.a.sites, x = grid.xyz, f = rig.focus, tan = Math.tan(rig.fov * Math.PI / 360); let best = null, bd = 1e9;
      for (let r = 0; r < t.n; r++) {
        const o = r * t.stride, c = t.rows[o + S.cell] * 3, s = byUid.get(t.rows[o]); if (x[c] * f.x + x[c + 1] * f.y + x[c + 2] * f.z < .75) continue;
        if (s) v.copy(s.dir); else v.set(x[c], x[c + 1], x[c + 2]);
        if (v.dot(E) < 1) continue;
        if (s) v.addScaledVector(s.X, s.plan.hearth.x * s.K * M).addScaledVector(s.Z, s.plan.hearth.z * s.K * M).normalize();
        v.multiplyScalar(s ? s.r : groundRadius(vw.land.height[c / 3])).sub(E); const z = -v.dot(rig.back); if (z <= 0) continue;
        const px = v.dot(rig.right) / (z * tan * vw.w / vw.h) * vw.w / 2 + vw.w / 2 + rig.shift.x, py = vw.h / 2 - v.dot(rig.up) / (z * tan) * vw.h / 2 + rig.shift.y;
        const big = s ? Math.min(90, s.radius * s.K * M / z / tan * vw.h / 2 * .8) : 0, q = Math.max(0, span3(px - ray.x, py - ray.y) - big);
        if (q < ray.radius && q < bd) { bd = q; best = t.rows[o]; }
      }
      return best === null || d < .12 ? null : { kind: 'site', id: best, distance: bd + 2 };                    // people and machines win when they are hit exactly
    },
    warm() { baked(); return []; },                          // so that the shaders built ahead are the ones that will be used
    ready() { return !group.visible || !dirty && !waitingPlans && !woods.job && !laying_ && (tick > 2); },
    dispose() {
      offs.forEach(f => f()); scene.remove(group); group.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); paintPool.geo.dispose(); paintPool.far.dispose(); for (const k of KIND) { pools[k].geo.dispose(); pools[k].far.dispose(); } for (const k of woods.kinds) { k.g.dispose(); k.far.dispose(); } siteTex.dispose(); if (ctx.region === api) ctx.region = null;
    }
  };
}
