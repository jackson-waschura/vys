// Towns, woods, fields and bridges, all in true metres at every height. Nothing here grows with the camera.
//
// How a town is drawn. Its plan (town.js, laid out in the land worker) says once where everything could stand. Each picture one row
// of numbers per town goes to the GPU (homes, stores, water works, crops, how warm, how wealthy, ...), and the vertex shader raises,
// ruins or hides each thing by comparing its index with those numbers. Playing, scrubbing and seasons cost one small texture.
//
// What is seen from where. Within some kilometres of the eye houses and trees stand up. Farther off the same roofs and crowns, at the
// same places, are painted into the ground cloth (paint.js), as streets, fields, yards and shadows are at every height. A picture of a
// town that is 30 pixels wide is therefore the true town, filtered; the ink mark of layers/flows.js takes over where that is too small.
//
// For other layers, ctx.region:
//   town(uid)               {uid, dir, X, Z, up, radius (m), plan, counts} or null if it is not laid out; counts[cat]: how many of each category stand
//   place(uid, x, z, out)   unit vector of the spot x (east), z (south) metres from the town's seat
//   home(uid, out)          unit vector of the seat, on screen or not
//   yard(uid, design, copy) {x, z, up, yaw, kind: 'water'|'wind'|'fire'|'crew', r} the level place kept for a machine
//   kindOf(design), stats
import * as THREE from 'three';
import { M, RELIEF, RADIUS_KM, groundRadius, faceCoords, dirs } from '../grid.js';
import { shared, snowLog } from '../shaders/globe-common.js';
import { LandSource, seats } from '../land/index.js';
import { Probe } from '../probe.js';
import { coarse } from '../machine/landed.js';
import { paintOf } from '../paint.js';
import { hash } from '../land/noise.js';
import { Cleared, homes, CAT, MAX, PAINT, KIND as ALL } from '../town.js';
import { shape, growFrom, span, fallen, hasRuin, boughs } from '../props.js';
import { bakeCards, BROAD, FIR } from '../cards.js';
import { copies } from '../machine/site.js';
import { Aside, tallOnes } from '../aside.js';
import { seasonOf } from '../shaders/season.js';
import { sortOf } from '../machine/compile.js';
import * as G from '../shaders/region.js';
import { soften } from '../shaders/fade.js';

/** Math.hypot, but quick and without leaving anything behind for the garbage collector. */
const span3 = (x, y, z = 0) => Math.sqrt(x * x + y * y + z * z);
const COLS = 12, STEP = 12, SLOTS = 96;
// by quality: towns laid out; metres from the eye where houses are but roofs in the cloth; up to where trees are solid things and not cards; up to where
// they have every twig. Which houses, trees, bridges, stones and tufts of grass there are never depends on the quality, only how they are drawn
const TIER = [
  { towns: 40, house: 3600, stand: 230, full: 100 }, { towns: 60, house: 4600, stand: 230, full: 110 },
  { towns: 80, house: 6000, stand: 230, full: 110 }, { towns: 96, house: 8000, stand: 900, full: 400 }], SPAN = 6000, TUFTS = 2200, WILD = 105 * Math.sqrt(TUFTS / 1600) ** .5, WILD_STEP = Math.sqrt(Math.PI * (WILD * 1.25) ** 2 / TUFTS);     // metres: bridges go at the same distance on every phone; how far off tufts and stones are seen, and how far apart they are
// how far a shape reaches from its middle and how tall it is (for its shadow; negative: none), seen from above: length along x, along z, what roof (see ROOF_FRAG; -1 none), and which kind it is to the probe
export const BODY = {
  hut: [3, 4.6, 7, 7, 2, 1], gable: [4.1, 5.6, 7.2, 9.6, 0, 1], hip: [4.9, 6, 9, 11, 1, 1], store: [3.9, 7.4, 7.6, 9, 1, 1], hall: [7.4, 11, 13, 19.4, 1, 1], shed: [3.8, 3.2, 8, 6.4, 1, 2], mill: [4.6, 6.6, 8.2, 9.2, 0, 2], windmill: [3, 11, 5.4, 5.4, 2, 2],
  furnace: [2.6, 9, 4.8, 4.8, 3, 2], headframe: [2.4, 9, 5, 5, 6, 2], well: [1.2, 1.9, 2.4, 2, 0, 0], stall: [1.7, 2, 3.6, 2.7, 0, 0], stack: [1.5, 1.9, 3.2, 3.2, 4, 0], pile: [1.3, 1, 2.8, 1.5, 6, 0], boat: [1.6, 0, 5.4, 1.5, -1, 0], weir: [1, -1, 1, 4, -1, 2], jetty: [4.5, 0, 9, 2.2, -1, 0], heap: [3.6, 1.9, 8, 8, 5, 0], bush: [1.1, 1.2, 2.2, 2.2, -1, 0] };
const TYPE = { ...PAINT, square: PAINT.yard };
const KIND = ALL.filter(k => BODY[k]);                                      // bridges are built one by one: `span`
const LIGHT = new Set(['stall', 'stack', 'pile', 'boat', 'bush']);          // gone with the people, never a ruin
const FLUE = { hut: [0, 4.6, 0, .8], gable: [1.75, 6.5, -2.2, .9], hip: [0, 7.2, -4.3, 1], hall: [0, 11, 0, 1], furnace: [0, 9.3, -1, 2] };
const KINDS = { house: 1, works: 2, tree: 3, field: 4, road: 5 }, CLEARED = 5, TRODDEN = 6;     // numbers of the kinds that are painted; sorts of paint beside those of the plan
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), mixf = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const seedOf = (a, b, c = 0) => hash(a | 0, b | 0, c | 0);

/** What moves a machine: 'water' | 'wind' | 'fire' | 'crew', as the workshop has it. */
export const kindOf = sortOf;
/** Where a town lies: where its plan was laid, and nowhere else. Roads, water and machines are where the land of the plan has them. */
export const seated = plan => ({ dir: new THREE.Vector3(...plan.dir), X: new THREE.Vector3(...plan.X), Z: new THREE.Vector3(...plan.Z), up: plan.up });
/** Keeps the plan of a town up to date: p {seat, land, wait, plan}, asked again when the land changed; gives the one there is. The land may change before the answer comes, and the answer is
 *  then of the new land, where the place for the town may be some metres off: nothing learnt on asking may go with it, or the whole town stands beside its roads, water and machines. */
export function asked(p, source, uid, urgency, ready) {
  if (p.land !== source.shown) { const wait = p.wait = source.town(p.seat, uid, urgency); p.land = source.shown; wait.then(r => { if (p.wait !== wait) return; p.wait = null; if (r && r !== p.plan) { ready(r, uid); p.plan = r; } else if (!r) p.plan = null; }); } else if (p.wait) source.town(p.seat, uid, urgency);
  return p.plan;
}

/** What a crossing needs built: metres along its own axes from the level of the water, heights as they are drawn. */
export function spec(c, X, Y, Z, land, ways, half) {
  const local = (x, y, z, up) => { const dx = (x - Y.x) / M, dy = (y - Y.y) / M, dz = (z - Y.z) / M; return [dx * X.x + dy * X.y + dz * X.z, (up - c.level) * RELIEF, dx * Z.x + dy * Z.y + dz * Z.z]; }, ramps = [];
  if (c.kind === 'bridge') for (const w of ways) {
    const g = w.crossings.find(q => q.id === c.id); if (!g) continue; ramps.length = 0;
    for (const go of [-1, 1]) { const r = []; let i = 0; while (i < w.n && w.s[i] < g.s) i++; if (go < 0) i--; for (; i >= 0 && i < w.n; i += go) { const off = Math.abs(w.s[i] - g.s) - g.length / 2; if (off < -.05) continue; const x = w.dir[i * 3], y = w.dir[i * 3 + 1], z = w.dir[i * 3 + 2], ground = land.height(x, y, z), p = local(x, y, z, w.up[i]); p.push((ground - c.level) * RELIEF); r.push(p); if (off > 90 || w.up[i] - ground < .06 && off > 1) break; } ramps.push(r); }
    break;
  }
  const bed = [-.5, -.25, 0, .25, .5].map(t => { const l = t * c.length * M, x = Y.x + X.x * l, y = Y.y + X.y * l, z = Y.z + X.z * l; return (land.height(x, y, z) - c.level) * RELIEF; });
  // under a landing, from the bank outwards: the highest ground over its whole width
  const wide = half + .35, under = (c.kind === 'bridge' ? [] : c.sea ? [-1] : [-1, 1]).map(e => { const a = c.sea ? -(c.back || 4) - 1 : e * (c.length / 2 + 6), b = c.sea ? 11 : e * (c.length / 2 - 6), n = Math.max(3, Math.round(Math.abs(b - a) / 1.2)), out = []; for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n; let top = -9; for (const k of [-1, -.5, 0, .5, 1]) { const p = [Y.x, Y.y, Y.z].map((v, q) => v + (X.getComponent(q) * x + Z.getComponent(q) * wide * k) * M); top = Math.max(top, (land.height(...p) - c.level) * RELIEF); } out.push([x, top]); } return out; });
  return { kind: c.kind, sea: !!c.sea, under, length: c.length, half: wide, road: half, deck: (c.deck - c.level) * RELIEF, bed, ramps, stone: c.half > 5 || (c.use ?? 0) > .6 };
}

/** Every place within `reach` metres of c where a tuft of grass or a stone may grow: visit(direction, I, J, face), direction shared. The grid belongs to the face of the cube on which the
 *  place itself lies, never to that under the middle of the picture, or everything would be somewhere else as soon as one crosses the edge of a face. step: metres between them. */
export function* wildPlaces(c, reach, step) {
  const cells = Math.round(RADIUS_KM * 1000 * Math.PI / 2 / step), faces = new Map(), p = new Float64Array(3), l = Math.hypot(c.x, c.y) || 1, ex = l > 1e-9 && Math.abs(c.z) < .999 ? [-c.y / l, c.x / l, 0] : [1, 0, 0], k = ex[0] * c.x + ex[1] * c.y + ex[2] * c.z; for (let q = 0; q < 3; q++) ex[q] -= k * [c.x, c.y, c.z][q]; const ey = [c.y * ex[2] - c.z * ex[1], c.z * ex[0] - c.x * ex[2], c.x * ex[1] - c.y * ex[0]];
  for (let r = 0; r <= 4; r++) for (let q = 0; q < (r ? 32 : 1); q++) { const a = q / 16 * Math.PI, u = Math.cos(a) * reach * r / 4 * M, w = Math.sin(a) * reach * r / 4 * M, { f, a: x, b: y } = faceCoords(c.x + ex[0] * u + ey[0] * w, c.y + ex[1] * u + ey[1] * w, c.z + ex[2] * u + ey[2] * w), i = (x + 1) / 2 * cells, j = (y + 1) / 2 * cells, b = faces.get(f); if (!b) faces.set(f, [i, i, j, j]); else { b[0] = Math.min(b[0], i); b[1] = Math.max(b[1], i); b[2] = Math.min(b[2], j); b[3] = Math.max(b[3], j); } }
  for (const [f, [i0, i1, j0, j1]] of faces) for (let J = Math.max(0, Math.floor(j0) - 2), J1 = Math.min(cells - 1, Math.floor(j1) + 2); J <= J1; J++) for (let I = Math.max(0, Math.floor(i0) - 2), I1 = Math.min(cells - 1, Math.floor(i1) + 2); I <= I1; I++) {
    dirs(f, (I + seedOf(I, J, f + 1)) / cells * 2 - 1, (J + seedOf(I, J, f + 11)) / cells * 2 - 1, p); if (span3(p[0] - c.x, p[1] - c.y, p[2] - c.z) < reach * M) yield [p, I, J, f];
  }
}

export function create(ctx) {
  const { scene, renderer, data, grid, tex, view, rig, bus } = ctx, sh = shared(ctx), source = ctx.land ||= new LandSource(grid), paint = paintOf(ctx), probe = ctx.probe ||= new Probe();
  const cellKm = grid.cell_km, S = data.S, E = rig.eye, group = new THREE.Group(), cloth = new THREE.Scene(); group.name = 'region'; scene.add(group);
  const lohi = n => { const f = data.manifest.fields.find(x => x.name === n) || { lo: 0, hi: 1 }; return new THREE.Vector2(f.lo, f.hi); };
  let T = TIER[ctx.opts.quality], places = seats(data.sites), tick = 0;
  const aside = new Aside(), shot = () => ctx.app.opts.shot;
  const rows = new Float32Array(SLOTS * COLS * 4), siteTex = new THREE.DataTexture(rows, COLS, SLOTS, THREE.RGBAFormat, THREE.FloatType);
  siteTex.minFilter = siteTex.magFilter = THREE.NearestFilter; siteTex.needsUpdate = true;
  const U = {
    ...tex.uniforms, ...sh.uniforms, ...seasonOf(ctx), ...paint.brush, ...aside.uniforms, uRight: { value: rig.right }, uUp: { value: rig.up }, uSite: { value: siteTex }, uEye: { value: rig.eye }, uTime: { value: 0 }, uNow: { value: 0 }, uEyeH: { value: 900 }, uPxM: { value: 1 }, uTemp: { value: lohi('temp') },
    uLook: { value: new THREE.Vector4(0, 0, 0, 0) }, uStand: { value: T.house }, uThin: { value: new THREE.Vector4() }, uLamp: { value: new THREE.Vector3(0, 0, 1) }, uDay: { value: 1 }, uAlone: { value: 0 }
  };
  const stats = { towns: 0, items: 0, trees: 0, standing: 0, squares: 0, rebuilds: 0, treeMs: 0, stepMs: 0, steps: 0, slow: {}, get paintMs() { return paint.ms; } };
  const make = (geo, vertexShader, fragmentShader, order, extra = {}, own = {}, into = group) => {
    const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({ uniforms: { ...U, ...own }, vertexShader, fragmentShader, ...extra }));
    if (fragmentShader === G.TREE_FRAG) soften(renderer, m.material); m.frustumCulled = false; m.renderOrder = order; m.visible = false; into.add(m); return m;
  };
  const soft = { transparent: true, depthWrite: false }, dye = { transparent: true, depthWrite: false, depthTest: false, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor };

  // ---- buffers: one per shape, plus what is painted, lamps and smoke ----------------------------------------------------
  const attrs = (geo, buf, stride) => { ['aA', 'aB', 'aC', 'aV'].slice(0, stride / 4).forEach((n, i) => geo.setAttribute(n, new THREE.InterleavedBufferAttribute(buf, 4, i * 4))); geo._maxInstanceCount = undefined; };
  class Pool {
    constructor(geos, stride = STEP, cap = 256) { this.geos = geos; this.stride = stride; this.n = 0; this.alloc(cap); }
    alloc(cap) {
      const old = this.a; this.a = new Float32Array(cap * this.stride); if (old) { this.a.set(old.subarray(0, this.n * this.stride)); for (const g of this.geos) g.dispose(); }
      this.buf = new THREE.InstancedInterleavedBuffer(this.a, this.stride).setUsage(THREE.DynamicDrawUsage); for (const g of this.geos) attrs(g, this.buf, this.stride);
    }
    put(src, slot, room, cat, at = 3) {
      const st = this.stride, need = (this.n + src.length) * st; if (need > this.a.length) this.alloc(Math.ceil(need / st * 1.6)); let n = this.n;
      if (src.a) { const { a, stride: w } = src; for (let p = 0; p < a.length; p += w) { if (a[p + cat + 1] >= room[a[p + cat] | 0]) continue; const o = n++ * st; for (let j = 0; j < st; j++) this.a[o + j] = a[p + j]; this.a[o + at] = slot; } this.n = n; return; }
      for (const r of src) { if (r[cat + 1] >= room[r[cat] | 0]) continue; const o = n++ * st; for (let j = 0; j < st; j++) this.a[o + j] = r[j]; this.a[o + at] = slot; } this.n = n;
    }
    done(...meshes) { for (const g of this.geos) g.instanceCount = this.n; for (const m of meshes) m.visible = this.n > 0; if (this.n) { this.buf.clearUpdateRanges(); this.buf.addUpdateRange(0, this.n * this.stride); this.buf.needsUpdate = true; } }
  }
  const plane = () => { const p = new THREE.PlaneGeometry(1, 1), g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', p.attributes.position); g.setIndex(p.index); g.instanceCount = 0; return g; };
  const solid = soften(renderer, new THREE.ShaderMaterial({ defines: { FADES: 1 }, uniforms: U, vertexShader: G.BUILD_VERT, fragmentShader: G.BUILD_FRAG }));
  // what has fallen is drawn with shapes of its own, a mesh a kind, and only those of the rows that may be ruins now
  const broken = soften(renderer, new THREE.ShaderMaterial({ defines: { FADES: 1, RUIN: 1 }, uniforms: U, vertexShader: G.BUILD_VERT, fragmentShader: G.BUILD_FRAG })), ruins = KIND.filter(hasRuin).map(k => { const pool = new Pool([fallen(k)], STEP, 16), m = new THREE.Mesh(pool.geos[0], broken); m.frustumCulled = false; m.renderOrder = 3; m.visible = false; group.add(m); return { k, pool, m }; });
  const pools = {}, meshes = {};
  for (const k of KIND) { const g = shape(k); pools[k] = new Pool([g, shape(k, true)]); const m = meshes[k] = new THREE.Mesh(g, solid); m.frustumCulled = false; m.renderOrder = 3; m.visible = false; group.add(m); }
  const paintPool = new Pool([plane()], STEP, 1024), streetPool = new Pool([plane()], 16, 512), flatPool = new Pool([plane()], STEP, 1024), glowPool = new Pool([plane()], STEP, 512);
  const paintMesh = make(paintPool.geos[0], G.PAINT_VERT, G.PAINT_FRAG, 1, dye, {}, cloth), streetMesh = make(streetPool.geos[0], G.STREET_VERT, G.STREET_FRAG, 2, dye, {}, cloth);
  const shadeMesh = make(flatPool.geos[0], G.SHADE_VERT, G.SHADE_FRAG, 4, dye, {}, cloth), roofMesh = make(flatPool.geos[0], G.ROOF_VERT, G.ROOF_FRAG, 5, dye, {}, cloth);
  const glowMesh = make(glowPool.geos[0], G.GLOW_VERT, G.GLOW_FRAG, 5, { ...soft, side: THREE.DoubleSide, blending: THREE.AdditiveBlending });
  /** A strip of n pieces: x from -1 to 1, y as `along` says from one end to the other. */
  const strip = (n, along) => { const g = new THREE.InstancedBufferGeometry(), p = [], ix = []; for (let i = 0; i <= n; i++) { const y = along(i / n); p.push(-1, y, 0, 1, y, 0); if (i) ix.push(i * 2 - 2, i * 2 - 1, i * 2 + 1, i * 2 - 2, i * 2 + 1, i * 2); } g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.setIndex(ix); g.instanceCount = 0; return g; };
  const plume = strip(18, t => t * t * .35 + t * .65), smokePool = new Pool([plume], 16), smokeMesh = make(plume, G.SMOKE_VERT, G.SMOKE_FRAG, 6, { ...soft, side: THREE.DoubleSide });
  const fall = strip(30, t => t < .3 ? -13 + 12 * t / .3 : t < .8 ? -1 + (t - .3) / .5 * 3.4 : 2.4 + (t - .8) / .2 * 8.6), fallPool = new Pool([fall], STEP, 8), fallMesh = make(fall, G.FALL_VERT, G.FALL_FRAG, 2, { ...soft, side: THREE.DoubleSide });
  paint.scene = cloth; for (const k in KINDS) paint.kinds.add(k);

  // ---- every site there ever was -----------------------------------------------------------------------------------------
  let past = [];                       // sites with an end, for ruins: {uid, cell, end (frame)}
  function census() {
    past = []; places = seats(data.sites);
    for (const k in data.sites) { const s = data.sites[k]; if (s.ended_step !== null && s.ended_step !== undefined) past.push({ uid: +k, cell: s.cell, end: (s.ended_step - data.step0) / data.stepsPerFrame, pop: 0 }); }
    for (const [uid, p] of plans) if (p.seat !== places.get(uid)) { plans.delete(uid); const s = byUid.get(uid); if (s) release(s); }
  }
  const kinds = new Map(), kind = id => { let k = kinds.get(id); if (k === undefined) { const d = data.designById.get(id); k = kindOf(d); if (d) kinds.set(id, k); } return k; };
  const smelts = id => { const e = data.designById.get(id)?.effect; if (!e) return 0; for (const r of e) if (r[4] > .1 || r[0] > .1 && r[4] > 0) return 1; return 0; };
  // what struck a town: raids, fires and quakes leave holes that are mended over a couple of years
  const HARM = { 13: .30, 14: .5, 15: .22, 18: .4, 23: .35, 24: .55, 30: .8, 31: .35 }, BURN = { 14: .5, 18: .8, 23: .7, 24: .9, 30: .8 };
  let harm = [];
  const ledger = () => { const num = e => typeof e.kind === 'number' ? e.kind : data.manifest.names.events.indexOf(e.kind); harm = data.events.filter(e => HARM[num(e)] && e.cell >= 0).map(e => ({ kind: num(e), cell: e.cell, uid: e.site_uid, t: (e.step - data.step0) / data.stepsPerFrame, mag: e.mag || .3 })); };

  // ---- plans ---------------------------------------------------------------------------------------------------------------
  // A plan takes a megabyte. Those not on screen are kept for coming back, a few of them: one more is made again in the worker within a second
  let laid = 0; const SPARE = ctx.app.phone ? 16 : 120, plans = new Map();             // uid -> {seat, land: the number of the land it was asked for in (`source.shown`; whoever keeps a land itself keeps 32 MB of it alive), wait: promise, plan: the finished one, kept until a newer is there}
  /** The plan of a town, or null while it is on its way. Asks again when the land changed; until the answer comes the old one stands. */
  function plan(uid, urgency) {
    let p = plans.get(uid); if (!p) plans.set(uid, p = { seat: places.get(uid), land: null, wait: null, plan: null });
    p.used = tick; if (p.seat === undefined || !source.now) return null;
    return asked(p, source, uid, urgency, ready);
  }
  /** What stands where in a town. Only made for one so near that its trees or grass are asked for: it is as large as all the rest of the plan. */
  const clearedOf = p => p.cleared ||= new Cleared(p);
  /** From a plan to rows for the buffers. The fourth place of each is left for the town's slot. */
  function ready(p, uid) {
    p.no = ++laid; p.at = seated(p);
    p.by = new Map(); p.flat = []; p.glow = []; p.smoke = []; let i = 0;
    for (const [k, x, z, yaw, size, height, cat, index, seed, up] of p.items) {
      const b = BODY[k], c = cat + (LIGHT.has(k) ? .25 : hasRuin(k) ? 0 : .05), high = up - p.up, row = [x, z, yaw, 0, size, height, c, index, seed, high, b[0], b[1]]; i++; let list = p.by.get(k); if (!list) p.by.set(k, list = []); list.push(row);
      const r = Math.max(size, .4), dx = k === 'mill' ? -3 * r : 0; if (b[1] > 0) p.flat.push([x + Math.cos(yaw) * dx, z - Math.sin(yaw) * dx, yaw, 0, b[2] * r, b[3] * r, c, index, seed, b[1] * height, b[4] < 0 ? -1 : b[4] + (b[5] ? 0 : .3), b[0] * r]); if (b[1] > 2.5 && b[5]) p.glow.push(row);
      const f = FLUE[k]; if (f && (k !== 'hut' && k !== 'gable' && k !== 'hip' || seedOf(uid, i, 9) < .42)) p.smoke.push([...row, ...f]);
    }
    for (const [k, x, z, yaw, size, height, cat, index, seed, up] of p.idle || []) { const b = BODY[k], c = cat + .5; let list = p.by.get(k); if (!list) p.by.set(k, list = []); list.push([x, z, yaw, 0, size, height, c, index, seed, up - p.up, b[0], b[1]]); p.flat.push([x, z, yaw, 0, b[2] * size, b[3] * size, c, index, seed, b[1] * height, b[4] + .3, b[0] * size]); }          // in a yard while no machine is
    p.tall = tallOnes(p.items.filter(i => !LIGHT.has(i[0])), p.up, k => BODY[k]?.[1] || 0);
    p.ground = [[0, 0, seedOf(uid, 5) * 6, 0, 1, 1, 0, 0, seedOf(uid, 6), 1e9, CLEARED, 0]];
    for (const [k, x, z, , size, , cat, index, seed] of p.items) { const b = BODY[k]; if (LIGHT.has(k) || b[1] <= 0 || k === 'jetty') continue; const wide = 2 * (7 + b[0] * Math.max(size, .4) * 2.1); p.ground.push([x, z, seed * 6.3, 0, wide, wide, cat, index, seed, 1e9, TRODDEN, 0]); }
    const type = t => typeof t === 'number' ? t : TYPE[t] ?? PAINT.yard;
    for (const [t, x, z, yaw, len, wid, cat, index, seed, , until = 1e9] of [...p.paint].sort((a, b) => order(type(a[0])) - order(type(b[0])))) if (type(t) !== PAINT.street) p.ground.push([x, z, yaw, 0, len, wid, cat, index, seed, until, type(t), type(t) === PAINT.field ? KINDS.field : 0]);
    // streets: a ribbon each. The mitre at a point is as long as it takes for both pieces to keep their width
    const ways = []; let many = 0;
    for (const st of p.streets || []) {
      const q = st.pts.filter((a, i) => !i || span3(a[0] - st.pts[i - 1][0], a[1] - st.pts[i - 1][1]) > .3), n = q.length, seed = seedOf(uid, many, 3); if (n < 2) continue; let s = 0; const side = [];
      for (let i = 0; i < n; i++) { const a = q[Math.max(0, i - 1)], b = q[i], c = q[Math.min(n - 1, i + 1)]; let ux = b[0] - a[0], uz = b[1] - a[1], vx = c[0] - b[0], vz = c[1] - b[1]; const l = span3(ux, uz), m = span3(vx, vz); if (l) { ux /= l; uz /= l; } if (m) { vx /= m; vz /= m; } let nx = -(uz + vz), nz = ux + vx; const k = span3(nx, nz) || 1; nx /= k; nz /= k; const w = l && m ? Math.min(1.8, 1 / Math.max(.3, nx * -vz + nz * vx)) : 1; side.push(nx * w, nz * w); }
      for (let i = 1; i < n; i++) { const a = q[i - 1], b = q[i], l = span3(b[0] - a[0], b[1] - a[1]); many++; ways.push(a[0], a[1], b[0], b[1], side[i * 2 - 2], side[i * 2 - 1], side[i * 2], side[i * 2 + 1], 0, st.width, st.cat ?? CAT.home, Math.max(0, b[3] ?? 0), s, s += l, Math.min(seed, .999) + Math.min(b[4] ?? 1e3, 1e3), (i === 1 ? 1 : 0) + (i === n - 1 ? 2 : 4 * (1 + Math.max(0, Math.floor(q[i + 1][3] ?? 0))))); }
    }
    p.ways = { a: Float64Array.from(ways), stride: 16, length: many }; p.reach = p.wide || 700;
  }
  const order = t => t === PAINT.field ? 0 : t === PAINT.pit ? 1 : 2;

  // ---- which towns are on screen --------------------------------------------------------------------------------------------
  const slots = Array.from({ length: SLOTS }, (_, i) => ({ slot: i, uid: -1, cell: -1, plan: null, seen: 0, near: 0, dir: new THREE.Vector3(), X: new THREE.Vector3(), Z: new THREE.Vector3(), up: 0, radius: 0, fade: 0, past: [], recalled: -2, ended: null, wind: [0, 0], counts: new Float32Array(8), held: new Float32Array(8), room: new Float32Array(8), least: new Float32Array(8), hurt: 0 }));
  const byUid = new Map(), cand = []; let candN = 0, dirty = false, waiting = false; const REACH = 190;
  const offer = (uid, cell, near, weight, ended) => { const c = cand[candN] ||= {}; c.uid = uid; c.cell = cell; c.near = near; c.rank = near - weight; c.ended = ended; candN++; };
  /** Does anybody live in this cell now? */
  function settled(cell) { const t = view.a.sites; for (let r = 0; r < t.n; r++) if (t.rows[r * t.stride + S.cell] === cell) return true; return false; }
  /** Where a town really stands: up to 8 km from the middle of its cell. How near it is must be measured to there, or whole towns lose their houses. */
  const homesAt = new Map(), standsAt = (uid, cell) => { let h = homesAt.get(uid); if (!h || h.land !== source.shown) { const at = source.now?.seat(places.get(uid))?.dir, o = cell * 3; homesAt.set(uid, h = { land: source.shown, x: at ? at[0] : grid.xyz[o], y: at ? at[1] : grid.xyz[o + 1], z: at ? at[2] : grid.xyz[o + 2] }); } return h; };
  function choose(dist) {
    candN = 0;
    const reachKm = Math.min(Math.sqrt(2 * RADIUS_KM * (view.height_km + 1.5)) + 6, dist * 1.6 + 12), reach = Math.cos(Math.min(1.2, reachKm / RADIUS_KM)), f = rig.focus;
    if (dist < REACH) {
      for (const fr of view.b === view.a ? [view.a] : [view.a, view.b]) {
        const t = fr.sites;
        for (let r = 0; r < t.n; r++) {
          const o = r * t.stride, h = standsAt(t.rows[o], t.rows[o + S.cell]), dot = f.x * h.x + f.y * h.y + f.z * h.z;
          if (dot < reach || fr !== view.a && view.a.sites.find(t.rows[o]) >= 0) continue;
          offer(t.rows[o], t.rows[o + S.cell], Math.acos(Math.min(1, dot)) * RADIUS_KM, Math.log(1 + t.rows[o + S.pop]) * .06 * dist, null);
        }
      }
      for (const p of past) {
        if (view.t < p.end - 1 || view.t > p.end + 260 || view.a.sites.find(p.uid) >= 0) continue;
        const h = standsAt(p.uid, p.cell), dot = f.x * h.x + f.y * h.y + f.z * h.z;
        if (dot >= reach && !settled(p.cell)) offer(p.uid, p.cell, Math.acos(Math.min(1, dot)) * RADIUS_KM, 0, p);
      }
    }
    // the nearest ones win when there are more than we may draw
    const max = Math.min(T.towns, SLOTS); if (candN > max) { cand.length = candN; cand.sort((a, b) => a.rank - b.rank); }
    const n = Math.min(candN, max); waiting = false;
    for (let i = 0; i < n; i++) {
      const c = cand[i]; let s = byUid.get(c.uid); const p = plan(c.uid, 5 + Math.max(0, c.near) * .5), w = plans.get(c.uid); if (w.wait || !source.now) waiting = true;
      if (!p) { if (s) release(s); continue; }
      if (!s) { for (const x of slots) if (x.uid < 0) { s = x; break; } if (!s) continue; s.uid = c.uid; s.fade = shot() ? 1 : 0; s.landed = shot(); s.recalled = -2; byUid.set(c.uid, s); s.plan = null; }
      if (s.plan !== p) {
        s.plan = p; s.cell = c.cell; s.dir.copy(p.at.dir); s.X.copy(p.at.X); s.Z.copy(p.at.Z); s.up = p.at.up; dirty = true;
        const lat = Math.abs(s.dir.z), a = (lat < .5 ? Math.PI : 0) + (seedOf(c.uid, 3) - .5) * 1.4; s.wind[0] = Math.cos(a); s.wind[1] = Math.sin(a);
      }
      s.seen = tick; s.near = c.near; s.ended = c.ended;
    }
    for (const s of slots) if (s.uid >= 0 && s.seen !== tick) release(s);
    if (plans.size > SPARE && tick % 60 === 0) spare(SPARE, 300); if (plans.size > SPARE * 2) spare(SPARE * 2, 0);
    stats.towns = byUid.size;
  }
  const seen3 = { x: 0, y: 0, z: 0 }, seen_ = s => { const o = s.slot * COLS * 4; seen3.x = rows[o]; seen3.y = rows[o + 1]; seen3.z = rows[o + 2]; return seen3; };           // a town's seat from the eye
  /** Plans that nobody has asked for during so many pictures go, the oldest first, until so many are left: each is a megabyte. From near a town that has just left the picture keeps its own for a while, but running through time brings ever new ones. */
  function spare(most, since) { const old = [...plans].filter(([, p]) => tick - p.used > since).sort((a, b) => a[1].used - b[1].used); for (const [k] of old) { if (plans.size <= most) break; plans.delete(k); } }
  function release(s) { byUid.delete(s.uid); s.uid = -1; s.plan = null; rows[s.slot * COLS * 4 + 3] = 0; dirty = true; }

  /** How many lived here at the frames that are kept of all times (the first of each chunk: the same ones whatever was looked at before). */
  function recall(s) {
    s.past.length = 0; for (const [k, fr] of data.keys) { if (k % 1) continue; const r = fr.sites.find(s.uid); if (r >= 0) s.past.push(fr.i, fr.sites.at(r, S.pop)); }
    if (s.ended && !s.ended.pop) {
      const last = Math.max(0, Math.ceil(s.ended.end) - 1), fr = data.frame(last), r = fr ? fr.sites.find(s.uid) : -1;            // asks for the last frame it lived in
      if (r >= 0) s.ended.pop = fr.sites.at(r, S.pop); else if (fr) s.ended.pop = 60;
    }
    s.recalled = s.ended && !s.ended.pop ? -1 : data.keys.size;
  }
  /** The most people this place held within living memory, so that a shrunken town keeps its empty houses. */
  function peakOf(s) { let p = s.ended?.pop || 1; for (let i = 0; i < s.past.length; i += 2) if (s.past[i] <= view.t) p = Math.max(p, s.past[i + 1] * Math.exp((s.past[i] - view.t) / 90)); return p; }

  // ---- the row of numbers ------------------------------------------------------------------------------------------------------
  const works = new Float32Array(4), WORK = { water: 0, wind: 1, fire: 2, crew: 3 }, rgb = [0, 0, 0];
  const lut = n => data.lut[n], cellv = (n, c) => { const l = lut(n), a = view.a.field(n), b = view.b.field(n); return mixf(l[a[c]], l[b[c]], view.mix); };
  const snowy = snowLog(data);
  const byte = (n, c) => { const a = view.a.field(n), b = view.b.field(n); return mixf(a[c], b[c], view.mix) / 255; };
  let recalls = 0;                                       // how many towns may look through the past in this picture
  const was_ = new Float32Array(SLOTS * COLS * 4);     // the rows as they were when the cloth was last told that something changed
  function state(s, dt) {
    const a = view.a.sites, b = view.b.sites, ra = a.find(s.uid), rb = b.find(s.uid), m = view.mix, o = s.slot * COLS * 4, c = s.cell;
    const get = col => mixf(ra >= 0 ? a.at(ra, col) : 0, rb >= 0 ? b.at(rb, col) : 0, m), one = col => ra >= 0 && rb >= 0 ? mixf(a.at(ra, col), b.at(rb, col), m) : ra >= 0 ? a.at(ra, col) : rb >= 0 ? b.at(rb, col) : 0;
    const pop = get(S.pop), fed = one(S.fed), warm = one(S.warm), power = one(S.power), wealth = smooth(.02, .45, power / Math.max(60, pop));
    if ((s.recalled === -1 ? shot() || (tick + s.slot) % 30 === 0 : s.recalled !== data.keys.size) && (recalls-- > 0 || shot())) recall(s); if (s.recalled === -1) waiting = true; if (s.recalled === -2) { rows[o + 3] = s.radius = 0; return; } const peak = peakOf(s);
    works.fill(0); let ore = 0;
    for (let i = 0; i < 6; i++) for (let f = 0; f < 2; f++) {
      const t = f ? b : a, r = f ? rb : ra; if (r < 0) continue;
      const d = t.at(r, S['d' + i]); if (d < 0) continue;
      const share = f ? m : 1 - m, many = t.at(r, S['n' + i]), n = many * share, k = kind(d); works[WORK[k]] += copies(many) * share;                  // as many yards as there are machines to be seen: layers/machines.js, `wanted`
      if (k === 'fire') ore += n * smelts(d);
    }
    // whole houses, stores and strips at each recorded moment: only between two moments is one half built, or a town would keep a dwarf of a house for years
    const popA = ra >= 0 ? a.at(ra, S.pop) : 0, popB = rb >= 0 ? b.at(rb, S.pop) : 0, whole = p => p > 0 ? Math.max(1, Math.round(homes(p))) : 0;
    const P = s.plan, now = mixf(whole(popA), whole(popB), m), was = Math.max(now, whole(peak)), live = now > 0 ? now : 0, base = live > 0 ? live : was, share = live > 0 ? was / live : 1, gone = live > 0 ? 0 : 1;
    // counts are kept at their peak when all have gone. For an empty place they are 0 but the shader needs a peak: hold a hair of homes and a huge share
    const cnt = gone ? 1e-3 : 1, shr = gone ? was / 1e-3 : share, farmA = view.a.field('farm')[c] / 255, farmB = view.b.field('farm')[c] / 255, fedA = ra >= 0 ? a.at(ra, S.fed) : fed, fedB = rb >= 0 ? b.at(rb, S.fed) : fed;
    const barns = (h, f) => Math.round((h || was) / 12 * (.5 + .5 * f)), strips = (p, k, f) => Math.round(p * .30 * (.35 + 1.1 * k) * (.6 + .4 * f));
    const temp = cellv('temp', c), trend = lut('temp')[view.b.field('temp')[c]] - lut('temp')[view.a.field('temp')[c]];
    let hurt = 0, burnt = 0;
    for (let i = 0; i < harm.length; i++) {
      const e = harm[i], age = view.t - e.t; if (age < -.01 || age > 40) continue;
      if (e.uid !== s.uid) { const x = grid.xyz, d = (x[e.cell * 3] * s.dir.x + x[e.cell * 3 + 1] * s.dir.y + x[e.cell * 3 + 2] * s.dir.z); if (d < Math.cos(cellKm * 1.6 / RADIUS_KM) || e.uid >= 0) continue; }
      hurt = Math.max(hurt, HARM[e.kind] * (.4 + .6 * e.mag) * Math.exp(-age / 7)); burnt = Math.max(burnt, (BURN[e.kind] || 0) * Math.exp(-age / 9));
    }
    const meals = Math.max(Math.exp(-((view.hour - 7.2) ** 2) / 1.6), Math.exp(-((view.hour - 18.4) ** 2) / 3));                 // hearths are fed in the morning and for the evening meal
    if (!s.landed) s.landed = !coarse(ctx.globe, s.dir.toArray());          // a town and its river come together: beside a coarse stand-in of the river its mills would stand on dry land
    s.fade = s.landed ? Math.min(1, s.fade + dt * 1.6) : 0; s.radius = P.far ? P.far[Math.min(MAX.home, Math.round(gone ? was * .6 : now))] : 60 + 12 * Math.sqrt(now); s.pop = pop; sh.folkColor(one(S.folk), rgb);
    const R = groundRadius(s.up), w = (i, x, y, z, ww) => { const k = o + i * 4; rows[k] = x; rows[k + 1] = y; rows[k + 2] = z; rows[k + 3] = ww; }, hx = Math.fround(s.dir.x), hy = Math.fround(s.dir.y), hz = Math.fround(s.dir.z), ruinWorks = gone ? .35 : 1, room = k => P.works[k]?.length ?? 0;
    w(0, s.dir.x * R - E.x, s.dir.y * R - E.y, s.dir.z * R - E.z, s.fade); w(1, s.X.x, s.X.y, s.X.z, s.up); w(2, s.dir.x, s.dir.y, s.dir.z, smooth(0, 8, base) * (s.ended ? 1 - .7 * clamp((view.t - s.ended.end) / 240, 0, 1) : 1));
    w(3, base * cnt, Math.min(MAX.store, mixf(barns(whole(popA), fedA), barns(whole(popB), fedB), m)) * cnt, Math.min(room(2), works[0]) * ruinWorks, Math.min(room(3), works[1]) * ruinWorks);
    w(4, Math.min(room(4), works[2]), Math.min(room(5), works[3]), Math.min(MAX.field, mixf(strips(popA, farmA, fedA), strips(popB, farmB, fedB), m) + (P.eaten?.[Math.round(now)] || 0)), P.pit ? Math.min(3, .75 * Math.pow(ore, .45)) : 0);
    w(5, rgb[0], rgb[1], rgb[2], warm * (.55 + .45 * fed) * (gone ? 0 : 1));
    w(6, shr, s.ended ? clamp((view.t - s.ended.end) / 240, 0, 1) : 0, wealth, (.34 + .66 * smooth(17, 0, temp)) * (.62 + .38 * meals) * warm * (gone ? 0 : 1));
    w(7, temp, trend, snowy(byte('snow', c)), s.radius); w(8, fed, byte('moist', c), hurt, burnt); w(9, s.wind[0], s.wind[1], byte('ash', c) + byte('dirt', c) * .4, 0); w(10, hx, hy, hz, 0); w(11, s.dir.x - hx, s.dir.y - hy, s.dir.z - hz, 0);
    for (let i = 0; i < 8; i++) { s.counts[i] = rows[o + 12 + i]; s.held[i] = s.counts[i] * Math.max(1, shr); if (rows[o + 12 + i] * shr > s.room[i]) dirty = true; if (shr > 1.001 && Math.floor(rows[o + 12 + i]) < s.least[i]) { dirty = true; s.least[i] = Math.floor(rows[o + 12 + i]); } } if (hurt > s.hurt + .03) dirty = true;        // more of something than was sent to the GPU: send again, with room to spare
    // the cloth is painted again when something on it would look different
    let off = Math.abs(rows[o + 3] - was_[o + 3]) * 3; for (let i = 12; i < 40; i++) if (i !== 27) off = Math.max(off, Math.abs(rows[o + i] - was_[o + i]) / (i === 24 || i === 28 || i === 31 ? 4 : i < 20 ? 1 : .3)); if (off > .04) { was_.set(rows.subarray(o, o + COLS * 4), o); paint.touch(); }
  }

  const standsUp = s => s.near < T.house / 1000 * 1.3 + 3;
  /** May this row be a ruin, now or soon? As `standing` in the shader has it, with a little to spare. */
  const mayFall = (s, e) => { const o = s.slot * COLS * 4, x = e[8] * 17.3; return x - Math.floor(x) < rows[o + 34] + .05 && rows[o + 34] > 0 || rows[o + 24] > 1.001 && e[7] >= rows[o + 12 + (e[6] | 0)] - 2; };
  // ---- filling the buffers ----------------------------------------------------------------------------------------------------------
  function fill() {
    dirty = false; stats.rebuilds++; const all = [paintPool, streetPool, flatPool, glowPool, smokePool, fallPool, ...ruins.map(r => r.pool)]; for (const k of KIND) pools[k].n = 0; for (const p of all) p.n = 0; stats.items = 0;
    for (const s of slots) if (s.uid >= 0 && s.plan) {
      for (let i = 0, o = s.slot * COLS * 4; i < 8; i++) s.room[i] = rows[o + 12 + i] * Math.max(1, rows[o + 24]) * 1.3 + 5; for (let i = 0; i < 8; i++) s.least[i] = Math.floor(rows[s.slot * COLS * 4 + 12 + i]); const P = s.plan, r = s.room; s.hurt = rows[s.slot * COLS * 4 + 34];          // also of a town too far off to stand: or a burnt one there would have all of this filled again in every picture
      if (standsUp(s)) {
        for (const [k, src] of P.by) pools[k].put(src, s.slot, r, 6);
        for (const q of ruins) { const src = P.by.get(q.k); if (src) q.pool.put(src.filter(e => e[6] % 1 < .1 && mayFall(s, e)), s.slot, r, 6); }
         smokePool.put(P.smoke, s.slot, r, 6); if (P.by.has('weir')) fallPool.put(P.by.get('weir'), s.slot, r, 6); }
      paintPool.put(P.ground, s.slot, r, 6); streetPool.put(P.ways, s.slot, r, 10, 8); flatPool.put(P.flat, s.slot, r, 6); glowPool.put(P.glow, s.slot, r, 6); s.standing = standsUp(s);
    }
    for (const q of ruins) q.pool.done(q.m);
    for (const k of KIND) { pools[k].done(meshes[k]); stats.items += pools[k].n; } paintPool.done(paintMesh); streetPool.done(streetMesh); flatPool.done(shadeMesh, roofMesh); glowPool.done(glowMesh); smokePool.done(smokeMesh); fallPool.done(fallMesh); paint.touch();
  }

  // ---- woods -------------------------------------------------------------------------------------------------------------------------------
  // Every place where a tree can stand comes from the land module, in squares some 900 m wide; beside each stand two younger ones, or a
  // closed wood would be a park. What may grow of it now, clear of roads and towns, is worked out once for each square and stays with the
  // graphics chip: as crowns and shadows in the ground cloth, all of them, up to where a crown is smaller than two pixels and the ground's own colour of
  // woods takes over. Only what is near enough to stand up is gathered anew as the camera moves. No number that decides which trees
  // are there depends on the quality: that only says how far they stand up.
  const SQ = 512, squares = new Map(), v = new THREE.Vector3(), O = new Float64Array(3), up2 = [0, 0, 0], ROW = 8, KEEP = G.EDGE;
  const wood = { sets: [0, 1].map(() => ({ at: new THREE.Vector3(), n: null, rows: 0 })), live: 0, job: null, eye: new THREE.Vector3(9, 9, 9), back: new THREE.Vector3(), key: '', list: [], missing: 0, stale: 0, dist: 0 };
  const fresh = n => new THREE.InstancedInterleavedBuffer(new Float32Array(n * ROW), ROW).setUsage(THREE.DynamicDrawUsage), bindTrees = (g, buf, from = 0) => { g.setAttribute('aT', new THREE.InterleavedBufferAttribute(buf, 4, from * ROW)); g.setAttribute('aU', new THREE.InterleavedBufferAttribute(buf, 4, from * ROW + 4)); g._maxInstanceCount = undefined; };
  // painted: one mesh a square and kind of paint, one material for all; standing: broad and needle trees, each near, farther and far
  const stampOwn = { uAt: { value: new THREE.Vector3() }, uAtC: { value: new THREE.Vector3() }, uBorn: { value: 0 }, uSide: { value: new THREE.Vector4() } }, stampOf = [{}, { CROWN: 1 }].map(defines => new THREE.ShaderMaterial({ uniforms: { ...U, ...stampOwn }, vertexShader: G.STAMP_VERT, fragmentShader: G.STAMP_FRAG, defines, ...dye })), woodCloth = new THREE.Group(); cloth.add(woodCloth); for (const m of stampOf) { const q = new THREE.Mesh(plane(), m); q.visible = false; woodCloth.add(q); }          // two that are never drawn, so that the shaders are built ahead
  const treeAt = { uAt: { value: new THREE.Vector3() } }, treeKinds = ['broad', 'conifer'].map((name, i) => { const own = { ...treeAt, uWild: { value: 0 }, uWildAt: { value: new THREE.Vector4() }, uTall: { value: i ? FIR : BROAD } }, plain = growFrom(shape(name, true), null), full = make(growFrom(shape(name), plain), G.TREE_VERT, G.TREE_FRAG, 3, { side: THREE.DoubleSide }, own), m = new THREE.Mesh(plain, full.material); m.frustumCulled = false; m.renderOrder = 3; m.visible = false; group.add(m); if (i) return [full, m]; const twigs = new THREE.Mesh(growFrom(boughs(), null), full.material); twigs.frustumCulled = false; twigs.renderOrder = 3; twigs.visible = false; group.add(twigs); return [full, m, twigs]; });          // the third: what broad trees are without their leaves
  // farther off: a triangle a tree, straight from the rows of its square; one material for all squares, told before each what is its own
  const looks = bakeCards(renderer, { broad: treeKinds[0][1].geometry, fir: treeKinds[1][1].geometry, bare: treeKinds[0][2].geometry }, ctx.opts.quality > 0);
  const cardOwn = { ...looks.uniforms, uAt: { value: new THREE.Vector3() }, uBorn: { value: 0 }, uSide: { value: new THREE.Vector4() } }, cardKind = soften(renderer, new THREE.ShaderMaterial({ uniforms: { ...U, ...cardOwn }, vertexShader: G.CARD_VERT, fragmentShader: G.CARD_FRAG, side: THREE.DoubleSide })), cards = new THREE.Group(); group.add(cards);
  const triangle = () => { const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 2, 0, 0], 3)); g.instanceCount = 0; return g; }; { const m = new THREE.Mesh(triangle(), cardKind); m.visible = false; cards.add(m); }
  /** Before one of many meshes with the same material is drawn: only what is its own goes to the chip. `uniformsNeedUpdate` sends all sixty numbers and pictures of the material
   *  again, for a hundred squares in every picture. When another program was in use until now, three.js sends everything by itself. */
  const gl = renderer.getContext(), tell = (mat, own) => { const p = renderer.properties.get(mat).currentProgram; if (!p || gl.getParameter(gl.CURRENT_PROGRAM) !== p.program) return; const u = p.getUniforms(); for (const k of ['uAt', 'uAtC', 'uBorn', 'uSide']) if (own[k]) u.setValue(gl, k, own[k].value); };
  const cone = { tx: 0, ty: 0 };
  /** Is the spot p (unit vector, metres up) in the picture, give or take `room` metres? */
  function inView(x, y, z, up, room, most) {
    const r = 1 + up * RELIEF * M, X = (x * r - E.x) / M, Y = (y * r - E.y) / M, Z = (z * r - E.z) / M; if (X * X + Y * Y + Z * Z > most * most) return false;
    const { right: a, up: b, back: c } = rig, d = -(X * c.x + Y * c.y + Z * c.z), w = Math.max(d, 0); room += w * .06; return d > -room && Math.abs(X * a.x + Y * a.y + Z * a.z) < w * cone.tx + room && Math.abs(X * b.x + Y * b.y + Z * b.z) < w * cone.ty + room;
  }
  function drop(s) { if (s.wait) source.forget(s.wait); s.mesh?.forEach(m => { woodCloth.remove(m); m.geometry.dispose(); }); if (s.card) { cards.remove(s.card); s.card.geometry.dispose(); } s.mesh = s.buf = s.card = null; squares.delete(s.key); }
  /** Squares of trees that are not in the picture go, the oldest first, until so many are left: each is a quarter of a megabyte, and those that were here lately come back at once. */
  const MANY = ctx.app.phone ? [110, 80, 40] : [160, 120, 80], shed = (most, seen) => { for (const s of [...squares.values()].sort((a, b) => a.seen - b.seen)) { if (squares.size <= most) break; if (s.seen !== seen) drop(s); } };
  const keyOf = (f, i, j) => (f * SQ + j) * SQ + i;
  /** Which squares of trees are in the picture; asks for those that are not here yet. */
  function look(dist) {
    const L = wood.list; L.length = 0; wood.missing = 0; const step = 620, reach = Math.min(G.WOOD_FAR, dist * 1000 * (.6 + 6 * Math.sin(rig.tilt()) ** 2) + 1000), n = Math.ceil(reach / step), Y = rig.focus, X = rig.right, up = Math.max(0, ctx.surface.metres(Y)), seen = tick; v.crossVectors(X, Y);
    for (let j = -n; j <= n; j++) for (let i = -n; i <= n; i++) {
      const a = i * step * M, b = j * step * M; let x = Y.x + X.x * a + v.x * b, y = Y.y + X.y * a + v.y * b, z = Y.z + X.z * a + v.z * b; const l = 1 / Math.sqrt(x * x + y * y + z * z); x *= l; y *= l; z *= l; if (!inView(x, y, z, up, 1000 + dist * 60, G.WOOD_FAR + 700)) continue;
      const fc = faceCoords(x, y, z), qi = clamp(Math.floor((fc.a + 1) / 2 * SQ), 0, SQ - 1), qj = clamp(Math.floor((fc.b + 1) / 2 * SQ), 0, SQ - 1), key = keyOf(fc.f, qi, qj); let s = squares.get(key); if (s?.seen === seen) continue;
      if (!s) { s = { key, f: fc.f, i: qi, j: qj, t: null, tv: 0, asked: false, wait: null, land: null, dir: new Float64Array(3), dx: [0, 0, 0], dz: [0, 0, 0], sign: '', born: undefined, side: new THREE.Vector4(), n: 0, top: -1, room: 0, buf: null, mesh: null }; dirs(s.f, (qi + .5) / SQ * 2 - 1, (qj + .5) / SQ * 2 - 1, s.dir); squares.set(key, s); }
      s.seen = seen; const r = 1 + up * RELIEF * M; s.up = up; s.away = span3(s.dir[0] * r - E.x, s.dir[1] * r - E.y, s.dir[2] * r - E.z) / M; L.push(s);
    }
    L.sort((a, b) => a.away - b.away);
    for (const s of L) {
      const near = s.away < NEAR2; if (s.land !== source.shown || near && !s.asked) { if (s.wait) source.forget(s.wait); s.land = source.shown; s.asked ||= near; const w = s.wait = source.trees(s.f, 9, s.i, s.j, 12 + s.away / 400, s.asked); w.then(t => { if (s.wait !== w) return; s.wait = null; if (!t) s.land = null; else if (t !== s.t) { s.t = t; s.tv++; } }); }          // the younger ones too, once it has been near
      if (s.wait || !s.t) wood.missing++;
    }
    if (squares.size > MANY[0]) shed(MANY[1], seen);
    for (const s of squares.values()) if (s.seen !== seen && s.wait) drop(s);
    stats.squares = L.length;
  }

  // Roads: which stretches run through which square is noted once for each way, a bit in each picture, and a square asks only for its own
  const lanes = new Map(), ways = new Map(), laneOf = { version: -1, job: null, serial: 0 };           // square -> Map(number of a way -> [way, points]); road -> {way, no, at: its squares}
  function* survey() {
    const now = new Set(); let work = 0; const list = []; ctx.roads?.each(r => list.push(r.way));
    for (const w of list) {
      now.add(w); if (ways.has(w)) continue; const e = { no: ++laneOf.serial, at: new Set() }, D = w.dir, put = (x, y, z, i) => { const fc = faceCoords(x, y, z), p = (fc.a + 1) / 2 * SQ, q = (fc.b + 1) / 2 * SQ, m = .03; for (const a of [p - m, p + m]) for (const b of [q - m, q + m]) { const I = Math.floor(a), J = Math.floor(b); if (I < 0 || J < 0 || I >= SQ || J >= SQ) continue; const k = keyOf(fc.f, I, J); let L = lanes.get(k); if (!L) lanes.set(k, L = new Map()); let p = L.get(e.no); if (!p) L.set(e.no, p = [w]); if (p[p.length - 1] !== i || p.length === 1) p.push(i); e.at.add(k); } };
      for (let i = 1; i < w.n; i++) { const o = i * 3, ex = D[o] - D[o - 3], ey = D[o + 1] - D[o - 2], ez = D[o + 2] - D[o - 1], k = Math.ceil(span3(ex, ey, ez) / M / 90); for (let q = 0; q <= k; q++) { const t = q / Math.max(1, k) - 1; put(D[o] + ex * t, D[o + 1] + ey * t, D[o + 2] + ez * t, i); if ((++work & 31) === 0) yield; } }
      ways.set(w, e);
    }
    for (const [w, e] of ways) if (!now.has(w)) { for (const k of e.at) { const L = lanes.get(k); L?.delete(e.no); if (L && !L.size) lanes.delete(k); } ways.delete(w); yield; }
  }
  // A road that nobody uses any more grows over, and the wood comes back into it: first the young trees, then the old ones, so that no bare lane is left in a wood where hardly a road is drawn. In steps, for at each the squares it runs through are
  // built anew. open: how much of a road is there, from which step 3 on nothing stands in it; back: what share of the trees, old and young, stands there again
  const open = show => show < .15 ? 0 : show < .3 ? 1 : show < .5 ? 2 : 3, back = [[1, .5, .15, 0], [1, .85, .5, 0]];
  function opened() { for (const e of ways.values()) e.open = 0; ctx.roads?.each(r => { const e = ways.get(r.way); if (e) e.open = Math.max(e.open, open(r.show)); }); }
  /** The roads of a square that are open now: [way, points, step]. */
  const openIn = key => { const l = []; for (const [no, [w, ...at]] of lanes.get(key) || []) { const o = ways.get(w)?.open; if (o) l.push([no, w, at, o]); } return l; };
  const BOX = 6 * M, box = (x, y, z) => (Math.floor(x / BOX) + 60000) * 1.44e10 + (Math.floor(y / BOX) + 60000) * 1.2e5 + Math.floor(z / BOX) + 60000;
  const mark = (set, x, y, z, o) => { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) { const k = box(x + a * BOX * .7, y + b * BOX * .7, z + c * BOX * .7); if (!(set.get(k) >= o)) set.set(k, o); } };
  /** Which small boxes of a square a road runs through, and how open it is there: a tree there would stand in it. */
  function* roadsIn(s) {
    const L = openIn(s.key); if (!L.length) return null; const set = new Map(), [cx, cy, cz] = s.dir; let work = 0;
    for (const [, w, at, wide] of L) for (const i of at) { const D = w.dir, o = i * 3, ex = D[o] - D[o - 3], ey = D[o + 1] - D[o - 2], ez = D[o + 2] - D[o - 1], k = Math.ceil(span3(ex, ey, ez) / M / 4); for (let q = 0; q <= k; q++) { const t = q / k - 1, x = D[o] + ex * t, y = D[o + 1] + ey * t, z = D[o + 2] + ez * t; if (span3(x - cx, y - cy, z - cz) < 800 * M) { mark(set, x, y, z, wide); if ((++work & 31) === 0) yield; } } }
    return set;
  }
  /** What town may have cleared something in this square, and what decides it. */
  function townsBy(s) { s.towns ||= []; s.towns.length = 0; let k = ''; for (const q of slots) if (q.uid >= 0 && q.plan && q.near < 14 && span3(q.dir.x - s.dir[0], q.dir.y - s.dir[1], q.dir.z - s.dir[2]) < (q.plan.reach + 700) * M) { s.towns.push(q); k += `|${q.uid}:${q.plan.no}:${q.sign}`; } return k; }
  const ask = new Float64Array(3);
  /** The most forest on record now in and about a square. */
  function most(s) { let top = 0; const fa = view.a.field('forest'), fb = view.b.field('forest'); for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) { dirs(s.f, clamp((s.i + .5 + i * .5) / SQ * 2 - 1, -1, 1), clamp((s.j + .5 + j * .5) / SQ * 2 - 1, -1, 1), ask); top = Math.max(top, grid.sample(fa, ...ask), grid.sample(fb, ...ask)); } return top / 255; }
  const NEAR2 = G.YOUNG_FAR + 700;                                  // metres from the eye within which the younger trees are worked out
  /** What a square is built from now. When this says something else than it did, it is out of date. */
  function signOf(s) { const top = most(s); if (!(top + .015 < s.top && top > s.top - .16)) s.aim = Math.min(1, top + .07); return `${s.tv}|${s.aim.toFixed(3)}|${openIn(s.key).map(r => r[0] + '.' + r[3]).join()}${townsBy(s)}`; }
  /** Broad or needle: by how cold it is there all the year, in groves, never by the hour. The ground's colour of woods goes by the same: `needles` in shaders/region.js. */
  const groves = (i, j, L, n) => { const x = i / L, y = j / L, a = Math.floor(x), b = Math.floor(y), u = smooth(0, 1, x - a), w = smooth(0, 1, y - b); return mixf(mixf(seedOf(a, b, n), seedOf(a + 1, b, n), u), mixf(seedOf(a, b + 1, n), seedOf(a + 1, b + 1, n), u), w) - .5; };
  const needleAt = (z, up, i, j) => G.needles(z, up) + groves(i + j * .4, j - i * .4, 37, 7) * .8 + groves(i - j * .7, j + i * .7, 13, 8) * .4 + (seedOf(i, j, 9) - .5) * .5 > .5 ? 1 : 0;
  // one square is built at a time, so all are written on the same sheet
  let sheet = null, heap = null, tag = null; const desk = n => sheet && sheet.length >= n * ROW ? sheet : sheet = new Float32Array(n * ROW);
  /** All that may grow in a square: a row for the graphics chip each, main trees first, in the order in which to leave them out. */
  function* build(s, sign) {
    const t = s.t, two = !!t.young, top = s.aim, towns = s.towns.filter(q => q.plan).map(q => ({ dir: q.dir.clone(), X: q.X.clone(), Z: q.Z.clone(), plan: q.plan, radius: q.radius, held: q.held.slice(), counts: q.counts.slice() })) /* as they are now: this takes several pictures, and meanwhile a town may give up its place to another */, road = yield* roadsIn(s), rows = desk(t.n * (two ? 3 : 1)), [cx, cy, cz] = s.dir; let work = 0, both = 0, n = 0;
    const half = Math.PI / 4 / SQ / M, edge = (x, y, z, id) => { const c = faceCoords(x, y, z), a = (c.a + 1) / 2 * SQ - s.i, b = (c.b + 1) / 2 * SQ - s.j, d = Math.min(a, 1 - a, b, 1 - b) * 2 * half; return d > KEEP * seedOf(id, 61) ? 0 : d === a * 2 * half ? 1 : d === (1 - a) * 2 * half ? 2 : d === b * 2 * half ? 3 : 4; };
    for (const [q, from] of two ? [[t, 0], [t.young, 1]] : [[t, 0]]) {
      for (let k = 0; k < q.n; k++) {
        if ((++work & 127) === 0) yield; const least = q.least[k]; if (least > top) continue; const o3 = k * 3, x = q.dir[o3], y = q.dir[o3 + 1], z = q.dir[o3 + 2], up = q.up[k], id = t.id[from ? k >> 1 : k], i = id % 32768, j = Math.floor(id / 32768) % 32768, needle = needleAt(z, up, i, j);
        { const o = road?.get(box(x, y, z)); if (o && seedOf(id, 83 + (from ? 1 + (k & 1) : 0)) >= back[from][o]) continue; } const big = q.size[k] ** 2 * (3 - 2 * q.size[k]), crown = 1 + (needle ? .30 * mixf(7, 18, big) : .4 * mixf(6, 16.5, big)); let off = false;
        for (const w of towns) { const dx = (x - w.dir.x) / M, dy = (y - w.dir.y) / M, dz = (z - w.dir.z) / M, a = dx * w.X.x + dy * w.X.y + dz * w.X.z, b = dx * w.Z.x + dy * w.Z.y + dz * w.Z.z, R = w.plan.reach + 8, d2 = a * a + b * b; if (d2 < R * R && (d2 < (w.radius * 1.5) ** 2 && seedOf(id, 77) > .10 + .9 * smooth(w.radius * .75, w.radius * 1.5, Math.sqrt(d2)) || clearedOf(w.plan).at(a, b, w.held, crown, w.counts[0]))) { off = true; break; } } if (off) continue;
        const o = n++ * ROW; rows[o] = x - cx; rows[o + 1] = y - cy; rows[o + 2] = z - cz; rows[o + 3] = up; rows[o + 4] = q.size[k]; rows[o + 5] = least; rows[o + 6] = needle + 2 * edge(x, y, z, id); rows[o + 7] = from ? 1 + k / q.n : k / t.n;
      }
      if (!from) both = n;
    }
    if (squares.get(s.key) !== s) return;            // out of sight meanwhile; else, only now does it change what is shown
    if (!s.buf || s.room < n || s.room > n * 3 + 2000) { s.mesh?.forEach(m => m.geometry.dispose()); s.card?.geometry.dispose(); s.room = Math.ceil(n * 1.15) + 64; s.buf = fresh(s.room); if (!s.mesh) s.mesh = [0, 1].map(crown => { const m = new THREE.Mesh(plane(), stampOf[crown]); m.frustumCulled = false; m.renderOrder = 6 + crown; m.onBeforeRender = () => { const a = stampOwn; a.uAt.value.set(s.dir[0] - E.x, s.dir[1] - E.y, s.dir[2] - E.z); a.uAtC.value.set(s.dir[0] - middle.x, s.dir[1] - middle.y, s.dir[2] - middle.z); a.uBorn.value = s.born; a.uSide.value.copy(s.side); tell(stampOf[crown], a); }; woodCloth.add(m); return m; });
      if (!s.card) { const m = s.card = new THREE.Mesh(triangle(), cardKind); m.frustumCulled = false; m.renderOrder = 3; m.visible = false; m.onBeforeRender = () => { const a = cardOwn; a.uAt.value.set(s.dir[0] - E.x, s.dir[1] - E.y, s.dir[2] - E.z); a.uBorn.value = s.born; a.uSide.value.copy(s.side); tell(cardKind, a); }; if (masked !== null && masked !== 'tree') m.layers.disableAll(); cards.add(m); }
      for (const m of s.mesh) bindTrees(m.geometry, s.buf); bindTrees(s.card.geometry, s.buf); }
    s.buf.array.set(rows.subarray(0, n * ROW)); s.buf.clearUpdateRanges(); if (n) { s.buf.addUpdateRange(0, n * ROW); s.buf.needsUpdate = true; } s.n = n; s.main = both; s.top = top; s.sign = sign; if (s.born === undefined) { s.born = shot() ? -99 : U.uNow.value + .2; if (!shot()) wood.fresh = performance.now() + 1500; } wood.turn = (wood.turn || 0) + 1; paint.touch();
  }
  const middle = new THREE.Vector3();                   // of the level of the cloth that is painted now
  /** How far a square's neighbours are: the wood thins out towards one that is not there yet, instead of ending at a ruler's edge. */
  function sides(s) { let changed = false; for (let k = 0; k < 4; k++) { const i = s.i + [-1, 1, 0, 0][k], j = s.j + [0, 0, -1, 1][k]; let at = s.born; if (i >= 0 && j >= 0 && i < SQ && j < SQ) { const q = squares.get(keyOf(s.f, i, j)); at = !q ? -99 : q.born !== undefined ? q.born : 1e9; }          // one that is not even asked for is far outside the picture
      if (at !== s.side.getComponent(k)) { s.side.setComponent(k, at); changed = true; if (at < 1e8 && at > U.uNow.value - 2) wood.fresh = performance.now() + 1500; } } if (changed) wood.turn = (wood.turn || 0) + 1; }
  /** Those that are near enough to stand up, for the graphics chip. */
  function* gather(dist) {
    const J = 1 - wood.live, set = wood.sets[J], at = set.at.copy(rig.focus), room = 25 + dist * 110, far = T.stand * 1.31, more = 60 + dist * 190, slack = 25 + dist * 80, count = [0, 0, 0, 0];          // more: metres the eye may go before they are gathered anew
     let work = 0, n = 0; tag ||= new Uint8Array(4000);
    for (const s of wood.list.slice()) {
      if (!s.buf || s.away > far + 700) continue; const A = s.buf.array, [cx, cy, cz] = s.dir, ox = cx - at.x, oy = cy - at.y, oz = cz - at.z;
      for (let k = 0; k < s.n; k++) {
        if ((++work & 127) === 0) { yield; if (s.buf?.array !== A) break; } const o = k * ROW, x = A[o] + cx, y = A[o + 1] + cy, z = A[o + 2] + cz, up = A[o + 3], c = A[o + 6]; if (!inView(x, y, z, up, room, far)) continue; const h = 1 + up * RELIEF * M, away = span3(x * h - E.x, y * h - E.y, z * h - E.z) / M, young = A[o + 7] >= 1; if (away > G.standsTo(A[o + 4], A[o + 5], young, T.stand) + more) continue;
        const needle = c % 2, side = Math.floor(c / 2), born = side ? Math.max(s.born, s.side.getComponent(side - 1)) : s.born; if (born > 1e8) continue; if (n >= tag.length || !heap) { const a = tag, b = heap; if (b) { tag = new Uint8Array(a.length * 2); tag.set(a); } heap = new Float32Array(tag.length * ROW); if (b) heap.set(b); }
        const q = needle * 2 + (away < T.full + slack ? 0 : 1), p = n * ROW; count[q]++; tag[n++] = q; heap[p] = A[o] + ox; heap[p + 1] = A[o + 1] + oy; heap[p + 2] = A[o + 2] + oz; heap[p + 3] = up; heap[p + 4] = A[o + 4]; heap[p + 5] = A[o + 5]; heap[p + 6] = needle + (young ? 2 : 0); heap[p + 7] = born;
      }
    }
    // sorted by kind and distance: four runs in one buffer
    if (!set.buf || set.rows < n) { if (set.buf) for (const k of treeKinds) for (const m of k) m.geometry.dispose(); set.rows = Math.ceil(n * 1.3) + 500; set.buf = fresh(set.rows); yield; }
    const from = [0]; for (let q = 0; q < 3; q++) from.push(from[q] + count[q]); const to = from.slice(), B = set.buf.array; for (let k = 0; k < n; k++) { if ((k & 511) === 511) yield; const a = k * ROW, b = to[tag[k]]++ * ROW; for (let e = 0; e < ROW; e++) B[b + e] = heap[a + e]; }
    set.n = [count.slice(0, 2), count.slice(2)]; set.from = [from.slice(0, 2), from.slice(2)]; set.n[0].push(set.n[0][0] + set.n[0][1]); set.from[0].push(0); if (n) { set.buf.clearUpdateRanges(); set.buf.addUpdateRange(0, n * ROW); set.buf.needsUpdate = true; }
    wood.live = J; stats.standing = n; showTrees(); paint.touch();
  }
  function showTrees() { const s = wood.sets[wood.live]; if (!s.buf) return; treeKinds.forEach((k, q) => k.forEach((m, f) => { if (m.from !== s.from[q][f] || m.buf !== s.buf) { bindTrees(m.geometry, s.buf, m.from = s.from[q][f]); m.buf = s.buf; } m.geometry.instanceCount = s.n[q][f]; })); }
  let clearKey = '', treesOn = false;
  const tidy = () => { wood.job = null; wood.key = ''; treesOn = false; woodCloth.visible = cards.visible = false; wood.missing = wood.stale = 0; wood.list.length = 0; for (const k of treeKinds) for (const m of k) m.visible = false; };
  function woods(dist) {
    // the first: where a crown has become the plainer one
    U.uThin.value.set(T.full, 0, T.stand * .8, T.stand * 1.2); if (!(dist * 1000 < G.WOOD_FAR * 1.1 && source.now)) { if (treesOn || wood.list.length) { tidy(); shed(MANY[2], -1); } return; }
    cone.ty = Math.tan(rig.fov * Math.PI / 360) * (1.02 + 2 * Math.max(Math.abs(rig.shift.y) / view.h, Math.abs(rig.shift.x) / view.w)); cone.tx = cone.ty * view.w / view.h; const moved = span3(E.x - wood.eye.x, E.y - wood.eye.y, E.z - wood.eye.z) / M, now = shot();
    if (tick % 5 === 0 || now || !wood.list.length || moved > dist * 200) look(dist);
    if (tick % 20 === 0 || !clearKey || now) { clearKey = `${ctx.roads?.version}`; for (const s of slots) if (s.uid >= 0 && s.near < 14) { s.sign = `${Array.from(s.held, x => Math.ceil(x)).join()}:${Math.ceil(s.counts[0])}:${Math.round(s.radius / 6)}`; clearKey += `|${s.uid}:${s.plan?.no}:${s.sign}`; } }
    if (!laneOf.job && ctx.roads && laneOf.version !== ctx.roads.version) { laneOf.version = ctx.roads.version; laneOf.job = survey(); }
    const t0 = performance.now(), until = t0 + (now ? 1e9 : ctx.app.phone ? 2.2 : 2.5), run = (job, what) => { for (let a = t0; ;) { const done = job.next().done, b = performance.now(); stats.steps++; if (b - a > 4) stats.slow[what] = (stats.slow[what] || 0) + 1; if (b - a > stats.stepMs) stats.stepMs = b - a; if (done) return true; if (b >= until) return false; a = b; } };
    if (laneOf.job && run(laneOf.job, 'roads')) laneOf.job = null;
    // squares that are out of date, the nearest first
    if (!wood.make && (tick % 4 === 0 || now)) { opened(); wood.stale = 0; wood.line = []; for (const s of wood.list) if (s.t && !laneOf.job) { const k = signOf(s); if (k !== s.sign) { wood.stale++; wood.line.push([s, k]); } } }
    while (performance.now() < until && (wood.make || wood.line?.length)) { if (!wood.make) { const [s, k] = wood.line.shift(); if (!squares.has(s.key)) continue; wood.make = build(s, k); } if (!run(wood.make, 'square')) break; wood.make = null; wood.stale = Math.max(0, wood.stale - 1); }
    for (const s of wood.list) if (s.buf) sides(s);
    if (!wood.job && (moved > dist * 60 || rig.back.dot(wood.back) < .9985 || Math.abs(Math.log(dist / (wood.dist || 1))) > .12 || wood.turn !== wood.had)) { wood.had = wood.turn; wood.eye.copy(E); wood.back.copy(rig.back); wood.dist = dist; wood.job = gather(dist); }
    if (wood.job && (now || performance.now() < until) && run(wood.job, 'standing')) wood.job = null; stats.treeMs = Math.max(stats.treeMs * .98, performance.now() - t0);
    const s = wood.sets[wood.live]; treeAt.uAt.value.set(s.at.x - E.x, s.at.y - E.y, s.at.z - E.z); treesOn = woodCloth.visible = cards.visible = true; laySquares(dist); treeKinds.forEach((k, q) => k.forEach((m, f) => { m.visible = !!s.buf && s.n[q][f] > 0 && (f < 2 || frosty()); })); stats.trees = 0; for (const q of wood.list) stats.trees += q.n;
    if (performance.now() < (wood.fresh || 0) || Math.abs(view.t - (wood.t ?? -9)) > .3 ) { wood.t = view.t; paint.touch(); }
  }
  /** Is it so cold here that some broad trees have shed their leaves? As bareOf() in the shader has it. */
  function frosty() { const f = rig.focus; return lut('temp')[Math.round(mixf(grid.sample(view.a.field('temp'), f.x, f.y, f.z), grid.sample(view.b.field('temp'), f.x, f.y, f.z), view.mix))] < 8; }
  /** Which squares have trees that are cards now, and how many of each: their order is that in which they go. */
  function laySquares(dist) {
    const near0 = T.stand * .8 * G.YOUNG * .86; for (const s of squares.values()) if (s.card) s.card.visible = false; stats.cards = 0;
    for (const s of wood.list) { const m = s.card; if (!m || !s.n || s.away > G.CARD_FAR + 700 || s.away + 700 < near0 || !inView(s.dir[0], s.dir[1], s.dir[2], s.up || 0, 700, G.CARD_FAR + 700)) continue; const near = Math.max(0, s.away - 700); m.geometry.instanceCount = near < G.CARD_YOUNG_FAR ? s.n : Math.min(s.main, Math.ceil(s.main * (G.rankAt(near) + .03))); m.visible = m.geometry.instanceCount > 0; stats.cards += m.geometry.instanceCount; }
  }
  /** Before a level of the cloth is painted: which squares lie in it, and how much of each. */
  function layWoods(l, texel) {
    middle.copy(l.y); const on = treesOn && texel < 40, fine = texel < 5;          // the widest picture has them too, each a fair share of a spot: or the woods would end at the edge of the middle one, and jump with it
     woodCloth.visible = on; if (!on) return; const r = groundRadius(l.up); for (const m of woodCloth.children) m.visible = false;
    for (const s of wood.list) { if (!s.buf || !s.n) continue; const [x, y, z] = s.dir, w = x * l.y.x + y * l.y.y + z * l.y.z, reach = l.half + 760 * M; if (Math.abs(x * l.x.x + y * l.x.y + z * l.x.z) / w > reach || Math.abs(x * l.z.x + y * l.z.y + z * l.z.z) / w > reach) continue;
      const near = Math.max(0, span3(x * r - E.x, y * r - E.y, z * r - E.z) / M - 760), n = near > G.YOUNG_FAR ? s.main : s.n; if (near > G.WOOD_FAR || !n) continue; s.mesh.forEach((m, crown) => { if (!crown && !fine) return; m.visible = true; m.geometry.instanceCount = crown || near < G.SHADE_FAR ? n : s.main; }); }
  }

  // ---- grass and stones by the wayside, within some 100 m ----------------------------------------------------------------------------------------
  const wild = { at: new THREE.Vector3(9, 9, 9), job: null, n: [0, 0], land: null, key: '' }, wildKinds = ['tuft', 'rock'].map(name => { const own = { uAt: { value: new THREE.Vector3() }, uWild: { value: 1 }, uWildAt: { value: new THREE.Vector4() }, uTall: { value: .8 } }; return { own, mesh: make(shape(name), G.TREE_VERT, G.TREE_FRAG, 3, { side: THREE.DoubleSide }, own), buf: null, next: null }; });
  function* sow() {
    const c = rig.focus.clone(), land = source.now, its = source.shown, n = [0, 0], W = { kind: '', bank: 0, half: 0, level: 0, reach: -1, u: 0, dir: new Float64Array(3), height: 0 }, road = []; let work = 0;
    // the stretches of road round here: nothing grows on them, nor on the ramps of bridges
    { const near = new Set(), used = new Map(); for (const [x, y, z] of [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) { const q = faceCoords(c.x + x * 170 * M, c.y + y * 170 * M, c.z + z * 170 * M); near.add(keyOf(q.f, clamp(Math.floor((q.a + 1) / 2 * SQ), 0, SQ - 1), clamp(Math.floor((q.b + 1) / 2 * SQ), 0, SQ - 1))); }
      ctx.roads?.each(r => used.set(r.way, ctx.roads.half(r.use)));
      for (const k of near) for (const [w, ...at] of lanes.get(k)?.values() || []) for (const i of at) { const D = w.dir, o = i * 3, a = [D[o - 3], D[o - 2], D[o - 1]], e = [D[o] - a[0], D[o + 1] - a[1], D[o + 2] - a[2]], ee = e[0] * e[0] + e[1] * e[1] + e[2] * e[2] || 1e-30, t = clamp(((c.x - a[0]) * e[0] + (c.y - a[1]) * e[1] + (c.z - a[2]) * e[2]) / ee, 0, 1); if (span3(a[0] + e[0] * t - c.x, a[1] + e[1] * t - c.y, a[2] + e[2] * t - c.z) < 150 * M) road.push([a, e, ee, ((used.get(w) ?? 2.6) + (w.kind[i] || w.kind[i - 1] ? 1.4 : .4)) * M]); if ((++work & 63) === 0) yield; } }
    const onRoad = p => { for (const [a, e, ee, h] of road) { const x = p[0] - a[0], y = p[1] - a[1], z = p[2] - a[2], t = clamp((x * e[0] + y * e[1] + z * e[2]) / ee, 0, 1); if (span3(x - e[0] * t, y - e[1] * t, z - e[2] * t) < h) return true; } return false; };
    for (const k of wildKinds) k.next = fresh(TUFTS * 2);
    for (const [O, I, J, f] of wildPlaces(c, WILD * 1.25, WILD_STEP)) {
      land.water(O[0], O[1], O[2], W); yield; if (W.kind || W.bank < 1.2 || onRoad(O)) continue; const k = seedOf(I, J, f + 21) < .02 ? 1 : 0; if (n[k] >= TUFTS * 2) continue; let off = false;
      for (const q of slots) if (q.uid >= 0 && q.plan) { const dx = (O[0] - q.dir.x) / M, dy = (O[1] - q.dir.y) / M, dz = (O[2] - q.dir.z) / M, a = dx * q.X.x + dy * q.X.y + dz * q.X.z, b = dx * q.Z.x + dy * q.Z.y + dz * q.Z.z; if (a * a + b * b < q.plan.reach ** 2 && clearedOf(q.plan).at(a, b, q.held, 0, q.counts[0])) { off = true; break; } } if (off) continue;
      const A = wildKinds[k].next.array, o = n[k]++ * 8; A[o] = O[0] - c.x; A[o + 1] = O[1] - c.y; A[o + 2] = O[2] - c.z; A[o + 3] = W.height; A[o + 4] = seedOf(I, J, 31); A[o + 5] = seedOf(I, J, 41); A[o + 6] = 0;
    }
    wildKinds.forEach((k, i) => { k.mesh.geometry.dispose(); k.buf = k.next; bindTrees(k.mesh.geometry, k.buf, 0); k.mesh.geometry.instanceCount = n[i]; }); wild.at.copy(c); wild.n = n; wild.land = its;
  }
  function meadow(dist) {
    if (dist >= .42 || !source.now) { for (const k of wildKinds) k.mesh.visible = false; wild.job = null; return; } const moved = wild.at.distanceTo(rig.focus) / M;
    if (!wild.job && !laneOf.job && (moved > 16 || wild.land !== source.shown || wild.key !== clearKey)) { wild.key = clearKey; wild.job = sow(); }
    if (wild.job) { const until = performance.now() + (shot() ? 1e9 : 1.4); do if (wild.job.next().done) { wild.job = null; break; } while (performance.now() < until); }
    wildKinds.forEach((k, i) => { k.mesh.visible = wild.n[i] > 0 && wild.land !== null; const a = wild.at; k.own.uAt.value.set(a.x - E.x, a.y - E.y, a.z - E.z); k.own.uWildAt.value.set(rig.focus.x * rig.ground - E.x, rig.focus.y * rig.ground - E.y, rig.focus.z * rig.ground - E.z, WILD * M); });
  }

  // ---- bridges and landings: one mesh each, built when it comes near ------------------------------------------------------------------------------------
  const bridgeKind = own => soften(renderer, new THREE.ShaderMaterial({ uniforms: { ...U, uStand: { value: SPAN }, ...own }, vertexShader: G.SPAN_VERT, fragmentShader: G.BUILD_FRAG, defines: { FADES: 1 }, side: THREE.DoubleSide }));
  const sample = new THREE.Mesh(new THREE.BufferGeometry(), bridgeKind({})), small = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false });      // only to have their shaders built ahead
  const spans = new Map(); let spansAt = -1, spansLand = null;
  /** A way over the sea needs a landing at both its ends, straight on from where the road stops. */
  function landings(id, c, list) {
    let w = null; ctx.roads.each(r => { if (!w && r.way.crossings.some(q => q.id === id)) w = r.way; }); if (!w) return; const g = w.crossings.find(q => q.id === id); let a = 0; while (a < w.n - 1 && w.s[a] < g.s - .01) a++; let b = a; while (b < w.n - 1 && w.s[b] < g.s + g.length - .01) b++;
    for (const [i, j, k] of [[a, a - 1, id], [b, b + 1, id + '>']]) { if (j < 0 || j >= w.n) continue; const D = w.dir, x = D[i * 3] - D[j * 3], y = D[i * 3 + 1] - D[j * 3 + 1], z = D[i * 3 + 2] - D[j * 3 + 2], l = span3(x, y, z); if (l > 0) list.push([k, { ...c, id: k, of: c, place: D.slice(i * 3, i * 3 + 3), dir: [x / l, y / l, z / l], back: Math.min(16, l / M), length: 0 }]); }
  }
  function bridges(dist) {
    const all = ctx.roads?.crossings, near = SPAN * 1.3; if (!all || dist * 1000 > near) { for (const b of spans.values()) b.mesh.visible = false; return; }
    if (spansAt !== ctx.roads.version || spansLand !== source.shown || tick % 15 === 0) {
      spansAt = ctx.roads.version; if (spansLand !== source.shown) { spansLand = source.shown; for (const b of spans.values()) b.old = true; } let built = 0; const list = []; for (const [id, c] of all) { if (c.sea) landings(id, c, list); else list.push([id, c]); } const there = new Set(list.map(e => e[0]));
      for (const [id, c] of list) { const [x, y, z] = c.place, away = span3(x - E.x, y - E.y, z - E.z) / M; let b = spans.get(id); if (away > near * 1.2 || b && !b.old && b.version === c.deck + c.length && Math.abs((ctx.roads.half?.(c.use ?? .5) ?? 2) - b.half) < .12 || !shot() && built) { if (b) b.c.of = c.of; continue; } built++; if (b) { group.remove(b.mesh); b.mesh.geometry.dispose(); b.mesh.material.dispose(); }
        const Y = new THREE.Vector3(x, y, z), X = new THREE.Vector3(...c.dir); X.addScaledVector(Y, -X.dot(Y)).normalize(); const Z = new THREE.Vector3().crossVectors(X, Y), ways = [], g = (ctx.roads.each(r => { if (r.way.crossings.some(q => q.id === id)) ways.push(r.way); }), span(spec(c, X, Y, Z, source.now, ways, ctx.roads.half?.(c.use ?? .5) ?? 2))), own = { uAt: { value: new THREE.Vector3() }, uX: { value: X }, uY: { value: Y }, uZ: { value: Z }, uDye: { value: new THREE.Vector3(.7, .4, .28) }, uKind: { value: new THREE.Vector4(seedOf(c.reach ?? 1, (c.u ?? 0) * 1e4), .5, 0, 10) } };
        const mesh = new THREE.Mesh(g, bridgeKind(own)); mesh.frustumCulled = false; mesh.renderOrder = 3; mesh.visible = false; group.add(mesh); if (masked !== null && masked !== 'bridge') mesh.layers.disableAll(); spans.set(id, { id, c, mesh, own, up: c.level, version: c.deck + c.length, cell: grid.locate(x, y, z), old: false, half: ctx.roads.half?.(c.use ?? .5) ?? 2 });
      }
      for (const [id, b] of spans) if (!there.has(id) || span3(b.c.place[0] - E.x, b.c.place[1] - E.y, b.c.place[2] - E.z) / M > near * 2) { group.remove(b.mesh); b.mesh.geometry.dispose(); b.mesh.material.dispose(); spans.delete(id); }
    }
    for (const b of spans.values()) { const p = b.c.place, r = 1 + b.up * RELIEF * M; b.own.uAt.value.set(p[0] * r - E.x, p[1] * r - E.y, p[2] * r - E.z); b.own.uKind.value.z = snowy(byte('snow', b.cell)); const c = b.c.of || b.c; b.own.uDye.value.set(c.use ?? .5, b.half, 0); b.mesh.visible = !(c.show < .3) && b.own.uAt.value.length() / M < near * 1.3; }
  }
  // ---- for others ----------------------------------------------------------------------------------------------------------------------------
  const seatOf = uid => { const n = places.get(uid); return n === undefined || !source.now ? null : source.now.seat(n); };
  const api = ctx.region = {
    stats, kindOf, source,
    /** The squares of trees that are kept: how many, how many at most, and the bytes of their rows, which the graphics chip has once more. */
    get woods() { let bytes = 0; for (const s of squares.values()) bytes += s.buf?.array.byteLength || 0; return { squares: squares.size, most: MANY[0], bytes }; },
    town: uid => { const s = byUid.get(uid); return s?.plan && s.radius > 0 ? s : null; },
    /** How many plans of towns are kept, and how many may be while none is near. */
    get plans() { return [plans.size, SPARE]; },
    /** Is the town laid out for the land as it lies now? Until then it stands as it stood before. */
    settled: uid => { const p = plans.get(uid); return !p || !p.wait && p.land === source.shown; },
    place(uid, x, z, out) { const p = plans.get(uid)?.plan; if (!p) return null; return out.copy(p.at.dir).addScaledVector(p.at.X, x * M).addScaledVector(p.at.Z, z * M).normalize(); },
    yard(uid, design, copy = 0) { const p = plan(uid, 2); if (!p) return null; const k = kindOf(data.designById.get(design)), own = p.works[WORK[k] + 2] || [], w = own.length ? own : p.works[5] || [], y = w[copy % Math.max(1, w.length)]; return y ? { x: y.x, z: y.z, up: y.up, yaw: y.yaw, kind: k, r: y.r ?? 8 } : null; }
  };

  // ---- being examined --------------------------------------------------------------------------------------------------------------------------
  let masked = null;
  const it = { kind: '', what: '', id: '', dir: new THREE.Vector3(), up: 0, size: [0, 0, 0], yaw: 0, alpha: 1 };
  /** How much of a thing of a town stands, as the shader has it. */
  const stands = (o, cat, i) => { const c = cat | 0, n = rows[o + 12 + c]; return Math.max(clamp(n - i, 0, 1), cat % 1 > .1 ? 0 : clamp(n * rows[o + 24] - i, 0, 1) * (1 - rows[o + 25] * .55)); };
  const put = (s, x, z, up, yaw) => { it.dir.copy(s.dir).addScaledVector(s.X, x * M).addScaledVector(s.Z, z * M).normalize(); it.up = up === null ? 0 : (up - Math.max(0, ctx.surface.metres(it.dir))) * RELIEF; const d = it.dir, n = Math.abs(d.z) < .99999 ? up2.splice(0, 3, -d.z * d.x, -d.z * d.y, 1 - d.z * d.z) && up2 : [1, 0, 0], ex = -d.y, ey = d.x, a = yaw, fx = Math.cos(a) * s.X.x - Math.sin(a) * s.Z.x, fy = Math.cos(a) * s.X.y - Math.sin(a) * s.Z.y, fz = Math.cos(a) * s.X.z - Math.sin(a) * s.Z.z, l = Math.sqrt(1 - d.z * d.z) || 1; it.yaw = Math.atan2((fx * ex + fy * ey) / l, (fx * n[0] + fy * n[1] + fz * n[2]) / l); };
  function items(kind, visit) {
    it.kind = kind; if (!group.visible) return;
    if (kind === 'house' || kind === 'works') for (const s of byUid.values()) { const o = s.slot * COLS * 4; if (!(rows[o + 3] > 0)) continue; s.plan.items.forEach((t, i) => { const [k, x, z, yaw, size, height, cat, index, seed, up] = t, b = BODY[k]; if (b[5] !== KINDS[kind]) return; it.alpha = stands(o, cat, index) * rows[o + 3] * aside.left(s.slot, cat, index); if (it.alpha < .02) return; put(s, x, z, up, yaw); if (it.up > 0) it.up = Math.max(0, it.up - (k === 'mill' ? 1.5 : 1) * height - .12 * b[0] * Math.max(size, .4) * RELIEF); else if (k === 'mill') it.up = Math.min(0, it.up + .6); it.what = k;      // the walls go on below the floor, down into the ground, as in BUILD_VERT; and a mill is dug into the bank, up to .6 m of its wall in the earth
      it.id = `${s.uid}:${i}`; it.size[0] = b[2] * (k === 'weir' ? size : Math.max(size, .4)); it.size[1] = b[1] * height; it.size[2] = b[3] * (k === 'weir' ? 1 : size); if (it.size[1] <= 0) it.size[1] = 1.3; visit(it); }); }
    if (kind === 'field') for (const s of byUid.values()) { const o = s.slot * COLS * 4; s.plan.ground.forEach((g, i) => { if (g[10] !== PAINT.field) return; it.alpha = stands(o, g[6], g[7]) * rows[o + 3] * (1 - clamp(rows[o + 12] - g[9], 0, 1)); if (it.alpha < .02) return; put(s, g[0], g[1], null, g[2]); it.what = 'field'; it.id = `${s.uid}:f${g[7]}`; it.size[0] = g[4]; it.size[1] = 0; it.size[2] = g[5]; visit(it); }); }
    if (kind === 'road') for (const s of byUid.values()) { const o = s.slot * COLS * 4, w = s.plan.ways, ways = Array.from({ length: w.length }, (_, i) => w.a.subarray(i * w.stride, (i + 1) * w.stride)); ways.forEach((g, i) => { it.alpha = stands(o, g[10], g[11]) * rows[o + 3]; if (it.alpha < .02) return; put(s, (g[0] + g[2]) / 2, (g[1] + g[3]) / 2, null, Math.atan2(-(g[3] - g[1]), g[2] - g[0])); it.what = 'street'; it.id = `${s.uid}:s${i}`; it.size[0] = g[13] - g[12]; it.size[1] = 0; it.size[2] = g[9]; visit(it); }); }
    if (kind === 'tree' && treesOn) for (const s of wood.list) for (let i = 0, A = s.buf?.array; i < s.n; i++) {
      const o = i * ROW, x = A[o] + s.dir[0], y = A[o + 1] + s.dir[1], z = A[o + 2] + s.dir[2], side = Math.floor(A[o + 6] / 2), needle = A[o + 6] % 2; if (side && s.side.getComponent(side - 1) > 1e8) continue;
      const f = mixf(grid.sample(view.a.field('forest'), x, y, z), grid.sample(view.b.field('forest'), x, y, z), view.mix) / 255, vis = smooth(0, .035, f - A[o + 5]); if (vis < .02) continue; it.dir.set(x, y, z); const r = groundRadius(A[o + 3]), d = span3(x * r - E.x, y * r - E.y, z * r - E.z) / M;
      it.alpha = G.seenTo(A[o + 7], d); if (it.alpha < .02) continue; const q = A[o + 4], h = mixf(needle ? 7 : 6, needle ? 18 : 16.5, q * q * (3 - 2 * q)) * mixf(.35, 1, vis); it.up = (A[o + 3] - Math.max(0, ctx.surface.metres(it.dir))) * RELIEF; it.what = needle ? 'conifer' : 'broad'; it.id = (A[o + 7] < 1 ? 't' : 'y') + Math.round(x / M * 40) + ',' + Math.round(y / M * 40) + ',' + Math.round(z / M * 40); it.yaw = 0; it.size[0] = it.size[2] = h * (needle ? .6 : .8); it.size[1] = h; visit(it); }
    if (kind === 'bridge') for (const b of spans.values()) { if (!b.mesh.visible) continue; const d = b.own.uAt.value.length() / M; it.alpha = 1 - smooth(SPAN * .8, SPAN * 1.25, d); if (it.alpha < .02) continue; if (b.c.kind === 'ferry' && !b.c.sea) {                     // two landings and nothing between them
      it.what = 'ferry'; it.yaw = yawOf(b.c); it.size[0] = 12; it.size[1] = 1.2; it.size[2] = (ctx.roads?.half?.(b.c.use ?? .5) ?? 2) * 2 + .7; it.up = 0; for (const e of [-1, 1]) { it.dir.set(...b.c.place); for (let k = 0; k < 3; k++) it.dir.setComponent(k, it.dir.getComponent(k) + e * b.c.dir[k] * b.c.length / 2 * M); it.dir.normalize(); it.id = b.id + (e < 0 ? '<' : '>'); visit(it); } continue; }
      it.dir.set(...b.c.place); it.up = (b.c.deck - Math.max(0, ctx.surface.metres(it.dir))) * RELIEF; it.what = b.c.kind; it.id = b.id; it.yaw = yawOf(b.c); it.size[0] = b.c.length; it.size[1] = 1.2; it.size[2] = (ctx.roads?.half?.(b.c.use ?? .5) ?? 2) * 2 + .7; visit(it); }
  }
  const yawOf = c => { const [x, y, z] = c.place, [a, b, d] = c.dir, l = Math.sqrt(x * x + y * y) || 1; return Math.atan2((-y * a + x * b) / l, (-z * x * a - z * y * b + l * l * d) / l); };
  /** One kind alone. Meshes that are hidden now come back at the next update. */
  function mask(kind) {
    masked = kind; U.uAlone.value = kind === null ? 0 : 1; const all = new Map(); group.traverse(o => { if (o.isMesh) all.set(o, true); });
    if (kind === null) { for (const [o] of all) if (o.layers.mask === 0) o.layers.set(0); paint.only(null); return; }
    const on = new Set(kind === 'tree' ? [...treeKinds.flat(), ...cards.children] : kind === 'bridge' ? [...spans.values()].map(b => b.mesh) : kind === 'house' || kind === 'works' ? [...KIND.filter(k => BODY[k][5] === KINDS[kind]).map(k => meshes[k]), ...ruins.filter(r => BODY[r.k][5] === KINDS[kind]).map(r => r.m)] : []);
    for (const [o] of all) if (on.has(o)) o.layers.set(0); else o.layers.disableAll(); paint.only(KINDS[kind] ?? 99);
    if (paint.shows(kind)) { const g = scene.getObjectByName('ground'); if (g) g.visible = true; }                    // what is painted is seen on the globe's ground, which hides for kinds it does not know
  }

  const offs = [bus.on('data', e => { if (e.name === 'sites') census(); if (e.name === 'events') ledger(); if (e.name === 'designs') kinds.clear(); }), bus.on('quality', q => { T = TIER[q]; U.uStand.value = T.house; wood.had = -1; dirty = true; }),
    () => unprobe()];
  const examined = () => probe.register('region', { kinds: ['house', 'works', 'tree', 'field', 'road', 'bridge'], items, mask }); let unprobe = examined(), last = false;
  paint.prepare = layWoods;
  census(); ledger();
  const lamp = new THREE.Vector3(), w1 = new THREE.Vector3(); const began = performance.now(); let plainTowns = false, wasStanding = '';
  /** The lamp of a map maker, top left, leaning towards the sun: the same as `lampDir` in the shaders. */
  function light() {
    const d = rig.focus, L = U.uSunDir.value, n = L.dot(d); w1.copy(rig.up).multiplyScalar(.78).addScaledVector(rig.right, -.72).normalize().multiplyScalar(.8).addScaledVector(L, .55).addScaledVector(d, .72 - .55 * n).normalize(); const day = smooth(-.10, .20, n);
    if (w1.dot(lamp) < .9995 || Math.abs(day - U.uDay.value) > .03) { lamp.copy(w1); U.uLamp.value.copy(w1); U.uDay.value = day; paint.touch(); }
  }

  return {
    update(vw, dt) {
      if (!view.a || !view.land || !tex.ready) { group.visible = false; return; }
      const dist = rig.dist * RADIUS_KM; tick++; group.visible = dist < REACH; if (!group.visible) { if (byUid.size) for (const s of slots) if (s.uid >= 0) release(s); if (plans.size > SPARE) spare(SPARE, 0); if (dirty) fill(); paint.update(view, shot()); return; }
      U.uTime.value = view.time % 3600; U.uNow.value = (performance.now() - began) / 1000;          // the planet's clock may stand still; what fades in must not wait for it
      U.uEyeH.value = view.height_km; U.uPxM.value = 2 * Math.tan(rig.fov * Math.PI / 360) / (view.h * view.dpr) / M;
      { const l = U.uLook.value, r = rig.ground, d = dist * 1000; l.set(rig.focus.x * r - E.x, rig.focus.y * r - E.y, rig.focus.z * r - E.z, smooth(110, 60, d)); }
      // few-pixel things need few triangles; a little slack so the switch does not flutter
      { const far = dist > (plainTowns ? 2.2 : 2.5); if (far !== plainTowns) { plainTowns = far; for (const k of KIND) meshes[k].geometry = pools[k].geos[far ? 1 : 0]; } }
      if (!last && probe.layers.has('globe')) { last = true; unprobe(); unprobe = examined(); }                                          // after the globe, see `mask`
      light(); { const p = U.uPhase.value; if (Math.abs(p - (wood.phase ?? -9)) > .06) { wood.phase = p; paint.touch(); } } choose(dist); recalls = 1; for (const s of byUid.values()) { state(s, dt); if (!!s.standing !== standsUp(s)) dirty = true; }
      if (aside.update(byUid, seen_, U.uLook.value, dist * 1000, dt, ctx.workshop, shot())) paint.touch();
      siteTex.needsUpdate = byUid.size > 0; if (dirty && (shot() || ctx.upload.take(400000))) fill();
      woods(dist); meadow(dist); bridges(dist); smokeMesh.visible = smokePool.n > 0 && dist < T.house / 1000 * 1.4; fallMesh.visible = fallPool.n > 0 && dist < T.house / 1000 * .8; glowMesh.visible = glowPool.n > 0 && view.day < .98;
      paint.update(view, shot());
    },
    pick(ray) {
      const vw = ray.view, d = rig.dist * RADIUS_KM; if (d > 420 || !vw.a) return null;
      const t = vw.a.sites, x = grid.xyz, f = rig.focus, tan = Math.tan(rig.fov * Math.PI / 360); let best = null, bd = 1e9;
      for (let r = 0; r < t.n; r++) {
        const o = r * t.stride, uid = t.rows[o], c = t.rows[o + S.cell] * 3, s = byUid.get(uid); if (x[c] * f.x + x[c + 1] * f.y + x[c + 2] * f.z < .75) continue;
        let up = 0; if (s) { v.copy(s.dir); up = s.up; } else { const q = seatOf(uid); if (q) { v.set(...q.dir); up = q.up; } else v.set(x[c], x[c + 1], x[c + 2]); }
        if (v.dot(E) < 1) continue; v.multiplyScalar(groundRadius(up)).sub(E); const z = -v.dot(rig.back); if (z <= 0) continue;
        const px = v.dot(rig.right) / (z * tan * vw.w / vw.h) * vw.w / 2 + vw.w / 2 + rig.shift.x, py = vw.h / 2 - v.dot(rig.up) / (z * tan) * vw.h / 2 + rig.shift.y;
        const big = s ? Math.min(90, s.radius * M / z / tan * vw.h / 2 * .8) : 0, q = Math.max(0, span3(px - ray.x, py - ray.y) - big); if (q < ray.radius && q < bd) { bd = q; best = uid; }
      }
      return best === null || d < .12 ? null : { kind: 'site', id: best, distance: bd + 2 };                    // people and machines win when they are hit exactly
    },
    warm() { return [[cloth, small], [sample, null]]; },
    ready() { return !group.visible || !dirty && !waiting && source.settled && !laneOf.job && !wood.job && !wood.make && !wood.stale && !wood.missing && (!treesOn || wood.turn === wood.had) && !wild.job && performance.now() > (wood.fresh || 0) && paint.ready; },
    dispose() {
      offs.forEach(f => f()); scene.remove(group); sample.geometry.dispose(); cardKind.dispose(); looks.dispose(); broken.dispose(); sample.material.dispose(); small.dispose(); for (const root of [group, cloth]) root.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); for (const m of stampOf) m.dispose(); for (const k of KIND) for (const g of pools[k].geos) g.dispose(); siteTex.dispose(); paint.uniforms.uPaintOn.value = 0; if (ctx.app.closed) paint.dispose(); paint.scene = null; paint.kinds.clear(); paint.prepare = null; if (ctx.region === api) ctx.region = null;
    }
  };
}
