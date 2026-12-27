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
import { shared } from '../shaders/globe-common.js';
import { LandSource, seats } from '../land/index.js';
import { Probe } from '../probe.js';
import { paintOf } from '../paint.js';
import { hash } from '../land/noise.js';
import { Cleared, homes, CAT, MAX, PAINT, KIND as ALL } from '../town.js';
import { shape, span } from '../props.js';
import { sortOf } from '../machine/compile.js';
import * as G from '../shaders/region.js';
import { soften } from '../shaders/fade.js';

/** Math.hypot, but quick and without leaving anything behind for the garbage collector. */
const span3 = (x, y, z = 0) => Math.sqrt(x * x + y * y + z * z);
const COLS = 12, STEP = 12, SLOTS = 96;
// by quality: towns laid out; metres from the eye where houses are but roofs in the cloth; every tree up to `all`, the last at `far`,
// standing ones up to `stand`, in full up to `full`; room for trees painted and for each kind standing; plants by the wayside
const TIER = [
  { towns: 40, house: 3600, all: 800, stand: 1800, far: 9000, full: 170, trees: 15000, up: 7000, tufts: 700 },
  { towns: 60, house: 4600, all: 1100, stand: 2500, far: 10000, full: 260, trees: 20000, up: 10000, tufts: 1600 },
  { towns: 80, house: 6000, all: 1500, stand: 3400, far: 12000, full: 500, trees: 30000, up: 15000, tufts: 3600 },
  { towns: 96, house: 8000, all: 2000, stand: 4600, far: 15000, full: 900, trees: 40000, up: 20000, tufts: 5200 }];
// how far a shape reaches from its middle and how tall it is (for its shadow; negative: none), seen from above: length along x, along z, what roof (see ROOF_FRAG; -1 none), and which kind it is to the probe
const BODY = {
  hut: [3, 4.6, 7, 7, 2, 1], gable: [4.1, 5.6, 7.2, 9.6, 0, 1], hip: [4.9, 6, 9, 11, 1, 1], store: [3.9, 7.4, 7.6, 9, 1, 1], hall: [7.4, 11, 13, 19.4, 1, 1], shed: [3.8, 3.2, 8, 6.4, 1, 2], mill: [4.6, 6.6, 8.2, 9.2, 0, 2], windmill: [3, 11, 5.4, 5.4, 2, 2],
  furnace: [2.6, 9, 4.8, 4.8, 3, 2], headframe: [2.4, 9, 5, 5, 6, 2], well: [1.2, 1.9, 2.4, 2, 0, 0], stall: [1.7, 2, 3.6, 2.7, 0, 0], stack: [1.5, 1.9, 3.2, 3.2, 4, 0], pile: [1.3, 1, 2.8, 1.5, 6, 0], boat: [1.6, 0, 5.4, 1.5, -1, 0], weir: [1, -1, 1, 4, -1, 2], jetty: [4.5, 0, 9, 2.2, -1, 0], heap: [3.6, 1.9, 8, 8, 5, 0], bush: [1.1, 1.2, 2.2, 2.2, -1, 0] };
const TYPE = { ...PAINT, square: PAINT.yard };
const KIND = ALL.filter(k => BODY[k]);                                      // bridges are built one by one: `span`
const LIGHT = new Set(['stall', 'stack', 'pile', 'boat', 'bush']);          // gone with the people, never a ruin
const FLUE = { hut: [0, 4.6, 0, .8], gable: [1.75, 6.5, -2.2, .9], hip: [0, 7.2, -4.3, 1], hall: [0, 11, 0, 1], furnace: [0, 9.3, -1, 2] };
const KINDS = { house: 1, works: 2, tree: 3, field: 4, road: 5 }, WORN = 5;     // numbers of the kinds that are painted
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), mixf = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const seedOf = (a, b, c = 0) => hash(a | 0, b | 0, c | 0);

/** What moves a machine: 'water' | 'wind' | 'fire' | 'crew', as the workshop has it. */
export const kindOf = sortOf;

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
  return { kind: c.kind, sea: !!c.sea, under, length: c.length, half: wide, foot: half * .86, deck: (c.deck - c.level) * RELIEF, bed, ramps, stone: c.half > 5 || (c.use ?? 0) > .6 };
}

export function create(ctx) {
  const { scene, renderer, data, grid, tex, view, rig, bus } = ctx, sh = shared(ctx), source = ctx.land ||= new LandSource(grid), paint = paintOf(ctx), probe = ctx.probe ||= new Probe();
  const cellKm = grid.cell_km, S = data.S, E = rig.eye, group = new THREE.Group(), cloth = new THREE.Scene(); group.name = 'region'; scene.add(group);
  const lohi = n => { const f = data.manifest.fields.find(x => x.name === n) || { lo: 0, hi: 1 }; return new THREE.Vector2(f.lo, f.hi); };
  let T = TIER[ctx.opts.quality], places = seats(data.sites), tick = 0;
  const shot = () => ctx.app.opts.shot;
  const rows = new Float32Array(SLOTS * COLS * 4), siteTex = new THREE.DataTexture(rows, COLS, SLOTS, THREE.RGBAFormat, THREE.FloatType);
  siteTex.minFilter = siteTex.magFilter = THREE.NearestFilter; siteTex.needsUpdate = true;
  const U = {
    ...tex.uniforms, ...sh.uniforms, ...paint.brush, uRight: { value: rig.right }, uUp: { value: rig.up }, uSite: { value: siteTex }, uEye: { value: rig.eye }, uTime: { value: 0 }, uNow: { value: 0 }, uEyeH: { value: 900 }, uPxM: { value: 1 }, uTemp: { value: lohi('temp') },
    uLook: { value: new THREE.Vector4(0, 0, 0, 0) }, uStand: { value: T.house }, uThin: { value: new THREE.Vector4() }, uLamp: { value: new THREE.Vector3(0, 0, 1) }, uDay: { value: 1 }, uAlone: { value: 0 }
  };
  const stats = { towns: 0, items: 0, trees: 0, standing: 0, squares: 0, rebuilds: 0, treeMs: 0, get paintMs() { return paint.ms; } };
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
      for (const r of src) { if (r[cat + 1] >= room[r[cat] | 0]) continue; const o = n++ * st; for (let j = 0; j < st; j++) this.a[o + j] = r[j]; this.a[o + at] = slot; } this.n = n;
    }
    done(...meshes) { for (const g of this.geos) g.instanceCount = this.n; for (const m of meshes) m.visible = this.n > 0; if (this.n) { this.buf.clearUpdateRanges(); this.buf.addUpdateRange(0, this.n * this.stride); this.buf.needsUpdate = true; } }
  }
  const plane = () => { const p = new THREE.PlaneGeometry(1, 1), g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', p.attributes.position); g.setIndex(p.index); g.instanceCount = 0; return g; };
  const solid = soften(renderer, new THREE.ShaderMaterial({ defines: { OPENS: 1, FADES: 1 }, uniforms: U, vertexShader: G.BUILD_VERT, fragmentShader: G.BUILD_FRAG }));
  const pools = {}, meshes = {};
  for (const k of KIND) { const g = shape(k); pools[k] = new Pool([g, shape(k, true)]); const m = meshes[k] = new THREE.Mesh(g, solid); m.frustumCulled = false; m.renderOrder = 3; m.visible = false; group.add(m); }
  const paintPool = new Pool([plane()], STEP, 1024), streetPool = new Pool([plane()], 16, 512), flatPool = new Pool([plane()], STEP, 1024), glowPool = new Pool([plane()], STEP, 512);
  const paintMesh = make(paintPool.geos[0], G.PAINT_VERT, G.PAINT_FRAG, 1, dye, {}, cloth), streetMesh = make(streetPool.geos[0], G.STREET_VERT, G.STREET_FRAG, 2, dye, {}, cloth);
  const shadeMesh = make(flatPool.geos[0], G.SHADE_VERT, G.SHADE_FRAG, 4, dye, {}, cloth), roofMesh = make(flatPool.geos[0], G.ROOF_VERT, G.ROOF_FRAG, 5, dye, {}, cloth);
  const glowMesh = make(glowPool.geos[0], G.GLOW_VERT, G.GLOW_FRAG, 5, { ...soft, side: THREE.DoubleSide, blending: THREE.AdditiveBlending });
  const puff = new THREE.InstancedBufferGeometry(); { const p = [], ix = []; for (let i = 0; i < 12; i++) { p.push(-1, -1, i, 1, -1, i, 1, 1, i, -1, 1, i); ix.push(i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3); } puff.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); puff.setIndex(ix); puff.instanceCount = 0; }
  const smokePool = new Pool([puff], 16), smokeMesh = make(puff, G.SMOKE_VERT, G.SMOKE_FRAG, 6, { ...soft, side: THREE.DoubleSide });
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
  const plans = new Map();             // uid -> {seat, land: asked for in this land, wait: promise, plan: the finished one, kept until a newer is there}
  /** The plan of a town, or null while it is on its way. Asks again when the land changed; until the answer comes the old one stands. */
  function plan(uid, urgency) {
    let p = plans.get(uid); if (!p) plans.set(uid, p = { seat: places.get(uid), land: null, wait: null, plan: null });
    p.used = tick; if (p.seat === undefined || !source.now) return null;
    if (p.land !== source.now) { const land = p.land = source.now, wait = p.wait = source.town(p.seat, uid, urgency); wait.then(r => { if (p.wait !== wait) return; p.wait = null; if (r && r !== p.plan) { ready(r, uid, land.seat(p.seat)); p.plan = r; } else if (!r) p.plan = null; }); } else if (p.wait) source.town(p.seat, uid, urgency);
    return p.plan;
  }
  /** From a plan to rows for the buffers. The fourth place of each is left for the town's slot. */
  function ready(p, uid, seat) {
    const X = p.X, Z = p.Z; p.at = { dir: new THREE.Vector3(...seat.dir), X: new THREE.Vector3(...X), Z: new THREE.Vector3(...Z), up: seat.up };
    p.by = new Map(); p.flat = []; p.glow = []; p.smoke = []; let i = 0;
    for (const [k, x, z, yaw, size, height, cat, index, seed, up] of p.items) {
      const b = BODY[k], c = cat + (LIGHT.has(k) ? .25 : 0), high = up - seat.up, row = [x, z, yaw, 0, size, height, c, index, seed, high, b[0], b[1]]; i++; let list = p.by.get(k); if (!list) p.by.set(k, list = []); list.push(row);
      const r = Math.max(size, .4), dx = k === 'mill' ? -3 * r : 0; if (b[1] > 0) p.flat.push([x + Math.cos(yaw) * dx, z - Math.sin(yaw) * dx, yaw, 0, b[2] * r, b[3] * r, c, index, seed, b[1] * height, b[4] < 0 ? -1 : b[4] + (b[5] ? 0 : .3), b[0] * r]); if (b[1] > 2.5 && b[5]) p.glow.push(row);
      const f = FLUE[k]; if (f && (k !== 'hut' && k !== 'gable' && k !== 'hip' || seedOf(uid, i, 9) < .42)) p.smoke.push([...row, ...f]);
    }
    p.ground = [[0, 0, seedOf(uid, 5) * 6, 0, 1, 1, 0, 0, seedOf(uid, 6), 1e9, WORN, 0]]; const type = t => typeof t === 'number' ? t : TYPE[t] ?? PAINT.yard;
    for (const [t, x, z, yaw, len, wid, cat, index, seed, , until = 1e9] of [...p.paint].sort((a, b) => order(type(a[0])) - order(type(b[0])))) if (type(t) !== PAINT.street) p.ground.push([x, z, yaw, 0, len, wid, cat, index, seed, until, type(t), type(t) === PAINT.field ? KINDS.field : 0]);
    // streets: a ribbon each. The mitre at a point is as long as it takes for both pieces to keep their width
    p.ways = [];
    for (const st of p.streets || []) {
      const q = st.pts.filter((a, i) => !i || span3(a[0] - st.pts[i - 1][0], a[1] - st.pts[i - 1][1]) > .3), n = q.length, seed = seedOf(uid, p.ways.length, 3); if (n < 2) continue; let s = 0; const side = [];
      for (let i = 0; i < n; i++) { const a = q[Math.max(0, i - 1)], b = q[i], c = q[Math.min(n - 1, i + 1)]; let ux = b[0] - a[0], uz = b[1] - a[1], vx = c[0] - b[0], vz = c[1] - b[1]; const l = span3(ux, uz), m = span3(vx, vz); if (l) { ux /= l; uz /= l; } if (m) { vx /= m; vz /= m; } let nx = -(uz + vz), nz = ux + vx; const k = span3(nx, nz) || 1; nx /= k; nz /= k; const w = l && m ? Math.min(1.8, 1 / Math.max(.3, nx * -vz + nz * vx)) : 1; side.push(nx * w, nz * w); }
      for (let i = 1; i < n; i++) { const a = q[i - 1], b = q[i], l = span3(b[0] - a[0], b[1] - a[1]); p.ways.push([a[0], a[1], b[0], b[1], side[i * 2 - 2], side[i * 2 - 1], side[i * 2], side[i * 2 + 1], 0, st.width, st.cat ?? CAT.home, Math.max(0, b[3] ?? 0), s, s += l, seed, (i === 1 ? 1 : 0) + (i === n - 1 ? 2 : 4 * (1 + Math.max(0, Math.floor(q[i + 1][3] ?? 0))))]); }
    }
    p.cleared = new Cleared(p); p.reach = p.wide || 700;
  }
  const order = t => t === PAINT.field ? 0 : t === PAINT.pit ? 1 : 2;

  // ---- which towns are on screen --------------------------------------------------------------------------------------------
  const slots = Array.from({ length: SLOTS }, (_, i) => ({ slot: i, uid: -1, cell: -1, plan: null, seen: 0, near: 0, dir: new THREE.Vector3(), X: new THREE.Vector3(), Z: new THREE.Vector3(), up: 0, radius: 0, fade: 0, past: [], recalled: -2, ended: null, wind: [0, 0], counts: new Float32Array(8), held: new Float32Array(8), room: new Float32Array(8) }));
  const byUid = new Map(), cand = []; let candN = 0, dirty = false, waiting = false; const REACH = 190;
  const offer = (uid, cell, near, weight, ended) => { const c = cand[candN] ||= {}; c.uid = uid; c.cell = cell; c.near = near; c.rank = near - weight; c.ended = ended; candN++; };
  /** Does anybody live in this cell now? */
  function settled(cell) { const t = view.a.sites; for (let r = 0; r < t.n; r++) if (t.rows[r * t.stride + S.cell] === cell) return true; return false; }
  function choose(dist) {
    candN = 0;
    const reachKm = Math.min(Math.sqrt(2 * RADIUS_KM * (view.height_km + 1.5)) + 6, dist * 1.6 + 12), reach = Math.cos(Math.min(1.2, reachKm / RADIUS_KM)), f = rig.focus, xyz = grid.xyz;
    if (dist < REACH) {
      for (const fr of view.b === view.a ? [view.a] : [view.a, view.b]) {
        const t = fr.sites;
        for (let r = 0; r < t.n; r++) {
          const o = r * t.stride, c = t.rows[o + S.cell] * 3, dot = f.x * xyz[c] + f.y * xyz[c + 1] + f.z * xyz[c + 2];
          if (dot < reach || fr !== view.a && view.a.sites.find(t.rows[o]) >= 0) continue;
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
    const max = Math.min(T.towns, SLOTS); if (candN > max) { cand.length = candN; cand.sort((a, b) => a.rank - b.rank); }
    const n = Math.min(candN, max); waiting = false;
    for (let i = 0; i < n; i++) {
      const c = cand[i]; let s = byUid.get(c.uid); const p = plan(c.uid, 5 + Math.max(0, c.near) * .5), w = plans.get(c.uid); if (w.wait || !source.now) waiting = true;
      if (!p) { if (s) release(s); continue; }
      if (!s) { for (const x of slots) if (x.uid < 0) { s = x; break; } if (!s) continue; s.uid = c.uid; s.fade = shot() ? 1 : 0; s.recalled = -2; byUid.set(c.uid, s); s.plan = null; }
      if (s.plan !== p) {
        s.plan = p; s.cell = c.cell; s.dir.copy(p.at.dir); s.X.copy(p.at.X); s.Z.copy(p.at.Z); s.up = p.at.up; dirty = true;
        const lat = Math.abs(s.dir.z), a = (lat < .5 ? Math.PI : 0) + (seedOf(c.uid, 3) - .5) * 1.4; s.wind[0] = Math.cos(a); s.wind[1] = Math.sin(a);
      }
      s.seen = tick; s.near = c.near; s.ended = c.ended;
    }
    for (const s of slots) if (s.uid >= 0 && s.seen !== tick) release(s);
    if (plans.size > 300) for (const [k, p] of plans) if (tick - p.used > 600) { plans.delete(k); if (plans.size < 220) break; }
    stats.towns = byUid.size;
  }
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
      const n = t.at(r, S['n' + i]) * (f ? m : 1 - m), k = kind(d); works[WORK[k]] += n; if (k === 'fire') ore += n * smelts(d);
    }
    const some = n => n <= 0 ? 0 : Math.pow(n, .58), P = s.plan, now = homes(pop), was = Math.max(now, homes(peak)), live = now > 0 ? now : 0, base = live > 0 ? live : was, share = live > 0 ? was / live : 1, gone = live > 0 ? 0 : 1;
    // counts are kept at their peak when all have gone. For an empty place they are 0 but the shader needs a peak: hold a hair of homes and a huge share
    const cnt = gone ? 1e-3 : 1, shr = gone ? was / 1e-3 : share, farm = byte('farm', c);
    const temp = cellv('temp', c), trend = lut('temp')[view.b.field('temp')[c]] - lut('temp')[view.a.field('temp')[c]];
    let hurt = 0, burnt = 0;
    for (let i = 0; i < harm.length; i++) {
      const e = harm[i], age = view.t - e.t; if (age < -.01 || age > 40) continue;
      if (e.uid !== s.uid) { const x = grid.xyz, d = (x[e.cell * 3] * s.dir.x + x[e.cell * 3 + 1] * s.dir.y + x[e.cell * 3 + 2] * s.dir.z); if (d < Math.cos(cellKm * 1.6 / RADIUS_KM) || e.uid >= 0) continue; }
      hurt = Math.max(hurt, HARM[e.kind] * (.4 + .6 * e.mag) * Math.exp(-age / 7)); burnt = Math.max(burnt, (BURN[e.kind] || 0) * Math.exp(-age / 9));
    }
    const meals = Math.max(Math.exp(-((view.hour - 7.2) ** 2) / 1.6), Math.exp(-((view.hour - 18.4) ** 2) / 3));                 // hearths are fed in the morning and for the evening meal
    s.fade = Math.min(1, s.fade + dt * 1.6); s.radius = P.far ? P.far[Math.min(MAX.home, Math.round(gone ? was * .6 : now))] : 60 + 12 * Math.sqrt(now); s.pop = pop; sh.folkColor(one(S.folk), rgb);
    const R = groundRadius(s.up), w = (i, x, y, z, ww) => { const k = o + i * 4; rows[k] = x; rows[k + 1] = y; rows[k + 2] = z; rows[k + 3] = ww; }, hx = Math.fround(s.dir.x), hy = Math.fround(s.dir.y), hz = Math.fround(s.dir.z), ruinWorks = gone ? .35 : 1, room = k => P.works[k]?.length ?? 0;
    w(0, s.dir.x * R - E.x, s.dir.y * R - E.y, s.dir.z * R - E.z, s.fade); w(1, s.X.x, s.X.y, s.X.z, s.up); w(2, s.dir.x, s.dir.y, s.dir.z, smooth(0, 8, base) * (s.ended ? 1 - .7 * clamp((view.t - s.ended.end) / 240, 0, 1) : 1));
    w(3, base * cnt, Math.min(MAX.store, base / 12 * (.5 + .5 * fed)) * cnt, Math.min(room(2), some(works[0])) * ruinWorks, Math.min(room(3), some(works[1])) * ruinWorks);
    w(4, Math.min(room(4), some(works[2])), Math.min(room(5), some(works[3])), Math.min(MAX.field, pop * .30 * (.35 + 1.1 * farm) * (.6 + .4 * fed) + (P.eaten?.[Math.round(now)] || 0)), P.pit ? Math.min(3, .75 * Math.pow(ore, .45)) : 0);
    w(5, rgb[0], rgb[1], rgb[2], warm * (.55 + .45 * fed) * (gone ? 0 : 1));
    w(6, shr, s.ended ? clamp((view.t - s.ended.end) / 240, 0, 1) : 0, wealth, (.34 + .66 * smooth(17, 0, temp)) * (.62 + .38 * meals) * warm * (gone ? 0 : 1));
    w(7, temp, trend, byte('snow', c), s.radius); w(8, fed, byte('moist', c), hurt, burnt); w(9, s.wind[0], s.wind[1], byte('ash', c) + byte('dirt', c) * .4, 0); w(10, hx, hy, hz, 0); w(11, s.dir.x - hx, s.dir.y - hy, s.dir.z - hz, 0);
    for (let i = 0; i < 8; i++) { s.counts[i] = rows[o + 12 + i]; s.held[i] = s.counts[i] * Math.max(1, shr); if (rows[o + 12 + i] * shr > s.room[i]) dirty = true; }        // more of something than was sent to the GPU: send again, with room to spare
    // the cloth is painted again when something on it would look different
    let off = Math.abs(rows[o + 3] - was_[o + 3]) * 3; for (let i = 12; i < 40; i++) if (i !== 27) off = Math.max(off, Math.abs(rows[o + i] - was_[o + i]) / (i === 24 || i === 28 || i === 31 ? 4 : i < 20 ? 1 : .3)); if (off > .04) { was_.set(rows.subarray(o, o + COLS * 4), o); paint.touch(); }
  }

  // ---- filling the buffers ----------------------------------------------------------------------------------------------------------
  function fill() {
    dirty = false; stats.rebuilds++; const all = [paintPool, streetPool, flatPool, glowPool, smokePool]; for (const k of KIND) pools[k].n = 0; for (const p of all) p.n = 0; stats.items = 0;
    for (const s of slots) if (s.uid >= 0 && s.plan) {
      for (let i = 0, o = s.slot * COLS * 4; i < 8; i++) s.room[i] = rows[o + 12 + i] * Math.max(1, rows[o + 24]) * 1.3 + 5; const P = s.plan, r = s.room;
      if (s.near < T.house / 1000 * 1.3 + 3) { for (const [k, src] of P.by) pools[k].put(src, s.slot, r, 6); smokePool.put(P.smoke, s.slot, r, 6); }
      paintPool.put(P.ground, s.slot, r, 6); streetPool.put(P.ways, s.slot, r, 10, 8); flatPool.put(P.flat, s.slot, r, 6); glowPool.put(P.glow, s.slot, r, 6); s.standing = s.near < T.house / 1000 * 1.3 + 3;
    }
    for (const k of KIND) { pools[k].done(meshes[k]); stats.items += pools[k].n; } paintPool.done(paintMesh); streetPool.done(streetMesh); flatPool.done(shadeMesh, roofMesh); glowPool.done(glowMesh); smokePool.done(smokeMesh); paint.touch();
  }

  // ---- woods -------------------------------------------------------------------------------------------------------------------------------
  // Every place where a tree can stand comes from the land module, in squares some 900 m wide, each a list in the order of leaving out.
  // From these a list for the GPU is gathered, a little in each picture: what is in view and near enough to show.
  const SQ = 512, squares = new Map(), v = new THREE.Vector3(), O = new Float64Array(3), up2 = [0, 0, 0];
  const wood = { sets: [0, 1].map(() => ({ at: new THREE.Vector3(), n: 0, near: [0, 0], far: [0, 0] })), live: 0, job: null, eye: new THREE.Vector3(9, 9, 9), back: new THREE.Vector3(), key: '', list: [], missing: 0, cap: 0, up: 0, dist: 0, thin: 1, all: 0 };
  const treeOwn = { uAt: { value: new THREE.Vector3() }, uAtC: { value: new THREE.Vector3() } }, flatGeo = plane(), crowns = make(flatGeo, G.STAMP_VERT, G.STAMP_FRAG, 7, { ...dye, defines: { CROWN: 1 } }, treeOwn, cloth), shades = make(flatGeo, G.STAMP_VERT, G.STAMP_FRAG, 6, dye, treeOwn, cloth);
  const treeKinds = ['broad', 'conifer'].map((name, i) => { const own = { ...treeOwn, uWild: { value: 0 }, uWildAt: { value: new THREE.Vector4() }, uTall: { value: i ? 8.6 : 7.4 } }, full = make(shape(name), G.TREE_VERT, G.TREE_FRAG, 3, {}, own), plain = new THREE.Mesh(shape(name, true), full.material); plain.frustumCulled = false; plain.renderOrder = 3; plain.visible = false; group.add(plain); return { full, plain }; });
  const stamps = [null, null], standing = [[null, null], [null, null]], fresh = n => new THREE.InstancedInterleavedBuffer(new Float32Array(n * 8), 8).setUsage(THREE.DynamicDrawUsage);
  function roomForTrees() { if (wood.cap === T.trees && wood.up === T.up) return; wood.cap = T.trees; wood.up = T.up; wood.job = null; wood.key = ''; for (const i of [0, 1]) { stamps[i] = fresh(T.trees); standing[i] = [fresh(T.up), fresh(T.up)]; wood.sets[i].n = 0; wood.sets[i].near = [0, 0]; wood.sets[i].far = [0, 0]; } showTrees(0); }
  const bindTrees = (g, buf, from) => { g.setAttribute('aT', new THREE.InterleavedBufferAttribute(buf, 4, from * 8)); g.setAttribute('aU', new THREE.InterleavedBufferAttribute(buf, 4, from * 8 + 4)); g._maxInstanceCount = undefined; };
  function showTrees(i) {
    wood.live = i; const s = wood.sets[i]; bindTrees(flatGeo, stamps[i], 0); flatGeo.instanceCount = s.n;
    treeKinds.forEach((k, q) => { bindTrees(k.full.geometry, standing[i][q], 0); k.full.geometry.instanceCount = s.near[q]; bindTrees(k.plain.geometry, standing[i][q], wood.up - s.far[q]); k.plain.geometry.instanceCount = s.far[q]; });
    stats.trees = s.n; stats.standing = s.near[0] + s.near[1] + s.far[0] + s.far[1]; paint.touch();
  }
  const cone = { tx: 0, ty: 0 };
  /** Is the spot p (unit vector, metres up) in the picture, give or take `room` metres? */
  function inView(x, y, z, up, room, most) {
    const r = 1 + up * RELIEF * M, X = (x * r - E.x) / M, Y = (y * r - E.y) / M, Z = (z * r - E.z) / M; if (X * X + Y * Y + Z * Z > most * most) return false;
    const { right: a, up: b, back: c } = rig, d = -(X * c.x + Y * c.y + Z * c.z), w = Math.max(d, 0); room += w * .06; return d > -room && Math.abs(X * a.x + Y * a.y + Z * a.z) < w * cone.tx + room && Math.abs(X * b.x + Y * b.y + Z * b.z) < w * cone.ty + room;
  }
  /** Which squares of trees are in the picture; asks for those that are not here yet. */
  function look(dist) {
    const L = wood.list; L.length = 0; wood.missing = 0; const step = 620, reach = Math.min(T.far, dist * 1000 * (.6 + 6 * Math.sin(rig.tilt()) ** 2) + 1000), n = Math.ceil(reach / step), Y = rig.focus, X = rig.right, up = Math.max(0, ctx.surface.metres(Y)), seen = tick; v.crossVectors(X, Y);
    for (let j = -n; j <= n; j++) for (let i = -n; i <= n; i++) {
      const a = i * step * M, b = j * step * M; let x = Y.x + X.x * a + v.x * b, y = Y.y + X.y * a + v.y * b, z = Y.z + X.z * a + v.z * b; const l = 1 / Math.sqrt(x * x + y * y + z * z); x *= l; y *= l; z *= l; if (!inView(x, y, z, up, 700 + dist * 60, T.far + 700)) continue;
      const fc = faceCoords(x, y, z), qi = clamp(Math.floor((fc.a + 1) / 2 * SQ), 0, SQ - 1), qj = clamp(Math.floor((fc.b + 1) / 2 * SQ), 0, SQ - 1), key = (fc.f * SQ + qj) * SQ + qi; let s = squares.get(key); if (s?.seen === seen) continue;
      if (!s) { s = { key, f: fc.f, i: qi, j: qj, t: null, wait: null, land: null, dir: new Float64Array(3), road: null, roadAt: -1, towns: '' }; dirs(s.f, (qi + .5) / SQ * 2 - 1, (qj + .5) / SQ * 2 - 1, s.dir); squares.set(key, s); }
      s.seen = seen; const r = 1 + up * RELIEF * M; s.away = span3(s.dir[0] * r - E.x, s.dir[1] * r - E.y, s.dir[2] * r - E.z) / M; L.push(s);
    }
    L.sort((a, b) => a.away - b.away);
    for (const s of L) {
      if (s.land !== source.now) { s.land = source.now; const w = s.wait = source.trees(s.f, 9, s.i, s.j, 12 + s.away / 400); w.then(t => { if (s.wait !== w) return; s.wait = null; if (t && t !== s.t) { s.t = t; s.v = (s.v || 0) + 1; } }); }
      if (s.wait) wood.missing++;
    }
    for (const [k, s] of squares) if (s.seen !== seen && (s.wait || squares.size > 160)) { if (s.wait) source.forget(s.wait); squares.delete(k); if (squares.size < 120 && !s.wait) break; }
    stats.squares = L.length;
  }
  /** Which small boxes of a square a road runs through: a tree there would stand in it. */
  function roadsIn(s) {
    const V = ctx.roads?.version ?? 0; if (s.roadAt === V) return s.road; s.roadAt = V; const set = s.road = new Set(), [cx, cy, cz] = s.dir; if (!ctx.roads) return set;
    ctx.roads.each(r => { const w = r.way, D = w.dir; let near = 0; for (let i = 0; i < w.n; i++) {
      const o = i * 3, dx = D[o] - cx, dy = D[o + 1] - cy, dz = D[o + 2] - cz, d = dx * dx + dy * dy + dz * dz; if (i && (d < (750 * M) ** 2 || near)) { const ex = D[o] - D[o - 3], ey = D[o + 1] - D[o - 2], ez = D[o + 2] - D[o - 1], k = Math.ceil(span3(ex, ey, ez) / M / 4); if (k < 300) for (let q = 0; q <= k; q++) { const t = q / k - 1; mark(set, D[o] + ex * t, D[o + 1] + ey * t, D[o + 2] + ez * t); } } near = d < (750 * M) ** 2; } });
    return set;
  }
  const BOX = 6 * M, box = (x, y, z) => (Math.floor(x / BOX) + 60000) * 1.44e10 + (Math.floor(y / BOX) + 60000) * 1.2e5 + Math.floor(z / BOX) + 60000;
  const mark = (set, x, y, z) => { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) set.add(box(x + a * BOX * .7, y + b * BOX * .7, z + c * BOX * .7)); };
  const tree = (a, o, x, y, z, up, size, least, rank, born) => { a[o] = x; a[o + 1] = y; a[o + 2] = z; a[o + 3] = up; a[o + 4] = size; a[o + 5] = least; a[o + 6] = rank; a[o + 7] = born; };
  function* gather(dist) {
    const J = 1 - wood.live, set = wood.sets[J], A = stamps[J].array, B = standing[J], fa = view.a.field('forest'), fb = view.b.field('forest'), at = set.at.copy(rig.focus), room = 25 + dist * 110; let n = 0, total = 0, work = 0; const up3 = [0, 0], near = [0, 0], far = [0, 0], towns = [];
    for (const s of wood.list.slice()) {
      const t = s.t; if (!t) continue; if (s.born === undefined) { s.born = shot() ? -99 : U.uNow.value + .2; if (!shot()) wood.fresh = performance.now() + 1500; } const share = (wood.all * 1.1 / Math.max(1, s.away - 660)) ** 2, most = Math.min(t.n, Math.ceil(t.n * Math.min(1, share * G.SPREAD) + 1)), road = roadsIn(s); towns.length = 0; for (const q of slots) if (q.uid >= 0 && q.plan && span3(q.dir.x - s.dir[0], q.dir.y - s.dir[1], q.dir.z - s.dir[2]) < (q.plan.reach + 700) * M) towns.push(q); yield;
      for (let k = 0; k < most; k++) {
        if ((++work & 63) === 0) yield; const o3 = k * 3, x = t.dir[o3], y = t.dir[o3 + 1], z = t.dir[o3 + 2], least = t.least[k], up = t.up[k]; if (!inView(x, y, z, up, room, T.far)) continue; const h = 1 + up * RELIEF * M, away = span3(x * h - E.x, y * h - E.y, z * h - E.z) / M; if (k / t.n > (wood.all * 1.13 / away) ** 2 * G.SPREAD) continue;      // too late in the list to be seen from here
        if (Math.max(grid.sample(fa, x, y, z), grid.sample(fb, x, y, z)) / 255 + .01 < least || road.size && road.has(box(x, y, z))) continue; let off = false; const id = t.id[k], side = 32768, i = id % side, j = Math.floor(id / side) % side, needle = Math.abs(z) * 1.25 + up / 3800 + (seedOf(i >> 5, j >> 5, 7) - .5) * .5 + (seedOf(i, j, 9) - .5) * .22 > .62 ? 1 : 0, big = t.size[k] ** 2 * (3 - 2 * t.size[k]), crown = 1 + (needle ? .24 * mixf(7, 20, big) : .4 * mixf(6, 16.5, big));
        for (const q of towns) { const dx = (x - q.dir.x) / M, dy = (y - q.dir.y) / M, dz = (z - q.dir.z) / M, a = dx * q.X.x + dy * q.X.y + dz * q.X.z, b = dx * q.Z.x + dy * q.Z.y + dz * q.Z.z, R = q.plan.reach + 8; const d2 = a * a + b * b; if (d2 < R * R && (d2 < (q.radius * 1.5) ** 2 && seedOf(t.id[k], 77) > .10 + .9 * smooth(q.radius * .75, q.radius * 1.5, Math.sqrt(d2)) || q.plan.cleared.at(a, b, q.held, crown, q.counts[0]))) { off = true; break; } } if (off) continue;
        const rank = k / t.n - 2 * needle;
        total++; if (n < T.trees) tree(A, n++ * 8, x - at.x, y - at.y, z - at.z, up, t.size[k], least, rank, s.born);
        if (away < Math.min(T.stand * 1.05, wood.all * 1.8 / Math.sqrt(k / t.n + .001)) && up3[needle]++ < T.up) tree(B[needle].array, (away < T.full ? near[needle]++ : T.up - 1 - far[needle]++) * 8, x - at.x, y - at.y, z - at.z, up, t.size[k], least, rank, s.born);
      }
    }
    { const full = Math.max(total / T.trees, up3[0] / T.up, up3[1] / T.up); const thin = full > .88 || wood.thin < 1 ? clamp(wood.thin * Math.sqrt(.88 / Math.max(full, .1)), .2, 1) : wood.thin; wood.again = Math.abs(thin - wood.thin) > .008; if (wood.again) wood.thin = thin; } set.n = n; set.near = near; set.far = far; const send = (b, from, k) => { if (k) b.addUpdateRange(from * 8, k * 8); }, all = [stamps[J], ...B]; for (const b of all) b.clearUpdateRanges(); send(stamps[J], 0, n); for (const q of [0, 1]) { send(B[q], 0, near[q]); send(B[q], T.up - far[q], far[q]); } for (const b of all) if (b.updateRanges.length) b.needsUpdate = true; showTrees(J); stats.thin = wood.thin; stats.wanted = total; stats.up = up3.join();
  }
  let clearKey = '', treesOn = false;
  function woods(dist) {
    { const aim = T.all * wood.thin; wood.all = !wood.all || shot() ? aim : wood.all + clamp(aim - wood.all, -aim * .02, aim * .02); } U.uThin.value.set(wood.all, T.far, T.stand * .62, T.stand); const on = dist * 1000 < T.far * 1.15 && !!source.now, set = wood.sets[wood.live]; if (!on) { wood.job = null; wood.key = ''; treesOn = false; for (const k of treeKinds) k.full.visible = k.plain.visible = false; return; }
    cone.ty = Math.tan(rig.fov * Math.PI / 360) * (1.02 + 2 * Math.max(Math.abs(rig.shift.y) / view.h, Math.abs(rig.shift.x) / view.w)); cone.tx = cone.ty * view.w / view.h; const moved = span3(E.x - wood.eye.x, E.y - wood.eye.y, E.z - wood.eye.z) / M;
    if (tick % 5 === 0 || shot() || moved > dist * 200) look(dist);
    if (tick % 20 === 0 || !clearKey || shot()) { clearKey = `${ctx.roads?.version}`; for (const s of slots) if (s.uid >= 0 && s.near < 14) clearKey += `|${s.uid}:${s.plan?.v}:${Array.from(s.held, x => Math.ceil(x)).join()}:${Math.ceil(s.counts[0])}`; }
    let k = wood.now; if (tick % 5 === 0 || shot() || !k) { k = `${view.a.i}|${view.b.i}|${clearKey}|${T.all * wood.thin}`; for (const s of wood.list) if (s.t) k += '|' + s.key + ':' + s.v; wood.now = k; }
    if (!wood.job && (k !== wood.key && (shot() || ctx.app.headSpeed < 3 || moved > dist * 60) || moved > dist * 60 || rig.back.dot(wood.back) < .9985 || Math.abs(Math.log(dist / (wood.dist || 1))) > .12)) { wood.key = k; wood.eye.copy(E); wood.back.copy(rig.back); wood.dist = dist; wood.job = gather(dist); wood.again = false; }
    if (wood.job) { const t0 = performance.now(), until = t0 + (shot() ? 1e9 : ctx.app.phone ? 2.2 : 2.5); do if (wood.job.next().done) { wood.job = null; break; } while (performance.now() < until); stats.treeMs = Math.max(stats.treeMs * .98, performance.now() - t0); }
    const s = wood.sets[wood.live], a = treeOwn.uAt.value; a.set(s.at.x - E.x, s.at.y - E.y, s.at.z - E.z); treesOn = s.n > 0; treeKinds.forEach((k, q) => { k.full.visible = s.near[q] > 0; k.plain.visible = s.far[q] > 0; });
    if (performance.now() < (wood.fresh || 0) || Math.abs(view.t - (wood.t ?? -9)) > .3) { wood.t = view.t; paint.touch(); }
  }

  // ---- grass and stones by the wayside, within some 100 m ----------------------------------------------------------------------------------------
  const wild = { at: new THREE.Vector3(9, 9, 9), job: null, n: [0, 0], land: null, key: '' }, wildKinds = ['tuft', 'rock'].map(name => { const own = { uAt: { value: new THREE.Vector3() }, uWild: { value: 1 }, uWildAt: { value: new THREE.Vector4() }, uTall: { value: .8 } }; return { own, mesh: make(shape(name), G.TREE_VERT, G.TREE_FRAG, 3, { side: THREE.DoubleSide }, own), buf: null, next: null }; });
  function* sow() {
    const c = rig.focus, land = source.now, R = 105 * Math.sqrt(T.tufts / 1600) ** .5, step = Math.sqrt(Math.PI * (R * 1.25) ** 2 / T.tufts), cells = Math.round(RADIUS_KM * 1000 * Math.PI / 2 / step), { f, a, b } = faceCoords(c.x, c.y, c.z), i0 = Math.floor((a + 1) / 2 * cells), j0 = Math.floor((b + 1) / 2 * cells), h = Math.ceil(R * 1.25 / step), at = c.clone(), n = [0, 0]; for (const k of wildKinds) k.next = fresh(T.tufts); const W = { kind: '', bank: 0, half: 0, level: 0, reach: -1, u: 0, dir: new Float64Array(3), height: 0 };
    for (let j = -h; j <= h; j++) for (let i = -h; i <= h; i++) {
      if (i * i + j * j > h * h) continue; const I = i0 + i, J = j0 + j, s1 = seedOf(I, J, f + 1), s2 = seedOf(I, J, f + 11), s3 = seedOf(I, J, f + 21); dirs(f, (I + s1) / cells * 2 - 1, (J + s2) / cells * 2 - 1, O); land.water(O[0], O[1], O[2], W); yield; if (W.kind || W.bank < 1.2) continue; const k = s3 < .02 ? 1 : 0; if (n[k] >= T.tufts) continue; let off = false;
      for (const q of slots) if (q.uid >= 0 && q.plan) { const dx = (O[0] - q.dir.x) / M, dy = (O[1] - q.dir.y) / M, dz = (O[2] - q.dir.z) / M, a = dx * q.X.x + dy * q.X.y + dz * q.X.z, b = dx * q.Z.x + dy * q.Z.y + dz * q.Z.z; if (a * a + b * b < q.plan.reach ** 2 && q.plan.cleared.at(a, b, q.held, 0, q.counts[0])) { off = true; break; } } if (off) continue;
      const A = wildKinds[k].next.array, o = n[k]++ * 8; A[o] = O[0] - at.x; A[o + 1] = O[1] - at.y; A[o + 2] = O[2] - at.z; A[o + 3] = W.height; A[o + 4] = seedOf(I, J, 31); A[o + 5] = seedOf(I, J, 41); A[o + 6] = 0;
    }
    wildKinds.forEach((k, i) => { k.mesh.geometry.dispose(); k.buf = k.next; bindTrees(k.mesh.geometry, k.buf, 0); k.mesh.geometry.instanceCount = n[i]; }); wild.at.copy(at); wild.n = n; wild.R = R; wild.land = land;
  }
  function meadow(dist) {
    const close = smooth(.42, .2, dist); if (!close || !source.now) { for (const k of wildKinds) k.mesh.visible = false; wild.job = null; return; } const moved = wild.at.distanceTo(rig.focus) / M;
    if (!wild.job && (moved > 16 || wild.land !== source.now || wild.key !== clearKey)) { wild.key = clearKey; wild.job = sow(); }
    if (wild.job) { const until = performance.now() + (shot() ? 1e9 : 1.4); do if (wild.job.next().done) { wild.job = null; break; } while (performance.now() < until); }
    wildKinds.forEach((k, i) => { k.mesh.visible = wild.n[i] > 0 && wild.land !== null; const a = wild.at; k.own.uAt.value.set(a.x - E.x, a.y - E.y, a.z - E.z); k.own.uWildAt.value.set(rig.focus.x * rig.ground - E.x, rig.focus.y * rig.ground - E.y, rig.focus.z * rig.ground - E.z, wild.R * M * (.3 + .7 * close)); });
  }

  // ---- bridges and landings: one mesh each, built when it comes near ------------------------------------------------------------------------------------
  const bridgeKind = own => soften(renderer, new THREE.ShaderMaterial({ uniforms: { ...U, ...own }, vertexShader: G.SPAN_VERT, fragmentShader: G.BUILD_FRAG, defines: { FADES: 1 }, side: THREE.DoubleSide }));
  const sample = new THREE.Mesh(new THREE.BufferGeometry(), bridgeKind({})), small = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false });      // only to have their shaders built ahead
  const spans = new Map(); let spansAt = -1, spansLand = null;
  /** A way over the sea needs a landing at both its ends, straight on from where the road stops. */
  function landings(id, c, list) {
    let w = null; ctx.roads.each(r => { if (!w && r.way.crossings.some(q => q.id === id)) w = r.way; }); if (!w) return; const g = w.crossings.find(q => q.id === id); let a = 0; while (a < w.n - 1 && w.s[a] < g.s - .01) a++; let b = a; while (b < w.n - 1 && w.s[b] < g.s + g.length - .01) b++;
    for (const [i, j, k] of [[a, a - 1, id], [b, b + 1, id + '>']]) { if (j < 0 || j >= w.n) continue; const D = w.dir, x = D[i * 3] - D[j * 3], y = D[i * 3 + 1] - D[j * 3 + 1], z = D[i * 3 + 2] - D[j * 3 + 2], l = span3(x, y, z); if (l > 0) list.push([k, { ...c, id: k, show: c.show, place: D.slice(i * 3, i * 3 + 3), dir: [x / l, y / l, z / l], back: Math.min(16, l / M), length: 0 }]); }
  }
  function bridges(dist) {
    const all = ctx.roads?.crossings, near = T.house * 1.3; if (!all || dist * 1000 > near) { for (const b of spans.values()) b.mesh.visible = false; return; }
    if (spansAt !== ctx.roads.version || spansLand !== source.now || tick % 15 === 0) {
      spansAt = ctx.roads.version; if (spansLand !== source.now) { spansLand = source.now; for (const b of spans.values()) b.old = true; } let built = 0; const list = []; for (const [id, c] of all) { if (c.kind === 'ford') continue; if (c.sea) landings(id, c, list); else list.push([id, c]); } const there = new Set(list.map(e => e[0]));
      for (const [id, c] of list) { const [x, y, z] = c.place, away = span3(x - E.x, y - E.y, z - E.z) / M; let b = spans.get(id); if (away > near * 1.2 || b && !b.old && b.version === c.deck + c.length || !shot() && built) continue; built++; if (b) { group.remove(b.mesh); b.mesh.geometry.dispose(); b.mesh.material.dispose(); }
        const Y = new THREE.Vector3(x, y, z), X = new THREE.Vector3(...c.dir); X.addScaledVector(Y, -X.dot(Y)).normalize(); const Z = new THREE.Vector3().crossVectors(X, Y), ways = [], g = (ctx.roads.each(r => { if (r.way.crossings.some(q => q.id === id)) ways.push(r.way); }), span(spec(c, X, Y, Z, source.now, ways, ctx.roads.half?.(c.use ?? .5) ?? 2))), own = { uAt: { value: new THREE.Vector3() }, uX: { value: X }, uY: { value: Y }, uZ: { value: Z }, uDye: { value: new THREE.Vector3(.7, .4, .28) }, uKind: { value: new THREE.Vector4(seedOf(c.reach ?? 1, (c.u ?? 0) * 1e4), .5, 0, 10) } };
        const mesh = new THREE.Mesh(g, bridgeKind(own)); mesh.frustumCulled = false; mesh.renderOrder = 3; mesh.visible = false; group.add(mesh); if (masked !== null && masked !== 'bridge') mesh.layers.disableAll(); spans.set(id, { id, c, mesh, own, up: c.level, version: c.deck + c.length, cell: grid.locate(x, y, z), old: false });
      }
      for (const [id, b] of spans) if (!there.has(id) || span3(b.c.place[0] - E.x, b.c.place[1] - E.y, b.c.place[2] - E.z) / M > near * 2) { group.remove(b.mesh); b.mesh.geometry.dispose(); b.mesh.material.dispose(); spans.delete(id); }
    }
    for (const b of spans.values()) { const p = b.c.place, r = 1 + b.up * RELIEF * M; b.own.uAt.value.set(p[0] * r - E.x, p[1] * r - E.y, p[2] * r - E.z); b.own.uKind.value.z = byte('snow', b.cell); b.mesh.visible = !(b.c.show < .3) && b.own.uAt.value.length() / M < near * 1.3; }
  }
  // ---- for others ----------------------------------------------------------------------------------------------------------------------------
  const seatOf = uid => { const n = places.get(uid); return n === undefined || !source.now ? null : source.now.seat(n); };
  const api = ctx.region = {
    stats, kindOf, source,
    town: uid => { const s = byUid.get(uid); return s?.plan && s.radius > 0 ? s : null; },
    /** Is the town laid out for the land as it lies now? Until then it stands as it stood before. */
    settled: uid => { const p = plans.get(uid); return !p || !p.wait && p.land === source.now; },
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
    if (kind === 'house' || kind === 'works') for (const s of byUid.values()) { const o = s.slot * COLS * 4; if (!(rows[o + 3] > 0)) continue; s.plan.items.forEach((t, i) => { const [k, x, z, yaw, size, height, cat, index, seed, up] = t, b = BODY[k]; if (b[5] !== KINDS[kind]) return; it.alpha = stands(o, cat, index) * rows[o + 3]; if (it.alpha < .02) return; put(s, x, z, up, yaw); if (it.up > 0) it.up = Math.max(0, it.up - (k === 'mill' ? 1.5 : 1) * height - .12 * b[0] * Math.max(size, .4) * RELIEF); else if (k === 'mill') it.up = Math.min(0, it.up + .6); it.what = k;      // the walls go on below the floor, down into the ground, as in BUILD_VERT; and a mill is dug into the bank, up to .6 m of its wall in the earth
      it.id = `${s.uid}:${i}`; it.size[0] = b[2] * (k === 'weir' ? size : Math.max(size, .4)); it.size[1] = b[1] * height; it.size[2] = b[3] * (k === 'weir' ? 1 : size); if (it.size[1] <= 0) it.size[1] = 1.3; visit(it); }); }
    if (kind === 'field') for (const s of byUid.values()) { const o = s.slot * COLS * 4; s.plan.ground.forEach((g, i) => { if (g[10] !== PAINT.field) return; it.alpha = stands(o, g[6], g[7]) * rows[o + 3] * (1 - clamp(rows[o + 12] - g[9], 0, 1)); if (it.alpha < .02) return; put(s, g[0], g[1], null, g[2]); it.what = 'field'; it.id = `${s.uid}:f${g[7]}`; it.size[0] = g[4]; it.size[1] = 0; it.size[2] = g[5]; visit(it); }); }
    if (kind === 'road') for (const s of byUid.values()) { const o = s.slot * COLS * 4; s.plan.ways.forEach((g, i) => { it.alpha = stands(o, g[10], g[11]) * rows[o + 3]; if (it.alpha < .02) return; put(s, (g[0] + g[2]) / 2, (g[1] + g[3]) / 2, null, Math.atan2(-(g[3] - g[1]), g[2] - g[0])); it.what = 'street'; it.id = `${s.uid}:s${i}`; it.size[0] = g[13] - g[12]; it.size[1] = 0; it.size[2] = g[9]; visit(it); }); }
    if (kind === 'tree' && treesOn) { const s = wood.sets[wood.live], A = stamps[wood.live].array; for (let i = 0; i < s.n; i++) {
      const o = i * 8, x = A[o] + s.at.x, y = A[o + 1] + s.at.y, z = A[o + 2] + s.at.z, needle = A[o + 6] < -.5, rank = A[o + 6] + (needle ? 2 : 0), f = mixf(grid.sample(view.a.field('forest'), x, y, z), grid.sample(view.b.field('forest'), x, y, z), view.mix) / 255, vis = smooth(0, .035, f - A[o + 5]); if (vis < .02) continue; it.dir.set(x, y, z); const r = groundRadius(A[o + 3]), d = span3(x * r - E.x, y * r - E.y, z * r - E.z) / M;
      it.alpha = smooth(1, G.SPREAD, (wood.all / d) ** 2 * G.SPREAD / Math.max(rank, .001)) * (1 - smooth(T.far * .62, T.far, d)); if (it.alpha < .02) continue; const q = A[o + 4], h = mixf(needle ? 7 : 6, needle ? 18 : 16.5, q * q * (3 - 2 * q)) * mixf(.35, 1, vis); it.up = (A[o + 3] - Math.max(0, ctx.surface.metres(it.dir))) * RELIEF; it.what = needle ? 'conifer' : 'broad'; it.id = 't' + Math.round((x + 1) / M / 2) + ',' + Math.round((y + 1) / M / 2) + ',' + Math.round((z + 1) / M / 2); it.yaw = 0; it.size[0] = it.size[2] = h * (needle ? .48 : .8); it.size[1] = h; visit(it); } }
    if (kind === 'bridge') for (const b of spans.values()) { if (!b.mesh.visible) continue; const d = b.own.uAt.value.length() / M; it.alpha = 1 - smooth(T.house * .8, T.house * 1.25, d); if (it.alpha < .02) continue; if (b.c.kind === 'ferry' && !b.c.sea) {                     // two landings and nothing between them
      it.what = 'ferry'; it.yaw = yawOf(b.c); it.size[0] = 12; it.size[1] = 1.2; it.size[2] = (ctx.roads?.half?.(b.c.use ?? .5) ?? 2) * 2 + .7; it.up = 0; for (const e of [-1, 1]) { it.dir.set(...b.c.place); for (let k = 0; k < 3; k++) it.dir.setComponent(k, it.dir.getComponent(k) + e * b.c.dir[k] * b.c.length / 2 * M); it.dir.normalize(); it.id = b.id + (e < 0 ? '<' : '>'); visit(it); } continue; }
      it.dir.set(...b.c.place); it.up = (b.c.deck - Math.max(0, ctx.surface.metres(it.dir))) * RELIEF; it.what = b.c.kind; it.id = b.id; it.yaw = yawOf(b.c); it.size[0] = b.c.length; it.size[1] = 1.2; it.size[2] = (ctx.roads?.half?.(b.c.use ?? .5) ?? 2) * 2 + .7; visit(it); }
  }
  const yawOf = c => { const [x, y, z] = c.place, [a, b, d] = c.dir, l = Math.sqrt(x * x + y * y) || 1; return Math.atan2((-y * a + x * b) / l, (-z * x * a - z * y * b + l * l * d) / l); };
  /** One kind alone. Meshes that are hidden now come back at the next update. */
  function mask(kind) {
    masked = kind; U.uAlone.value = kind === null ? 0 : 1; const all = new Map(); group.traverse(o => { if (o.isMesh) all.set(o, true); });
    if (kind === null) { for (const [o] of all) if (o.layers.mask === 0) o.layers.set(0); paint.only(null); return; }
    const on = new Set(kind === 'tree' ? treeKinds.flatMap(k => [k.full, k.plain]) : kind === 'bridge' ? [...spans.values()].map(b => b.mesh) : kind === 'house' || kind === 'works' ? KIND.filter(k => BODY[k][5] === KINDS[kind]).map(k => meshes[k]) : []);
    for (const [o] of all) if (on.has(o)) o.layers.set(0); else o.layers.disableAll(); paint.only(KINDS[kind] ?? 99);
    if (paint.shows(kind)) { const g = scene.getObjectByName('ground'); if (g) g.visible = true; }                    // what is painted is seen on the globe's ground, which hides for kinds it does not know
  }

  const offs = [bus.on('data', e => { if (e.name === 'sites') census(); if (e.name === 'events') ledger(); if (e.name === 'designs') kinds.clear(); }), bus.on('quality', q => { T = TIER[q]; U.uStand.value = T.house; roomForTrees(); wild.land = null; dirty = true; }),
    () => unprobe()];
  const examined = () => probe.register('region', { kinds: ['house', 'works', 'tree', 'field', 'road', 'bridge'], items, mask }); let unprobe = examined(), last = false;
  paint.prepare = (l, texel) => { crowns.visible = shades.visible = treesOn && texel < 5; const a = wood.sets[wood.live].at; treeOwn.uAtC.value.set(a.x - l.y.x, a.y - l.y.y, a.z - l.y.z); };
  census(); ledger(); roomForTrees();
  const lamp = new THREE.Vector3(), w1 = new THREE.Vector3(); const began = performance.now(); let plainTowns = false, wasStanding = '';
  /** The lamp of a map maker, top left, leaning towards the sun: the same as `lampDir` in the shaders. */
  function light() {
    const d = rig.focus, L = U.uSunDir.value, n = L.dot(d); w1.copy(rig.up).multiplyScalar(.78).addScaledVector(rig.right, -.72).normalize().multiplyScalar(.8).addScaledVector(L, .55).addScaledVector(d, .72 - .55 * n).normalize(); const day = smooth(-.10, .20, n);
    if (w1.dot(lamp) < .9995 || Math.abs(day - U.uDay.value) > .03) { lamp.copy(w1); U.uLamp.value.copy(w1); U.uDay.value = day; paint.touch(); }
  }

  return {
    update(vw, dt) {
      if (!view.a || !view.land || !tex.ready) { group.visible = false; return; }
      const dist = rig.dist * RADIUS_KM; tick++; group.visible = dist < REACH; if (!group.visible) { if (byUid.size) for (const s of slots) if (s.uid >= 0) release(s); if (dirty) fill(); paint.update(view, shot()); return; }
      U.uTime.value = view.time % 3600; U.uNow.value = (performance.now() - began) / 1000;          // the planet's clock may stand still; what fades in must not wait for it
      U.uEyeH.value = view.height_km; U.uPxM.value = 2 * Math.tan(rig.fov * Math.PI / 360) / (view.h * view.dpr) / M;
      { const l = U.uLook.value, r = rig.ground, d = dist * 1000; l.set(rig.focus.x * r - E.x, rig.focus.y * r - E.y, rig.focus.z * r - E.z, smooth(110, 60, d)); }
      // few-pixel things need few triangles; a little slack so the switch does not flutter
      { const far = dist > (plainTowns ? 2.2 : 2.5); if (far !== plainTowns) { plainTowns = far; for (const k of KIND) meshes[k].geometry = pools[k].geos[far ? 1 : 0]; } }
      if (!last && probe.layers.has('globe')) { last = true; unprobe(); unprobe = examined(); }                                          // after the globe, see `mask`
      light(); choose(dist); recalls = 1; for (const s of byUid.values()) { state(s, dt); if (!!s.standing !== s.near < T.house / 1000 * 1.3 + 3) dirty = true; }
      siteTex.needsUpdate = byUid.size > 0; if (dirty && (shot() || ctx.upload.take(400000))) fill();
      woods(dist); meadow(dist); bridges(dist); smokeMesh.visible = smokePool.n > 0 && dist < T.house / 1000 * 1.4; glowMesh.visible = glowPool.n > 0 && view.day < .98;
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
    ready() { return !group.visible || !dirty && !waiting && source.settled && !wood.job && !(wood.again && wood.list.length) && !(wood.list.length && wood.missing) && !wild.job && performance.now() > (wood.fresh || 0) && paint.ready; },
    dispose() {
      offs.forEach(f => f()); scene.remove(group); sample.geometry.dispose(); sample.material.dispose(); small.dispose(); for (const root of [group, cloth]) root.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); for (const k of KIND) for (const g of pools[k].geos) g.dispose(); siteTex.dispose(); paint.uniforms.uPaintOn.value = 0; if (ctx.app.closed) paint.dispose(); paint.scene = null; paint.kinds.clear(); paint.prepare = null; if (ctx.region === api) ctx.region = null;
    }
  };
}
