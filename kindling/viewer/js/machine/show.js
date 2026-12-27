// One machine on a turntable, for the workbench and anything else that wants to show a design by itself.
import * as THREE from 'three';
import { Yard } from './shade.js';
import { Puffs, vigour } from './puffs.js';
import { Ground } from './ground.js';
import { compile, conditions } from './compile.js';
import { build } from './build.js';
import { makeLooks, dye } from './looks.js';
import { Crowd } from './crowd.js';
import { figures } from './build-worker.js';
import { MOVES, wear } from './folk.js';
import { beside, hold, need } from './crew.js';

const EARTH = [150, 131, 106], DAMP = [104, 92, 75], SOOT = [70, 62, 56], DUST = [190, 176, 147], CHIPS = [170, 144, 108];

/** Marks a machine leaves on the ground around it. at(x, z) maps machine metres to painting metres. */
export function soil(ground, m, at = (x, z) => [x, z], turn = 0, seed = 1) {
  const { core } = m, cx = (core.lo[0] + core.hi[0]) / 2, cz = (core.lo[2] + core.hi[2]) / 2, rx = (core.hi[0] - core.lo[0]) / 2 + 2, rz = (core.hi[2] - core.lo[2]) / 2 + 2;
  ground.patch(...at(cx, cz), rz + .8, EARTH, 1, seed, Math.max(1, rx / rz), turn);
  if (m.water) { const { xs, xe, z0, z1 } = m.water, z = (z0 + z1) / 2, w = (z1 - z0) / 2 + 1.1; for (let x = xs - 1; x <= xe + 1.3; x += 1.1) ground.spot(...at(x, z), w, DAMP, .55, .3); ground.patch(...at(xe + 1, z), 2.3, DAMP, .8, seed + 5); }
  for (const e of m.emitters) {
    const p = at(e.at[0], e.at[2]);
    if (e.kind === 'fire' && !e.torch) ground.patch(...p, 1.7, SOOT, .7, seed + 2);
    if (e.kind === 'flour') ground.patch(...p, 1.5, DUST, .7, seed + 3);
    if (e.kind === 'chips') ground.patch(...p, 1.6, CHIPS, .85, seed + 4);
    if (e.kind === 'chipsStone' || e.kind === 'sparks') ground.spot(...p, 1.1, SOOT, .35, .2);
  }
  for (const s of m.stations) if (s.kind === 'capstan') ground.path(Array.from({ length: 13 }, (_, i) => at(s.centre[0] + Math.sin(i * Math.PI / 6) * s.r, s.centre[2] + Math.cos(i * Math.PI / 6) * s.r)), .5, DUST, .5);
}

export class Show {
  constructor(canvas, mats, { dpr = Math.min(2, globalThis.devicePixelRatio || 1), background = '#ece3d2', shadow = 1536, detail = 1, transparent = false } = {}) {
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: transparent, powerPreference: 'high-performance', preserveDrawingBuffer: true });
    r.setPixelRatio(dpr); r.toneMapping = THREE.NoToneMapping; r.outputColorSpace = THREE.SRGBColorSpace;
    this.canvas = canvas; this.detail = detail;
    this.scene = new THREE.Scene(); if (!transparent) this.scene.background = new THREE.Color(background);
    this.camera = new THREE.PerspectiveCamera(32, 1, .1, 200);
    this.looks = makeLooks(mats);
    this.yard = new Yard(r, this.looks, { shadow, lamps: 3, machineRows: 1 });
    this.root = new THREE.Group(); this.scene.add(this.root);
    this.ground = new Ground(this.yard, this.root, { size: 44, n: 24, px: 640 });
    this.puffs = new Puffs(this.yard, this.root, { most: 420 });
    this.crowd = new Crowd(this.yard, this.root, 5, figures()); this.people = true; this._at = [0, 0, 0, 0];
    this.yaw = .7; this.pitch = .38; this.zoom = 1; this.auto = true; this.T = 0; this.time = 0; this.hour = 10;
    this.env = { speed: 2.5, wind: 7, temp: 15 }; this.fast = 1; this.fire = 1; this.frost = 0;
    this.focus = new THREE.Vector3(0, 1.5, 0); this.want = new THREE.Vector3(0, 1.5, 0); this.dist = this.wantDist = 10;
    this._s = new THREE.Vector3();
  }
  /** The same as `set`, with the modelling done in a worker. False when another design was asked for meanwhile. */
  async load(design, hue) { const n = this.asked = (this.asked || 0) + 1, m = await build(design, this.looks, this.detail); if (n !== this.asked) return false; this.set(design, hue, m); return true; }
  /** Show a design from designs.json. hue tints its cloth. */
  set(design, hue = .06, m = compile(design, this.looks, this.detail)) {
    this.part?.dispose(); this.puffs.clear(); this.yard.u.uOnly.value.fill(0);
    this.design = design; this.m = m;
    this.part = this.yard.mesh(this.root, this.m.mesh, 1); this.part.misc.array.set([0, 1, 1, 0]); this.part.count(1);
    for (const a of [this.part.place, this.part.misc]) a.needsUpdate = true;
    dye(hue, this._d = this._d || [0, 0, 0]); this.yard.u.uDye.value.setRGB(...this._d.map(x => Math.pow(x, 2.2) * .8));
    this.rows = this.m.emitters.map(e => this.puffs.add(e, ...e.at, ...e.dir));
    // as many hands as the design asks for, at the places that need them most; a fire or a chute gets one to mind it
    const S = [...this.m.stations].sort((a, b) => need(a) - need(b)), hands = Math.min(4, S.length, Math.max(1, Math.round(design.crew || 0)));
    this.crew = S.slice(0, hands).map((s, i) => ({ s, q: beside(this.m, s), a: new Float32Array(9), seed: (design.id * .37 + i * .29) % 1 }));
    this.crew.forEach((w, i) => this.crowd.dress(i, hue, design.id * 1.3 + i * 2.1 + .4, 22 + w.seed * 34, wear('apron', w.seed > .5 ? 'cap' : 'crown', ...(w.s.kind === 'stoke' ? ['shovel'] : [])), 1));
    const { lo, hi, core } = this.m;
    this.ground.begin(); soil(this.ground, this.m); this.ground.end(); this.ground.shape(() => 0);
    this.want.set((core.lo[0] + core.hi[0]) / 2 * .7 + (lo[0] + hi[0]) / 2 * .3, core.hi[1] * .46, (core.lo[2] + core.hi[2]) / 2 * .8 + (lo[2] + hi[2]) / 2 * .2);
    this.size = Math.max(2.1, core.hi[1] * .72, Math.hypot(core.hi[0] - core.lo[0], core.hi[2] - core.lo[2]) * .55 + .4, hi[1] * .55); this.wantDist = 0;
    this.focus.copy(this.want); this.T = 0; this.condition();
  }
  /** Water m/s, wind m/s, air C. */
  condition(env = {}) {
    Object.assign(this.env, env);
    const c = this.now = conditions(this.design, this.env.speed, this.env.wind, this.env.temp);
    const still = c.share < .02;
    this.goal = this.m.moving ? (still ? 0 : Math.pow(c.share, .6)) : 0; this.goalFrost = this.env.temp <= -4 ? 1 : 0;
    const top = Math.max(0, ...(this.design.fuel || [])); this.goalFire = this.m.drive.fire ? (top > 0 ? Math.min(1, c.fuel / top + .05) : 1) : 0;
    return c;
  }
  /** Pick out some blocks (indices into m.blocks) and grey the rest; nothing or an empty list shows all. */
  only(list) { const u = this.yard.u.uOnly.value; u.fill(0); for (const i of list || []) { const c = this.m.blocks[i].cell; u[0] = 1; u[1 + Math.floor(c / 30)] |= 1 << c % 30; } }
  resize(w, h) { this.w = w; this.h = h; this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); }
  /** Which block is under a point of the canvas (0..1)? index or -1. */
  pick(x, y) {
    const ray = this._ray || (this._ray = new THREE.Raycaster()); ray.setFromCamera({ x: x * 2 - 1, y: 1 - y * 2 }, this.camera);
    let best = -1, d = Infinity; const c = this._c || (this._c = new THREE.Vector3());
    this.m.blocks.forEach((b, i) => { c.set(...b.at); const q = ray.ray.distanceToPoint(c), z = c.distanceTo(ray.ray.origin) + q * 3; if (q < .55 && z < d) { d = z; best = i; } });
    return best;
  }
  frame(dt) {
    if (!this.m) return;
    const e = 1 - Math.exp(-dt * 2.2); this.time += dt;
    this.fast += (this.goal - this.fast) * e; this.frost += (this.goalFrost - this.frost) * e; this.fire += (this.goalFire - this.fire) * e;
    this.T += dt * this.fast;
    if (this.auto) this.yaw += dt * .22;
    const t = Math.tan(this.camera.fov * Math.PI / 360), fit = this.size * 1.0 / Math.min(t, t * Math.max(.55, this.camera.aspect) * 1.02);
    this.dist += (fit * this.zoom - this.dist) * (this.wantDist ? 1 - Math.exp(-dt * 8) : 1); this.wantDist = 1;
    this.focus.lerp(this.want, 1 - Math.exp(-dt * 6));
    const c = Math.cos(this.pitch), s = Math.sin(this.pitch), cam = this.camera;
    cam.position.set(this.focus.x + Math.sin(this.yaw) * c * this.dist, Math.max(.35, this.focus.y + s * this.dist), this.focus.z + Math.cos(this.yaw) * c * this.dist); cam.lookAt(this.focus); cam.updateMatrixWorld();
    const Y = this.yard, u = Y.u, b = Y.bones;
    b.state(0, this.T, this.fast, .15 + .85 * this.fire, this.frost); this.m.pose(this.T, b.data, b.at(0)); b.send();
    this.crew.forEach((w, i) => { const c = this.crowd, act = hold(w.s, w.q, b.data, b.at(0), this.fast, dt * this.fast, 1, w.a, this._at, w.seed > .5); MOVES[act](c.pose[i], this.time, w.seed * 5, w.a); c.bend(i); c.place(i, ...this._at); });
    this.crowd.send(this.people ? this.crew.length : 0);
    u.uTime.value = u.uFlow.value = this.time; u.uEye.value.copy(cam.position); u.uSnow.value = this.frost * .85;
    const a = this.yaw - .95; this._s.set(Math.sin(a) * .62, .62, Math.cos(a) * .62).normalize(); Y.daylight(this._s);
    const L = this._L || (this._L = Array.from({ length: 3 }, () => ({}))); let n = 0;
    for (const l of this.m.lights) if (n < 3 && !l.torch) Object.assign(L[n++], { x: l.at[0], y: l.at[1], z: l.at[2], power: l.power * this.fire * 1.6 });
    Y.fires(L, n, this.time);
    drive(this.puffs, this.rows, this.m, this.T, this.time, this.fast, this.fire, this.frost);
    this.puffs.u.uWind.value.set(.5 + this.env.wind * .12, 0, .1 + this.env.wind * .03);
    const E = cam.matrixWorld.elements; this.puffs.u.uRight.value.set(E[0], E[1], E[2]); this.puffs.u.uUp.value.set(E[4], E[5], E[6]); this.puffs.send();
    Y.shadows(this.focus.x, this.focus.y, this.focus.z, Math.min(9, this.size * 1.9));
    this.renderer.render(this.scene, cam);
  }
  dispose() { this.part?.dispose(); this.crowd.dispose(); this.puffs.dispose(); this.ground.dispose(); this.yard.dispose(); this.renderer.dispose(); }
}

/** Give every emitter of a machine its clock. rows[i] is the row of m.emitters[i] in `puffs`. */
export function drive(puffs, rows, m, T, time, fast, fire, frost, dark = 0) {
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i], e = m.emitters[i];
    if (r < 0) continue;
    if (e.torch) e.lit = dark;
    const g = vigour(e, fast, fire, frost);
    if (e.beat) { const w = Math.abs(e.v) * fast; puffs.set(r, w > .02 ? e.beat(T) * 6.2832 / w : 99, w > .02 ? g : 0, 1); }
    else puffs.set(r, time, g, 0);
  }
}
