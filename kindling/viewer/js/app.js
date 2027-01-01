// The viewer's shell: renderer, camera, clock, data, and the list of layers and panels.
//
// ==== Writing a layer (js/layers/*.js) or a panel (js/ui/*.js) ================================================
//
//   import * as THREE from 'three';                         // mapped to vendor/three.module.js in index.html
//   import { FIELD_GLSL } from '../textures.js';            // the recording's fields on the GPU, see that file
//   import { M, groundRadius } from '../grid.js';           // one metre in world units; where the ground is
//
//   export function create(ctx) {                           // may be async; called once, after the recording opened
//     const mesh = new THREE.InstancedMesh(geo, mat, 512);
//     ctx.scene.add(mesh);
//     return {
//       update(view, dt) {                                  // every rendered frame: allocate nothing here
//         if (!view.a) return;                              // only null before the very first frame has loaded
//         const t = view.a.sites, S = ctx.data.S;           // t.rows[r * t.stride + S.pop]
//         mesh.visible = view.height_km < 200;
//       },
//       pick(ray) { return null; },                         // or {kind:'site', id: uid, distance: pixels away}
//       resize(w, h) {}, ready() { return true; },          // optional; ready() holds back screenshots
//       dispose() { ctx.scene.remove(mesh); }
//     };
//   }
//
// A layer that makes its materials only when they are first needed should also have
//       warm() { return [[object3d, renderTarget or null], ...]; }
// It is called while nothing else goes on, after opening and after a change of quality, and what it returns (as well as
// everything already in the scene) gets its shaders built in the background. Otherwise they are built in the middle of a
// flight, which on a phone means a standstill of a tenth of a second or more each.
//
// Missing modules are skipped with a console note. A layer whose update throws three times is switched off and
// the rest carry on. Layers are updated in the order of LAYERS below, panels after them.
//
// ctx   renderer scene camera data clock bus ui opts grid        as in docs/CONTRACTS.md, and
//       tex       shared field textures: put ctx.tex.uniforms in a ShaderMaterial and paste FIELD_GLSL
//       land      the one LandSource (land/index.js): ctx.land.now is the Land shown, null at first
//       surface   surface.metres(vec3), surface.radius(vec3): the ground everything stands on, or the water of a lake
//       rig       camera control: flyTo({dir, height_km, heading, tilt}), jump(...), inset, tool (below), height_km
//       upload    upload.take(bytes) -> true if this rendered frame may still send that much to the GPU
//       home      home(site uid, out) -> unit vector to the heart of a town, or null: what to fly to
//       chore     chore(key, steps): work that may wait, done in the spare time of coming pictures. `steps` is a generator
//                 function that yields every millisecond or so. Asked again under the same key while it waits, the new one
//                 takes its place; while it is under way, the new one follows it. Screenshots do it at once.
//       view      the object passed to update
// view  t a b mix height_km focus zoom sun px       as in the contract. `a` and `b` are never null once anything
//       loaded: while scrubbing they are the nearest frame in memory and `exact` is false.
//       exact       a and b really are frames on both sides of t. Usually neighbours; when years fly past they lie 4, 8, 16
//                   ... recorded frames apart (b.i - a.i), so that no picture has to deal with more than a few of them
//       next        while playing: the frame that will follow b, to get ready bit by bit; else null
//       land        terrain in force {height, plate, river, key}
//       px          world units per CSS pixel at the focus distance (multiply to size things in pixels)
//       w h dpr     CSS size and the current render scale
//       time        seconds of real time, for turning gears, water and flicker. It keeps going while paused.
//       hour        local solar hour 0..24 at the focus;  day  0 night .. 1 day at the focus
//       eye         camera position (doubles);  moved  the camera moved this frame
// opts  quality 0..3 (low, medium, high, ultra), tier (numbers per quality), sun 'auto'|'fixed', hour
//
// ==== Precision ================================================================================================
// The planet has radius 1, so 5 m is 1.7e-5 and 32-bit positions near the surface step by about 2 cm. three.js
// multiplies camera and object matrices in doubles before sending them to the GPU, which gives camera-relative
// precision for free IF vertices are small numbers. So for anything seen closer than a few km: put the object at an
// anchor on the ground and keep vertices and instance offsets local. No frame may be built from north alone: there is
// none at a pole (town.js `axes` has the guard).
// In shaders use modelViewMatrix, never `modelMatrix * position - cameraPosition`.
//
// ==== Bus =====================================================================================================
// select {kind, id, dir?}   goto {frame?|step?, cell?|site?|dir?, height_km?}   play   pause   speed x   god action
// also: seek t | clock | data {name} | loaded | land | grow {n} | live {connected} | server msg | hover hit|null |
//       tap {x,y} | menu {x,y} | quality n | resize {w,h} | hud bool | toast text
//
// ==== Tools that take over the pointer (ui/god.js) =============================================================
// ctx.rig.tool = {down(x, y, e) -> true to take the drag, move, up, cancel, hover}; set null to give it back.
// ctx.groundAt(x, y) -> {dir: Vector3, cell} | null for the ground under a pixel.
//
// ==== Panels ==================================================================================================
// ctx.ui.slot('top'|'left'|'right'|'bottom'|'modal') -> element to append to. ctx.ui.inset(side, px) tells the
// camera how much a panel covers, so the planet centres in what is left. Colours, type and spacing: css variables
// at the top of style.css.
import * as THREE from 'three';
import { Bus } from './bus.js';
import { Clock } from './clock.js';
import { Data } from './data.js';
import { CameraRig } from './camera.js';
import { Grid, groundRadius } from './grid.js';
import { FieldTextures } from './textures.js';
import { Governor, ChipClock, SCALES, strideFor, sameGround } from './pace.js';
import { LandSource, newWater, seats } from './land/index.js';

export const LAYERS = ['globe', 'sky', 'flows', 'region', 'machines', 'people'];
export const PANELS = ['timeline', 'compass', 'stream', 'inspector', 'god', 'setup'];

/** Numbers layers may read as ctx.opts.tier.<name>. */
export const TIERS = [
  { name: 'low', maxDpr: 1, detail: .35, shadows: false, instances: .25 },
  { name: 'medium', maxDpr: 1.25, detail: .6, shadows: false, instances: .5 },
  { name: 'high', maxDpr: 1.75, detail: 1, shadows: true, instances: 1 },
  { name: 'ultra', maxDpr: 2, detail: 1.5, shadows: true, instances: 1.5 }];
/** The same four steps on a phone, where pixels are small and the graphics chip is shared with everything else.
 *  It starts at the lowest and climbs while frames are quick; 3 is only ever chosen by hand. */
export const PHONE_TIERS = [
  { name: 'phone low', maxDpr: 1.25, detail: .35, shadows: false, instances: .25 },
  { name: 'phone', maxDpr: 1.6, detail: .6, shadows: false, instances: .5 },
  { name: 'phone high', maxDpr: 2, detail: 1, shadows: false, instances: 1 },
  { name: 'phone ultra', maxDpr: 2.6, detail: 1.5, shadows: true, instances: 1.5 }];
export const isPhone = () => matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 600;
const UPLOAD = 2 * (1 << 20);

export class App {
  constructor(canvas, uiRoot, opts = {}) {
    this.canvas = canvas;
    this.bus = new Bus();
    this.opts = { quality: null, sun: 'auto', hour: 13.5, adaptive: true, ...opts };
    this.phone = this.opts.phone ??= isPhone();
    this.tiers = this.phone ? PHONE_TIERS : TIERS;
    this.ends = new AbortController();               // listeners outside our own elements stop with it
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: !!opts.shot });
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.NoToneMapping;          // the palette is chosen by eye; do not bend it
    r.info.autoReset = false;
    // three.js would ask every new shader for its notes, and each time the page stands still until the graphics chip has answered. Here a shader is asked once, when it is known
    // to be built, and only whether it works (`judge`); its two halves are kept until then, or there would be nothing left to say what is wrong with it
    r.debug.onShaderError = (gl, program, vs, fs) => this.shaderError(gl, program, vs, fs); r.debug.checkShaderErrors = false; { const gl = r.getContext(), let_ = gl.deleteShader.bind(gl); gl.deleteShader = () => {}; this.halves = p => { let_(p.vertexShader); let_(p.fragmentShader); }; } this.untried = []; this.newest = -1;
    if (this.opts.quality === null) this.opts.quality = this.phone ? 0 : guessQuality(r);
    this.opts.tier = this.tiers[this.opts.quality];
    this.governor = new Governor({ quality: this.opts.quality, most: this.phone ? 2 : this.opts.quality });
    this.chipClock = new ChipClock(r.getContext());
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#14171c');
    this.camera = new THREE.PerspectiveCamera(30, 1, .1, 10);
    this.scene.add(this.camera);
    this.layers = [];
    this.ui = makeUI(uiRoot, this);
    this.frames = 0; this.slow = 0; this.errors = [];
    this.pace = { gap: new Float32Array(240), work: new Float32Array(240), at: 0 };       // ms between frames, ms of our own work
  }

  async open(url, opts) {
    const { bus } = this, data = this.data = new Data(bus, this.opts); data.starting = () => !this.loaded;
    await data.open(url, { frame: this.opts.frame, ...opts });
    if (this.closed) return null;
    const grid = this.grid = new Grid(data.n);
    const clock = this.clock = new Clock(bus);
    clock.live = data.live; clock.step0 = data.step0; clock.stepsPerFrame = data.stepsPerFrame;
    clock.setLength(data.frames);
    const source = this.land = new LandSource(grid, this.phone ? { keep: 24 } : {}), wet = newWater(); source.set(data.land(0)); if (data.manifest.opening) source.open(data.file(data.manifest.opening)); if (data.manifest.roads) source.book(data.file(data.manifest.roads));
    const surface = this.surface = {
      metres: v => {
        const L = source.now, raw = this.view?.land;
        if (!L) return raw ? grid.sample(raw.height, v.x, v.y, v.z) : 0;        // only until the first land is built
        const w = L.water(v.x, v.y, v.z, wet); return w.kind === 'lake' ? w.level : w.height;
      },
      radius: v => groundRadius(surface.metres(v))
    };
    const rig = this.rig = new CameraRig(this.camera, surface, this.canvas, bus);
    this.tex = new FieldTextures(this.renderer, grid, data);
    this.view = {
      t: 0, a: null, b: null, mix: 0, exact: false, land: data.land(0), height_km: 900, focus: rig.focus, eye: rig.eye, zoom: 0,
      next: null, sun: new THREE.Vector3(1, 0, 0), hour: 12, day: 1, px: 1, w: 1, h: 1, dpr: 1, time: 0, moved: true
    };
    this.sunLon = 0;
    const app = this;
    this.ctx = {
      THREE, app, renderer: this.renderer, scene: this.scene, camera: this.camera, rig, data, clock, bus, ui: this.ui, opts: this.opts,
      grid, land: source, tex: this.tex, surface, view: this.view, groundAt: (x, y) => this.groundAt(x, y),
      // one item larger than the budget is let through when nothing else was sent this frame, so it cannot starve
      upload: { left: 0, fresh: true, take(bytes) { if (bytes > this.left && !this.fresh) return false; this.left -= bytes; this.fresh = false; return true; } }
    };
    this.chores = new Map(); this.starved = 0;
    // the heart of a town, where the land has it; the middle of its cell only until there is a land
    let places = null; bus.on('data', e => { if (e.name === 'sites') places = null; });
    this.ctx.home = (site, out) => { const s = data.sites[site]; if (!s) return null; const at = (source.now || source.opened)?.seat((places?.has(+site) ? places : places = seats(data.sites)).get(+site)); return at ? out.set(at.dir[0], at.dir[1], at.dir[2]) : grid.dir(s.cell, out); };
    this.ctx.chore = (key, steps) => {
      if (this.opts.shot) { for (const it = steps(); !it.next().done;); return; }
      const c = this.chores.get(key); if (c?.run) c.then = steps; else this.chores.set(key, { steps, run: null, then: null });
    };
    this.wire();
    this.resize();
    this.watch = new ResizeObserver(() => this.resize());
    this.watch.observe(this.canvas);
    this.pose0();
    const { create } = await import('./fallback.js');
    this.fallback = { name: 'fallback', ...create(this.ctx) };
    this.layers.push(this.fallback);
    this.loadLayers();
    return this.ctx;
  }

  /** Open on the side where people are, by day. */
  pose0() {
    const { data, grid, rig, view } = this, dir = new THREE.Vector3(), v = new THREE.Vector3();
    const look = f => {
      dir.set(0, 0, 0);
      for (let r = 0; r < f.sites.n; r++) dir.addScaledVector(grid.dir(f.sites.at(r, data.S.cell), v), f.sites.at(r, data.S.pop));
      return dir.lengthSq() > 1e-6;
    };
    const f = data.nearest(this.opts.frame || 0);
    if (f && look(f)) { dir.normalize(); dir.z *= .8; rig.jump({ dir }); }
    else if (!f) {
      const off = this.bus.on('loaded', () => { off(); if (!this.touched && !this.placed) this.pose0(); });
      dir.set(1, 0, .3); rig.jump({ dir });
    }
    this.sunLon = Math.atan2(rig.focus.y, rig.focus.x) - (this.opts.hour - 12) * Math.PI / 12;
  }

  async loadLayers() {
    const have = globalThis.KINDLING?.modules;           // a packed page lists what it holds, so nothing is asked for in vain
    const load = async (kind, name) => {
      if (have && !have.includes(`${kind}/${name}`)) return null;
      const url = new URL(`./${kind}/${name}.js`, import.meta.url).href;
      let mod;
      try { mod = await import(url); } catch (e) {
        const there = await fetch(url).then(r => r.ok, () => false);
        if (there) { console.error(`${kind}/${name}.js did not load`, e); this.errors.push(`${name}: ${e.message}`); }
        else console.info(`${kind}/${name}.js is not here yet`);
        return null;
      }
      try {
        const layer = await mod.create(this.ctx);
        if (this.closed) { layer?.dispose?.(); return null; }
        return layer && { name, kind, fails: 0, ...bindLayer(layer) };
      } catch (e) {
        if (this.closed) return null;                          // taken down halfway; its graphics went with it
        console.error(`${name}: create failed`, e); this.errors.push(`${name}: ${e.message}`); return null;
      }
    };
    const order = [...LAYERS, ...PANELS], skip = this.opts.without || [];
    const add = (name, layer) => {
      if (!layer) return;
      layer.order = order.indexOf(name);
      this.layers.push(layer);
      this.layers.sort((a, b) => (a.order ?? -1) - (b.order ?? -1));
      layer.resize?.(this.view.w, this.view.h);
    };
    /** Take a layer down, or build it anew. Used by the debug panel. */
    this.switchLayer = async (name, on) => {
      const l = this.layers.find(x => x.name === name);
      if (l) { this.layers.splice(this.layers.indexOf(l), 1); try { l.dispose?.(); } catch (e) { console.warn(`${name}: dispose failed`, e); } }
      if (on) add(name, await load('layers', name));
      if (name === 'globe') this.fallback.show(!this.layers.some(x => x.name === 'globe'), true);
    };
    await Promise.all([...LAYERS.map(n => ['layers', n]), ...PANELS.map(n => ['ui', n])].filter(([, n]) => !skip.includes(n)).map(async ([kind, name]) => {
      const layer = await load(kind, name);
      add(name, layer);
      if (name === 'globe') this.fallback.show(!layer, true);
      if (name === 'timeline' && !layer) add('timeline', { name: 'transport', ...(await import('./fallback.js')).transport(this.ctx) });
    }));
    if (skip.includes('globe')) this.fallback.show(true, true);
    this.loaded = true;
    this.warm();
    this.bus.on('quality', () => this.warm());
    this.bus.on('data', e => { if (e.name === 'designs') this.warm(); });
    this.bus.emit('layers', this.layers.map(l => l.name));
  }

  /** Go on with what was put off, for about `ms`. */
  work(ms) {
    const until = performance.now() + ms;
    for (const [key, c] of this.chores) {
      try {
        c.run ||= c.steps();
        for (;;) { if (c.run.next().done) break; if (performance.now() > until) return; }
      } catch (e) { console.warn(`${key} could not be finished`, e); }
      this.chores.delete(key); if (c.then) this.chores.set(key, { steps: c.then, run: null, then: null });
      if (performance.now() > until) return;
    }
  }
  /** Line up every material there is, so that its shader is built before it is first drawn. */
  warm() { clearTimeout(this.warmer); this.warmer = setTimeout(() => { this.cold ||= []; this.gather = true; }, 400); }
  warmed = new WeakSet();
  cold = null;
  /** One shader a picture, in pictures that have time for it. */
  heat() {
    const { renderer, scene, camera } = this, cold = this.cold;
    if (this.gather) {
      this.gather = false;
      const add = (o, target) => typeof o === 'function' ? cold.push([o]) : o.traverse(x => { for (const m of [x.material].flat()) if (m && !this.warmed.has(m)) { this.warmed.add(m); cold.push([x, target]); } });
      for (const l of this.layers) if (!l.off && l.raw?.warm) try { for (const [o, target] of l.raw.warm() || []) add(o, target); } catch (e) { console.warn(`${l.name}: warm failed`, e); }
      if (!this.primed) { this.primed = true; for (const s of this.tex.sets) add(() => renderer.initTexture(s.tex)); }
      add(scene, null);                                     // last: warm() may just have put something there
      return;
    }
    const [o, target] = cold.shift();
    if (typeof o === 'function') { try { if (o() === false) cold.push([o]); } catch (e) { console.warn('something could not be made ready ahead', e); } if (!cold.length) this.cold = null; return; }
    const old = renderer.getRenderTarget();
    // the object alone, without its children, with the lights of the whole scene
    const kids = o.children; o.children = NONE;
    try { renderer.setRenderTarget(target); renderer.compile(o, camera, scene); } catch (e) { console.warn('a shader could not be built ahead', e); }
    finally { o.children = kids; renderer.setRenderTarget(old); }
    // asking a new shader what it wants to be fed takes as long again, once it is built
    for (const m of [o.material].flat()) cold.push([() => { const p = renderer.properties.get(m).currentProgram; if (!p) return; if (!p.isReady()) return false; p.getUniforms(); p.getAttributes(); }]);
    if (!cold.length) this.cold = null;
  }

  wire() {
    const { bus, clock, data, grid, rig } = this, dir = new THREE.Vector3();
    bus.on('play', () => clock.play());
    bus.on('pause', () => clock.pause());
    bus.on('speed', x => clock.setSpeed(x));
    bus.on('grow', ({ n }) => { clock.setLength(n); });
    bus.on('goto', g => {
      if (g.frame !== undefined || g.step !== undefined) clock.seek(g.frame ?? clock.frameOfStep(g.step));
      const to = g.dir || (g.site !== undefined && this.ctx.home(g.site, dir)) || (g.cell >= 0 ? grid.dir(g.cell, dir) : null);
      if (to || g.height_km) { this.touched = true; rig.flyTo({ dir: to || undefined, height_km: g.height_km, heading: g.heading, tilt: g.tilt }).then(there => { if (there && this.opts.sun === 'fixed') this.sunTo = this.opts.hour; }); }
    });
    bus.on('god', a => { if (!data.send({ god: a, at_step: clock.follow ? null : Math.round(clock.step) })) this.ui.toast('This is a recording. Start a live planet to change it.'); });
    bus.on('toast', m => this.ui.toast(m));
    bus.on('live', ({ connected }) => this.ui.toast(connected ? 'Connected to the live planet.' : 'Lost the live planet. Trying again.'));
    const ray = this.pickRay = { x: 0, y: 0, radius: 8, origin: new THREE.Vector3(), dir: new THREE.Vector3(), ground: new THREE.Vector3(), cell: -1, view: this.view };
    const pick = (x, y, radius) => {
      ray.x = x; ray.y = y; ray.radius = radius;
      ray.origin.copy(rig.eye); rig.ray(x, y, ray.dir);
      ray.cell = rig.hit(x, y, ray.ground) ? grid.locate(ray.ground.x, ray.ground.y, ray.ground.z) : -1;
      let best = null;
      for (let i = this.layers.length - 1; i >= 0; i--) {
        const l = this.layers[i];
        if (!l.pick) continue;
        try { const h = l.pick(ray); if (h && (!best || (h.distance ?? 0) < (best.distance ?? 0))) best = h; }
        catch (e) { if (!l.pickFailed) { l.pickFailed = true; console.error(`${l.name}: pick failed`, e); } }
      }
      return best || (ray.cell >= 0 ? { kind: 'cell', id: ray.cell } : null);
    };
    this.pick = pick;
    bus.on('tap', ({ x, y, touch }) => {
      const hit = pick(x, y, touch ? 22 : 9);
      if (hit) { hit.dir ??= ray.cell >= 0 ? ray.ground.clone() : undefined; bus.emit('select', hit); }
    });
    addEventListener('keydown', e => {
      if (e.target?.closest?.('input, textarea, select, [contenteditable]') || e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.code;
      if (k === 'Space' && !e.target?.closest?.('button, [role="slider"]')) { clock.toggle(); e.preventDefault(); }
      else if (k === 'Comma') { clock.pause(); clock.seek(Math.ceil(clock.t) - 1); }
      else if (k === 'Period') { clock.pause(); clock.seek(Math.floor(clock.t) + 1); }
      else if (k === 'BracketLeft') clock.faster(-1);
      else if (k === 'BracketRight') clock.faster(1);
      else if (k === 'Home' || k === 'Digit0') rig.flyTo({ height_km: 1e4, heading: 0, tilt: 0 });
      else if (k === 'KeyN') this.setHour(Math.abs(this.view.hour - 12) < 6 ? 0 : 13.5);
      else if (k === 'KeyH') { const on = document.body.classList.toggle('bare'); bus.emit('hud', !on); }
    }, { signal: this.ends.signal });
    this.canvas.addEventListener('pointerdown', () => { this.touched = true; });
    this.canvas.addEventListener('wheel', () => { this.touched = true; }, { passive: true });
    this.canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); if (!this.closed) { this.stop(); bus.emit('contextlost'); } });
  }

  /** Shaders built since the last picture: do they work? */
  judge() {
    const all = this.renderer.info.programs, gl = this.renderer.getContext(); if (!all) return; let last = this.newest; for (const p of all) if (p.id > this.newest) { this.untried.push(p); last = Math.max(last, p.id); } this.newest = last;
    for (let i = this.untried.length; i--;) { const p = this.untried[i]; if (p.program && !p.isReady()) continue; this.untried.splice(i, 1); if (p.program && !gl.getProgramParameter(p.program, gl.LINK_STATUS) && !gl.isContextLost()) this.renderer.debug.onShaderError(gl, p.program, p.vertexShader, p.fragmentShader); this.halves(p); }
  }

  /** A shader this graphics chip refuses. Everything it said goes to the log; if the globe is hit, the plain one steps in. */
  shaderError(gl, program, vs, fs) {
    const say = (sh, what) => {
      const log = (gl.getShaderInfoLog(sh) || '').trim();
      if (gl.getShaderParameter(sh, gl.COMPILE_STATUS) || !log) return log && `${what} notes: ${log}`;
      const lines = (gl.getShaderSource(sh) || '').split('\n'), at = +(/\d+:(\d+)/.exec(log)?.[1] || 0);
      return `${what} shader does not compile: ${log}\n` + lines.slice(Math.max(0, at - 3), at + 2).map((l, i) => `${Math.max(0, at - 3) + i + 1}: ${l}`).join('\n');
    };
    const src = gl.getShaderSource(fs) || '', globe = /\buDyeA\b/.test(src) && /\buGeo\b/.test(src);
    console.error(`Shader failed${globe ? ' (globe)' : ''}: ${[(gl.getProgramInfoLog(program) || '').trim(), say(vs, 'vertex'), say(fs, 'fragment')].filter(Boolean).join('\n') || 'no reason given'}`);
    const l = globe && this.layers.find(x => x.name === 'globe');
    if (l && !l.off) { l.off = true; try { l.dispose?.(); } catch { /* already broken */ } this.fallback.show(true, true); }
  }

  groundAt(x, y) {
    const v = new THREE.Vector3();
    return this.rig.hit(x, y, v) ? { dir: v, cell: this.grid.locate(v.x, v.y, v.z) } : null;
  }
  /** Turn the sun until it is `hour` o'clock at the focus. */
  setHour(hour) { this.sunTo = hour; if (this.opts.sun === 'fixed') this.opts.hour = this.held = hour; }

  setQuality(q, byHand = true) {
    q = Math.min(3, Math.max(0, q));
    if (byHand) this.opts.adaptive = false;
    if (q === this.opts.quality) return;
    this.opts.quality = q; this.opts.tier = this.tiers[q];
    if (byHand) this.governor.set(q);
    this.resize();
    this.bus.emit('quality', q);
  }

  resize() {
    const w = this.canvas.clientWidth || innerWidth, h = this.canvas.clientHeight || innerHeight, v = this.view;
    const dpr = this.opts.dpr || Math.min(devicePixelRatio || 1, this.opts.tier.maxDpr) * SCALES[this.governor.scale];
    if (v.w === w && v.h === h && v.dpr === dpr) return;
    const size = v.w !== w || v.h !== h;
    v.w = w; v.h = h; v.dpr = dpr;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);
    if (size) this.rig.resize(w, h);
    for (const l of this.layers) l.resize?.(w, h);
    this.bus.emit('resize', { w, h, dpr });
  }

  /** Fewer pixels when the chip is late, less detail when that is not enough, more of both when there is room (pace.js). */
  adapt(ms, now) {
    if (!this.opts.adaptive || !this.loaded) return;
    const { rig, clock } = this, busy = rig.dragging || rig.flight || clock.playing || rig.moved || this.headSpeed > .1;
    if (busy) this.busyAt = now;
    const did = this.governor.tell(ms, this.lastWork || 0, now - (this.busyAt || 0) > 1500, now, this.chipClock.ms);
    if (did === 'scale') this.resize();
    else if (did === 'quality') this.setQuality(this.governor.quality, false);
  }

  /** The debug panel's Auto button writes here: forget which levels failed. */
  set since(_) { this.governor.set(this.opts.quality); this.governor.forget(); }

  /** Which two recorded frames to draw between.
   *
   *  A new frame costs work before it can be seen: its fields go to the graphics chip and its dye is painted, over a few
   *  pictures. So a pair stays until it has been shown (or a third of a second has passed). Dragging along the band of time
   *  therefore shows as many moments as the phone manages, each complete, instead of beginning many and finishing none;
   *  and time at 64 times the speed steps in years, blending between them, instead of rushing 300 frames a second. */
  choose(dt, now) {
    const { clock, data, view } = this, P = this.pair ||= { a: null, b: null, at: 0, epoch: 0 }, t = clock.t, last = data.frames - 1;
    const v = Math.abs(t - (this.headAt ?? t)) / Math.max(dt, .008); this.headAt = t;
    this.headSpeed = clock.playing ? clock.rate : Math.max(v, (this.headSpeed || 0) * Math.exp(-dt * 14));
    if (this.headSpeed < .05) this.headSpeed = 0;
    if (P.epoch !== data.epoch) { P.a = P.b = view.next = null; P.epoch = data.epoch; }                // history was rewritten
    const get = i => P.a?.i === i ? P.a : P.b?.i === i ? P.b : view.next?.i === i ? view.next : data.frame(i);
    const step = clock.playing ? strideFor(this.headSpeed) : 1, hurry = !clock.playing && this.headSpeed > 14;
    let a, b;
    if (hurry) { a = b = data.nearest(t); this.here = true; }
    else {
      const i = Math.floor(t / step) * step, j = Math.min(last, i + step);
      a = get(i); b = t > i ? get(j) : a;
      this.here = !!a && !!b;
      if (!this.here) {
        a = data.nearest(t); b = a;
        // a part that cannot be fetched is passed over, showing the moments nearest to it, instead of time standing still
        if (a && clock.playing && (data.gone(i) || data.gone(j))) { this.here = true; if (!this.gap) { this.gap = true; this.ui.toast('Part of this recording could not be loaded. The nearest moments are shown instead.'); } }
      }
    }
    if (a && (a !== P.a || b !== P.b) && (!P.a || this.seen() || now - P.at > 330)) { P.a = a; P.b = b; P.at = now; }
    a = P.a; b = P.b;
    view.t = t; view.a = a; view.b = b;
    view.mix = a && b !== a ? Math.min(1, Math.max(0, (t - a.i) / (b.i - a.i))) : 0;
    view.exact = !!a && a.i <= t && t <= b.i && b.i - a.i <= step;
    view.next = clock.playing && view.exact && b !== a && b.i + step <= last ? get(b.i + step) : null;
    data.focus(t, clock.dir, this.headSpeed, hurry || step >= data.every);
    this.setLand(now); this.land.set(view.land);
  }
  /** Has the pair chosen last been on screen, dye and all? */
  seen() {
    if (!this.tex.settled) return false;
    const g = this.globe ||= this.layers.find(l => l.name === 'globe');
    return !g || g.off || !this.layers.includes(g) || !g.ready || g.ready();
  }
  /** The terrain in force. A new one means rebuilding land, banks and town plans in one go, so it waits until a finger
   *  dragging through time comes to rest. While playing, new hills show at once; rivers that only run a little differently,
   *  as they do every few years, wait until time stands still, or twenty seconds. */
  setLand(now) {
    const { data, view, clock } = this;
    if (this.headSpeed > 0) this.movedAt = now;
    const calm = now - (this.movedAt || -1e9) > 500, i = Math.min(data.frames - 1, Math.floor(clock.t));
    const L = data.land(i);
    this.landWaits = !!L && L !== view.land && !!view.land && !calm && !clock.playing;
    if (!L || L === view.land || this.landWaits) return;
    if (view.land && !calm && now - (this.landAt || 0) < 20000 && (this.sameKey === L.key + view.land.key || sameGround(L, view.land))) { this.sameKey = L.key + view.land.key; return; }
    view.land = L; this.landAt = now;
  }

  /** The sun stands still while you turn the globe, drifts slowly, and close to the ground keeps to a day of its
   *  own: about four minutes long, most of it light. Seasons tilt it. An hour that is held is the hour at the place where
   *  it was set or where one jumped or flew to; the globe rolls under that sun like under any other, or day and night
   *  would change places whenever a finger pulls it across a pole. */
  moveSun(dt) {
    const { view, clock, data, opts } = this, f = view.focus, c = data.manifest.causes || {};
    const lon = Math.atan2(f.y, f.x), wrap = x => Math.atan2(Math.sin(x), Math.cos(x));
    let local = wrap(lon - this.sunLon) * 12 / Math.PI + 12;                      // solar hour at the focus
    if (opts.sun === 'fixed' && this.held !== opts.hour) { this.held = opts.hour; this.sunLon = lon - (opts.hour - 12) * Math.PI / 12; this.sunTo = undefined; }
    else if (opts.sun !== 'fixed') this.held = undefined;
    if (this.sunTo !== undefined) {
      const d = wrap((this.sunTo - local) * Math.PI / 12);
      this.sunLon -= d * Math.min(1, dt * 3);
      if (Math.abs(d) < .01) this.sunTo = undefined;
    } else if (clock.playing && opts.sun !== 'fixed') {
      const near = Math.min(1, Math.max(0, (view.zoom - .3) / .3)), night = local < 6 || local > 18;
      this.sunLon -= dt * 2 * Math.PI / (300 - 60 * near) * (1 + near * (night ? 1.6 : -.2));
    }
    local = (wrap(lon - this.sunLon) * 12 / Math.PI + 36) % 24;
    const tilt = (c.tilt || 0) * Math.PI / 180, dec = tilt * Math.sin(2 * Math.PI * clock.step / (52 * (c.year_scale || 1)));
    view.sun.set(Math.cos(dec) * Math.cos(this.sunLon), Math.cos(dec) * Math.sin(this.sunLon), Math.sin(dec));
    view.hour = local;
    view.day = Math.min(1, Math.max(0, view.sun.dot(f) * 5 + .5));
  }

  frame(now) {
    const ms = this.lastNow === undefined ? 16.7 : now - this.lastNow, t0 = performance.now(), P = this.pace;
    if (this.phone && ms < 10 && !this.opts.shot) return;        // a 120 Hz screen: every other picture, for the battery's sake
    this.lastNow = now;
    const dt = Math.min(.1, Math.max(0, ms / 1000));
    this.adapt(ms, now);
    const { view, clock, data, rig } = this;
    clock.update(dt, view.zoom, this.here);
    this.choose(dt, now);
    rig.update(dt);
    view.height_km = rig.height_km; view.zoom = rig.zoom; view.moved = rig.moved;
    view.px = 2 * Math.tan(rig.fov * Math.PI / 360) * rig.dist / view.h;
    view.time += dt;
    this.moveSun(dt);
    const up = this.ctx.upload;
    const sent = this.tex.update(view, UPLOAD * (this.phone ? .25 : .6));
    up.left = UPLOAD - sent; up.fresh = sent === 0;
    for (const l of this.layers) {
      if (l.off || !l.update) continue;
      try { l.update(view, dt); l.fails = 0; } catch (e) {
        l.fails = (l.fails || 0) + 1;
        if (l.fails === 1) { console.error(`${l.name}: update failed`, e); this.errors.push(`${l.name}: ${e.message}`); }
        if (l.fails >= 3) {
          l.off = true;
          console.warn(`${l.name} is switched off after three failures in a row`);
          if (l.name === 'globe') { try { l.dispose?.(); } catch { /* already broken */ } this.fallback.show(true, true); }
        }
      }
    }
    this.hover(now);
    this.renderer.info.reset();
    this.chipClock.begin();
    this.renderer.render(this.scene, this.camera);
    this.chipClock.end(); this.judge();
    if (this.chores.size) { const spare = 9 - (performance.now() - t0); if (spare > 1.5 || ++this.starved > 3) { this.starved = 0; this.work(Math.min(4, Math.max(2, spare))); } }
    if (this.cold && !rig.dragging && !rig.flight && performance.now() - t0 < 8) { this.cold.length || this.gather ? this.heat() : this.cold = null; }
    this.frames++;
    P.gap[P.at] = ms; P.work[P.at] = this.lastWork = performance.now() - t0; P.at = (P.at + 1) % P.gap.length;
    this.settled = view.exact && !this.landWaits && this.tex.settled && this.loaded && !rig.flight
      && this.layers.every(l => l.off || !l.ready || l.ready()) ? (this.settled || 0) + 1 : 0;
  }

  hover(now) {
    const m = this.rig.mouse;
    if (!m || m.touch || this.rig.dragging) { if (this.hovered) { this.hovered = null; this.canvas.style.cursor = ''; this.bus.emit('hover', null); } return; }
    if (now - (this.hoverAt || 0) < 70 || (m.x === this.hx && m.y === this.hy && !this.clock.playing)) return;
    this.hoverAt = now; this.hx = m.x; this.hy = m.y;
    const h = this.pick(m.x, m.y, 9), key = h ? h.kind + h.id : null;
    if (h) { h.x = m.x; h.y = m.y; }
    this.canvas.style.cursor = h && h.kind !== 'cell' ? 'pointer' : '';
    if (key !== (this.hovered || null)) { this.hovered = key; this.bus.emit('hover', h); }
  }

  run() {
    const loop = now => { this.raf = requestAnimationFrame(loop); this.frame(now); };
    this.raf = requestAnimationFrame(loop);
  }
  stop() { cancelAnimationFrame(this.raf); }
  /** Take everything down, so that another planet can be opened on a fresh canvas. */
  close() {
    if (this.closed) return;
    this.closed = true;
    this.stop(); this.ends.abort(); clearTimeout(this.warmer); this.watch?.disconnect();
    for (const l of this.layers) { try { l.dispose?.(); } catch (e) { console.warn(`${l.name}: dispose failed`, e); } }
    this.layers.length = 0;
    this.land?.dispose(); this.rig?.dispose(); this.data?.dispose();
    this.bus.map.clear();
    this.renderer.dispose(); this.renderer.forceContextLoss();
  }
}

const NONE = [];
function bindLayer(l) {
  const out = { raw: l };
  for (const k of ['update', 'pick', 'resize', 'dispose', 'ready']) if (typeof l[k] === 'function') out[k] = l[k].bind(l);
  return out;
}

function guessQuality(renderer) {
  const gl = renderer.getContext(), ext = gl.getExtension('WEBGL_debug_renderer_info');
  const name = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER)).toLowerCase();
  if (/swiftshader|llvmpipe|software|basic render/.test(name)) return 0;
  if (matchMedia('(pointer: coarse)').matches) return 1;
  if (/nvidia|geforce|rtx|radeon rx|apple m\d|apple gpu/.test(name)) return 3;
  return 2;
}

function makeUI(root, app) {
  const slots = {}, inset = { left: 0, right: 0, top: 0, bottom: 0 };
  let tray;
  return {
    root,
    slot(name) { return slots[name] ||= root.querySelector(`[data-slot="${name}"]`) || root.appendChild(Object.assign(document.createElement('div'), { className: `slot slot-${name}` })); },
    inset(side, px) { inset[side] = px; if (app.rig) app.rig.inset[side] = px; },
    toast(text, ms = 4200) {
      tray ||= root.appendChild(Object.assign(document.createElement('div'), { className: 'toasts', role: 'status' }));
      const el = tray.appendChild(Object.assign(document.createElement('div'), { className: 'toast', textContent: text }));
      setTimeout(() => { el.classList.add('gone'); setTimeout(() => el.remove(), 300); }, ms);
      while (tray.children.length > 3) tray.firstChild.remove();
    }
  };
}
