// The planet as dyed cloth, from orbit down to the ground. Look: shaders/globe-surface.js. Baked textures:
// shaders/globe-bake.js.
//
// ctx.opts.overlay chooses a measuring layer: null | 'heat' | 'water' | 'goods' | 'folk' | 'power', or two of them as
// ['heat', 'goods']: the first colours the cloth, the second is drawn over it as stitches sized by value.
// ctx.globe (set here):
//   legend(name)      {title, unit, stops: [[label, css colour], ...]} for a panel that explains an overlay
//   folkColor(hue)    [r, g, b] 0..1 of a people, and folkCss(hue): the very colours on the cloth
//   cut(dir, km)      leave a round hole for a layer that draws its own ground there; cut(null) closes it
//   stats             {patches, triangles, terrainMs, dyeBakes} for the debug panel
import * as THREE from 'three';
import { M, RELIEF, RADIUS_KM, dirs } from '../grid.js';
import { shared } from '../shaders/globe-common.js';
import { Baker, TerrainBake, DyeBake } from '../shaders/globe-bake.js';
import { VERT, FRAG } from '../shaders/globe-surface.js';
import { eased } from './ground.js';

/** Math.hypot, but quick and without leaving anything behind for the garbage collector. */
const span3 = (x, y, z = 0) => Math.sqrt(x * x + y * y + z * z);

const IDS = { heat: 1, water: 2, goods: 3, folk: 4, power: 5 };
const TIER = [
  { geo: 512, dye: 384, grid: 16, detail: 3, split: 2.3 },
  { geo: 768, dye: 512, grid: 24, detail: 4, split: 2.3 },
  { geo: 1024, dye: 768, grid: 32, detail: 5, split: 2.4 },
  { geo: 1536, dye: 1024, grid: 32, detail: 6, split: 2.8 }];
const MAX_PATCH = 900, DEEPEST = 15;

export async function create(ctx) {
  const { scene, camera, tex, data, view, renderer } = ctx, sh = shared(ctx);
  const baker = new Baker(renderer, !!ctx.opts.packed), limit = renderer.capabilities.maxTextureSize;
  const lohi = n => { const f = data.manifest.fields.find(x => x.name === n) || { lo: 0, hi: 1 }; return new THREE.Vector2(f.lo, f.hi); };
  const U = {
    ...tex.uniforms, ...sh.uniforms,
    uGeo: { value: null }, uAux: { value: null }, uDyeA: { value: null }, uDyeB: { value: null }, uNetA: { value: null }, uNetB: { value: null },
    uGeoRes: { value: 1 }, uDyeRes: { value: 1 }, uDyeMix: { value: 0 }, uHaveDye: { value: 0 }, uPx: { value: .001 }, uTime: { value: 0 }, uEyeH: { value: 900 },
    uNightGlow: { value: 1.25 }, uCity: { value: 0 }, uEyeHi: { value: new THREE.Vector3() }, uEyeLo: { value: new THREE.Vector3() },
    uRight: { value: ctx.rig.right }, uUp: { value: ctx.rig.up }, uOver: { value: new THREE.Vector4(0, 0, 0, 0) }, uCut: { value: new THREE.Vector4(0, 0, 0, 0) },
    uTemp: { value: lohi('temp') },
    uGrid: { value: 32 }, uDetail: { value: 4 }
  };
  const metres = eased(ctx.grid), follow = p => metres(view.land.height, p.x, p.y, p.z);          // the camera, people and machines stand on what is drawn
  if (ctx.surface) ctx.surface.detail = follow;
  const geo = new THREE.InstancedBufferGeometry(), patch = new Float32Array(MAX_PATCH * 6);
  const buf = new THREE.InstancedInterleavedBuffer(patch, 6).setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('aPatch', new THREE.InterleavedBufferAttribute(buf, 4, 0));
  geo.setAttribute('aMorph', new THREE.InterleavedBufferAttribute(buf, 2, 4));
  geo.instanceCount = 0;
  const pair = [null, null];                  // the two dye sets on screen
  let bakeStart = 0, mat = null, mesh = null, tier = null, terrain = null, dye = null;
  const stats = { patches: 0, triangles: 0, terrainMs: 0, dyeBakes: 0, geoSize: 0, dyeSize: 0 };

  function build(q) {
    const T = TIER[q];
    if (T === tier) return;
    tier = T;
    const G = T.grid, pos = new Float32Array((G + 1) * (G + 1) * 3), idx = new Uint16Array(G * G * 6);
    for (let j = 0, o = 0; j <= G; j++) for (let i = 0; i <= G; i++) { pos[o++] = i; pos[o++] = j; o++; }
    for (let j = 0, o = 0; j < G; j++) for (let i = 0; i < G; i++) { const a = j * (G + 1) + i; idx.set([a, a + 1, a + G + 2, a, a + G + 2, a + G + 1], o); o += 6; }
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setIndex(new THREE.BufferAttribute(idx, 1));
    U.uGrid.value = G;
    U.uDetail.value = T.detail;
    // Going down a step keeps the baked textures and the compiled shader: a slow device must not pay for being slow.
    const g = Math.min(limit, T.geo), d = Math.min(limit, T.dye);
    if (!terrain || terrain.res < g) {
      if (!terrain) use(new TerrainBake(baker, ctx, sh.uniforms.uNoise, g));
      else if (!rising || rising.res < g) { rising?.dispose(); rising = new TerrainBake(baker, ctx, sh.uniforms.uNoise, g); }          // baked behind the one on show
    }
    if (!dye || dye.res < d) { dye?.dispose(); dye = new DyeBake(baker, ctx, sh.uniforms.uNoise, d); pair[0] = pair[1] = null; U.uDyeRes.value = stats.dyeSize = d; U.uHaveDye.value = 0; }
    if (!mesh) {
      mat = new THREE.ShaderMaterial({ uniforms: U, vertexShader: VERT, fragmentShader: FRAG, defines: { PACKED: baker.half ? 0 : 1 } });
      mesh = new THREE.Mesh(geo, mat); mesh.frustumCulled = false; scene.add(mesh);
    }
  }

  let rising = null;
  function use(t) { terrain = t; U.uGeo.value = t.geo.texture; U.uAux.value = t.aux.texture; U.uGeoRes.value = stats.geoSize = t.res; }
  // ---- patches ----------------------------------------------------------------------------------------------------
  const v = new Float64Array(3), planes = Array.from({ length: 5 }, () => new Float64Array(3));
  let count = 0, eyeR = 1, top = 1, reach = 0;
  const E = ctx.rig.eye;
  /** Half-spaces through the eye: left, right, bottom, top of the view, and what lies ahead of it. */
  function frustum() {
    const { right: r, up: u, back: b, shift: s } = ctx.rig, ty = Math.tan(ctx.rig.fov * Math.PI / 360), tx = ty * view.w / view.h;
    const cx = -2 * s.x / view.w * tx, cy = 2 * s.y / view.h * ty;
    const set = (p, x, y, z) => { const l = span3(x, y, z); p[0] = (r.x * x + u.x * y - b.x * z) / l; p[1] = (r.y * x + u.y * y - b.y * z) / l; p[2] = (r.z * x + u.z * y - b.z * z) / l; };
    set(planes[0], 1, 0, tx - cx); set(planes[1], -1, 0, tx + cx); set(planes[2], 0, 1, ty - cy); set(planes[3], 0, -1, ty + cy); set(planes[4], 0, 0, 1);
  }
  // lowest and highest ground under every patch, so that nearness counts from the real ground
  const n = ctx.grid.n, LV = Math.floor(Math.log2(n)), pyr = [];
  for (let l = 0; l <= LV; l++) pyr.push(new Float32Array(6 * 4 ** l * 2));
  let heights = null, counted = null;
  function* bounds(h) {
    heights = h;
    const N = 1 << LV, p = n + 2, P = ctx.grid.padIndex, fine = pyr[LV];
    for (let f = 0; f < 6; f++) { if (f % 2 === 0) yield; for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      // padded texels that bilinear reads inside this patch can touch
      const i0 = Math.floor(i * n / N + .5), i1 = Math.min(p - 1, Math.ceil((i + 1) * n / N + .5)), j0 = Math.floor(j * n / N + .5), j1 = Math.min(p - 1, Math.ceil((j + 1) * n / N + .5));
      let lo = Infinity, hi = 0;
      for (let y = j0; y <= j1; y++) for (let x = i0; x <= i1; x++) { const m = Math.max(0, h[P[(f * p + y) * p + x]]); if (m < lo) lo = m; if (m > hi) hi = m; }
      const o = ((f * N + j) * N + i) * 2; fine[o] = lo; fine[o + 1] = hi;
    } }
    yield;
    for (let l = LV - 1; l >= 0; l--) {
      const K = 1 << l, a = pyr[l], b = pyr[l + 1];
      for (let f = 0; f < 6; f++) for (let j = 0; j < K; j++) for (let i = 0; i < K; i++) {
        let lo = Infinity, hi = 0;
        for (let q = 0; q < 4; q++) { const o = ((f * K * 2 + j * 2 + (q >> 1)) * K * 2 + i * 2 + (q & 1)) * 2; lo = Math.min(lo, b[o]); hi = Math.max(hi, b[o + 1]); }
        const o = ((f * K + j) * K + i) * 2; a[o] = lo; a[o + 1] = hi;
      }
    }
  }
  // the walk keeps its own stack: a recursive one boxes every number it hands on, some 40 KB a picture
  const pile = new Float64Array(400); let deep = 0;
  const push = (f, a, b, size, level) => { pile[deep++] = f; pile[deep++] = a; pile[deep++] = b; pile[deep++] = size; pile[deep++] = level; };
  function visit() {
    const level = pile[--deep], size = pile[--deep], b = pile[--deep], a = pile[--deep], f = pile[--deep];
    dirs(f, a + size / 2, b + size / 2, v);
    let lo = 0, hi = 0;
    if (heights) {
      const l = Math.min(level, LV), K = 1 << l, i = Math.min(K - 1, Math.floor((a + size / 2 + 1) / 2 * K)), j = Math.min(K - 1, Math.floor((b + size / 2 + 1) / 2 * K)), o = ((f * K + j) * K + i) * 2;
      lo = pyr[l][o]; hi = pyr[l][o + 1];
      if (level > LV) { const h = Math.max(0, metres(heights, v[0], v[1], v[2])), w = (hi - lo) * size * n * 1.15; lo = Math.max(lo, h - w); hi = Math.min(hi, h + w); }
    }
    const half = size * .5556 * (level < 2 ? 1.12 : 1.02), mid = 1 + (lo + hi) * .5 * RELIEF * M;     // widest half diagonal, in radians
    const x = v[0] * mid - E.x, y = v[1] * mid - E.y, z = v[2] * mid - E.z, rad = span3(half * mid, (hi - lo) * .5 * RELIEF * M) + 1e-7;
    // below the horizon: the angle from the eye's own ground point is more than we could ever see
    const c = (v[0] * E.x + v[1] * E.y + v[2] * E.z) / eyeR;
    if (Math.acos(Math.min(1, Math.max(-1, c))) - half * 1.05 > reach) return;
    for (let i = 0; i < 5; i++) { const p = planes[i]; if (p[0] * x + p[1] * y + p[2] * z < -rad) return; }
    const dist = Math.max(span3(x, y, z) - rad, 0), range = size * .7854 * tier.split;
    if (level < DEEPEST && dist < range && count < MAX_PATCH - 80) {
      const s = size / 2;
      push(f, a + s, b + s, s, level + 1); push(f, a, b + s, s, level + 1); push(f, a + s, b, s, level + 1); push(f, a, b, s, level + 1);
      return;
    }
    if (count >= MAX_PATCH) return;
    const o = count++ * 6;
    patch[o] = a; patch[o + 1] = b; patch[o + 2] = size; patch[o + 3] = f;
    patch[o + 4] = range * 2 * .62; patch[o + 5] = range * 2 * .97;
  }
  function patches() {
    count = 0; eyeR = E.length();
    // how far round the curve the tallest mountain could still show
    reach = Math.acos(Math.min(1, 1 / Math.max(eyeR, 1))) + Math.acos(1 / top) + .002;
    frustum();
    for (let f = 0; f < 6; f++) for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) { push(f, i - 1, j - 1, 1, 1); while (deep) visit(); }
    geo.instanceCount = count; buf.clearUpdateRanges(); buf.addUpdateRange(0, count * 6); buf.needsUpdate = true;
    stats.patches = count; stats.triangles = count * tier.grid * tier.grid * 2;
  }

  // ---- which dye is on screen ---------------------------------------------------------------------------------------
  let mix = 0;
  function soak(dt) {
    // close to the ground, while years are pulled past by hand, the cloth keeps the dye it has until time stands still again
    const hold = ctx.app.headSpeed > 2 && !ctx.clock.playing && pair[0] && ctx.rig.dist * RADIUS_KM < 25;
    if (!hold) dye.step(view.a, view.b, ctx.opts.quality < 2 ? 3 : 6);
    if (!hold && view.next && dye.has(view.a) && dye.has(view.b)) dye.step(view.b, view.next, 1);          // the one after, a face a picture
    const a = dye.has(view.a), b = dye.has(view.b);
    const sa = a || pair[1] || pair[0], sb = b || sa;
    if (!sa) return;
    const want = a && b ? view.mix : 0;
    if (sa !== pair[0] || sb !== pair[1]) {
      // stepping on: what was the later frame is now the earlier one, so the picture has not changed yet
      if (sa === pair[1] && sa !== pair[0]) mix = 0;
      else if (sa !== pair[0]) mix = want;
      pair[0] = sa; pair[1] = sb; stats.dyeBakes++;
    }
    // a frame whose dye came late fades in over a few pictures instead of jumping
    mix += ctx.clock.playing ? (want - mix) * Math.min(1, dt * 20) : want - mix;
    dye.showA = pair[0]; dye.showB = pair[1];
    U.uDyeA.value = pair[0].dye.texture; U.uNetA.value = pair[0].net.texture;
    U.uDyeB.value = pair[1].dye.texture; U.uNetB.value = pair[1].net.texture;
    U.uDyeMix.value = pair[0] === pair[1] ? 0 : mix;
    U.uHaveDye.value = Math.min(1, U.uHaveDye.value + (ctx.app.opts.shot ? 1 : dt * 2.5));
  }

  // ---- overlays -----------------------------------------------------------------------------------------------------
  let ids = [0, 0];
  function overlay(dt) {
    const o = ctx.opts.overlay, first = Array.isArray(o) ? o[0] : o, second = Array.isArray(o) ? o[1] : null;
    const w = U.uOver.value, want = [IDS[first] || 0, IDS[second] || 0], step = ctx.app.opts.shot ? 1 : dt * 4;
    if (ids[0] !== want[0]) { w.y = Math.max(0, w.y - step * 1.6); if (w.y <= 0 || !ids[0]) ids[0] = w.x = want[0]; }
    else w.y = ids[0] ? Math.min(1, w.y + step) : 0;
    if (ids[1] !== want[1]) { w.w = Math.max(0, w.w - step * 1.6); if (w.w <= 0 || !ids[1]) ids[1] = w.z = want[1]; }
    else w.w = ids[1] ? Math.min(1, w.w + step) : 0;
  }

  let grown = false;
  const offs = [ctx.bus.on('quality', q => build(q)), ctx.bus.on('data', e => { if (e.name === 'sites') grown = true; })];
  ctx.globe = { legend, folkColor: sh.folkColor, folkCss: sh.folkCss, stats,
    land: { uGeo: U.uGeo, uGeoRes: U.uGeoRes, packed: !baker.half },          // the baked heights, for layers that must know where the painted shore is
    /** Time, in recording frames, that the dye on screen shows. */
    debugDye: () => pair[0]?.frame && pair[1]?.frame ? pair[0].frame.i + (pair[1].frame.i - pair[0].frame.i) * U.uDyeMix.value : null,
    cut(dir, km = 0) { const c = U.uCut.value; if (dir) c.set(dir.x, dir.y, dir.z, km / RADIUS_KM); else c.w = 0; } };
  build(ctx.opts.quality);

  // The stand-in globe stays up until this one can be drawn whole: shaders built in the background, land baked.
  mesh.visible = false;
  const pause = ms => new Promise(ok => setTimeout(ok, ms));
  if (renderer.compileAsync) { mesh.visible = true; await Promise.race([renderer.compileAsync(mesh, camera, scene).catch(() => {}), pause(12000)]); mesh.visible = false; }
  for (let i = 0; i < 200 && !view.land; i++) await pause(30);
  for (let i = 0; i < 20 && !Object.keys(data.sites).length; i++) await pause(30);        // towns decide where the shore may not cut in
  function newLand(land) {
    terrain.start(land); bakeStart = performance.now(); terrain.todo.push(() => heed(land));
  }
  /** How high the ground is, for what of it can be in the picture. */
  function* heed(land) {
    let hi = 0; for (let i = 0; i < land.height.length; i++) if (land.height[i] > hi) hi = land.height[i];
    top = 1 + hi * RELIEF * M; yield* bounds(land.height);
  }
  if (view.land) { newLand(view.land); while (!terrain.done) { terrain.step(); await pause(0); } stats.terrainMs = performance.now() - bakeStart; }
  return {
    update(view, dt) {
      const land = view.land;
      if (land && (terrain.key !== land.key || grown && terrain.outgrown())) newLand(land);
      if (terrain.done) grown = false;
      if (!terrain.done) { terrain.step(); if (terrain.done) stats.terrainMs = performance.now() - bakeStart; }
      else if (rising && land) { if (rising.key !== land.key) rising.start(land); rising.step(); if (rising.done) { const old = terrain; use(rising); rising = null; old.dispose(); } }
      if (view.a && view.a !== counted) { counted = view.a; const t = counted.sites; let big = 0; for (let r = 0; r < t.n; r++) big = Math.max(big, t.at(r, data.S.pop)); const u = Math.min(1, Math.max(0, Math.log10(Math.max(1, big) / 150) / 1.5)); U.uCity.value = u * u * (3 - 2 * u); }
      if (view.a && tex.ready) soak(dt);
      overlay(dt);
      const hi = U.uEyeHi.value, lo = U.uEyeLo.value;
      hi.set(Math.fround(E.x), Math.fround(E.y), Math.fround(E.z)); lo.set(E.x - hi.x, E.y - hi.y, E.z - hi.z);
      U.uPx.value = 2 * Math.tan(ctx.rig.fov * Math.PI / 360) / (view.h * view.dpr);
      U.uTime.value = view.time % 3600; U.uEyeH.value = view.height_km;
      patches();
      mesh.visible = terrain.key !== null;
    },
    /** Screenshots wait for the terrain and for the dye of the frame on show. */
    warm() { return dye.sets.flatMap(s => [s.dye, s.net].map(t => [() => renderer.initRenderTarget(t)])); },
    ready() { return terrain.done && !rising && !!view.a && !!dye.has(view.a) && !!dye.has(view.b) && dye.measured === data.busiest.version && dye.has(view.a).face >= 6 && dye.has(view.b).face >= 6 && pair[0] === dye.has(view.a); },
    dispose() {
      offs.forEach(f => f()); scene.remove(mesh); geo.dispose(); mat.dispose(); terrain.dispose(); rising?.dispose(); dye.dispose(); baker.dispose();
      if (ctx.surface?.detail === follow) ctx.surface.detail = null;
      if (ctx.globe?.stats === stats) ctx.globe = null;
    }
  };

  function legend(name) {
    const css = (r, g, b) => `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`;
    const F = n => ({ goods: { lo: .01, hi: 2000 }, power: { lo: .01, hi: 5000 } })[n];
    const at = (f, b) => { const v = f.lo * Math.pow(f.hi / f.lo, b); return v >= 100 ? Math.round(v / 10) * 10 : v >= 10 ? Math.round(v) : +v.toPrecision(1); };
    switch (name) {
      case 'heat': return { title: 'Temperature', unit: '\u00b0C', stops: [['-35', css(.17, .24, .44)], ['-10', css(.44, .55, .67)], ['0', css(.94, .86, .7)], ['15', css(.91, .70, .47)], ['25', css(.88, .55, .27)], ['35', css(.56, .14, .11)]] };
      case 'water': return { title: 'Water in the soil', unit: '', stops: [['dry', css(.76, .55, .33)], ['fair', css(.9, .84, .68)], ['soaked', css(.12, .39, .5)], ['river', css(.08, .27, .42)], ['snow or ice', css(.97, .97, .97)]] };
      case 'goods': { const f = F('goods'); return { title: 'Goods passing through', unit: 't/week', stops: [[String(at(f, .15)), css(.85, .72, .61)], [String(at(f, .5)), css(.74, .46, .30)], [String(at(f, 1)), css(.32, .11, .13)]] }; }
      case 'folk': return { title: 'Who lives where', unit: '', stops: [] };
      case 'power': { const f = F('power'); return { title: 'Machine power', unit: 'kW', stops: [[String(at(f, .1)), css(.48, .41, .38)], [String(at(f, .5)), css(.75, .52, .26)], [String(at(f, 1)), css(1, .89, .58)]] }; }
    }
    return null;
  }
}
