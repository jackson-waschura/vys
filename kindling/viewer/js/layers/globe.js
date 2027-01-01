// The planet as dyed cloth, from orbit down to the ground, with its seas, lakes and rivers. Where everything lies comes from
// the land (land/index.js) as squares: layers/squares.js. Look: shaders/globe-surface.js. The peoples' dye: shaders/globe-bake.js.
//
// ctx.opts.overlay chooses a measuring layer: null | 'heat' | 'water' | 'goods' | 'folk' | 'power', or two of them as
// ['heat', 'goods']: the first colours the cloth, the second is drawn over it as stitches sized by value.
// ctx.globe (set here):
//   up(x, y, z)       metres above the sea of the ground as it is drawn now in a direction (the water where there is sea or lake). NaN before the first square
//   version           grows when squares came or went
//   legend(name)      {title, unit, stops: [[label, css colour], ...]} for a panel that explains an overlay; heat, goods and power: ui/view.js, ui/measures.js
//   folkColor(hue)    [r, g, b] 0..1 of a people, and folkCss(hue): the very colours on the cloth
//   stats             {patches, triangles, terrainMs, dyeBakes, ..} for the debug panel
import * as THREE from 'three';
import { RELIEF, M } from '../grid.js';
import { shared } from '../shaders/globe-common.js';
import { Baker, DyeBake, bakeFine, coverOf, groveTable } from '../shaders/globe-bake.js';
import { VERT, FRAG, WATER_VERT, WATER_FRAG } from '../shaders/globe-surface.js';
import { WET, heatCss } from '../shaders/heat.js';
import { seasonOf } from '../shaders/season.js';
import { paintOf } from '../paint.js';
import { Probe } from '../probe.js';
import { Squares, N, DEEPEST, PT, spacing } from './squares.js';
import { seats } from '../land/seats.js';

const IDS = { heat: 1, water: 2, goods: 3, folk: 4, power: 5 };
// dye: points along a face; squares: about how many should fill the picture; slots: how many are kept; take: how many may come in one picture
const TIER = [{ dye: 384, detail: 0, squares: 70, take: 4 }, { dye: 512, detail: 1, squares: 100, take: 5 }, { dye: 768, detail: 1, squares: 170, take: 8 }, { dye: 1024, detail: 1, squares: 260, take: 12 }];

export async function create(ctx) {
  const { scene, camera, tex, data, view, renderer, rig } = ctx, sh = shared(ctx), E = rig.eye, V3 = () => new THREE.Vector3();
  const baker = new Baker(renderer), limit = renderer.capabilities.maxTextureSize, gl = renderer.getContext(), layers = gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS);
  const lohi = n => { const f = data.manifest.fields.find(x => x.name === n) || { lo: 0, hi: 1 }; return new THREE.Vector2(f.lo, f.hi); };
  const paint = paintOf(ctx), fineCloth = bakeFine(baker, renderer), cover = coverOf(ctx, sh.uniforms);
  const source = ctx.land;
  const squares = new Squares(source, { slots: Math.min(layers, ctx.opts.quality < 2 ? 768 : 1200), points: Math.min(layers, 160), towns: () => seats(data.sites).values() });
  const U = {
    ...tex.uniforms, ...sh.uniforms, ...paint.uniforms, ...seasonOf(ctx),
    uPos: { value: squares.pos }, uAtt: { value: squares.att }, uInfo: { value: squares.table }, uRiver: { value: squares.river },
    uDyeA: { value: null }, uDyeB: { value: null }, uNetA: { value: null }, uNetB: { value: null }, uDyeRes: { value: 1 }, uDyeMix: { value: 0 }, uHaveDye: { value: 0 },
    uPx: { value: .001 }, uDpr: { value: 1 }, uTime: { value: 0 }, uEyeH: { value: 900 }, uEyeHi: { value: V3() }, uEyeLo: { value: V3() }, uRight: { value: rig.right }, uUp: { value: rig.up },
    uOver: { value: new THREE.Vector4(0, 0, 0, 0) }, uTemp: { value: lohi('temp') }, uHigh: { value: new THREE.Vector2(400, 1600) }, uDetail: { value: 1 }, uMask: { value: 0 },
    uTurf: { value: fineCloth.turf.texture }, uWave: { value: fineCloth.wave.texture }, uGrove: { value: groveTable() }
  };

  // ---- one square of net, drawn once for every square of ground, with a skirt that hides hair cracks between neighbours
  const net = new THREE.InstancedBufferGeometry(); {
    const pos = [], idx = [], g = N + 1; for (let v = 0; v <= N; v++) for (let u = 0; u <= N; u++) pos.push(u, v, 0);
    for (let v = 0; v < N; v++) for (let u = 0; u < N; u++) { const a = v * g + u; idx.push(a, a + 1, a + g, a + 1, a + g + 1, a + g); }                      // cut from (u+1, v) to (u, v+1), as the rivers expect
    const rim = []; for (let i = 0; i < N; i++) rim.push([i, 0]); for (let i = 0; i < N; i++) rim.push([N, i]); for (let i = N; i > 0; i--) rim.push([i, N]); for (let i = N; i > 0; i--) rim.push([0, i]);
    const first = pos.length / 3; for (const z of [1, 2]) for (const [u, v] of rim) pos.push(u, v, z); for (let i = 0; i < rim.length; i++) { const j = (i + 1) % rim.length, a = first + i, b = first + j, c = a + rim.length, d = b + rim.length; idx.push(a, c, b, b, c, d); }
    net.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); net.setIndex(idx); net.instanceCount = 0;
  }
  const mat = new THREE.ShaderMaterial({ uniforms: U, vertexShader: VERT, fragmentShader: FRAG.replace('/*PAINT*/', () => paint.GLSL), side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(net, mat); mesh.frustumCulled = false; mesh.name = 'ground'; mesh.visible = false; scene.add(mesh);
  const run = new THREE.InstancedBufferGeometry(), seg = new THREE.InstancedBufferAttribute(squares.seg, 2).setUsage(THREE.DynamicDrawUsage); run.setAttribute('position', new THREE.Float32BufferAttribute([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0], 3)); run.setAttribute('aSeg', seg); run.setIndex([0, 1, 2, 0, 2, 3]); run.instanceCount = 0;
  const water = new THREE.Mesh(run, new THREE.ShaderMaterial({ uniforms: U, vertexShader: WATER_VERT, fragmentShader: WATER_FRAG, transparent: true, depthWrite: false, side: THREE.DoubleSide })); water.frustumCulled = false; water.renderOrder = 1; water.name = 'rivers'; water.visible = false; scene.add(water);

  const pair = [null, null], stats = { patches: 0, triangles: 0, terrainMs: 0, dyeBakes: 0, dyeSize: 0, rivers: 0, waiting: 0, kept: 0 };                  // pair: the two dye sets on screen
  let tier = null, dye = null, finer = null;                       // finer: a larger dye that is still being painted; the old one stays on the cloth until it is done, or all colours went out for half a second whenever the page took a step up
  function build(q) {
    const T = TIER[q]; if (T === tier) return; tier = T; U.uDetail.value = T.detail; const d = Math.min(limit, T.dye);
    // going down a step keeps the baked textures: a slow device must not pay for being slow
    if (dye && Math.max(dye.res, finer?.res || 0) >= d) return; const n = new DyeBake(baker, ctx, sh.uniforms.uNoise, d); finer?.dispose(); finer = null; if (pair[0]) finer = n; else { dye?.dispose(); dye = n; U.uDyeRes.value = stats.dyeSize = d; }
  }

  // ---- which squares ------------------------------------------------------------------------------------------------
  const planes = Array.from({ length: 5 }, () => new Float64Array(3)), near = new Float64Array(DEEPEST + 1); let eyeR = 1, reach = 0;
  /** Half-spaces through the eye: left, right, bottom, top of the view, and what lies ahead of it. */
  function frustum() {
    const { right: r, up: u, back: b, shift: s } = rig, ty = Math.tan(rig.fov * Math.PI / 360), tx = ty * view.w / view.h, cx = -2 * s.x / view.w * tx, cy = 2 * s.y / view.h * ty;
    const set = (p, x, y, z) => { const l = Math.sqrt(x * x + y * y + z * z); p[0] = (r.x * x + u.x * y - b.x * z) / l; p[1] = (r.y * x + u.y * y - b.y * z) / l; p[2] = (r.z * x + u.z * y - b.z * z) / l; };
    set(planes[0], 1, 0, tx - cx); set(planes[1], -1, 0, tx + cx); set(planes[2], 0, 1, ty - cy); set(planes[3], 0, -1, ty + cy); set(planes[4], 0, 0, 1);
  }
  const see = (x, y, z, r, c, half, top, K, slack) => {
    const a = (c[0] * E.x + c[1] * E.y + c[2] * E.z) / eyeR; if (Math.acos(a > 1 ? 1 : a < -1 ? -1 : a) - half > reach + (top > 1 ? Math.acos(1 / top) : 0)) return false;              // beyond the horizon
    for (let i = 0; i < 5; i++) {
      const p = planes[i]; if (p[0] * x + p[1] * y + p[2] * z < -r) return false;
      if (K && Math.max(p[0] * K[0] + p[1] * K[1] + p[2] * K[2], p[0] * K[3] + p[1] * K[4] + p[2] * K[5], p[0] * K[6] + p[1] * K[7] + p[2] * K[8], p[0] * K[9] + p[1] * K[10] + p[2] * K[11]) < -slack) return false;
    }
    return true;
  };
  /** Points about 2 to 4 CSS pixels apart on a phone; farther apart on a big screen and where the ground is seen from the side, so that the number of squares stays the same. */
  function select(dt) {
    // while the camera stands still and no square comes, everything found for the last picture holds: the same rows, the same stretches of river
    let same = squares.steady && !ctx.app.opts.shot, k = 0; const say = x => { if (was[k] !== x) { was[k] = x; same = false; } k++; }; for (const a of [E, rig.right, rig.up, rig.back, view.focus]) { say(a.x); say(a.y); say(a.z); } say(rig.shift.x); say(rig.shift.y); say(rig.fov); say(rig.dist); say(view.w); say(view.h); say(tier.squares); if (same) { stats.waiting = squares.wanted.size; return; }
    eyeR = E.length(); reach = Math.acos(Math.min(1, 1 / eyeR)) + .002; frustum();
    const px = 2 * Math.tan(rig.fov * Math.PI / 360) / view.h, apart = Math.min(9, Math.max(2.6, 1.42 * Math.sqrt(view.w * view.h * 1.35 / (tier.squares * N * N)))) * (1 + 1.1 * (1 - rig.back.dot(E) / eyeR)); for (let l = 0; l <= DEEPEST; l++) near[l] = spacing(l) * M / (apart * px); near[DEEPEST] = 0;
    squares.choose(E, see, near, dt, !!ctx.app.opts.shot);
    { const f = view.focus, w = rig.dist * Math.tan(rig.fov * Math.PI / 360) * .55; ahead[0].copy(f); for (let k = 1; k < 5; k++) ahead[k].copy(f).addScaledVector(rig.right, k < 3 ? (k * 2 - 3) * w * view.w / view.h : 0).addScaledVector(rig.up, k < 3 ? 0 : (k * 2 - 7) * w).normalize(); squares.scout(ahead); }
    net.instanceCount = squares.count; run.instanceCount = squares.segs; if (drawn !== squares.segVersion) { drawn = squares.segVersion; seg.clearUpdateRanges(); seg.addUpdateRange(0, Math.max(1, squares.segs) * 2); seg.needsUpdate = true; }
    stats.patches = squares.count; stats.triangles = squares.count * N * N * 2; stats.rivers = squares.segs; stats.waiting = squares.wanted.size; stats.kept = squares.map.size;
  }
  let drawn = -1; const was = new Float64Array(22).fill(NaN), ahead = Array.from({ length: 5 }, V3);

  // ---- which dye is on screen ---------------------------------------------------------------------------------------
  let mix = 0;
  function soak(dt) {
    // close to the ground, while years are pulled past by hand, the cloth keeps the dye it has until time stands still again
    const hold = ctx.app.headSpeed > 2 && !ctx.clock.playing && pair[0] && rig.dist < 25 / 300;
    if (finer && !hold) { finer.step(view.a, view.b, ctx.opts.quality < 2 ? 2 : 6); if (view.a && view.b && finer.has(view.a) && finer.has(view.b)) { dye.dispose(); dye = finer; finer = null; pair[0] = dye.has(view.a); pair[1] = dye.has(view.b); mix = view.mix; U.uDyeRes.value = stats.dyeSize = dye.res; } }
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

  // ---- by night: the towns nearest to the place looked at, each a pool of light on the ground. There is room for eight. One that is about to lose its place to a nearer one is already dark, and light comes and goes within a second
  const seat = new THREE.Vector3(), held = Array.from({ length: 8 }, () => ({ uid: -1, d: new THREE.Vector3(), a: 9e9, r: 1, on: 0, pop: 0, pw: 0 })); let when = 0, ninth = 9e9;
  function lamps(dt) {
    const U8 = U.uTown.value, f = view.focus, T = view.a?.sites, S = data.S, h = view.height_km, still = !!ctx.app.opts.shot; if (h > 420 || !T || f.dot(view.sun) > .45) { U.uTowns.value = 0; for (const l of held) { l.uid = -1; l.on = 0; } return; }
    if (when-- <= 0 || still) {
      when = 12; const near = []; for (let r = 0; r < T.n; r++) { const uid = Math.round(T.at(r, S.uid)); if (!ctx.home(uid, seat)) continue; const a = seat.distanceTo(f) * 300; if (a < 60 + h * 2) near.push({ uid, a, r }); }
      near.sort((a, b) => a.a - b.a || a.uid - b.uid); ninth = near.length > 8 ? near[8].a : 9e9; near.length = Math.min(8, near.length);
      for (const l of held) if (!near.some(n => n.uid === l.uid)) l.gone = true; else l.gone = false;
      for (const n of near) { let l = held.find(l => l.uid === n.uid); if (!l) { l = held.find(l => l.uid < 0 || l.gone && (l.on < .02 || still)); if (!l) continue; l.uid = n.uid; l.on = 0; l.gone = false; } ctx.home(n.uid, l.d); l.pop = T.at(n.r, S.pop); l.pw = T.at(n.r, S.power); const g = squares.up(l.d.x, l.d.y, l.d.z); l.r = 1 + Math.max(0, g === g ? g : 0) * RELIEF * M; }
    }
    const deep = Math.log(Math.max(h, .3)), up = THREE.MathUtils.smoothstep(6.2 - deep, 0, 3), step = still ? 1 : dt / .7; let n = 0;          // nothing at 400 km, all of it from some twenty on; less again where the town fills the picture and its windows light the streets themselves: a great town sooner and by more
    for (const l of held) {
      if (l.uid < 0) continue; l.on = l.gone ? Math.max(0, l.on - step) : Math.min(1, l.on + step); if (l.gone && !l.on) { l.uid = -1; continue; }
      const a = l.d.distanceTo(f) * 300, last = ninth > 1e9 ? 1 : 1 - THREE.MathUtils.smoothstep(a, ninth * .72, ninth), wide = 210 + 14 * Math.sqrt(l.pop), over = Math.max(0, Math.log(wide / 380)), least = Math.min(.2, .5 * (380 / wide) ** 1.1), yields = least + (1 - least) * THREE.MathUtils.smoothstep(Math.log(Math.max(h, .3) * 1000 / wide), 1.7 + over, 4.3 + over);
      U8[n].set(l.d.x * l.r - E.x, l.d.y * l.r - E.y, l.d.z * l.r - E.z, up * yields * last * l.on * l.on * (3 - 2 * l.on) * Math.min(.88, .35 + .22 * Math.log10(1 + l.pop))); U.uTownR.value[n++].set(wide, Math.min(1, Math.max(0, Math.log10(1 + l.pw / Math.max(1, l.pop) * 10) / 2)));
    }
    U.uTowns.value = n;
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

  const offs = [ctx.bus.on('quality', q => build(q)), ctx.bus.on('data', e => { if (e.name === 'sites') { dye?.anew(); finer?.anew(); squares.rerank(); } }), source.on(() => { dye?.anew(); finer?.anew(); })]; source.opening.then(o => { if (o && !ctx.app.closed) { dye?.anew(); finer?.anew(); } });
  ctx.globe = { legend, folkColor: sh.folkColor, folkCss: sh.folkCss, stats, up: (x, y, z) => squares.up(x, y, z), get version() { return squares.version; }, squares,
    /** Time, in recording frames, that the dye on screen shows. */
    debugDye: () => pair[0]?.frame && pair[1]?.frame ? pair[0].frame.i + (pair[1].frame.i - pair[0].frame.i) * U.uDyeMix.value : null };
  build(ctx.opts.quality);

  // ---- for the picture exam: what is water, what is wood by its colour, and every stretch of river that is drawn
  let masked = null; const ends = [new Float64Array(3), new Float64Array(3)], item = { kind: 'river', id: '', what: 'river', dir: new Float64Array(3), up: 0, size: [0, 0, 0], yaw: 0, alpha: 1, mark: false };
  const offProbe = (ctx.probe ||= new Probe()).register('globe', { kinds: ['sea', 'river', 'wood'], mask(kind) { masked = kind; U.uMask.value = kind === 'sea' ? 1 : kind === 'river' ? 2 : kind === 'wood' ? 3 : 0; show(); },
    items(kind, visit) {
      if (kind !== 'river') return; const { R, seg: s } = squares;
      for (let k = 0; k < squares.segs; k++) {
        const t = squares.list[s[k * 2 + 1]], p = s[k * 2]; for (let e = 0; e < 2; e++) { const o = (p + e) * PT * 4, x = R[o] + t.c[0], y = R[o + 1] + t.c[1], z = R[o + 2] + t.c[2], l = 1 / Math.sqrt(x * x + y * y + z * z); ends[e][0] = x * l; ends[e][1] = y * l; ends[e][2] = z * l; }
        const [a, b] = ends, d = item.dir; let l = 0, w = 0; for (let i = 0; i < 3; i++) { d[i] = a[i] + b[i]; l += d[i] * d[i]; w += (a[i] - b[i]) ** 2; } l = 1 / Math.sqrt(l); for (let i = 0; i < 3; i++) d[i] *= l; const o = p * PT * 4; item.id = `${R[o + 11]}/${R[o + 7].toFixed(0)}/${d[0].toFixed(7)}/${d[1].toFixed(7)}/${d[2].toFixed(7)}`; item.size[0] = Math.sqrt(w) / M; item.size[2] = R[o + 3] * 2; visit(item);
      }
    } });
  function show() { const on = squares.count > 0; mesh.visible = on && (masked === null || masked === 'sea' || masked === 'river' || masked === 'wood' || paint.shows(masked)); water.visible = on && squares.segs > 0 && (masked === null || masked === 'river'); }

  // The stand-in globe stays up until this one can be drawn whole: shaders built in the background, the first squares there.
  const pause = ms => new Promise(ok => setTimeout(ok, ms)), began = performance.now();
  if (renderer.compileAsync) { mesh.visible = water.visible = true; await Promise.race([renderer.compileAsync(scene, camera).catch(() => {}), pause(12000)]); mesh.visible = water.visible = false; }
  for (let i = 0; i < 400 && squares.map.size < 96 && !ctx.app.closed; i++) { squares.take(200); await pause(30); }
  stats.terrainMs = performance.now() - began;
  return {
    update(view, dt) {
      squares.take(ctx.app.opts.shot ? 64 : tier.take, ctx.app.opts.shot ? Infinity : 4); squares.ease(ctx.app.opts.shot ? 9 : dt);
      if (view.a && tex.ready) soak(dt);
      cover.update(!!ctx.app.opts.shot, ctx.app.frames); lamps(dt);
      if (source.high) U.uHigh.value.fromArray(source.high); overlay(dt);
      const hi = U.uEyeHi.value, lo = U.uEyeLo.value; hi.set(Math.fround(E.x), Math.fround(E.y), Math.fround(E.z)); lo.set(E.x - hi.x, E.y - hi.y, E.z - hi.z);
      U.uPx.value = 2 * Math.tan(rig.fov * Math.PI / 360) / (view.h * view.dpr); U.uDpr.value = view.dpr; U.uTime.value = view.time % 3600; U.uEyeH.value = view.height_km;
      select(dt); show();
    },
    /** Screenshots wait for the ground and for the dye of the frame on show. */
    warm() { return dye.sets.flatMap(s => [s.dye, s.net].map(t => [() => renderer.initRenderTarget(t)])); },
    ready() { return !finer && source.settled && squares.calm && !!view.a && !!dye.has(view.a) && !!dye.has(view.b) && dye.has(view.a).face >= 6 && dye.has(view.b).face >= 6 && pair[0] === dye.has(view.a); },
    dispose() {
      offs.forEach(f => f()); offProbe(); squares.dispose(); scene.remove(mesh, water); net.dispose(); run.dispose(); mat.dispose(); water.material.dispose(); dye.dispose(); finer?.dispose(); cover.dispose(); for (const t of Object.values(fineCloth)) t.dispose(); U.uGrove.value.dispose(); baker.dispose();
      if (ctx.globe?.stats === stats) ctx.globe = null;
    }
  };

  function legend(name) {
    switch (name) {
      case 'water': return { title: 'Water in the soil', unit: '%', even: WET.map(([v, c]) => [v * 100, heatCss(c)]), marks: [0, 25, 50, 75, 100] };
      case 'folk': return { title: 'Who lives where', unit: '', stops: [] };
    }
    return null;
  }
}
