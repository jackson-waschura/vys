// Space, stars, sun, the edge of the air, clouds that gather where the ground is moist, and rain or snow under them.
//
// The recording keeps the season's average weather and not single days, so when it rains is made up here: more often
// where the ground is moist, never where it is parched, and as snow when the season is that cold.
import * as THREE from 'three';
import { Probe } from '../probe.js';
import { shared } from '../shaders/globe-common.js';
import { M } from '../grid.js';
import { hash } from '../land/noise.js';
import { Baker, bakeClouds, CoverBake } from '../shaders/globe-bake.js';
import { SKY_VERT, SKY_FRAG, CLOUD_VERT, CLOUD_FRAG, FALL_VERT, FALL_FRAG } from '../shaders/globe-sky.js';

const SHELL = 1.024;
const smooth = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };

export function create(ctx) {
  const { scene, rig, tex, view, opts } = ctx, sh = shared(ctx), S = sh.uniforms;
  const U = {
    ...tex.uniforms, ...S, uRight: { value: rig.right }, uUp: { value: rig.up }, uBack: { value: rig.back }, uLens: { value: new THREE.Vector4() },
    uEye: { value: new THREE.Vector3() }, uEyeHi: { value: new THREE.Vector3() }, uEyeLo: { value: new THREE.Vector3() }, uTime: { value: 0 }, uEyeH: { value: 900 }, uPx: { value: .001 },
    uVeil: { value: 0 }, uShell: { value: SHELL }, uFade: { value: 0 }
  };
  const quad = new THREE.BufferGeometry();
  quad.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
  const sky = new THREE.Mesh(quad, new THREE.ShaderMaterial({ uniforms: U, vertexShader: SKY_VERT, fragmentShader: SKY_FRAG, depthWrite: false, depthFunc: THREE.LessEqualDepth }));
  sky.frustumCulled = false; sky.renderOrder = 1;                // after the ground, so hidden sky costs nothing
  const baker = new Baker(ctx.renderer), res = [256, 384, 512, 768][opts.quality] || 384;
  const wool = bakeClouds(baker, S.uNoise, res, ctx.grid.n);
  S.uClouds.value = wool.texture; const cover = new CoverBake(baker, tex, S); S.uCover.value = cover.texture;
  const ball = new THREE.IcosahedronGeometry(1, 24), clouds = new THREE.Mesh(ball, new THREE.ShaderMaterial({
    uniforms: U, vertexShader: CLOUD_VERT, fragmentShader: CLOUD_FRAG, transparent: true, depthWrite: false, depthTest: false }));          // seen from above all of it, so no peak may stick through it like torn paper; its far side is turned away and not drawn
  clouds.frustumCulled = false; clouds.renderOrder = 20;
  // ---- what falls ----
  const DROPS = [2400, 4400, 7000, 10000], fallGeo = new THREE.InstancedBufferGeometry(), seeds = new Float32Array(DROPS[3] * 4); for (let i = 0; i < seeds.length; i++) seeds[i] = hash(i, 5);
  fallGeo.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); fallGeo.setIndex([0, 1, 2, 0, 2, 3]); fallGeo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seeds, 4));
  const FU = { uEast: { value: new THREE.Vector3(1, 0, 0) }, uUpward: { value: new THREE.Vector3(0, 0, 1) }, uSouth: { value: new THREE.Vector3(0, 1, 0) }, uShift: { value: new THREE.Vector3() }, uAhead: { value: new THREE.Vector3() }, uSunDir: S.uSunDir, uBox: { value: new THREE.Vector4(40, 0, 0, .001) }, uTime: U.uTime, uMetre: { value: M } };
  const fall = new THREE.Mesh(fallGeo, new THREE.ShaderMaterial({ uniforms: FU, vertexShader: FALL_VERT, fragmentShader: FALL_FRAG, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
  fall.frustumCulled = false; fall.renderOrder = 21; fall.visible = false;
  const was = new THREE.Vector3(), step = new THREE.Vector3(); let wet = 0;
  /** How hard it comes down now at a cell, 0..1. Showers last about a minute. */
  function shower(cell, moist, seconds) {
    if (opts.weather !== undefined) return opts.weather;
    const k = seconds / 70, i = Math.floor(k), f = k - i, a = hash(cell >> 3, i, 91), b = hash(cell >> 3, i + 1, 91), x = a + (b - a) * f * f * (3 - 2 * f);
    return smooth(1.02 - .36 * smooth(.22, .85, moist), 1.2 - .36 * smooth(.22, .85, moist), x);
  }
  function weather(view, dt) {
    const e = rig.eye, d = rig.dist / M, near = 1 - smooth(350, 1100, d); let want = 0, cold = 0;
    if (near > 0 && view.a) {
      const f = view.focus, c = ctx.grid.locate(f.x, f.y, f.z), m = view.a.field('moist'), t = view.a.field('temp'), l = ctx.data.lut?.temp;
      if (m && t && l) { want = shower(c, m[c] / 255, view.time) * near; cold = 1 - smooth(-1, 2.5, l[t[c]]); }
    }
    wet += (want - wet) * (ctx.app.opts.shot ? 1 : Math.min(1, dt * .8)); fall.visible = wet > .02 && opts.clouds !== false && !bare; if (!fall.visible) { was.copy(e); return; }
    const up = FU.uUpward.value.copy(e).normalize(), x = FU.uEast.value, z = FU.uSouth.value, s = FU.uShift.value;
    x.addScaledVector(up, -x.dot(up)); if (x.lengthSq() < .01) x.copy(rig.right); x.normalize(); z.crossVectors(x, up);          // carried along with the eye: no direction is north, or it would whirl at the poles
    step.copy(e).sub(was).multiplyScalar(1 / M); was.copy(e); s.x = (s.x + step.dot(x)) % 5780; s.y = (s.y + step.dot(up)) % 5780; s.z = (s.z + step.dot(z)) % 5780;
    const b = rig.back, o = -.42; FU.uAhead.value.set(b.dot(x) * o, b.dot(up) * o, b.dot(z) * o);
    FU.uBox.value.set(d, cold, wet, 2 * Math.tan(rig.fov * Math.PI / 360) / view.h); fallGeo.instanceCount = DROPS[opts.quality] || 4400;
  }
  scene.add(sky, clouds, fall);
  // while the exam looks at one kind alone there is no sky behind it
  let bare = false; const offProbe = (ctx.probe ||= new Probe()).register('sky', { kinds: [], items() {}, mask(kind) { bare = kind !== null; sky.visible = !bare; if (bare) clouds.visible = fall.visible = false; } });
  let wind = 0, seeThrough = 0;                                  // a measuring overlay clears the sky
  return {
    update(view, dt) {
      const t = Math.tan(rig.fov * Math.PI / 360), tx = t * view.w / view.h, e = rig.eye;
      U.uLens.value.set(tx, t, -2 * rig.shift.x / view.w * tx, 2 * rig.shift.y / view.h * t);
      U.uEye.value.copy(e);
      const hi = U.uEyeHi.value; hi.set(Math.fround(e.x), Math.fround(e.y), Math.fround(e.z)); U.uEyeLo.value.set(e.x - hi.x, e.y - hi.y, e.z - hi.z);
      U.uTime.value = view.time % 3600; U.uEyeH.value = view.height_km; U.uPx.value = 2 * t / (view.h * view.dpr);
      // the wind blows a little on its own and faster while the seasons run
      wind += dt * (.006 + (ctx.clock.playing ? .010 : 0));
      const a = wind % 1, b = (wind + .5) % 1;
      S.uCloudTime.value.set(a - .5, b - .5, 1 - Math.abs(a * 2 - 1), view.time % 3600);
      S.uCloudLat.value = view.sun.z * .6;
      // from above they are weather; lower down they would only be in the way
      const on = opts.clouds === false ? 0 : smooth(70, 420, view.height_km) * (1 - (seeThrough = Math.min(1, Math.max(0, seeThrough + (opts.overlay ? dt : -dt) * 3))));
      S.uCloudOn.value = on; U.uFade.value = on;
      clouds.visible = on > .01 && !bare; if (on > .01) cover.update(!!ctx.app.opts.shot);
      let ash = 0;
      if (view.a) { const f = view.a.field('ash'), g = view.b.field('ash'); if (f) { const c = ctx.grid.locate(e.x, e.y, e.z); ash = (f[c] * (1 - view.mix) + g[c] * view.mix) / 255; } }
      weather(view, dt);
      U.uVeil.value += (Math.max(ash * .8, wet * .55) - U.uVeil.value) * Math.min(1, dt * 3);
    },
    dispose() { offProbe(); scene.remove(sky, clouds, fall); fallGeo.dispose(); fall.material.dispose(); quad.dispose(); ball.dispose(); sky.material.dispose(); clouds.material.dispose(); wool.dispose(); cover.dispose(); baker.dispose(); }
  };
}
