// Space, stars, sun, the edge of the air, and clouds that gather where the ground is moist.
import * as THREE from 'three';
import { shared } from '../shaders/globe-common.js';
import { Baker, bakeClouds } from '../shaders/globe-bake.js';
import { SKY_VERT, SKY_FRAG, CLOUD_VERT, CLOUD_FRAG } from '../shaders/globe-sky.js';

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
  S.uClouds.value = wool.texture;
  const ball = new THREE.IcosahedronGeometry(1, 24), clouds = new THREE.Mesh(ball, new THREE.ShaderMaterial({
    uniforms: U, vertexShader: CLOUD_VERT, fragmentShader: CLOUD_FRAG, transparent: true, depthWrite: false }));
  clouds.frustumCulled = false; clouds.renderOrder = 20;
  scene.add(sky, clouds);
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
      clouds.visible = on > .01;
      let ash = 0;
      if (view.a) { const f = view.a.field('ash'), g = view.b.field('ash'); if (f) { const c = ctx.grid.locate(e.x, e.y, e.z); ash = (f[c] * (1 - view.mix) + g[c] * view.mix) / 255; } }
      U.uVeil.value += (ash * .8 - U.uVeil.value) * Math.min(1, dt * 3);
    },
    dispose() { scene.remove(sky, clouds); quad.dispose(); ball.dispose(); sky.material.dispose(); clouds.material.dispose(); wool.dispose(); baker.dispose(); }
  };
}
