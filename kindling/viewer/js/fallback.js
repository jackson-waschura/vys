// Stand-ins so the shell is usable alone: a plain relief globe until layers/globe.js lands, and a small transport
// bar until ui/timeline.js does.
import * as THREE from 'three';
import { RELIEF, M } from './grid.js';
import { FIELD_GLSL } from './textures.js';

export function create(ctx) {
  const n = Math.min(160, Math.max(64, ctx.grid.n * 2)), s = n + 1;
  const pos = new Float32Array(6 * s * s * 3), idx = new Uint32Array(6 * n * n * 6);
  let o = 0, q = 0;
  for (let f = 0; f < 6; f++) for (let j = 0; j < s; j++) for (let i = 0; i < s; i++) {
    pos[o++] = -1 + 2 * i / n; pos[o++] = -1 + 2 * j / n; pos[o++] = f;
    if (i < n && j < n) { const a = f * s * s + j * s + i; idx.set([a, a + 1, a + s + 1, a, a + s + 1, a + s], q); q += 6; }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  const uniforms = { ...ctx.tex.uniforms, uSun: { value: ctx.view.sun }, uDetail: { value: 0 } };
  const mat = new THREE.ShaderMaterial({
    uniforms,
    vertexShader: `${FIELD_GLSL}
      out vec3 vDir;
      void main() {
        vec3 d = faceDir(position.z, position.xy);
        vDir = d;
        float m = max(0., landUV(faceUV(d)).r);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(d * (1. + m * ${(RELIEF * M).toExponential(8)}), 1.);
      }`,
    fragmentShader: `${FIELD_GLSL}
      in vec3 vDir;
      uniform vec3 uSun;
      vec3 lin3(vec3 c) { return pow(c, vec3(2.2)); }
      vec3 pigment(float h) {          // plant and earth dyes, not a rainbow
        vec3 c = .56 + .34 * cos(6.2831853 * (h + vec3(0., .36, .68)));
        return mix(vec3(dot(c, vec3(.33))), c, .8);
      }
      void main() {
        vec3 d = normalize(vDir), uvf = faceUV(d);
        float e = 1. / (uN + 2.);
        vec3 E = normalize(vec3(-d.y, d.x, 1e-5)), No = cross(d, E);
        float w = 1.5708 / uN * .7;
        float h = landUV(uvf).r;
        float gx = max(0., landAt(normalize(d + E * w)).r) - max(0., landAt(normalize(d - E * w)).r);
        float gy = max(0., landAt(normalize(d + No * w)).r) - max(0., landAt(normalize(d - No * w)).r);
        vec3 nrm = normalize(d - (E * gx + No * gy) * ${(9 * M).toExponential(8)} / w * .5);
        vec4 a = fieldUV(0, uvf), b = fieldUV(1, uvf), c = fieldUV(2, uvf), k = fieldUV(3, uvf);
        float grain = fract(sin(dot(floor(d * 900.), vec3(12.9, 78.2, 37.7))) * 43758.5) - .5;
        vec3 land = mix(vec3(.80, .70, .52), vec3(.66, .67, .47), smoothstep(.2, .7, a.a));
        land = mix(land, vec3(.36, .45, .33), b.r * .85);
        land = mix(land, vec3(.86, .74, .42), b.g * .6);
        land = mix(land, vec3(.60, .53, .46), smoothstep(1100., 3400., h));
        land = mix(land, vec3(.33, .30, .28), b.b * .5);
        vec3 sea = mix(vec3(.44, .57, .58), vec3(.23, .35, .42), smoothstep(0., -2600., h));
        sea += .05 * smoothstep(.02, .0, abs(fract(h / 900.) - .5) - .47) * step(-4000., h);
        float shore = smoothstep(-25., 25., h);
        vec3 col = mix(sea, land, shore);
        float river = landUV(uvf).g;
        col = mix(col, vec3(.36, .50, .54), smoothstep(.45, .9, river) * shore * .7);
        float ppl = c.g;
        col = mix(col, pigment(folkHue(k)) * .78, smoothstep(.08, .75, ppl) * .8 * shore);
        col = mix(col, vec3(.93, .92, .88), smoothstep(.25, .8, a.g) * shore);
        col = mix(col, vec3(.86, .90, .91), a.b * (1. - shore) * .9);
        col += grain * .025;
        float nl = dot(nrm, uSun), day = smoothstep(-.12, .22, dot(d, uSun));
        float shade = mix(.62, 1.08, clamp(nl * .75 + .35, 0., 1.));
        vec3 outc = col * shade * mix(vec3(.13, .16, .23), vec3(1.), day);
        float pw = c.b;
        outc += vec3(1., .72, .36) * pow(pw, 2.) * mix(.9, .25, day);
        outc += vec3(.9, .62, .36) * c.r * (1. - day) * .25;
        outc = mix(outc, vec3(.42, .38, .36) * mix(.2, 1., day), b.a * .6);
        gl_FragColor = vec4(lin3(outc), 1.);
        #include <colorspace_fragment>
      }`
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  ctx.scene.add(mesh);
  return {
    show(on) { mesh.visible = on; },
    update() {  },
    dispose() { ctx.scene.remove(mesh); geo.dispose(); mat.dispose(); }
  };
}

/** Play, scrub, speed and date. */
export function transport(ctx) {
  const { clock, bus, data } = ctx, el = document.createElement('div');
  el.className = 'panel transport';
  el.innerHTML = `<button class="btn play" aria-label="Play"></button>
    <label class="grow"><span class="sr">Time</span><input type="range" min="0" step="any"></label>
    <output></output><button class="btn quiet speed" aria-label="Speed"></button>`;
  ctx.ui.slot('bottom').append(el);
  ctx.ui.inset('bottom', el.offsetHeight + 16);
  const [play, speed] = el.querySelectorAll('button'), range = el.querySelector('input'), out = el.querySelector('output');
  play.onclick = () => clock.toggle();
  speed.onclick = () => clock.setSpeed(clock.speed >= 8 ? .5 : clock.speed * 2);
  range.oninput = () => { clock.pause(); clock.seek(+range.value); };
  const label = () => {
    play.innerHTML = clock.playing ? '<svg viewBox="0 0 20 20"><path d="M5 4h3.5v12H5zM11.5 4H15v12h-3.5z"/></svg>' : '<svg viewBox="0 0 20 20"><path d="M6 3.5v13l10.5-6.5z"/></svg>';
    play.setAttribute('aria-label', clock.playing ? 'Pause' : 'Play');
    speed.textContent = `${clock.speed}\u00d7`;
  };
  const off = bus.on('clock', label);
  label();
  let last = '';
  return {
    update(view) {
      range.max = clock.n - 1;
      if (document.activeElement !== range || clock.playing) range.value = view.t;
      const y = Math.floor(clock.year), pop = data.manifest.summary?.pop?.[Math.round(view.t)];
      const s = `Year ${y + 1}, ${['spring', 'summer', 'autumn', 'winter'][Math.floor((clock.year - y) * 4 + 1e-6) % 4]}` + (pop ? `, ${pop.toLocaleString('en')} people` : '');
      if (s !== last) out.textContent = last = s;
    },
    dispose() { off(); el.remove(); }
  };
}
