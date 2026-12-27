// Stand-ins, so that there is always something to see: a plain globe until layers/globe.js is ready, or for good on a
// graphics chip that refuses its shaders; and a small transport bar until ui/timeline.js is there. The plain globe draws the same land
// (land/index.js), only simply: squares of ordinary triangles and rivers as ribbons, so that towns, roads and people of the
// other layers still stand on it. As long as it only fills in, it is the whole planet in six coarse squares.
import * as THREE from 'three';
import { groundRadius, dirs, M } from './grid.js';
import { FIELD_GLSL } from './textures.js';

const DEEP = 12, N = 32, NEAR = 2;                                  // finest level; points along a square; split what is nearer than this many times its size
const FRAG = `${FIELD_GLSL}
      in vec3 vDir, vN; in vec2 vH;
      uniform vec3 uSun;
      vec3 lin3(vec3 c) { return pow(c, vec3(2.2)); }
      vec3 pigment(float h) {          // plant and earth dyes, not a rainbow
        vec3 c = .56 + .34 * cos(6.2831853 * (h + vec3(0., .36, .68)));
        return mix(vec3(dot(c, vec3(.33))), c, .8);
      }
      void main() {
        vec3 d = normalize(vDir), uvf = faceUV(d);
        float h = vH.x; vec3 nrm = normalize(vN);
        vec4 a = fieldUV(0, uvf), b = fieldUV(1, uvf), c = fieldUV(2, uvf), k = fieldUV(3, uvf);
        float grain = fract(sin(dot(floor(d * 900.), vec3(12.9, 78.2, 37.7))) * 43758.5) - .5;
        vec3 land = mix(vec3(.80, .70, .52), vec3(.66, .67, .47), smoothstep(.2, .7, a.a));
        land = mix(land, vec3(.36, .45, .33), b.r * .85);
        land = mix(land, vec3(.86, .74, .42), b.g * .6);
        land = mix(land, vec3(.60, .53, .46), smoothstep(1100., 3400., h));
        land = mix(land, vec3(.33, .30, .28), b.b * .5);
        vec3 sea = mix(vec3(.44, .57, .58), vec3(.23, .35, .42), smoothstep(0., -2600., h));
        sea += .05 * smoothstep(.02, .0, abs(fract(h / 900.) - .5) - .47) * step(-4000., h);
        float sharp = max(fwidth(vH.y), 1e-5), shore = smoothstep(-sharp, sharp, vH.y);
        vec3 col = mix(sea, land, shore);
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
      }`;

export function create(ctx) {
  const { scene, grid, view, rig } = ctx, land = ctx.land, group = new THREE.Group(); scene.add(group);
  const uniforms = { ...ctx.tex.uniforms, uSun: { value: view.sun } }, mats = {
    ground: new THREE.ShaderMaterial({ uniforms, side: THREE.DoubleSide, vertexShader: `in vec3 aDir, aN; in vec2 aH; out vec3 vDir, vN; out vec2 vH; void main() { vDir = aDir; vN = aN; vH = aH; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`, fragmentShader: FRAG }),
    river: new THREE.ShaderMaterial({ uniforms, side: THREE.DoubleSide, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, vertexShader: `in vec3 aDir; in vec2 aH; out vec3 vDir; out float vA; void main() { vDir = aDir; vA = aH.x; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
      fragmentShader: `in vec3 vDir; in float vA; uniform vec3 uSun; void main() { gl_FragColor = vec4(pow(vec3(.36, .50, .54) * mix(.2, 1., smoothstep(-.12, .22, dot(normalize(vDir), uSun))), vec3(2.2)), vA);
        #include <colorspace_fragment>
      }` }) };
  const geometry = (o, idx) => { const g = new THREE.BufferGeometry(); for (const [k, a, n] of o) g.setAttribute(k, new THREE.BufferAttribute(a, n)); g.setIndex(idx); return g; };
  /** A mesh for one square of the land; q as `land.tile` gives it. Vertices are counted from its middle, so that they stay exact close up. */
  function square(q) {
    const { n, m, h, rivers: R } = q, g = n + 1, L = 2 / 2 ** q.level, dir = (u, v) => dirs(q.face, -1 + (q.i + u / n) * L, -1 + (q.j + v / n) * L), c = dir(n / 2, n / 2), mid = [...c].map(x => x * groundRadius(h[(n / 2 + 1) * m + n / 2 + 1]));
    const T = g * g + 4 * g, P = new Float32Array(T * 3), D = new Float32Array(T * 3), Q = new Float32Array(T * 3), H = new Float32Array(T * 2), idx = []; let k = 0;
    const put = (u, v, sink) => { const at = (a, b) => h[(b + 1) * m + a + 1], d = dir(u, v), e = at(u, v), r = groundRadius(e) - sink * q.scale * M * 2; const a = dir(u + .5, v), b = dir(u - .5, v), s = dir(u, v + .5), w = dir(u, v - .5), up = (x, y) => Math.max(0, at(x, y));
      const gx = (up(u + 1, v) - up(u - 1, v)) * M / 2, gy = (up(u, v + 1) - up(u, v - 1)) * M / 2, A = [a[0] - b[0], a[1] - b[1], a[2] - b[2]], B = [s[0] - w[0], s[1] - w[1], s[2] - w[2]], la = A[0] ** 2 + A[1] ** 2 + A[2] ** 2, lb = B[0] ** 2 + B[1] ** 2 + B[2] ** 2;
      for (let i = 0; i < 3; i++) { P[k * 3 + i] = d[i] * r - mid[i]; D[k * 3 + i] = d[i]; Q[k * 3 + i] = d[i] - 2 * (A[i] * gx / la + B[i] * gy / lb); } H[k * 2] = e; H[k * 2 + 1] = q.coast ? q.coast[(v + 1) * m + u + 1] : e / 40; return k++; };
    for (let v = 0; v < g; v++) for (let u = 0; u < g; u++) put(u, v, 0);
    for (let v = 0; v < n; v++) for (let u = 0; u < n; u++) { const a = v * g + u; idx.push(a, a + 1, a + g, a + 1, a + g + 1, a + g); }
    for (const at of [i => [i, 0], i => [n, i], i => [i, n], i => [0, i]]) for (let i = 0, was = -1; i < g; i++) { const [u, v] = at(i), low = put(u, v, 1), top = v * g + u; if (i) { const [x, y] = at(i - 1), t0 = y * g + x; idx.push(t0, was, top, top, was, low); } was = low; }
    const mesh = new THREE.Mesh(geometry([['position', P, 3], ['aDir', D, 3], ['aN', Q, 3], ['aH', H, 2]], idx), mats.ground); mesh.position.fromArray(mid);
    if (R?.start.length > 1) {
      const n2 = R.dir.length / 3, p = new Float32Array(n2 * 6), dd = new Float32Array(n2 * 6), a = new Float32Array(n2 * 4), ix = [], least = q.scale * .06;
      for (let l = 0; l + 1 < R.start.length; l++) for (let i = R.start[l]; i < R.start[l + 1]; i++) {
        const i0 = Math.max(R.start[l], i - 1) * 3, i1 = Math.min(R.start[l + 1] - 1, i + 1) * 3, d = R.dir, x = d[i * 3], y = d[i * 3 + 1], z = d[i * 3 + 2], tx = d[i1] - d[i0], ty = d[i1 + 1] - d[i0 + 1], tz = d[i1 + 2] - d[i0 + 2], sx = ty * z - tz * y, sy = tz * x - tx * z, sz = tx * y - ty * x, half = Math.max(R.data[i * 4 + 1], least), w = half * M / (Math.hypot(sx, sy, sz) || 1), r = groundRadius(R.data[i * 4] + .05);
        for (const e of [-1, 1]) { const o = i * 2 + (e > 0), b = [x + sx * w * e, y + sy * w * e, z + sz * w * e]; for (let j = 0; j < 3; j++) { p[o * 3 + j] = b[j] * r - mid[j]; dd[o * 3 + j] = b[j]; } a[o * 2] = .9 * Math.sqrt(R.data[i * 4 + 1] / half); } if (i > R.start[l]) { const o = i * 2; ix.push(o - 2, o - 1, o, o - 1, o + 1, o); }
      }
      const w = new THREE.Mesh(geometry([['position', p, 3], ['aDir', dd, 3], ['aH', a, 2]], ix), mats.river); w.renderOrder = 1; mesh.add(w);
    }
    return mesh;
  }
  const free = o => { group.remove(o); o.traverse(x => x.geometry?.dispose()); };
  // ---- the six squares it starts with: from the recorded cells at once, then from the land
  let on = true, alone = false, shut = false; const base = [], nodes = new Map(), v = new Float64Array(3);
  const set = (f, q) => { if (shut) return; if (base[f]) free(base[f]); group.add(base[f] = square(q)); base[f].visible = !alone; };
  if (view.land) for (let f = 0; f < 6; f++) { const n = 64, m = n + 3, h = new Float32Array(m * m); for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) { dirs(f, -1 + (x - 1) / n * 2, -1 + (y - 1) / n * 2, v); h[y * m + x] = grid.sample(view.land.height, v[0], v[1], v[2]); } set(f, { face: f, level: 0, i: 0, j: 0, n, m, h, scale: 471e3 / n }); }
  land.early.then(six => six?.forEach((q, f) => set(f, q)));
  // ---- alone: the land as fine as it takes, the coarser square until all four finer ones are there
  const off = land.on((L, changed) => { for (const s of nodes.values()) if (land.touched(changed, s)) ask(s); }), low = new THREE.Vector3(), E = rig.eye;
  function ask(s) { land.forget(s.wait); const w = s.wait = land.tile(s.face, s.level, s.i, s.j, N, s.level); w.then(q => { if (!q || shut || s.wait !== w || !nodes.has(s.key)) return; if (s.mesh) free(s.mesh); s.mesh = square(q); s.mesh.visible = false; group.add(s.mesh); }); }
  function node(face, level, i, j) { const key = `${face}/${level}/${i}/${j}`; let s = nodes.get(key); if (!s) { const L = 2 / 2 ** level, d = dirs(face, -1 + (i + .5) * L, -1 + (j + .5) * L); s = { key, face, level, i, j, dir: d, mesh: null, wait: null, used: 0 }; nodes.set(key, s); ask(s); } return s; }
  let tick = 0;
  /** Draw this square, or what is finer; false: it is not there yet. */
  function draw(s) {
    s.used = tick; const size = Math.PI / 2 / 2 ** s.level; low.set(s.dir[0], s.dir[1], s.dir[2]); const d = low.distanceTo(E); if (s.level > 1 && low.angleTo(E) > Math.acos(Math.min(1, 1 / E.length())) + size + .06) return true;           // over the horizon
    if (s.level < DEEP && d < size * NEAR) { const kids = []; for (let k = 0; k < 4; k++) kids.push(node(s.face, s.level + 1, s.i * 2 + (k & 1), s.j * 2 + (k >> 1))); if (kids.every(c => c.mesh)) { for (const c of kids) draw(c); return true; } for (const c of kids) c.used = tick; }
    if (s.mesh) s.mesh.visible = true; return !!s.mesh;
  }
  function refine() {
    tick++; for (const s of nodes.values()) if (s.mesh) s.mesh.visible = false; for (let f = 0; f < 6; f++) base[f] && (base[f].visible = !draw(node(f, 0, 0, 0)));
    for (const [k, s] of nodes) if (tick - s.used > 90) { nodes.delete(k); land.forget(s.wait); if (s.mesh) free(s.mesh); }
  }
  return {
    /** on: to be seen at all. forGood: the real globe will not come. */
    show(yes, forGood = false) { on = group.visible = yes; alone = yes && forGood; if (!yes) { for (const s of nodes.values()) { land.forget(s.wait); if (s.mesh) free(s.mesh); } nodes.clear(); } },
    update() { if (on && alone && land.now) refine(); },
    ready() { if (!on || !alone) return true; for (const s of nodes.values()) if (!s.mesh && s.used === tick) return false; return !!land.now; },
    dispose() { shut = true; off(); scene.remove(group); group.traverse(x => x.geometry?.dispose()); mats.ground.dispose(); mats.river.dispose(); }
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
