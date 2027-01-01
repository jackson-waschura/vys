// Stand-ins, so that there is always something to see: a plain globe until layers/globe.js is ready, or for good on a
// graphics chip that refuses its shaders; and a small transport bar until ui/timeline.js is there. The plain globe draws the same land
// (land/index.js), only simply: squares of ordinary triangles and rivers as ribbons, so that towns, roads and people of the
// other layers still stand on it. As long as it only fills in, it is the whole planet in six coarse squares.
import * as THREE from 'three';
import { groundRadius, dirs, FACES, M } from './grid.js';
import { tan } from './exact.js';
import { FIELD_GLSL } from './textures.js';
import { AIR_GLSL, REMAP_GLSL, SNOW_GLSL, airOf, remap } from './shaders/globe-common.js';

const DEEP = 12, N = 32, NEAR = 2;                                  // finest level; points along a square; split what is nearer than this many times its size
const GONE = .5, NEARBY = 60;                                        // seconds in which it fades from the real globe; nearer than so many km it is gone at once: six coarse squares are no ground to stand on
// The colours and the light are those of the real globe seen from orbit (FRAG in shaders/globe-surface.js: silk, woods, snow, sea, lamp, air), without all that needs its
// noise, its smoothed winter and its dye. Whoever changes them there changes them here: for half a second the one is seen through the other.
const LOOK = /* glsl */`${AIR_GLSL}
      uniform vec3 uSun, uRight, uUp; uniform vec4 uAir; uniform float uKeep;
      float sat(float x) { return clamp(x, 0., 1.); }
      vec3 toEye(vec3 at) { return cameraPosition - at; }
      vec3 aloft(vec3 c, float dist, float ndv, float nl) { float day = smoothstep(-.10, .20, nl); vec3 skyC = mix(vec3(.93,.60,.42), mix(vec3(.63,.76,.83), vec3(.80,.79,.74), uAir.w * .5), smoothstep(-.02, .38, nl)); return mix(c, skyC * day + vec3(.035,.050,.085) * (1. - day), airBefore(dist, ndv, uAir.x) * smoothstep(-.22, .12, nl + .05)); }
      vec3 warmth(float nl) { return mix(vec3(1.), mix(vec3(1.09,.90,.70), vec3(1.), smoothstep(-.02, .42, nl)), .9); }`;
const FRAG = `${FIELD_GLSL}${REMAP_GLSL}${SNOW_GLSL}${LOOK}
      in vec3 vDir, vN, vAt; in vec2 vH;
      uniform vec2 uTemp, uHigh;
      void main() {
        vec3 d = normalize(vDir), uvf = faceUV(d), way = toEye(vAt), V = normalize(way); if (uKeep < 1. && (dot(d, V) < 0. || dot(vDir, vDir) > 1.01)) discard;          // while it goes: nothing of the far side, and not the edges that hang down (their directions are longer)
        float h = vH.x, dist = length(way), ndv = sat(dot(d, V)); vec4 a = tuned0(fieldUV(0, uvf)), b = fieldUV(1, uvf), c = tuned2(fieldUV(2, uvf));
        float temp = mix(uTemp.x, uTemp.y, a.r), damp = a.a, cool = temp - max(h - 900., 0.) * .004, sharp = max(fwidth(vH.y), 1e-5), ground = smoothstep(-sharp, sharp, vH.y), forest = b.r;
        vec3 col = mix(vec3(.935,.865,.780), vec3(.870,.780,.705), smoothstep(uHigh.x, uHigh.y, h) * .8);
        col = mix(col, vec3(.915,.760,.530), smoothstep(.34, .06, damp) * .75 * smoothstep(-8., 12., temp));
        col = mix(col, vec3(.683,.733,.528), smoothstep(.24, .66, damp) * smoothstep(-2., 9., cool) * .88);
        col = mix(col, vec3(.785,.745,.680), smoothstep(4., -10., cool) * .5);
        vec3 slope = d - normalize(vN) / max(dot(normalize(vN), d), .2); float steep = length(slope) * .5;
        col = mix(col, vec3(.612,.550,.518), sat(smoothstep(.16, .42, steep) * .45 + smoothstep(uHigh.y * .75, uHigh.y * 1.5, h) * .5) * .72);
        vec3 leaf = mix(mix(vec3(.370,.430,.266), vec3(.385,.355,.325), smoothstep(1., -8., temp) * .8), vec3(.262,.344,.247), smoothstep(.2, .8, abs(d.z) * 1.25 + h / 3800. - .36));
        col = mix(col, leaf * 1.16 + vec3(.060,.055,.022), smoothstep(.12, .72, forest) * smoothstep(-9., 1., temp) * .74); col = mix(col, leaf, forest * .80);
        float snow = snowShare(a.g) * ground; col = mix(col, vec3(.850,.880,.915), snow * (.97 - forest * .41));
        float ice = smoothstep(.22, .80, a.b) * (1. - ground);
        if (ground < 1.) {
          float depth = max(-h, 0.); vec3 sea = mix(vec3(.420,.600,.620), vec3(.330,.505,.550), smoothstep(30., 900., depth)); sea = mix(sea, vec3(.166,.354,.432), smoothstep(700., 3600., depth)); sea = mix(sea, vec3(.500,.675,.700), exp(-depth / 34.) * .85);
          sea *= mix(vec3(1.), vec3(.90,1.06,1.03), .5); float iso = depth / 420.; sea += .030 * smoothstep(1.3, .4, abs(fract(iso + .5) - .5) / max(fwidth(iso), 1e-4)) * step(.5, iso) * smoothstep(4200., 900., depth);
          col = mix(mix(sea, vec3(.800,.852,.882), ice * .96), col, ground);
        }
        col *= 1. - .34 * smoothstep(1.5, .3, abs(vH.y) / sharp) * (1. - ice);
        // a map maker's lamp, top left, that leans to where the sun is; the sun itself only makes day and night
        float nl = dot(d, uSun), day = smoothstep(-.10, .20, nl); vec3 lamp = normalize(normalize(uUp * .78 - uRight * .72) * .80 + (uSun - d * nl) * .55 + d * .72), G = -slope * 2.2 * mix(.10, 1., ground); G /= 1. + length(G) * .72;
        float lit = dot(normalize(d - G), lamp) / max(.25, dot(d, lamp)), shade = .46 + .56 * pow(clamp(lit, 0., 1.75), 1.15); shade = mix(shade, .24 + .80 * shade, snow);
        float bright = max(max(snow, ice), (1. - ground) * .9) * .8; vec3 o = col * shade * mix(warmth(nl), vec3(1.02,1.,.985) * mix(.96, 1.04, smoothstep(-.02, .4, nl)), bright);
        o += pow(1. - ndv, 3.) * .07 * day * vec3(1.,.95,.86);
        o = mix(o, mix(vec3(.93,.70,.52), mix(vec3(.60,.74,.82), vec3(.74,.75,.72), uAir.w * .5), smoothstep(-.02, .38, nl)), pow(1. - ndv, 4.) * .62 * max(day, .30) * (1. - ice) * (1. - ground));
        o += pow(sat(dot(d, normalize(uSun + V))), 26.) * .13 * smoothstep(100., 480., -h) * (1. - ice) * day * vec3(1.,.95,.85) * (1. - ground);
        { vec3 q = max(o - .76, 0.); o = o - q + .21 * (1. - exp(-q / .21)); }
        vec3 star = mix(vec3(dot(col, vec3(.3, .55, .15))), col, .50) * vec3(.320,.385,.540) * (.34 + .84 * clamp(lit, 0., 1.6)) + vec3(.008,.012,.024); o = mix(star * (1. + snow * .5) * mix(1.32, 1.12, ground), o, day);
        o += mix(vec3(1.,.44,.15), vec3(1.,.80,.46), smoothstep(.25, .75, c.b)) * pow(sat(c.b), 2.) * .6 * (1. - day) * ground;
        o = mix(o, mix(vec3(.40,.36,.34), o, .35) * mix(vec3(.25,.27,.34), vec3(1.), day), smoothstep(.10, .85, b.a) * .72);
        gl_FragColor = vec4(aloft(o, dist, ndv, nl), uKeep);
      }`;

export function create(ctx) {
  const { scene, grid, view, rig } = ctx, land = ctx.land, group = new THREE.Group(); scene.add(group);
  const lohi = n => { const f = ctx.data.manifest.fields.find(x => x.name === n) || { lo: 0, hi: 1 }; return new THREE.Vector2(f.lo, f.hi); }, m = ['snow', 'people', 'power', 'flowgoods'].map(n => remap(ctx.data, n));
  const uniforms = { ...ctx.tex.uniforms, uSun: { value: view.sun }, uRight: { value: rig.right }, uUp: { value: rig.up }, uAir: { value: airOf(ctx.data) }, uKeep: { value: 1 }, uTemp: { value: lohi('temp') }, uHigh: { value: new THREE.Vector2(400, 1600) }, uMapS: { value: new THREE.Vector4(...m.map(x => x[0])) }, uMapO: { value: new THREE.Vector4(...m.map(x => x[1])) } }, mats = {
    // drawn as something transparent from the beginning, though it is not until it goes: a change of that later would build the shader anew
    ground: new THREE.ShaderMaterial({ uniforms, side: THREE.DoubleSide, transparent: true, vertexShader: `in vec3 aDir, aN; in vec2 aH; out vec3 vDir, vN, vAt; out vec2 vH; void main() { vDir = aDir; vN = aN; vH = aH; vAt = (modelMatrix * vec4(position, 1.)).xyz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`, fragmentShader: FRAG }),
    river: new THREE.ShaderMaterial({ uniforms, side: THREE.DoubleSide, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, vertexShader: `in vec3 aDir; in vec2 aH; out vec3 vDir, vAt; out float vA; void main() { vDir = aDir; vA = aH.x; vAt = (modelMatrix * vec4(position, 1.)).xyz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
      fragmentShader: `${LOOK}
      in vec3 vDir, vAt; in float vA; void main() { vec3 d = normalize(vDir), way = toEye(vAt); float nl = dot(d, uSun), day = smoothstep(-.10, .20, nl), ndv = sat(dot(d, normalize(way))); if (uKeep < 1. && dot(d, way) < 0.) discard; gl_FragColor = vec4(aloft(vec3(.33, .505, .55) * mix(vec3(.30,.36,.50), warmth(nl), day), length(way), ndv, nl), vA * uKeep); }` }) };
  const geometry = (o, idx) => { const g = new THREE.BufferGeometry(); for (const [k, a, n] of o) g.setAttribute(k, new THREE.BufferAttribute(a, n)); g.setIndex(idx); return g; };
  /** A mesh for one square of the land; q as `land.tile` gives it. Vertices are counted from its middle, so that they stay exact close up. */
  function square(q) {
    const { n, m, h, rivers: R } = q, g = n + 1, L = 2 / 2 ** q.level, dir = (u, v) => dirs(q.face, -1 + (q.i + u / n) * L, -1 + (q.j + v / n) * L), c = dir(n / 2, n / 2), mid = [...c].map(x => x * groundRadius(h[(n / 2 + 1) * m + n / 2 + 1]));
    const T = g * g + 4 * g, P = new Float32Array(T * 3), D = new Float32Array(T * 3), Q = new Float32Array(T * 3), H = new Float32Array(T * 2), idx = []; let k = 0;
    // directions are asked for at every half step, five for each point: their tangents are worked out once a row (`dirs` in grid.js, taken apart)
    const F = q.face * 9, tans = i => Float64Array.from({ length: 2 * n + 3 }, (_, k) => tan((-1 + (i + (k - 1) / 2 / n) * L) * Math.PI / 4)), tu = tans(q.i), tv = tans(q.j), at5 = [0, 1, 2, 3, 4].map(() => [0, 0, 0]);
    const at = (o, u2, v2) => { const s = tu[u2 + 1], t = tv[v2 + 1], x = FACES[F] + FACES[F + 3] * s + FACES[F + 6] * t, y = FACES[F + 1] + FACES[F + 4] * s + FACES[F + 7] * t, z = FACES[F + 2] + FACES[F + 5] * s + FACES[F + 8] * t, l = 1 / Math.sqrt(x * x + y * y + z * z); o[0] = x * l; o[1] = y * l; o[2] = z * l; };
    const put = (u, v, sink) => {
      const [d, a, b, s, w] = at5, o = (v + 1) * m + u + 1, e = h[o], r = groundRadius(e) - sink * q.scale * M * 2; at(d, 2 * u, 2 * v); at(a, 2 * u + 1, 2 * v); at(b, 2 * u - 1, 2 * v); at(s, 2 * u, 2 * v + 1); at(w, 2 * u, 2 * v - 1);
      const gx = (Math.max(0, h[o + 1]) - Math.max(0, h[o - 1])) * M / 2, gy = (Math.max(0, h[o + m]) - Math.max(0, h[o - m])) * M / 2; let la = 0, lb = 0; for (let i = 0; i < 3; i++) { a[i] -= b[i]; s[i] -= w[i]; la += a[i] ** 2; lb += s[i] ** 2; }
      for (let i = 0; i < 3; i++) { P[k * 3 + i] = d[i] * r - mid[i]; D[k * 3 + i] = d[i] * (1 + sink); Q[k * 3 + i] = d[i] - 2 * (a[i] * gx / la + s[i] * gy / lb); } H[k * 2] = e; H[k * 2 + 1] = q.coast ? q.coast[o] : e / 40; return k++; };
    for (let v = 0; v < g; v++) for (let u = 0; u < g; u++) put(u, v, 0);
    for (let v = 0; v < n; v++) for (let u = 0; u < n; u++) { const a = v * g + u; idx.push(a, a + 1, a + g, a + 1, a + g + 1, a + g); }
    for (const side of [i => [i, 0], i => [n, i], i => [i, n], i => [0, i]]) for (let i = 0, was = -1; i < g; i++) { const [u, v] = side(i), low = put(u, v, 1), top = v * g + u; if (i) { const [x, y] = side(i - 1), t0 = y * g + x; idx.push(t0, was, top, top, was, low); } was = low; }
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
  const put6 = (f, mesh) => { if (base[f]) free(base[f]); group.add(base[f] = mesh); mesh.visible = !alone; }, set = (f, q) => { if (!shut) put6(f, square(q)); };
  if (view.land) for (let f = 0; f < 6; f++) { const n = 64, m = n + 3, h = new Float32Array(m * m); for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) { dirs(f, -1 + (x - 1) / n * 2, -1 + (y - 1) / n * 2, v); h[y * m + x] = grid.sample(view.land.height, v[0], v[1], v[2]); } set(f, { face: f, level: 0, i: 0, j: 0, n, m, h, scale: 471e3 / n }); }
  // each made in a task of its own, all six put up together; not at all if the real globe is there already
  land.early.then(async six => { if (!six) return; const made = []; for (const q of six) { if (!on || shut) break; made.push(square(q)); await new Promise(next => setTimeout(next)); } if (made.length === 6 && on && !shut) made.forEach((m, f) => put6(f, m)); else for (const m of made) free(m); });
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
  // ---- it goes: laid over the real globe, which is there already, and fading. It keeps no depth then, or the two would cut into each other: only its near side is drawn, over everything that lies on the ground and under the clouds
  let leaving = 0; function guise(over) { uniforms.uKeep.value = over ? .999 : 1; for (const [k, m] of Object.entries(mats)) { m.depthTest = !over; m.depthWrite = !over && k === 'ground'; } group.traverse(x => { if (x.isMesh) x.renderOrder = (x.material === mats.river ? 1 : 0) + (over ? 2 : 0); }); }
  return {
    /** on: to be seen at all. forGood: the real globe will not come. */
    show(yes, forGood = false) {
      if (yes || !on) leaving = 0; else leaving = ctx.app.opts.shot || view.height_km < NEARBY ? 0 : 1; alone = yes && forGood; on = yes; group.visible = yes || leaving > 0; guise(leaving > 0);
      if (!yes) { for (const s of nodes.values()) { land.forget(s.wait); if (s.mesh) free(s.mesh); } nodes.clear(); for (const m of base) if (m) m.visible = true; }
    },
    update(view, dt) {
      if (land.high) uniforms.uHigh.value.fromArray(land.high);
      if (leaving > 0) { if (view.height_km < NEARBY || (leaving -= Math.min(dt, .05) / GONE) <= 0) { leaving = 0; group.visible = false; guise(false); } else uniforms.uKeep.value = Math.min(.999, leaving * leaving * (3 - 2 * leaving)); }
      if (on && alone && land.now) refine();
    },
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
