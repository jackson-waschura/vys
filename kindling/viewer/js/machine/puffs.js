// Smoke, steam, flame, sparks, spray, flour and wind: every wisp in a yard is one instanced draw.
//
// Nothing is simulated on the CPU. A wisp knows its emitter and four random numbers; the vertex shader works out where
// it is from a clock. Emitters tied to a hammer or a piston are handed the time since the last blow instead, so
// sparks fly when the iron is struck and at no other moment.
import * as THREE from 'three';
import { FIRST } from './shade.js';

//             id  how many  life s  (order matters to the shader)
const KINDS = { smoke: [0, 16, 5.2], steam: [1, 13, 2.3], fire: [2, 13, .95], embers: [3, 9, 1.9], sparks: [4, 20, .55], splash: [5, 26, .75], flour: [6, 14, 2.4], chips: [7, 13, .85], chipsStone: [8, 12, .6], dust: [9, 7, 2.2], wind: [10, 9, 2.6], fly: [11, 1, 9] };
const MAX_E = 96, W = 4;

const VERT = /* glsl */`
precision highp float; precision highp sampler2D;
uniform sampler2D uEmit; uniform vec3 uRight, uUp, uEye, uWind; uniform float uTime;
in vec4 iSeed; in float iEmit;
out vec2 vUv; out vec4 vA; flat out int vKind; out vec3 vPos;
vec3 perp(vec3 a) { return normalize(abs(a.y) < .9 ? cross(a, vec3(0., 1., 0.)) : cross(a, vec3(1., 0., 0.))); }
void main() {
  int e = int(iEmit + .5);
  vec4 A = texelFetch(uEmit, ivec2(0, e), 0), B = texelFetch(uEmit, ivec2(1, e), 0), C = texelFetch(uEmit, ivec2(2, e), 0);
  // A: place, kind.  B: direction, size.  C: clock (s), life (s), strength 0..1, struck (1 = clock restarts at each blow)
  int k = int(A.w + .5); vKind = k; vUv = position.xy; vA = vec4(0.); vPos = A.xyz;
  gl_Position = vec4(2., 2., 2., 1.);
  float life = C.y * (.75 + .5 * iSeed.y), age, born = 0.;
  if (C.w > .5) age = (C.x - iSeed.x * .06) / life; else { float t = C.x / life + iSeed.x * 7.; age = fract(t); born = floor(t); }
  if (age < 0. || age > 1. || C.z <= .01 || (C.w < .5 && iSeed.w > C.z * 1.3 + .05)) return;
  vec4 s = fract(iSeed * (1. + born * .618) + born * vec4(.37, .71, .13, .53));
  float t = age * life, a = s.x * 6.2831853; vec3 d = normalize(B.xyz), u = perp(d), w = cross(d, u), p = A.xyz, ax = vec3(0.);
  vec3 disc = (u * cos(a) + w * sin(a)); float r = sqrt(s.y) * B.w, size = .1, thin = 1.;
  if (k == 0) { p += disc * r * .7 + d * .3 * t + vec3(0., .75 * t - .03 * t * t, 0.) + uWind * (.10 * t + .07 * t * t) + .22 * age * vec3(sin(t * 1.3 + s.z * 6.), 0., cos(t * 1.1 + s.w * 6.)); size = .16 + B.w * .5 + .85 * age; vA = vec4(smoothstep(0., .12, age) * pow(1. - age, 1.3) * .62 * C.z, s.z, age, 0.); }
  else if (k == 1) { p += disc * r * .7 + d * (B.w < .1 ? 1.25 * t * exp(-t * 1.1) : .15 * t) + vec3(0., .5 * t, 0.) + uWind * .10 * t * t; size = (.07 + B.w * .5) + .42 * age; vA = vec4(smoothstep(0., .08, age) * (1. - age) * (1. - age) * .75 * C.z, s.z, age, 0.); }
  else if (k == 2) { p += disc * r * (1. - age * .75) + vec3(0., .95 * t * (.7 + .6 * s.z), 0.) + uWind * .03 * t; ax = vec3(uWind.x * .02, 1., uWind.z * .02); size = B.w * (1. - .55 * age) * (.75 + .5 * s.w); thin = .62; vA = vec4(smoothstep(0., .15, age) * (1. - age), s.z, age, 0.); }
  else if (k == 3) { p += disc * r + d * .25 * t + vec3(.16 * sin(t * 5. + s.z * 9.), .85 * t, .16 * cos(t * 4. + s.w * 9.)) + uWind * .06 * t; size = .014 * (1.2 - age); vA = vec4((1. - age) * step(.35, s.w), s.z, age, 0.); }
  else if (k == 4) { vec3 v = d * (1.1 + 2. * s.z) + disc * (1.2 + 2.6 * s.y); p += v * t - vec3(0., 4.9 * t * t, 0.); ax = v - vec3(0., 9.8 * t, 0.); size = .014 + .010 * length(ax); thin = .16; if (p.y < .02) return; vA = vec4(1. - age * age, s.z, age, 0.); }
  else if (k == 5) { vec3 v = d * (.7 + 1.5 * s.z) + disc * .75 * s.w; p += vec3(0., 0., (s.y - .5) * 2. * B.w) + u * (s.w - .5) * .3 + v * t - vec3(0., 4.9 * t * t, 0.); size = .022 + .10 * s.w * s.w * (1. - age) + .03 * age; vA = vec4((1. - age) * .8 * C.z, s.z, age, 0.); }
  else if (k == 6) { vec3 o = vec3(cos(a), 0., sin(a)); p += o * (B.w + .1 * t) + vec3(0., .22 * t * (1. - age) - .10 * t * t, 0.) + uWind * .02 * t; size = .07 + .16 * age; vA = vec4(smoothstep(0., .1, age) * (1. - age) * .34 * C.z, s.z, age, 0.); }
  else if (k == 7) { vec3 v = d * (.6 + 1.1 * s.z) + disc * .5 * s.w; p += disc * r + v * t - vec3(0., 4.0 * t * t, 0.); p.y = max(p.y, .02); ax = vec3(sin(s.z * 40. + t * 9.), cos(s.w * 30. + t * 7.), .3); size = .026; thin = .5; vA = vec4(min(1., (1. - age) * 4.), s.z, age, 0.); }
  else if (k == 8) { vec3 v = d * (.5 + 1.3 * s.z) + disc * (.4 + 1.2 * s.w); p += v * t - vec3(0., 4.9 * t * t, 0.); p.y = max(p.y, .02); if (s.y > .5) { size = .02 + .02 * s.w; vA = vec4(1. - age, s.z, age, 0.); } else { size = .08 + .22 * age; vA = vec4(.32 * (1. - age), s.z, age, 1.); } }
  else if (k == 9) { p += disc * (r + .3 * age) + vec3(0., .1 * t, 0.) + uWind * .04 * t; size = .1 + .3 * age; vA = vec4(smoothstep(0., .2, age) * (1. - age) * .20 * C.z, s.z, age, 0.); }
  else if (k == 10) { p += (u * (s.y - .5) + w * (s.z - .5)) * 2.1 * B.w + d * (-1.2 + 3.6 * age) * 1.2; p += vec3(0., .12 * sin(age * 9. + s.x * 6.), 0.); ax = d; size = .75 + .7 * s.w; thin = .016; vA = vec4(sin(age * 3.1416) * .26 * C.z, s.z, age, 0.); }
  vec3 R = uRight, U = uUp;
  if (dot(ax, ax) > 0.) { U = normalize(ax); R = cross(U, normalize(uEye - p)); R /= max(.02, length(R)); }
  float rot = s.w * 6.28 + age * (s.z - .5) * 1.6; vec2 q = position.xy;
  if (dot(ax, ax) == 0.) q = vec2(q.x * cos(rot) - q.y * sin(rot), q.x * sin(rot) + q.y * cos(rot));
  p += R * q.x * size * thin + U * q.y * size;
  vPos = p; vUv = position.xy;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.);
}`;
const FRAG = /* glsl */`
precision highp float;
in vec2 vUv; in vec4 vA; flat in int vKind; in vec3 vPos; out vec4 o;
uniform vec3 uSunCol, uSky, uGround, uFireCol; uniform vec4 uFire[LAMPS]; uniform float uTime;
float h(vec2 p) { p = fract(p * vec2(.1031, .11369)); p += dot(p, p.yx + 19.19); return fract((p.x + p.y) * p.x); }
float n(vec2 p) { vec2 i = floor(p), f = p - i; f *= f * (3. - 2. * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
void main() {
  float r = length(vUv), a = vA.x; vec3 c; vec3 day = uSunCol * .30 + (uSky + uGround) * .55;
  int k = vKind;
  if (k <= 1 || k == 6 || k == 9 || (k == 8 && vA.w > .5)) {               // puffs
    float w = n(vUv * 2.2 + vA.y * 40. + vA.z * .8) * .7 + n(vUv * 5. + vA.y * 17.) * .3;
    float d = smoothstep(1., .25, r + (w - .5) * .75); a *= d;
    vec3 lamp = vec3(0.); for (int i = 0; i < LAMPS; i++) { vec3 q = uFire[i].xyz - vPos; lamp += uFireCol * uFire[i].w / (.8 + dot(q, q)) * .5; }
    vec3 base = k == 0 ? mix(vec3(.17, .15, .14), vec3(.50, .47, .44), min(1., vA.z * 1.2)) : k == 1 ? vec3(.93, .94, .95) : k == 6 ? vec3(.93, .87, .73) : vec3(.66, .60, .52);
    c = base * (day * (.72 + .4 * (vUv.y * .5 + .5)) + lamp); if (a < .004) discard;
    o = linearToOutputTexel(vec4(c, 1.)); o = vec4(o.rgb * a, a); return;
  }
  if (k == 2) {                                                             // tongues of flame
    vec2 u = vUv; u.y = u.y * .5 + .5; float w = n(vec2(u.x * 2. + vA.y * 30., u.y * 2.6 - uTime * 2.6 - vA.y * 9.)) - .5;
    u.x += w * .75 * u.y; float width = .95 * sqrt(max(0., 1. - u.y)) * smoothstep(-.02, .28, u.y);
    float d = 1. - smoothstep(width * .35, width, abs(u.x)); d *= a * 1.8; if (d < .01) discard; d = min(d, 1.);
    c = mix(vec3(.75, .10, .012), vec3(1.15, .50, .07), smoothstep(.15, .6, d)); c = mix(c, vec3(1.15, .95, .48), smoothstep(.55, 1., d) * (1. - u.y * .8));
    o = linearToOutputTexel(vec4(min(c, 1.) , 1.)); o = vec4(o.rgb * d, d * .35); return;
  }
  float d = smoothstep(1., .3, r); if (k == 4) d = smoothstep(1., .1, abs(vUv.x)) * smoothstep(1., .4, abs(vUv.y)); if (k == 7) d = 1.; if (k == 10) d = smoothstep(1., 0., abs(vUv.x)) * (1. - vUv.y * vUv.y);
  a *= d; if (a < .01) discard;
  if (k == 3 || k == 4) { c = mix(vec3(1., .82, .42), vec3(1., .30, .05), vA.z); o = vec4(c * a, a * .2); return; }
  if (k == 5) c = vec3(.86, .93, .95) * day * 1.15; else if (k == 7) c = mix(vec3(.74, .52, .28), vec3(.90, .72, .44), vA.y) * day; else if (k == 8) c = vec3(.45, .42, .38) * day; else c = vec3(.95, .97, 1.) * (day * .9 + .05);
  o = linearToOutputTexel(vec4(c, 1.)); o = vec4(o.rgb * a, a);
}`;

export class Puffs {
  constructor(yard, parent, { most = 700, share = 1 } = {}) {
    this.most = most; this.share = share;
    this.data = new Float32Array(MAX_E * W * 4);
    const t = this.tex = new THREE.DataTexture(this.data, W, MAX_E, THREE.RGBAFormat, THREE.FloatType);
    t.minFilter = t.magFilter = THREE.NearestFilter; t.needsUpdate = true;
    const g = this.geo = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
    this.seed = new THREE.InstancedBufferAttribute(new Float32Array(most * 4), 4); this.emit = new THREE.InstancedBufferAttribute(new Float32Array(most), 1);
    let q = 12345; const rnd = () => (q = (q * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    for (let i = 0; i < most * 4; i++) this.seed.array[i] = rnd();
    g.setAttribute('iSeed', this.seed); g.setAttribute('iEmit', this.emit); g.instanceCount = 0;
    this.u = { ...yard.u, uEmit: { value: t }, uRight: { value: new THREE.Vector3(1, 0, 0) }, uUp: { value: new THREE.Vector3(0, 1, 0) }, uWind: { value: new THREE.Vector3(.6, 0, .2) } };
    this.mat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, defines: { LAMPS: yard.lamps }, uniforms: this.u, vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendEquation: THREE.AddEquation });
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = 20; parent.add(this.mesh);
    // once more before the ground is drawn, for what flies about down in a dock
    this.low = new THREE.Mesh(g, this.mat.clone()); this.low.material.uniforms = this.u; this.low.material.transparent = false; this.low.frustumCulled = false; this.low.renderOrder = FIRST + .5; this.low.visible = false; parent.add(this.low);
    this.clear();
  }
  clear() { this.n = 0; this.rows = []; this.geo.instanceCount = 0; this.mesh.visible = false; }
  /** Add an emitter; returns its row or -1 when full. place(p, d) may move it into the yard. */
  add(e, x, y, z, dx, dy, dz) {
    const K = KINDS[e.kind];
    if (!K || this.rows.length >= MAX_E) return -1;
    let want = Math.round(K[1] * (e.small ? .5 : 1) * this.share); want = Math.max(2, want);
    if (this.n + want > this.most) return -1;
    const row = this.rows.length, o = row * W * 4, D = this.data;
    D[o] = x; D[o + 1] = y; D[o + 2] = z; D[o + 3] = K[0]; D[o + 4] = dx; D[o + 5] = dy; D[o + 6] = dz; D[o + 7] = e.size || .1; D[o + 9] = K[2]; D[o + 10] = 0;
    for (let i = 0; i < want; i++) this.emit.array[this.n + i] = row;
    this.n += want; this.rows.push(e);
    this.emit.needsUpdate = true; this.geo.instanceCount = this.n; this.mesh.visible = this.n > 0;
    return row;
  }
  /** Clock in seconds, strength 0..1, struck = clock is the time since a blow. */
  set(row, clock, strength, struck = 0) { const o = row * W * 4 + 8; this.data[o] = clock; this.data[o + 2] = strength; this.data[o + 3] = struck; }
  send() { this.tex.needsUpdate = true; }
  dispose() { this.mesh.parent?.remove(this.mesh, this.low); this.low.material.dispose(); this.geo.dispose(); this.mat.dispose(); this.tex.dispose(); }
}

/** How hard an emitter works. fast: share of best speed 0..1, fire 0..1, frost 0..1. */
export function vigour(e, fast, fire, frost) {
  if (e.torch) return e.lit || 0;
  switch (e.kind) {
    case 'smoke': case 'fire': case 'embers': return fire;
    case 'steam': return fire * (e.beat ? Math.min(1, fast * 1.5) : 1);
    case 'splash': return (e.v === undefined ? 1 : .35 + .65 * fast) * (1 - frost);
    case 'wind': return 1;
    default: return fast < .03 ? 0 : Math.min(1, .3 + fast);
  }
}
