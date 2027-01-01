// Textures drawn once by the GPU and then only read, so the globe itself stays cheap:
//   Dye      once per recorded frame: whose land is where, round the seats of the towns, and how bright those are by night.
//   Fine     once: grass, scrub, waves, tree tops. Clouds   once: wisps.
//   Cover    as time goes: the weather of the country, smoothed: for clouds, snow and sea ice.
// Every face carries a border of PAD texels that repeats what lies past its edge. Each texel is computed from its
// direction alone, so both sides of a cube edge agree and no seam can appear.
import * as THREE from 'three';
import { GRID_GLSL } from '../grid.js';
import { FIELD_GLSL } from '../textures.js';
import { NOISE_GLSL, DYE_GLSL, REMAP_GLSL, remap } from './globe-common.js';
import { seats } from '../land/seats.js';
import { P, GX, GY, GZ } from '../land/noise.js';

export const PAD = 6;
/** kW: what the green of the net stands for, on a logarithm, in the middle of a town. */
const POWER = { lo: .01, hi: 1e5 };
const QUAD = /* glsl */`out vec2 vUV; void main() { vUV = uv; gl_Position = vec4(position.xy, 0., 1.); }`;
/** Baked-texture coordinate from face coordinates ab in [-1,1], and the reverse for the texel being drawn. */
export const BAKED_GLSL = /* glsl */`
vec2 bakedUV(vec2 ab, float res) { return ((ab + 1.) * .5 * (res - ${2 * PAD}.) + ${PAD}.) / res; }`;
/** How many points more all round the scratch pictures of the dye have than the dye itself: its lines are bent by up to .035 of a radian, the borders between peoples by .05 more, and what is looked up must be there past the edge of a face too, or a land is torn in two along it. */
const wider = res => Math.ceil(.088 / (Math.PI / 2) * res) + 2;
const TEXEL = /* glsl */`
in vec2 vUV; uniform float uFace, uRes;
vec2 texelAB() { return (vUV * uRes - ${PAD}.) / (uRes - ${2 * PAD}.) * 2. - 1.; }`;

export class Baker {
  constructor(renderer, packed = false) {
    this.r = renderer;
    const gl = renderer.getContext();
    this.half = !packed && (!!gl.getExtension('EXT_color_buffer_float') || !!gl.getExtension('EXT_color_buffer_half_float'));
    this.scene = new THREE.Scene(); this.cam = new THREE.Camera();
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
    this.quad.frustumCulled = false;
    this.scene.add(this.quad);
    this.lines = new THREE.Scene();
  }
  array(res, layers, half, mips = false) {
    const t = new THREE.WebGLArrayRenderTarget(res, res, layers, { depthBuffer: false });
    // r170 does not pass these on to the texture of an array target
    Object.assign(t.texture, { type: half && this.half ? THREE.HalfFloatType : THREE.UnsignedByteType, format: THREE.RGBAFormat, generateMipmaps: false,
      minFilter: mips ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter, magFilter: THREE.LinearFilter, colorSpace: THREE.NoColorSpace });
    return t;
  }
  flat(res, half = false) {
    const t = new THREE.WebGLRenderTarget(res, res, { type: half && this.half ? THREE.HalfFloatType : THREE.UnsignedByteType, format: THREE.RGBAFormat, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
    t.texture.colorSpace = THREE.NoColorSpace;
    return t;
  }
  material(uniforms, fragmentShader) {
    return new THREE.ShaderMaterial({ uniforms, vertexShader: QUAD, fragmentShader, depthTest: false, depthWrite: false, blending: THREE.NoBlending });
  }
  /** Draw a full-face material, then optional line/point meshes on top, into one layer. */
  draw(target, layer, mat, over = null, clear = false) {
    const r = this.r, auto = r.autoClear; this.scene.matrixWorldAutoUpdate = this.cam.matrixWorldAutoUpdate = false; if (over) over.matrixWorldAutoUpdate = false;          // nothing here ever moves, and some thirty of these go into a picture
    r.autoClear = false;
    r.setRenderTarget(target, layer);
    if (clear) { r.getClearColor(this.cc ||= new THREE.Color()); const a = r.getClearAlpha(); r.setClearColor(0, 0); r.clear(true, !!target.depthBuffer, false); r.setClearColor(this.cc, a); }
    if (mat) { this.quad.material = mat; r.render(this.scene, this.cam); }
    if (over) r.render(over, this.cam);
    r.setRenderTarget(null);
    r.autoClear = auto;
  }
  dispose() { this.quad.geometry.dispose(); }
}

/** Two unit tangents of a face at d; the baked slope is stored along them. */
export const TANGENT_GLSL = /* glsl */`
void faceTangents(float f, vec3 d, out vec3 t1, out vec3 t2) {
  vec3 u = f < .5 ? vec3(0.,1.,0.) : f < 1.5 ? vec3(0.,-1.,0.) : f < 2.5 ? vec3(-1.,0.,0.) : f < 3.5 ? vec3(1.,0.,0.) : vec3(0.,1.,0.);
  t1 = normalize(u - d * dot(u, d)); t2 = cross(d, t1);
}`;

// ---- dye ----------------------------------------------------------------------------------------------------------

// The land of a people begins at the true seats of its towns and is lost some way out; hills hold it up and valleys lead it on. rgb: the colour, a: how much theirs the place is.
export const RIM = .30;                                            // where on that scale the pen line runs round it
const DYE_FRAG = `${FIELD_GLSL}${NOISE_GLSL}${DYE_GLSL}${TEXEL}
uniform sampler2D uNet, uWhose; uniform float uWide;
/** The dye of whoever's land it is at a point of the picture: only colours are mixed, and only over the width of one point. Two hues mixed gave the land of a third people between any two that met. */
vec3 whose(vec2 at, float h) { vec2 q = at * uWide - .5, f = fract(q); ivec2 i = ivec2(floor(q)); vec4 c = vec4(0.); for (int k = 0; k < 4; k++) { ivec2 o = ivec2(k & 1, k >> 1); vec4 t = texelFetch(uWhose, clamp(i + o, ivec2(0), ivec2(uWide) - 1), 0); c += vec4(folkDye(t.r), 1.) * t.a * mix(1. - f.x, f.x, float(o.x)) * mix(1. - f.y, f.y, float(o.y)); } return c.a > .01 ? c.rgb / c.a : folkDye(h); }
void main() {
  // The line is an even one: it swings a little over tens of kilometres, and nothing in it is as small as a cell of the recording or a point of this picture. Hooks, steps and saw teeth say nothing
  vec3 d = faceDir(uFace, texelAB()), w = noise(d * 9. + 5.).xyz * .022 + noise(d * 21.).xyz * .0075;
  vec3 e = normalize(d + w - d * dot(d, w)), C = faceDir(uFace, vec2(0.)), t = faceDir(uFace, vec2(.2, 0.)), U = normalize(t - C * dot(t, C)); vec2 ab = atan(vec2(dot(e, U), dot(e, cross(C, U))) / dot(e, C)) * 1.2732395447;
  vec2 there = .5 + ab * .5 * (uRes - ${2 * PAD}.) / uWide; vec4 own = textureLod(uNet, there, 0.); float s = own.b * 2. + max(0., own.a * 2. - .42) * .9;          // what lies between the towns of a people is theirs too: no holes there
  float h = atan(own.g / max(own.b, 1e-4) * 2. - 1., own.r / max(own.b, 1e-4) * 2. - 1.) / 6.2831853;
  // where two peoples meet the border wanders: halfway between seats everywhere it was a figure of ruled lines, a diamond round a town among others. At the seats themselves it is as it was
  vec3 b = (noise(d * 15. + 9.).xyz * .062 + noise(d * 27.).xyz * .030) * (1. - smoothstep(.16, .34, own.b)), g = normalize(e + b - e * dot(e, b)); vec2 cd = atan(vec2(dot(g, U), dot(g, cross(C, U))) / dot(g, C)) * 1.2732395447;
  gl_FragColor = vec4(whose(.5 + cd * .5 * (uRes - ${2 * PAD}.) / uWide, h), s / (.75 + s));
}`;

const NET_FRAG = `${TEXEL}
uniform sampler2D uNet; uniform float uWide; void main() { vec4 n = textureLod(uNet, .5 + (vUV - .5) * uRes / uWide, 0.); gl_FragColor = vec4(n.b, n.g, 0., 1.); }`;

// how much of the land round a town is its own: w near by, z farther out
const THEIRS = `in vec3 vW; void main() { vec2 vAcross = across(); float r = dot(vAcross, vAcross); if (r > 1.) discard; float far = r * r, q = r * 2.56, w = q < 1. ? exp(-q * 3.2) * (1. - q) * vW.z * .5 : 0., a = vW.x * 6.2831853, z = exp(-r * 2.4) * (1. - r) * (1. - r) * vW.z * .25;`;
const BLOB_VERT = `${GRID_GLSL.replace(/^/, 'uniform float uN;')}
in vec3 aFrom, aOwn; in vec4 aVal; uniform float uFace, uRes, uWide, uLands; out vec3 vW; flat out vec4 vFrom;       // aVal: radius in cells, ink, power, a number of its own; aOwn: hue of its people, how far their land goes (radians), how much it counts
void main() {
  float cell = 1.5708 / uN; vec3 C = faceDir(uFace, vec2(0.)), t = faceDir(uFace, vec2(.2, 0.)), U = normalize(t - C * dot(t, C)), V = cross(C, U);
  float r = uLands > .5 ? aOwn.y : max(aVal.x * cell, 2.2 * 1.5708 / uRes);
  vec3 A = normalize(cross(aFrom, abs(aFrom.z) < .8 ? vec3(0., 0., 1.) : vec3(1., 0., 0.))), p = normalize(aFrom + (A * position.x + cross(aFrom, A) * position.y) * r * 1.3);
  float c = dot(p, C); vec2 ab = atan(vec2(dot(p, U), dot(p, V)) / max(c, .05)) * 1.2732395447;
  gl_Position = dot(aFrom, C) < .33 ? vec4(9., 9., 9., 1.) : vec4(ab * (uRes - ${2 * PAD}.) / uWide, 0., 1.);
  vW = uLands > .5 ? aOwn : aVal.yzw; vFrom = vec4(aFrom, r);
}`;
/** Where in the round of a town a point lies, -1..1: asked of its true place on the planet and not of the four corners, or a land has another shape on each side of the cube and its border is torn along the edge. */
const ACROSS = `${GRID_GLSL.replace(/^/, 'uniform float uN;')}
flat in vec4 vFrom; uniform float uFace, uRes, uWide;
vec2 across() { vec3 d = faceDir(uFace, (gl_FragCoord.xy / uWide * 2. - 1.) * uWide / (uRes - ${2 * PAD}.)), F = vFrom.xyz, A = normalize(cross(F, abs(F.z) < .8 ? vec3(0., 0., 1.) : vec3(1., 0., 0.))); d = d / max(dot(d, F), .1) - F; return vec2(dot(d, A), dot(d, cross(F, A))) / vFrom.w; }
`;

export class DyeBake {
  constructor(baker, ctx, noise, res, sets = 3) {
    this.b = baker; this.ctx = ctx; this.res = res;
    this.sets = Array.from({ length: sets }, () => ({ dye: baker.array(res, 6, false), net: baker.array(res, 6, false), frame: null, next: null, face: 6, used: 0, stale: false }));
    const wide = res + 2 * wider(res); this.scratch = baker.flat(wide); this.scratchLand = baker.flat(wide, true); this.scratchHue = new THREE.WebGLRenderTarget(wide, wide, { depthBuffer: true, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false }); this.scratchHue.texture.colorSpace = THREE.NoColorSpace;
    const t = ctx.tex.uniforms;
    const c = ctx.app.cloth.uniforms;
    this.map = Object.fromEntries(['people', 'power', 'flowgoods'].map(n => [n, remap(ctx.data, n)]));
    const u = this.u = { uMapS: c.uMapS, uMapO: c.uMapO, uFieldA: { value: null }, uFieldB: { value: null }, uLand: t.uLand, uMix: { value: 0 }, uN: t.uN, uNoise: noise,
      uFace: { value: 0 }, uRes: { value: res }, uWide: { value: wide }, uNet: { value: this.scratch.texture }, uWhose: { value: this.scratchHue.texture }, uLands: { value: 0 } };
    this.mDye = baker.material(u, DYE_FRAG);
    this.mNet = baker.material(u, NET_FRAG);
    const line = (geo, vert, frag, equation = THREE.MaxEquation) => {
      const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({
        uniforms: u, vertexShader: vert, fragmentShader: frag, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
        transparent: true, blending: THREE.CustomBlending, blendEquation: equation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor
      }));
      m.frustumCulled = false; return m;
    };
    this.netScene = new THREE.Scene();
    const geo = new THREE.InstancedBufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); geo.setIndex([0, 1, 2, 0, 2, 3]);
    const buf = this.townBuf = new THREE.InstancedInterleavedBuffer(new Float32Array(Math.min(16384, 4096) * 10), 10).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aFrom', new THREE.InterleavedBufferAttribute(buf, 3, 0)); geo.setAttribute('aOwn', new THREE.InterleavedBufferAttribute(buf, 3, 3)); geo.setAttribute('aVal', new THREE.InterleavedBufferAttribute(buf, 4, 6));
    geo.instanceCount = 0; this.towns = geo;
    this.netScene.add(line(geo, BLOB_VERT, `${ACROSS}in vec3 vW; void main() { vec2 vAcross = across();
      float a = atan(vAcross.y, vAcross.x), r = length(vAcross) * (1.04 + .09 * sin(a * 2. + vW.z) + .06 * sin(a * 3. - vW.z * 3.) + .03 * sin(a * 7. + vW.z * 5.));
      float s = clamp(1. - r, 0., 1.); s = s * s * (3. - 2. * s);
      gl_FragColor = vec4(0., s * vW.y, s * vW.x, 0.); }`));
    this.landScene = new THREE.Scene(); this.landScene.add(line(geo, BLOB_VERT, `${ACROSS}${THEIRS} gl_FragColor = vec4((cos(a) * .5 + .5) * w, (sin(a) * .5 + .5) * w, w, z); }`, THREE.AddEquation));
    // the same once more, only to say whose it is: at every point the town with the strongest claim stays on top
    this.hueScene = new THREE.Scene(); { const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({ uniforms: u, vertexShader: BLOB_VERT, fragmentShader: `${ACROSS}${THEIRS} gl_FragDepth = 1. - min(.999, w + z); gl_FragColor = vec4(fract(vW.x), 0., 0., 1.); }`, side: THREE.DoubleSide, blending: THREE.NoBlending })); m.frustumCulled = false; this.hueScene.add(m); }
    this.lut = null; this.tick = 0; this.work = null;
  }

  has(frame) { for (const s of this.sets) if (s.frame === frame) return s; return null; }

  /** The towns of a frame, where the land has them. */
  threads(frame) {
    const { grid, data } = this.ctx, { xyz } = grid, land = this.ctx.land?.now || this.ctx.land?.opened, places = this.places ||= seats(data.sites), uid = data.S.uid;
    const b = this.townBuf.array, T = frame.sites, S = data.S, n = Math.min(T.n, b.length / 10);
    for (let r = 0; r < n; r++) {
      const o = r * 10, c = T.at(r, S.cell), pop = T.at(r, S.pop), pw = T.at(r, S.power);
      const s = land?.seat(places.get(Math.round(T.at(r, uid)))), d = s ? s.dir : xyz, e = s ? 0 : c * 3; b[o] = d[e]; b[o + 1] = d[e + 1]; b[o + 2] = d[e + 2];
      const big = Math.min(1, Math.log10(1 + pop) / 3.6);
      b[o + 6] = Math.max(.16 + .62 * big * big, (7.5 + 5 * big * big) / grid.cell_km);      // even the first camp must show from space
      b[o + 3] = T.at(r, S.folk); b[o + 4] = (15 + 17 * big) / 300 * 1.6; b[o + 5] = .55 + .45 * big;
      b[o + 7] = .3 + .7 * big; b[o + 8] = pw > 0 ? Math.min(1, Math.max(0, Math.log(pw / POWER.lo) / Math.log(POWER.hi / POWER.lo))) : 0; b[o + 9] = c % 63;
    }
    this.towns.instanceCount = n; this.townBuf.clearUpdateRanges(); this.townBuf.addUpdateRange(0, Math.max(1, n) * 10); this.townBuf.needsUpdate = true;
  }

  /** The towns stand elsewhere, or there are new ones: painted over where it stands. */
  anew() { this.places = null; this.work = null; for (const s of this.sets) s.stale = !!s.next; }

  /** Work towards having dye for frames a and b. Draws at most `faces` faces. */
  step(a, b, faces) {
    this.tick++;
    for (let turn = 0; turn < 2 && faces > 0; turn++) {
      const f = turn ? b : a;
      if (!f) continue;
      let s = null;
      for (const x of this.sets) if (x.next === f) s = x;
      if (s) s.used = this.tick;
      if (s?.stale) { s.stale = false; s.face = 0; }
      if (s && s.face >= 6 && s.frame === f) continue;
      let src = null;
      for (const x of this.ctx.tex.sets) if (x.frame === f) src = x;
      if (!src) continue;                                       // its fields are still being uploaded
      if (!s) {
        for (const x of this.sets) if (x.next !== a && x.next !== b && x !== this.showA && x !== this.showB && (!s || x.used < s.used)) s = x;
        if (!s) for (const x of this.sets) if (x.next !== a && x.next !== b && (!s || x.used < s.used)) s = x;
        if (!s) continue;
        s.next = f; s.frame = null; s.face = 0; s.stale = false; s.used = this.tick;
      }
      if (this.work !== f) { this.threads(f); this.work = f; if (!this.ctx.app.opts.shot) return; }
      const u = this.u;
      u.uFieldA.value = u.uFieldB.value = src.tex; u.uMix.value = 0;
      while (s.face < 6 && faces-- > 0) {
        u.uFace.value = s.face;
        u.uLands.value = 1; this.b.draw(this.scratchLand, 0, null, this.landScene, true); u.uNet.value = this.scratchLand.texture; this.b.draw(this.scratchHue, 0, null, this.hueScene, true); this.b.draw(s.dye, s.face, this.mDye);
        u.uLands.value = 0; this.b.draw(this.scratch, 0, null, this.netScene, true); u.uNet.value = this.scratch.texture; this.b.draw(s.net, s.face, this.mNet);
        s.face++;
      }
      if (s.face >= 6) s.frame = f;
    }
  }
  dispose() {
    for (const s of this.sets) { s.dye.dispose(); s.net.dispose(); }
    for (const t of [this.scratch, this.scratchLand, this.scratchHue, this.mDye, this.mNet, this.towns]) t.dispose();
    for (const m of [...this.netScene.children, ...this.landScene.children, ...this.hueScene.children]) m.material.dispose();
  }
}

// ---- what is too fine for the noise -------------------------------------------------------------------------------

// Two small pictures that repeat without a seam, drawn once and read with mipmaps, so that they are crisp from near and never flicker from afar.
const PERIOD = /* glsl */`
in vec2 vUV;
uint H(ivec2 i, int p, int k) { i = (i % p + p) % p; uint h = uint(i.x) * 0x27d4eb2du ^ (uint(i.y) + 0x165667b1u) * 0x9e3779b1u ^ (uint(k) + 0x3c6ef372u) * 0x85ebca6bu; h = (h ^ (h >> 15)) * 0x2c1b3c6du; h = (h ^ (h >> 12)) * 0x297a2d39u; return h ^ (h >> 15); }
vec4 R(ivec2 i, int p, int k) { uint h = H(i, p, k); return vec4(h & 255u, h >> 8 & 255u, h >> 16 & 255u, h >> 24) / 255.; }
float gn(vec2 uv, int p, int k) {          // gradient noise, p steps to a picture
  vec2 q = uv * float(p), f = fract(q), u = f * f * f * (f * (f * 6. - 15.) + 10.); ivec2 i = ivec2(floor(q)); vec4 v;
  for (int c = 0; c < 4; c++) { ivec2 o = ivec2(c & 1, c >> 1); float a = R(i + o, p, k).x * 6.2831853; v[c] = dot(vec2(cos(a), sin(a)), f - vec2(o)); }
  return mix(mix(v.x, v.y, u.x), mix(v.z, v.w, u.x), u.y) * 1.5;
}
/** Domes that lie on each other: height of the topmost, and a number of its own. */
vec2 domes(vec2 uv, int p, int k, float lo, float hi, float share) {
  vec2 q = uv * float(p); ivec2 i = ivec2(floor(q)); vec2 best = vec2(0.);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { ivec2 c = i + ivec2(x, y); vec4 r = R(c, p, k); if (r.w > share) continue; float w = mix(lo, hi, r.z), d = length(q - vec2(c) - .5 - (r.xy - .5) * .9) / w; if (d < 1.) { float t = sqrt(1. - d * d) * w; if (t > best.x) best = vec2(t, fract(r.z * 7.3 + r.w * 3.1)); } }
  return best;
}`;
// r: a sward: tufts and tussocks of many sizes with hollows between them, the same in every direction, for it is laid out at five sizes. Blades across each other were hair, as long as a house in the larger ones; a: scrub, bushes standing alone and in clumps
const TURF_FRAG = `${PERIOD}
void main() {
  vec2 uv = vUV, w = uv + vec2(gn(uv, 6, 1), gn(uv, 6, 2)) * .03 + vec2(gn(uv, 29, 6), gn(uv, 29, 7)) * .006; float f = gn(w, 5, 3) * .30 + gn(w, 13, 4) * .34 + gn(w, 31, 5) * .30 + gn(uv, 67, 9) * .22, thin = clamp(.55 + gn(uv, 9, 10) * .8, .15, .95);
  float t = domes(w, 47, 21, .30, .85, thin).x * .55 + domes(w, 83, 22, .30, .80, thin).x * .42;
  float thick = gn(uv, 5, 8) * .6 + gn(uv, 11, 9) * .5; vec2 b = domes(uv, 34, 11, .22, .62, clamp(.16 + thick * .55, 0., .8)), c = domes(uv, 61, 12, .25, .6, clamp(.12 + thick * .4, 0., .6)); b.x = max(b.x, c.x * .55);
  gl_FragColor = vec4(clamp(.35 + f * .27 + t * .52, 0., 1.), .5, .5, clamp(b.x * (1.1 + .5 * b.y), 0., 1.));
}`;
// r: waves of the sea, mostly running one way; a: a closed wood seen from above
const WAVE_FRAG = `${PERIOD}
void main() {
  vec2 uv = vUV; uv += vec2(gn(uv, 5, 31), gn(uv, 5, 32)) * .022; float h = 0., all = 0.;
  for (int i = 0; i < 26; i++) { vec4 r = R(ivec2(i, 7), 64, 40); float n = 3. + 24. * float(i) / 26. * (.8 + .4 * r.x), a = .6 + (r.y - .5) * 2.1; vec2 k = floor(vec2(cos(a), sin(a)) * n + .5); float ph = dot(k, uv) * 6.2831853 + r.z * 6.2831853, m = 1. / (1.6 + length(k) * .32); h += (1. - 1.55 * pow(abs(sin(ph * .5)), .85)) * m; all += m; }
  h = h / all * 1.35 + gn(uv, 48, 33) * .10; vec2 t = domes(vUV + vec2(gn(vUV, 40, 35), gn(vUV, 40, 36)) * .004, 38, 34, .52, .86, 1.), y = domes(vUV, 63, 37, .35, .75, .55); t.x = max(t.x, y.x * .55);
  gl_FragColor = vec4(clamp(.5 + h * .62, 0., 1.), .5, .5, clamp(t.x * (.72 + .5 * t.y), 0., 1.));
}`;
const SLOPE_FRAG = /* glsl */`in vec2 vUV; uniform sampler2D uFrom; uniform float uSteep; void main() { vec2 e = vec2(1. / 512., 0.); vec4 c = textureLod(uFrom, vUV, 0.);
  gl_FragColor = vec4(c.r, .5 + uSteep * (textureLod(uFrom, vUV + e, 0.).r - textureLod(uFrom, vUV - e, 0.).r), .5 + uSteep * (textureLod(uFrom, vUV + e.yx, 0.).r - textureLod(uFrom, vUV - e.yx, 0.).r), c.a); }`;
/** {turf, wave}: 512 x 512, rgba: height, its slope to the right and up, the second picture. */
export function bakeFine(baker, renderer) {
  const from = baker.flat(512), out = {}, u = { uFrom: { value: from.texture }, uSteep: { value: 1 } }; from.texture.wrapS = from.texture.wrapT = THREE.RepeatWrapping; const slope = baker.material(u, SLOPE_FRAG);
  for (const [name, frag, steep] of [['turf', TURF_FRAG, 1], ['wave', WAVE_FRAG, 1.6]]) {
    const m = baker.material(u, frag), t = out[name] = new THREE.WebGLRenderTarget(512, 512, { depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping });
    t.texture.colorSpace = THREE.NoColorSpace; baker.draw(from, 0, m); u.uSteep.value = steep; baker.draw(t, 0, slope); m.dispose();
  }
  slope.dispose(); from.dispose(); return out;
}

/** The tables of the land's own noise (land/noise.js): in the first 256 rows, for i and j, the four numbers that k is added to; in two more the slopes. With it a shader asks for the very groves of land/wood.js at every pixel, where the points of the ground lie too far apart to show them. */
export function groveTable() {
  const T = new Float32Array(256 * 258 * 4); for (let j = 0, o = 0; j < 256; j++) for (let i = 0; i < 256; i++) { const A = P[i] + j, B = P[i + 1] + j; T[o++] = P[A]; T[o++] = P[A + 1]; T[o++] = P[B]; T[o++] = P[B + 1]; }
  for (let i = 0, o = 256 * 256 * 4; i < 512; i++, o += 4) { const g = P[i]; T[o] = GX[g]; T[o + 1] = GY[g]; T[o + 2] = GZ[g]; }
  const t = new THREE.DataTexture(T, 256, 258, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.NearestFilter; t.colorSpace = THREE.NoColorSpace; t.needsUpdate = true; return t;
}

// ---- clouds -------------------------------------------------------------------------------------------------------

// Its noise is worked out here and turned askew at every step: the volume that serves the ground has four points to a wave, square with the axes, and drew edges as with a ruler.
const CLOUD_FRAG = `${GRID_GLSL.replace(/^/, 'uniform float uN;')}${TEXEL}
vec3 grad(ivec3 i) { uint h = uint(i.x) * 0x27d4eb2du ^ (uint(i.y) + 0x165667b1u) * 0x9e3779b1u ^ (uint(i.z) + 0x3c6ef372u) * 0x85ebca6bu; h = (h ^ (h >> 15)) * 0x2c1b3c6du; h = (h ^ (h >> 12)) * 0x297a2d39u; h ^= h >> 15; float z = float(h & 65535u) / 32767.5 - 1., a = float(h >> 16) / 65535. * 6.2831853, r = sqrt(max(0., 1. - z * z)); return vec3(r * cos(a), r * sin(a), z); }
/** xyz: slope, w: height, about -1..1 */
vec4 gn1(vec3 p) {
  ivec3 i = ivec3(floor(p)); vec3 f = fract(p), u = f * f * f * (f * (f * 6. - 15.) + 10.), du = 30. * f * f * (f * (f - 2.) + 1.); vec4 o = vec4(0.);
  for (int c = 0; c < 8; c++) { ivec3 k = ivec3(c & 1, c >> 1 & 1, c >> 2); vec3 g = grad(i + k), e = vec3(k), s = mix(1. - u, u, e), ds = du * (e * 2. - 1.); float v = dot(g, f - e); o += vec4(g * (s.x * s.y * s.z) + v * ds * vec3(s.y * s.z, s.x * s.z, s.x * s.y), v * s.x * s.y * s.z); }
  return o;
}
const mat3 ASKEW = mat3(.36,.48,-.8, -.8,.6,0., .48,.64,.6), ASLANT = mat3(.6533,.2706,.7071, -.5,.8528,.1352, -.5665,-.4437,.6945);
/** Two such nets laid through each other at a slant: in one alone every cloud as large as a mesh of it had the mesh's corners and straight sides. */
vec4 gn(vec3 p) { vec4 a = gn1(p), b = gn1(ASLANT * p * 1.09 + 11.3); return (a + vec4(b.xyz * ASLANT, b.w)) * .72 * vec4(vec3(.55), 1.55); }
void main() {
  vec3 d = faceDir(uFace, texelAB()), p = ASKEW * d * 2.7;
  vec3 w = gn(p * .8 + 2.3).xyz + .5 * (gn(p * 1.9 + 5.1).xyz * ASKEW); p += cross(ASKEW * d, w) * .45;                      // curled round a few slow eddies; not by more, or it is folded into sheets with straight hems
  p += cross(ASKEW * d, gn(p * 2.7).xyz) * .20; float v = 0., a = .44; vec3 q = p;
  for (int i = 0; i < 7; i++) { if (2.7 * pow(2.03, float(i)) * 1.57 > uRes * .4) break; vec4 n = gn(q + float(i) * 3.7); v += n.w * a; q = ASKEW * (q * 2.03 + cross(d, n.xyz) * .12) + 1.7; a *= .62; }
  vec3 along = normalize(cross(vec3(0., 0., 1.), d) + 1e-4); vec3 c = ASKEW * (d * 9. + w * 1.4); float comb = gn(vec3(dot(c, along) * .5, c.yz * 1.7)).w * .6 + gn(c * 3.1).w * .4;          // carded wool
  gl_FragColor = vec4(clamp(.492 + v * .62 + comb * .09, 0., 1.), clamp(.5 + .5 * comb, 0., 1.), clamp(.5 + gn(d * 3. + 8.).w, 0., 1.), 1.);
}`;

export function bakeClouds(baker, noise, res, n) {
  // read with faceUV(), whose border is 1/(n+2) of the texture: match it
  const t = baker.array(res, 6, false), u = { uNoise: noise, uN: { value: n }, uFace: { value: 0 }, uRes: { value: res } };
  const m = baker.material(u, CLOUD_FRAG.replace(/vec2 texelAB\(\) \{.*\}/, 'vec2 texelAB() { return (vUV * (uN + 2.) - 1.) / uN * 2. - 1.; }'));
  for (let f = 0; f < 6; f++) { u.uFace.value = f; baker.draw(t, f, m); }
  m.dispose();
  return t;
}

const COVER_FRAG = `${FIELD_GLSL}${REMAP_GLSL}${TEXEL}
void main() {
  vec3 d = faceDir(uFace, texelAB()), o = normalize(cross(d, abs(d.z) < .8 ? vec3(0., 0., 1.) : vec3(1., 0., 0.))), v = cross(d, o); vec4 sum = vec4(0.); float all = 0.;
  for (int i = 0; i < 40; i++) {                                 // a sunflower of samples, dense in the middle
    float k = (float(i) + .5) / 40., a = float(i) * 2.39996, r = sqrt(k) * .19, w = exp(-k * 2.2); vec3 u = faceUV(normalize(d + (o * cos(a) + v * sin(a)) * r));
    float moist = fieldUV(0, u).a, sea = smoothstep(300., -300., landUV(u).r); sum += w * vec4(mix(moist * .66, .43, sea), tuned2(fieldUV(2, u)).g, fieldUV(1, u).a, moist); all += w;
  }
  gl_FragColor = sum / all;
}`;
// The winter of a place, smoothed over some ten kilometres, or its edges would be those of the cells of the recording. r: snow, on its logarithm (globe-common.js, SNOW), g: sea ice, b: mean height (km), a: temperature as recorded
const WINTER_FRAG = `${FIELD_GLSL}${REMAP_GLSL}${TEXEL}
void main() {
  vec3 d = faceDir(uFace, texelAB()), o = normalize(cross(d, abs(d.z) < .8 ? vec3(0., 0., 1.) : vec3(1., 0., 0.))), v = cross(d, o); float cell = 1.5708 / uN, all = 0., ground = 0.; vec4 sum = vec4(0.);
  for (int i = 0; i < 28; i++) { float k = (float(i) + .5) / 28., a = float(i) * 2.39996, w = exp(-k * 2.6); vec3 u = faceUV(normalize(d + (o * cos(a) + v * sin(a)) * sqrt(k) * cell * 1.9)); vec4 f = tuned0(fieldUV(0, u)); float e = landUV(u).r, dry = smoothstep(-60., 20., e); sum += w * vec4(f.g * dry, f.b * (1. - dry), max(e, 0.) * .001 * dry, f.r); all += w; ground += w * dry; }          // snow is recorded on land alone, ice at sea
  gl_FragColor = sum / max(vec4(ground, all - ground, ground, all), .001) * vec4(.8, 1., .125, 1.);
}`;
/** What clouds, snow and ice go by: some faces a picture while time runs, nothing while it stands. Layers 0..5 the country for the clouds, 6..11 its winter. */
export class CoverBake {
  constructor(baker, tex, maps) {
    const n = tex.uniforms.uN.value; this.b = baker; this.tex = tex; this.res = n + 2; this.t = baker.array(this.res, 12, true); this.face = 0; this.left = 6; this.key = '';
    this.u = { ...tex.uniforms, uMapS: maps.uMapS, uMapO: maps.uMapO, uFace: { value: 0 }, uRes: { value: this.res } }; [this.m, this.w] = [COVER_FRAG, WINTER_FRAG].map(f => baker.material(this.u, f.replace(/vec2 texelAB\(\) \{.*\}/, 'vec2 texelAB() { return (vUV * (uN + 2.) - 1.) / uN * 2. - 1.; }')));
  }
  get texture() { return this.t.texture; }
  /** all: do not wait, the picture is for a test. */
  update(all, stamp) {
    const x = this.tex; if (!x.ready || stamp === this.stamp) return; this.stamp = stamp; const key = `${x.show[0].frame?.i} ${x.show[1].frame?.i} ${x.mix.toFixed(2)} ${x.landVersion}`; if (key !== this.key) { this.left = this.key ? 6 : 12; if (!this.key) all = true; this.key = key; }
    for (let n = all ? 6 : 2; n > 0 && this.left > 0; n--) { this.left--; this.face = (this.face + 1) % 6; this.u.uFace.value = this.face; this.b.draw(this.t, this.face, this.m); this.b.draw(this.t, this.face + 6, this.w); }
  }
  dispose() { this.t.dispose(); this.m.dispose(); this.w.dispose(); }
}
/** The one of these that ground and sky share. `use()` when a layer goes. */
export function coverOf(ctx, uniforms) {
  if (ctx.app.cover) { ctx.app.cover.users++; return ctx.app.cover; }
  const baker = new Baker(ctx.renderer), c = ctx.app.cover = new CoverBake(baker, ctx.tex, uniforms), over = c.dispose.bind(c); c.users = 1; uniforms.uCover.value = c.texture;
  c.dispose = () => { if (--c.users) return; over(); baker.dispose(); ctx.app.cover = null; uniforms.uCover.value = null; }; return c;
}
