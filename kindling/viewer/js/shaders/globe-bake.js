// Textures drawn once by the GPU and then only read, so the globe itself stays cheap:
//   Terrain  when the land changes: the recorded heights with coasts, ridges and rivers finer than a data cell.
//   Dye      once per recorded frame: where the peoples' colour, their roads and their power soaked into the cloth.
//   Clouds   once: wisps.
// Every face carries a border of PAD texels that repeats what lies past its edge. Each texel is computed from its
// direction alone, so both sides of a cube edge agree and no seam can appear.
import * as THREE from 'three';
import { GRID_GLSL, M } from '../grid.js';
import { FIELD_GLSL } from '../textures.js';
import { NOISE_GLSL, DYE_GLSL, REMAP_GLSL, remap } from './globe-common.js';

export const PAD = 6;
const QUAD = /* glsl */`out vec2 vUV; void main() { vUV = uv; gl_Position = vec4(position.xy, 0., 1.); }`;
/** Baked-texture coordinate from face coordinates ab in [-1,1], and the reverse for the texel being drawn. */
export const BAKED_GLSL = /* glsl */`
#ifndef PACKED
#define PACKED 0
#endif
// height km, slope along the two tangents, depth among surroundings. On devices without half-float targets the same
// four numbers are squeezed into bytes.
vec4 packGeo(vec4 g) {
#if PACKED
  return vec4(.5 + .5 * sign(g.x) * sqrt(min(abs(g.x) / 9., 1.)), .5 + .5 * g.yz / (.15 + abs(g.yz)), clamp(.5 + g.w, 0., 1.));
#else
  return g;
#endif
}
vec4 unpackGeo(vec4 g) {
#if PACKED
  vec3 q = clamp(g.xyz * 2. - 1.0039, -.99, .99); return vec4(sign(q.x) * q.x * q.x * 9., .15 * q.yz / (1. - abs(q.yz)), g.w - .5);
#else
  return g;
#endif
}
vec2 bakedUV(vec2 ab, float res) { return ((ab + 1.) * .5 * (res - ${2 * PAD}.) + ${PAD}.) / res; }`;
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
  flat(res) {
    const t = new THREE.WebGLRenderTarget(res, res, { type: THREE.UnsignedByteType, format: THREE.RGBAFormat, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
    t.texture.colorSpace = THREE.NoColorSpace;
    return t;
  }
  material(uniforms, fragmentShader) {
    return new THREE.ShaderMaterial({ uniforms, vertexShader: QUAD, fragmentShader, defines: { PACKED: this.half ? 0 : 1 }, depthTest: false, depthWrite: false, blending: THREE.NoBlending });
  }
  /** Draw a full-face material, then optional line/point meshes on top, into one layer. */
  draw(target, layer, mat, over = null, clear = false) {
    const r = this.r, auto = r.autoClear;
    r.autoClear = false;
    r.setRenderTarget(target, layer);
    if (clear) { r.getClearColor(this.cc ||= new THREE.Color()); const a = r.getClearAlpha(); r.setClearColor(0, 0); r.clear(true, false, false); r.setClearColor(this.cc, a); }
    if (mat) { this.quad.material = mat; r.render(this.scene, this.cam); }
    if (over) r.render(over, this.cam);
    r.setRenderTarget(null);
    r.autoClear = auto;
  }
  dispose() { this.quad.geometry.dispose(); }
}

// ---- terrain -----------------------------------------------------------------------------------------------------

// h(d): the recorded heights, smoothed so cells do not show, then given the ridges and ragged coasts that a cell is
// too coarse to hold. Near the middle of a shore cell it returns to the recorded side of the sea level, because that
// is where towns stand.
const HEIGHT = /* glsl */`
uniform sampler2DArray uCoef;          // r = sharpened height (km), g = height range among neighbours (km), b = 1 where a town ever stood
const vec3 KERNEL[12] = vec3[12](vec3(0.,.526,.851),vec3(0.,-.526,.851),vec3(0.,.526,-.851),vec3(0.,-.526,-.851),
  vec3(.526,.851,0.),vec3(-.526,.851,0.),vec3(.526,-.851,0.),vec3(-.526,-.851,0.),
  vec3(.851,0.,.526),vec3(.851,0.,-.526),vec3(-.851,0.,.526),vec3(-.851,0.,-.526));
vec2 smoothH(vec3 d, float cell) {
  vec2 s = textureLod(uCoef, faceUV(d), 0.).rg * 2.;
  for (int i = 0; i < 12; i++) s += textureLod(uCoef, faceUV(d + KERNEL[i] * cell * .72), 0.).rg;
  return s / 14.;
}
/** The large shape: recorded heights with ragged coasts, and in rough country the main ranges. x km, y how rough. */
vec2 baseKm(vec3 d, float cell, vec3 w) {
  vec2 hr = smoothH(normalize(d + w * cell * .8), cell);
  float f = 1. / (cell * 1.5), h = hr.x, r = hr.y, land = smoothstep(-.02, .12, h);
  // a fine grid has recorded its own ridges; only a coarse one needs many invented ones
  float need = mix(.30, 1., smoothstep(.006, .03, cell)), rough = (r * .50 + max(h, 0.) * .10) * need;
  vec3 q = d + w * cell * .5; vec4 n = noise(q * f * .62 + 1.9); q += n.xyz * .20 / f;
  float v1 = 1. - abs(noise(q * f * .95 + 5.3).w * 1.5), v2 = 1. - abs(noise(q * f * 2.0 + 8.1).w * 1.6);
  v1 *= v1; v2 *= v2;
  return vec2(h + land * rough * ((v1 - .42) + (v2 - .42) * .42 * v1), rough * land);
}
/** One octave of what running water does: furrows that run down the slope. Around every lattice point the furrows are
 *  straight and parallel; their blend bends with the slope. Returns the profile -1..1 and its gradient. */
vec4 furrows(vec3 p, vec3 side, float f) {
  vec3 q = p * f, i0 = floor(q - .5), g = vec3(0.); float c = 0., W = 1e-4;
  for (int i = 0; i < 8; i++) {
    vec3 c0 = i0 + vec3(i & 1, i >> 1 & 1, i >> 2), j = fract(sin(vec3(dot(c0, vec3(127.1, 311.7, 74.7)), dot(c0, vec3(269.5, 183.3, 246.1)), dot(c0, vec3(113.5, 271.9, 124.6)))) * 43758.5453) - .5;
    vec3 o = q - (c0 + .5 + j * .5); float w = max(0., 1. - dot(o, o) * .85); w *= w; w *= w;
    float a = dot(o, side) * 6.2832 + j.x * 6.; c += w * cos(a); g -= w * sin(a) * side; W += w;
  }
  return vec4(g * 6.2832 * f, c) / W;
}
float heightKm(vec3 d, float texel) {
  float cell = 1.5708 / uN, f = 1. / (cell * 1.5);
  vec3 w = noise(d * f * .9 + 3.1).xyz * .55 + noise(d * f * 2.1 + 7.7).xyz * .22 + noise(d * f * 4.7 + 1.3).xyz * .1;
  vec2 hr = baseKm(d, cell, w);
  float h = hr.x, land = smoothstep(-.02, .12, h);
  if (hr.y > .004) {
    // which way is down, then ravines, their side valleys, and the gullies in those: each octave follows the last
    vec3 t1 = normalize(cross(d, abs(d.z) < .8 ? vec3(0., 0., 1.) : vec3(1., 0., 0.))), t2 = cross(d, t1); float e = cell * .16;
    vec3 S = (t1 * (baseKm(normalize(d + t1 * e), cell, w).x - h) + t2 * (baseKm(normalize(d + t2 * e), cell, w).x - h)) / e;       // km per radian
    float wave = cell * .62, amp = 1., top = 0.;
    for (int i = 0; i < 5; i++) {
      float fade = smoothstep(2.2, 4.5, wave / texel); if (fade <= 0.) break;
      float s = length(S); vec3 side = cross(d, S) / max(s, 1e-5);
      vec4 g = furrows(d + float(i) * 7.13, side, 1. / wave);
      float a = min(s * wave * .115, hr.y * .62 * amp) * fade;
      h += (g.w * .8 - .2) * a * land; S += (g.xyz - d * dot(g.xyz, d)) * a * .8 * land;
      wave *= .5; amp *= .56;
    }
  }
  float plain = noise(d * f * 2.6 + w + 9.).w * .6 + noise(d * f * 6.1 + 2.).w * .3 + noise(d * f * 13. + 4.).w * .15;
  h += plain * (.018 + min(hr.y, .5) * .10);
  // hold recorded land above water and recorded sea below it where the cell's middle is
  vec3 uv = faceUV(d); vec2 c = fract(uv.xy * (uN + 2.)) - .5;
  vec3 middle = vec3((floor(uv.xy * (uN + 2.)) + .5) / (uN + 2.), uv.z); float raw = landUV(middle).r * .001, town = textureLod(uCoef, middle, 0.).b;
  float mid = smoothstep(.40, .05, length(c) * (1. + w.x * .8 + w.z * .4)) * smoothstep(1.4, .6, abs(raw));
  mid = max(mid, town * smoothstep(.50, .40, length(c) * (1. + w.x * .55 + w.z * .30 + noise(d * f * 11.).w * .22)));         // room for all of a town, its fields and its roads
  return mix(h, raw > 0. ? max(h, .012 + raw * .25) : min(h, -.012 + raw * .25), mid);
}`;

const HEIGHT_FRAG = `${FIELD_GLSL}${BAKED_GLSL}${NOISE_GLSL}${HEIGHT}${TEXEL}
void main() {
  vec3 d = faceDir(uFace, texelAB());
  float h = heightKm(d, 1.5708 / uRes);
#if PACKED
  float q = clamp((h + 9.) / 18., 0., .9999) * 255.; gl_FragColor = vec4(floor(q) / 255., fract(q), 0., 1.);
#else
  gl_FragColor = vec4(h, 0., 0., 1.);
#endif
}`;

/** Two unit tangents of a face at d; the baked slope is stored along them. */
export const TANGENT_GLSL = /* glsl */`
void faceTangents(float f, vec3 d, out vec3 t1, out vec3 t2) {
  vec3 u = f < .5 ? vec3(0.,1.,0.) : f < 1.5 ? vec3(0.,-1.,0.) : f < 2.5 ? vec3(-1.,0.,0.) : f < 3.5 ? vec3(1.,0.,0.) : vec3(0.,1.,0.);
  t1 = normalize(u - d * dot(u, d)); t2 = cross(d, t1);
}`;

// slope from the finished heights, and how deep a place lies among its surroundings
const RELIEF_FRAG = `${GRID_GLSL.replace(/^/, 'uniform float uN;')}${NOISE_GLSL}${TANGENT_GLSL}${BAKED_GLSL}${TEXEL}
uniform sampler2D uHeight; uniform float uMode;
float H(vec2 o) {
  vec4 t = texelFetch(uHeight, ivec2(clamp(gl_FragCoord.xy + o, vec2(0.), vec2(uRes - 1.))), 0);
#if PACKED
  return (t.r * 255. + t.g) / 255. * 18. - 9.;
#else
  return t.r;
#endif
}
void main() {
  vec2 ab = texelAB(); float e = 2. / (uRes - ${2 * PAD}.);
  vec3 d = faceDir(uFace, ab);
  float h = H(vec2(0.));
  if (uMode < .5) {
    vec3 a = faceDir(uFace, ab + vec2(e, 0.)) - faceDir(uFace, ab - vec2(e, 0.)), b = faceDir(uFace, ab + vec2(0., e)) - faceDir(uFace, ab - vec2(0., e));
    float ha = max(H(vec2(1., 0.)), -.4) - max(H(vec2(-1., 0.)), -.4), hb = max(H(vec2(0., 1.)), -.4) - max(H(vec2(0., -1.)), -.4);
    vec3 G = (ha * cross(b, d) + hb * cross(d, a)) / dot(d, cross(a, b)) * ${(1000 * M).toExponential(8)};
    vec3 t1, t2; faceTangents(uFace, d, t1, t2);
    float around = 0.;
    for (int i = 0; i < 8; i++) { float w = float(i) * .7854; around += max(H(vec2(cos(w), sin(w)) * 4.5), 0.); }
    gl_FragColor = packGeo(vec4(h, dot(G, t1), dot(G, t2), max(h, 0.) - around * .125));
  } else {
    // r river (drawn after), g blotches for snow, ice and woods to break along, b creases of draped silk, a finer blotches
    vec3 w = noise(d * 3.1).xyz;
    float g = noise(d * 9. + w * .8).w * .5 + noise(d * 21. + w).w * .28 + noise(d * 47.).w * .2 + noise(d * 101.).w * .14;
    float s = noise(vec3(d.xy * 5., d.z * 5.) + w * 1.6).w;
    float fold = 1. - abs(sin(s * 9. + noise(d * 14.).w * 1.4));
    float fine = noise(d * 160.).w * .5 + noise(d * 330.).w * .35 + noise(d * 71.).w * .3;
    gl_FragColor = vec4(0., g * .5 + .5, fold, fine * .5 + .5);
  }
}`;

// ---- threads ------------------------------------------------------------------------------------------------------

// Ribbons between neighbouring cells, projected into one face. Used for rivers, and for roads and power.
const SEGS = 10, STRIDE = 16;
const RIBBON_VERT = `${GRID_GLSL.replace(/^/, 'uniform float uN;')}${NOISE_GLSL}
in vec3 aFrom, aTo, aOut, aIn; in vec4 aVal;      // aVal: weight at from, at to, second weight at from, at to
uniform float uFace, uRes; uniform vec4 uWidth;     // cells: base, per weight, meander, least width in texels
out vec3 vW; out vec2 vAcross;
void main() {
  float t = position.x, side = position.y, cell = 1.5708 / uN;
  // a smooth curve that leaves along aOut and arrives along aIn, so threads run through a crossing instead of kinking
  float t2 = t * t, t3 = t2 * t;
  vec3 p = aFrom * (2. * t3 - 3. * t2 + 1.) + aOut * (t3 - 2. * t2 + t) + aTo * (3. * t2 - 2. * t3) + aIn * (t3 - t2);
  vec3 along = aFrom * (6. * t2 - 6. * t) + aOut * (3. * t2 - 4. * t + 1.) + aTo * (6. * t - 6. * t2) + aIn * (3. * t2 - 2. * t);
  p = normalize(p); vec3 across = normalize(cross(p, along));
  float hold = sin(t * 3.14159);
  vec4 n = noise(p / cell * .62 + 11.), n2 = noise(p / cell * 1.9 + 4.);
  p += across * (n.w * 1.1 + n2.w * .45) * hold * cell * uWidth.z;
  float v = mix(aVal.x, aVal.y, t);
  float w = max((uWidth.x + uWidth.y * v) * cell * (1. + .35 * n2.x), uWidth.w * 1.5708 / uRes);
  p = normalize(p + across * side * w);
  // into this face's flat coordinates
  vec3 C = faceDir(uFace, vec2(0.)), U = normalize(faceDir(uFace, vec2(.2, 0.)) - C * dot(faceDir(uFace, vec2(.2, 0.)), C)), V = cross(C, U);
  float c = dot(p, C);
  vec2 ab = atan(vec2(dot(p, U), dot(p, V)) / max(c, .05)) * 1.2732395447;
  vec2 px = ab * (uRes - ${2 * PAD}.) / uRes;
  gl_Position = min(dot(normalize(aFrom), C), dot(normalize(aTo), C)) < .4 ? vec4(9., 9., 9., 1.) : vec4(px, 0., 1.);   // a whole ribbon, or none
  vW = vec3(v, mix(aVal.z, aVal.w, t), n.w); vAcross = vec2(side, t * 7. + dot(aFrom, vec3(91., 57., 33.)));
}`;

function ribbon(max) {
  const g = new THREE.InstancedBufferGeometry(), pos = [], idx = [];
  for (let i = 0; i <= SEGS; i++) for (const s of [-1, 1]) pos.push(i / SEGS, s, 0);
  for (let i = 0; i < SEGS; i++) { const a = i * 2; idx.push(a, a + 1, a + 3, a, a + 3, a + 2); }
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  const buf = new THREE.InstancedInterleavedBuffer(new Float32Array(max * STRIDE), STRIDE).setUsage(THREE.DynamicDrawUsage);
  g.setAttribute('aFrom', new THREE.InterleavedBufferAttribute(buf, 3, 0));
  g.setAttribute('aTo', new THREE.InterleavedBufferAttribute(buf, 3, 3));
  g.setAttribute('aVal', new THREE.InterleavedBufferAttribute(buf, 4, 6));
  g.setAttribute('aOut', new THREE.InterleavedBufferAttribute(buf, 3, 10));
  g.setAttribute('aIn', new THREE.InterleavedBufferAttribute(buf, 3, 13));
  g.instanceCount = 0;
  return { g, buf };
}

/** Cell centres pushed about by slow waves, a few cells long, so that nothing drawn along cells looks ruled. */
function bend(grid, amount) {
  const { C, xyz } = grid, out = new Float32Array(C * 3), cell = 1.5708 / grid.n, k = 1 / cell;
  for (let i = 0; i < C * 3; i += 3) {
    const x = xyz[i] * k, y = xyz[i + 1] * k, z = xyz[i + 2] * k;
    out[i] = xyz[i] + amount * cell * (Math.sin(y * .83 + z * .57 + 1.3) * .6 + Math.sin(z * 1.71 - x * .9) * .4);
    out[i + 1] = xyz[i + 1] + amount * cell * (Math.sin(z * .79 - x * .61 + 4.1) * .6 + Math.sin(x * 1.63 + y * .8) * .4);
    out[i + 2] = xyz[i + 2] + amount * cell * (Math.sin(x * .87 + y * .53 + 2.2) * .6 + Math.sin(y * 1.57 - z * .7) * .4);
  }
  return out;
}

export class TerrainBake {
  constructor(baker, ctx, noise, res) {
    this.b = baker; this.ctx = ctx; this.res = res;
    const n = ctx.grid.n, p = n + 2;
    this.geo = baker.array(res, 6, true, true);
    this.aux = baker.array(res, 6, false, true);
    const type = baker.half ? THREE.HalfFloatType : THREE.UnsignedByteType;
    this.scratch = new THREE.WebGLRenderTarget(res, res, { type, format: THREE.RGBAFormat, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
    this.coef = new THREE.DataArrayTexture(new Uint16Array(6 * p * p * 4), p, p, 6);
    Object.assign(this.coef, { format: THREE.RGBAFormat, type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false, unpackAlignment: 4 });
    const u = this.u = { ...ctx.tex.uniforms, uNoise: noise, uCoef: { value: this.coef }, uFace: { value: 0 }, uRes: { value: res }, uHeight: { value: this.scratch.texture }, uMode: { value: 0 } };
    this.mHeight = baker.material(u, HEIGHT_FRAG);
    this.mRelief = baker.material(u, RELIEF_FRAG);
    this.rivers = ribbon(Math.min(40000, ctx.grid.C));
    this.mRiver = new THREE.ShaderMaterial({
      uniforms: { ...u, uWidth: { value: new THREE.Vector4(.014, .12, .5, 1.1) } }, vertexShader: RIBBON_VERT,
      fragmentShader: `in vec3 vW; in vec2 vAcross; void main() { float s = 1. - vAcross.x * vAcross.x; gl_FragColor = vec4(sqrt(s) * (.45 + .55 * vW.x) * (1. - vW.y), 0., 0., 0.); }`,
      depthTest: false, depthWrite: false, side: THREE.DoubleSide, transparent: true,
      blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor
    });
    const m = new THREE.Mesh(this.rivers.g, this.mRiver); m.frustumCulled = false;
    this.riverScene = new THREE.Scene(); this.riverScene.add(m);
    this.key = null; this.face = 6;
  }
  get done() { return this.face >= 6; }

  /** 1 in every cell by the water where a town stands at any time of the recording. */
  coastTowns(land) {
    const { grid, data } = this.ctx, nbr = grid.nbr, h = land.height, t = new Float32Array(grid.C);
    for (const k in data.sites) {
      const c = data.sites[k].cell; if (!(h[c] > 0)) continue;
      for (let q = 0; q < 4; q++) { const a = nbr[c * 4 + q], s = q < 2 ? 2 : 0; if (h[a] <= 0 || h[nbr[a * 4 + s]] <= 0 || h[nbr[a * 4 + s + 1]] <= 0) t[c] = 1; }
    }
    return t;
  }
  /** Has a town appeared on a shore that was drawn without it? */
  outgrown() { if (!this.towns || !this.done) return false; const t = this.coastTowns(this.land); for (let i = 0; i < t.length; i++) if (t[i] && !this.towns[i]) return true; return false; }

  /** Start over for new land. One face is drawn per call to step(). */
  start(land) {
    this.key = land.key; this.face = 0; this.land = land;
    const { grid } = this.ctx, { nbr, C, n } = grid, h = land.height, c = new Float32Array(C), r = new Float32Array(C), H = THREE.DataUtils.toHalfFloat;
    // sharpen first, so that the smoothing in the shader gives the recorded heights back
    for (let i = 0; i < C; i++) {
      const o = i * 4, a = h[nbr[o]], b = h[nbr[o + 1]], d = h[nbr[o + 2]], e = h[nbr[o + 3]], v = h[i];
      c[i] = (v + .5 * (v - (a + b + d + e) / 4)) * .001;
      r[i] = Math.min(2.5, (Math.max(a, b, d, e, v, 0) - Math.max(0, Math.min(a, b, d, e, v))) * .001);
    }
    // a second round against what the smoothing really does to the first
    const c2 = this.c2 ||= new Float32Array(C);
    for (let i = 0; i < C; i++) { const o = i * 4; c2[i] = c[i] + h[i] * .001 - (c[i] * .56 + .11 * (c[nbr[o]] + c[nbr[o + 1]] + c[nbr[o + 2]] + c[nbr[o + 3]])); }
    c.set(c2);
    const t = this.towns = this.coastTowns(land), p = n + 2, tmp = this.tmp ||= new Float32Array(6 * p * p * 4), out = this.coef.image.data;
    for (let f = 0; f < 6; f++) { const o = f * p * p * 4; grid.padFace(c, f, tmp, o, 4, 0); grid.padFace(r, f, tmp, o, 4, 1); grid.padFace(t, f, tmp, o, 4, 2); }
    for (let i = 0; i < tmp.length; i++) out[i] = H(tmp[i]);
    this.coef.needsUpdate = true;
    this.riverLines(land);
  }

  // The recording has river sizes but not which cell drains where. Water goes to the neighbour that carries most without
  // climbing. Then each course is eased off the grid: a river does not turn at right angles.
  riverLines(land) {
    const { grid } = this.ctx, { nbr, C, xyz } = grid, { height: h, river } = land, a = this.rivers.buf.array;
    const least = 60, max = a.length / STRIDE, next = new Int32Array(C).fill(-1), from = new Int32Array(C).fill(-1), size = 1.5708 / grid.n;
    let node = bend(grid, .75), other = new Float32Array(node);
    for (let i = 0; i < C; i++) {
      if (river[i] < least || h[i] <= 0) continue;
      let to = -1, best = -Infinity;
      for (let q = 0; q < 4; q++) {
        const m = nbr[i * 4 + q], sea = h[m] <= 0;
        if (next[m] === i || (!sea && river[m] < least * .7)) continue;
        const s = (sea ? 230 : Math.min(river[m], river[i] + 60)) - Math.max(0, h[m] - h[i]) * .25 - (river[m] < river[i] && !sea ? 25 : 0) + Math.min(20, (h[i] - h[m]) * .02);
        if (s > best) { best = s; to = m; }
      }
      if (to < 0) continue;
      next[i] = to;
      if (from[to] < 0 || river[i] > river[from[to]]) from[to] = i;          // the main stem runs straight on
    }
    for (let round = 0; round < 3; round++) {
      for (let i = 0; i < C; i++) {
        const to = next[i];
        if (to < 0 && from[i] < 0) continue;
        const p = from[i] < 0 ? i : from[i], q = to < 0 ? i : to;
        for (let d = 0; d < 3; d++) other[i * 3 + d] = node[i * 3 + d] * .4 + (node[p * 3 + d] + node[q * 3 + d]) * .3;
      }
      [node, other] = [other, node];
    }
    let k = 0;
    for (let i = 0; i < C && k < max; i++) {
      const to = next[i];
      if (to < 0) continue;
      const w = Math.max(0, river[i] - least) / (255 - least), w2 = h[to] <= 0 ? w : Math.max(0, river[to] - least) / (255 - least), o = k++ * STRIDE;
      a[o + 6] = w; a[o + 7] = w2; a[o + 8] = from[i] < 0 ? .9 : 0; a[o + 9] = next[to] < 0 && h[to] > 0 ? .9 : 0;   // springs and sinks taper off instead of ending in a stump
      const up = from[i] < 0 ? i : from[i], on = next[to] < 0 ? to : next[to];
      for (let d = 0; d < 3; d++) {
        a[o + d] = node[i * 3 + d]; a[o + 3 + d] = node[to * 3 + d];
        a[o + 10 + d] = (node[to * 3 + d] - node[up * 3 + d]) * (up === i ? 1 : .5); a[o + 13 + d] = (node[on * 3 + d] - node[i * 3 + d]) * (on === to ? 1 : .5);
      }
    }
    this.rivers.g.instanceCount = k; this.rivers.buf.clearUpdateRanges(); this.rivers.buf.addUpdateRange(0, Math.max(1, k) * STRIDE); this.rivers.buf.needsUpdate = true;
  }

  step() {
    if (this.done) return;
    const f = this.face++, u = this.u, last = f === 5;
    u.uFace.value = f;
    this.b.draw(this.scratch, 0, this.mHeight);
    // the mip chain covers all layers at once, so it is built with the last face only
    this.geo.texture.generateMipmaps = this.aux.texture.generateMipmaps = last;
    u.uMode.value = 0; this.b.draw(this.geo, f, this.mRelief);
    u.uMode.value = 1; this.aux.texture.generateMipmaps = false; this.b.draw(this.aux, f, this.mRelief);
    this.aux.texture.generateMipmaps = last; this.b.draw(this.aux, f, null, this.riverScene);
  }
  dispose() {
    for (const t of [this.geo, this.aux, this.scratch, this.coef, this.mHeight, this.mRelief, this.mRiver, this.rivers.g]) t.dispose();
  }
}

// ---- dye ----------------------------------------------------------------------------------------------------------

// The colour itself. People settle along threads (roads, trade) and in towns; between them the dye only stains.
const DYE_FRAG = `${FIELD_GLSL}${REMAP_GLSL}${NOISE_GLSL}${DYE_GLSL}${TEXEL}
uniform sampler2D uNet;
void main() {
  vec3 d = faceDir(uFace, texelAB()); float cell = 1.5708 / uN, f = 1. / cell;
  vec3 w = noise(d * f * .8 + 5.).xyz * .5 + noise(d * f * 2.3).xyz * .25 + noise(d * f * 5.9 + 3.).xyz * .13;
  vec3 q = normalize(d + w * cell * .75);
  // people work the land some way out from where they sleep: two rings of samples, about nine kilometres out
  float reach = max(cell * .8, .032), who = tuned2(field(2, q)).g * 2.; vec4 hue = field(3, q) * 2.;
  vec3 o = normalize(cross(q, abs(q.z) < .8 ? vec3(0., 0., 1.) : vec3(1., 0., 0.))), v = cross(q, o);
  for (int i = 0; i < 12; i++) {
    float a = float(i) * 1.0472 + (i < 6 ? 0. : .5236);
    vec3 z = q + (o * cos(a) + v * sin(a)) * reach * (i < 6 ? 1. : .5);
    who += tuned2(field(2, z)).g; hue += field(3, z);
  }
  who /= 14.; hue /= 14.;
  // pigment runs down into valleys and along the shore and is slow to climb
  float here = landUV(faceUV(d)).r, round0 = 0.; for (int i = 0; i < 4; i++) { float a = float(i) * 1.5708 + .4; round0 += max(landUV(faceUV(normalize(d + (o * cos(a) + v * sin(a)) * cell * .9))).r, 0.); }
  who *= clamp(1. - (here - round0 * .25) * .0011, .55, 1.4) * mix(1., .72, smoothstep(500., 2200., here));
  vec4 net = textureLod(uNet, vUV, 0.);
  float grain = noise(d * f * 7. + w * 2.).w * .5 + noise(d * f * 17.).w * .4;
  float stain = smoothstep(.04 + grain * .06, .80, who);                           // log density, so a hamlet still tints
  stain += .20 * smoothstep(.07, .15, stain) * (1. - smoothstep(.15, .34, stain));                    // it dries to a darker rim
  float line = net.r * (.55 + .45 * smoothstep(0., .5, who));
  float dens = stain * stain * 1.5 + stain * .55 + line * 1.7 + net.b * 2.8;
  vec2 hv = hue.xy - .50196; float strength = smoothstep(.0, .025, length(hv));
  vec3 dye = mix(vec3(.45, .36, .29), folkDye(folkHue(hue)), strength);            // an empty road is just worn brown
  gl_FragColor = vec4(dye, 1. - exp(-dens * .8));
}`;

const NET_FRAG = `${TEXEL}
uniform sampler2D uNet, uDye; uniform float uFaces;
float H(vec2 o) { vec4 n = textureLod(uNet, vUV + o / uRes, 0.); return textureLod(uDye, vUV + o / uRes, 0.).a * .8 + n.r * .35 + n.g * .55; }
void main() {
  vec4 n = textureLod(uNet, vUV, 0.);
  vec2 g = vec2(H(vec2(1., 0.)) - H(vec2(-1., 0.)), H(vec2(0., 1.)) - H(vec2(0., -1.)));
  gl_FragColor = vec4(n.r, n.g, g * .5 / (.25 + length(g)) + .5);
}`;

const BLOB_VERT = RIBBON_VERT.replace(/void main\(\) \{[\s\S]*$/, `void main() {
  float cell = 1.5708 / uN; vec3 C = faceDir(uFace, vec2(0.)), t = faceDir(uFace, vec2(.2, 0.)), U = normalize(t - C * dot(t, C)), V = cross(C, U);
  float r = max(aVal.x * cell, 2.2 * 1.5708 / uRes);
  vec3 p = normalize(aFrom + (U * position.x + V * position.y) * r);
  float c = dot(p, C); vec2 ab = atan(vec2(dot(p, U), dot(p, V)) / max(c, .05)) * 1.2732395447;
  gl_Position = dot(aFrom, C) < .4 ? vec4(9., 9., 9., 1.) : vec4(ab * (uRes - ${2 * PAD}.) / uRes, 0., 1.);
  vW = vec3(aVal.yz, aVal.w); vAcross = position.xy;
}`);

export class DyeBake {
  constructor(baker, ctx, noise, res, sets = 3) {
    this.b = baker; this.ctx = ctx; this.res = res;
    this.sets = Array.from({ length: sets }, () => ({ dye: baker.array(res, 6, false), net: baker.array(res, 6, false), frame: null, next: null, face: 6, used: 0 }));
    this.scratch = baker.flat(res); this.scratchDye = baker.flat(res);
    const t = ctx.tex.uniforms;
    const c = ctx.app.cloth.uniforms;
    this.map = Object.fromEntries(['people', 'power', 'flowgoods'].map(n => [n, remap(ctx.data, n)]));
    const u = this.u = { uMapS: c.uMapS, uMapO: c.uMapO, uFieldA: { value: null }, uFieldB: { value: null }, uLand: t.uLand, uMix: { value: 0 }, uN: t.uN, uNoise: noise,
      uFace: { value: 0 }, uRes: { value: res }, uNet: { value: this.scratch.texture }, uDye: { value: this.scratchDye.texture } };
    this.mDye = baker.material(u, DYE_FRAG);
    this.mNet = baker.material(u, NET_FRAG);
    this.roads = ribbon(24000);
    const line = (geo, vert, frag, width) => {
      const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({
        uniforms: { ...u, uWidth: { value: width } }, vertexShader: vert, fragmentShader: frag, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
        transparent: true, blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor
      }));
      m.frustumCulled = false; return m;
    };
    this.netScene = new THREE.Scene();
    // the gold thread runs inside the road, twisted like cord
    this.netScene.add(line(this.roads.g, RIBBON_VERT, `in vec3 vW; in vec2 vAcross; void main() {
      float x = abs(vAcross.x), s = 1. - x * x, g = vW.y, core = smoothstep(.62, .12, x) * smoothstep(.02, .35, g);
      float twist = .84 + .16 * sin((vAcross.y + vAcross.x * .22) * 26.);
      gl_FragColor = vec4(s * sqrt(s) * (.25 + .75 * vW.x) * smoothstep(0., .08, vW.x), core * (.35 + .65 * g) * twist, 0., 0.); }`, new THREE.Vector4(.08, .30, .20, 1.5)));
    const geo = new THREE.InstancedBufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); geo.setIndex([0, 1, 2, 0, 2, 3]);
    const buf = this.townBuf = new THREE.InstancedInterleavedBuffer(new Float32Array(Math.min(16384, 4096) * 10), 10).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aFrom', new THREE.InterleavedBufferAttribute(buf, 3, 0)); geo.setAttribute('aVal', new THREE.InterleavedBufferAttribute(buf, 4, 6));
    geo.instanceCount = 0; this.towns = geo;
    this.netScene.add(line(geo, BLOB_VERT, `in vec3 vW; in vec2 vAcross; void main() {
      float a = atan(vAcross.y, vAcross.x), r = length(vAcross) * (1.04 + .09 * sin(a * 2. + vW.z) + .06 * sin(a * 3. - vW.z * 3.) + .03 * sin(a * 7. + vW.z * 5.));
      float s = clamp(1. - r, 0., 1.); s = s * s * (3. - 2. * s);
      gl_FragColor = vec4(0., smoothstep(.80, 1., s) * vW.y, s * vW.x, 0.); }`, new THREE.Vector4()));
    this.lut = null; this.tick = 0; this.work = null;
  }

  has(frame) { for (const s of this.sets) if (s.frame === frame) return s; return null; }

  /** Roads as threads: each cell ties to its two strongest neighbours, so a dense quarter stays a web, not a grid. */
  threads(frame) {
    const { grid, data } = this.ctx, { nbr, C, xyz } = grid, road = frame.field('road'), flow = frame.field('flowgoods'), power = frame.field('power');
    const a = this.roads.buf.array, max = a.length / STRIDE, v = this.val ||= new Float32Array(C), mark = this.mark ||= new Uint8Array(C), least = .07;
    const [fs, fo] = this.map.flowgoods, [ps, po] = this.map.power, gold = b => b ? Math.min(1, Math.max(0, (b / 255 * ps + po) * 1.5 - .5)) : 0;
    for (let i = 0; i < C; i++) v[i] = Math.min(1, road[i] / 255 * .55 + Math.max(0, (flow[i] ? flow[i] / 255 * fs + fo : 0) - .12) * .75);
    // roads bend off the grid between towns; in a town they meet at its middle, where everything else puts it
    const node = this.node ||= new Float32Array(C * 3), best = this.best ||= new Int32Array(C * 2), near = this.near ||= new Int32Array(8), size = 1.5708 / grid.n;
    mark.fill(0);
    for (let r = 0; r < frame.sites.n; r++) mark[frame.sites.at(r, data.S.cell)] = 1;
    for (let i = 0; i < C; i++) {
      if (v[i] < least) continue;
      const o = i * 4, j = mark[i] ? 0 : size * .62;
      for (let d = i * 3; d < i * 3 + 3; d++) { const r = Math.sin((d + 1) * 12.9898) * 43758.5453; node[d] = xyz[d] + (r - Math.floor(r) - .5) * j; }
      near[0] = nbr[o]; near[1] = nbr[o + 1]; near[2] = nbr[o + 2]; near[3] = nbr[o + 3];
      near[4] = nbr[nbr[o] * 4 + 2]; near[5] = nbr[nbr[o] * 4 + 3]; near[6] = nbr[nbr[o + 1] * 4 + 2]; near[7] = nbr[nbr[o + 1] * 4 + 3];
      let b1 = -1, b2 = -1, s1 = 0, s2 = 0;
      for (let q = 0; q < 8; q++) {
        const m = near[q], s = v[m] * (q < 4 ? 1 : .93);
        if (m === i || v[m] < least) continue;
        if (s > s1) { s2 = s1; b2 = b1; s1 = s; b1 = m; } else if (s > s2 && m !== b1) { s2 = s; b2 = m; }
      }
      best[i * 2] = b1; best[i * 2 + 1] = b2;
    }
    // ease each stretch between towns towards the line of its neighbours, twice
    const soft = this.soft ||= new Float32Array(C * 3);
    for (let round = 0; round < 2; round++) {
      for (let i = 0; i < C; i++) if (v[i] >= least && !mark[i]) {
        const p = best[i * 2], q = best[i * 2 + 1];
        for (let d = 0; d < 3; d++) soft[i * 3 + d] = p < 0 || q < 0 ? node[i * 3 + d] : node[i * 3 + d] * .5 + (node[p * 3 + d] + node[q * 3 + d]) * .25;
      }
      for (let i = 0; i < C; i++) if (v[i] >= least && !mark[i]) for (let d = i * 3; d < i * 3 + 3; d++) node[d] = soft[d];
    }
    // the way a thread runs through cell c, turned to agree with the step from f to t
    const run = (c, f, t, e) => {
      let p = best[c * 2 + 1], q = best[c * 2], s = 0, l = 0, L = 0;
      if (p < 0) p = c;
      if (q < 0) q = c;
      for (let d = 0; d < 3; d++) { const x = node[q * 3 + d] - node[p * 3 + d], y = node[t * 3 + d] - node[f * 3 + d]; a[e + d] = x; s += x * y; l += x * x; L += y * y; }
      if (Math.abs(s) < .12 * Math.sqrt(l * L)) { for (let d = 0; d < 3; d++) a[e + d] = node[t * 3 + d] - node[f * 3 + d]; return; }
      const g = Math.sign(s) * Math.sqrt(L / l) * 1.15;
      for (let d = 0; d < 3; d++) a[e + d] *= g;
    };
    let k = 0;
    for (let i = 0; i < C && k < max - 2; i++) {
      if (v[i] < least) continue;
      for (let z = 0; z < 2; z++) {
        const m = best[i * 2 + z];
        if (m < 0 || (m < i && (best[m * 2] === i || best[m * 2 + 1] === i))) continue;         // the other end already drew it
        const e = k++ * STRIDE;
        for (let d = 0; d < 3; d++) { a[e + d] = node[i * 3 + d]; a[e + 3 + d] = node[m * 3 + d]; }
        a[e + 6] = v[i]; a[e + 7] = v[m]; a[e + 8] = gold(power[i]); a[e + 9] = gold(power[m]);
        run(i, i, m, e + 10); run(m, i, m, e + 13);
      }
    }
    this.roads.g.instanceCount = k; this.roads.buf.clearUpdateRanges(); this.roads.buf.addUpdateRange(0, Math.max(1, k) * STRIDE); this.roads.buf.needsUpdate = true;
    // towns
    const b = this.townBuf.array, T = frame.sites, S = data.S, n = Math.min(T.n, b.length / 10);
    for (let r = 0; r < n; r++) {
      const o = r * 10, c = T.at(r, S.cell), pop = T.at(r, S.pop), pw = T.at(r, S.power);
      b[o] = xyz[c * 3]; b[o + 1] = xyz[c * 3 + 1]; b[o + 2] = xyz[c * 3 + 2];
      const big = Math.min(1, Math.log10(1 + pop) / 3.6);
      b[o + 6] = Math.max(.16 + .62 * big * big, (7.5 + 5 * big * big) / grid.cell_km);      // even the first camp must show from space
      b[o + 7] = .3 + .7 * big; b[o + 8] = pw > 0 ? Math.min(1, Math.max(0, Math.log(pw / .01) / Math.log(5e5) * 1.5 - .5)) : 0; b[o + 9] = c % 63;
    }
    this.towns.instanceCount = n; this.townBuf.clearUpdateRanges(); this.townBuf.addUpdateRange(0, Math.max(1, n) * 10); this.townBuf.needsUpdate = true;
  }

  /** Work towards having dye for frames a and b. Draws at most `faces` faces. */
  step(a, b, faces) {
    this.tick++;
    for (let turn = 0; turn < 2 && faces > 0; turn++) {
      const f = turn ? b : a;
      if (!f) continue;
      let s = null;
      for (const x of this.sets) if (x.next === f) s = x;
      if (s) s.used = this.tick;
      if (s && s.frame === f) continue;
      let src = null;
      for (const x of this.ctx.tex.sets) if (x.frame === f) src = x;
      if (!src) continue;                                       // its fields are still being uploaded
      if (!s) {
        for (const x of this.sets) if (x.next !== a && x.next !== b && x !== this.showA && x !== this.showB && (!s || x.used < s.used)) s = x;
        if (!s) for (const x of this.sets) if (x.next !== a && x.next !== b && (!s || x.used < s.used)) s = x;
        if (!s) continue;
        s.next = f; s.frame = null; s.face = 0; s.used = this.tick;
      }
      if (this.work !== f) { this.threads(f); this.work = f; }
      const u = this.u;
      u.uFieldA.value = u.uFieldB.value = src.tex; u.uMix.value = 0;
      while (s.face < 6 && faces-- > 0) {
        u.uFace.value = s.face;
        this.b.draw(this.scratch, 0, null, this.netScene, true);
        this.b.draw(this.scratchDye, 0, this.mDye);
        this.b.draw(s.dye, s.face, this.mDye);
        this.b.draw(s.net, s.face, this.mNet);
        s.face++;
      }
      if (s.face >= 6) s.frame = f;
    }
  }
  dispose() {
    for (const s of this.sets) { s.dye.dispose(); s.net.dispose(); }
    for (const t of [this.scratch, this.scratchDye, this.mDye, this.mNet, this.roads.g, this.towns]) t.dispose();
    for (const m of this.netScene.children) m.material.dispose();
  }
}

// ---- clouds -------------------------------------------------------------------------------------------------------

const CLOUD_FRAG = `${GRID_GLSL.replace(/^/, 'uniform float uN;')}${NOISE_GLSL}${TEXEL}
void main() {
  vec3 d = faceDir(uFace, texelAB());
  vec3 p = d * vec3(2.6, 2.6, 4.4);
  vec3 w = noise(p * .8 + 2.).xyz + .5 * noise(p * 1.9 + 5.).xyz;
  // curl the wisps round a few slow eddies
  vec3 c = cross(d, w); p += c * 1.15;
  vec3 w2 = noise(p * 2.7).xyz; p += cross(d, w2) * .34;
  float v = 0., a = .55, f = 1.;
  for (int i = 0; i < 7; i++) { vec4 n = noise(p * f + float(i) * 3.7); v += n.w * a; p += cross(d, n.xyz) * .10 / f; a *= .53; f *= 2.07; }
  float comb = noise(vec3(p.xy * 7., p.z * 26.) + w * 2.).w * .5 + noise(vec3(p.xy * 15., p.z * 60.)).w * .5;    // carded wool
  gl_FragColor = vec4(clamp(.5 + v * .62 + comb * .055, 0., 1.), .5 + .5 * comb, clamp(.5 + noise(d * 3. + 8.).w, 0., 1.), 1.);
}`;

export function bakeClouds(baker, noise, res, n) {
  // read with faceUV(), whose border is 1/(n+2) of the texture: match it
  const t = baker.array(res, 6, false), u = { uNoise: noise, uN: { value: n }, uFace: { value: 0 }, uRes: { value: res } };
  const m = baker.material(u, CLOUD_FRAG.replace(/vec2 texelAB\(\) \{.*\}/, 'vec2 texelAB() { return (vUV * (uN + 2.) - 1.) / uN * 2. - 1.; }'));
  for (let f = 0; f < 6; f++) { u.uFace.value = f; baker.draw(t, f, m); }
  m.dispose();
  return t;
}
