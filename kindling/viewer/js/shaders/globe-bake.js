// Textures drawn once by the GPU and then only read, so the globe itself stays cheap:
//   Dye      once per recorded frame: where the colour of the peoples and the power of their towns soaked into the cloth.
//   Clouds   once: wisps.
// Every face carries a border of PAD texels that repeats what lies past its edge. Each texel is computed from its
// direction alone, so both sides of a cube edge agree and no seam can appear.
import * as THREE from 'three';
import { GRID_GLSL } from '../grid.js';
import { FIELD_GLSL } from '../textures.js';
import { NOISE_GLSL, DYE_GLSL, REMAP_GLSL, remap } from './globe-common.js';
import { seats } from '../land/seats.js';

export const PAD = 6;
/** kW: what the green of the net stands for, on a logarithm, in the middle of a town. */
const POWER = { lo: .01, hi: 1e5 };
const QUAD = /* glsl */`out vec2 vUV; void main() { vUV = uv; gl_Position = vec4(position.xy, 0., 1.); }`;
/** Baked-texture coordinate from face coordinates ab in [-1,1], and the reverse for the texel being drawn. */
export const BAKED_GLSL = /* glsl */`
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
    return new THREE.ShaderMaterial({ uniforms, vertexShader: QUAD, fragmentShader, depthTest: false, depthWrite: false, blending: THREE.NoBlending });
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

/** Two unit tangents of a face at d; the baked slope is stored along them. */
export const TANGENT_GLSL = /* glsl */`
void faceTangents(float f, vec3 d, out vec3 t1, out vec3 t2) {
  vec3 u = f < .5 ? vec3(0.,1.,0.) : f < 1.5 ? vec3(0.,-1.,0.) : f < 2.5 ? vec3(-1.,0.,0.) : f < 3.5 ? vec3(1.,0.,0.) : vec3(0.,1.,0.);
  t1 = normalize(u - d * dot(u, d)); t2 = cross(d, t1);
}`;

// ---- dye ----------------------------------------------------------------------------------------------------------

// The colour itself: a stain where people live, deep at their towns.
const DYE_FRAG = `${FIELD_GLSL}${REMAP_GLSL}${NOISE_GLSL}${DYE_GLSL}${TEXEL}
uniform sampler2D uNet;
void main() {
  vec3 d = faceDir(uFace, texelAB()); float cell = 1.5708 / uN, f = 1. / cell;
  vec3 w = noise(d * f * .8 + 5.).xyz * .5 + noise(d * f * 2.3).xyz * .25 + noise(d * f * 5.9 + 3.).xyz * .13;
  vec3 q = normalize(d + w * cell * .40);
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
  float dens = stain * stain * .75 + stain * .34 + net.b * 3.4;                         // deepest where the houses are, not where the middle of the map's cell is
  vec2 hv = hue.xy - .50196; float strength = smoothstep(.0, .025, length(hv));
  vec3 dye = mix(vec3(.45, .36, .29), folkDye(folkHue(hue)), strength);
  gl_FragColor = vec4(dye, 1. - exp(-dens * .8));
}`;

const NET_FRAG = `${TEXEL}
uniform sampler2D uNet, uDye;
float H(vec2 o) { vec4 n = textureLod(uNet, vUV + o / uRes, 0.); return textureLod(uDye, vUV + o / uRes, 0.).a * .8 + n.b * .25; }
void main() {
  vec4 n = textureLod(uNet, vUV, 0.);
  vec2 g = vec2(H(vec2(1., 0.)) - H(vec2(-1., 0.)), H(vec2(0., 1.)) - H(vec2(0., -1.)));
  gl_FragColor = vec4(n.b, n.g, g * .5 / (.25 + length(g)) + .5);
}`;

const BLOB_VERT = `${GRID_GLSL.replace(/^/, 'uniform float uN;')}
in vec3 aFrom; in vec4 aVal; uniform float uFace, uRes; out vec3 vW; out vec2 vAcross;       // aVal: radius in cells, ink, power, a number of its own
void main() {
  float cell = 1.5708 / uN; vec3 C = faceDir(uFace, vec2(0.)), t = faceDir(uFace, vec2(.2, 0.)), U = normalize(t - C * dot(t, C)), V = cross(C, U);
  float r = max(aVal.x * cell, 2.2 * 1.5708 / uRes);
  vec3 p = normalize(aFrom + (U * position.x + V * position.y) * r);
  float c = dot(p, C); vec2 ab = atan(vec2(dot(p, U), dot(p, V)) / max(c, .05)) * 1.2732395447;
  gl_Position = dot(aFrom, C) < .4 ? vec4(9., 9., 9., 1.) : vec4(ab * (uRes - ${2 * PAD}.) / uRes, 0., 1.);
  vW = aVal.yzw; vAcross = position.xy;
}`;

export class DyeBake {
  constructor(baker, ctx, noise, res, sets = 3) {
    this.b = baker; this.ctx = ctx; this.res = res;
    this.sets = Array.from({ length: sets }, () => ({ dye: baker.array(res, 6, false), net: baker.array(res, 6, false), frame: null, next: null, face: 6, used: 0, stale: false }));
    this.scratch = baker.flat(res); this.scratchDye = baker.flat(res);
    const t = ctx.tex.uniforms;
    const c = ctx.app.cloth.uniforms;
    this.map = Object.fromEntries(['people', 'power', 'flowgoods'].map(n => [n, remap(ctx.data, n)]));
    const u = this.u = { uMapS: c.uMapS, uMapO: c.uMapO, uFieldA: { value: null }, uFieldB: { value: null }, uLand: t.uLand, uMix: { value: 0 }, uN: t.uN, uNoise: noise,
      uFace: { value: 0 }, uRes: { value: res }, uNet: { value: this.scratch.texture }, uDye: { value: this.scratchDye.texture } };
    this.mDye = baker.material(u, DYE_FRAG);
    this.mNet = baker.material(u, NET_FRAG);
    const line = (geo, vert, frag) => {
      const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({
        uniforms: u, vertexShader: vert, fragmentShader: frag, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
        transparent: true, blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor
      }));
      m.frustumCulled = false; return m;
    };
    this.netScene = new THREE.Scene();
    const geo = new THREE.InstancedBufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); geo.setIndex([0, 1, 2, 0, 2, 3]);
    const buf = this.townBuf = new THREE.InstancedInterleavedBuffer(new Float32Array(Math.min(16384, 4096) * 10), 10).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aFrom', new THREE.InterleavedBufferAttribute(buf, 3, 0)); geo.setAttribute('aVal', new THREE.InterleavedBufferAttribute(buf, 4, 6));
    geo.instanceCount = 0; this.towns = geo;
    this.netScene.add(line(geo, BLOB_VERT, `in vec3 vW; in vec2 vAcross; void main() {
      float a = atan(vAcross.y, vAcross.x), r = length(vAcross) * (1.04 + .09 * sin(a * 2. + vW.z) + .06 * sin(a * 3. - vW.z * 3.) + .03 * sin(a * 7. + vW.z * 5.));
      float s = clamp(1. - r, 0., 1.); s = s * s * (3. - 2. * s);
      gl_FragColor = vec4(0., s * vW.y, s * vW.x, 0.); }`));
    this.lut = null; this.tick = 0; this.work = null;
  }

  has(frame) { for (const s of this.sets) if (s.frame === frame) return s; return null; }

  /** The towns of a frame, where the land has them. */
  threads(frame) {
    const { grid, data } = this.ctx, { xyz } = grid, land = this.ctx.land?.now, places = this.places ||= seats(data.sites), uid = data.S.uid;
    const b = this.townBuf.array, T = frame.sites, S = data.S, n = Math.min(T.n, b.length / 10);
    for (let r = 0; r < n; r++) {
      const o = r * 10, c = T.at(r, S.cell), pop = T.at(r, S.pop), pw = T.at(r, S.power);
      const s = land?.seat(places.get(Math.round(T.at(r, uid)))), d = s ? s.dir : xyz, e = s ? 0 : c * 3; b[o] = d[e]; b[o + 1] = d[e + 1]; b[o + 2] = d[e + 2];
      const big = Math.min(1, Math.log10(1 + pop) / 3.6);
      b[o + 6] = Math.max(.16 + .62 * big * big, (7.5 + 5 * big * big) / grid.cell_km);      // even the first camp must show from space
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
    for (const t of [this.scratch, this.scratchDye, this.mDye, this.mNet, this.towns]) t.dispose();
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

const COVER_FRAG = `${FIELD_GLSL}${REMAP_GLSL}${TEXEL}
void main() {
  vec3 d = faceDir(uFace, texelAB()), o = normalize(cross(d, abs(d.z) < .8 ? vec3(0., 0., 1.) : vec3(1., 0., 0.))), v = cross(d, o); vec4 sum = vec4(0.); float all = 0.;
  for (int i = 0; i < 40; i++) {                                 // a sunflower of samples, dense in the middle
    float k = (float(i) + .5) / 40., a = float(i) * 2.39996, r = sqrt(k) * .19, w = exp(-k * 2.2); vec3 u = faceUV(normalize(d + (o * cos(a) + v * sin(a)) * r));
    float moist = fieldUV(0, u).a, sea = smoothstep(300., -300., landUV(u).r); sum += w * vec4(mix(moist * .66, .43, sea), tuned2(fieldUV(2, u)).g, fieldUV(1, u).a, moist); all += w;
  }
  gl_FragColor = sum / all;
}`;
/** What the clouds go by: the country below, blurred: a face a picture while time runs, nothing while it stands. */
export class CoverBake {
  constructor(baker, tex, maps) {
    const n = tex.uniforms.uN.value; this.b = baker; this.tex = tex; this.res = n + 2; this.t = baker.array(this.res, 6, false); this.face = 0; this.left = 6; this.key = '';
    this.u = { ...tex.uniforms, uMapS: maps.uMapS, uMapO: maps.uMapO, uFace: { value: 0 }, uRes: { value: this.res } }; this.m = baker.material(this.u, COVER_FRAG.replace(/vec2 texelAB\(\) \{.*\}/, 'vec2 texelAB() { return (vUV * (uN + 2.) - 1.) / uN * 2. - 1.; }'));
  }
  get texture() { return this.t.texture; }
  /** all: do not wait, the picture is for a test. */
  update(all) {
    const x = this.tex; if (!x.ready) return; const key = `${x.show[0].frame?.i} ${x.show[1].frame?.i} ${x.mix.toFixed(2)} ${x.landVersion}`; if (key !== this.key) { this.left = this.key ? 6 : 12; if (!this.key) all = true; this.key = key; }
    for (let n = all ? 6 : 1; n > 0 && this.left > 0; n--) { this.left--; this.face = (this.face + 1) % 6; this.u.uFace.value = this.face; this.b.draw(this.t, this.face, this.m); }
  }
  dispose() { this.t.dispose(); this.m.dispose(); }
}
