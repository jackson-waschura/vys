// Light, materials and motion on the GPU for everything seen up close: machines, crews, the yard they stand in.
//
// All of it lives in a "yard": a frame in metres with y up. In the viewer the yard hangs off an anchor on the planet
// and is scaled by one metre in world units, so vertices stay small numbers; in the workbench it is simply the scene.
// Moving parts are placed by matrices read from a small float texture (one row per machine or person), which lets a
// whole machine, however many wheels it has, be one draw call.
import * as THREE from 'three';
import { N_LOOKS } from './looks.js';
import { tagFloats } from './kit.js';
import { FADE_GLSL, soften } from '../shaders/fade.js';

/** Rows of rigid motions. Row layout: texel 0 = state (4 floats), then 3 texels per body. */
export class Bones {
  constructor(bodies, rows) {
    this.w = 1 + bodies * 3; this.rows = rows; this.stride = this.w * 4;
    this.data = new Float32Array(this.stride * rows);
    const t = this.tex = new THREE.DataTexture(this.data, this.w, rows, THREE.RGBAFormat, THREE.FloatType);
    t.minFilter = t.magFilter = THREE.NearestFilter; t.generateMipmaps = false; t.needsUpdate = true;
  }
  /** Offset of the first body matrix in row r. */
  at(r) { return r * this.stride + 4; }
  state(r, a, b, c, d) { const o = r * this.stride, s = this.data; s[o] = a; s[o + 1] = b; s[o + 2] = c; s[o + 3] = d; }
  send() { this.tex.needsUpdate = true; }
}

const SKIN_VERT = /* glsl */`
precision highp float; precision highp sampler2D;
uniform sampler2D uBones;
in vec4 aNrm, aTag; in vec3 aPat;
in vec4 iPlace;                 // x y z in the yard, heading
in vec4 iMisc;                  // row, scale, how much of it is there (0..1, dissolving point by point), bits (people)
vec4 gState;
void skin(out vec3 P, out vec3 N) {
  int row = int(iMisc.x + .5), b = 1 + int(aTag.y + .5) * 3;
  gState = texelFetch(uBones, ivec2(0, row), 0);
  vec4 m0 = texelFetch(uBones, ivec2(b, row), 0), m1 = texelFetch(uBones, ivec2(b + 1, row), 0), m2 = texelFetch(uBones, ivec2(b + 2, row), 0);
  vec4 p = vec4(position, 1.);
  vec3 q = vec3(dot(m0, p), dot(m1, p), dot(m2, p)) * iMisc.y;
  vec3 n = vec3(dot(m0.xyz, aNrm.xyz), dot(m1.xyz, aNrm.xyz), dot(m2.xyz, aNrm.xyz));
  float c = cos(iPlace.w), s = sin(iPlace.w);
  P = vec3(c * q.x + s * q.z, q.y, c * q.z - s * q.x) + iPlace.xyz;
  N = vec3(c * n.x + s * n.z, n.y, c * n.z - s * n.x);
#ifdef PEOPLE
  int bit = int(aTag.w + .5); if (bit > 0 && ((int(iMisc.w + .5) >> bit) & 1) == 0) P = vec3(0., -1e3, 0.);
#endif
}`;

/** Machines, docks and people are drawn before the ground (0), which they hide a good deal of. */
export const FIRST = -3;

/** Lighting shared by the machine, people and ground shaders. Works in yard space. */
export const LIGHT = /* glsl */`
precision highp float; precision highp sampler2DShadow;
uniform vec3 uSun, uSunCol, uSky, uHaze, uGround, uEye;
uniform vec4 uFire[LAMPS]; uniform vec3 uFireCol; uniform int uLamps;
uniform highp sampler2DShadow uShadow; uniform mat4 uShadowMat; uniform float uShadowOn, uTime;
float hash1(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float noise(vec3 p) {
  vec3 i = floor(p), f = p - i; f = f * f * (3. - 2. * f);
  return mix(mix(mix(hash1(i), hash1(i + vec3(1,0,0)), f.x), mix(hash1(i + vec3(0,1,0)), hash1(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash1(i + vec3(0,0,1)), hash1(i + vec3(1,0,1)), f.x), mix(hash1(i + vec3(0,1,1)), hash1(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float sunlight(vec3 P, vec3 N) {
  float nl = dot(N, uSun);
  if (uShadowOn < .5) return 1.;
  vec4 s = uShadowMat * vec4(P + N * .03, 1.);
  vec3 q = s.xyz * .5 + .5;
  if (any(lessThan(q.xy, vec2(.005))) || any(greaterThan(q.xy, vec2(.995))) || q.z > 1.) return 1.;
  q.z -= .0006 + .0016 * (1. - clamp(nl, 0., 1.));
  float e = 1.1 / float(textureSize(uShadow, 0).x), v = 0.;
  v += texture(uShadow, q + vec3(-e, -.4 * e, 0.)); v += texture(uShadow, q + vec3(.4 * e, -e, 0.));
  v += texture(uShadow, q + vec3(e, .4 * e, 0.)); v += texture(uShadow, q + vec3(-.4 * e, e, 0.));
  return v * .25;
}
vec3 sky(vec3 r) {                          // what a polished surface sees
  float h = r.y;
  vec3 c = mix(uHaze, uSky, smoothstep(0., .55, h));
  c = mix(uGround * .8, c, smoothstep(-.12, .06, h));
  float s = max(0., dot(r, uSun));
  return c + uSunCol * (pow(s, 40.) * .6 + pow(s, 6.) * .10);
}
vec3 diffuseLight(vec3 P, vec3 N, float ao, float sh, float wrap) {
  float nl = clamp((dot(N, uSun) + wrap) / (1. + wrap), 0., 1.);
  vec3 L = uSunCol * nl * sh * mix(.55, 1., ao);
  L += mix(uGround, uSky, .5 + .5 * N.y) * ao;
  for (int i = 0; i < LAMPS; i++) {
    if (i >= uLamps) break; vec3 d = uFire[i].xyz - P; float r2 = dot(d, d);
    float f = 1. / (.35 + r2) * smoothstep(90., 0., r2);
    L += uFireCol * uFire[i].w * f * clamp((dot(N, d * inversesqrt(r2 + .01)) + .35) / 1.35, 0., 1.) * mix(.5, 1., ao);
  }
  return L;
}
${FADE_GLSL}
vec3 finish(vec3 c) { c = max(c, 0.); vec3 x = max(c - .72, 0.); c = min(c, .72) + .28 * (1. - exp(-x / .28)); return c; }
`;

const VERT = `${SKIN_VERT}
uniform sampler2D uLooks;
#ifdef PEOPLE
in vec3 iCloth, iSkin, iHair;
#endif
out vec3 vP, vN, vPat, vN0; out vec4 vCol, vCol2, vState; out vec3 vTag; flat out float vThere;
void main() {
  vec3 P, N; skin(P, N);
  vP = P; vN = N; vPat = aPat; vN0 = aNrm.xyz;
  int m = int(aTag.x + .5);
  vCol = texelFetch(uLooks, ivec2(m, 0), 0); vCol2 = texelFetch(uLooks, ivec2(m, 1), 0);
#ifdef PEOPLE
  if (m == 58) { vCol.rgb = vec3(.86, .66, .30); vCol2.rgb = vec3(.62, .44, .16); }
  if (m == 63) { vCol.rgb = iCloth; vCol2.rgb = iCloth * .6; } else if (m == 62) { vCol.rgb = iSkin; vCol2.rgb = iSkin * vec3(.8, .6, .55); } else if (m == 60) { vCol.rgb = iHair; vCol2.rgb = iHair * .7; }
#endif
  vCol.rgb *= vCol.rgb * (.305306011 * vCol.rgb + .682171111) + .012522878; vCol2.rgb *= vCol2.rgb * (.305306011 * vCol2.rgb + .682171111) + .012522878;
  vThere = iMisc.z; vState = gState; vTag = vec3(aTag.z, aNrm.w, aTag.w);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(P, 1.);
}`;

const FRAG = `${LIGHT}
in vec3 vP, vN, vPat, vN0; in vec4 vCol, vCol2, vState; in vec3 vTag;
flat in float vThere; uniform vec3 uDye; uniform float uSnow, uGlow, uWhite, uFlow; uniform int uOnly[5];
out vec4 outColor;
void main() {
  float there = thinned(vThere); if (uWhite > .5) { outColor = vec4(vec3(1.), there); return; }
  vec3 N = normalize(vN), V = normalize(uEye - vP), p = vPat, c = vCol.rgb, c2 = vCol2.rgb;
  float heat = vTag.x, ao = vTag.y, rough = vCol2.a, metal = 0., spec = .04, sh = 1., wrap = .15, alphaIce = 0.;
  int kind = int(vCol.a * 255. + .5);
  float fine = clamp(1.6 - length(fwidth(p)) * 26., 0., 1.);           // detail fades before it can shimmer
  vec3 glow = vec3(0.), bump = vec3(0.);
  if (kind == 0) {                                                     // wood
    float a = noise(p * vec3(7., .9, 7.)), r = length(p.xz * vec2(1., .8) + .35) * 46. + a * 6.;
    float ring = smoothstep(.2, .9, .5 + .5 * sin(r)), fib = noise(p * vec3(85., 3.2, 85.));
    c = mix(c, c2, (.42 * ring + .30 * (fib - .3)) * mix(.45, 1., fine));
    c *= .86 + .28 * noise(p * vec3(.0, .5, .0) + floor(p.xzx * 3.) * 7. + 3.);
    c = mix(c, vec3(dot(c, vec3(.33))) * vec3(1.02, 1., .95), .16 + .18 * smoothstep(.2, 1., N.y));    // weather silvers the top
    bump = vec3(fib - .5, 0., ring - .5) * .10 * fine; rough = .62 + .2 * fib;
  } else if (kind == 1) {                                              // metal
    metal = 1.; float a = noise(p * 5.), b = noise(p * vec3(30., 30., 30.));
    float worn = smoothstep(.42, .75, a * .7 + b * .3 + (1. - ao) * .55);
    c = mix(c, c2, worn * .7); rough = mix(rough, .72, worn); spec = mix(1., .25, worn); metal = mix(1., .45, worn);
    bump = (vec3(noise(p * 13.), noise(p * 13. + 7.), noise(p * 13. + 19.)) - .5) * .22;
  } else if (kind == 2) {                                              // stone
    float a = noise(p * 4.), b = noise(p * 19.), d = noise(p * 70.);
    c = mix(c, c2, .5 * a * a + .22 * (b - .5)); c *= .9 + .24 * mix(.5, d, fine);
    c = mix(c, c * 1.35, smoothstep(.76, .9, d) * fine);
    bump = (vec3(b, noise(p * 19. + 5.), noise(p * 19. + 11.)) - .5) * .5;
  } else if (kind == 3) {                                              // sun-dried clay
    float a = noise(p * 1.7), b = noise(p * 6.), d = noise(p * vec3(95., 22., 95.));
    c = mix(c, c2, .22 * a + .10 * b); c *= .92 + .16 * noise(p * 40.) * fine; c = mix(c, vec3(.55, .42, .22), smoothstep(.83, .9, d) * .35 * fine);
    bump = (vec3(b, noise(p * 6. + 3.), noise(p * 6. + 9.)) - .5) * .9;
    float band = abs(fract(p.y * 2.9 + .12 * a) - .5); ao *= 1. - .22 * smoothstep(.40, .5, band);     // built up in lifts, one a day
  } else if (kind == 13) {                                             // brick
    vec2 u = abs(vN0.y) > .7 ? p.xz : vec2(p.x + p.z, p.y); u /= vec2(.27, .10);
    u.x += .5 * mod(floor(u.y), 2.); vec2 q = floor(u), f = fract(u);
    float t = hash1(vec3(q, 3.)), e = min(min(f.x, 1. - f.x) * 2.7, min(f.y, 1. - f.y)), mort = 1. - smoothstep(.05, .13, e + .05 * noise(p * 40.));
    vec3 b = c * (.72 + .55 * t); b = mix(b, b * vec3(.62, .55, .55), step(.86, t)); b *= .85 + .3 * noise(p * 26.);
    c = mix(b, c2 * .8, mort); bump = (vec3(noise(p * 24.), noise(p * 24. + 5.), noise(p * 24. + 9.)) - .5) * .35; ao *= 1. - .35 * mort;
  } else if (kind == 4) { rough = .07; spec = .5; c = mix(c, c2, .2 * noise(p * 3.)); }
  else if (kind == 5) {                                                // cloth
    float w = (.5 + .5 * sin(p.x * 620.)) * (.5 + .5 * sin(p.y * 620.)); c *= .9 + .2 * mix(.4, w, fine) - .12 * (noise(p * 6.) - .5);
#ifndef PEOPLE
    c = mix(c, uDye, .86 * step(.5, heat) * smoothstep(.02, .0, abs(fract(p.y * 1.1 + .23) - .5) - .115)); heat = 0.;   // the owners' colour, woven in
#else
    c = mix(c, c2, .25 * noise(p * 9.));
#endif
    wrap = .45;
    vec3 T = -uSun; float th = clamp(dot(N, T), 0., 1.); glow += c * uSunCol * th * .22;
  } else if (kind == 6) { c = mix(c, c2, .5 * noise(p * 9.) + .2 * noise(p * 45.) * fine); rough = .55; bump = (vec3(noise(p * 30.), noise(p * 30. + 4.), noise(p * 30. + 8.)) - .5) * .25; }
  else if (kind == 7) { float t = .5 + .5 * sin(p.y * 190. + p.x * 300.); c = mix(c2, c, mix(.6, t, fine)); ao *= mix(.85, .6 + .4 * t, fine); }
  else if (kind == 8) { float b = noise(p * 14.); c = mix(c, c2, b); rough = .35 + .3 * b; spec = .08; }
  else if (kind == 9) { float b = noise(p * 90.); c = mix(c, c2, .5 * mix(.5, b, fine) + .3 * noise(p * 6.)); bump = (vec3(b, noise(p * 90. + 5.), noise(p * 90. + 9.)) - .5) * .4 * fine; }
  else if (kind == 14) { float b = noise(p * vec3(34., 4., 34.)); c = mix(c2 * .55, c, smoothstep(.25, .6, b)); bump = vec3(b - .5, 0., b - .5) * .8; }
  else if (kind == 15) { wrap = .4; c = mix(c, c * vec3(1.1, .85, .8), .3 * noise(p * 14.)); }
  else if (kind == 12) {                                               // embers and hot charge
    float b = noise(p * 13. + vec3(0., uTime * .25, 0.)), fl = heat * vState.z * smoothstep(.18, .8, b * .75 + .45 * noise(p * 3. + uTime * .6));
    c = mix(c, vec3(.05), .4); glow += (vec3(1.9, .34, .045) * fl + vec3(1.2, .85, .30) * smoothstep(.55, 1., fl) * 1.3); heat = 0.;
  } else if (kind == 10) {                                             // water, or ice
    float sp = heat * 6., frost = vState.w, t = uFlow * sp * (1. - frost); vec2 q = vec2(p.x, p.y - t);
    if (sp < .4) q = p.xz + vec2(sin(uTime * .4) * .05, uTime * .12);
    float a = noise(vec3(q.x * 5., q.y * 2.2, uTime * .35)), b = noise(vec3(q.x * 15., q.y * 5., uTime * .8 + 4.));
    float near = clamp(1.4 - length(fwidth(q)) * 7., 0., 1.), quick = smoothstep(.3, 1.6, sp), fall = smoothstep(1.7, 3.2, sp);
    float foam = smoothstep(.70, .98, a * .6 + b * .45 + .06 * sp - .08) * quick * .8;
    foam = max(foam, fall * smoothstep(.45, .9, noise(vec3(q.x * 13., q.y * 1.1, 3.))) * .8); foam = mix(.05 * quick + .2 * fall, foam, near);   // from afar its streaks run together
    c *= mix(vec3(1.), vec3(.30, .52, .60), smoothstep(.48, .7, sp));                                  // running, it is the river's own water: as dark as that
    c = mix(c * .8, c * 1.5, mix(.5, b, near) * .5); c = mix(c, c2, foam * .85);
    float calm = smoothstep(.4, .48, sp) * smoothstep(.7, .52, sp); c = mix(c, c * vec3(.70, 1.05, 1.05), calm);          // the river itself, as it comes into a dock: as pale as the globe draws it along its banks, or the cutting ends in a ruled line
    N = normalize(N + vec3(a - .5, 0., b - .5) * .35); rough = .06; spec = mix(.5, .05, foam) * (1. - .6 * max(calm, smoothstep(.48, .7, sp))); wrap = .6;
    vec3 ice = mix(vec3(.62, .73, .78), vec3(.86, .92, .94), noise(p * 5.)); ice *= .82 + .18 * smoothstep(.0, .05, abs(noise(p * 3.) - .5));
    c = mix(c, ice, frost); alphaIce = frost; heat = 0.; ao = 1.;
  }
  if (kind != 10) {
    N = normalize(N + bump * mix(.35, 1., fine));
    float snow = uSnow * smoothstep(.35, .8, N.y + (noise(vP * 6.) - .5) * .5) * step(heat, .05) * smoothstep(.35, .7, ao + .2);
#ifdef PEOPLE
    snow *= .25;
#endif
    c = mix(c, vec3(.80, .84, .88), snow); metal *= 1. - snow; rough = mix(rough, .9, snow);
  }
  sh = sunlight(vP, normalize(vN));
  float a2 = ao * ao * (3. - 2. * ao) * .35 + ao * .65;
  vec3 L = diffuseLight(vP, N, a2, sh, wrap), col = c * L * (1. - metal * .85);
  vec3 H = normalize(V + uSun); float nh = max(0., dot(N, H)), al = max(.03, rough * rough), dd = nh * nh * (al * al - 1.) + 1.;
  float D = al * al / (3.1416 * dd * dd), nv = max(.02, dot(N, V)), nl = max(0., dot(N, uSun)), F = pow(1. - nv, 5.);
  vec3 f0 = mix(vec3(spec * .5), c * 1.25, metal);
  col += (f0 + (1. - f0) * F * (1. - rough) * .6) * min(D, 24.) * nl * sh * uSunCol * .32;
  vec3 R = reflect(-V, N), env = mix(sky(R), mix(uGround, uSky, .5 + .5 * R.y), rough);
  col += env * (f0 + (1. - f0) * F * (1. - rough)) * a2 * mix(.45, 1., metal + float(kind == 10));
  for (int i = 0; i < LAMPS; i++) if (i < uLamps && uFire[i].w > .01) { vec3 d = uFire[i].xyz - vP; float r2 = dot(d, d); vec3 h2 = normalize(V + d * inversesqrt(r2)); col += uFireCol * uFire[i].w * (f0 + .02) * pow(max(0., dot(N, h2)), mix(90., 8., rough)) * (1.2 - rough) / (.4 + r2) * 1.6; }
  float hh = heat * vState.z * uGlow;
  glow += (vec3(1.5, .23, .03) * hh * hh + vec3(1., .55, .12) * pow(hh, 5.)) * (.85 + .15 * sin(uTime * 9. + vP.x * 7. + vP.z * 5.)) * (.55 + .45 * noise(vP * 8. + vec3(0., -uTime * .8, 0.)));
  col += glow;
#ifdef PEOPLE
  if (vTag.z > 98.5) discard;
#else
  if (uOnly[0] != 0) { int q = int(vTag.z * 255. + .5); float on = q > 0 && ((uOnly[1 + (q - 1) / 30] >> ((q - 1) % 30)) & 1) == 1 ? 1. : 0.; vec3 g = vec3(dot(col, vec3(.3, .5, .2))); col = on > .5 ? mix(col * 1.15, vec3(dot(col, vec3(.4, .5, .3))) * vec3(2.3, .62, .30) + vec3(.10, .012, .0), .55) : mix(g, vec3(.62, .57, .48), .35) * .62; }
#endif
  outColor = vec4(finish(col), there);
  #include <colorspace_fragment>
}`.replace('#include <colorspace_fragment>', 'outColor = linearToOutputTexel(outColor);');

const DEPTH_VERT = `${SKIN_VERT}
uniform mat4 uShadowMat;
void main() { vec3 P, N; skin(P, N); if (iMisc.z < .5) P.y = -1e4; gl_Position = uShadowMat * vec4(P, 1.); }`;
const DEPTH_FRAG = 'precision mediump float; out vec4 o; void main() { o = vec4(1.); }';

/** The yard: shared uniforms, shadow map and materials. */
export class Yard {
  constructor(renderer, looks, { shadow = 1024, lamps = 4, machineRows = 24, maxBodies = 72 } = {}) {
    this.renderer = renderer; this.lamps = lamps;
    const lt = this.looksTex = new THREE.DataTexture(looks.data, N_LOOKS, 2, THREE.RGBAFormat, THREE.UnsignedByteType);
    lt.minFilter = lt.magFilter = THREE.NearestFilter; lt.needsUpdate = true;
    this.bones = new Bones(maxBodies, machineRows);
    this.sharp(shadow);
    this.u = {
      uSun: { value: new THREE.Vector3(.5, .7, .4) }, uSunCol: { value: new THREE.Color(2.2, 2.0, 1.7) }, uSky: { value: new THREE.Color(.45, .55, .7) }, uHaze: { value: new THREE.Color(.8, .8, .75) },
      uGround: { value: new THREE.Color(.3, .25, .18) }, uEye: { value: new THREE.Vector3(0, 2, 8) }, uFire: { value: Array.from({ length: lamps }, () => new THREE.Vector4(0, -99, 0, 0)) },
      uFireCol: { value: new THREE.Color(2.9, 1.22, .36) }, uShadow: { value: this.target?.depthTexture || null }, uShadowMat: { value: new THREE.Matrix4() }, uShadowOn: { value: shadow ? 1 : 0 }, uLamps: { value: 0 }, uTime: { value: 0 },
      uLooks: { value: lt }, uDye: { value: new THREE.Color(.5, .2, .12) }, uSnow: { value: 0 }, uOnly: { value: new Int32Array(5) }, uGlow: { value: 1 }, uWhite: { value: 0 }, uFlow: { value: 0 }
    };
    this.shadowScene = new THREE.Scene(); this.shadowScene.matrixWorldAutoUpdate = false;
    this.shadowCam = new THREE.Camera();
    this.machineMat = this.material(this.bones); this.machineDepth = this.depthMaterial(this.bones);
    this._m = new THREE.Matrix4(); this._v = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  }
  /** How fine the shadows are, in points along an edge of their map (0: none). May be changed at any time. */
  sharp(size) {
    if (size === this.size) return; this.size = size; this.target?.depthTexture.dispose(); this.target?.dispose(); this.target = null;
    if (size) {
      const dt = new THREE.DepthTexture(size, size, THREE.UnsignedIntType);
      dt.compareFunction = THREE.LessEqualCompare; dt.minFilter = dt.magFilter = THREE.LinearFilter;
      this.target = new THREE.WebGLRenderTarget(size, size, { depthTexture: dt, stencilBuffer: false, generateMipmaps: false });
      this.renderer.initRenderTarget(this.target);                             // it is sampled before the first shadow is drawn
    }
    if (this.u) this.u.uShadow.value = this.target?.depthTexture || null;
  }
  defines(extra) { return { LAMPS: this.lamps, ...extra }; }
  material(bones, defines = {}) {
    return soften(this.renderer, new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, defines: this.defines(defines), uniforms: { ...this.u, uBones: { value: bones.tex } }, vertexShader: VERT, fragmentShader: FRAG }));
  }
  depthMaterial(bones, defines = {}) {
    return new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, defines: this.defines(defines), uniforms: { uBones: { value: bones.tex }, uShadowMat: this.u.uShadowMat }, vertexShader: DEPTH_VERT, fragmentShader: DEPTH_FRAG, side: THREE.DoubleSide });
  }
  /** Mesh plus its twin in the shadow scene. `inst` = most copies drawn at once. */
  mesh(parent, m, inst, mat = this.machineMat, depth = this.machineDepth, colours = false) {
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(m.pos, 3)); g.setAttribute('aPat', new THREE.BufferAttribute(m.pat, 3));
    g.setAttribute('aNrm', new THREE.BufferAttribute(m.nrm, 4, true));
    // tag: material and body as whole numbers, heat 0..1, block or accessory number
    g.setAttribute('aTag', new THREE.BufferAttribute(m.tagF || (m.tagF = tagFloats(m.tag, m.n, colours)), 4));
    g.setIndex(new THREE.BufferAttribute(m.idx, 1));
    const dyn = (n, k) => { const a = new THREE.InstancedBufferAttribute(new Float32Array(inst * k), k); a.setUsage(THREE.DynamicDrawUsage); g.setAttribute(n, a); return a; };
    const out = { geo: g, place: dyn('iPlace', 4), misc: dyn('iMisc', 4), cap: inst, tris: m.tris };
    if (colours) { out.cloth = dyn('iCloth', 3); out.skin = dyn('iSkin', 3); out.hair = dyn('iHair', 3); }
    g.instanceCount = 0;
    const mesh = out.mesh = new THREE.Mesh(g, mat); mesh.frustumCulled = false; mesh.renderOrder = FIRST; parent.add(mesh);
    if (this.size) { const s = out.shade = new THREE.Mesh(g, depth); s.frustumCulled = false; s.matrixAutoUpdate = false; this.shadowScene.add(s); }
    out.bytes = m.pos.byteLength + m.pat.byteLength + m.nrm.byteLength + m.tagF.byteLength + m.idx.byteLength;
    out.count = n => { g.instanceCount = n; mesh.visible = n > 0; if (out.shade) out.shade.visible = n > 0; };
    out.dispose = () => { parent.remove(mesh); if (out.shade) this.shadowScene.remove(out.shade); g.dispose(); };
    out.count(0);
    return out;
  }
  /** Draw the shadow map for a square of half-width `r` metres around (x, y, z). */
  shadows(x, y, z, r) {
    if (!this.size) return;
    const [X, Y, Z] = this._v, S = this.u.uSun.value, on = S.y > .02 && this.u.uSunCol.value.r > .02;
    this.u.uShadowOn.value = on ? 1 : 0;
    if (!on) return;
    Z.copy(S); X.set(S.z, 0, -S.x).normalize(); if (X.lengthSq() < .5) X.set(1, 0, 0); Y.crossVectors(Z, X);
    const px = 2 * r / this.size, D = r + 14;                                // snap to texels so edges do not crawl
    const cx = Math.round((X.x * x + X.y * y + X.z * z) / px) * px, cy = Math.round((Y.x * x + Y.y * y + Y.z * z) / px) * px, cz = Z.x * x + Z.y * y + Z.z * z;
    this.u.uShadowMat.value.set(X.x / r, X.y / r, X.z / r, -cx / r, Y.x / r, Y.y / r, Y.z / r, -cy / r, -Z.x / D, -Z.y / D, -Z.z / D, cz / D, 0, 0, 0, 1);
    const R = this.renderer, t = R.getRenderTarget(), auto = R.autoClear;
    R.setRenderTarget(this.target); R.autoClear = true; R.clear(); R.render(this.shadowScene, this.shadowCam);
    R.setRenderTarget(t); R.autoClear = auto;
  }
  /** Sun and sky for a sun direction already in yard space. `clear` 0..1 dims the sun through smoke and ash. */
  daylight(s, clear = 1) {
    const u = this.u, h = s.y, day = smooth(-.08, .16, h), low = 1 - smooth(.02, .5, h), sm = smooth(-.02, .10, h);
    if (h > .02) u.uSun.value.copy(s); else u.uSun.value.set(-s.x * .5, .75, -s.z * .5).normalize();                      // the moon, near enough
    if (h > .02) u.uSunCol.value.setRGB(2.05 * sm * clear, (1.86 - .66 * low) * sm * clear, (1.56 - 1.0 * low) * sm * clear);
    else u.uSunCol.value.setRGB(.055, .08, .14);
    const w = low * day;
    u.uSky.value.setRGB(.020 + .435 * day + .06 * w,   .028 + .522 * day - .06 * w, .058 + .662 * day - .16 * w);
    u.uHaze.value.setRGB(.05 + .80 * day + .15 * w, .07 + .76 * day - .10 * w, .13 + .66 * day - .30 * w);
    u.uGround.value.setRGB(.012 + .31 * day, .013 + .246 * day, .020 + .165 * day);
    this.day = day;
  }
  /** Nearest fires become lamps. list: [{x, y, z, power}], chosen by the caller, brightest places first. */
  fires(list, n, time) {
    const F = this.u.uFire.value; this.u.uLamps.value = Math.min(n, F.length); const night = 1 - .72 * (this.day ?? 1);
    for (let i = 0; i < F.length; i++) {
      const l = i < n ? list[i] : null;
      if (l) { const f = .84 + .10 * Math.sin(time * 11 + i * 4) + .08 * Math.sin(time * 17.3 + i * 9) + .05 * Math.sin(time * 29 + i); F[i].set(l.x, l.y, l.z, l.power * f * night * 2.1); }
      else F[i].set(0, -99, 0, 0);
    }
  }
  dispose() { this.target?.dispose(); this.target?.depthTexture?.dispose(); this.looksTex.dispose(); this.bones.tex.dispose(); this.machineMat.dispose(); this.machineDepth.dispose(); }
}
const smooth = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };

/** The ground without what lies inside the docks: the globe's own material (mesh 'ground'), which passes over every point within a dock's outline. So one
 *  looks into the hole and, over the river, out of it again; hills in front hide it, from whatever side and however coarsely the ground is drawn.
 *  It takes the place of the globe's material only while a dock is there, so elsewhere the ground costs what it did. */
const DOCKS = 8;
export class Cut {
  constructor(scene) {
    const mesh = this.mesh = scene.getObjectByName?.('ground'), base = this.base = mesh?.material; if (!base?.fragmentShader?.includes('in vec3 vRel')) { this.mesh = null; return; }
    this.list = Array.from({ length: DOCKS * 4 }, () => new THREE.Vector4()); this.n = { value: 0 }; const f = base.fragmentShader, at = f.lastIndexOf('void main() {'), head = 'void main() {';
    this.mat = new THREE.ShaderMaterial({ uniforms: { ...base.uniforms, uDock: { value: this.list }, uDocks: this.n }, vertexShader: base.vertexShader, side: base.side, defines: base.defines, glslVersion: base.glslVersion, fragmentShader: `${f.slice(0, at)}
uniform vec4 uDock[${DOCKS * 4}]; uniform int uDocks;                     // of each: place from the eye, share there; along the river, start; towards it, start; end, race, end, how much wider it gets
bool left_(float t) { ivec2 q = ivec2(gl_FragCoord.xy) & 7; int x = q.x ^ q.y, m = ((x & 1) << 5) | ((q.y & 1) << 4) | ((x & 2) << 2) | ((q.y & 2) << 1) | ((x & 4) >> 1) | ((q.y & 4) >> 2); return (float(m) + .5) / 64. < t; }
void docks() {
  for (int i = 0; i < uDocks; i++) {
    vec3 p = vRel - uDock[i * 4].xyz; vec4 X = uDock[i * 4 + 1], Q = uDock[i * 4 + 2], E = uDock[i * 4 + 3]; float q = dot(p, Q.xyz); if (q < Q.w || q > E.z) continue;
    float x = dot(p, X.xyz), e = max(0., (q - E.y) / (E.z - E.y)) * E.w; if (x > X.w - e && x < E.x + e && left_(uDock[i * 4].w)) discard;
  }
}
${head} docks();${f.slice(at + head.length)}` });
  }
  begin() { this.k = 0; }
  /** rel: the machine's place from the eye, X, Q: along the river and towards it, unit vectors of the planet each divided by the length of a metre; d: its dock. */
  add(rel, X, Q, d, there) { if (!this.mesh || this.k >= DOCKS || there <= 0) return; const L = this.list, o = this.k++ * 4; L[o].set(rel.x, rel.y, rel.z, there); L[o + 1].set(X.x, X.y, X.z, d.xs); L[o + 2].set(Q.x, Q.y, Q.z, -d.back); L[o + 3].set(d.xe, d.qa, d.out, d.flare); }
  end() { if (!this.mesh) return; this.n.value = this.k; const m = this.k ? this.mat : this.base; if (this.mesh.material !== m) this.mesh.material = m; }
  dispose() { if (!this.mesh) return; this.mesh.material = this.base; this.mat.dispose(); }
}
