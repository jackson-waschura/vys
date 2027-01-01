// What the globe, its bakes and the sky share: one tileable noise volume, the dye colours, clouds and air.
import * as THREE from 'three';
import { M } from '../grid.js';

// Plant and earth dyes round the folk ring (hue 0..1), taken from the "Inheritance" study.
const RING = ['#b8452f', '#d98a3d', '#dcb14c', '#7f9a5a', '#3f8f86', '#3d6d9c', '#5b4f8f', '#a34a78'];
const RGB = RING.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255));

/** Colour of a people from its hue 0..1, as [r, g, b] in 0..1 sRGB. Same numbers as the shader's folkDye(). */
export function folkColor(h, out = [0, 0, 0]) {
  h = ((h % 1) + 1) % 1 * 8;
  const i = Math.floor(h), f = h - i, a = RGB[i % 8], b = RGB[(i + 1) % 8];
  for (let k = 0; k < 3; k++) out[k] = a[k] + (b[k] - a[k]) * f;
  return out;
}
export const folkCss = h => `rgb(${folkColor(h).map(v => Math.round(v * 255)).join(' ')})`;

export const DYE_GLSL = /* glsl */`
const vec3 RING[8] = vec3[8](${RGB.map(c => `vec3(${c.map(v => v.toFixed(4))})`).join(',')});
vec3 folkDye(float h) {
  h = fract(h) * 8.; int i = int(h);
  return mix(RING[i & 7], RING[(i + 1) & 7], h - float(i));
}`;

/** 64^3 texels holding 16 lattice steps of gradient noise: rgb = gradient, a = value, each around .5. */
function noiseVolume() {
  const L = 16, S = 4, n = L * S, out = new Uint8Array(n * n * n * 4), g = new Float32Array(L * L * L * 3);
  let s = 0x9e3779b9;
  const rnd = () => { s = Math.imul(s ^ (s >>> 15), 0x2c1b3c6d); s = Math.imul(s ^ (s >>> 12), 0x297a2d39); s ^= s >>> 15; return (s >>> 0) / 4294967296; };
  for (let i = 0; i < L * L * L; i++) {
    const z = rnd() * 2 - 1, a = rnd() * 6.2831853, r = Math.sqrt(1 - z * z);
    s = (s + 0x6d2b79f5) | 0;
    g[i * 3] = r * Math.cos(a); g[i * 3 + 1] = r * Math.sin(a); g[i * 3 + 2] = z;
  }
  // for each of the 64 places in a cell and each of its 8 corners: the way there, and what that corner counts
  const v = new Float32Array(n * n * n), W = new Float64Array(S * S * S * 32), to = Int32Array.from({ length: S * S * S }, (_, p) => ((p >> 4) * n + (p >> 2 & 3)) * n + (p & 3)), at = [0, 1, 2, 3].map(i => (i + .5) / S), fade = at.map(t => t * t * t * (t * (t * 6 - 15) + 10));
  for (let p = 0, o = 0; p < S * S * S; p++) for (let c = 0; c < 8; c++, o += 4) { const x = p & 3, y = p >> 2 & 3, z = p >> 4, i = c & 1, j = c >> 1 & 1, k = c >> 2; W[o] = at[x] - i; W[o + 1] = at[y] - j; W[o + 2] = at[z] - k; W[o + 3] = (i ? fade[x] : 1 - fade[x]) * (j ? fade[y] : 1 - fade[y]) * (k ? fade[z] : 1 - fade[z]); }
  for (let Z = 0; Z < L; Z++) for (let Y = 0; Y < L; Y++) for (let X = 0; X < L; X++) {
    const first = (Z * n + Y) * n * S + X * S;
    for (let c = 0; c < 8; c++) {
      const q = (((Z + (c >> 2)) & 15) * 256 + ((Y + (c >> 1 & 1)) & 15) * 16 + ((X + (c & 1)) & 15)) * 3, a = g[q], b = g[q + 1], d = g[q + 2];
      for (let p = 0, o = c * 4; p < 64; p++, o += 32) v[first + to[p]] += (a * W[o] + b * W[o + 1] + d * W[o + 2]) * W[o + 3];
    }
  }
  const m = n - 1, b = x => x <= 0 ? 0 : x >= 1 ? 255 : x * 255 + .5 | 0;
  for (let z = 0, o = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0, r = (z * n + y) * n, y1 = (z * n + (y + 1 & m)) * n, y0 = (z * n + (y - 1 & m)) * n, z1 = ((z + 1 & m) * n + y) * n, z0 = ((z - 1 & m) * n + y) * n; x < n; x++, o += 4) {
    out[o] = b(.5 + (v[r + (x + 1 & m)] - v[r + (x - 1 & m)]) * .5 * S / 4);        // gradient per lattice step, /4
    out[o + 1] = b(.5 + (v[y1 + x] - v[y0 + x]) * .5 * S / 4);
    out[o + 2] = b(.5 + (v[z1 + x] - v[z0 + x]) * .5 * S / 4);
    out[o + 3] = b(.5 + v[r + x] * .62);
  }
  const t = new THREE.Data3DTexture(out, n, n, n);
  t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType;
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping;
  t.generateMipmaps = false; t.unpackAlignment = 4; t.needsUpdate = true;
  return t;
}

/** vec4 noise(vec3 p): xyz = gradient (about -1..1), w = value (-1..1). p in lattice steps; repeats every 16. */
export const NOISE_GLSL = /* glsl */`
precision highp sampler3D;
uniform sampler3D uNoise;
vec4 noise(vec3 p) { return textureLod(uNoise, p * .0625, 0.) * 2. - 1.; }`;

// Recordings may quantise a field over a different range than the one the looks were tuned for. Logged fields are
// moved to these ranges, so 40 people per km2 look the same in every recording.
const KNOWN = { snow: [1, 2000], people: [.01, 400], power: [.01, 5000], flowgoods: [.01, 2000] };
/** [scale, offset] turning a recorded byte (0..1) of a field into the tuned 0..1. */
export function remap(data, name) {
  const f = data.manifest.fields.find(x => x.name === name), k = KNOWN[name];
  if (!f || !k || !f.log) return [1, 0];
  const span = Math.log(k[1] / k[0]);
  return [Math.log(f.hi / f.lo) / span, Math.log(f.lo / k[0]) / span];
}
export const REMAP_GLSL = /* glsl */`
uniform vec4 uMapS, uMapO;             // snow, people, power, goods
float tuned(float b, float s, float o) { return clamp(b * s + o * step(.002, b), 0., 1.2); }
vec4 tuned0(vec4 f) { f.g = tuned(f.g, uMapS.x, uMapO.x); return f; }
vec4 tuned2(vec4 f) { return vec4(f.r, tuned(f.g, uMapS.y, uMapO.y), tuned(f.b, uMapS.z, uMapO.z), tuned(f.a, uMapS.w, uMapO.w)); }`;

/** Snow on open ground: 0..1 of it white, from the recorded byte (0..1) of `snow`. A dusting under 3 kg/m2, all white from some 12 on. The one rule for ground, roofs, trees and roads. */
export const SNOW_GLSL = /* glsl */`float snowShare(float logged) { return smoothstep(.10, .32, logged); }          // of a byte that went through tuned0
float snowOn(float raw) { return snowShare(tuned(raw, uMapS.x, uMapO.x)); }`;          // of the byte itself; needs REMAP_GLSL
/** For scripts: f(byte 0..1) -> the logged amount that snowShare takes; things add a little chance of their own to it, so that not all of them turn white at once. */
export const snowLog = data => { const [s, o] = remap(data, 'snow'); return b => b < .002 ? 0 : Math.min(1.2, Math.max(0, b * s + o)); };
/** The share itself, 0..1. */
export const snowOf = data => { const f = snowLog(data); return b => { const x = Math.min(1, Math.max(0, (f(b) - .10) / .22)); return x * x * (3 - 2 * x); }; };

/** The air of a planet, for `uAir`: how thick, how it bends light, its sun and how harsh that is. Denser air scatters more and thicker; a dim or harsh sun tints it. */
export const airOf = data => { const c = data.manifest.causes || {}, air = c.air ?? 1.2, sun = c.sun ?? 1, uv = c.uv ?? .1; return new THREE.Vector4(Math.min(1.7, .35 + .55 * air), Math.max(.55, Math.min(1.8, 1.25 - (air - 1.2) * .22)), sun, uv); };
/** Things drawn by one module and read by another. Whoever asks first makes it. */
export function shared(ctx) {
  if (ctx.app.cloth) return ctx.app.cloth;
  const c = ctx.data.manifest.causes || {}, day = Math.min(1.6, Math.max(.35, 24 / (c.day_hours || 24)));
  const m = ['snow', 'people', 'power', 'flowgoods'].map(n => remap(ctx.data, n));
  const u = {
    uMapS: { value: new THREE.Vector4(...m.map(x => x[0])) }, uMapO: { value: new THREE.Vector4(...m.map(x => x[1])) },
    uNoise: { value: noiseVolume() },
    uClouds: { value: null }, uCover: { value: null }, uCloudTime: { value: new THREE.Vector4(0, .5, 1, 0) }, uCloudOn: { value: 0 }, uSpin: { value: .35 + .65 * day },
    uCloudLat: { value: 0 },
    uTown: { value: Array.from({ length: 8 }, () => new THREE.Vector4()) }, uTownR: { value: Array.from({ length: 8 }, () => new THREE.Vector2(1, 0)) }, uTowns: { value: 0 }, uNightGlow: { value: 1.25 },          // the light the towns near by give at night (layers/globe.js, lamps)
    uSunDir: { value: ctx.view.sun },
    uAir: { value: airOf(ctx.data) }
  };
  return ctx.app.cloth = { uniforms: u, folkColor, folkCss };
}

// Clouds: a baked cube of wisps that drifts with the trade winds, let through where the country below is moist.
// Two copies of the drift, half a cycle apart, fade into each other so the shear never winds up.
// What is below is read from a small picture of the planet blurred over 40 km (CoverBake in globe-bake.js): weather knows neither the cells of the
// recording nor the line of a shore, and those would be cut out of the clouds with a ruler.
export const CLOUD_GLSL = /* glsl */`
uniform sampler2DArray uClouds, uCover;
uniform vec4 uCloudTime;               // drift of copy 1 and 2, weight of copy 1, seconds
uniform float uCloudOn, uSpin, uCloudLat;
vec3 drift(vec3 d, float t) {
  float la = d.z, w = (.55 * cos(la * 5.2) - .28 + .25 * la * la) * uSpin * t, c = cos(w), s = sin(w);
  return vec3(c * d.x - s * d.y, s * d.x + c * d.y, d.z);
}
/** r: how much sky the clouds take, g: people, b: ash, a: moisture. All of the country round d. */
vec4 below(vec3 d) { return textureLod(uCover, faceUV(d), 0.); }
/** The winter round d, smoothed. r: snow on its logarithm (snowShare), g: ice on the sea, b: mean height in metres, a: temperature as recorded */
vec4 winter(vec3 d) { return textureLod(uCover, faceUV(d) + vec3(0., 0., 6.), 0.) * vec4(1.25, 1., 8000., 1.); }
float cloudCover(vec3 d) {
  float e = (d.z - uCloudLat) * 3., h = (abs(d.z) - .5) * 4., belt = exp(-e * e) * .13 - exp(-h * h) * .06;
  return below(d).r + belt;
}
vec4 cloudTex(vec3 d) {
  vec4 a = textureLod(uClouds, faceUV(drift(d, uCloudTime.x)), 0.), b = textureLod(uClouds, faceUV(drift(d, uCloudTime.y)), 0.);
  return mix(b, a, uCloudTime.z);
}
float cloudAmount(vec4 c, float cover) { float x = clamp((c.r - (.96 - cover)) / .50, 0., 1.); return x * x * (3. - 2. * x); }          /* a long way from nothing to thick: no cloud is cut out with scissors */`;

export { RGB as FOLK_RING };

/** How much air lies before a place: 0..1. dist: planet radii; ndv: 1 seen from above, 0 from the side. Two layers, a thin high one and a low one near the ground. It depends on nothing but how far one looks and how flat,
 *  so a land seen from outside keeps its colour however high one flies, and what is near keeps it too; the ground had more air than the trees on it, and one more by the height of the eye. */
export const AIR_GLSL = /* glsl */`float airBefore(float dist, float ndv, float thick) { float km = dist * 300.; return 1. - exp(-thick * (.0070 / (1. / max(km, 1e-4) + (ndv + .12) / 12.) + .050 / (1. / max(km, 1e-4) + (ndv + .035) / .30))); }`;

/** The lamp, warmth, night and haze of the ground, for everything that stands on it. Needs `float sat(float)`. */
export const LIGHT_GLSL = /* glsl */`
uniform vec3 uSunDir, uRight, uUp; uniform vec4 uAir; uniform float uEyeH;
${AIR_GLSL}
vec3 lampDir(vec3 d) { return normalize(normalize(uUp * .78 - uRight * .72) * .80 + (uSunDir - d * dot(d, uSunDir)) * .55 + d * .72); }
float dayAt(vec3 d) { return smoothstep(-.10, .20, dot(d, uSunDir)); }
vec3 light(vec3 col, vec3 N, vec3 d, float ao) {
  float nl = dot(d, uSunDir), day = smoothstep(-.10, .20, nl);
  vec3 lamp = lampDir(d);
  float lit = dot(N, lamp), wrap = max(0., lit * .78 + .22), shade = (.40 + .72 * wrap) * ao;
  vec3 warm = mix(vec3(1.09,.90,.70), vec3(1.), smoothstep(-.02, .42, nl));
  vec3 cool = mix(vec3(.90,.94,1.06), vec3(1.), smoothstep(.0, .6, wrap));               // shadows lean blue
  vec3 c = col * shade * warm * cool;
  vec3 grey = vec3(dot(col, vec3(.3, .55, .15)));
  vec3 night = mix(grey, col, .45) * vec3(.255,.315,.460) * (.45 + .8 * wrap) * ao + vec3(.009,.013,.024) * (.4 + .6 * ao);
  return mix(night, c, day);
}
vec3 haze(vec3 c, vec3 rel, vec3 d, float k) {          // the very air of the ground; k is not asked any more
  float nl = dot(d, uSunDir), day = smoothstep(-.10, .20, nl), dist = length(rel), ndv = sat(dot(d, -rel / dist));
  vec3 skyC = mix(vec3(.93,.60,.42), mix(vec3(.63,.76,.83), vec3(.80,.79,.74), uAir.w * .5), smoothstep(-.02, .38, nl));
  return mix(c, skyC * day + vec3(.035,.050,.085) * (1. - day), airBefore(dist, ndv, uAir.x) * smoothstep(-.22, .12, nl + .05));
}`;

/** The light on what is itself ground, roads and the ways over bridges. By night the ground (globe-surface.js) has starlight, and round every town a pool of lamplight; in the light of things that
 *  stand (`light`) a road was a cold black band through a town lit warm. px: metres under a pixel. After LIGHT_GLSL. */
export const GROUND_LIGHT_GLSL = /* glsl */`uniform vec4 uTown[8]; uniform vec2 uTownR[8]; uniform int uTowns; uniform float uNightGlow;
vec3 groundLight(vec3 col, vec3 d, vec3 rel, float snow, float px) {
  float day = dayAt(d); vec3 c = light(col, d, d, 1.); if (day >= 1.) return c;
  vec3 grey = vec3(dot(col, vec3(.3, .55, .15))), was = mix(grey, col, .45) * vec3(.255,.315,.460) * (.45 + .8 * max(0., dot(d, lampDir(d)) * .78 + .22)) + vec3(.009,.013,.024), n = (mix(grey, col, .5) * mix(vec3(.300,.365,.510), vec3(.320,.385,.540), smoothstep(2., 60., uEyeH)) * 1.18 + vec3(.008,.012,.024)) * 1.12 * (1. + snow * .5), lights = vec3(0.);
  for (int i = 0; i < 8; i++) { if (i >= uTowns) break; float q = length(rel - uTown[i].xyz) * ${(1 / M).toExponential(8)}, w = max(uTownR[i].x, 5. * px); lights += mix(vec3(1.,.50,.20), vec3(1.,.76,.44), uTownR[i].y) * uTown[i].w * (exp(-q * q / (w * w)) * .52 + exp(-q / (w * 1.5)) * .22 + .07 * exp(-q / min(w * 5., w * 1.6 + 1300.))) * (.50 + .9 * dot(col, vec3(.4,.4,.2))); }
  lights *= .62 / max(.62, max(lights.r, max(lights.g, lights.b))); return c + (n - was + lights * uNightGlow) * (1. - day);
}`;
