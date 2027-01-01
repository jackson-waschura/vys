// The cloth itself, and the water that runs over it. Where the ground lies comes from the land's squares alone
// (layers/squares.js); nothing in here moves it. What is in here is colour and light: silk, sea, snow, woods, the peoples' dye,
// the measuring overlays. Whatever is patterned has a true size in metres and fades out where it gets finer than a pixel.
import { RELIEF, M } from '../grid.js';
import { FIELD_GLSL } from '../textures.js';
import { COVER_GLSL } from '../land/wood.js';
import { NOISE_GLSL, CLOUD_GLSL, DYE_GLSL, REMAP_GLSL, SNOW_GLSL, AIR_GLSL } from './globe-common.js';
import { BAKED_GLSL, TANGENT_GLSL, RIM } from './globe-bake.js';
import { TREES } from '../land/wood.js';
import { HEAT, WET, COLDEST, SPAN } from './heat.js';
import { SEASON_GLSL } from './season.js';

const f = x => x.toExponential(8), METRE = Math.PI / 2 / 2 ** 19 / M;          // METRE: one step of the net on a face

/** One row of the table for every square drawn; see `row` in layers/squares.js. All places are relative to the eye. */
const ROW = `precision highp float; precision highp int; precision highp sampler2DArray;
uniform highp sampler2DArray uPos, uAtt; uniform highp sampler2D uInfo;
vec4 info(int row, int k) { return texelFetch(uInfo, ivec2(k, row), 0); }
/** 0: the square itself, 1: the quarter of the coarser one, for a point at a distance. */
float turning(vec4 when, float far) { return when.z < 0. ? 1. : max(clamp((far - when.x) / (when.y - when.x), 0., 1.), 1. - when.z); }`;

export const VERT = `${ROW}
// position: u, v: 0..32 along the square; z: 1 at the top of the skirt that hangs from its edge, 2 at its foot
out vec3 vRel, vHere; out vec2 vAB, vSlope; out vec4 vLand, vWood, vNet; flat out float vFace; flat out vec2 vTree0; flat out vec4 vMean;
uniform sampler2D uTurf, uWave; uniform float uPx;
float metres(vec3 c, vec3 o) { float x = 2. * dot(c, o) + dot(o, o); return x / (1. + sqrt(1. + x)) * ${f(1 / (RELIEF * M))}; }        // above the sea, from a place beside the middle c of a square
vec2 shore(float w) { float d = floor(w / 4096.); return vec2((w - d * 4096.) / 292. - 7., d / 400.); }      // as wetPack in layers/squares.js: points off the shore, + in the water; logarithm of the depth
vec2 parts(float w) { return vec2(floor(w) / 31., fract(w) * 2. - 1.); }                       // valley, bend
void main() {
  int row = gl_InstanceID; ivec2 g = ivec2(position.xy + .5); vec4 C = info(row, 0), U = info(row, 1), when = info(row, 2), S = info(row, 3), L = info(row, 4), D = info(row, 5);
  vec4 p = texelFetch(uPos, ivec3(g, int(C.w)), 0), a = texelFetch(uAtt, ivec3(g, int(C.w)), 0); vec3 rel = C.xyz + p.xyz; float h = metres(D.xyz, p.xyz), k = 0.; vec2 b = parts(a.w), wet = shore(p.w);
  if (when.w >= 0.) {
    int q = int(when.w + .5); ivec2 c = ivec2(q & 1, q >> 1) * 16 + g / 2, odd = g & 1, c0 = c + ivec2(odd.x * odd.y, 0), c1 = c + ivec2(odd.x * (1 - odd.y), odd.y); int s = int(U.w);
    vec4 p0 = texelFetch(uPos, ivec3(c0, s), 0), p1 = texelFetch(uPos, ivec3(c1, s), 0), a0 = texelFetch(uAtt, ivec3(c0, s), 0), a1 = texelFetch(uAtt, ivec3(c1, s), 0); vec4 pp = (p0 + p1) * .5; vec3 there = U.xyz + pp.xyz;
    k = turning(when, length(when.z < 0. ? there : rel));
    if (k > 0.) {
      vec2 wp = (shore(p0.w) + shore(p1.w)) * .5; float hp = metres(D.xyz + (U.xyz - C.xyz), pp.xyz); vec2 bp = (parts(a0.w) + parts(a1.w)) * .5; vec3 ap = (a0.xyz + a1.xyz) * .5;
      if (k >= 1.) { rel = there; h = hp; wet = wp; a.xyz = ap; b = bp; } else { rel = mix(rel, there, k); h = mix(h, hp, k); wet = mix(wet, wp, k); a.xyz = mix(a.xyz, ap, k); b = mix(b, bp, k); }
    }
  }
  float cell = S.z * ${f(Math.PI / 4 / M / 32)} * (1. + k), s = .15;                                       // metres between points: what the groves were asked for
  vec4 len = vec4(3100., 1130., 410., 130.), am = vec4(.62, .56, .44, .30), gone = 1. - smoothstep(vec4(1.), vec4(3.), len / cell); s += dot(gone, am * am);
  vWood = vec4(a.z, sqrt(s), b); vSlope = a.xy; vLand = vec4(h, wet.x, cell, wet.y); vRel = rel; vHere = L.xyz + (rel - C.xyz) * ${f(1 / M)}; vFace = S.w; vAB = S.xy + position.xy / 32. * S.z;
  // a flat net on the face of the cube, some 0.9 m a step, that starts anew every 1024 steps, for what is finer than a float can say of the whole face; and the net of places on which trees stand
  vec2 from = (S.xy + 1.) * ${f(2 ** 18)}, tree = (S.xy + 1.) * ${f(TREES / 2)}, one = position.xy / 32. * S.z; vTree0 = floor(tree); vNet = vec4(mod(from, 1024.) + one * ${f(2 ** 18)}, tree - vTree0 + one * ${f(TREES / 2)});
  vec4 mt = textureLod(uTurf, vec2(.5), 9.), mw = textureLod(uWave, vec2(.5), 9.); vMean = vec4(mt.r, mt.a, mw.r, mw.a);
  // the skirt leans outwards under the neighbour, by four pixels at least, and all of it is moved straight away from the eye, by more than its length and more than rivers are drawn before the ground: that does not show, but a sliver thinner than a pixel has no depth to speak of and shone through rivers
  float hem = max(position.z - 1., 0.), away = length(rel); vec3 at = rel + p.xyz / max(length(p.xyz), 1e-9) * hem * max(S.z * ${f(Math.PI / 4 / 32 * .32)}, away * uPx * 4.) - D.xyz * hem * L.w; at *= 1. + step(.5, position.z) * (.02 + S.z * ${f(Math.PI / 4 / 32 * 1.6)} / max(away, 1e-9));
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * at, 1.);
}`;

/** Shared by ground and rivers: the light of the cloth, the air, the end of the picture. */
const LIGHT = `${AIR_GLSL}
float sat(float x) { return clamp(x, 0., 1.); }
uniform float uPx, uTime, uEyeH, uNightGlow, uSee; uniform vec3 uEyeHi, uEyeLo, uSunDir, uRight, uUp; uniform vec4 uAir, uOver;
vec3 lampDir(vec3 d) { return normalize(normalize(uUp * .78 - uRight * .72) * .80 + (uSunDir - d * dot(d, uSunDir)) * .55 + d * .72); }          // a map maker's lamp, top left, leaning towards wherever the sun is
vec3 warmth(float nl) { return mix(vec3(1.), mix(vec3(1.09,.90,.70), vec3(1.), smoothstep(-.02, .42, nl)), .9); }
vec3 starlight(vec3 col, float lit) { return mix(vec3(dot(col, vec3(.3, .55, .15))), col, .50) * mix(vec3(.300,.365,.510), vec3(.320,.385,.540), smoothstep(2., 60., uEyeH)) * (.34 + .84 * clamp(lit, 0., 1.6)) + vec3(.008,.012,.024); }
vec3 air(vec3 c, float dist, float ndv, float nl) {
  float day = smoothstep(-.10, .20, nl); vec3 skyC = mix(vec3(.93,.60,.42), mix(vec3(.63,.76,.83), vec3(.80,.79,.74), uAir.w * .5), smoothstep(-.02, .38, nl));
  return mix(c, skyC * day + vec3(.035,.050,.085) * (1. - day), airBefore(dist, ndv, uAir.x) * (1. - uOver.y * .45) * smoothstep(-.22, .12, nl + .05));
}
/** Sea and lakes by their depth in metres, without waves; and the colour of the light on water, which shows the sky more than the sun: yellow light on blue water would be emerald. */
const vec3 SHALLOW = vec3(.500,.675,.700), DEEP = vec3(.180,.385,.470);
vec3 seaBase(float depth, vec3 d) { vec3 sea = mix(vec3(.420,.600,.620), vec3(.330,.505,.550), smoothstep(30., 900., depth)); sea = mix(sea, DEEP * .92, smoothstep(700., 3600., depth));
  sea = mix(sea, SHALLOW, exp(-depth / 34.) * .85); sea = mix(sea, vec3(.830,.835,.700), exp(-depth / 1.1) * .42);          // sand shines through at the very edge only, or a wide flat becomes one emerald
  return mix(sea, sea * vec3(.90,1.06,1.03), sat(.5 + noise(d * 6. + noise(d * 3.).xyz * .8).w * 1.6)); }          // shot silk: two threads of different blue
vec3 waterLight(float nl) { return mix(warmth(nl), vec3(1.02,1.0,.985) * mix(.96, 1.04, smoothstep(-.02, .4, nl)), .72); }
vec3 mirrored(float nl) { return mix(vec3(.93,.70,.52), mix(vec3(.60,.74,.82), vec3(.74,.75,.72), uAir.w * .5), smoothstep(-.02, .38, nl)); }          // the sky in it
/** What a measuring overlay does to the land: it stays the same land, paler and nearly grey, so that a measure can be laid over it in colour. */
vec3 pale(vec3 c, float ground) { float g = dot(c, vec3(.32, .50, .18)); return mix(mix(vec3(g), c, .42) * .86 + vec3(.085,.075,.06), mix(vec3(g), c, .75) * .80 + vec3(.0,.012,.02), 1. - ground); }`;

export const FRAG = `// app.js knows this shader by the words uDyeA and uGeo
precision highp float; precision highp int;
${FIELD_GLSL}${REMAP_GLSL}${SNOW_GLSL}${NOISE_GLSL}${BAKED_GLSL}${TANGENT_GLSL}${DYE_GLSL}${CLOUD_GLSL}${COVER_GLSL}${SEASON_GLSL}${LIGHT}
/*PAINT*/
in vec3 vRel, vHere; in vec2 vAB, vSlope; in vec4 vLand, vWood, vNet; flat in float vFace; flat in vec2 vTree0; flat in vec4 vMean;          // vMean: means of grass, scrub, waves, tree tops
uniform sampler2D uTurf, uWave; uniform vec4 uTown[8]; uniform vec2 uTownR[8]; uniform int uTowns;          // towns near by, for the light they give at night: relative to the eye, how bright; how wide (m), how rich
uniform sampler2DArray uDyeA, uDyeB, uNetA, uNetB;
uniform float uDyeRes, uDyeMix, uHaveDye, uDpr; uniform int uDetail, uMask;
uniform vec2 uTemp;
uniform highp sampler2D uGrove;
uniform vec2 uHigh;                             // metres: where heights begin on this planet, and where only its peaks are (LandSource.high)

vec3 ramp(int id, float v) {
  if (id == 1) { float t = v * ${f(SPAN)} + ${f(COLDEST)}; ${HEAT.slice(1).map(([b, q], i) => { const [a, p] = HEAT[i], c = x => `vec3(${x.map(f).join(',')})`; return a === b ? '' : `if (t < ${f(b)}) return mix(${c(p)}, ${c(q)}, (t - ${f(a)}) / ${f(b - a)});`; }).join(' ')} return vec3(${HEAT[HEAT.length - 1][1].map(f).join(',')}); }          // the legend's own colours
  ${WET.slice(1).map(([b, q], i) => { const [a, p] = WET[i], c = x => `vec3(${x.map(f).join(',')})`; return `if (v < ${f(b)}) return mix(${c(p)}, ${c(q)}, (v - ${f(a)}) / ${f(b - a)});`; }).join(' ')} return vec3(${WET[WET.length - 1][1].map(f).join(',')});
}
const mat3 TURN = mat3(.36,.48,-.8, -.8,.6,0., .48,.64,.6);                                          // askew, or the lattice of the noise shows in straight edges
float mpp;                                // metres on the ground under one pixel
/** Noise in waves of L metres, gone where they are finer than some pixels. xyz slope, w height. */
vec4 wave(vec3 at, float L) { float g = smoothstep(L * .55, L * .20, mpp); return g > 0. ? noise(at / L) * g : vec4(0.); }
/** How the fine pictures lie on the ground. The net of a face of the cube is squeezed towards the edges of the face and runs otherwise on the next one, so that a seam could be seen there, and near a
 *  corner all grass leaned. So there are three sorts of nets, flat ones all three: on the faces, across the edges and over the corners. Each picture passes from one to the other over half its own width, some 40 km from any edge. */
struct Net { vec2 near_, wide; mat2 ways; };          // metres along two ways, from vHere (exact, starts anew every 1024 m) and from the middle of the planet (some centimetres out); those ways as seen from the tangents of the face
Net gEdge, gCorner; float gOnEdge = -1e9, gOnCorner = -1e9;          // metres inside the land of the net across the edge, of the one over the corner
void nets(vec3 d, vec3 at, vec3 T1, vec3 T2) {
  vec3 a = abs(d), s = vec3(d.x < 0. ? -1. : 1., d.y < 0. ? -1. : 1., d.z < 0. ? -1. : 1.); float hi = max(a.x, max(a.y, a.z)), lo = min(a.x, min(a.y, a.z)), mid = a.x + a.y + a.z - hi - lo;
  gOnEdge = (.13 - (hi - mid) * .7071) * ${f(1 / M)}; gOnCorner = (.20 - length(a - .57735)) * ${f(1 / M)};
  if (gOnEdge > -6e3) { vec3 u = a.x == lo ? vec3(1., 0., 0.) : a.y == lo ? vec3(0., 1., 0.) : vec3(0., 0., 1.), v = a.x == lo ? vec3(0., -s.y, s.z) : a.y == lo ? vec3(-s.x, 0., s.z) : vec3(-s.x, s.y, 0.);
    gEdge = Net(vec2(dot(vHere, u), dot(vHere, v) * 5. / 7.), vec2(dot(at, u), dot(at, v) * .7071), mat2(dot(u, T1), dot(u, T2), dot(v, T1) * .7071, dot(v, T2) * .7071)); }
  if (gOnCorner > -6e3) { vec3 u = vec3(s.x, -s.y, 0.), v = vec3(s.x, s.y, -2. * s.z);
    gCorner = Net(vec2(dot(vHere, u) * 5., dot(vHere, v) * 3.) / 7., vec2(dot(at, u) * .7071, dot(at, v) * .40825), mat2(dot(u, T1) * .7071, dot(u, T2) * .7071, dot(v, T1) * .40825, dot(v, T2) * .40825)); }
}
float gLevel = 0., gFlat = 0.;          // how coarse a pixel is on the net and in metres, on its logarithm: once for all of them, for reads that work it out by themselves cost a phone three times as much
vec4 laid(sampler2D t, Net N, vec2 move, float a, float b, float n, float mean) {
  float l = length(vec2(a, b)), size = n * ${f(METRE)} / l; bool wide = size > 130.;
  if (!wide) { float S = ${f(1024 / 7)}; if (size > 60.) { a = b = 1.; size = S * .70711; } else size = l < 1.5 ? S / floor(S / size + .5) : S / l; }          // as whole numbers go into 1024 m / 7, or it would not fit where vHere starts anew
  mat2 m = mat2(a, -b, b, a) / length(vec2(a, b)); vec4 c = textureLod(t, m * ((wide ? N.wide : N.near_) + move * ${f(METRE)} * N.ways) / size, gFlat - log2(size) + 9.);
  return vec4(c.r - mean, N.ways * ((c.gb - .5) * m), c.a);
}
/** One of the two fine pictures, laid turned by the whole numbers a, b so that its repeats fall on none of the others'. n: its size in steps of the net (0.9 m) times the length of (a, b).
 *  rgba: height above the mean, slope along the tangents of the face, the second picture above nothing. */
vec4 fine(sampler2D t, vec2 g, vec2 move, float a, float b, float n, float mean) {
  float l = length(vec2(a, b)), soft_ = min(n * ${f(METRE / 2)} / l, 5e3), c = smoothstep(-soft_, soft_, gOnCorner), e = smoothstep(-soft_, soft_, gOnEdge) * (1. - c), k = 1. - c - e; vec4 o = vec4(0.);
  if (k > .002) { mat2 m = mat2(a, -b, b, a) / n; vec4 q = textureLod(t, m * (g + move), gLevel + log2(l / n * 512.)); o += k * vec4(q.r - mean, (q.gb - .5) * mat2(a, -b, b, a) / l, q.a); }
  if (e > .002) o += e * laid(t, gEdge, move, a, b, n, mean);
  if (c > .002) o += c * laid(t, gCorner, move, a, b, n, mean);
  return vec4(o.xyz / sqrt(k * k + e * e + c * c), o.w);
}
/** Waves: two such pictures, turned otherwise and of other sizes, in patches (by: a noise about as wide as they are), or one sees them repeat like a woven net. */
vec4 swell(vec2 g, vec2 move, float a, float b, float n, float by) { float k = smoothstep(-.22, .22, by); vec4 p = fine(uWave, g, move, a, b, n, vMean.z), q = fine(uWave, g, move + 977., a * .77 + b * .42, b * .77 - a * .42, n * 1.13, vMean.z); return mix(p, q, k) / sqrt(k * k + (1. - k) * (1. - k)); }
/** The noise of land/noise.js itself, from its own tables. xyz: how it rises, w: its height. */
vec4 landNoise(vec3 p) {
  vec3 fl = floor(p), x = p - fl, u = x * x * x * (x * (x * 6. - 15.) + 10.), du = 30. * x * x * (x * (x - 2.) + 1.); ivec3 i = ivec3(fl) & 255; vec4 h = texelFetch(uGrove, i.xy, 0), o = vec4(0.);
  for (int c = 0; c < 8; c++) { vec3 e = vec3(c >> 1 & 1, c & 1, c >> 2), s = mix(1. - u, u, e), t = du * (e * 2. - 1.); int q = int(h[c & 3]) + i.z + (c >> 2); vec3 g = texelFetch(uGrove, ivec2(q & 255, 256 + (q >> 8)), 0).xyz; float v = dot(g, x - e), w = s.x * s.y * s.z; o += vec4(g * w + v * vec3(t.x * s.y * s.z, s.x * t.y * s.z, s.x * s.y * t.z), v * w); }
  return o;
}
/** The groves of land/wood.js at this very place, without what is finer than so many metres. xyz: how their noise rises (for a planet radius), w: the noise; soft_ as in soft() there. */
vec4 groves(vec3 d, float fine_, out float soft_) {
  vec4 L = vec4(3100., 1130., 410., 130.), A = vec4(.62, .56, .44, .30), g = smoothstep(vec4(1.), vec4(3.), L / fine_), o = vec4(0.); soft_ = sqrt(.15 + dot(1. - g, A * A));
  for (int i = 0; i < 4; i++) { if (g[i] <= 0.) break; float K = 300000. / L[i]; o += landNoise(d * K + vec3(31 * i, 7, -13 * i)) * vec4(vec3(K), 1.) * g[i] * A[i] * 3.8; } return o;
}
uint chance(ivec2 i, int k) { uint h = uint(i.x) * 0x27d4eb2du ^ (uint(i.y) + 0x165667b1u) * 0x9e3779b1u ^ (uint(k) + 0x3c6ef372u) * 0x85ebca6bu; h = (h ^ (h >> 15)) * 0x2c1b3c6du; h = (h ^ (h >> 12)) * 0x297a2d39u; return h ^ (h >> 15); }
float roll(ivec2 i, int k) { return float(chance(i, k)) / 4294967296.; }          // hash in land/noise.js
/** The trees themselves from above, by the rule of land/wood.js: a tree at each place of the net whose chance is below the cover. x: in a crown, y: how much of it is lit, z: a number of its own, w: in a shadow. */
vec4 crowns(vec2 at, float share, vec2 lampT) {
  ivec2 c0 = ivec2(vTree0) + ivec2(floor(at)); int k = int(vFace) * 4; vec2 p = fract(at); vec4 o = vec4(0.); float top = 0., px = mpp / 14.; ivec2 low = ivec2(lessThan(p, vec2(.5)));          // of the nine places round about only these four reach here
  for (int i = 0; i < 4; i++) {
    int x = (i & 1) - low.x, y = (i >> 1) - low.y; ivec2 c = c0 + ivec2(x, y); if (roll(c, k + 3) > share) continue; vec2 q = p - vec2(x, y) - .5 - (vec2(roll(c, k + 1), roll(c, k + 2)) - .5) * .8; float s = roll(c, k + 4), r = mix(.20, .46, s * s * (3. - 2. * s));
    float d = length(q), a = smoothstep(r + px * .6, r - px * .6, d), h = r * (1. - d * d / (r * r)); o.w = max(o.w, smoothstep(r + px, r * .6, length(q + lampT * r * .8))); if (a > 0. && h + a * .1 > top) { top = h + a * .1; o.xyz = vec3(max(o.x, a), clamp(.5 + dot(q, lampT) / r * .62, 0., 1.), fract(s * 17.3)); }
  }
  return o;
}
/** Broken ice: how far a point lies from the edge of its plate, in plates some 6 km wide: the difference to the two nearest of a scatter of middles. Straight edges and corners, as ice breaks; along the lines of a noise the open water curled up like lizards. */
float floes(vec2 p, int face) { ivec2 i = ivec2(floor(p)); vec2 f = p - vec2(i); float a = 9., b = 9.; for (int v = -1; v <= 1; v++) for (int u = -1; u <= 1; u++) { uvec2 h = uvec2(i + ivec2(u, v) + 4096) * uvec2(1597334677u, 3812015801u); uint n = (h.x ^ h.y ^ uint(face * 7919)) * 1597334677u; vec2 q = vec2(u, v) + vec2(n >> 16, n & 65535u) / 65535. * .86 + .07 - f; float d = dot(q, q); if (d < a) { b = a; a = d; } else b = min(b, d); } return sqrt(b) - sqrt(a); }
/** Cracks where v passes through nothing: w their half width in the same measure, a pixel's share of it in px. Thinner than a pixel they grow pale, not ragged. */
float cracks(float v, float w, float px) { float s = max(w, px); return smoothstep(s * 1.25, s * .4, abs(v)) * min(1., w / px); }

void main() {
  vec3 pos = uEyeHi + (uEyeLo + vRel), d = normalize(pos), V = -normalize(vRel);
  float dist = length(vRel), fw = dist * uPx, ndv = sat(dot(d, V)), h = vLand.x, off = vLand.y; mpp = fw * ${f(1 / M)} / sqrt(max(ndv, .12));          // seen from the side a pixel covers more ground
  // the shore: where the ground dips under the water. One pixel soft; its line has been cut by the squares themselves
  float shoreW = max(length(vec2(dFdx(off), dFdy(off))), 1e-4), ground = sat(.5 - off / shoreW), edge = abs(off) / shoreW, wet = (exp(vLand.w) - 1.) * 2. * sat(off * .8);
  if (uMask == 1 || uMask == 2) { gl_FragColor = vec4(vec3(uMask == 1 ? 1. - ground : 0.), 1.); return; }          // 2: rivers, which hills hide
  vec3 T1, T2; faceTangents(vFace, d, T1, T2);
  vec3 slope = T1 * vSlope.x + T2 * vSlope.y; float steep = length(slope), valley = vWood.z, bend = vWood.w, K = ${f(1 / M)};
  vec3 at = d * K;                                                                               // metres from the middle of the planet: good to some centimetres; vHere to less than one, but starts again every 1024 m

  // ---- small unevenness for colour and light, in waves of fixed length
  vec4 w1 = wave(at.yzx, 5200.), w2 = wave(at, 1700.), w3 = wave(at.zxy, 560.), w4 = wave(at, 190.), w5 = wave(at.yzx, 64.), w6 = mpp < 9. ? wave(vHere, 16.) : vec4(0.), w7 = mpp < 2. ? wave(vHere.zxy, 4.) : vec4(0.), w8 = mpp < .5 ? wave(vHere, 1.) : vec4(0.);
  float far_ = smoothstep(4., 60., vLand.z);                                                       // up close a crease is a crease, no shading by hand
  float big = w1.w * .6 + w2.w * .5, mid = w3.w * .6 + w4.w * .5, small = w5.w * .45 + w6.w * .55 + w7.w * .5 + w8.w * .3;

  // ---- the recording. Read a little off to the side, or the net of cells would show
  float cell = 1.5708 / uN;
  vec3 wob = noise(d / cell * .8 + 2.).xyz * .34 + noise(d / cell * 2.3).xyz * .17 + noise(d / cell * 6.1 + 7.).xyz * .07; vec3 sway = noise(d / cell * .23 + 3.).xyz * 1.1 + noise(d / cell * .52 + 6.).xyz * .55;          // sway: over many cells, or the rows of them show from orbit wherever a climate changes along one
  wob += sway * .6; vec3 fd = normalize(d + wob * cell), fuv = faceUV(fd);
  vec4 F0 = tuned0(fieldUV(0, fuv)), F1 = fieldUV(1, fuv), F2 = tuned2(fieldUV(2, fuv));
  vec4 cold = winter(normalize(d + (wob + sway * 1.3 + noise(d / cell * .37 + 11.).xyz * 1.3) * cell * .9)); float temp = mix(uTemp.x, uTemp.y, F0.r), moist = F0.a, dirt = F1.b, ash = F1.a;
  float damp = moist + (valley - .25) * .22 * smoothstep(320., 20., mpp) - bend * .10 * far_ + (big + mid) * .10;                    // water gathers in the valleys, ridges dry out
  float cool = temp - max(h - 900., 0.) * .004, away = h - cold.b;                                 // away: higher or lower than the country round about, whose weather it is that was recorded
  vec3 lamp = lampDir(d); vec2 lampT = vec2(dot(lamp, T1), dot(lamp, T2)); lampT /= max(length(lampT), .2);
  // far out the lie of the land is told by its great shapes, with the ribs of the slopes only as a grain on them
  float orbit = smoothstep(60., 280., mpp), range_ = smoothstep(9., 70., mpp); vec3 great = vec3(0.);
  if (range_ > 0.) {          // read a little aside, never along the rows of the cells, or their rows would show as bands
    float e = cell * .8; vec3 o = normalize(d + wob * cell * .8), at[4] = vec3[4](normalize(o + T1 * e), normalize(o - T1 * e), normalize(o + T2 * e), normalize(o - T2 * e)); vec4 a; for (int i = 0; i < 4; i++) a[i] = winter(at[i]).b;          // the smoothed height: in that of the cells themselves every row is a crease
    great = (T1 * (a.x - a.y) + T2 * (a.z - a.w)) * ${f(1 / (2 / M))} / e; great /= 1. + length(great) * 5. * orbit; }          // from afar no range so dark that it could be the shadow of a cloud

  // ---- grass, bushes and tree tops, crisp from the ground up to some thirty kilometres: pictures of a true size laid over each other, each gone where it is finer than a pixel
  vec2 n1 = vNet.xy, n2 = vAB * ${f(2 ** 18)}; vec4 gA = vec4(0.), gB = gA, gC = gA, gD = gA, gE = gA;
  nets(d, at, T1, T2);
  { float x = length(dFdx(n1)), y = length(dFdy(n1)); gLevel = log2(max(sqrt(x * y), max(x, y) * .5)) - .25; x = length(dFdx(vRel)); y = length(dFdy(vRel)); gFlat = log2(max(sqrt(x * y), max(x, y) * .5) * ${f(1 / M)}) - .25; }          // seen aslant a little sharper than safe
  if (ground > 0.) {
    float lies = smoothstep(.75, .30, steep);                                                        // laid on a wall from above they would run down it like combed hair
    if (mpp < .22) gA = fine(uTurf, n1, vec2(0.), 1., 0., 8., vMean.x) * lies * smoothstep(.22, .10, mpp);
    if (mpp < .8) gB = fine(uTurf, n1, vec2(0.), 3., 4., 128., vMean.x) * lies * smoothstep(.8, .4, mpp);
    if (mpp < 3.2) gC = fine(uTurf, n1, vec2(0.), 4., -3., 512., vMean.x) * lies * smoothstep(3.2, 1.6, mpp);
    if (mpp > .2 && mpp < 16.) gD = fine(uTurf, n2, vec2(0.), 12., 5., 6656., vMean.x) * lies * smoothstep(16., 8., mpp) * smoothstep(.2, .5, mpp);
    if (mpp > .4 && mpp < 64.) gE = fine(uTurf, n2, vec2(0.), 5., -12., 29900., vMean.x) * smoothstep(64., 32., mpp) * smoothstep(.4, 1., mpp);
  }

  // ---- silk
  vec3 col = mix(vec3(.935,.865,.780), vec3(.870,.780,.705), smoothstep(uHigh.x, uHigh.y, h + big * uHigh.x * .5) * .8);
  float dry = smoothstep(.34, .06, damp);
  col = mix(col, vec3(.915,.760,.530), dry * .75 * smoothstep(-8., 12., temp));                       // parched straw
  float green = smoothstep(.24, .66, damp) * smoothstep(-2., 9., cool);
  // along the water it is green in dry land too: a loose thicket, not a lawn; and it comes slowly over ten times the height, for the far squares know no valleys
  float meadow = smoothstep(.55, 1.25, valley + big * .7 + mid * 1.1 + small * .7) * smoothstep(0., 9., cool) * smoothstep(240., 14., mpp);
  green = max(green, meadow * .54);
  col = mix(col, mix(vec3(.745,.765,.585), vec3(.620,.700,.470), sat(valley * .8 + big * .5)), green * .88);
  col = mix(col, vec3(.785,.745,.680), smoothstep(4., -10., cool) * .5);                             // winter straw
  float rock = sat(smoothstep(.16, .42, steep + mid * .05) * mix(.75, .45, orbit) + smoothstep(.2, .9, bend) * .16 * far_ + smoothstep(uHigh.y * .75, uHigh.y * 1.5, h + (big + mid) * uHigh.y * .25) * .5);
  col = mix(col, mix(vec3(.665,.580,.525), vec3(.560,.520,.510), sat(.5 + big)), rock * .72);
  if (mpp < 2. && steep > .3) col *= 1. + smoothstep(.3, .7, steep) * smoothstep(2., .7, mpp) * .16 * noise(vec3(vHere.xy * .05, h * .45)).w;          // earth lies in layers
  col *= 1. + (big * .05 + mid * .09 + small * .05) + bend * .06 * far_;

  // ---- woods: the very groves whose trees stand there (land/wood.js). The recorded share as it is, not frayed, because the trees ask for it so
  // Where the points of the ground lie farther apart than some fifty metres they are asked for at the pixel itself: from point to point they came out as fuzzy squares standing in rows
  float grove = vWood.x, loose = vWood.y; vec3 groveUp; { vec3 dx = dFdx(vRel), dy = dFdy(vRel), r1 = cross(dy, d), r2 = cross(d, dx); float det = dot(dx, r1); groveUp = (r1 * dFdx(vWood.x) + r2 * dFdy(vWood.x)) / (abs(det) < fw * fw * .02 ? 1e9 : det); }
  { float k = smoothstep(40., 90., vLand.z) * smoothstep(3000., 1500., mpp); if (k > 0. && ground > 0.) { float s; vec4 n = groves(d, mpp * 1.15, s); grove = mix(grove, clamp(n.w, -3.05, 3.05), k); loose = mix(loose, s, k); groveUp = mix(groveUp, n.xyz - d * dot(n.xyz, d), k); }
    // from high up their edges run out into the land, with as much wood in all (1.13: all four waves of the noise and what is finer), or they look like spots on a cloth and hide the mountains
    float q = 1. - .50 * smoothstep(2.3, 6., log2(max(mpp, .01))) - .30 * smoothstep(90., 235., mpp) - .12 * smoothstep(225., 420., mpp); grove *= q; groveUp *= q; loose = sqrt(max(loose * loose, 1.13 - q * q * (1.13 - loose * loose))); }
  float forest = fieldUV(1, faceUV(d)).r, wood = woodCover(forest, grove, loose) * ground, stand = wood;          // stand: the share exactly as the trees have it
  // the colour is the mean of the trees one finds there (leafOf and needles in shaders/region.js), with the shade between them: broad ones, and needle trees where it is cold all the year
  float spruce = smoothstep(.2, .8, abs(d.z) * 1.25 + h / 3800. - .36 + w2.w * .35 + w3.w * .25), lush_ = smoothstep(16., 26., temp) * smoothstep(.45, .8, damp);
  vec3 broad = mix(vec3(.345,.420,.262), vec3(.395,.440,.270), sat(.45 + big * .7 + mid * .5)); broad = mix(broad, vec3(.245,.375,.245), lush_ * .6); broad = mix(broad, vec3(.440,.450,.285), smoothstep(.42, .12, damp) * .5);
  broad = mix(broad, vec3(.600,.375,.205), smoothstep(11., 5., temp) * smoothstep(-6., 2., temp) * falling(d.z) * .80); broad = mix(broad, vec3(.385,.355,.325), smoothstep(1., -8., temp) * .8);
  vec3 needle = mix(vec3(.245,.335,.250), vec3(.560,.440,.220), .24 * smoothstep(9., 4., temp) * smoothstep(-8., 0., temp) * falling(d.z)); needle = mix(needle, vec3(.300,.320,.300), smoothstep(-8., -25., temp) * .6);
  vec3 leaf = mix(broad, needle, spruce);
  // open ground among woods is not chalk: young trees, heath and grass grow in it, the more the more wood there is all round. Pale clearings with hard edges in dark woods looked like the cloth of soldiers from 15 km up to 150
  { float kin = smoothstep(.12, .72, forest) * smoothstep(-9., 1., temp) * (1. - rock * .55) * mix(.45, 1., smoothstep(1.5, 11., mpp)) * (1. - .45 * smoothstep(.62, .30, damp + .34)) * ground; col = mix(col, leaf * 1.16 + vec3(.060, .055, .022), kin * (.74 + big * .12 + mid * .18)); }
  // a wood does not end at a line: bushes stand before it, along the brooks and singly on good ground
  float leafy = smoothstep(.10, .45, damp) * smoothstep(-6., 4., temp), hem = sat(woodCover(forest, grove - .62, loose) - wood) * ground, bushy = sat(hem * .75 + smoothstep(.75, 1.1, valley) * .16 * smoothstep(120., 20., mpp) + .05 + .10 * smoothstep(.1, .6, w3.w + w4.w * .5)) * leafy * (1. - rock * .6) * ground;
  float bush = 0., under = 0., turned = 0.; { float k = smoothstep(7., 3.5, mpp), lim = 1. - bushy * 1.15; if (k > 0. && bushy > .01 && mpp > .7) { vec4 q = fine(uTurf, n2, lampT * 5., 12., 5., 6656., vMean.x); bush = smoothstep(lim * .62, lim * .62 + .16, gD.a / max(k, .01)); under = sat(smoothstep(lim * .62, lim * .62 + .16, q.a) - bush) * k; turned = (gD.a / max(k, .01) - q.a) * k; } bush = mix(bushy * mix(.42, .62, smoothstep(9., 24., mpp)), bush, k); float low = smoothstep(1.4, 3.8, mpp); bush = mix(bushy * .30, bush, low); under *= low; }          // close up bushes are things that stand there, not spots on the ground
  col = mix(col, leaf * (1.0 + clamp(turned, -.35, .35) * 1.1 + w4.w * .12), bush * .82 * (1. - wood)); col *= 1. - under * .30 * (1. - wood);
  // tops: tree by tree where one can be told from the next, and those are the trees one then finds there; before that a closed cloth of crowns as small as they are, and from afar an even one, a little mottled.
  // There is nothing between a tree and a wood that could be seen from above: lumps of a hundred metres were taken for giant trees
  float single = uDetail > 0 ? smoothstep(5.6, 3., mpp) * smoothstep(.9, 1.6, mpp) : 0., tops = 0., lean = 0.;
  if (wood > .01 && mpp < 9. && mpp > 1.) { vec4 a = fine(uWave, n2, vec2(0.), 5., 12., 6656., vMean.z), b = fine(uWave, n2, lampT * 4., 5., 12., 6656., vMean.z); float k = smoothstep(9., 4., mpp) * smoothstep(1., 1.6, mpp); tops = (a.a - vMean.w) * k; lean = (a.a - b.a) * k; }
  float fray = w4.w * .55 + w5.w * .70 + w6.w * .5 + tops * .9 * smoothstep(6., 3.5, mpp); wood = mix(wood, sat(.5 + (wood - .5 + fray * .72) * 1.8), smoothstep(18., 6., mpp) * smoothstep(1.2, 3.5, mpp) * step(.004, wood) * ground);          // its edge is ragged, by a noise as wide as some trees and more; as much of it as there was
  if (uMask == 3) { gl_FragColor = vec4(vec3(wood), 1.); return; }
  float floor_ = smoothstep(3., 1.3, mpp);                                                                // lower down the trees themselves stand there, on a dark floor
  vec3 shaded = leaf * (1. + (tops * .65 + lean * .9) * (1. - single * .8) + big * .10 + mid * .14 + w5.w * .10) * mix(1., .92, floor_);
  if (single > 0. && stand > .01) { vec4 q = crowns(vNet.zw, stand, lampT); shaded = mix(shaded, mix(leaf * mix(.62, .80, 1. - q.w), leaf * (.72 + .68 * q.y) * (.86 + .28 * q.z), q.x), single); wood = mix(wood, q.x + (1. - q.x) * stand * .86, single); }          // a tree that stands alone is a whole tree
  shaded *= 1. + (w5.w * .13 + w4.w * .08) * smoothstep(3., 9., mpp) * smoothstep(60., 25., mpp);          // one kind of tree here, another there: a difference of dye, never of light, or it would be lumps
  col = mix(col, shaded, wood * mix(.80, .76, floor_) * mix(1.12, 1., smoothstep(.25, .7, ndv)));          // seen aslant the trees hide the ground between them
  // heights are bare and pale: the highest place in sight can be found on the map
  float summit = smoothstep(uHigh.x * .95, uHigh.y * 1.35, h + (big * .5 + mid * .25) * uHigh.x) * smoothstep(4., 40., mpp); col = mix(col, vec3(.800,.765,.735), summit * mix(.44, .20, wood) * (1. - .8 * smoothstep(.10, .45, forest)));
  // single stands of trees and tufts, before they are large enough to be drawn: a country, no carpet. At every height by the noise that is some 2 to 3 points of the picture wide: anything wider is a pattern of blots
  if (mpp > 3. && mpp < 190.) { float o = log2(mpp / 3.), k = floor(o), L = 9.6 * exp2(k); vec3 e = vec3(dot(at, vec3(.64, .48, .6)), dot(at, vec3(-.6, .8, 0.)), dot(at, vec3(-.48, -.36, .8))); col *= 1. + mix(noise(e / L).w, noise(e / (2. * L)).w, smoothstep(.2, .8, o - k)) * mix(.35, .42, wood) * mix(1., .75, smoothstep(45., 95., mpp)) * smoothstep(3., 6.5, mpp) * smoothstep(190., 110., mpp) * ground; }
           // from high up woodland is a quiet tint, not the loudest thing on the map

  // ---- standing on it: grass, bare earth, stones, the odd flower ----
  if (mpp < 64. && ground > 0.) {
    // blades, tufts, tussocks and swards. How much each stands out goes by how well it can be seen, and all vary round the very colour the land has from afar: where you arrive is what you aimed at
    float lush = sat(smoothstep(.10, .55, damp + w5.w * .10) * smoothstep(-3., 7., temp)), sward = gA.r * .95 + gB.r * .95 + gC.r * .60 + gD.r * .42 + gE.r * .34, tint = clamp(w5.w * .5 + w4.w * .45 + gE.r * 1.2, -1., 1.);
    vec3 grass = col * mix(vec3(1.), mix(vec3(1.04,.99,.90), vec3(.93,1.01,.86), lush), .5 * smoothstep(24., 1., mpp));
    grass *= 1. + sward * mix(.70, .95, lush); grass *= 1. + tint * vec3(.050,.012,-.035);
    grass = mix(grass, vec3(.655,.560,.440), smoothstep(.12, .02, gB.a + gC.a * .4 + lush * .10) * smoothstep(.75, .35, mpp) * mix(.42, .10, lush));          // bare earth between the tufts
    float bloom = smoothstep(.62, .74, gA.a) * smoothstep(.05, .5, w5.w + w6.w * .6) * lush * smoothstep(8., 14., temp);
    grass = mix(grass, fract(gB.a * 7. + w5.w * 3.) > .5 ? vec3(.93,.86,.55) : vec3(.86,.62,.60), bloom * .75);
    float stony = smoothstep(.50, .60, gB.a) * smoothstep(.15, .6, w4.w + w5.w * .5 + rock * 1.6 - lush * .15 + dry * .3); grass = mix(grass, vec3(.660,.635,.605) * (1. + sward * .4), stony * .8);
    col = mix(col, grass, (1. - wood * .72) * (1. - rock * .55) * (1. - bush * .6));
  }
  // a beach as wide as it is: the last two metres above the water where the land is flat
  col = mix(col, vec3(.900,.825,.680), smoothstep(2.6 + mid, .4, h) * smoothstep(.25, .08, steep) * smoothstep(70., 12., mpp) * .85);          // not from so far that it is thinner than a pixel: there it came out as a row of dots

  // ---- stains: pollution creeps, ash lies ----
  float grime = smoothstep(.05, .75, dirt + (big * .10 + mid * .08) * smoothstep(0., .15, dirt));
  col = mix(col, col * vec3(.52,.44,.42) + vec3(.02,.0,.03), grime * .7 * mix(.55, 1., smoothstep(1., 30., uEyeH)));
  float soot = smoothstep(.10, .85, ash + big * .10 * smoothstep(0., .2, ash));

  // ---- the peoples: read here, laid on as ink at the very end
  vec3 duv = vec3(bakedUV(vAB, uDyeRes), vFace); vec4 dye = mix(texture(uDyeA, duv), texture(uDyeB, duv), uDyeMix), net = mix(texture(uNetA, duv), texture(uNetB, duv), uDyeMix); dye.a *= uHaveDye; net.rg *= uHaveDye;

  // ---- snow: what was recorded for the country round about, more of it high up, on slopes turned to the pole and in hollows, less low down, in the noon sun and on what is steep. So its edge follows the land. In deep snow a wall keeps some of it: quite bare it stood there like a row of brown teeth
  float tloc = temp - away * .0065, pack = cold.r + (away > 0. ? min(away * .00034, .30) * smoothstep(3.5, -2., tloc) : max(away * .00030, -.15) * smoothstep(-9., 1., tloc));
  pack += max(-dot(slope, vec3(0., 0., sign(d.z)) - d * abs(d.z)) * .42 - max(0., steep - .20) * .30 - bend * .035, -.10 - .40 * max(cold.r, 0.)) * smoothstep(.0, .08, cold.r + .04) + big * .075 + mid * .060 + small * .025 + (gC.r + gD.r) * .05 + noise(d / cell * 1.7 + 9.).w * .05;
  pack += smoothstep(uHigh.y, uHigh.y * 1.6, h) * smoothstep(7., -4., tloc) * .2; float snow = snowShare(pack) * ground, thin = smoothstep(.02, .2, pack) * ground;
  vec3 white = vec3(.850,.880,.915) * (1. + big * .02 + mid * .05 + w5.w * .04 + (gB.r * .10 + gC.r * .10 + gD.r * .07));          // its brightness comes from the light, or there is none left for the light to add
  col = mix(col, white, thin * .16 * (1. - wood * .5)); col = mix(col, white, snow * (.97 - wood * mix(.32, .41, smoothstep(1., 12., mpp))));

  // ---- fields, streets, yards, roofs from afar: region's ground cloth
  float cloth = 0.; { vec4 p = painted(vRel); p *= ground; cloth = p.a; if (uPaintOnly > .5) { gl_FragColor = vec4(vec3(p.a), 1.); return; } col = col * (1. - p.a) + p.rgb; }

  // ---- sea and lakes, as deep as they are
  float ice = 0., foam = 0.; vec3 Gs = vec3(0.);
  if (ground < 1.) {
    float depth = max(wet, 0.); vec3 sea = seaBase(depth, d);
    float iso = depth / 420., line = abs(fract(iso + .5) - .5) / max(fwidth(iso), 1e-4); sea += .030 * smoothstep(1.3, .4, line) * step(.5, iso) * smoothstep(4200., 900., depth) * smoothstep(20., 90., uEyeH);          // sounding lines, as on a chart
    sea *= 1. + big * .07 + mid * .05;
    // waves of true size, from ripples to the long bands of the swell; each sort is gone before it is finer than a pixel, and what they do to the light goes with them
    { float t = uTime, calm = smoothstep(.5, 9., depth) * .75 + .25; vec4 q; vec2 gust = vec2(w2.w + w3.w * .6, w1.w); float wind = sat(.62 + gust.x * .55 + gust.y * .35), dim = mix(.95, 3.2, smoothstep(.38, .02, dot(d, uSunDir)));          // dim: in low light the waves show by the sky they mirror, so they stand out the more
      if (mpp < 3.) { q = fine(uWave, n1, vec2(t * 1.1, t * .4), 1., 0., 64., vMean.z) * smoothstep(3., 1., mpp) * calm * wind; Gs += (T1 * q.y + T2 * q.z) * .72; sea *= 1. + q.x * .28 * dim; foam += smoothstep(.30, .42, q.x) * smoothstep(.62, .95, wind) * smoothstep(3., 20., depth); }
      if (mpp < 40.) { q = swell(n2, vec2(t * 2.2, t * 1.), 3., 4., 2048., w4.w + w3.w * .5) * smoothstep(13., 5., mpp) * calm * mix(.6, 1., wind); Gs += (T1 * q.y + T2 * q.z) * .95; sea *= 1. + q.x * .46 * dim; }
      if (mpp < 500.) { q = swell(n2, vec2(t * 3., t), 12., 5., 36000., w2.w + w3.w * .6) * smoothstep(500., 90., mpp) * mix(.5, 1., wind); Gs += (T1 * q.y + T2 * q.z) * .98; sea *= 1. + q.x * .50 * min(dim, 2.0); }
      if (mpp < 2500.) { q = fine(uWave, n2, vec2(0.), 5., -12., 340000., vMean.z) * smoothstep(2500., 700., mpp); Gs += (T1 * q.y + T2 * q.z) * .45; sea *= 1. + q.x * .20 * dim; }
      sea *= 1. - (wind - .62) * .20 * dim * smoothstep(400., 60., mpp);                                   // squalls darken it in long patches
      sea = mix(sea, vec3(.88,.91,.90), sat(foam) * .7 * smoothstep(1.2, .4, mpp)); }
    if (mpp < 1.5) {                                                                         // it laps at the shore, and small waves run in
      float t = uTime * .35, lap = depth + .22 * sin(t + w5.w * 5. + w6.w * 3.); sea = mix(sea, vec3(.90,.93,.90), smoothstep(.30, .05, abs(lap - .28)) * .55 * smoothstep(1.5, .3, mpp));
    }
    sea = mix(sea, sea * vec3(.80,.70,.70), grime * .5);          // fouled water is murky
    // ice: a closed cover, then broken towards its rim into floes and drifting fields of them, which reach far out in one place and little in another
    vec4 rag = vec4(noise(d / cell * .21 + 4.).w, noise(d / cell * .55 + 1.).w, noise(d / cell * 1.3 + 7.).w, wob.x * 2.); float slow = noise(d / cell * .066 + 2.).w * .75 + rag.x * .60, some = smoothstep(.0, .06, cold.g) * (1. - .6 * smoothstep(.8, 1., cold.g)), reach_ = cold.g + (slow + rag.y * .42 + rag.z * .22) * some, firm = smoothstep(.22, .80, cold.g + slow * some);          // firm: how closed it is in the country round, for how wide it gapes: by the small waves of its rim every dip was a hole of its own, the shape of a lizard
    float whole = smoothstep(.22, .80, reach_), soft_ = mix(.05, .16, smoothstep(60., 700., mpp)), gape_ = mix(-.24, .80, pow(1. - firm, 1.3));
    // ice breaks along lines into plates, and the lines grow wider towards its rim until only the middles of the plates are left. Seen from too far for that it is a share
    float told = smoothstep(2000., 700., mpp), fl = told > 0. && whole > 0. ? floes(vAB * 41. + vec2(w2.w, w2.x) * .10 + vec2(w3.w, w3.x) * .05, int(vFace + .5)) : .8, plates = min(fl * .62, abs(w3.w + w5.w * .12) * 1.5 + .16);
    // and long leads run through it, many kilometres each, open near the rim and closing slowly inwards
    float lead = smoothstep(.98, .55, firm) * 420. * told; if (lead > 0.) { float along = floes(vAB * 13. + vec2(w1.w, w1.x) * .10 + vec2(w2.w, w2.x) * .035, int(vFace + .5) + 9) * 9000.; lead *= smoothstep(-.05, .30, noise(at.zxy / 21000.).w); lead = smoothstep(lead + mpp, lead * .8, along) * lead / (lead + mpp * .5 + 1.); }
    ice = mix(whole, smoothstep(gape_ - soft_ * 2., gape_, plates + big * .10), told) * smoothstep(.01, .10, whole) * (1. - ground) * (1. - lead * told);
    if (ice > 0.) {
      // leads between the great floes, ridges heaped up between the small ones, all of true size: from afar they grow pale instead of breaking into specks. A lead opens, narrows and closes again: its width goes by another component of the same noise
      vec4 gape = clamp(vec4(w2.x + w1.x, w3.x + w1.y, w4.x + w2.y, w5.x + w3.y) * 2.2 + vec4(-.10, .10, .25, .35), 0., 1.), px = mpp * 1.7 / vec4(5200., 1700., 560., 190.);
      vec2 crack = vec2(.40, .5) * cracks(fl, .022 * gape.y, mpp * 1.7 / 5750.) * smoothstep(170., 60., mpp);          // x: open water, y: ridge
      crack = max(crack, vec2(.10, .7) * cracks(w3.w + w5.w * .10, .050 * gape.z, px.z) * smoothstep(56., 20., mpp));
      crack = max(crack, vec2(.0, .7) * cracks(w4.w + w6.w * .10, .060 * gape.w, px.w) * smoothstep(20., 7., mpp)); crack = max(crack, vec2(0., .45) * smoothstep(.090, .02, abs(w5.w)) * smoothstep(7., 3., mpp));
      vec3 floe = mix(vec3(.735,.810,.850), vec3(.865,.895,.915), sat(.55 + big * .8 + mid * .7 + small * .4)); floe = mix(floe, vec3(.590,.710,.775), max(crack.y * .42, smoothstep(.95, .4, whole) * .20)); floe = mix(floe, white, smoothstep(.1, .5, pack) * .5);
      sea = mix(sea, mix(floe, sea * .92, crack.x), ice * .96); }
    col = mix(sea, col, ground);
  }
  // the pen line of a map along the shore, one pixel from afar, nothing close up
  col *= 1. - .34 * smoothstep(1.5, .3, edge) * smoothstep(6., 60., mpp) * (1. - ice);

  float over = uOver.y;
  // ---- overlays: the same land, paler, and the measure over it in steps with a thin line round each, so that it can be read and does not blur
  int id = int(uOver.x + .5), id2 = int(uOver.z + .5);
  if (over > 0. || uOver.w > 0.) { F0 = vec4(0.); float all = 0.; for (int i = 0; i < 13; i++) { float q = sqrt(float(i) / 13.), a = float(i) * 2.39996, k = exp(-q * q * 1.8); F0 += k * tuned0(field(0, normalize(d + wob * cell * .7 + (T1 * cos(a) + T2 * sin(a)) * q * cell * 1.5))); all += k; } F0 /= all; temp = mix(uTemp.x, uTemp.y, F0.r); moist = F0.a; }          // rounder than the cells it was measured in
  float tv = sat((temp - ${f(COLDEST)}) / ${f(SPAN)}), wv = moist * ground;
  if (over > 0.) {
    vec3 land = pale(col, ground), c = land; float v = id == 1 ? tv : wv, steps = id == 1 ? ${f(SPAN / 5)} : 8., st = v * steps, sw = max(fwidth(st), 1e-4), stepped = (floor(st) + smoothstep(.5 - .5 * min(1., sw), .5 + .5 * min(1., sw), fract(st)) ) / steps;
    float contour = smoothstep(1.2, .3, abs(fract(st) - .5) / sw) * smoothstep(1., .4, sw);
    float relief = dot(col, vec3(.32, .50, .18)) / .72;
    if (id == 1) { c = mix(land, ramp(1, mix(stepped, v, .6)) * (1. + clamp(relief - 1., -.5, .5) * .10 * ground), .97); c *= 1. - contour * .16; }          // on the sea nothing shines through: blue under orange is mud
    else if (id == 2) { c = mix(mix(vec3(.075,.130,.205), vec3(dot(land, vec3(.33))), ice * .5), ramp(2, mix(stepped, v, .5)) * mix(1., relief, .18), ground * .9); c *= 1. - contour * .12 * ground; }          // the sea lies flat and dark: this map is about the land
    // whose land is whose is laid on at the end, as ink
                                                                                             // goods and power are marks on the pale land: ui/measures.js
    col = mix(col, mix(c, col, .72 * cloth), over);                                               // towns and fields keep their colours: they say where one is
  }
  if (uOver.w > 0. && id2 != 3 && id2 != 5) {                                            // a second measure on top, as sized stitches
    float v2 = id2 == 1 ? tv : id2 == 2 ? wv : F2.g, pitch = exp2(floor(log2(fw * 9.))); vec2 g1 = fract(vAB * .7854 / pitch) - .5; float dotR = .46 * sqrt(sat(v2));
    col = mix(col, vec3(.12,.10,.13), smoothstep(dotR, dotR - .16, length(g1)) * uOver.w * .75);
  }

  // ---- light. A measure is read by day, at night too
  float nl = mix(dot(d, uSunDir), max(dot(d, uSunDir), .5), over), day = smoothstep(-.10, .20, nl), bold = mix(4.6, 2.5, smoothstep(5.3, .2, log(uEyeH)));          // map relief is drawn bolder from afar
  vec3 G = (slope * mix(mix(1., .58, range_), .32, orbit) + great * mix(1.9 * range_, 3.6, orbit)) * bold * mix(.10 * smoothstep(20., 200., uEyeH), 1., ground);
  if (uEyeH > 30.) G += noise(d * 13. + noise(d * 5.).xyz).xyz * .055 * smoothstep(30., 300., uEyeH);                       // the drape of the silk
  col *= 1. + clamp((h - cold.b) * .0009, -.18, .10) * range_ * mix(1., .7, orbit) * mix(.3, 1., day) * ground * (1. - snow * .6) * (id == 1 ? 1. - over : 1.);          // valleys lie in the shade of the range, its ridges in the light
  float plain = mix(.5, 1., max(snow, rock));                                                              // sand is smoother than snow and rock, or a desert looks like a leopard's skin
  G += ((w2.xyz * .06 + w3.xyz * .10 + w4.xyz * .13 + w5.xyz * .14 * plain) * (1. + snow * .5) + (w6.xyz * .13 * plain + w7.xyz * .10 + w8.xyz * .08) * (1. - snow * .72)) * ground * (.5 + rock * .8);          // snow lies in long drifts and fills what is small
  { vec2 q = (gA.yz * .8 + gB.yz * .75 + gC.yz * .5 + gD.yz * .35) * mix(1., .35, snow); G += (T1 * q.x + T2 * q.y) * ground * (1. - wood * .7); }
  if (snow * ground + ice > .02 && mpp < 40.) {                                                             // what the wind has made of it: long ridges, one behind the other
    vec4 q = fine(uWave, n2, vec2(0.), 3., 4., 2048., vMean.z) * smoothstep(40., 10., mpp) * .55; if (mpp < 6.) q += fine(uWave, n1, vec2(0.), 4., -3., 512., vMean.z) * smoothstep(6., 2., mpp) * .55; if (mpp < 1.) q += fine(uWave, n1, vec2(0.), 1., 0., 64., vMean.z) * smoothstep(1., .3, mpp) * .5;
    G += (T1 * q.y + T2 * q.z) * mix(ice, snow * (1. - wood), ground) * .8; }
  G += (Gs * (1. - ice) + (w1.xyz * .05 + w2.xyz * .06 + w3.xyz * .07 + w4.xyz * .08 + w5.xyz * .08 + w6.xyz * .07) * ice * 1.8) * (1. - ground);
  // woods stand up from the ground like stitches on silk: lit on one side, a shadow on the other
  { float a = 2. * sin(asin(clamp(forest, .001, .999) * 2. - 1.) / 3.), u = (2. * a / sqrt(1. - a * a) - grove) / loose, w = 1. / sqrt(4. + u * u);          // how fast the cover falls where the noise of the groves rises, by its formula: asked of the pixels beside it comes out in squares of two
    vec3 up = groveUp * (-3. * w * w * w * (1. - u * u * w * w) / loose) * step(.002, forest) * max(${f(14 * M)}, fw * .55) * (1. - floor_) * smoothstep(620., 120., mpp) * mix(.75, 1., smoothstep(15., 70., mpp)); up /= 1. + length(up) * .8; G += up * ground * (dot(up, lampDir(d)) < 0. ? .55 : 1.); }
  float cold_ = max(snow * ground, ice * (1. - ground)), low_ = (snow * ground + ice * (1. - ground) * .3) * smoothstep(.60, .15, nl) * smoothstep(-.32, -.05, nl) * (1. - over); G -= d * dot(G, d); G *= 1. + low_ * (.35 + .9 * smoothstep(.12, -.08, nl)); G /= 1. + length(G) * .72; vec3 N = normalize(d - G);
  float lit = dot(N, lamp) / max(.25, dot(d, lamp)), shade = .46 + .56 * pow(clamp(lit, 0., 1.75), 1.15);                    // no valley wall so dark that it could be taken for a river
  shade *= 1. + (bend * .16 * far_ - .02) * ground;
  // weave: over-under threads, always a few pixels wide
  float wl = log2(.7854 / (fw * 5.)), wf = fract(wl); vec2 wq = vAB * exp2(floor(wl)) * 3.14159, c1 = cos(wq * 2.), c2 = cos(wq * 4.), o1 = cos(wq), o2 = cos(wq * 2.);
  float weave = mix(o1.x * o1.y > 0. ? c1.x : c1.y, o2.x * o2.y > 0. ? c2.x : c2.y, smoothstep(.3, .9, wf));
  shade *= 1. + weave * .015 * smoothstep(1.5, 25., uEyeH) * (1. - ice * .8) * smoothstep(.12, .5, ndv) * mix(.5, 1., ground);
  if (id == 1) shade = mix(shade, 1.02 + clamp(shade - 1.02, -.5, .5) * .14, over);          // a brown hill would be another temperature
  if (id == 2) shade = mix(shade, max(shade, .82), .7 * over * ground);          // a slope in shadow is not a wetter one
  shade = mix(shade, .24 + .80 * shade, snow * ground);
  // yellow light on blue water would be emerald: water shows the sky more than the sun's colour
  vec3 lightCol = mix(warmth(nl), vec3(1.02,1.0,.985) * mix(.96, 1.04, smoothstep(-.02, .4, nl)), max(cold_, (1. - ground) * .9) * .8), c = col * shade * lightCol; c *= mix(vec3(1.), mix(vec3(.86,.93,1.06), vec3(1.), smoothstep(.55, 1.05, lit)), cold_);          // snow is white in low sun too, and its shadows are blue
  // when the sun is low it is the sun itself that draws the snow: warm where a slope looks at it, long and blue where it looks away
  if (low_ > 0.) { float sunny = dot(N, uSunDir) - nl; c = mix(c, col * mix(vec3(.71,.79,.92), vec3(1.08,1.04,.97), smoothstep(-.30, .16, sunny)) * mix(.44, 1., smoothstep(-.24, .30, nl)), low_); }
  // sheen: silk catches light along its folds, dye darker than bare cloth
  vec3 Hv = normalize(lamp + V); float spec = pow(sat(dot(N, Hv)), 34.); c += spec * (.09 * ground + snow * .05) * day * vec3(1.,.96,.88) + pow(1. - ndv, 3.) * .07 * day * vec3(1.,.95,.86);
  if (ground < 1.) {                                              // sea glitter under the real sun
    float ndw = sat(dot(normalize(d - Gs * .7), V)), sky_ = pow(1. - ndw, 4.); vec3 above = mirrored(nl);
    c = mix(c, above, sky_ * .62 * max(day, .30) * (1. - ice) * (1. - ground) * (1. - over));                   // seen aslant it shows the sky, and the front of every wave a little less of it
    // the sun on it: a long soft shimmer that is lost towards the shore; single glints only where single waves are seen
    vec3 Hs = normalize(uSunDir + V), Ns = normalize(d - Gs * .9 + noise(d * 60.).xyz * .02); float open = smoothstep(4., 5.5, vLand.w) * smoothstep(1.5, 7., off + 1.);
    float glit = pow(sat(dot(d, Hs)), 26.) * .13 * smoothstep(200., 900., uEyeH) * open + pow(sat(dot(Ns, Hs)), 160.) * .30 * smoothstep(30., 6., mpp) * mix(open, 1., smoothstep(6., 1., mpp)); c += glit * (1. - ice) * day * (1. - over) * vec3(1.,.95,.85) * (1. - ground);
  }

  { vec3 o = max(c - .76, 0.); c = c - o + .21 * (1. - exp(-o / .21)); }                          // the brightest folds bend towards white instead of being cut off there

  // ---- night: the same cloth by starlight, and a glow over the towns
  float dark = (1. - day) * (1. - .75 * low_); c = mix(starlight(col, lit) * (1. + snow * .5) * mix(1.32, 1.12, ground) * mix(vec3(1.), vec3(.90,.88,.80), max(ice, snow * ground)), c, 1. - dark);          // white by moonlight is grey-blue, not violet;          // the sea shines a little under the moon: a coast is to be seen at night
  float pw = F2.b; vec3 ember = mix(vec3(1.,.44,.15), vec3(1.,.80,.46), smoothstep(.25, .75, pw)), lights = ember * (pow(net.r, 6.) * 1.1 + net.r * net.r * net.r * .06) * ground * smoothstep(40., 160., uEyeH);
  // nearer, each town gives a pool of warm light round its hearths, of its true size; it grows as one comes down, and the windows come out of it
  if (dark > 0. && uTowns > 0) for (int i = 0; i < 8; i++) { if (i >= uTowns) break; float q = length(vRel - uTown[i].xyz) * ${f(1 / M)}, w = max(uTownR[i].x, 5. * mpp); lights += mix(vec3(1.,.50,.20), vec3(1.,.76,.44), uTownR[i].y) * uTown[i].w * (exp(-q * q / (w * w)) * .52 + exp(-q / (w * 1.5)) * .22 + .07 * exp(-q / min(w * 5., w * 1.6 + 1300.))) * (.50 + .9 * dot(col, vec3(.4,.4,.2))) * mix(1., .5, 1. - ground); }
  lights *= .62 / max(.62, max(lights.r, max(lights.g, lights.b)));          // many lamps near each other do not make a day
  c += lights * dark * (1. - over * .7) * uNightGlow;

  // ---- whose land it is: ink on the map, a pen line with a thin wash inside. It lies on the picture, not in the soil: hills and light do not touch it, and it is gone before one comes down to the ground
  float folk = id == 4 ? over : 0., inkOn = max(folk, smoothstep(2.6, 4.4, log(uEyeH)) * (1. - over)) * step(.004, dye.a) * ground;          // on land alone: out at sea the line was taken for a route of ships
  if (inkOn > 0.) {
    vec2 q = duv.xy * uDyeRes - .5, i = floor(q), f = q - i, g0 = (1. - f) * (1. - f) * (1. - f) / 6., g3 = f * f * f / 6., g1 = 2. / 3. - f * f * (1. - f * .5), s0 = g0 + g1, s1 = 1. - s0; vec4 u = vec4(i - .5 + g1 / s0, i + 1.5 + g3 / s1) / uDyeRes; float A = 0.;          // read as a curve, not from point to point with corners
    for (int k = 0; k < 4; k++) { vec3 at = vec3((k & 1) == 0 ? u.x : u.z, k < 2 ? u.y : u.w, vFace); A += mix(textureLod(uDyeA, at, 0.).a, textureLod(uDyeB, at, 0.).a, uDyeMix) * ((k & 1) == 0 ? s0.x : s1.x) * (k < 2 ? s0.y : s1.y); } A *= uHaveDye;
    vec2 Ag = vec2(dFdx(A), dFdy(A)), ax = dFdx(vAB), ay = dFdy(vAB); float thick = mix(1., 1.35, step(1.5, uDpr)), rimPx = max(length(Ag), 1e-5), off_ = (A - ${f(RIM)}) / rimPx, in_ = smoothstep(-.6, .6, off_), g = dot(c, vec3(.3, .55, .15));
    // dash and dot along the line, of a length on the ground that doubles from time to time as one goes up, one passing into the other. How far along: by whichever of four directions the line runs in most nearly
    vec2 Gr = Ag.x * vec2(ay.y, -ay.x) + Ag.y * vec2(-ax.y, ax.x); float turn_ = floor(atan(Gr.x, -Gr.y) * 1.2732395 + .5) * .78539816, lv = log2(max(fw * 15. * mix(1., 1.8, step(1.5, uDpr)), 1e-9) * 1.2732395), along = dot(vAB, vec2(cos(turn_), sin(turn_))); vec2 p2 = abs(fract(along / exp2(floor(lv) + vec2(0., 1.))) - .5);
    vec2 pen = max(smoothstep(.17, .21, p2), smoothstep(.055, .03, p2)); float dash = mix(pen.x, pen.y, smoothstep(.55, 1., fract(lv)));
    float line = smoothstep(1.55, .55, abs(off_) / thick) * dash, band = in_ * smoothstep(9., 5.5, off_ / thick) * .62, pool = smoothstep(${f(RIM + .22)}, ${f(RIM)}, A) * in_, wash = max(band * (1. - folk * .2), in_ * (mix(.05 + .20 * pool * pool, .58 + .10 * pool, folk) + .12 * smoothstep(250., 900., uEyeH) * (1. - folk)));
    vec3 tone = dye.rgb * mix(1.05, 1., folk); c = mix(c, mix(tone * (.30 + 1.05 * g), tone * (.55 + .6 * g), folk) * mix(vec3(.50,.55,.70), vec3(1.), max(day, over)), wash * inkOn); c = mix(c, tone * tone * mix(.55, .80, day), line * mix(.80, .9, folk) * inkOn);
  }

  // ---- the two ends of the axis, where there may be nothing but sea or snow: rings of true size round them, each half a decade wider, and a small cross of pixels, as on a chart
  if (abs(d.z) > .985) {
    vec2 m = d.xy * ${f(1 / M)}; float r = max(length(m), 1e-3), w = max(length(vec2(dFdx(r), dFdy(r))), 1e-6), k = floor(log(r) * .8685890 + .5), R = pow(10., k * .5), mark = smoothstep(1.3, .3, abs(r - R) / w) * smoothstep(9., 22., R / w) * step(k, 9.) * mix(.42, .22, smoothstep(40., 200., r / w));
    float ax = min(abs(m.x), abs(m.y)) / w; mark = max(mark, smoothstep(1.3, .3, ax) * max(step(r, R * .30) , step(abs(r - R), R * .14)) * smoothstep(9., 22., R / w) * step(k, 9.) * .5); mark *= smoothstep(.10, .32, ndv);          // a cross in each ring and four strokes over it, all of true size: from the side they lie as flat as the ground
    c = mix(c, dot(c, vec3(.3, .59, .11)) > .42 ? vec3(.20,.24,.32) : vec3(.72,.80,.84), mark * (1. - over * .4) * mix(1., .55, smoothstep(300., 700., uEyeH))); }

  // ---- air
  if (uCloudOn > 0.) { vec3 sd = normalize(d + (uSunDir - d * nl) * .014); float cov = cloudCover(sd), am = cloudAmount(cloudTex(sd), cov); c *= 1. - am * .30 * day * uCloudOn * (1. - over); }
  c = mix(c, mix(vec3(.40,.36,.34), c, .35) * mix(vec3(.25,.27,.34), vec3(1.), day), soot * .72 * (1. - over));      // smoke and ash aloft
  c = air(c, dist, ndv, nl);
  c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5) / 255.;       // no banding on dark cloth
  gl_FragColor = vec4(c, 1.);
}`;

/** Rivers: a ribbon along the points that come with each square, one stretch per instance. A river has its true width and never less than a hair line.
 *  How strong that line is goes by its rank (layers/squares.js, ranks): a great river is on the map from orbit, a lesser one comes in as soon as there is room for
 *  it, slowly, between about 45 and 160 pixels of land to each side. */
export const WATER_VERT = `${ROW}
in vec2 aSeg;                       // position x: which end, y: side; aSeg: number of the first point, row of its square
uniform highp sampler2DArray uRiver; uniform vec3 uEyeHi, uEyeLo; uniform float uPx, uDpr;
out vec3 vRel; out vec4 vRun; out vec4 vWide; out vec2 vMeet; out vec2 vSides; flat out float vId;
void main() {
  int i = int(aSeg.x + .5) + int(position.x + .5), row = int(aSeg.y + .5); ivec3 at = ivec3((i & 511) * 4, 0, i >> 9); vec4 a = texelFetch(uRiver, at, 0), b = texelFetch(uRiver, at + ivec3(1, 0, 0), 0), c = texelFetch(uRiver, at + ivec3(2, 0, 0), 0), e = texelFetch(uRiver, at + ivec3(3, 0, 0), 0);
  vec4 when = info(row, 2); bool lent = when.z < 0.; vec3 rel = info(row, lent ? 1 : 0).xyz + a.xyz, d = normalize(uEyeHi + (uEyeLo + rel)); float k = lent || when.w < 0. ? 0. : turning(when, length(rel));
  rel += d * (c.x * k * ${f(RELIEF * M)});
  float dist = length(rel), mpp = dist * uPx * ${f(1 / M)} * uDpr, half_ = a.w; vec3 V = -rel / dist, flat_ = V - d * dot(V, d); float ndv = max(dot(V, d), .06), l = length(flat_), along = l > 1e-4 ? abs(dot(b.xyz, flat_ / l)) : 0.;
  float ink = smoothstep(0., 1., clamp(log2(e.x / mpp / .014) * .52, 0., 1.)), grow = smoothstep(-.06, 1., e.w / clamp(40. * mpp, 90., 5200.)), born = smoothstep(0., 90., e.w);          // from its spring on it comes out of the ground, first as a trickle: within 40 pixels, never over kilometres of the map, or a town near a spring would have no river
  mpp *= mix(1., 1. / ndv, along * along);                                                    // seen from the side a river across the view is squeezed: keep its line
  float seen = max(half_, mix(.62, .90, ink) * mix(.45, 1., grow) * mpp), strength = max(ink * .94 * grow, smoothstep(.45, 1., half_ / mpp) * born) * mix(1., smoothstep(.03, .16, dot(V, d)), smoothstep(150000., 400000., dist * ${f(1 / M)})), bank = min(half_ * .30 + .8, 5.) * smoothstep(1.2, .3, mpp), wide = seen + .7 * mpp + bank;
  // a river at the very rim of the planet goes: drawn a little nearer than the ground, one behind the horizon would show over it
  rel += b.xyz * (position.y * wide * ${f(M)}); rel -= rel / dist * min(dist * .0015 + ${f(.04 * M)}, dist * .02);
  vRel = rel; vRun = vec4(b.w, position.y * wide, half_, 1.); vSides = vec2(floor(c.y) / 255., fract(c.y) / .99); vWide = vec4(seen, mpp, strength * mod(info(row, 5).w, 2.), bank); vMeet = vec2(e.y + e.z * position.y * wide, c.z); vId = mod(c.w, 97.) + (info(row, 5).w >= 2. ? 97. * float(row + 1) : 0.);          // and the row of its square, where sea or a lake is near
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const WATER_FRAG = `${ROW}
${FIELD_GLSL}${NOISE_GLSL}${LIGHT}
/** The shore as the ground there has it, asked of the same triangles: x points off it, + in sea or lake, y the logarithm of the depth. So a river ends where the water it runs into begins, not at a line of its own. */
vec2 at3(int slot, vec2 g) { ivec2 i = ivec2(clamp(floor(g), vec2(0.), vec2(31.))); vec2 f = clamp(g - vec2(i), 0., 1.); bool low = f.x + f.y <= 1.; vec3 w = low ? vec3(1. - f.x - f.y, f.x, f.y) : vec3(f.x + f.y - 1., 1. - f.y, 1. - f.x); vec2 o = vec2(0.);          // corners: the square one, then u+1, then v+1
  for (int k = 0; k < 3; k++) { ivec2 c = k == 0 ? (low ? i : i + 1) : k == 1 ? i + ivec2(1, 0) : i + ivec2(0, 1); float p = texelFetch(uPos, ivec3(c, slot), 0).w, d = floor(p / 4096.); o += w[k] * vec2((p - d * 4096.) / 292. - 7., d / 400.); } return o; }
vec2 faceAB; float faceOf;
vec2 shoreAt(vec3 d, int row, float dist) { vec4 S = info(row, 3), when = info(row, 2); int f = int(S.w + .5); faceOf = S.w; vec3 q = f == 0 ? d : f == 1 ? vec3(-d.x, -d.y, d.z) : f == 2 ? vec3(d.y, -d.x, d.z) : f == 3 ? vec3(-d.y, d.x, d.z) : f == 4 ? vec3(d.z, d.y, -d.x) : vec3(-d.z, d.y, d.x);
  faceAB = atan(q.yz / q.x) * 1.2732395447; vec2 g = clamp((faceAB - S.xy) / S.z * 32., 0., 32.); float k = when.w < 0. ? 0. : turning(when, dist); vec2 o = vec2(0.); if (k < 1.) o = at3(int(info(row, 0).w), g) * (1. - k);
  if (k > 0.) { int c = int(when.w + .5); o += at3(int(info(row, 1).w), g * .5 + vec2(c & 1, c >> 1) * 16.) * k; } return o; }
uniform sampler2D uWave; ${TANGENT_GLSL}
/** The waves of the sea as the ground has them (fine and swell there), for the last of a river. xyz: height and slope. */
vec3 tide(vec2 move, float a, float b, float n, float px, float mean) { float l = length(vec2(a, b)); mat2 m = mat2(a, -b, b, a) / n; vec3 q = textureLod(uWave, m * (faceAB * ${f(2 ** 18)} + move), log2(px * ${f(1 / METRE)} * l / n * 512.) - .25).rgb; return vec3(q.r - mean, (q.gb - .5) * mat2(a, -b, b, a) / l); }
vec3 tides(vec2 move, float a, float b, float n, float by, float px, float mean) { float k = smoothstep(-.22, .22, by); return mix(tide(move, a, b, n, px, mean), tide(move + 977., a * .77 + b * .42, b * .77 - a * .42, n * 1.13, px, mean), k) / sqrt(k * k + (1. - k) * (1. - k)); }
in vec3 vRel; in vec4 vRun; in vec4 vWide; in vec2 vMeet; in vec2 vSides; flat in float vId; uniform int uMask; uniform vec2 uTemp;          // vMeet: half widths from the middle of the greater river that it runs into; metres to the sea
void main() {
  float x = abs(vRun.y), seen = vWide.x, mpp = vWide.y, a = sat((seen - x) / mpp + .5), wide = smoothstep(.8, .2, mpp / vRun.z), half_ = vRun.z, e = abs(vMeet.x);     // wide: is there room for more than a line?
  // out in the sea its water thins out and is the sea's
  float past = half_ * 2.5 + 14., salt = smoothstep(past * 5., past * .2, vMeet.y) * wide, open = 1., deep = 0., dist = length(vRel); vec3 d = normalize(uEyeHi + (uEyeLo + vRel));
  if (vId > 96.5) { vec2 s = shoreAt(d, int(vId / 97.) - 1, dist); float w = max(length(vec2(dFdx(s.x), dFdy(s.x))), 1e-4), land = max(sat(.5 - s.x / w), smoothstep(past * .1, past * .4, vMeet.y) * step(vMeet.y, 5e4)); deep = (exp(s.y) - 1.) * 2. * sat(s.x * .8);
    open = land + (1. - land) * smoothstep(1., .1, length(vec2(min(vMeet.y, 0.) / past, x / seen))) * step(vMeet.y, 5e4) * wide; }          // over the sea its water thins out like smoke
  else if (vMeet.y < 0.) open = 0.;
  // and further up, where the sea stands beside it between the opening banks (Land.firth): there its edge was a ruled line in the bay. vSides: how open, on the one side and the other
  float side = mix(vSides.x, vSides.y, smoothstep(-.3, .3, vRun.y / seen)) * smoothstep(half_ * 12., half_ * 7., vMeet.y) * wide, flank = side * smoothstep(.1, .8, x / seen);
  open = min(open, mix(1., smoothstep(1., .1, x / seen), side)); salt = 1. - (1. - salt) * (1. - flank);          // and what is left of it there is sea in all but name
  float cover = a * vWide.z * vRun.w * open;
  // over the greater river it runs into the two are one water: as deep, here, as the deeper of the two
  float q = sat(1. - x * x / (half_ * half_)), q2 = sat(1. - e * e), big = smoothstep(.40, .12, length(vec2(dFdx(vMeet.x), dFdy(vMeet.x)))) * step(e, 8.), within = smoothstep(1.02, .90, e) * big; q = max(q, q2 * big); cover *= mix(1., smoothstep(.62, .97, e), big);
  if (uMask == 2) { if (cover < .02) discard; gl_FragColor = vec4(vec3(1.), cover); return; }
  vec3 V = -vRel / dist; float nl = mix(dot(d, uSunDir), max(dot(d, uSunDir), .5), uOver.y), day = smoothstep(-.10, .20, nl), t = uTime, ndv = sat(dot(d, V));
  vec4 F0 = field(0, d); float temp = mix(uTemp.x, uTemp.y, F0.r), ice = smoothstep(-2., -9., temp) * .8;
  vec3 col = mix(vec3(.185,.425,.560), mix(SHALLOW * .92, DEEP * 1.12, sqrt(q)), max(wide, within)); vec3 G = vec3(0.);
  if (mpp < .6) {                                               // the water runs: streaks along it, crossing ripples, foam at its edge
    float s = vRun.x, y = vRun.y, id = mod(vId, 97.), fine = smoothstep(.6, .1, mpp) * (1. - within); vec4 n1 = noise(vec3(s * .055 - t * .06, y * .30, id)), n2 = noise(vec3(s * .21 - t * .19, y * .75, id + 5.)), n3 = noise(vec3(s * .9 - t * .55, y * 1.6, id + 9.));
    float run = n1.w * .6 + n2.w * .5 + n3.w * .3 * smoothstep(.2, .05, mpp); col *= 1. + run * .20 * fine; col += smoothstep(.34, .60, run) * .16 * fine * vec3(.9,1.,.98) * day; G = vec3(n2.xy * .08 + n3.xy * .10, 0.) * fine;
    float brim = (half_ - x) / max(1., half_ * .12); col = mix(col, vec3(.80,.87,.84), smoothstep(1.2, .1, brim + n2.w * .9 + n3.w * .5) * .30 * fine * (1. - salt));
  }
  vec3 Gs = vec3(0.); if (salt > 0. && vId > 96.5) {
    float px = dist * uPx * ${f(1 / M)} / sqrt(max(ndv, .12)), mean = textureLod(uWave, vec2(.5), 9.).r; vec3 at = d * ${f(1 / M)}, q_; float w1 = noise(at.yzx / 5200.).w, w2 = noise(at / 1700.).w, w3 = noise(at.zxy / 560.).w, w4 = noise(at / 190.).w, wind = sat(.62 + (w2 + w3 * .6) * .55 + w1 * .35), dim = mix(.95, 3.2, smoothstep(.38, .02, dot(d, uSunDir))), calm = smoothstep(.5, 9., deep) * .75 + .25, m = 1. + (w1 * .6 + w2 * .5) * .07 + (w3 * .6 + w4 * .5) * .05; vec2 g_ = vec2(0.);
    if (px < 40.) { q_ = tides(vec2(t * 2.2, t), 3., 4., 2048., w4 + w3 * .5, px, mean) * smoothstep(13., 5., px) * calm * mix(.6, 1., wind); g_ += q_.yz * .95; m *= 1. + q_.x * .46 * dim; }
    if (px < 500.) { q_ = tides(vec2(t * 3., t), 12., 5., 36000., w2 + w3 * .6, px, mean) * smoothstep(500., 90., px) * mix(.5, 1., wind); g_ += q_.yz * .98; m *= 1. + q_.x * .50 * min(dim, 2.); }
    q_ = tide(vec2(0.), 5., -12., 340000., px, mean) * smoothstep(2500., 700., px); g_ += q_.yz * .45; m *= (1. + q_.x * .20 * dim) * (1. - (wind - .62) * .20 * dim * smoothstep(400., 60., px));
    vec3 T1, T2; faceTangents(faceOf, d, T1, T2); Gs = (T1 * g_.x + T2 * g_.y) * salt; col = mix(col, seaBase(max(deep, mix(9. * q, 6. * q * q, flank)), d) * m, salt); }          // as deep as the sea before it and with its waves, so that nobody can say where the one ends

  col = mix(col, mix(vec3(.440,.650,.800), vec3(.545,.730,.850), wide) * (1. + (wide > 0. ? noise(vec3(vRun.x * .021, vRun.y * .11, mod(vId, 97.))).w * .14 * wide : 0.)), ice);          // ice is blue beside snow and pale beside a wood, and the same from every height: a beige band was taken for a road
  bool wetMap = int(uOver.x + .5) == 2; if (wetMap) cover = mix(cover, max(cover, a * vRun.w * open * smoothstep(.02, .30, vWide.z)), uOver.y);          // on the map of water the rivers are drawn at their strongest
  if (uOver.y > 0.) col = mix(col, wetMap ? vec3(.035,.150,.400) : mix(vec3(.16,.33,.44), pale(col, 0.) * .86, wide), uOver.y);          // under a measure too the rivers are what one finds one's way by
  vec3 lamp = lampDir(d), N = normalize(d + G - Gs); float lit = dot(N, lamp) / max(.25, dot(d, lamp)); vec3 c = col * (.46 + .56 * pow(clamp(lit, 0., 1.75), mix(1., 1.15, salt))) * mix(warmth(nl), waterLight(nl), salt); c = mix(c, mirrored(nl), pow(1. - ndv, 4.) * .62 * max(day, .30) * salt * (1. - uOver.y));
  vec3 Hs = normalize(uSunDir + V); if (dot(G, G) > 0.) c += max(0., pow(sat(dot(normalize(d + G * 1.6), Hs)), 90.) - pow(sat(dot(d, Hs)), 90.)) * .30 * day * (1. - ice) * wide;          // glints of single waves only: the mirrored sun itself lay over half a river as a pale stain that moved with the eye
  c = mix(mix(starlight(mix(col, vec3(.72,.92,1.), .70), lit), starlight(col, lit) * 1.32, salt), c, day); float alpha = cover * mix(1., mix(.62, .96, smoothstep(0., .5, q)), smoothstep(.5, .1, mpp));           // by night water is what shines, the last of a river as the sea does
  // the bank just above the water is wet
  if (vWide.w > 0.) { float w = sat(1. - (x - seen) / vWide.w) * (1. - a) * .34 * vWide.z * vRun.w * open * smoothstep(0., 12., vMeet.y) * smoothstep(.95, 1.15, e); vec3 mud = vec3(.36,.29,.21) * (.4 + .6 * day); c = mix(mud, c, alpha / max(alpha + w * (1. - alpha), 1e-4)); alpha += w * (1. - alpha); }
  if (alpha < .004) discard; gl_FragColor = vec4(air(c, dist, ndv, nl), alpha);
}`;
