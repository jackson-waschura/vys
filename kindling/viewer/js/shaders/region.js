// Towns, woods, rivers and their light. Everything is placed in the vertex shader from small numbers around an anchor,
// so it is steady at any distance, and stands exactly on the ground the globe draws (the same heights, eased between cells).
import { RELIEF, M } from '../grid.js';
import { FIELD_GLSL } from '../textures.js';
import { NOISE_GLSL, DYE_GLSL } from './globe-common.js';

const f = x => x.toExponential(9);

/** float metresAt(vec3 dir): ground height in metres. By hand, because hardware filtering has only 256 steps
 *  between two cells, which up close would be a staircase. vec4 fieldAt(g, dir): the same for the fields. */
export const GROUND_GLSL = /* glsl */`
#define M ${f(M)}
#define RELIEF ${f(RELIEF)}
float metresAt(vec3 d) {
  vec3 q = faceUV(d); vec2 p = q.xy * (uN + 2.) - .5, i = floor(p), t = p - i; t *= t * (3. - 2. * t); int l = int(q.z + .5);        // eased as in layers/ground.js
  ivec2 a = clamp(ivec2(i), ivec2(0), ivec2(int(uN)));
  float x = texelFetch(uLand, ivec3(a, l), 0).r, y = texelFetch(uLand, ivec3(a + ivec2(1, 0), l), 0).r, z = texelFetch(uLand, ivec3(a + ivec2(0, 1), l), 0).r, w = texelFetch(uLand, ivec3(a + 1, l), 0).r;
  return mix(mix(x, y, t.x), mix(z, w, t.x), t.y);
}
#ifdef BAKED
uniform sampler2DArray uGeo; uniform float uGeoRes;
/** Height in metres as the globe paints it, ragged coasts included: below 0 is water on screen. */
float shoreAt(vec3 d) { vec3 fu = faceUV(d); vec2 ab = (fu.xy * (uN + 2.) - 1.) / uN; return textureLod(uGeo, vec3((ab * (uGeoRes - 12.) + 6.) / uGeoRes, fu.z), 0.).r * 1000.; }
#else
float shoreAt(vec3 d) { return metresAt(d); }
#endif
float sat(float x) { return clamp(x, 0., 1.); }
float hash1(float x) { return fract(sin(x * 12.9898) * 43758.5453); }
float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }`;

/** The same lamp, warmth, night and haze as the globe's surface shader. */
export const LIGHT_GLSL = /* glsl */`
uniform vec3 uSunDir, uRight, uUp; uniform vec4 uAir; uniform float uEyeH;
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
vec3 haze(vec3 c, vec3 rel, vec3 d, float k) {
  float nl = dot(d, uSunDir), day = smoothstep(-.10, .20, nl), dist = length(rel), ndv = sat(dot(d, -rel / dist));
  vec3 skyC = mix(vec3(.93,.60,.42), mix(vec3(.63,.76,.83), vec3(.80,.79,.74), uAir.w * .5), smoothstep(-.02, .38, nl));
  float rim = pow(1. - ndv, 3.4) * .62 * min(1.3, uAir.x);
  float h = 1. - exp(-dist * 300. / (430. / uAir.x) * smoothstep(400., 8., uEyeH) * (.35 + 1.7 * (1. - ndv)));
  k = mix(k, 1., smoothstep(.0008, .03, dist));                                                  // what is near keeps its colour
  return mix(c, skyC * day + vec3(.035,.050,.085) * (1. - day), sat(max(rim, h)) * smoothstep(-.22, .12, nl + .05) * k);
}`;

/** One row per town in uSite; see `state()` in layers/region.js for the columns. */
const SITE_GLSL = /* glsl */`
uniform highp sampler2D uSite; uniform float uTime;
struct Town { vec3 at, X, Y, Z; float K, ground, q; vec4 n0, n1, folk, a, b, c, d; };
Town town(float slot) {
  int s = int(slot + .5); Town t;
  vec4 v = texelFetch(uSite, ivec2(0, s), 0); t.at = v.xyz; t.K = v.w;
  v = texelFetch(uSite, ivec2(1, s), 0); t.X = v.xyz; t.ground = v.w;
  v = texelFetch(uSite, ivec2(2, s), 0); t.Y = v.xyz; t.q = v.w; t.Z = cross(t.X, t.Y);
  t.n0 = texelFetch(uSite, ivec2(3, s), 0); t.n1 = texelFetch(uSite, ivec2(4, s), 0); t.folk = texelFetch(uSite, ivec2(5, s), 0);
  t.a = texelFetch(uSite, ivec2(6, s), 0); t.b = texelFetch(uSite, ivec2(7, s), 0); t.c = texelFetch(uSite, ivec2(8, s), 0); t.d = texelFetch(uSite, ivec2(9, s), 0);
  return t;
}
// a: peak share, ruin age 0..1, power 0..1, smoke   b: temp C, trend, snow, radius m   c: fed, moist, damage, burnt   d: wind x, z, ash, fade
float countOf(Town t, float cat) { int c = int(cat + .1); return c < 4 ? t.n0[c] : t.n1[c - 4]; }
/** The planet's own mesh is coarser than its land and can rise over a town on a crease. Drawing the whole town a touch nearer to the eye, along the line of sight, changes depth and nothing else. */
float lift(vec3 rel) { return 1. - .0055 * smoothstep(70., 320., length(rel) / M); }
/** Ground point at x, z metres (already times K) from the anchor, h metres above ground, relative to the eye. */
float under(Town t, vec2 xz) { return max(metresAt(normalize(t.Y + (t.X * xz.x + t.Z * xz.y) * M)), 0.); }
vec3 stand(Town t, vec2 xz, float h) {
  vec3 o = (t.X * xz.x + t.Z * xz.y) * M; float c = dot(o, o) * .5, m = max(metresAt(normalize(t.Y + o)), 0.);
  return t.at + o * (1. - c) + t.Y * (((m - t.ground) * RELIEF + h) * M - c);
}
/** x: how much of it stands (0..1), y: how much of a ruin it is. */
vec2 standing(Town t, float cat, float idx, float seed) {
  float n = countOf(t, cat), alive = sat(n - idx), was = sat(n * t.a.x - idx);
  float hurt = step(fract(seed * 17.3), t.c.z) * alive;
  float ruin = max(was * (1. - alive), hurt);
  if (fract(cat) > .1) return vec2(alive * (1. - hurt), 0.);
  return vec2(max(alive, was * (1. - t.a.y * .55)), ruin);
}
/** From far off a city is thinned out, a hamlet keeps every house it has. */
float kept(Town t, float lod) { return smoothstep(0., .3, 1.7 * pow(t.q, -1.6 * smoothstep(14., 90., t.n0.x)) - lod); }`;

const BUILD_ATTR = /* glsl */`
in vec4 aA, aB, aC;           // x z yaw slot | size height category index | seed lod foot tall (tall < 0: stretch along x)
in vec4 aPart;`;

export const BUILD_VERT = `${FIELD_GLSL}${GROUND_GLSL}${SITE_GLSL}${BUILD_ATTR}
out vec3 vRel, vN, vD, vObj; flat out vec3 vFolk; flat out vec4 vS, vT; out vec4 vP; flat out float vPart; flat out float vOpen; uniform vec4 uLook;     // uLook: the point looked at, relative to the eye, and whether that is close
void main() {
  Town t = town(aA.w);
  vec2 st = standing(t, aB.z, aB.w, aC.x);
  float vis = st.x * kept(t, aC.y);
  if (t.K > 1.5 && aC.w > 0. && (aB.z < 1.5 || aB.z > 6.5)) vis *= smoothstep(-2., 3., shoreAt(normalize(t.Y + (t.X * aA.x + t.Z * aA.y) * t.K * M)));      // larger than life, a town may overhang its shore
  if (vis <= .002 || t.K <= 0.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float part = aPart.x, pivot = aPart.w; vec3 p = position, n = normal;
  if (pivot > 0.) {
    float run = (1. - st.y) * (part < 6.5 && part > 5.5 ? smoothstep(-3., 2., t.b.x) : 1.);                                        // wheels freeze in
    float a = uTime * (part < 6.5 ? .75 : .85 + aC.x * .5) * run + aC.x * 6.28, c = cos(a), s = sin(a);
    if (part > 5.5 && part < 6.5) { p.yz = vec2(pivot, 0.) + mat2(c, s, -s, c) * (p.yz - vec2(pivot, 0.)); n.yz = mat2(c, s, -s, c) * n.yz; }
    else { p.xy = vec2(0., pivot) + mat2(c, s, -s, c) * (p.xy - vec2(0., pivot)); n.xy = mat2(c, s, -s, c) * n.xy; }
  }
  if (part > 4.5 && part < 5.5) { float w = p.x - 6.95; p.z += sin(uTime * 3.1 + w * 1.5 + aC.x * 9.) * w * .13; p.y -= w * w * .02; }
  // a ruin: the roof falls in, walls break off at odd heights
  if (st.y > 0.) { float cut = .9 + 2.1 * hash2(floor(p.xz * 1.7) + aC.x * 40.); if (part > .5 && part < 1.5) cut *= .45; p.y = mix(p.y, min(p.y, cut), st.y * smoothstep(1.4, 2.4, aB.w + 3.)); p.xz *= 1. + .03 * st.y; }
  // going up: walls first, then the roof settles on them
  float g = st.y > .5 ? 1. : vis; p.y *= mix(.08, 1., smoothstep(0., .8, g)); p.xz *= mix(.55, 1., smoothstep(0., .5, vis));
  if (st.y > .5) p *= mix(.4, 1., vis);
  if (aC.w < 0.) { p.x *= aB.x; n = normalize(vec3(n.x / aB.x, n.yz)); } else p.xz *= aB.x;
  p.y *= aB.y;
  float cy = cos(aA.z), sy = sin(aA.z); mat2 yaw = mat2(cy, -sy, sy, cy);
  p.xz = yaw * p.xz; n.xz = yaw * n.xz;
  float grow = aC.w < 0. ? 1. : 1. + (t.q - 1.) * smoothstep(8., 3., aC.z);        // what is small is helped more than what is big
  vec3 up = t.Y;
  vec3 rel = stand(t, aA.xy * t.K, 0.) + (t.X * p.x + t.Z * p.z + up * p.y) * (grow * t.K * M);
  // a house between the eye and what it looks at is cut down to its walls, as in a doll's house
  { vec3 mid = stand(t, aA.xy * t.K, 2.5); float L = length(uLook.xyz), along = dot(mid, uLook.xyz) / L, side = length(mid - uLook.xyz * (along / L)) / M; vOpen = uLook.w * smoothstep(.97, .86, (along / M + aC.z * aB.x * .7) / (L / M)) * smoothstep(aC.z * aB.x + 5.5, aC.z * aB.x + 1.5, side) * step(aB.z, 5.5); }
  vRel = rel; vN = t.X * n.x + t.Z * n.z + up * n.y; vD = up; vObj = position; vFolk = t.folk.rgb;
  vPart = part; vP = vec4(aPart.yz, position.y * aB.y, n.y);
  vS = vec4(aC.x, st.y, t.folk.w, t.b.z); vT = vec4(t.a.z, t.c.w, t.b.x, t.a.y);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * (rel * lift(rel)), 1.);
}`;

export const BUILD_FRAG = `precision highp float;
${GROUND_GLSL.slice(GROUND_GLSL.indexOf('float sat'))}${LIGHT_GLSL}
uniform float uTime, uPxM;
in vec3 vRel, vN, vD, vObj; flat in vec3 vFolk; flat in vec4 vS, vT; in vec4 vP; flat in float vPart;
#ifdef OPENS
flat in float vOpen;
#endif
void main() {
#ifdef OPENS
  if (vOpen > .02 && vP.z > 1.1 + 1.2 * fract(sin(dot(floor(vObj.xz * 1.3), vec2(12.9, 78.2))) * 437.5) * .5 && vOpen > fract(52.9829 * fract(dot(floor(gl_FragCoord.xy), vec2(.06711, .00584))))) discard;
#endif
  int part = int(vPart + .5); float seed = vS.x, ruin = vS.y, wealth = vT.x, near = smoothstep(.25, .06, length(vRel) * uPxM);   // metres per pixel
  vec3 N = normalize(vN), col; vec3 emit = vec3(0.); float ao = mix(.62, 1., smoothstep(-.2, 2.6, vP.z)), day = dayAt(vD), dark = 1. - day;
  vec3 plaster = mix(vec3(.88,.80,.69), vec3(.78,.66,.53), fract(seed * 7.)), timber = mix(vec3(.47,.35,.26), vec3(.36,.27,.22), fract(seed * 3.));
  vec3 stone = mix(vec3(.66,.62,.58), vec3(.55,.51,.50), fract(seed * 5.));
  if (part == 0) {
    // rich towns plaster and build in stone, poor ones daub and plank
    col = mix(mix(timber * 1.25, plaster, step(.35, fract(seed * 11.) + wealth * .5)), mix(plaster, vec3(.93,.88,.80), .6), wealth * .7);
    vec2 u = vP.xy; float row = u.y - 1.; if (u.y > 8.5) row = -9.;
    vec2 c = vec2(abs(fract(u.x / 2.3 + .5) - .5) * 2.3, abs(row - 1.55)); float aa = .06 + .25 * (1. - near);
    float win = smoothstep(.42 + aa, .42 - aa, c.x) * smoothstep(.5 + aa, .5 - aa, c.y) * step(0., row), cell = floor(u.x / 2.3 + .5);
    float frame = smoothstep(.60 + aa, .60 - aa, c.x) * smoothstep(.68 + aa, .68 - aa, c.y) * step(0., row);
    col = mix(col, timber * .85, frame * .8); col = mix(col, vec3(.17,.16,.19), win * (1. - ruin * .4));
    // beams across the daub
    float beamx = smoothstep(.14 + aa * .4, .08, abs(fract(u.x / 2.3) - .5) * 2.3) , beamy = smoothstep(.16, .08, abs(u.y - 3.55));
    col = mix(col, timber, max(beamx, beamy) * .55 * near * step(fract(seed * 11.), .72));
    float on = step(hash1(cell * 3.1 + seed * 91. + floor(N.x * 2.) * 5.), .72) * vS.z * (1. - ruin);
    emit = vec3(1.,.62,.25) * win * on * (1.15 + .15 * sin(uTime * (2. + seed * 4.) + cell * 7.)) + vec3(1.,.55,.2) * .05 * on * (1. - near);
  } else if (part == 1) {
    vec3 thatch = mix(vec3(.74,.61,.40), vec3(.62,.50,.34), fract(seed * 13.)), dyed = vFolk * mix(.88, 1.16, fract(seed * 23.));
    col = mix(mix(thatch, dyed, .42), mix(dyed, vec3(dot(dyed, vec3(.33))), .10), step(fract(seed * 29.), .30 + wealth * .75));
    float rows = fract(vP.y * 1.45), tile = fract(vP.x * 1.2 + floor(vP.y * 1.45) * .5);
    col *= 1. - near * (.20 * smoothstep(.25, .0, rows) + .10 * smoothstep(.12, .0, tile));
    col *= .93 + .14 * hash2(floor(vec2(vP.x * 1.2 + floor(vP.y * 1.45) * .5, vP.y * 1.45)) + seed * 10.) * near;
    col = mix(col, vec3(.40,.42,.30), ruin * .7);
  } else if (part == 2) col = timber * (1. + .18 * near * sin(vP.y * 9. + vP.x));
  else if (part == 3) { col = stone; vec2 b = vP.xy * vec2(1.1, 1.9); b.x += floor(b.y) * .5; vec2 e = abs(fract(b) - .5); col *= 1. - .22 * near * smoothstep(.42, .5, max(e.x, e.y)); col *= .94 + .12 * hash2(floor(b)) * near; }
  else if (part == 4) { col = vec3(.2,.1,.07); emit = vec3(1.,.42,.10) * (1.3 + .4 * sin(uTime * 7. + seed * 30.) * sin(uTime * 4.3)) * (1. - ruin) * (.4 + .6 * dark); }
  else if (part == 5) { col = vFolk * 1.05; float s = smoothstep(.30, .42, abs(fract(vP.y / 3.1) - .5)); col = mix(col, vec3(.95,.88,.72), s * .8); }
  else if (part == 6 || part == 7) col = timber * 1.18;
  else if (part == 8) { col = vec3(.18,.155,.16); if (vP.z < 3.) emit = vec3(1.,.55,.22) * .5 * vS.z * (1. - ruin); }
  else if (part == 9) { col = mix(vec3(.42,.52,.33), vec3(.60,.50,.30), smoothstep(12., 3., vT.z)); }
  else if (part == 10) col = vec3(.45,.36,.29);
  else if (part == 11) col = vec3(.84,.69,.38) * (.92 + .1 * sin(vP.y * 14.) * near);
  else if (part == 12) { float s = step(.5, fract(vP.x * .8)); col = mix(vec3(.93,.87,.76), mix(vFolk, vec3(.93,.87,.76), .15), s); }
  else if (part == 13) col = mix(vec3(.55,.47,.42), vec3(.42,.38,.39), hash2(floor(vObj.xz * 2.)));
  else col = mix(vec3(.72,.55,.33), vFolk, step(.5, fract(seed * 41.)) * .7);
  if (part != 4 && part != 8) {
    float white = smoothstep(.42, .62, vS.w + (fract(seed * 19.) - .5) * .07) * smoothstep(.12, .55, vP.w) * smoothstep(.0, .5, vP.z);
    col = mix(col, vec3(.940,.945,.950), white * (part == 1 ? .93 : .85));
    col = mix(col, vec3(.40,.41,.32) * (.85 + .3 * hash2(floor(vObj.xz * 1.3))), ruin * (.45 + .4 * vT.w));
  }
  col = mix(col, vec3(.13,.11,.11), vT.y * (.45 + .5 * step(fract(seed * 31.), .7)));
  // a town seen from high above is a warm patch by day and a pool of light by night, not a scatter of dark specks
  float far = smoothstep(3., 26., length(vRel) * uPxM);
  vec3 c = light(mix(col, col * 1.12 + .03, far), mix(N, vD, far * .6), vD, mix(ao, 1., far));
  c += (vec3(1.,.50,.19) * (.045 * (1. - smoothstep(0., 7., vP.z)) + .018) + vec3(1.,.60,.27) * (.14 + .30 * fract(seed * 23.)) * far) * vS.z * dark * (1. - ruin);
  c += emit * mix(.10, 1., dark);
  gl_FragColor = vec4(haze(c, vRel, vD, .4), 1.);
}`;

/** Soft shadow under and beside everything that stands. */
export const SHADE_VERT = `${FIELD_GLSL}${GROUND_GLSL}${SITE_GLSL}${LIGHT_GLSL}${BUILD_ATTR.replace('in vec4 aPart;', '')}
out vec2 vQ; flat out vec2 vL; out float vA;
void main() {
  Town t = town(aA.w); vec2 st = standing(t, aB.z, aB.w, aC.x); float vis = st.x * kept(t, aC.y);
  if (t.K > 1.5 && (aB.z < 1.5 || aB.z > 6.5)) vis *= smoothstep(-2., 3., shoreAt(normalize(t.Y + (t.X * aA.x + t.Z * aA.y) * t.K * M)));
  if (vis <= .002 || t.K <= 0. || aC.w <= 0.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float day = dayAt(t.Y), r = aC.z * aB.x * 1.12, tall = aC.w * aB.y * vis * mix(1., .35, st.y);
  vec3 L = lampDir(t.Y); vec2 to = -vec2(dot(L, t.X), dot(L, t.Z)) / max(dot(L, t.Y), .35), e = normalize(to + 1e-5);
  float len = min(length(to) * tall, 26.);
  vec2 q = vec2(mix(-r * 1.25, len + r * 1.25, position.x + .5), position.y * r * 2.5);
  vQ = q; vL = vec2(len, r); vA = (.10 + .30 * day) * smoothstep(0., .5, vis) * smoothstep(34., 9., uEyeH);
  vec2 xz = aA.xy + (e * q.x + vec2(-e.y, e.x) * q.y) * t.q;
  vec3 rel = stand(t, xz * t.K, .02) * .9985;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * (rel * lift(rel)), 1.);
}`;
export const SHADE_FRAG = `precision highp float; in vec2 vQ; flat in vec2 vL; in float vA;
void main() { float x = vQ.x - clamp(vQ.x, 0., vL.x), d = length(vec2(x, vQ.y)) / vL.y, a = smoothstep(1.25, .55, d) * (1. - .45 * smoothstep(0., vL.x + vL.y, vQ.x)); gl_FragColor = vec4(.10, .07, .11, a * vA); }`;

/** Paint on the ground: lanes, yards, fields, pits. */
export const PAINT_VERT = `${FIELD_GLSL}${GROUND_GLSL}${SITE_GLSL}
in vec4 aA, aB, aC;           // x z yaw slot | length width category index | seed lod type -
out vec3 vRel; out vec2 vQ; flat out vec3 vD, vFolk; flat out vec4 vI, vB, vC; flat out vec2 vSize;
void main() {
  Town t = town(aA.w); float type = aC.z, n = countOf(t, aB.z), alive = sat(n - aB.w), was = sat(n * t.a.x - aB.w);
  float vis = max(alive, was * (1. - t.a.y));
  if (type > 1.5 && type < 2.5) vis *= smoothstep(4., 22., length(aA.xy) - t.b.w) ;                                                    // homes eat the fields next to them
  if (vis <= .003 || t.K <= 0.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float cy = cos(aA.z), sy = sin(aA.z); vec2 size = aB.xy * (type < .5 ? vec2(1., mix(.5, 1., vis) * sqrt(t.q)) : vec2(1.)), q = position.xy * size;
  vec2 xz = aA.xy + vec2(cy * q.x + sy * q.y, -sy * q.x + cy * q.y);
  // where the land folds upwards between two corners of this sheet, raise the corners by as much as the fold would poke through
  vec2 u = vec2(cy, -sy) * size.x * t.K / 3., w = vec2(sy, cy) * size.y * t.K / 2., p0 = xz * t.K;
  float two = 2. * under(t, p0), bulge = max(0., two - under(t, p0 + u) - under(t, p0 - u)) + max(0., two - under(t, p0 + w) - under(t, p0 - w));
  vec3 rel = stand(t, p0, .05 + min(bulge * .55, 12. * t.K) * RELIEF) * (.9975 - aC.x * .0005);
  if (type > 1.5 && (type < 2.5 || t.K > 1.5)) vis *= smoothstep(2., 9., shoreAt(normalize(t.Y + (t.X * aA.x + t.Z * aA.y) * t.K * M)));                 // nobody ploughs the sea
  vRel = rel; vQ = q; vSize = size; vD = t.Y; vFolk = t.folk.rgb; vI = vec4(aC.x, type, vis * t.d.w, was * (1. - alive)); vB = t.b; vC = vec4(t.c.xy, t.d.z, t.c.w);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * (rel * lift(rel)), 1.);
}`;
export const PAINT_FRAG = `precision highp float;
${NOISE_GLSL}${GROUND_GLSL.slice(GROUND_GLSL.indexOf('float sat'))}${LIGHT_GLSL}
uniform float uTime, uPxM;
in vec3 vRel; in vec2 vQ; flat in vec3 vD, vFolk; flat in vec4 vI, vB, vC; flat in vec2 vSize;
void main() {
  float seed = vI.x, px = length(vRel) * uPxM; vec2 h = vSize * .5, q = vQ, e = h - abs(q);
  vec3 np = vec3(q * .11, seed * 16.); float n = noise(np).w, n2 = noise(np * 3.7).w; int type = int(vI.y + .5);
  float edge = min(e.x, e.y) + n * 1.6 + n2 * .5, soft = max(.7, px * 1.3), a; vec3 col, N = vD;
  if (type == 0) {
    float x = abs(q.y) / h.y;
    a = smoothstep(1., .55, x + n * .28) * smoothstep(0., 3., e.x + 1.5) * .9;
    col = mix(vec3(.80,.70,.57), vec3(.62,.51,.41), smoothstep(.35, .0, abs(x - .42)) * .55 + n2 * .16 + .12);
  } else if (type == 1) {
    vec2 k = abs(q) / h; float r = pow(pow(k.x, 4.) + pow(k.y, 4.), .25);
    a = smoothstep(1., .72, r + n * .16) * .88; col = mix(vec3(.80,.71,.59), vec3(.67,.57,.47), .4 + n * .5 + n2 * .25);
  } else if (type == 2) {
    // one strip field through the year: ploughed, sprouting, green, gold, stubble
    a = smoothstep(-.2, soft, edge) * .95;
    float warm = vB.x + (seed - .5) * 5., rising = vB.y; vec3 soil = mix(vec3(.545,.425,.330), vec3(.66,.545,.43), sat(1. - vC.y * 1.6));
    float up = smoothstep(3., 11., warm), ripe = smoothstep(15., 21., warm + (rising < 0. ? 5. : 0.)), cut = (1. - smoothstep(7., 13., warm)) * step(rising, -.02);
    vec3 green = mix(vec3(.445,.525,.285), vec3(.575,.585,.355), fract(seed * 7.)), gold = mix(vec3(.875,.715,.375), vec3(.815,.625,.345), fract(seed * 5.));
    vec3 crop = mix(green, gold, ripe); crop = mix(crop, vec3(.74,.62,.42), cut);
    if (fract(seed * 37.) < .16) crop = mix(vec3(.60,.63,.40), vec3(.70,.62,.42), ripe);                                                     // fallow
    float cover = max(up, cut) * (.55 + .45 * vC.x); col = mix(soil, crop, cover * .92);
    float period = 1.6, wide = smoothstep(period * .55, period * .18, px), r = sin(q.y / period * 6.2832);
    float coarse = sin(q.y / 6.4 * 6.2832) * smoothstep(3.2, 1.2, px);
    col *= 1. + r * .13 * wide + coarse * .035 + n * .10 + n2 * .06;
    N = normalize(vD); col = mix(col, soil * .92, smoothstep(2.2, .4, min(e.x, e.y)) * .45);
    // a ragged hedge or a baulk between the strips
    col = mix(col, vec3(.42,.47,.30), smoothstep(1.3, .5, e.y + n * .9) * step(.45, fract(seed * 17.)) * smoothstep(2.4, .8, px) * .8);
    a *= mix(1., .55, vI.w);
  } else if (type == 3) {
    float r = length(q / h) + n * .10 + n2 * .03; a = smoothstep(1., .93, r);
    float steps = 4., z = floor(r * steps) / steps, rim = fract(r * steps);
    col = mix(vec3(.36,.30,.28), vec3(.70,.60,.51), z + .12) * (1. - .30 * smoothstep(.72, 1., rim)) * (1. + .16 * smoothstep(.2, .0, rim)); col *= 1. + n2 * .2;
    // the wall towards the lamp lies in shadow
    col *= .84 + .32 * sat(.5 - .5 * dot(normalize(q + 1e-4), normalize(vec2(-1., -1.))) * (1. - r * .4));
    col = mix(col, vec3(.30,.40,.42), smoothstep(.24, .16, r) * smoothstep(.2, .5, vC.y));
  } else { a = smoothstep(0., 4., edge) * .5; col = vec3(.55,.62,.38); }
  float white = smoothstep(.40, .60, vB.z + n * .07 + n2 * .03); if (type == 0) white *= .55; if (type == 1) white *= .7;
  col = mix(col, vec3(.935,.940,.945), white * .92);
  col = mix(col, vec3(.42,.46,.32), vI.w * .55); col = mix(col, vec3(.16,.13,.13), vC.w * .4);
  gl_FragColor = vec4(haze(light(col, N, vD, 1.), vRel, vD, 1.), a * vI.z);
}`;

/** Smoke from chimneys: each instance is one chimney with a string of puffs. */
export const SMOKE_VERT = `${FIELD_GLSL}${GROUND_GLSL}${SITE_GLSL}
in vec4 aA, aB, aC; in vec4 aV;       // aV: chimney x y z in the building, strength (> 1: a furnace)
out vec2 vQ; out float vA; flat out vec3 vD, vC; out vec3 vRel;
void main() {
  Town t = town(aA.w); vec2 st = standing(t, aB.z, aB.w, aC.x); float hot = aV.w > 1. ? 1. : t.a.w, vis = st.x * (1. - st.y) * kept(t, aC.y) * hot;
  if (vis <= .01 || t.K <= 0.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float n = position.z, big = aV.w, ph = fract(n / 12. + uTime * (.040 + .015 * aC.x) + aC.x * 7.), w = 1. - ph;
  float cy = cos(aA.z), sy = sin(aA.z); vec3 v = aV.xyz * vec3(aB.x, aB.y, aB.x); v.xz = vec2(cy * v.x + sy * v.z, -sy * v.x + cy * v.z);
  float rise = (ph + .35 * ph * w) * (9. + 13. * big) , drift = ph * ph * (13. + 16. * big);
  vec2 wob = vec2(sin(ph * 7. + aC.x * 30. + uTime * .3), cos(ph * 5. + aC.x * 50.)) * ph * 1.8;
  vec3 at = stand(t, aA.xy * t.K, 0.) + (t.X * (v.x + t.d.x * drift + wob.x) + t.Z * (v.z + t.d.y * drift + wob.y) + t.Y * (v.y + rise)) * (t.q * t.K * M);
  float size = (.55 + ph * (1.5 + 1.9 * big)) * mix(.75, 1.2, big * .5) * t.q * t.K * M, r = n + aC.x * 20.; mat2 turn = mat2(cos(r), sin(r), -sin(r), cos(r));
  vec2 q = turn * position.xy; vec3 R = vec3(viewMatrix[0].x, viewMatrix[1].x, viewMatrix[2].x), U = vec3(viewMatrix[0].y, viewMatrix[1].y, viewMatrix[2].y);
  vec3 rel = at + (R * q.x + U * q.y) * size;
  vQ = position.xy; vRel = rel; vD = t.Y; vA = smoothstep(0., .03, ph) * w * vis * mix(.66, .90, sat(big - 1.));
  vC = mix(vec3(.83,.81,.79), vec3(.36,.33,.34), sat((big - 1.) * .75 + t.d.z * .4));
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const SMOKE_FRAG = `precision highp float; ${GROUND_GLSL.slice(GROUND_GLSL.indexOf('float sat'))}${LIGHT_GLSL}
in vec2 vQ; in float vA; flat in vec3 vD, vC; in vec3 vRel;
void main() { float r = length(vQ), a = smoothstep(1., .25, r); if (a * vA < .004) discard; vec3 N = normalize(vD * .7 - uRight * .4 + uUp * .3 + (uRight * vQ.x + uUp * vQ.y) * .7); gl_FragColor = vec4(haze(light(vC, N, vD, 1.), vRel, vD, 1.), a * vA); }`;

/** Lamplight spilling out of houses after dark. */
export const GLOW_VERT = `${FIELD_GLSL}${GROUND_GLSL}${SITE_GLSL}${LIGHT_GLSL}
in vec4 aA, aB, aC; out vec2 vQ; out vec3 vC;
void main() {
  Town t = town(aA.w); vec2 st = standing(t, aB.z, aB.w, aC.x);
  float fire = step(3.5, aB.z) * step(aB.z, 4.5), dark = 1. - dayAt(t.Y), a = st.x * (1. - st.y) * kept(t, aC.y) * dark * max(t.folk.w * step(fract(aC.x * 61.), .8), fire * 1.3);
  if (a <= .01 || t.K <= 0. || aC.w <= 2.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float s = (8.5 + 9. * fire + aC.z) * (.92 + .08 * sin(uTime * (2. + aC.x * 3.) + aC.x * 40.));
  vec2 xz = aA.xy + position.xy * s * 2. * t.q + vec2(sin(aA.z), cos(aA.z)) * 3. * t.q;
  vec3 rel = stand(t, xz * t.K, .3) * .997; vQ = position.xy * 2.; vC = mix(vec3(1.,.50,.18), vec3(1.,.72,.38), t.a.z * (1. - fire)) * a * mix(.62, 1.5, smoothstep(1.5, 10., t.K));
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * (rel * lift(rel)), 1.);
}`;
export const GLOW_FRAG = `precision highp float; in vec2 vQ; in vec3 vC; void main() { float r = sat(1. - length(vQ)); gl_FragColor = vec4(vC * r * r, 1.); }`.replace('in vec2 vQ', 'float sat(float x) { return clamp(x, 0., 1.); } in vec2 vQ');

/** Woods and wayside plants: scattered on a lattice that thins out as you rise. */
export const TREE_VERT = `${FIELD_GLSL}${GROUND_GLSL}${SITE_GLSL}
in vec4 aT, aU; in vec4 aPart;     // offset from the window's anchor (unit sphere), seed | nearest town slot or -1, metres to it, stays (0/1), yaw
uniform vec3 uAt, uFocus; uniform float uScale, uThin, uReach, uWild, uFade, uK; uniform vec2 uTemp, uSnowR;
out vec3 vRel, vN, vD, vCol; out float vY; flat out vec2 vW;
void main() {
  vec3 rel0 = uAt + aT.xyz, d = normalize(cameraPosition + rel0); float seed = aT.w, stays = step(0., aU.z);
  vec4 F1 = field(1, d), F0 = field(0, d); float forest = F1.r;
  float want = uWild > .5 ? .22 + .55 * F0.a * smoothstep(-6., 6., mix(uTemp.x, uTemp.y, F0.r)) - forest * .1 : max(smoothstep(.02, .66, forest) * 1.08, .18 + .075 * smoothstep(.25, .6, F0.a) - .18 * step(F0.a, .25));
  float vis = smoothstep(0., .18, want - fract(seed * 7.31)) * (stays > .5 ? 1. : 1. - smoothstep(seed * .65, seed * .65 + .35, uThin));
  float away = length(rel0 - uFocus) / uReach; vis *= smoothstep(1., .72 , away + seed * .12) * uFade;
  if (aU.x > -.5) { Town t = town(aU.x); float edge = (t.b.w + (uWild > .5 ? -10. : 34.) + seed * 40.) * t.K; vis *= smoothstep(edge * .92, edge * 1.08, aU.y); }
  vis *= smoothstep(uK * .95, uK * 1.25, abs(aU.z));                                    // not in the river
  float m = metresAt(d);
#ifdef BAKED
  vis *= smoothstep(3., 9., shoreAt(d));
#else
  vis *= smoothstep(6., 16., m);
#endif
  if (vis <= .01) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float s = uScale * vis * (.72 + .5 * fract(seed * 3.7)), c = cos(aU.w), n = sin(aU.w);
  vec3 p = position; p.y *= .85 + .4 * fract(seed * 5.3); p.xz += vec2(sin(uTime * 1.1 + seed * 40.), cos(uTime * .9 + seed * 30.)) * p.y * p.y * .0035; 
  p.xz = mat2(c, -n, n, c) * p.xz; vec3 nn = normal; nn.xz = mat2(c, -n, n, c) * nn.xz;
  vec3 X = normalize(vec3(-d.y, d.x, 1e-6)), Z = cross(X, d);
  vec3 rel = rel0 + d * (max(m, 0.) * RELIEF * M) + (X * p.x + d * p.y + Z * p.z) * (s * M);
  float temp = mix(uTemp.x, uTemp.y, F0.r), leaf = step(8.5, aPart.x) * step(aPart.x, 9.5);
  // the globe's own leaf colours, so woods keep their hue on the way down
  vec3 col = mix(vec3(.345,.465,.315), vec3(.560,.590,.340), fract(seed * 11.)); col *= .9 + .22 * fract(seed * 31.);
#ifdef CONIFER
  col = mix(vec3(.235,.355,.290), vec3(.33,.42,.30), fract(seed * 11.)); col = mix(col, vec3(.36,.38,.36), smoothstep(-8., -25., temp) * .6);
#else
  col = mix(col, mix(vec3(.76,.50,.24), vec3(.70,.36,.22), fract(seed * 17.)), smoothstep(11., 5., temp) * smoothstep(-6., 2., temp) * .85);
  col = mix(col, vec3(.440,.405,.370), smoothstep(1., -8., temp) * .85);
  if (leaf > .5 && uWild < .5) { rel = mix(rel, rel0 + d * (max(m, 0.) * RELIEF * M + 3.6 * s * M), smoothstep(1., -8., temp) * .22); }
#endif
  if (uWild > .5) col = mix(mix(vec3(.80,.68,.42), vec3(.56,.62,.34), smoothstep(.15, .5, F0.a)), vec3(.62,.54,.42), smoothstep(6., -4., temp));
  if (leaf < .5) col = aPart.x < 4. ? vec3(.62,.58,.55) : vec3(.40,.32,.26);
  col = mix(col, vec3(.22,.19,.18), smoothstep(.35, .8, F1.a) * .6); col = mix(col, vec3(.50,.43,.33), smoothstep(.3, .8, F1.b) * .5);
  vRel = rel; vN = X * nn.x + d * nn.y + Z * nn.z; vD = d; vCol = col; vY = position.y; vW = vec2(F0.g, seed);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const TREE_FRAG = `precision highp float; ${GROUND_GLSL.slice(GROUND_GLSL.indexOf('float sat'))}${LIGHT_GLSL}
in vec3 vRel, vN, vD, vCol; in float vY; flat in vec2 vW; uniform float uTall;
void main() { vec3 N = normalize(vN); float up = dot(N, vD); vec3 col = mix(vCol, vec3(.940,.945,.950), smoothstep(.42, .62, vW.x + (vW.y - .5) * .08) * smoothstep(.05, .6, up) * .9);
  col *= .9 + .22 * smoothstep(0., 1., up); gl_FragColor = vec4(haze(light(col, N, vD, mix(.66, 1.05, sat(vY / uTall))), vRel, vD, .4), 1.); }`;
export const TREE_SHADE_VERT = TREE_VERT.replace('in vec4 aPart;', 'const vec4 aPart = vec4(0.);').replace('out vec3 vRel, vN, vD, vCol; out float vY; flat out vec2 vW;', `${LIGHT_GLSL} out vec2 vQ; out float vA;`)
  .replace(/float s = uScale[\s\S]*$/, `float s = uScale * vis * (.72 + .5 * fract(seed * 3.7)); vec3 X = normalize(vec3(-d.y, d.x, 1e-6)), Z = cross(X, d), L = lampDir(d);
  vec2 to = -vec2(dot(L, X), dot(L, Z)) / max(dot(L, d), .35), e = normalize(to + 1e-5); vec2 q = vec2(mix(-2.6, 7., position.x + .5), position.y * 5.4);
  vQ = vec2((position.x) * 2., position.y * 2.); vA = (.08 + .27 * dayAt(d)) * vis; q = e * q.x + vec2(-e.y, e.x) * q.y;
  vec3 rel = (rel0 + (X * q.x + Z * q.y) * (s * M) + d * (max(m, 0.) * RELIEF * M)) * .9988;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`);
export const TREE_SHADE_FRAG = `precision highp float; in vec2 vQ; in float vA; void main() { float a = smoothstep(1., .25, length(vQ)); gl_FragColor = vec4(.09, .08, .11, a * vA); }`;

/** Ribbons along threads given as unit vectors split into a coarse and a fine float. */
export const STRIP_GLSL = `${FIELD_GLSL}${GROUND_GLSL}
in vec3 aLo, aAcross; in vec4 aS;     // position = the coarse part | side -1..1, km along, half width m or weight, more
uniform vec3 uEyeHi, uEyeLo; uniform float uTime;
vec3 onSphere() { return (position - uEyeHi) + (aLo - uEyeLo); }`;
export const RIVER_VERT = `${STRIP_GLSL}
uniform float uK, uCell; out vec3 vRel; out vec4 vV; flat out vec3 vD0; out vec3 vD; out vec4 vF; out float vWide;
void main() {
  float half0 = aS.z, cap = .42 * uCell / (2. * half0 + 260.), k = pow(pow(uK, -4.) + pow(cap, -4.), -.25), wide = half0 * k;
  vec3 d = normalize(position); float m = max(metresAt(d), 0.);
  vec3 rel = (onSphere() + aAcross * (aS.x * (wide * 1.35 + 1.2 * k) * M) + d * (m * RELIEF * M + .02 * M)); rel *= .9968 - 1.2 * M / max(length(rel), 6. * M);
  vRel = rel; vD = d; vD0 = d; float side = floor(aS.w * .5); vV = vec4(aS.x * 1.35, aS.y, (aS.w - side * 2.) * (1. - side / 16. * smoothstep(1.7, 3.2, uK)), k); vF = field(0, d); vWide = wide;
#ifdef BAKED
  vV.z *= smoothstep(-70., -4., shoreAt(d));                                            // past the painted shore it is sea
#endif
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const RIVER_FRAG = `precision highp float; ${NOISE_GLSL}${GROUND_GLSL.slice(GROUND_GLSL.indexOf('float sat'))}${LIGHT_GLSL}
uniform float uTime, uPxM, uShow; in vec3 vRel; in vec4 vV; in vec3 vD; in vec4 vF; in float vWide;
void main() {
  float x = abs(vV.x), px = length(vRel) * uPxM / vWide, k = exp2(floor(log2(max(vV.w, 1.)) + .5)), s = vV.y * 1000. / k;
  float across = vV.x * vWide / k, n = noise(vec3(s * .02, across * .06, 3.)).w, n2 = noise(vec3(s * .11, across * .23, 7.)).w;
  float shore = x + n * .16 + n2 * .05, water = smoothstep(1. + px, 1. - px - .03, shore), bank = smoothstep(1.35, 1.02, shore + n2 * .1);
  float t = uTime * 1.4; float w1 = noise(vec3(s * .045 - t * .10, across * .20, 1.)).w, w2 = noise(vec3(s * .12 - t * .22, across * .55, uTime * .05)).w;
  vec3 deep = vec3(.290,.470,.505), shoal = vec3(.530,.685,.660), col = mix(shoal, deep, smoothstep(1., .35, shore));
  col += (w1 * .10 + w2 * .08) * smoothstep(3., .3, px * vWide / k); col = mix(col, vec3(.90,.93,.91), smoothstep(.30, .55, w2 + w1 * .5) * .35 * smoothstep(1., .3, px * vWide / k));
  float ice = smoothstep(.30, .62, vF.b + n * .1); vec3 iceC = mix(vec3(.80,.865,.885), vec3(.95,.96,.96), .5 + n2 * .7); iceC *= 1. - .12 * smoothstep(.05, .0, abs(noise(vec3(s * .05, across * .09, 9.)).w));
  col = mix(col, iceC, ice);
  vec3 mud = mix(vec3(.72,.62,.49), vec3(.56,.50,.37), sat(.5 + n2)); mud = mix(mud, vec3(.93,.94,.945), smoothstep(.40, .60, vF.g));
  vec3 c = light(mix(mud, col, water), vD, vD, 1.);
  vec3 H = normalize(uSunDir + normalize(-vRel)), N = normalize(vD + vec3(w1, w2, -w1) * .10); c += pow(sat(dot(N, H)), 60.) * .28 * water * (1. - ice) * dayAt(vD) * vec3(1.,.93,.8);
  gl_FragColor = vec4(haze(c, vRel, vD, 1.), max(water, bank * .75) * uShow * vV.z);
}`;
