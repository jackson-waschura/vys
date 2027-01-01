// Towns and woods: what stands up in true metres, and what is painted flat into the ground cloth (paint.js). Everything
// is placed in the vertex shader from small numbers around an anchor, so it is steady at any distance. Heights come from the
// land module with the things themselves: no shader here knows a formula for the ground.
import { RELIEF, M } from '../grid.js';
import { FIELD_GLSL } from '../textures.js';
import { NOISE_GLSL, LIGHT_GLSL, GROUND_LIGHT_GLSL, REMAP_GLSL, SNOW_GLSL } from './globe-common.js';
import { CLOTH_GLSL } from '../paint.js';
import { FADE_GLSL } from './fade.js';
import { ASIDE_GLSL } from '../aside.js';
import { SEASON_GLSL, PHASE_GLSL } from './season.js';
import { CARDS_GLSL, TURNS, RISES, BROAD, FIR } from '../cards.js';
import { FRAG as GROUND } from './globe-surface.js';

const f = x => x.toExponential(9);
const MATH = /* glsl */`
#define M ${f(M)}
#define RELIEF ${f(RELIEF)}
float sat(float x) { return clamp(x, 0., 1.); }
float hash1(float x) { return fract(sin(x * 12.9898) * 43758.5453); }
float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }`, VMATH = MATH;
/** Colours that a thing keeps whether it stands or is painted. */
const COLOURS = /* glsl */`
vec3 roofOf(float seed, float wealth, vec3 folk) {
  vec3 thatch = mix(vec3(.74,.61,.40), vec3(.62,.50,.34), fract(seed * 13.)), dyed = folk * mix(.88, 1.16, fract(seed * 23.));
  return mix(mix(thatch, dyed, .28), mix(dyed, vec3(dot(dyed, vec3(.33))), .10), step(fract(seed * 29.), .30 + wealth * .75));
}
const vec3 SNOW = vec3(.940,.945,.950), EARTH = vec3(.705,.603,.468);`;

/** How much snow lies in the country round a place (for snowShare): by the very sum with which the globe whitens its ground (pack in globe-surface.js), without what single slopes add. Never
 *  by the byte of the cell alone: at the edge of the snow the ground was white and all that stood on it was in full summer. d: where, up: metres above the sea. Needs FIELD_GLSL and NOISE_GLSL. */
const part = (from, otherwise) => from.exec(GROUND)?.[1] ?? otherwise,                    // how far aside of a spot its weather is read is taken from the ground's own shader, word for word: with other words the snow would end elsewhere
  WOBBLE = part(/\n\s*(vec3 wob = [^]*?)vec3 fd =/, 'vec3 wob = vec3(0.);'), COLD = part(/vec4 cold = winter\((.+?)\); float temp/, 'd');
const WHITE_GLSL = /* glsl */`
uniform sampler2DArray uCover; uniform vec2 uTemp;
float whiteAt(vec3 d, float up) {
  float cell = 1.5708 / uN; ${WOBBLE}
  vec4 cold = textureLod(uCover, faceUV(${COLD}) + vec3(0., 0., 6.), 0.) * vec4(1.25, 1., 8000., 1.); float away = up - cold.b, tloc = mix(uTemp.x, uTemp.y, field(0, normalize(d + wob * cell)).r) - away * .0065;
  return max(0., cold.r + (away > 0. ? min(away * .00034, .30) * smoothstep(3.5, -2., tloc) : max(away * .00030, -.15) * smoothstep(-9., 1., tloc)) + noise(d / cell * 1.7 + 9.).w * .05 * smoothstep(0., .08, cold.r));
}`;
export const WHITE = `${FIELD_GLSL}${NOISE_GLSL}${WHITE_GLSL}\n`;

/** One row per town in uSite; see `state()` in layers/region.js for the columns. */
const SITE_GLSL = /* glsl */`
uniform highp sampler2D uSite; uniform float uTime;${ASIDE_GLSL}
struct Town { vec3 at, X, Y, Z, hi, lo; float show, up, worn; vec4 n0, n1, folk, a, b, c, d; };
Town town(float slot) {
  int s = int(slot + .5); Town t; slotOf = float(s);
  vec4 v = texelFetch(uSite, ivec2(0, s), 0); t.at = v.xyz; t.show = v.w;
  v = texelFetch(uSite, ivec2(1, s), 0); t.X = v.xyz; t.up = v.w;
  v = texelFetch(uSite, ivec2(2, s), 0); t.Y = v.xyz; t.worn = v.w; t.Z = cross(t.X, t.Y);
  t.n0 = texelFetch(uSite, ivec2(3, s), 0); t.n1 = texelFetch(uSite, ivec2(4, s), 0); t.folk = texelFetch(uSite, ivec2(5, s), 0);
  t.a = texelFetch(uSite, ivec2(6, s), 0); t.b = texelFetch(uSite, ivec2(7, s), 0); t.c = texelFetch(uSite, ivec2(8, s), 0); t.d = texelFetch(uSite, ivec2(9, s), 0);
  t.hi = texelFetch(uSite, ivec2(10, s), 0).xyz; t.lo = texelFetch(uSite, ivec2(11, s), 0).xyz;
  return t;
}
// a: peak share, ruin age 0..1, wealth 0..1, smoke   b: temp C, trend, -, radius m   c: fed, moist, damage, burnt   d: wind x, z, ash, -
float countOf(Town t, float cat) { int c = int(cat + .1); return c < 4 ? t.n0[c] : t.n1[c - 4]; }
/** x, z metres from the seat, up metres above the seat's ground, h metres above that, relative to the eye. */
vec3 stand(Town t, vec2 xz, float up, float h) { vec3 o = (t.X * xz.x + t.Z * xz.y) * M; float c = dot(o, o) * .5; return t.at + o * (1. - c) + t.Y * ((up * RELIEF + h) * M - c); }
#ifdef WHITE
/** The snow at a spot of the town, up metres above its seat: asked there and not at the seat, for the edge of the snow may run through a town, and trees and ground ask it where they are. */
float snowAt(Town t, vec2 xz, float up) { return whiteAt(normalize(t.Y + (t.X * xz.x + t.Z * xz.y) * M), t.up + up); }
#endif
/** x: how much of it stands (0..1), y: how much of a ruin it is. */
vec2 standing(Town t, float cat, float idx, float seed) {
  float n = countOf(t, cat), alive = sat(n - idx) * idleOf(cat, idx), was = sat(n * t.a.x - idx);
  float hurt = step(fract(seed * 17.3), t.c.z) * alive;
  float ruin = max(was * (1. - alive), hurt);
  if (fract(cat) > .1) return vec2(alive * (1. - hurt), 0.);
  return vec2(max(alive, was * (1. - t.a.y * .55)), ruin);
}
/** Where a town's spot lies in the ground cloth. */
vec4 lie(Town t, vec2 xz) { return onCloth((t.hi - uCHi) + (t.lo - uCLo) + (t.X * xz.x + t.Z * xz.y) * M); }
/** Metres from the eye. */
float away(Town t, vec2 xz) { return length(t.at + (t.X * xz.x + t.Z * xz.y) * M) / M; }`.replace('/** Where a town', '#ifdef CLOTH\n/** Where a town').replace('/** Metres from the eye', '#endif\n/** Metres from the eye');

const BUILD_ATTR = /* glsl */`
in vec4 aA, aB, aC;           // x z yaw slot | size height category index | seed up foot tall (tall < 0: stretch along x)
in vec4 aPart;`;
/** What stands low by the water (a mill fallen in, a weir) came out of the ground at once on the way down: from some hundred metres on the ground is drawn too coarsely
 *  for the bed of a stream, and lies up to three and a half metres above it. So these are drawn nearer to the eye by as much as that, with growing distance, and a hair more, as the river is:
 *  that changes neither their place nor their size in the picture, only what they are hidden by. rel: from the eye. */
const BY_WATER = /* glsl */`
vec3 clearOfBank(vec3 rel) { float d = length(rel) / M; return rel * (1. - (min(.012 * max(d - 150., 0.), 3. + .001 * d) + .0015 * d) / max(d, 1.)); }`;

export const BUILD_VERT = `#define WHITE
${WHITE}${VMATH}${SITE_GLSL}${BUILD_ATTR}${BY_WATER}
out vec3 vRel, vN, vD, vObj; flat out vec3 vFolk; flat out vec4 vS, vT; out vec4 vP; flat out float vPart; flat out float vFade; uniform float uStand;     // uStand: metres from the eye where houses are but paint
void main() {
  Town t = town(aA.w);
  vec2 st = standing(t, aB.z, aB.w, aC.x);
  float vis = st.x; vFade = (1. - smoothstep(uStand * .64, uStand, away(t, aA.xy))) * t.show * (1. - goneOf(aB.z, aB.w));                 // a house between the eye and what it looks at goes as a whole
  if (vis <= .002 || vFade <= 0.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float part = aPart.x, pivot = aPart.w; vec3 p = position, n = normal;
  if (pivot > 0.) {
    float run = (1. - st.y) * (part < 6.5 && part > 5.5 ? smoothstep(-3., 2., t.b.x) : 1.);                                        // wheels freeze in
    float a = uTime * (part < 6.5 ? .75 : .85 + aC.x * .5) * run + aC.x * 6.28, c = cos(a), s = sin(a);
    if (part > 5.5 && part < 6.5) { p.yz = vec2(pivot, 0.) + mat2(c, s, -s, c) * (p.yz - vec2(pivot, 0.)); n.yz = mat2(c, s, -s, c) * n.yz; }
    else { p.xy = vec2(0., pivot) + mat2(c, s, -s, c) * (p.xy - vec2(0., pivot)); n.xy = mat2(c, s, -s, c) * n.xy; }
  }
  if (part > 4.5 && part < 5.5) { float w = p.x - 6.95; p.z += sin(uTime * 3.1 + w * 1.5 + aC.x * 9.) * w * .13; p.y -= w * w * .02; }
  // a ruin is a shape of its own (fallen() in props.js), drawn where the house has come down: while it falls the house sinks into the heap that grows
#ifdef RUIN
  if (st.y <= .01) { gl_Position = vec4(2., 2., 2., 1.); return; } p.y *= st.y * mix(.4, 1., vis);
#else
  if (fract(aB.z) > .02 && fract(aB.z) < .08) st.y = 0.;          // a weir or a heap of spoil does not fall in: it has no ruin, and water ran over a weir that was not there
  if (st.y >= .99) { gl_Position = vec4(2., 2., 2., 1.); return; } p.y *= 1. - st.y;
  // going up: walls first, then the roof settles on them
  float g = st.y > .5 ? 1. : vis; p.y *= mix(.08, 1., smoothstep(0., .8, g)); p.xz *= mix(.55, 1., smoothstep(0., .5, vis));
#endif
  if (aC.w < 0.) { float far = abs(p.x); if (far > .5) p.x = sign(p.x) * (aB.x * .5 + far - 5.); else { p.x *= aB.x; n = normalize(vec3(n.x / aB.x, n.yz)); } } else p.xz *= aB.x;
  p.y *= aB.y; float high = p.y;
  if (position.y < .02 && part < 3.5 && aC.w > 0. && pivot <= 0.) p.y -= .12 * aC.z * aB.x * RELIEF;                                 // the footing goes down to the ground on a slope
  float cy = cos(aA.z), sy = sin(aA.z); mat2 yaw = mat2(cy, -sy, sy, cy);
  p.xz = yaw * p.xz; n.xz = yaw * n.xz;
  vec3 up = t.Y, rel = stand(t, aA.xy, aC.y, 0.) + (t.X * p.x + t.Z * p.z + up * p.y) * M;
  vRel = rel; vN = t.X * n.x + t.Z * n.z + up * n.y; vD = up; vObj = position; vFolk = t.folk.rgb;
  vPart = part; vP = vec4(aPart.yz, high, n.y);
  vS = vec4(aC.x, st.y, t.folk.w, snowAt(t, aA.xy, aC.y)); vT = vec4(t.a.z, t.c.w, t.b.x, t.a.y);
#ifndef RUIN
  vS.y = 0.;          // what still stands is no ruin yet
#endif
  if (int(aB.z + .1) == 2) rel = clearOfBank(rel);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;

export const BUILD_FRAG = `precision highp float;
${MATH}${LIGHT_GLSL}${GROUND_LIGHT_GLSL}${COLOURS}${FADE_GLSL}
uniform float uTime, uPxM, uAlone;
in vec3 vRel, vN, vD, vObj; flat in vec3 vFolk; flat in vec4 vS, vT; in vec4 vP; flat in float vPart;
#ifdef FADES
flat in float vFade;
#endif
void main() {
  float there = 1.;
#ifdef FADES
  there = thinned(vFade);
#endif
  if (vPart > 15.5 && vPart < 16.5) {                     // a road over a bridge and its ramps: as layers/flows.js draws it, whose road goes on where this ends. Colours as in ROAD_FRAG there
    float y = abs(vP.x), h = vFolk.y, fm = length(vRel) * uPxM, close = smoothstep(1.6, .5, fm), use = vFolk.x, wob = .15 * sin(vP.y * 1.3 + vP.x) + .09 * sin(vP.y * 3.1 - vP.x * 2.3);
#ifdef FADES
    if (vP.y < 40.) there = min(there, thinned(vFade * smoothstep(h + .45 + fm * .5, h - .55 - fm * .5, y + wob) * smoothstep(0., 3., vP.y + wob * 2.)));                  // soft at its sides and where it ends, as the road is
#endif
    if (uAlone > .5) { gl_FragColor = vec4(vec3(1.), there); return; }
    vec3 c = mix(vec3(.64,.53,.385), vec3(.72,.62,.475), use); if (vP.y < 40.) c = mix(c, vec3(.50,.42,.29), .45 * close * smoothstep(h - .95, h - .25, y)); c *= 1. - .17 * smoothstep(.42, .10, abs(y - 1.2)) * close;
    c = mix(c, vec3(.53,.52,.36), smoothstep(.55, .1, y) * (1. - use) * close * .45); c = mix(c, vec3(.90,.91,.92), smoothstep(.10, .32, vS.w) * .7); gl_FragColor = vec4(haze(groundLight(c, vD, vRel, smoothstep(.10, .32, vS.w), fm), vRel, vD, 1.), there); return;
  }
  if (uAlone > .5) { gl_FragColor = vec4(vec3(1.), there); return; }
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
    col = roofOf(seed, wealth, vFolk);
    float rows = fract(vP.y * 1.45), tile = fract(vP.x * 1.2 + floor(vP.y * 1.45) * .5);
    col *= 1. - near * (.20 * smoothstep(.25, .0, rows) + .10 * smoothstep(.12, .0, tile));
    col *= .93 + .14 * hash2(floor(vec2(vP.x * 1.2 + floor(vP.y * 1.45) * .5, vP.y * 1.45)) + seed * 10.) * near;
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
  else if (part == 15) col = vec3(.65,.535,.39) * (.97 + .06 * hash2(floor(vP.xy * 3.)) * near);
  else if (part == 17) { float k = floor(vP.y * 3.2), e = abs(fract(vP.y * 3.2) - .5); col = timber * (1.16 + .26 * (hash1(k + seed * 7.) - .5) * near) * (1. - .34 * near * smoothstep(.40, .5, e)); }
  else if (part == 13) col = mix(vec3(.55,.47,.42), vec3(.42,.38,.39), hash2(floor(vObj.xz * 2.)));
  else col = mix(vec3(.72,.55,.33), vFolk, step(.5, fract(seed * 41.)) * .7);
  if (part != 4 && part != 8) {
    // a little snow shows more on a smooth roof than on rough grass, here thicker and there thinner, or it is taken for a paler dye
    float white = pow(smoothstep(.10, .32, vS.w + (fract(seed * 19.) - .5) * .05), .6), thick = sin(vObj.x * .62 + seed * 40.) * sin(vObj.z * .55 + vObj.y * .4 + seed * 17.);
    white = sat(white + thick * white * (1. - white)) * smoothstep(.12, .55, vP.w) * smoothstep(.0, .5, vP.z);
    col = mix(col, vec3(.940,.945,.950), white * (part == 1 ? .86 : .85));
    col = mix(col, vec3(.40,.41,.32) * (.85 + .3 * hash2(floor(vObj.xz * 1.3))), ruin * (.10 + .65 * vT.w) * mix(.5, 1., smoothstep(-.2, .8, vP.w)));          // moss and dust come with the years
    col *= 1. - ruin * .10;
  }
  col = mix(col, vec3(.13,.11,.11), vT.y * (.45 + .5 * step(fract(seed * 31.), .7)));
  // a town seen from high above is a warm patch by day and a pool of light by night, not a scatter of dark specks
  float far = smoothstep(3., 26., length(vRel) * uPxM);
  vec3 c = light(mix(col, col * 1.12 + .03, far), mix(N, vD, far * .6), vD, mix(ao, 1., far));
  c += (vec3(1.,.50,.19) * (.045 * (1. - smoothstep(0., 7., vP.z)) + .018) + vec3(1.,.60,.27) * (.14 + .30 * fract(seed * 23.)) * far) * vS.z * dark * (1. - ruin);
  c += emit * mix(.10, 1., dark);
  gl_FragColor = vec4(haze(c, vRel, vD, .4), there);
}`;



/** A bridge with its ramps, or a landing: a mesh of its own, metres from its anchor along the axes uX (over the water), up and uZ. aPart as in props.js. */
export const SPAN_VERT = `${VMATH}
in vec4 aPart; uniform vec3 uAt, uX, uY, uZ, uDye; uniform vec4 uKind; uniform float uStand;            // uKind: seed, wealth, snow, warmth
out vec3 vRel, vN, vD, vObj; flat out vec3 vFolk; flat out vec4 vS, vT; out vec4 vP; flat out float vPart; flat out float vFade;
void main() {
  vec3 o = (uX * position.x + uZ * position.z) * M; float c = dot(o, o) * .5; vRel = uAt + o * (1. - c) + uY * (position.y * M - c); if (aPart.x > 15.5 && aPart.x < 16.5) vRel *= 1. - .0018 - .08 * M / max(length(vRel), 4. * M);          // a road lies a hair nearer to the eye than the ground, as all roads do
  vFade = 1. - smoothstep(uStand * .8, uStand * 1.25, length(uAt) / M);
  vN = uX * normal.x + uY * normal.y + uZ * normal.z; vD = uY; vObj = position; vFolk = uDye; vPart = aPart.x; vP = vec4(aPart.yz, 3., normal.y); vS = vec4(uKind.x, 0., 0., uKind.z); vT = vec4(uKind.y, 0., uKind.w, 0.);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * vRel, 1.);
}`;

// ---- the ground cloth ------------------------------------------------------------------------------------------------------
const CLOTH = `#define CLOTH\n${VMATH}${CLOTH_GLSL}${SITE_GLSL}`;
/** The end of every painter's fragment shader: strength multiplied in; white when the probe asks for this kind alone. */
const LAY = 'uniform float uOnly; void lay(vec3 c, float a) { gl_FragColor = vec4(uOnly > -.5 ? vec3(1.) : c, 1.) * a; }';

/** Yards, squares, fields, pits, and the worn ground under a whole town. */
export const PAINT_VERT = `#define WHITE
${WHITE}${CLOTH}${PHASE_GLSL}
/** Where the year stands for one strip, -pi .. pi: 0 at the height of summer. Near the equator, where there are no seasons, every strip has a year of its own. */
float phaseAt(float z, float seed) { float p = uPhase + (z < 0. ? 3.14159 : 0.) + (fract(seed * 53.) - .5) * mix(6.2832, .55, sat(abs(z) * 5. - .2)); return mod(p + 3.14159, 6.28318) - 3.14159; }
in vec4 aA, aB, aC;           // x z yaw slot | length width category index | seed until type kind
out vec2 vQ; flat out vec3 vFolk; flat out vec4 vI, vB, vC; flat out vec2 vSize; flat out float vPx;
void main() {
  Town t = town(aA.w); float type = aC.z, n = countOf(t, aB.z), alive = sat(n - aB.w), was = sat(n * t.a.x - aB.w);
  float vis = max(alive, was * (1. - t.a.y)) * t.show * (1. - sat(t.n0.x - aC.y)), room = 1.;
  vec2 size = aB.xy; if (type > 4.5 && type < 5.5) { size = vec2(t.b.w * 3.4 + 60.); vis = t.worn * t.show * smoothstep(.04, .30, field(1, t.Y).r); room = 1.45; } if (uOnly > -.5 && abs(uOnly - aC.w) > .1) vis = 0.;
  if (vis <= .003) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float cy = cos(aA.z), sy = sin(aA.z); vec2 q = position.xy * (size * room + uTexel * 2.);          // room: its rim wanders; where the square ended first the clearing had a corner cut with a ruler
  vQ = q; vSize = size; vPx = max(uTexel, uFine); vFolk = t.folk.rgb; vI = vec4(aC.x, type, vis, was * (1. - alive)); vB = t.b; vB.z = snowAt(t, aA.xy, 0.); vB.y = phaseAt(t.Y.z, aC.x); vC = vec4(t.c.xy, t.d.z, t.c.w);
  gl_Position = lie(t, aA.xy + vec2(cy * q.x + sy * q.y, -sy * q.x + cy * q.y));
}`;
export const PAINT_FRAG = `precision highp float;
${NOISE_GLSL}${MATH}${COLOURS}${LAY}
flat in float vPx; in vec2 vQ; flat in vec3 vFolk; flat in vec4 vI, vB, vC; flat in vec2 vSize;
void main() {
  float seed = vI.x, px = vPx; vec2 h = vSize * .5, q = vQ, e = h - abs(q);
  vec3 np = vec3(q * .11, seed * 16.); float n = noise(np).w, n2 = noise(np * 3.7).w; int type = int(vI.y + .5);
  float edge = min(e.x, e.y) + n * 1.6 + n2 * .5, soft = max(.7, px * 1.3), a; vec3 col;
  if (type == 1) {
    vec2 k = abs(q) / h; float r = pow(pow(k.x, 4.) + pow(k.y, 4.), .25);
    a = smoothstep(1., .72, r + n * .16) * .88; col = EARTH * (1. + n * .08 + n2 * .07);
  } else if (type == 2) {
    // one strip field through the year, by the calendar (vB.y), as the panel names the season: ploughed, sprouting, green, gold, stubble, then bare earth with weeds till spring. How warm it is only says how well things grow
    a = smoothstep(-.2, soft, edge) * .95;
    float p = vB.y, grows = smoothstep(-2., 9., vB.x + (seed - .5) * 5.); vec3 soil = mix(vec3(.545,.425,.330), vec3(.66,.545,.43), sat(1. - vC.y * 1.6));
    float up = smoothstep(-1.95, -.9, p) * grows, ripe = smoothstep(.10, .75, p), cut = smoothstep(1.05, 1.35, p), bare = max(smoothstep(1.7, 2.5, p), smoothstep(-1.9, -2.5, p));
    vec3 green = mix(vec3(.445,.525,.285), vec3(.575,.585,.355), fract(seed * 7.)), gold = mix(vec3(.840,.690,.385), vec3(.790,.615,.355), fract(seed * 5.));
    vec3 crop = mix(green, gold, ripe); crop = mix(crop, vec3(.70,.60,.43), cut);
    if (fract(seed * 37.) < .16) crop = mix(vec3(.60,.63,.40), vec3(.70,.62,.42), ripe);                                                     // fallow
    float cover = max(up, cut * grows) * (.55 + .45 * vC.x); col = mix(soil, crop, cover * .92); col = mix(col, mix(soil, vec3(.500,.500,.350), .30 + .35 * fract(seed * 11.)), bare);
    float period = 1.6, wide = smoothstep(period * .8, period * .25, px), r = sin(q.y / period * 6.2832);
    float coarse = sin(q.y / 6.4 * 6.2832) * smoothstep(4.5, 1.7, px);
    col *= 1. + r * .13 * wide + coarse * .035 + n * .10 + n2 * .06;
    col = mix(col, soil * .92, smoothstep(2.2, .4, min(e.x, e.y)) * .45);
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
  } else if (type == 5) {
    // the clearing that the town has eaten into the wood: grass. Where there was no wood nothing was cleared
    vec2 w = vec2(noise(vec3(q * .011, seed * 9.)).w, noise(vec3(q * .031, seed * 5.)).w); float r = length(q / h) + w.x * .26 + w.y * .12, far = smoothstep(1.5, 6., px);
    a = smoothstep(1., mix(.55, .80, far), r) * mix(.16, .62, far) * smoothstep(.12, .40, vC.y); col = vec3(.60,.62,.40) * (.97 + w.y * .10);
  } else if (type == 6) {
    // earth trodden by those who go in and out: a soft spot round every house, and where houses are close the spots run into one. So it lies where houses stand and nowhere else, and is the same from every height
    float r = length(q / h); a = smoothstep(1., .30, r + n * .30 + n2 * .16) * .50 * (1. + n2 * .35 * smoothstep(3., 1., px)); col = mix(EARTH * 1.05, vFolk, .10) * (1. + n * .06);
  } else { a = smoothstep(0., 4., edge) * .5; col = vec3(.55,.62,.38); }
  float white = smoothstep(.10, .32, vB.z + n * .07 + n2 * .03); if (type == 1) white *= .6; if (type > 4) white *= .5;                       // trodden snow is no longer white: so a town is found in winter too
  // snow is the ground's own: where it lies the paint goes, down to faint furrows and trodden ways. White of its own beside another white looked like sheets of paper
  float bare = 1. - white * (type == 2 ? .90 : .72); a *= bare; col = mix(col, col * .62 + .14, white * .6);
  col = mix(col, vec3(.42,.46,.32), vI.w * .55); col = mix(col, vec3(.16,.13,.13), vC.w * .4);
  a *= vI.z; if (a < .004) discard; lay(col, a);
}`;



/** Streets: one ribbon, piece after piece, mitred where two pieces meet and round at both ends. */
export const STREET_VERT = `#define WHITE
${WHITE}${CLOTH}
in vec4 aA, aB, aC, aV;       // from x z, to x z | mitres there, 1 = across | slot width category index | metres along, there and here, seed + from how many homes another street goes on from its end, ends (1 begins, 2 ends, + 4 x (1 + index of the next piece): it ends here until that is there)
out vec3 vQ; flat out vec4 vI; flat out vec4 vB; flat out vec2 vRun;
void main() {
  Town t = town(aC.x); float n = countOf(t, aC.z); vRun = vec2(min(aV.y - aV.x, 8.), max(n, n * t.a.x) > floor(aV.z) ? 1. : min(1., 1.6 / aC.y)); float alive = sat(n - aC.w), was = sat(n * t.a.x - aC.w), vis = max(alive, was * (1. - t.a.y)) * t.show;
  if (vis <= .003 || uOnly > -.5 && abs(uOnly - 5.) > .1) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float half_ = aC.y * .5, seen = max(half_, uTexel * .6), out_ = seen * 1.3 + uTexel, e = position.x + .5; vec2 a = aA.xy, b = aA.zw, d = normalize(b - a + 1e-5);
  float first = step(.5, mod(aV.w, 2.)), last = max(step(1.5, mod(aV.w, 4.)), step(3.5, aV.w) * step(max(n, n * t.a.x) - floor(aV.w / 4.) + 1., .5)), past = (e < .5 ? -first : last) * out_;
  vec2 p = mix(a, b, e) + mix(aB.xy, aB.zw, e) * (position.y * 2. * out_) + d * past; float s = mix(aV.x, aV.y, e) + past;
  vQ = vec3(position.y * 2. * out_, s, first > .5 && e < .5 || last > .5 && e > .5 ? 1. : 0.); vI = vec4(seen, half_ / seen * vis, first > .5 ? aV.x : -1e6, last > .5 ? aV.y : 1e6); vB = vec4(fract(aV.z), max(uTexel, uFine), snowAt(t, p, 0.), t.c.y);
  gl_Position = lie(t, p);
}`;
export const STREET_FRAG = `precision highp float; ${NOISE_GLSL}${MATH}${COLOURS}${LAY}
in vec3 vQ; flat in vec4 vI; flat in vec4 vB; flat in vec2 vRun;
void main() {
  float half_ = vI.x * mix(vRun.y, 1., smoothstep(-1., vRun.x, vI.w - vQ.y));                         // a street narrows to the path that goes on to the last door
  float past = max(max(vI.z - vQ.y, vQ.y - vI.w), 0.), off = length(vec2(vQ.x, past)), px = vB.y; vec3 np = vec3(vQ.y * .13, vQ.x * .16, vB.x * 16.); float n = noise(np).w, n2 = noise(np * vec3(3.1, 4.7, 1.)).w;
  float edge = half_ - off + (n * .55 + n2 * .28) * min(1., half_ * .4) , soft = max(.55, px * .9), a = smoothstep(-soft * .7, soft, edge) * vI.y;
  // two ruts, a paler crown between them, grass creeping in from the sides
  float near = smoothstep(.95, .22, px), rut = smoothstep(.42, .12, abs(off - .78 - n * .12)) * near; vec3 col = EARTH * (1. + n2 * .09 + n * .05); col = mix(col, vec3(.575,.465,.355), rut * .55);
  col = mix(col, vec3(.60,.57,.40), smoothstep(.9, .1, edge) * (.35 + n2 * .3) * near * vB.w);
  col = mix(col, SNOW, smoothstep(.10, .32, vB.z + n * .07) * (.62 - rut * .4)); a *= .92; if (a < .004) discard; lay(col, a);
}`;

/** What stands, as seen from above when it is but a few pixels, and its soft shadow at any height. */
const FLAT_ATTR = 'in vec4 aA, aB, aC; // x z yaw slot | length width category index | seed tall roof foot\n';
export const ROOF_VERT = `#define WHITE
${WHITE}${CLOTH}${FLAT_ATTR}
out vec2 vQ; flat out vec3 vFolk; flat out vec4 vI, vB; flat out vec2 vSize, vLamp; uniform float uStand; uniform vec3 uLamp;
void main() {
  Town t = town(aA.w); vec2 st = standing(t, aB.z, aB.w, aC.x); float vis = st.x * smoothstep(uStand * .45, uStand * .7, away(t, aA.xy)) * t.show, kind = aB.z < 1.6 ? 1. : 2.;
  if (uOnly > -.5 && abs(uOnly - kind) > .1) vis = 0.; if (vis <= .003 || aC.z < 0.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float cy = cos(aA.z), sy = sin(aA.z); vec2 q = position.xy * (aB.xy + uTexel * 2.); vQ = q; vSize = aB.xy * .5; vFolk = t.folk.rgb; vI = vec4(aC.x, aC.z, vis, uTexel); vB = vec4(t.a.z, snowAt(t, aA.xy, 0.), st.y, t.c.w);
  vec2 l = vec2(dot(uLamp, t.X), dot(uLamp, t.Z)); vLamp = vec2(cy * l.x - sy * l.y, sy * l.x + cy * l.y); gl_Position = lie(t, aA.xy + vec2(cy * q.x + sy * q.y, -sy * q.x + cy * q.y));
}`;
export const ROOF_FRAG = `precision highp float; ${MATH}${COLOURS}${LAY}
in vec2 vQ; flat in vec3 vFolk; flat in vec4 vI, vB; flat in vec2 vSize, vLamp;
void main() {
  float px = vI.w, seed = vI.x, a; int roof = int(vI.y + .5); vec2 e = vSize - abs(vQ), N = vec2(sign(vQ.x), 0.); vec3 col = roofOf(seed, vB.x, vFolk);        // roof: 0 ridge along z, 1 hipped, 2 round, 3 stone, 4 hay, 5 spoil, 6 wood
  if (roof == 2 || roof == 3 || roof == 4 || roof == 5) { a = smoothstep(-px * .5, px * .5, vSize.x - length(vQ)); N = normalize(vQ + 1e-4); } else { a = sat(e.x / px + .5) * sat(e.y / px + .5); if (roof == 1 && e.y < e.x) N = vec2(0., sign(vQ.y)); }
  if (roof == 3) col = vec3(.60,.56,.53); else if (roof == 4) col = vec3(.84,.69,.38); else if (roof == 5) col = vec3(.48,.43,.41); else if (roof == 6) col = vec3(.49,.38,.29);
  col *= (.93 + .36 * dot(N, vLamp)) * mix(1., .70, smoothstep(2.5, 7., px));                              // a cluster of dark roofs on pale ground: so a town is found from afar
  col = mix(col, SNOW, pow(smoothstep(.10, .32, vB.y + (fract(seed * 19.) - .5) * .05), .6) * .74);
  col = mix(col, vec3(.50,.45,.38), vB.z * .75); col = mix(col, vec3(.13,.11,.11), vB.w * (.45 + .5 * step(fract(seed * 31.), .7))); lay(col, a * vI.z);
}`;
export const SHADE_VERT = `${CLOTH}${FLAT_ATTR}
uniform vec3 uLamp; uniform float uDay; out vec2 vQ; flat out vec2 vL; flat out float vA, vPx;
void main() {
  Town t = town(aA.w); vec2 st = standing(t, aB.z, aB.w, aC.x); float vis = st.x * t.show; if (vis <= .002 || aC.y <= 0. || uOnly > -.5) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float r = aC.w * 1.1, tall = aC.y * vis * mix(1., .35, st.y); vec2 to = -vec2(dot(uLamp, t.X), dot(uLamp, t.Z)) / max(dot(uLamp, t.Y), .35), e = normalize(to + 1e-5);
  float len = min(length(to) * tall, 26.); vec2 q = vec2(mix(-r * 1.35, len + r * 1.35, position.x + .5), position.y * r * 2.7);
  vQ = q; vL = vec2(len, r); vPx = uTexel; vA = (.12 + .34 * uDay) * smoothstep(0., .5, vis) * (1. - goneOf(aB.z, aB.w)); gl_Position = lie(t, aA.xy + e * q.x + vec2(-e.y, e.x) * q.y);
}`;
export const SHADE_FRAG = `precision highp float; in vec2 vQ; flat in vec2 vL; flat in float vA, vPx;
void main() { float x = vQ.x - clamp(vQ.x, 0., vL.x), d = length(vec2(x, vQ.y)) / vL.y, a = smoothstep(1.25 , .6, d) * (1. - .45 * smoothstep(0., vL.x + vL.y, vQ.x)) * vA; gl_FragColor = vec4(vec3(.10, .07, .11) * a, a); }`;

/** Smoke from chimneys: a ribbon along the way that the smoke takes, turned to the eye. What is in it drifts along with it, so it is one plume that frays and thins out. */
export const SMOKE_VERT = `${VMATH}${SITE_GLSL}
in vec4 aA, aB, aC; in vec4 aV;       // aV: chimney x y z in the building, strength (> 1: a furnace)
out vec4 vQ; out float vA; flat out vec3 vD, vC; out vec3 vRel, vS; uniform float uStand, uPxM;
void main() {
  Town t = town(aA.w); vec2 st = standing(t, aB.z, aB.w, aC.x); float hot = aV.w > 1. ? 1. : t.a.w, vis = (1. - goneOf(aB.z, aB.w)) * st.x * (1. - st.y) * hot * t.show * (1. - smoothstep(uStand * .7, uStand * 1.3, away(t, aA.xy)));
  if (vis <= .01) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float big = aV.w, ph = position.y, cy = cos(aA.z), sy = sin(aA.z); vec3 v = aV.xyz * vec3(aB.x, aB.y, aB.x); v.xz = vec2(cy * v.x + sy * v.z, -sy * v.x + cy * v.z); vec3 at = stand(t, aA.xy + v.xz, aC.y, v.y);
#define PLUME(p) ((t.X * (t.d.x * (p) * (p) * (13. + 16. * big) + sin((p) * 7. + aC.x * 30. - uTime * .3) * (p) * 1.4) + t.Z * (t.d.y * (p) * (p) * (13. + 16. * big) + cos((p) * 5. + aC.x * 50. - uTime * .23) * (p) * 1.4) + t.Y * (((p) + .35 * (p) * (1. - (p))) * (9. + 13. * big))) * M)
  vec3 here = at + PLUME(ph), along = PLUME(ph + .03) - PLUME(ph - .03), all = PLUME(1.), V = normalize(here), side = cross(along, V), whole = cross(all, normalize(at)); float l = length(side) / length(along);
  side = normalize(side + whole * 1e-4 + uRight * 1e-12) * (dot(side, whole) < 0. ? -1. : 1.);                                             // the same side all along, also where it blows straight at the eye
  float r = (.42 + 2.5 * pow(ph, .8)) * mix(.66, 1.15, big * .5), px = length(here) * uPxM, wide = max(r, px * .8);
  vRel = here + side * position.x * wide * M; vS = side; vQ = vec4(position.x, ph, aC.x * 13., ph * 9. - uTime * (.36 + .13 * aC.x)); vD = t.Y;
  vA = smoothstep(0., .02, ph) * pow(1. - ph, 1.25) * vis * mix(.62, .88, sat(big - 1.)) * r / wide; vC = mix(vec3(.83,.81,.79), vec3(.36,.33,.34), sat((big - 1.) * .75 + t.d.z * .4));
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * vRel, 1.);
}`.replace('uniform float uStand, uPxM;', 'uniform float uStand, uPxM; uniform vec3 uRight;');
export const SMOKE_FRAG = `precision highp float; ${NOISE_GLSL}${MATH}${LIGHT_GLSL}
in vec4 vQ; in float vA; flat in vec3 vD, vC; in vec3 vRel, vS;
void main() {
  float u = vQ.x, ph = vQ.y, n = noise(vec3(u * .55 + vQ.z, vQ.w, vQ.z * 3. + ph)).w, m = noise(vec3(u * 1.7 - vQ.z, vQ.w * 2.7, vQ.z * 5.)).w, fray = smoothstep(.02, .45, ph);
  float d = abs(u + n * .7 * fray), a = smoothstep(.92, .10, d + m * .45 * fray) * smoothstep(1., .72, abs(u)) * mix(1., clamp(.80 + n * 1.5 + m * .7, 0., 1.35), fray) * vA; if (a < .004) discard;
  vec3 N = normalize(vD * .7 - uRight * .4 + uUp * .3 + vS * (u + n * .5) * .7); gl_FragColor = vec4(haze(light(vC, N, vD, 1.), vRel, vD, 1.), a);
}`;

/** The water at a weir: it stands a little higher above it, runs over the edge, breaks white and carries its foam away. x across and z along the river, metres. */
export const FALL_VERT = `${VMATH}${SITE_GLSL}${BY_WATER}
in vec4 aA, aB, aC; out vec3 vRel, vN; out vec2 vQ; flat out vec3 vD; flat out vec4 vI; uniform float uStand;
float high(float z) { return z < 0. ? mix(.03, .47, smoothstep(-13., -.8, z)) - .05 * smoothstep(-.8, 0., z) : mix(.42, .05, smoothstep(0., 1.7, z)); }
void main() {
  Town t = town(aA.w); float vis = standing(t, aB.z, aB.w, aC.x).x * t.show * (1. - smoothstep(uStand * .4, uStand * .7, away(t, aA.xy))); if (vis <= .01) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float z = position.y, half_ = aB.x * .5 - 1., x = position.x * (half_ + .5), c = cos(aA.z), s = sin(aA.z), h = high(z), e = .15; vec2 g = normalize(vec2(e * 2., high(z - e) - high(z + e)));
  vRel = stand(t, aA.xy + vec2(c * x + s * z, -s * x + c * z), aC.y, h * vis); vRel = clearOfBank(vRel) * (1. - .0021 - .05 * M / max(length(vRel), 4. * M));                                       // as near to the eye as the river is drawn, and a hair nearer
  vN = t.Y * g.x + (t.X * s + t.Z * c) * g.y; vD = t.Y; vQ = vec2(x, z); vI = vec4(half_, vis, t.b.x, aC.x); gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * vRel, 1.);
}`;
export const FALL_FRAG = `precision highp float; ${NOISE_GLSL}${MATH}${LIGHT_GLSL}
in vec3 vRel, vN; in vec2 vQ; flat in vec3 vD; flat in vec4 vI; uniform float uTime, uAlone;
void main() {
  if (uAlone > .5) discard; float x = vQ.x, z = vQ.y, ice = smoothstep(-2., -9., vI.z), t = uTime * (1. - ice), fall = smoothstep(-.35, .35, z) * smoothstep(2.3, 1.4, z), after = smoothstep(1.2, 2., z), q = sat(1. - x * x / (vI.x * vI.x));
  float streak = noise(vec3(x * 1.5, z * .35 - t * 1.6, 3.)).w + noise(vec3(x * 4.1, z * .5 - t * 2.6, 7.)).w * .7, boil = noise(vec3(x * .9, z * .8 - t * .9, 5. + t * .35)).w + noise(vec3(x * 2.3, z * 1.9 - t * 1.5, 9. + t * .6)).w * .7, gone = smoothstep(11., 1.8, z);
  vec3 water = mix(vec3(.30,.50,.52), vec3(.15,.34,.42), sqrt(q)), white = vec3(.88,.93,.92); float foam = max(fall * sat(.42 + streak * 1.1), after * smoothstep(1. - gone * 1.15, 1.35 - gone * 1.1, boil * .75 + .5));
  float a = max(max(smoothstep(-13., -2., z) * (1. - after) * .72, fall * .92), foam * .92); a *= smoothstep(vI.x + .35, vI.x - .5, abs(x)) * vI.y;
  vec3 c = mix(mix(water, white, foam), vec3(.80,.85,.875), ice * .7); if (a < .004) discard; gl_FragColor = vec4(haze(light(c, normalize(vN), vD, 1.), vRel, vD, .4), a);
}`;

/** Lamplight spilling out of houses after dark. From afar each is a spark of a pixel or so, as faint as it is small: light, not a thing. */
export const GLOW_VERT = `${VMATH}${SITE_GLSL}${LIGHT_GLSL}
in vec4 aA, aB, aC; out vec2 vQ; out vec3 vC; uniform float uPxM;
void main() {
  Town t = town(aA.w); vec2 st = standing(t, aB.z, aB.w, aC.x);
  float fire = step(3.5, aB.z) * step(aB.z, 4.5), dark = 1. - dayAt(t.Y), a = st.x * (1. - st.y) * dark * max(t.folk.w * step(fract(aC.x * 61.), .8), fire * 1.3) * t.show;
  if (a <= .01 || aC.z <= 2.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float s = (8.5 + 9. * fire + aC.z) * (.92 + .08 * sin(uTime * (2. + aC.x * 3.) + aC.x * 40.)), px = away(t, aA.xy) * M * uPxM, big = max(s, px * 1.8);
  vec2 xz = aA.xy + position.xy * big * 2. + vec2(sin(aA.z), cos(aA.z)) * 3.;
  vec3 rel = stand(t, xz, aC.y, .3) * .9985; vQ = position.xy * 2.; vC = mix(vec3(1.,.50,.18), vec3(1.,.72,.38), t.a.z * (1. - fire)) * a * .62 * mix(1., 1.6, smoothstep(1.5, 12., px)) * pow(s / big, .8);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const GLOW_FRAG = `precision highp float; in vec2 vQ; in vec3 vC; void main() { float r = clamp(1. - length(vQ), 0., 1.); gl_FragColor = vec4(vC * r * r, 1.); }`;

// ---- woods and wayside plants ----------------------------------------------------------------------------------------------
// Metres from the eye. Near by a tree is a solid thing; from some hundred metres on, where nobody can tell, it is one triangle that faces the eye, with the outline, the light and the
// colour of the solid one (CARD): so woods stand up to where a tree is a few pixels tall, also seen aslant, where paint on the ground looks like cobbles. Then its crown is painted,
// up to where that is some two pixels wide; then the ground's own colour of woods, which has the same mean, goes on alone. Each fades by itself over twice its distance, the last
// of the list first, so that neither a belt nor a step is seen. The same on every phone.
const FIRST = 3760, LAST = 2160, YOUNG_AT = 1200, FADE = 2, CARD = [3000, 4200], CARD_YOUNG = [1150, 1700];
export const WOOD_FAR = FIRST * FADE, YOUNG_FAR = YOUNG_AT * 1.35 * FADE, SHADE_FAR = 1700, EDGE = 260, YOUNG = .7, CARD_FAR = CARD[1] * 1.12, CARD_YOUNG_FAR = CARD_YOUNG[1] * 1.12;                 // EDGE: how wide the ragged rim of a wood is whose next square is not there yet; YOUNG: young trees are solid up to that share of the distance of old ones
const step01 = x => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
/** Opacity of a tree, whether standing or painted: rank 0..1 in the list, 1..2 for a young one; d metres from the eye. */
/** How many metres from the eye a tree can be a solid thing at most, by its size and least forest: as `lies` in the shader, for whoever picks those that go to the graphics chip. */
export const standsTo = (size, least, young, stand) => { const a = size * 7.13 + least * 3.7, b = (a - Math.floor(a)) * 7.7; return stand * (.8 + .4 * (b - Math.floor(b))) * (young ? YOUNG : 1) * 1.09; };
export const seenTo = (rank, d) => { const D = rank < 1 ? FIRST + (LAST - FIRST) * rank : YOUNG_AT * 1.35 * (1.25 - .25 * rank); return 1 - step01((d - D) / (D * (FADE - 1))); };
/** How much a place is one for needle trees (half of them where this is .5): z of its direction, metres above the sea. The share of them is about smoothstep(.2, .8, this). */
export const needles = (z, up) => Math.abs(z) * 1.25 + up / 3800 - .36;
/** The share of a square's main trees (they are sorted by rank) that is still to be seen when the nearest of them is d metres off. */
export const rankAt = d => Math.min(1, Math.max(0, (FIRST - d / FADE) / (FIRST - LAST)));
/** The parts that a tree standing and a tree painted share: whether it is there, how large and of what colour. */
const TREE_SHARED = /* glsl */`
${SEASON_GLSL}
uniform vec3 uEye; uniform float uTime, uNow; uniform vec4 uThin;            // uThin.zw: metres from the eye where solid trees become cards, each at a place of its own between them
/** How bare a broad tree is: all leaves are gone when it freezes. */
float bareOf(float seed, float needle, float temp) { return needle > .5 ? 0. : smoothstep(1.6, .1, temp + (fract(seed * 43.) - .5) * 6.); }
/** What of a crown is still drawn when it is so bare: it dwindles about its middle (0, 4.6, 0) and goes. The solid tree and its card use the same, or a crown vanishes where one becomes the other. */
float leafy(float bare) { return 1. - smoothstep(.35, .75, bare); }
const vec3 TWIG = vec3(.400,.335,.300);
/** z: of the direction of the place. The mean of it is also in shaders/globe-surface.js, for woods seen from afar. */
vec3 leafOf(float seed, float needle, float z, vec4 F0, vec4 F1) {
  float temp = mix(uTemp.x, uTemp.y, F0.r), autumn = falling(z); vec3 col = mix(vec3(.345,.445,.290), vec3(.490,.525,.305), fract(seed * 11.)) * (.92 + .16 * fract(seed * 31.));
  if (needle > .5) { col = mix(vec3(.275,.385,.295), vec3(.355,.440,.305), fract(seed * 11.)); col = mix(col, vec3(.660,.520,.265), step(fract(seed * 19.), .30) * smoothstep(9., 4., temp) * smoothstep(-8., 0., temp) * autumn * .8); col = mix(col, vec3(.33,.37,.35), smoothstep(-8., -25., temp) * .35); }          // larches turn too
  else { col = mix(col, mix(vec3(.70,.47,.24), vec3(.64,.34,.21), fract(seed * 17.)), smoothstep(11., 5., temp + (fract(seed * 43.) - .5) * 5.) * smoothstep(-6., 2., temp) * autumn * .74); col = mix(col, TWIG * mix(.92, 1.12, fract(seed * 23.)), bareOf(seed, needle, temp)); }
  col = mix(col, vec3(.22,.19,.18), smoothstep(.35, .8, F1.a) * .6); return mix(col, vec3(.50,.43,.33), smoothstep(.3, .8, F1.b) * .5);
}
/** How far from the eye this tree goes over from a solid thing to a card: each at its own distance, so that no belt is seen, and by its distance alone. */
float lies(float seed, float young) { return mix(uThin.z, uThin.w, seed) * mix(1., ${YOUNG}, young); }
/** And how far from it the card goes over to paint. */
float ends(float seed, float young) { return young > .5 ? mix(${f(CARD_YOUNG[0])}, ${f(CARD_YOUNG[1])}, seed) : mix(${f(CARD[0])}, ${f(CARD[1])}, seed); }
/** Trees grow up over the years in which the forest passes the least they need. */
float grown(float least, float forest) { return smoothstep(0., .035, forest - least); }
/** A square of trees that has just been worked out comes in softly. */
float come(float born) { return smoothstep(0., .9, uNow - born); }
/** As seenTo in this file. */
float shown(float rank, float d) { float D = rank < .9999 ? mix(${FIRST}., ${LAST}., rank) : ${f(YOUNG_AT * 1.35)} * (1.25 - .25 * rank); return 1. - smoothstep(D, D * ${f(FADE)}, d); }`;
const TREE_ATTR = 'in vec4 aT, aU;       // offset from the anchor (unit sphere), metres above the sea | size 0..1, least forest, 1: a needle tree | solid: + 2 a young one, when it was first drawn | painted and cards: + 2 x the side (1..4) whose neighbour it waits for, rank 0..1 (1..2: young)\n';
/** Height of a tree in metres from its size 0..1. */
const TALL = `float tallOf(float size, float needle) { float s = size * size * (3. - 2. * size); return needle > .5 ? mix(7., 18., s) : mix(6., 16.5, s); }`;
/** The light on a tree, solid or card, and the snow on it. up01: how high up on it; blur: how many of its 8.6 parts one pixel is. A fir carries its snow on the rims of its three tiers (as conifer() in props.js has them) and is dark under each, or a white wood is one of grey cones. */
const TREE_LIGHT = `vec3 treeLight(vec3 col, vec3 N, vec3 d, vec3 rel, float up01, float snow, float white, float seed, float blur) {
  float up = dot(N, d), lies_ = smoothstep(.10, .32, snow + (seed - .5) * .08), y = up01 * 8.6, w = sat(blur * .9 - .35), rough = sin(dot(N, vec3(6., -8., 4.5)) + seed * 40.);
  if (white > .8) { float above = smoothstep(.70, .95, abs(dot(normalize(rel), d))), f = y < 5.1 ? fract((y - 1.1) * .5 + 2.) : (y - 5.1) / 3.5, tier = max(1. - smoothstep(.26, .60, f + rough * .11), smoothstep(6.6, 7.9, y) * .9); w = max(w, above * .85); col *= mix(1.04 - .32 * smoothstep(.45, 1., f), .92, w);          // from above the tiers would be the rings of a target: there they are faint, round a white top
    lies_ *= mix(tier, mix(.46, .44 + .30 * tier + rough * .10, above), w) * .94; }
  else lies_ *= smoothstep(.22, .62, up + rough * .12) * white * 1.1;
  col = mix(col, vec3(.940,.945,.950), lies_);
  col *= .9 + .22 * smoothstep(0., 1., up); return haze(light(col, N, d, mix(.66, 1.05, sat(up01))), rel, d, .4); }`;
export const TREE_VERT = `${WHITE}${REMAP_GLSL}${SNOW_GLSL}${VMATH}${TREE_SHARED}${TALL}${TREE_ATTR} in vec4 aPart, aTo;
uniform vec3 uAt; uniform float uWild, uTall, uPxM; uniform vec4 uWildAt, uLook;
out vec3 vRel, vN, vD, vCol; out float vY; flat out vec3 vW; flat out float vFade;          // vY: how high up
void main() {
  vec3 rel0 = uAt + aT.xyz, d = normalize(uEye + rel0); float seed = fract(aU.x * 7.13 + aU.y * 3.7), away = length(rel0 + d * (aT.w * RELIEF * M)) / M, needle = mod(aU.z, 2.);
  vec4 F1 = field(1, d), F0 = field(0, d); float vis, s, temp = mix(uTemp.x, uTemp.y, F0.r), snow = whiteAt(d, aT.w), bare = uWild > .5 ? 0. : bareOf(seed, needle, temp);
  if (uWild > .5) { vFade = (1. - smoothstep(.6, 1., length(rel0 + d * (aT.w * RELIEF * M) - uWildAt.xyz) / uWildAt.w)) * (1. - smoothstep(140., 310., away));          // each stone grows by itself, slowly, as the eye comes: once the circle they stand in grew instead, and passed over a stone in one step
    vis = step(aU.y, (.25 + .55 * F0.a * smoothstep(-6., 6., temp)) * (1. - .92 * snowShare(snow))) * vFade; s = .55 + .75 * aU.x; vFade = step(.01, vis); s *= vis; }
  else { vis = grown(aU.y, F1.r); vFade = come(aU.w); { float e = lies(fract(seed * 7.7), step(1.5, aU.z)); vFade *= 1. - smoothstep(e * .97, e, away); } s = tallOf(aU.x, needle) / uTall * mix(.35, 1., vis); { float D = length(rel0 + d * (aT.w * RELIEF + s * uTall * .6) * M) / M, broad = s * 2.9 / D * projectionMatrix[0][0];
    vFade *= smoothstep(9., 17., D) * (1. - smoothstep(.33, .39, broad) * smoothstep(.95, .60, D * M / length(uLook.xyz))); } }          // one that stands about the eye makes way, and so does one that hides what is looked at behind a crown as wide as two fifths of the picture
  bool bough = aPart.x > 9.5 && aPart.x < 10.5 && aPart.y > 90.;          // those are inside the crown while it has leaves
  if (vis <= .01 || vFade <= 0. || bough && bare < .02) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float gone = !bough && aPart.x > 8.5 && aPart.x < 9.5 ? bare : 0.; if (gone > .75) { gl_Position = vec4(2., 2., 2., 1.); return; }          // its boughs are drawn one by one (boughs() in props.js) and the crown dwindles among them as the leaves fall; the cards farther off are pictures of the same
  float yaw = seed * 6.2832, c = cos(yaw), n = sin(yaw), leaf = step(8.5, aPart.x) * step(aPart.x, 9.5); vec3 p = position, nn = normal; float wide = mix(.86, 1.16, fract(seed * 5.3));
  float high = p.y; if (aTo.w > 1.5) { float k = smoothstep(uThin.x * .40, uThin.x * .95, away); p = mix(p, aTo.xyz, k); high = p.y; if (needle < .5 && aTo.w < 2.5) nn = normalize(mix(nn, normalize(aTo.xyz - vec3(0., 3.6, 0.)), k)); }          // a finer crown grows out of the plainer one
  p = mix(p, vec3(0., 4.6, 0.), gone); p.xz *= wide; vFade *= leafy(gone);
  p.xz += vec2(sin(uTime * 1.1 + seed * 40.), cos(uTime * .9 + seed * 30.)) * p.y * p.y * .0032;
  p.xz = mat2(c, -n, n, c) * p.xz; nn.xz = mat2(c, -n, n, c) * nn.xz;
  vec3 X = normalize(abs(d.z) < .99 ? vec3(-d.y, d.x, 0.) : vec3(0., -d.z, d.y)), Z = cross(X, d);
  vec3 col = leafOf(seed, needle, d.z, F0, F1), root = rel0 + d * (aT.w * RELIEF * M); vec3 rel = root + (X * p.x + d * p.y + Z * p.z) * (s * M);
  if (bough) { vec3 along = X * nn.x + d * nn.y * .9 + Z * nn.z, side = normalize(cross(along, rel) + 1e-9); float w = aPart.w * s, px = away * uPxM * M * .6; rel += side * aPart.z * max(w, px) * M; vFade *= sat(w / px * 1.3); }
  if (uWild > .5) col = mix(mix(vec3(.80,.68,.42), vec3(.56,.62,.34), smoothstep(.15, .5, F0.a)), vec3(.62,.54,.42), smoothstep(6., -4., temp));
  if (leaf < .5) col = aPart.x < 4. ? vec3(.62,.58,.55) : mix(vec3(.40,.32,.26), TWIG, bough ? .6 : 0.);
  vRel = rel; vN = X * nn.x + d * nn.y + Z * nn.z; vD = d; vCol = col; vY = high / uTall; vW = vec3(snow, seed, mix(mix(.74, .35, bare), .9, needle));          // snow slips off bare twigs
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const TREE_FRAG = `precision highp float; ${MATH}${LIGHT_GLSL}${FADE_GLSL}${TREE_LIGHT}
in vec3 vRel, vN, vD, vCol; in float vY; flat in vec3 vW; flat in float vFade; uniform float uAlone;
void main() {
  float y = vY * 8.6, blur = length(vec2(dFdx(y), dFdy(y))), there = thinned(vFade); if (uAlone > .5) { gl_FragColor = vec4(vec3(1.), there); return; }
  gl_FragColor = vec4(treeLight(vCol, normalize(vN), vD, vRel, vY, vW.x, vW.z, vW.y, blur), there);
}`;
/** The same trees farther off: a triangle each, that faces the eye and shows a picture of the solid one (cards.js). Its rows are those of the square they belong to, which lie in the graphics chip already: nothing is gathered for them. */
export const CARD_VERT = `${WHITE}${VMATH}${TREE_SHARED}${TALL}${TREE_ATTR}
uniform vec3 uAt; uniform float uBorn, uPxM; uniform vec4 uSide, uCardBox[${2 * RISES}]; uniform vec2 uCardWide, uCardTile;
out vec2 vQ; out vec3 vRel; flat out vec3 vD, vCol, vR, vV, vK; flat out vec4 vW; flat out float vFade, vBlur, vMid, vLeaf;          // vK: which direction, how steep, how small the picture; vMid: how high in it the middle of the crown is
void main() {
  gl_Position = vec4(2., 2., 2., 1.); vec3 rel0 = uAt + aT.xyz, d = normalize(uEye + rel0), root = rel0 + d * (aT.w * RELIEF * M); float dist = length(root), away = dist / M, young = step(.9999, aU.w), seed = fract(aU.x * 7.13 + aU.y * 3.7), own = fract(seed * 7.7), e = lies(own, young), g = ends(own, young);
  if (away < e * .93 || away > g * 1.12) return; vec4 F1 = field(1, d); float vis = grown(aU.y, F1.r); if (vis <= .01) return;
  vFade = shown(aU.w, away) * come(aU.z < 1.5 ? uBorn : max(uBorn, uSide[int(aU.z * .5 + .01) - 1])) * smoothstep(e * .93, e * .97, away) * (1. - smoothstep(g * .82, g * 1.12, away)); if (vFade <= .003) return;
  vec4 F0 = field(0, d); float needle = mod(aU.z, 2.), temp = mix(uTemp.x, uTemp.y, F0.r), s = tallOf(aU.x, needle) / mix(${f(BROAD)}, ${f(FIR)}, needle) * mix(.35, 1., vis), wide = mix(.86, 1.16, fract(seed * 5.3)), px = away * uPxM * M / s, bare = bareOf(seed, needle, temp);
  // the frame of the picture: the nearest of the directions it was drawn from, as the solid one is turned (TREE_VERT)
  vec3 V = -root / dist, X = normalize(abs(d.z) < .99 ? vec3(-d.y, d.x, 0.) : vec3(0., -d.z, d.y)), Z = cross(X, d); float se = sat(dot(V, d)), ce = sqrt(1. - se * se), yaw = seed * 6.2832, c = cos(yaw), n = sin(yaw); vec2 h = vec2(dot(V, X), dot(V, Z)); h = dot(h, h) > 1e-6 ? normalize(h) : vec2(1., 0.);
  float turn = mod(floor(atan(c * h.x - n * h.y, n * h.x + c * h.y) * ${f(TURNS / 2 / Math.PI)} + .5), ${TURNS}.), a = turn * ${f(2 * Math.PI / TURNS)}; h = vec2(c * sin(a) + n * cos(a), -n * sin(a) + c * cos(a));
  vec3 U = d * ce - (X * h.x + Z * h.y) * se; U = normalize(U - V * dot(U, V)); vec3 R = cross(U, V);
  float rise = asin(se) * ${f((RISES - 1) * 2 / Math.PI)}; int r = min(int(rise), ${RISES - 2}), o = needle > .5 ? ${RISES} : 0; vec4 b0 = uCardBox[o + r], b1 = uCardBox[o + r + 1]; vec2 box = mix(b0.xy, b1.xy, rise - float(r)) * mix(1., wide, se * se); float w = needle > .5 ? uCardWide.y : uCardWide.x;
  int k = int(position.x + .5); float tip = abs(b0.w); vec2 p = k == 2 ? vec2(0., tip + .02) : vec2(k == 0 ? -b0.z : b0.z, -.02); if (b0.w < 0.) p.y = 1. - p.y;
  vec3 at = root + (R * (p.x * w * wide) + U * mix(box.x, box.y, p.y)) * (s * M); at *= 1. - (w * ce + .7 * mix(${f(BROAD)}, ${f(FIR)}, needle) * se) * s * M / dist;          // nearer to the eye, as its crown is: or its lower rim is in the ground and, seen from above, all of it lies at the height of its foot, where the coarser ground by a stream covered it
  vMid = (4.6 * ce - box.x) / (box.y - box.x); vLeaf = leafy(bare); vQ = p; vRel = at; vD = d; vR = R; vV = V; vCol = leafOf(seed, needle, d.z, F0, F1); vW = vec4(whiteAt(d, aT.w), seed, needle, bare); vBlur = px * mix(1., 1.8, se);
  vK = vec3(turn, rise, clamp(log2(px * min(uCardTile.y * .9 / (box.y - box.x), uCardTile.x * .44 / (w * wide))) - .2, 0., 3.7));
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * at, 1.);
}`;
export const CARD_FRAG = `precision highp float; ${MATH}${LIGHT_GLSL}${FADE_GLSL}${TREE_LIGHT}${CARDS_GLSL}
in vec2 vQ; in vec3 vRel; flat in vec3 vD, vCol, vR, vV, vK; flat in vec4 vW; flat in float vFade, vBlur, vMid, vLeaf; uniform float uAlone;
void main() {
  if (abs(vQ.x) > 1.03 || vQ.y < -.015 || vQ.y > 1.015) discard;
  float bare = vW.w; vec4 c = vec4(0.);
  if (bare < .01) c = cardAt(vQ, vK.x, vK.y, vW.z, vK.z);
  else {          // the boughs, and before them what is left of the crown (its own picture made smaller, without the stem)
    vec4 b = cardAt(vQ, vK.x, vK.y, 2., vK.z); if (vLeaf > 0.) { vec2 m = vec2(0., vMid), q = m + (vQ - m) / (1. - bare); if (abs(q.x) < 1.03 && q.y > -.015 && q.y < 1.015) { c = cardAt(q, vK.x, vK.y, 0., min(3.7, vK.z - log2(1. - bare))); c *= vLeaf * smoothstep(.06, .14, c.z / max(c.a, 1e-3)); } }
    c += b * (1. - c.a);
  }
  if (c.a < .02) discard;
  vec2 n = c.xy / c.a * 2. - 1.; float h = c.z / c.a, trunk = smoothstep(.14, .06, h), a = c.a; h = max(.1, (h - .2) * 1.25);
#ifndef SOFT
  if (bare < .01) a = step(.5, a);
#endif
  a = thinned(a * vFade); if (uAlone > .5) { gl_FragColor = vec4(vec3(1.), a); return; }
  vec3 N = normalize(vR * n.x + cross(vV, vR) * n.y + vV * sqrt(max(.0, 1. - dot(n, n))));
  gl_FragColor = vec4(treeLight(mix(vCol, vec3(.40,.32,.26), trunk), N, vD, vRel, h, vW.x, mix(mix(mix(.74, .35, bare), .9, vW.z), .0, trunk * (1. - bare)), vW.y, vBlur), a);
}`;
/** Trees in the ground cloth: crowns where they are too small to stand (CROWN), and the shadows of all. */
export const STAMP_VERT = `${WHITE}${REMAP_GLSL}${SNOW_GLSL}${VMATH}${CLOTH_GLSL}${TREE_SHARED}${TALL}${TREE_ATTR}
uniform vec3 uAt, uAtC, uLamp; uniform float uDay, uBorn; uniform vec4 uSide; out vec2 vQ; flat out vec4 vC; flat out vec3 vL; flat out float vPx;
void main() {
  vec3 rel0 = uAt + aT.xyz, d = normalize(uEye + rel0); vec4 F1 = field(1, d), F0 = field(0, d); float seed = fract(aU.x * 7.13 + aU.y * 3.7), away = length(rel0 + d * (aT.w * RELIEF * M)) / M, needle = mod(aU.z, 2.), vis = grown(aU.y, F1.r), a = shown(aU.w, away) * come(aU.z < 1.5 ? uBorn : max(uBorn, uSide[int(aU.z * .5 + .01) - 1]));
  if (uOnly > -.5 && abs(uOnly - 3.) > .1) vis = 0.;
#ifdef CROWN
  { float e = ends(fract(seed * 7.7), step(.9999, aU.w)); a *= smoothstep(e * .70, e * .86, away) * mix(1., .55, bareOf(seed, needle, mix(uTemp.x, uTemp.y, F0.r))); }          // it goes slowly from under the tree that stands on it
#else
  if (uOnly > -.5) vis = 0.; a *= mix(1., .5, bareOf(seed, needle, mix(uTemp.x, uTemp.y, F0.r))); if (aU.w > .9999) a *= 1. - smoothstep(${f(SHADE_FAR * .6)}, ${f(SHADE_FAR)}, away);          // the shadow of a young tree is soon too small
#endif
  if (vis <= .01 || a <= .003) { gl_Position = vec4(2., 2., 2., 1.); return; }
  float tall = tallOf(aU.x, needle) * mix(.35, 1., vis), r = tall * (needle > .5 ? .30 : .40) * mix(.86, 1.16, fract(seed * 5.3)); vec3 X = uCX, Z = uCZ; vec2 L = vec2(dot(uLamp, X), dot(uLamp, Z)) / max(dot(uLamp, d), .35), q = position.xy * 2.; vPx = uTexel / r;
  vec3 col = mix(leafOf(seed, needle, d.z, F0, F1), vec3(.940,.945,.950), snowShare(whiteAt(d, aT.w) + (seed - .5) * .08) * mix(.62, .56, needle));
#ifdef CROWN
  q *= 1. + vPx; vQ = q; q *= r; vL = vec3(L, smoothstep(3600., 1500., away)); vC = vec4(col, a);          // near enough for others to stand among them they are as dark and as round as those; farther off they have the mean of the ground's own colour of woods
#else
  float len = min(length(L) * tall * .62, 22.); vec2 e = -normalize(L + 1e-5); vL = vec3(len / r, 0., 0.); q = vec2(mix(-1.4, len / r + 1.4, position.x + .5), position.y * 2.8); vQ = q; q = (e * q.x + vec2(-e.y, e.x) * q.y) * r; vC = vec4(.09, .08, .11, (.10 + .30 * uDay) * a);
#endif
  gl_Position = onCloth(uAtC + aT.xyz + (X * q.x + Z * q.y) * M);
}`;
export const STAMP_FRAG = `precision highp float; ${LAY}
in vec2 vQ; flat in vec4 vC; flat in vec3 vL; flat in float vPx;
void main() {
#ifdef CROWN
  float r = length(vQ), a = smoothstep(1. + vPx * .5, 1. - max(vPx * .5, .12), r); lay(vC.rgb * mix(.90 + .30 * dot(vQ, vL.xy) - .22 * r * r, .80 + .42 * dot(vQ, vL.xy) - .25 * r * r, vL.z), a * vC.a / (1. + vPx * vPx * .05));                    // smeared over some spots it must not cover more
#else
  float x = vQ.x - clamp(vQ.x, 0., vL.x), a = smoothstep(1.3, .5, length(vec2(x, vQ.y))) * (1. - .4 * smoothstep(0., vL.x + 1., vQ.x)); lay(vC.rgb, a * vC.a);
#endif
}`;
