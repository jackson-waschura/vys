// Moving things on the map: roads, trade, marches, lines of authority, the marks of towns and of events.
// All but carts and boats blend as "premultiplied": colour * a, a. By day they are pigment on the cloth, by night they give light.
// Every place comes from the CPU, as numbers relative to a point near the eye: no shader here knows a height or a line of its own.
import { M } from '../grid.js';
import { NOISE_GLSL, DYE_GLSL } from './globe-common.js';
import * as Common from './globe-common.js';
import * as Region from './region.js';

const LIGHT_GLSL = Common.LIGHT_GLSL || Region.LIGHT_GLSL;                    // the light on the ground, so that everything stands in the same one
const SMALL = `float sat(float x) { return clamp(x, 0., 1.); }
float hash1(float x) { return fract(sin(x * 12.9898) * 43758.5453); }`;
/** For the picture exam: everything flat white, at its real place and strength. */
const FLAT = 'uniform float uFlat;', white = s => s.replace(/}\s*$/, '  if (uFlat > .5) gl_FragColor = vec4(gl_FragColor.a);\n}');

/** A strip along a line. One instance per stretch; it sees the points before and after, so that corners close. `half` is a true
 *  half width in metres; what is thinner than a pixel and a half is drawn that wide, facing the eye, and `body` may pale it. */
const lineVert = (out, body) => `#define M ${M.toExponential(9)}
${SMALL}${LIGHT_GLSL}${DYE_GLSL}
in vec4 aA, aB, aC, aD, aQ, aR, aS, aT;       // points before, at, after and beyond: place, metres along (-1: no such point, -.5: not drawn to, but the line goes on there) | what is known at the two ends: Q, Q, R, R
uniform vec3 uRef, uEye; uniform float uPx, uNear, uFarther; out vec2 vQ; out vec3 vRel, vD; out float vS, vFace; ${out}
void main() {
  if (aB.w < 0. || aC.w < 0.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  bool far = position.x > .5; vec3 o = far ? aC.xyz : aB.xyz, t = normalize(aC.xyz - aB.xyz), t0 = !far && aA.w > -.9 ? normalize(aB.xyz - aA.xyz) : t, t1 = far && aD.w > -.9 ? normalize(aD.xyz - aC.xyz) : t;
  vec3 along = normalize(t0 + t1 + t * 1e-3), rel = o + uRef, d = normalize(uEye + rel); float dist = length(rel), px = uPx * dist, miter = 1. / max(dot(along, t), .6), side = position.y; vec3 V = -rel / dist;
  vec4 Q = far ? aR : aQ, R = far ? aT : aS; vS = far ? aC.w : aB.w; vD = d; vFace = smoothstep(.015, .09, dot(d, V)); float half_ = 0., lean = 0.;
  ${body}
  float wide = max(half_ * M, .75 * px) + .5 * px; vec3 flat_ = normalize(cross(d, along)), seen = normalize(cross(V, along)); if (dot(flat_, seen) < 0.) seen = -seen;
  rel += normalize(mix(seen, flat_, smoothstep(.5, 2., half_ * M / px))) * side * wide * miter + d * lean * M;
  rel += d * min(dist * .0014, 1.5 * M);                              // the ground far off is drawn a little coarser than it is: stay on top of it
  rel *= 1. - (uNear + min(abs(lean) * 1.2, 1.5)) * M / max(dist, 4. * M) - uFarther;       // where the ground is steep it bulges between the points of the road: nearer to the eye, at the same place in the picture
  vQ = vec2(side * wide / px, wide / px); vRel = rel; gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
/** How much of a pixel is covered at y pixels from the middle of a strip that is `wide` pixels from middle to its outermost edge. */
const COVER = 'float strip(vec2 q) { return sat(q.y - abs(q.x)); }';

/** Trodden earth: the roads between towns, from orbit a hair, from the ground two ruts. Each side has its own edge, for where two roads run
 *  side by side they are one: layers/flows.js `beside` lets each reach to the middle between them. Q.x holds the half width and both. */
export const EDGE = { none: 127, pack: (half, l, r) => half + 8 * (l + 128 * r), of: e => Math.max(0, Math.min(126, Math.round((e + 4) * 16))) };
/** The ground's own light by night (shaders/globe-surface.js): the cloth by starlight, and round every town a pool of lamplight. A road is ground, and lies in it too: in the light of
 *  things that stand (`light`) it was a cold black band through a town lit warm. */
const NIGHT = `uniform vec4 uTown[8]; uniform vec2 uTownR[8]; uniform int uTowns; uniform float uNightGlow, uPx;
vec3 groundLight(vec3 col, vec3 d, vec3 rel, float snow) {
  float day = dayAt(d); vec3 c = light(col, d, d, 1.); if (day >= 1.) return c;
  vec3 grey = vec3(dot(col, vec3(.3, .55, .15))), was = mix(grey, col, .45) * vec3(.255,.315,.460) * (.45 + .8 * max(0., dot(d, lampDir(d)) * .78 + .22)) + vec3(.009,.013,.024), n = (mix(grey, col, .5) * mix(vec3(.300,.365,.510), vec3(.320,.385,.540), smoothstep(2., 60., uEyeH)) * 1.18 + vec3(.008,.012,.024)) * 1.12 * (1. + snow * .5), lights = vec3(0.);
  for (int i = 0; i < 8; i++) { if (i >= uTowns) break; float q = length(rel - uTown[i].xyz) / M, w = max(uTownR[i].x, 5. * length(rel) * uPx / M); lights += mix(vec3(1.,.50,.20), vec3(1.,.76,.44), uTownR[i].y) * uTown[i].w * (exp(-q * q / (w * w)) * .52 + exp(-q / (w * 1.5)) * .22 + .07 * exp(-q / min(w * 5., w * 1.6 + 1300.))) * (.50 + .9 * dot(col, vec3(.4,.4,.2))); }
  lights *= .62 / max(.62, max(lights.r, max(lights.g, lights.b))); return c + (n - was + lights * uNightGlow) * (1. - day);
}`;
export const ROAD_VERT = lineVert('uniform float uTrade; out vec4 vR, vE; out vec2 vW, vJ; out float vHalf, vHome, vM;', `float code = floor(Q.x / 8.); vHalf = Q.x - code * 8.; vec2 e = vec2(mod(code, 128.), floor(code / 128.)); vJ = step(e, vec2(126.5)); vec2 hs = max(vHalf + (e / 16. - 4.) * vJ, .2);
  half_ = side < 0. ? hs.x : hs.y; vE = vec4(hs, 0., 0.); vW = max(hs * M, .75 * px) / px + .5; vHome = R.w; lean = (side < 0. ? R.x : R.y) * half_ / vHalf; vR = vec4(Q.yzw, R.z);
  float thin = vHalf * M / (.75 * px); vR.x *= pow(min(1., thin), mix(.03, .38, uTrade)) * vFace * mix(1., smoothstep(350., 650., dist / M), Q.w); vM = side * max(half_, .75 * px / M) + side * .5 * px / M;      // too thin to see: paler, not wider, but only as far as the thread of trade takes over: a road that faded out and came back while one went down would be two things. Near by a bridge (region.js) shows its own deck; from further off, where the ground, drawn coarsely, can hide the bridge, the road goes on over it`);
export const ROAD_FRAG = white(`precision highp float; 
#define M ${M.toExponential(9)}
${NOISE_GLSL}${SMALL}${LIGHT_GLSL}${NIGHT}${COVER}${FLAT}
in vec2 vQ, vW, vJ; in vec3 vRel, vD; uniform float uOpen; in vec4 vR, vE; in float vS, vFace, vHalf, vHome, vM;       // vR: strength, how trodden, on a deck, snow | metres to the town it begins at | metres from the middle; how far it goes there, and whether another road goes on
void main() {
  bool left = vQ.x < 0.; float w = (vW.x + vW.y) * .5, h = left ? vE.x : vE.y, joined = left ? vJ.x : vJ.y, near = smoothstep(2.5, 9., w), m = vM, fm = fwidth(m), fine = near * smoothstep(1.3, .4, fwidth(vS)), n = noise(vec3(vS * .11, m * .45, 3.)).w, n2 = noise(vec3(vS * .73, m * 1.3, 9.)).w, y = abs(m + n * .35 * fine);
  float edge = mix(strip(vec2(vQ.x, left ? vW.x : vW.y)), smoothstep(h + .1 + fm * .5, h - .75 - fm * .5, y + n2 * .35 * fine), near);
  vec3 col = mix(vec3(.64,.53,.385), vec3(.72,.62,.475), vR.y);
  { float mine = left ? vW.x : vW.y; col = mix(mix(mix(vec3(.29,.140,.085), vec3(.36,.255,.175), smoothstep(1.4, 3., mine)), col, .55 * (1. - dayAt(vD))), col, .06 + .94 * max(sat(mine - 1.25 - abs(vQ.x) + .5 * joined * mine), .75 * smoothstep(1.7, 3.6, w))); }          // a hair of it is dark, and as it widens its sides stay dark, or it is lost on dry ground: earth on earth
  float shoulder = near * smoothstep(h - .95, h - .25, y) * (1. - joined); col = mix(col, vec3(.50,.42,.29), .45 * shoulder);
  float rut = smoothstep(.42, .10, abs(y - 1.2)) , grass = smoothstep(.55, .1, y) * (1. - vR.y) * (1. - max(vJ.x, vJ.y));
  col *= 1. - near * (.17 * rut * smoothstep(1.6, .5, fm) - .05 * n2 * fine); col = mix(col, vec3(.53,.52,.36), near * grass * smoothstep(1.6, .5, fm) * (.45 + .3 * n2 * fine)); col = mix(col, vec3(.90,.91,.92), smoothstep(.10, .32, vR.w) * .7);
  float a = edge * vR.x * mix(1., .93, near) * (1. - uOpen * smoothstep(9., 1., vHome));             // close by, it runs out into the square of the town
  gl_FragColor = vec4(haze(groundLight(col, vD, vRel, smoothstep(.10, .32, vR.w)), vRel, vD, 1.), 1.) * a;
}`);

/** Trade, drawn on the map: a fine line of ink in the dyes of the two towns, exactly on the road that the loads take, and on it the loads
 *  themselves, short pale strokes that run along the line, no wider than it, thin behind and full in front, more of them where more is carried; by night they are lanterns. A stitch has its
 *  place by the hour alone: nothing here is summed up while one looks on. Farther out there are half as many, faded over as one goes. */
export const TRADE_VERT = lineVert('out vec2 vT; out vec3 vC; out float vDay, vInk; flat out vec3 vL;', `vT = vec2(Q.x * vFace, Q.y); vL = vec3(Q.w, R.zw); vC = mix(folkDye(R.x), folkDye(R.y), Q.z); vDay = dayAt(d); vInk = .5 + .55 * Q.y; half_ = 1.7 * px / M;`);
export const TRADE_FRAG = white(`precision highp float; ${SMALL}${COVER}${FLAT} uniform float uTrade, uTime; uniform vec3 uStitch; in vec2 vQ, vT; in vec3 vC, vRel, vD; in float vS, vFace, vDay, vInk; flat in vec3 vL;       // vL: share of places taken there, back, seed
float stitches(float period, float way, float share, float mpp) { float x = vS / period - way * (uTime / 6. + vL.z * 7.), i = floor(x), there = step(hash1(mod(i, 4096.) * 1.7 + vL.z * 57. + way * 3.), share), u = way * (x - i - .5) * period / mpp, k = sat((u + 6.) / 10.); return there * sat(5. - u) * sat(k * 2.) * sat(mix(.15, min(1., vInk + .15), k) + .5 - abs(vQ.x)); }
void main() {
  float a = sat(vInk + .5 - abs(vQ.x)) * vT.x * uTrade * mix(.42, .85, vT.y), mpp = max(fwidth(vS), 1e-3); vec3 day = mix(vC * .42, vec3(.17,.12,.13), .35), night = mix(vC, vec3(1.,.72,.40), .5) * .45;
  vec4 ink = vec4(mix(night, day, vDay), mix(.35, 1., vDay)) * a;
  float go = max(stitches(uStitch.x, 1., vL.x, mpp), stitches(uStitch.x, -1., vL.y, mpp)), on = max(stitches(uStitch.x * 2., 1., vL.x, mpp), stitches(uStitch.x * 2., -1., vL.y, mpp)), b = mix(go, on, uStitch.y) * uStitch.z * vT.x;
  vec4 pale = vec4(mix(vec3(.74,.55,.32), mix(vC, vec3(.99,.94,.82), .8), vDay), mix(.6, 1., vDay)); gl_FragColor = ink * (1. - b) + pale * b;
}`);

/** Carts and boats, in true metres, seen through whatever stands before them. */
export const ROLL_VERT = `#define M ${M.toExponential(9)}
in vec4 aAt, aGo, aUp, aC; in vec4 aPart;    // place relative to the eye, how much of it is there | forward, metres rolled | up, snow | folk colour, seed
uniform float uAfloat, uTime; out vec3 vRel, vN, vD, vObj; flat out vec3 vFolk; flat out vec4 vS, vT; out vec4 vP; flat out float vPart, vThere;
void main() {
  vec3 p = position, n = normal, up = aUp.xyz, f = normalize(aGo.xyz - up * dot(aGo.xyz, up) * uAfloat), s = normalize(cross(f, up)); vec3 u = cross(s, f);
  if (aPart.w > 0.) { float a = -aGo.w / .7, c = cos(a), q = sin(a); vec2 o = vec2(-.4, aPart.w); p.xy = o + mat2(c, q, -q, c) * (p.xy - o); n.xy = mat2(c, q, -q, c) * n.xy; }
  else if (uAfloat > .5) { float r = sin(uTime * 1.3 + aC.a * 40.) * .05; p.z += p.y * r; p.y += sin(uTime * .9 + aC.a * 70.) * .06; }
  else if (p.x > 2.5) p.y += sin(aGo.w * 2.2 + p.x) * .04;
  vRel = aAt.xyz + (f * p.x + u * p.y + s * p.z) * M; vN = f * n.x + u * n.y + s * n.z; vD = up; vObj = position; vFolk = aC.rgb; vS = vec4(aC.a, 0., 1., aUp.w * .8); vT = vec4(.3, 0., 10., 0.); vP = vec4(aPart.yz, position.y + 1.2, n.y); vPart = aPart.x; vThere = aAt.w;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * vRel, 1.);
}`;
export const ROLL_FRAG = Region.BUILD_FRAG.replace('float there = 1.;', '').replace(/void main\(\)\s*{/, `flat in float vThere; ${FLAT}
void main() {
  float there = thinned(vThere);
  if (uFlat > .5) { gl_FragColor = vec4(vec3(1.), there); return; }`);

/** People on the move: a stroke of dye that grows from where they set out to where they arrive. */
export const MARCH_VERT = lineVert('flat out vec4 vT; flat out vec3 vC; flat out float vPx, vKm; out float vDay;', `vT = vec4(Q.xyz, R.w); vC = folkDye(R.x); vDay = dayAt(d); vT.w *= vFace; half_ = min((Q.y > .5 ? 7. : 5.) * px, R.y / 300. * .08) / M; vPx = half_ * M / px; vKm = half_ * M * 300000.;`);
export const MARCH_FRAG = `precision highp float; ${NOISE_GLSL}${SMALL}
uniform float uTime; in vec2 vQ; in float vS, vDay; flat in vec4 vT; flat in vec3 vC; flat in float vPx, vKm;        // vT: metres they have come, kind 0 settlers 1 raid 2 conquest, seed, strength
void main() {
  float ahead = (vT.x - vS) / vKm, Y = vQ.x / vPx, y = abs(Y), n = noise(vec3(vS / vKm * .5, Y * .8, vT.z * 9.)).w; float aa = 1.4 / vPx, a; vec3 c;
  if (vT.y > .5) {
    // a swept arrow: thin where they set out, broad behind the point
    float head = smoothstep(aa * 2., 0., y - ahead * .62) * step(0., ahead) * step(ahead, 1.6), w = mix(.10, .42, smoothstep(0., 1., vS / max(vT.x, 1.))), body = smoothstep(aa, -aa, y - w + n * .10) * step(1.5, ahead);
    a = max(head, body) * .85; c = mix(vC * .62, vec3(.36,.07,.07), .45 + .25 * n);
  } else {
    // families on the road: a string of small dots
    float run = vS / vKm / 1.25 - uTime * .55, q = length(vec2((fract(run) - .5) * 1.25, Y)); a = smoothstep(.42, .42 - aa * 1.2, q) * step(hash1(floor(run)), .8) * smoothstep(11., 0., ahead) * step(0., ahead) * .92; c = mix(vC, vec3(1.,.95,.85), .4 * smoothstep(.3, .0, q)) * mix(.55, 1., smoothstep(.42, .25, q));
  }
  a *= vT.w; float dark = 1. - vDay; gl_FragColor = vec4(mix(c, c * 1.1 + vec3(.25,.12,.04), dark), 1.) * a * vec4(vec3(1.), mix(1., .5, dark));
}`;

/** Who answers to whom: arcs that rise from a town and come down on its leader's. */
export const ARC_VERT = `${DYE_GLSL}
in vec4 aA, aB; in vec4 aP;       // from (relative to the eye) + hue | to + weight | seed, fade, start radius, end radius
uniform float uPx; uniform vec3 uEye; out vec2 vQ; flat out vec4 vP; flat out vec3 vC; out float vFar;
vec3 at(float t) { vec3 a = aA.xyz, b = aB.xyz, m = mix(a, b, t), up = normalize(uEye + mix(a, b, .5)); float l = length(b - a), h = 4. * t * (1. - t), g = 4. * t * (1. - t) * (1. - .5 * t); return m + up * h * (l * .22 + l * l * .125) + cross(up, normalize(b - a + 1e-7)) * g * l * (aP.x - .5) * .5; }
void main() {
  float t = position.x; vec3 p = at(t), q = at(t + .01) - at(t - .01), s = normalize(cross(normalize(p), normalize(q))); float w = (1.1 + 1.7 * aB.w) * (.45 + .9 * t) * uPx * length(p);
  p += s * position.y * w * 1.6; vQ = vec2(t, position.y); vP = aP; vP.z = length(aB.xyz - aA.xyz) / (uPx * length(p)); vC = folkDye(aA.w); vFar = dot(normalize(uEye + p), -normalize(p));
  gl_Position = aP.y <= .01 ? vec4(2., 2., 2., 1.) : projectionMatrix * vec4(mat3(viewMatrix) * p, 1.);
}`;
export const ARC_FRAG = `precision highp float; uniform float uTime, uDark; in vec2 vQ; flat in vec4 vP; flat in vec3 vC; in float vFar;
void main() {
  float y = abs(vQ.y), core = smoothstep(.62, .30, y), rim = smoothstep(1., .62, y), run = fract(vQ.x * vP.z / 90. - uTime * .30 + vP.x), pulse = pow(run, 4.) * smoothstep(1., .96, run);
  vec3 c = mix(vC * .55, mix(vC, vec3(1.,.93,.76), .65), pulse); float a = (core * (.50 + .50 * pulse) + rim * .22 * (1. - core)) * vP.y * smoothstep(0., .04, vQ.x);
  c = mix(mix(vec3(.16,.11,.10), c, core), c * mix(.95, 1.35, pulse), uDark); gl_FragColor = vec4(c, mix(1., .6, uDark)) * a;
}`;

// ---- towns, from afar ------------------------------------------------------------------------------------------------------
/** A town on the map: a ring of ink round a spot of its people's dye, a second ring round a great one. After dark it is a light instead: from high
 *  up a point, and as one comes down a pool of lamplight as wide as the town itself, until its windows are seen one by one. */
export const TOWN_VERT = `${SMALL}${LIGHT_GLSL}
in vec4 aAt, aUp, aC, aL; uniform float uPx; out vec2 vQ; flat out vec4 vC, vR; flat out float vDay;       // place relative to the eye, radius px | up, how great 0..1 | dye, strength of the mark | strength of its lamps, the town's true radius px
void main() {
  float dist = length(aAt.xyz), face = smoothstep(.05, .16, dot(aUp.xyz, -aAt.xyz / dist)); vDay = dayAt(aUp.xyz); vC = aC; vC.a *= face; vR = vec4(aAt.w, aUp.w, aL.x * face * smoothstep(.95, .75, vDay), max(aAt.w + 8., aL.y * 1.25));
  float R = max(aAt.w + 9., vR.z > .01 ? vR.w : 0.); if (face <= .01 || max(vC.a, vR.z) <= .01) { gl_Position = vec4(2., 2., 2., 1.); return; }
  vQ = position.xy * 2. * R; vec3 rel = (aAt.xyz + (uRight * position.x + uUp * position.y) * 2. * R * uPx * dist) * .98; gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const TOWN_FRAG = white(`precision highp float; ${SMALL}${FLAT} in vec2 vQ; flat in vec4 vC, vR; flat in float vDay;
void main() {
  float r = length(vQ), R = vR.x, dark = 1. - vDay, ink = sat(R + .5 - r), pit = sat(R - .75 - r), ring = vR.y > .5 ? sat(1.05 - abs(r - R - 2.4)) : 0., paper = sat(1. - (r - R - vR.y * 2.6) / 2.6) * .42;
  vec3 INK = vec3(.16,.11,.13), dye = mix(vC.rgb, vec3(1.,.95,.86), .18); vec3 c = mix(INK, dye, pit); float a = max(ink, ring);
  vec4 mark = vec4(mix(vec3(.95,.90,.80) * paper, mix(c, INK, ring * (1. - ink)), a), mix(paper, 1., a)) * vC.a;
  float lamp = vR.z * smoothstep(0., .5, dark), core = max(1.34, vR.w * .28 - 1.3), glow = sat(1. - r / vR.w); vec3 night = vec3(1.,.82,.52) * exp(-r * r * .5 / (core * core)) / (1. + (core - 1.34) * .20) + vec3(1.,.50,.19) * glow * glow * .45 / (1. + (core - 1.34) * .025);        // the wider the pool, the softer
  if (uFlat > .5) lamp = 0.;
  gl_FragColor = mix(mark, mark * .16, dark) + vec4(night * lamp, 0.);
}`);

// ---- marks of events --------------------------------------------------------------------------------------------------
export const MARK_VERT = `${SMALL}${LIGHT_GLSL}
in vec4 aAt, aUp, aM, aC;       // place relative to the eye + radius | up | style, age 0..1, strength, seed | colour + px of the radius
out vec2 vQ; flat out vec4 vM, vC; out float vDay;
void main() {
  if (aM.z <= .005) { gl_Position = vec4(2., 2., 2., 1.); return; }
  vec3 up = aUp.xyz, X = normalize(abs(up.z) < .98 ? vec3(-up.y, up.x, 0.) : vec3(0., -up.z, up.y)), Z = cross(X, up), o = (X * position.x + Z * position.y) * aAt.w * 2.; float c = dot(o, o) * .5;
  vec3 rel = aAt.xyz + o * (1. - c) - up * c; vQ = position.xy * 2.; vM = aM; vC = aC; vDay = dayAt(normalize(up + o)); rel *= .986;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const MARK_FRAG = `precision highp float; ${NOISE_GLSL}${SMALL}
uniform float uTime; in vec2 vQ; flat in vec4 vM, vC; in float vDay;
float ring(float r, float at, float w) { float x = (r - at) / w; return exp(-x * x); }
void main() {
  int k = int(vM.x + .5); float age = vM.y, s = vM.z, seed = vM.w, r = length(vQ), th = atan(vQ.y, vQ.x), aa = 1.5 / vC.w, dark = 1. - vDay, a = 0., glow = 0.;            // fine: how wide a drawn line is, however large the sign: a wide ring lies like a stain on the land
  if (r > 1.) discard;
  vec3 np = vec3(vQ * 2.2, seed * 16.), c = vC.rgb; float fine = min(.02, 2.6 / vC.w), n = noise(np).w, n2 = noise(np * 2.7).w, n3 = noise(np * 7.).w, open = 1. - pow(1. - age, 3.);
  if (k == 0) {                                  // something made or begun: a bloom of gold thread
    float R = .22 + .62 * open, spokes = pow(.5 + .5 * cos(th * 12. + seed * 6.), 5.);
    a = ring(r, R, fine + aa * .5) * .9 + ring(r, R * .62, fine * .8 + aa * .5) * .5 + spokes * smoothstep(R, R * .55, r) * smoothstep(R * .22, R * .4, r) * .75 + smoothstep(.12, .05, r) * .9; a *= pow(1. - age, .8);
    c = mix(c, vec3(1.,.93,.72), .35 * spokes + smoothstep(.12, .0, r)); glow = .9;
  } else if (k == 1) {                          // the ground shakes: small rings run outwards for as long as you look
    float z = 0.; for (int i = 0; i < 3; i++) { float p = fract(uTime * .30 + float(i) / 3.); z += ring(r * (1. + n * .05), p * .96, 1.05 / vC.w) * smoothstep(1., .55, p); }                // fine lines of ink: broad ones lay like a stain on land and sea
    float crack = smoothstep(min(.05, fine * 1.2) + aa, .0, abs(noise(vec3(vQ * 1.6, seed * 9. + 2.)).w)) * smoothstep(.26, .06, r); a = max(z, crack * .6) * (1. - age * .8); c = mix(vec3(.20,.13,.13), vec3(.62,.24,.14), smoothstep(.3, 0., r)); glow = .15;
  } else if (k == 2) {                          // fire: a ragged burnt patch with a living edge
    float R = .25 + .55 * sqrt(age), e = r + n * .30 + n2 * .16, burnt = smoothstep(R + .02, R - .22, e) * (.86 + .3 * n2 + .2 * n3); float edge = ring(e, R - .03, .05 + aa) * (1. - age) * sat(.62 + n3 * .9);
    float flick = .82 + .18 * sin(uTime * 7. + n3 * 5.); a = max(burnt * .72 * (1. - age * .6), edge); c = mix(vec3(.13,.09,.09), mix(vec3(.86,.27,.07), vec3(1.,.70,.28), sat(n3 + .4)) * flick, edge / max(a, .01)); glow = edge;
  } else if (k == 3) {                          // flood
    float R = .30 + .55 * open, e = r + n * .32 + n2 * .10, w = smoothstep(R, R - .06, e), rip = .5 + .5 * sin(e * 46. - uTime * 3.); w *= smoothstep(R, R - .22, e) * .5 + .5; a = w * (.52 + .14 * rip) * (1. - age); c = mix(vec3(.22,.40,.47), vec3(.70,.82,.82), ring(e, R - .03, .025) * .4 + rip * .18);
  } else if (k == 4) {                          // drought: the ground opens
    vec2 g = vQ * 9. + vec2(n2, n) * .5, id = floor(g); float d1 = 9., d2 = 9.;                // plates of dried mud; the cracks are where two are equally near
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { vec2 o = vec2(float(i), float(j)), q = id + o; float h = hash1(dot(q, vec2(1.7, 9.3)) + seed * 31.), l = length(o + .5 + (vec2(h, hash1(h * 91. + 3.)) - .5) * .8 - fract(g)); if (l < d1) { d2 = d1; d1 = l; } else d2 = min(d2, l); }
    float w = smoothstep(.05 + aa * 9., .0, d2 - d1); a = (w * .42 + .26 + n3 * .05) * smoothstep(.95, .35, r + n * .3) * (1. - age); c = mix(vec3(.84,.62,.34), vec3(.42,.26,.16), w);
  } else if (k == 5) {                          // frost: needles
    float R = .30 + .55 * open, e = r + n * .32, in0 = smoothstep(R, R - .30, e), v1 = abs(noise(vec3(vQ * 3.1 + n2 * .35, seed * 5.)).w), v2 = abs(noise(vec3(vQ * 7.3, seed * 9.)).w), fern = max(smoothstep(.055, .0, v1), smoothstep(.06, .0, v2) * .7);
    a = in0 * (.34 + .66 * fern + .2 * n3) * (1. - age * age); c = mix(vec3(.66,.79,.88), vec3(.98,.99,1.), sat(fern + in0 * .3)); glow = .25;
  } else if (k == 6) {                          // loss: a ring that has broken, whose pieces drift apart and fade
    float N = 7., q = th / 6.28318 * N + seed * N, i = floor(q), h = hash1(mod(i, N) * 3.7 + seed * 50.), u = q - i - .5, R = .56 + .06 * h + open * (.10 + .16 * h), tilt = (h - .5) * .30 * open, y = r - R - u * tilt, gap = .5 - (.05 + .13 * open * (.5 + h)), ends = smoothstep(0., aa * 1.2, (gap - abs(u)) * r * 6.28318 / N);
    float line = smoothstep(fine * 1.15 + aa * .5, fine * 1.15 - aa * .5, abs(y)) * ends, pale = smoothstep(fine * 3.6 + aa, fine * 1.2, abs(y)) * ends * .34; a = max(line, pale) * pow(1. - age, .6); c = mix(vec3(.95,.90,.80), c * .62, line / max(max(line, pale), .01));
  } else if (k == 7) {                          // where a stone fell
    float flash = exp(-age * 26.), R = .12 + .80 * open; a = ring(r * (1. + n * .04), R, fine + aa * .5) * (1. - age) + smoothstep(.30, .05, r + n * .10) * .85 * (1. - age * .4) + flash; c = mix(mix(vec3(.17,.10,.09), vec3(1.,.55,.18), smoothstep(.22, .0, r) * (1. - age)), vec3(1.,.96,.85), sat(flash * 1.4)); glow = flash + smoothstep(.22, 0., r) * (1. - age);
  } else if (k == 8) {                          // blows struck
    float z = 0.; for (int i = 0; i < 4; i++) { float an = seed * 6. + float(i) * .83 + (i > 1 ? .5 : 0.), h = hash1(seed * 31. + float(i)); vec2 u = vec2(cos(an), sin(an)), q = vec2(dot(vQ, u), dot(vQ, vec2(-u.y, u.x)) + (h - .5) * .24), l = vec2(.62 + .2 * h, .045); z = max(z, smoothstep(1., .78, length(q / l)) * smoothstep(0., .12, age * 3. - float(i) * .22 + .15)); }
    float spat = smoothstep(.62, .72, n3 + .5) * smoothstep(.9, .3, r); a = max(z, spat * .6) * (1. - age); c = mix(vec3(.50,.07,.07), vec3(.97,.88,.74), z * smoothstep(.8, 1., z) * .5); glow = .25;
  } else if (k == 9) {                          // a people parts: a seam tears
    vec2 u = vec2(cos(seed * 6.28), sin(seed * 6.28)); float x = dot(vQ, u), y = dot(vQ, vec2(-u.y, u.x)) + n * .16 + n3 * .05, gap = .02 + .20 * open * (1. - x * x); float tear = smoothstep(gap + aa, gap - aa, abs(y)) * smoothstep(1., .7, abs(x)), st = smoothstep(.35, .6, abs(fract(x * 11.) - .5) * 2.) * ring(abs(y), gap + .06, .035 + aa); a = max(tear * .85, st * .8) * (1. - age) * step(r, .95); c = mix(c, vec3(.15,.09,.10), tear);
  } else {                                         // two become one, a way opens: a knot is tied
    float w = .30, d1 = abs(length(vQ - vec2(w * (1. - open * .5), 0.)) - .34), d2 = abs(length(vQ + vec2(w * (1. - open * .5), 0.)) - .34); a = max(smoothstep(.04 + aa, .015, d1), smoothstep(.04 + aa, .015, d2)) * (1. - age); c = mix(c, vec3(1.,.93,.75), .3); glow = .5;
  }
  if (k == 1 || k == 6 || k == 8) c = mix(c, vec3(.60,.57,.55), dark * .8);                    // drawn lines are ink by day; on the dark cloth of the night they are chalk
  a = sat(a) * s; vec3 lit = c * mix(1., k == 1 || k == 6 || k == 8 ? .7 : .22 + glow * 1.1, dark); gl_FragColor = vec4(lit, mix(1., mix(.75, .15, sat(glow)), dark)) * a;
}`;

/** What stands above the ground: plumes, flames, a falling star, a finger of light. */
export const PLUME_VERT = `float sat(float x) { return clamp(x, 0., 1.); }
${LIGHT_GLSL}
in vec4 aAt, aUp, aM, aC;       // foot relative to the eye + height | up + width | style, age, strength, seed | colour, time offset
uniform vec3 uBack; out vec2 vQ; flat out vec4 vM; flat out vec3 vC; out float vDay; flat out float vAsp;
void main() {
  if (aM.z <= .005) { gl_Position = vec4(2., 2., 2., 1.); return; }
  // seen from straight above a plume would vanish; it leans towards the top of the picture instead, as on old maps
  vec3 up = normalize(aUp.xyz + uUp * .85 * sat(dot(aUp.xyz, uBack))), side = normalize(cross(up, uBack)), rel = aAt.xyz * .985 + up * position.y * aAt.w + side * position.x * aUp.w;
  vQ = position.xy; vM = aM; vC = aC.rgb; vDay = dayAt(aUp.xyz); vAsp = aAt.w / aUp.w; gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`
export const PLUME_FRAG = `precision highp float; ${NOISE_GLSL}${SMALL}
uniform float uTime; in vec2 vQ; flat in vec4 vM; flat in vec3 vC; in float vDay; flat in float vAsp;
void main() {
  int k = int(vM.x + .5); float x = vQ.x * 2., y = vQ.y, age = vM.y, s = vM.z, dark = 1. - vDay, a = 0., add = 0.; vec3 c = vC;
  if (k == 0) {                                  // eruption: a boiling column that spreads into an anvil and drifts
    float up = min(1., age * 6. + .25), w = mix(.13, .26, y) + .50 * smoothstep(.46, .92, y); vec3 q = vec3(x * 2.1, y * vAsp * 2.3 - uTime * .35, vM.w * 9.); float n = noise(q).w * .62 + noise(q * 2.3 + vec3(0., -uTime * .3, 0.)).w * .42 + noise(q * 5.1).w * .24;
    x += smoothstep(.3, 1., y) * .16; float e = abs(x) / w + n * 1.05; a = smoothstep(1.08, .74, e) * smoothstep(up, up - .16, y + n * .1) * smoothstep(-.02, .05, y - x * x * .6) * smoothstep(.90, .74, y + n * .05); 
    float lit = sat(.50 - x / w * .34 + n * 1.25); c = mix(vec3(.20,.17,.18), vec3(.72,.66,.62), lit); float hot = smoothstep(.34, .0, y + n * .12) * smoothstep(1., .2, e); c = mix(c, mix(vec3(.95,.28,.06), vec3(1.,.80,.35), hot), hot); add = hot; a *= .94 * (1. - age * age);
  } else if (k == 1) {                          // flames
    vec3 q = vec3(x * 2.2, y * 2.4 - uTime * 1.5, vM.w * 9.); float n = noise(q).w * .6 + noise(q * 2.4).w * .35, w = .78 * (1. - y) * (.75 + .3 * sin(vM.w * 40. + floor((x + 1.) * 2.5) * 2.)); float e = abs(x) + n * .55; a = smoothstep(w + .1, w - .22, e) * smoothstep(1., .5, y + n * .35) * smoothstep(-.03, .06, y - x * x * .12); c = mix(vec3(.88,.22,.05), vec3(1.,.86,.42), smoothstep(.7, .05, e + y * .7)); add = .75; a *= (1. - age) * .95;
  } else if (k == 2) {                          // a star falling; age runs 0..1 until it lands
    float at = 1. - age, X = x - (y - 0.) * .0, tail = smoothstep(at + .55, at, y) * step(at, y), core = exp(-X * X * 90.), halo = exp(-X * X * 14.); a = tail * (core + halo * .35) + exp(-(X * X * 30. + (y - at) * (y - at) * vAsp * vAsp * 30.)) ; c = mix(vec3(1.,.55,.2), vec3(1.,.97,.88), core * tail); add = 1.; a = sat(a);
  } else {                                         // the hand from above
    float w = .16 + .5 * (1. - y) * .5; a = exp(-x * x / (w * w)) * smoothstep(1., .55, y) * smoothstep(-.03, .05, y) * (.65 + .2 * sin(uTime * 2. + y * 14.)) * (1. - age); add = .9;
  }
  a = sat(a) * s; c *= mix(1., mix(.16, 1.15, add), dark); gl_FragColor = vec4(c, mix(1., .35, add * max(dark, .4))) * a;
}`;

/** The dark under a cart: without it a cart hovers. It shares the carts' own numbers. */
export const SHADE_VERT = `#define M ${M.toExponential(9)}
${SMALL}${LIGHT_GLSL}
in vec4 aAt, aGo, aUp; out vec2 vQ; flat out float vA;
void main() { vec3 f = normalize(aGo.xyz), s = normalize(cross(f, aUp.xyz)); vQ = position.xy * 2.; vA = aAt.w * mix(.22, .42, dayAt(aUp.xyz)); vec3 rel = aAt.xyz + (f * (position.x * 8.4 + 1.2) + s * position.y * 3.3 + aUp.xyz * .06) * M; float dist = length(rel); rel *= 1. - .12 * M / max(dist, 4. * M) - .002; gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.); }`;
export const SHADE_FRAG = `precision highp float; in vec2 vQ; flat in float vA; void main() { vec2 q = abs(vQ); float a = smoothstep(1., .45, q.y) * smoothstep(1., .72, q.x) * (vQ.x > .1 ? .6 : 1.); gl_FragColor = vec4(0., 0., 0., a * vA); }`;
