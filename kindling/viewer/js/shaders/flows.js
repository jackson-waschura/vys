// Moving things on the map: trade, roads, marches, lines of authority, and the marks events leave.
// All of these blend as "premultiplied": colour * a, a. By day they are pigment on the cloth, by night they give light.
import { FIELD_GLSL } from '../textures.js';
import { NOISE_GLSL, DYE_GLSL } from './globe-common.js';
import { GROUND_GLSL, LIGHT_GLSL } from './region.js';

const SMALL = GROUND_GLSL.slice(GROUND_GLSL.indexOf('float sat'));
/** Points of a way, stored as coarse + fine parts: row = way, two texels per point. */
const WAY_GLSL = (P, ROWS) => /* glsl */`
precision highp sampler2DArray;
uniform highp sampler2DArray uWays; uniform vec3 uEyeHi, uEyeLo;
vec3 wayDir(int w, int i) { return texelFetch(uWays, ivec3(clamp(i, 0, ${P - 1}) * 2, w % ${ROWS}, w / ${ROWS}), 0).xyz; }
vec3 wayRel(int w, int i) { ivec3 q = ivec3(clamp(i, 0, ${P - 1}) * 2, w % ${ROWS}, w / ${ROWS}); return (texelFetch(uWays, q, 0).xyz - uEyeHi) + (texelFetch(uWays, q + ivec3(1, 0, 0), 0).xyz - uEyeLo); }
/** Smooth curve through the points, on the unit sphere, relative to the eye. t 0..1; also the direction of travel. */
vec3 wayAt(int w, float t, out vec3 along) {
  float u = clamp(t, 0., 1.) * ${(P - 1).toFixed(1)}; int i = min(int(u), ${P - 2}); float f = u - float(i);
  vec3 a = wayRel(w, i - 1), b = wayRel(w, i), c = wayRel(w, i + 1), d = wayRel(w, i + 2);
  along = normalize((c - a) * (1. - f) + (d - b) * f + (c - b) * 1e-3);
  return b + .5 * f * (c - a + f * (2. * a - 5. * b + 4. * c - d + f * (3. * (b - c) + d - a)));
}`;

export const threadVert = (P, ROWS) => `${FIELD_GLSL}${GROUND_GLSL}${DYE_GLSL}${LIGHT_GLSL}${WAY_GLSL(P, ROWS)}
in vec4 aL, aT, aH;       // way, km, seed, fade | t/week there and back: frame a, frame b | hue at each end, -, -
uniform float uPx, uLeast, uUnit;       // uUnit: t/week that count as one
out vec2 vQ; out float vS; flat out vec4 vT; flat out vec3 vCa, vCb; out vec3 vD; flat out vec2 vK; out float vDay;
void main() {
  vec2 t = mix(aT.xy, aT.zw, uMix); float most = t.x + t.y, show = smoothstep(uLeast * .45, uLeast * 1.8, most) * aL.w;
  if (show <= .01) { gl_Position = vec4(2., 2., 2., 1.); return; }
  int w = int(aL.x + .5); vec3 along, rel = wayAt(w, position.x, along), eye = uEyeHi + uEyeLo, d = normalize(eye + rel);
  float dist = length(rel); vec3 V = -rel / dist;
  float face = smoothstep(.05, .16, dot(d, V));                            // fades towards the horizon; one hidden end must not fling the strip away
  float wide = (2.6 + 1.5 * log2(1. + most / max(uLeast, .02 * uUnit))) * uPx * dist; wide = min(wide, 7. * uPx * dist);
  rel += normalize(cross(d, along)) * position.y * wide + d * (max(metresAt(d), 0.) * RELIEF * M);
  rel *= .985;
  vQ = vec2(position.y * wide / (uPx * dist), face); vS = position.x * aL.y; vT = vec4(t, show, aL.z); vCa = folkDye(aH.x); vCb = folkDye(aH.y); vD = d; vK = vec2(aL.y, 0.); vDay = dayAt(d);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const THREAD_FRAG = `precision highp float; ${SMALL}
uniform float uOff, uGap, uStrength, uUnit; in vec2 vQ; in float vS; flat in vec4 vT; flat in vec3 vCa, vCb; in vec3 vD; flat in vec2 vK; in float vDay;
// loads on one lane; o = where along the lane, y = pixels from its middle
vec2 beads(float o, float y, float t, float seed) {
  float lv = log2(uGap), l0 = floor(lv), fr = lv - l0, sp = exp2(l0), dens = sat(.10 + .20 * log2(1. + t * 2. / uUnit)); vec2 sum = vec2(0.);
  float k = floor(o / sp), f = o / sp - k, id = k * sp;                     // the finest loads; every other one stays when seen from higher up
  float odd = step(.5, fract(k * .5)), on = step(hash1(id * .37 + seed * 57.), dens) * (1. - odd * fr);
  float px = (f - .72) * sp / uGap * 30.;                                  // pixels ahead of the head
  float head = exp(-(px * px * (px > 0. ? .30 : .05)) - y * y * .42), tail = px < 0. ? exp(px * .13 - y * y * .8) : 0.;
  return vec2(head, tail) * on;
}
void main() {
  float side = 1.35, s = vS; vec2 a = beads(s - uOff, vQ.x - side, vT.x, vT.w), b = beads(vK.x - s - uOff, vQ.x + side, vT.y, vT.w + .5);
  float ends = smoothstep(0., .05, s / vK.x) * smoothstep(1., .95, s / vK.x), dark = 1. - vDay;
  float line = exp(-vQ.x * vQ.x * .55) * .34;
  vec3 mixc = mix(vCa, vCb, s / vK.x), thread = mixc * .52;
  float heads = a.x + b.x, tails = a.y + b.y; vec3 hc = (vCa * (a.x + a.y) + vCb * (b.x + b.y)) / max(a.x + b.x + tails, 1e-3);
  vec3 day = thread * line * (1. - sat(heads)) + (hc * .62 * tails * .75) * (1. - sat(heads)) + mix(hc, vec3(1.,.93,.74), .55) * sat(heads);
  float da = max(max(line, tails * .75), sat(heads));
  // after dark the loads carry lanterns
  vec3 lamp = mix(vec3(1.,.68,.30), hc * 1.5, .22) * mix(.50, 1., smoothstep(.02, 1., uUnit)), night = lamp * (heads * 1.15 + tails * .38 + line * .10);
  float k = ends * vT.z * uStrength * vQ.y;
  gl_FragColor = vec4(mix(day, night, dark), da * mix(1., .12, dark)) * k;
}`;

/** Trodden earth close up. */
export const roadVert = (P, ROWS) => `${FIELD_GLSL}${GROUND_GLSL}${WAY_GLSL(P, ROWS)}
in vec4 aL, aEa, aEb;       // way, km, seed, fade | from the road's end to the town's gate (world units), xyz, and how far the town reaches
uniform float uK; out vec3 vRel, vD; out vec4 vV; flat out vec2 vUse;
void main() {
  int w = int(aL.x + .5); vec3 along, rel = wayAt(w, position.x, along), d = normalize(uEyeHi + uEyeLo + rel);
  float s = position.x * aL.y / 300., e = (1. - position.x) * aL.y / 300.;
  rel += aEa.xyz * smoothstep(aEa.w * 5. + 1e-9, aEa.w, s) + aEb.xyz * smoothstep(aEb.w * 5. + 1e-9, aEb.w, e);
  d = normalize(uEyeHi + uEyeLo + rel); float use = field(2, d).r;
  float half0 = mix(1.5, 3.4, use) * uK;
  rel += normalize(cross(d, along)) * position.y * half0 * M + d * (max(metresAt(d), 0.) * RELIEF * M);
  rel *= .9966 - 1. * M / max(length(rel), 6. * M);
  vRel = rel; vD = d; float in0 = max(aEa.w * .96, 1e-9), in1 = max(aEb.w * .96, 1e-9);
  vV = vec4(position.y, position.x * aL.y * 1000. / exp2(floor(log2(uK) + .5)), smoothstep(in0 * .85, in0, s) * smoothstep(in1 * .85, in1, e) * aL.w, field(0, d).g); vUse = vec2(use, aL.z);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const ROAD_FRAG = `precision highp float; ${NOISE_GLSL}${SMALL}${LIGHT_GLSL}
uniform float uShow; in vec3 vRel, vD; in vec4 vV; flat in vec2 vUse;
void main() {
  float n = noise(vec3(vV.y * .05, vV.x * .4, vUse.y * 16.)).w, n2 = noise(vec3(vV.y * .31, vV.x * 1.4, 3.)).w, x = abs(vV.x + n * .25);
  float a = smoothstep(1., .62, x + n2 * .15); vec3 col = mix(vec3(.80,.70,.565), vec3(.61,.505,.405), smoothstep(.22, .0, abs(x - .42)) * .75 + n2 * .2);
  col = mix(col, vec3(.735,.660,.560) * (1. + .15 * n2), smoothstep(.55, .85, vUse.x));                                        // the great roads are paved
  col = mix(col, vec3(.90,.91,.92), smoothstep(.40, .60, vV.w) * .7);
  float al = a * uShow * vV.z * mix(.55, .95, vUse.x); gl_FragColor = vec4(haze(light(col, vD, vD, 1.), vRel, vD, 1.) * al, al);
}`;

/** People on the move: a stroke of dye that grows from where they set out to where they arrive. */
export const marchVert = (P, ROWS) => `${FIELD_GLSL}${GROUND_GLSL}${DYE_GLSL}${LIGHT_GLSL}${WAY_GLSL(P, ROWS)}
in vec4 aL, aT;       // way, km, seed, fade | how far they have come 0..1, kind 0 settlers 1 raid 2 conquest, hue, age 0..1
uniform float uPx; out vec2 vQ; flat out vec4 vT; flat out vec3 vC; flat out float vKm, vPx; out float vDay;
void main() {
  if (aL.w <= .01) { gl_Position = vec4(2., 2., 2., 1.); return; }
  int w = int(aL.x + .5); vec3 along, rel = wayAt(w, position.x, along), d = normalize(uEyeHi + uEyeLo + rel); float dist = length(rel);
  float px = uPx * dist, wide = min((aT.y > .5 ? 12. : 8.) * px, aL.y / 300. * .10);
  rel += normalize(cross(d, along)) * position.y * wide + d * (max(metresAt(d), 0.) * RELIEF * M); rel *= .984;
  vQ = vec2(position.x, position.y); vT = vec4(aT.xyw, aL.w); vC = folkDye(aT.z); vKm = aL.y / 300. / wide; vPx = wide / px; vDay = dayAt(d);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const MARCH_FRAG = `precision highp float; ${NOISE_GLSL}${SMALL}
uniform float uTime; in vec2 vQ; flat in vec4 vT; flat in vec3 vC; flat in float vKm, vPx; in float vDay;
void main() {
  float ahead = (vT.x - vQ.x) * vKm, y = abs(vQ.y), n = noise(vec3(vQ.x * vKm * .7, vQ.y * .8, vT.x * .2 + vC.r * 9.)).w; float aa = 1.4 / vPx, a; vec3 c;
  if (vT.y > .5) {
    // a swept arrow: thin where they set out, broad behind the point
    float head = smoothstep(aa * 2., 0., y - ahead * .62) * step(0., ahead) * step(ahead, 1.6), w = mix(.10, .42, smoothstep(0., 1., vQ.x / max(vT.x, .05))), body = smoothstep(aa, -aa, y - w + n * .12) * step(1.5, ahead);
    a = max(head, body) * .92; c = mix(vC * .62, vec3(.36,.07,.07), .45 + .25 * n); float edge = max(smoothstep(aa * 2.5, 0., abs(y - w)) * step(1.5, ahead), 0.); c = mix(c, vec3(.97,.90,.78), edge * .55);
  } else {
    // families on the road: a string of small dots with a soft stain behind them
    float run = vQ.x * vKm / 1.05 - uTime * .55, dotd = length(vec2(fract(run) - .5, vQ.y * .9)) , crowd = smoothstep(.36, .36 - aa * 1.2, dotd) * step(hash1(floor(run)), .85) * smoothstep(9., 0., ahead) * step(0., ahead);
    float stain = smoothstep(.55, 0., y + n * .2) * step(0., ahead) * .30; a = max(crowd * .95, stain); c = mix(vC * .8, mix(vC, vec3(1.,.95,.85), .55), crowd);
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

// ---- lamps ------------------------------------------------------------------------------------------------------------------
/** One small light for every place where people live, so that they can be found after dark from high up. It says that
 *  somebody is there and a little about how many; it is never larger than a few pixels. */
export const LAMP_VERT = `${FIELD_GLSL}${GROUND_GLSL}${LIGHT_GLSL}
in vec4 aAt; uniform float uPx, uLamps; uniform vec3 uEyeHi, uEyeLo; out vec2 vQ; flat out float vA;       // unit vector, people
void main() {
  vec3 d = aAt.xyz, eye = uEyeHi + uEyeLo, rel = d * (1. + max(metresAt(d), 0.) * RELIEF * M) - eye; float dist = length(rel), big = log2(1. + aAt.w / 12.);
  vA = (1. - dayAt(d)) * uLamps * smoothstep(.06, .18, dot(d, -rel / dist)) * min(1., .42 + .11 * big);
  if (vA <= .01) { gl_Position = vec4(2., 2., 2., 1.); return; }
  rel += (uRight * position.x + uUp * position.y) * 2. * (3.2 + .62 * big) * uPx * dist; rel *= .985; vQ = position.xy * 2.;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const LAMP_FRAG = `precision highp float; in vec2 vQ; flat in float vA;
void main() { float r = dot(vQ, vQ), core = exp(-r * 11.), halo = max(0., 1. - r); gl_FragColor = vec4((vec3(1.,.80,.50) * core * 1.1 + vec3(1.,.52,.20) * halo * halo * .30) * vA, 0.); }`;

// ---- marks of events --------------------------------------------------------------------------------------------------
export const MARK_VERT = `${FIELD_GLSL}${GROUND_GLSL}${LIGHT_GLSL}
in vec4 aAt, aUp, aM, aC;       // place relative to the eye + radius | up + ground m | style, age 0..1, strength, seed | colour + px of the radius
out vec2 vQ; flat out vec4 vM, vC; out float vDay, vLand;
void main() {
  if (aM.z <= .005) { gl_Position = vec4(2., 2., 2., 1.); return; }
  vec3 up = aUp.xyz, X = normalize(vec3(-up.y, up.x, 1e-6)), Z = cross(X, up), o = (X * position.x + Z * position.y) * aAt.w * 2.; float c = dot(o, o) * .5;
  vec3 d = normalize(up + o); float m = metresAt(d); vec3 rel = aAt.xyz + o * (1. - c) + up * ((max(m, 0.) - aUp.w) * RELIEF * M - c);
  vQ = position.xy * 2.; vM = aM; vC = aC; vDay = dayAt(d); vLand = m; rel *= .986 ;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const MARK_FRAG = `precision highp float; ${NOISE_GLSL}${SMALL}
uniform float uTime; in vec2 vQ; flat in vec4 vM, vC; in float vDay, vLand;
float ring(float r, float at, float w) { float x = (r - at) / w; return exp(-x * x); }
void main() {
  int k = int(vM.x + .5); float age = vM.y, s = vM.z, seed = vM.w, r = length(vQ), th = atan(vQ.y, vQ.x), aa = 1.5 / vC.w, dark = 1. - vDay, a = 0., glow = 0.;
  if (r > 1.) discard;
  vec3 np = vec3(vQ * 2.2, seed * 16.), c = vC.rgb; float n = noise(np).w, n2 = noise(np * 2.7).w, n3 = noise(np * 7.).w, open = 1. - pow(1. - age, 3.);
  if (k == 0) {                                  // something made or begun: a bloom of gold thread
    float R = .22 + .62 * open, spokes = pow(.5 + .5 * cos(th * 12. + seed * 6.), 5.);
    a = ring(r, R, .022 + aa) * .9 + ring(r, R * .62, .016 + aa) * .5 + spokes * smoothstep(R, R * .55, r) * smoothstep(R * .22, R * .4, r) * .75 + smoothstep(.12, .05, r) * .9; a *= pow(1. - age, .8);
    c = mix(c, vec3(1.,.93,.72), .35 * spokes + smoothstep(.12, .0, r)); glow = .9;
  } else if (k == 1) {                          // the ground shakes: rings run outwards for as long as you look
    float z = 0.; for (int i = 0; i < 4; i++) { float p = fract(uTime * .30 + float(i) * .25); z += ring(r * (1. + n * .05), p, .012 + aa + p * .012) * (1. - p) * (1. - p); }
    float crack = smoothstep(.05 + aa, .0, abs(noise(vec3(vQ * 1.6, seed * 9. + 2.)).w)) * smoothstep(.55, .1, r) ; a = max(z, crack * .75) * (1. - age * .8); c = mix(vec3(.20,.13,.13), vec3(.62,.24,.14), smoothstep(.3, 0., r)); glow = .15;
  } else if (k == 2) {                          // fire: a ragged burnt patch with a living edge
    float R = .25 + .55 * sqrt(age), e = r + n * .30 + n2 * .16, burnt = smoothstep(R + .02, R - .22, e) * (.86 + .3 * n2 + .2 * n3); float edge = ring(e, R - .03, .05 + aa) * (1. - age) * sat(.62 + n3 * .9);
    float flick = .82 + .18 * sin(uTime * 7. + n3 * 5.); a = max(burnt * .72 * (1. - age * .6), edge); c = mix(vec3(.13,.09,.09), mix(vec3(.86,.27,.07), vec3(1.,.70,.28), sat(n3 + .4)) * flick, edge / max(a, .01)); glow = edge;
  } else if (k == 3) {                          // flood
    float R = .30 + .55 * open, e = r + n * .32 + n2 * .10, w = smoothstep(R, R - .06, e), rip = .5 + .5 * sin(e * 46. - uTime * 3.); a = w * (.62 + .16 * rip) * (1. - age); c = mix(vec3(.22,.40,.47), vec3(.70,.82,.82), ring(e, R - .03, .025) + rip * .18);
  } else if (k == 4) {                          // drought: the ground opens
    vec2 g = vQ * 9. + vec2(n2, n) * .5, id = floor(g); float d1 = 9., d2 = 9.;                // plates of dried mud; the cracks are where two are equally near
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { vec2 o = vec2(float(i), float(j)), q = id + o; float h = hash1(dot(q, vec2(1.7, 9.3)) + seed * 31.), l = length(o + .5 + (vec2(h, hash1(h * 91. + 3.)) - .5) * .8 - fract(g)); if (l < d1) { d2 = d1; d1 = l; } else d2 = min(d2, l); }
    float w = smoothstep(.05 + aa * 9., .0, d2 - d1); a = (w * .42 + .26 + n3 * .05) * smoothstep(.95, .35, r + n * .3) * (1. - age) * smoothstep(-20., 20., vLand); c = mix(vec3(.84,.62,.34), vec3(.42,.26,.16), w);
  } else if (k == 5) {                          // frost: needles
    float R = .30 + .55 * open, e = r + n * .32, in0 = smoothstep(R, R - .30, e), v1 = abs(noise(vec3(vQ * 3.1 + n2 * .35, seed * 5.)).w), v2 = abs(noise(vec3(vQ * 7.3, seed * 9.)).w), fern = max(smoothstep(.055, .0, v1), smoothstep(.06, .0, v2) * .7);
    a = in0 * (.34 + .66 * fern + .2 * n3) * (1. - age * age); c = mix(vec3(.66,.79,.88), vec3(.98,.99,1.), sat(fern + in0 * .3)); glow = .25;
  } else if (k == 6) {                          // loss: a blot that spreads and dries
    float R = .16 + .50 * open, fing = noise(vec3(cos(th), sin(th), seed * 4.) * 2.6).w * .30 + noise(vec3(cos(th), sin(th), seed * 7.) * 6.).w * .12, e = r - fing, in0 = smoothstep(R, R - .05 - aa, e); float dry = ring(e, R - .03, .03 + aa);
    a = (in0 * (.62 - .25 * age) + dry * .3) * pow(1. - age, .6); c = mix(c, c * .55, dry);
  } else if (k == 7) {                          // where a stone fell
    float flash = exp(-age * 26.), R = .12 + .80 * open; a = ring(r, R, .02 + aa + .03 * age) * (1. - age) + smoothstep(.30, .05, r + n * .10) * .85 * (1. - age * .4) + flash; c = mix(mix(vec3(.17,.10,.09), vec3(1.,.55,.18), smoothstep(.22, .0, r) * (1. - age)), vec3(1.,.96,.85), sat(flash * 1.4)); glow = flash + smoothstep(.22, 0., r) * (1. - age);
  } else if (k == 8) {                          // blows struck
    float z = 0.; for (int i = 0; i < 4; i++) { float an = seed * 6. + float(i) * .83 + (i > 1 ? .5 : 0.), h = hash1(seed * 31. + float(i)); vec2 u = vec2(cos(an), sin(an)), q = vec2(dot(vQ, u), dot(vQ, vec2(-u.y, u.x)) + (h - .5) * .24), l = vec2(.62 + .2 * h, .045); z = max(z, smoothstep(1., .55, length(q / l)) * smoothstep(0., .12, age * 3. - float(i) * .22 + .15)); }
    float spat = smoothstep(.62, .72, n3 + .5) * smoothstep(.9, .3, r); a = max(z, spat * .6) * (1. - age); c = mix(vec3(.50,.07,.07), vec3(.97,.88,.74), z * smoothstep(.8, 1., z) * .5); glow = .25;
  } else if (k == 9) {                          // a people parts: a seam tears
    vec2 u = vec2(cos(seed * 6.28), sin(seed * 6.28)); float x = dot(vQ, u), y = dot(vQ, vec2(-u.y, u.x)) + n * .16 + n3 * .05, gap = .02 + .20 * open * (1. - x * x); float tear = smoothstep(gap + aa, gap - aa, abs(y)) * smoothstep(1., .7, abs(x)), st = smoothstep(.35, .6, abs(fract(x * 11.) - .5) * 2.) * ring(abs(y), gap + .06, .035 + aa); a = max(tear * .85, st * .8) * (1. - age) * step(r, .95); c = mix(c, vec3(.15,.09,.10), tear);
  } else {                                         // two become one, a way opens: a knot is tied
    float w = .30, d1 = abs(length(vQ - vec2(w * (1. - open * .5), 0.)) - .34), d2 = abs(length(vQ + vec2(w * (1. - open * .5), 0.)) - .34); a = max(smoothstep(.04 + aa, .015, d1), smoothstep(.04 + aa, .015, d2)) * (1. - age); c = mix(c, vec3(1.,.93,.75), .3); glow = .5;
  }
  a = sat(a) * s; vec3 lit = c * mix(1., .22 + glow * 1.1, dark); gl_FragColor = vec4(lit, mix(1., mix(.75, .15, sat(glow)), dark)) * a;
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
    x += smoothstep(.3, 1., y) * .16; float e = abs(x) / w + n * 1.05; a = smoothstep(1.08, .74, e) * smoothstep(up, up - .16, y + n * .1) * smoothstep(-.02, .05, y - x * x * .6) * smoothstep(1., .90, y + n * .08); 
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
