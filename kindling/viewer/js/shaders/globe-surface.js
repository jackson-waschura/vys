// The cloth itself, and the water that runs over it. Where the ground lies comes from the land's squares alone
// (layers/squares.js); nothing in here moves it. What is in here is colour and light: silk, sea, snow, woods, the peoples' dye,
// the measuring overlays. Whatever is patterned has a true size in metres and fades out where it gets finer than a pixel.
import { RELIEF, M } from '../grid.js';
import { FIELD_GLSL } from '../textures.js';
import { COVER_GLSL } from '../land/wood.js';
import { NOISE_GLSL, CLOUD_GLSL, DYE_GLSL, REMAP_GLSL } from './globe-common.js';
import { BAKED_GLSL, TANGENT_GLSL } from './globe-bake.js';
import { HEAT } from './heat.js';

const f = x => x.toExponential(8);

/** One row of the table for every square drawn; see `row` in layers/squares.js. All places are relative to the eye. */
const ROW = `precision highp float; precision highp int; precision highp sampler2DArray;
uniform highp sampler2DArray uPos, uAtt; uniform highp sampler2D uInfo;
vec4 info(int row, int k) { return texelFetch(uInfo, ivec2(k, row), 0); }
/** 0: the square itself, 1: the quarter of the coarser one, for a point at a distance. */
float turning(vec4 when, float far) { return when.z < 0. ? 1. : max(clamp((far - when.x) / (when.y - when.x), 0., 1.), 1. - when.z); }`;

export const VERT = `${ROW}
// position: u, v: 0..32 along the square; z: 1 on the skirt that hangs from its edge
out vec3 vRel, vHere; out vec2 vAB, vSlope; out vec4 vLand, vWood; flat out float vFace;
float metres(vec3 c, vec3 o) { float x = 2. * dot(c, o) + dot(o, o); return x / (1. + sqrt(1. + x)) * ${f(1 / (RELIEF * M))}; }        // above the sea, from a place beside the middle c of a square
vec2 shore(float w) { float d = floor(w / 4096.); return vec2((w - d * 4096.) / 1023. - 2., d / 400.); }      // as wetPack in layers/squares.js: points off the shore, + in the water; logarithm of the depth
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
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * (rel + (p.xyz / max(length(p.xyz), 1e-9) * .4 - D.xyz) * (position.z * L.w)), 1.);          // the skirt leans outwards, under the neighbour: one that is seen edge-on has no depth to speak of, and shone through rivers
}`;

/** Shared by ground and rivers: the light of the cloth, the air, the end of the picture. */
const LIGHT = `
float sat(float x) { return clamp(x, 0., 1.); }
uniform float uPx, uTime, uEyeH, uNightGlow, uSee; uniform vec3 uEyeHi, uEyeLo, uSunDir, uRight, uUp; uniform vec4 uAir, uOver;
vec3 lampDir(vec3 d) { return normalize(normalize(uUp * .78 - uRight * .72) * .80 + (uSunDir - d * dot(d, uSunDir)) * .55 + d * .72); }          // a map maker's lamp, top left, leaning towards wherever the sun is
vec3 warmth(float nl) { return mix(vec3(1.), mix(vec3(1.09,.90,.70), vec3(1.), smoothstep(-.02, .42, nl)), .9); }
vec3 starlight(vec3 col, float lit) { return mix(vec3(dot(col, vec3(.3, .55, .15))), col, .50) * mix(vec3(.300,.365,.510), vec3(.320,.385,.540), smoothstep(2., 60., uEyeH)) * (.34 + .84 * clamp(lit, 0., 1.6)) + vec3(.008,.012,.024); }
vec3 air(vec3 c, float dist, float ndv, float nl) {
  float day = smoothstep(-.10, .20, nl); vec3 skyC = mix(vec3(.93,.60,.42), mix(vec3(.63,.76,.83), vec3(.80,.79,.74), uAir.w * .5), smoothstep(-.02, .38, nl));
  float rim = pow(1. - ndv, 3.4) * .62 * min(1.3, uAir.x), haze = 1. - exp(-dist * ${f(300)} / (430. / uAir.x) * smoothstep(400., 8., uEyeH) * (.35 + 1.7 * (1. - ndv)));
  return mix(c, skyC * day + vec3(.035,.050,.085) * (1. - day), sat(max(rim, haze)) * (1. - uOver.y * .45) * smoothstep(-.22, .12, nl + .05));
}
/** What a measuring overlay does to the land: it stays the same land, paler and nearly grey, so that a measure can be laid over it in colour. */
vec3 pale(vec3 c, float ground) { float g = dot(c, vec3(.32, .50, .18)); return mix(mix(vec3(g), c, .42) * .86 + vec3(.085,.075,.06), mix(vec3(g), c, .75) * .80 + vec3(.0,.012,.02), 1. - ground); }
const vec3 SHALLOW = vec3(.500,.700,.690), DEEP = vec3(.180,.385,.470);`;

export const FRAG = `// app.js knows this shader by the words uDyeA and uGeo
precision highp float; precision highp int;
${FIELD_GLSL}${REMAP_GLSL}${NOISE_GLSL}${BAKED_GLSL}${TANGENT_GLSL}${DYE_GLSL}${CLOUD_GLSL}${COVER_GLSL}${LIGHT}
/*PAINT*/
in vec3 vRel, vHere; in vec2 vAB, vSlope; in vec4 vLand, vWood; flat in float vFace;
uniform sampler2DArray uDyeA, uDyeB, uNetA, uNetB;
uniform float uDyeRes, uDyeMix, uHaveDye; uniform int uDetail, uMask;
uniform vec2 uTemp;
uniform vec2 uHigh;                             // metres: where heights begin on this planet, and where only its peaks are (LandSource.high)

vec3 ramp(int id, float v) {
  if (id == 1) { float t = v * 70. - 35.; ${HEAT.slice(1).map(([b, q], i) => { const [a, p] = HEAT[i], c = x => `vec3(${x.map(f).join(',')})`; return a === b ? '' : `if (t < ${f(b)}) return mix(${c(p)}, ${c(q)}, (t - ${f(a)}) / ${f(b - a)});`; }).join(' ')} return vec3(${HEAT[HEAT.length - 1][1].map(f).join(',')}); }          // the legend's own colours
  return v < .5 ? mix(vec3(.76,.55,.33), vec3(.90,.84,.68), v * 2.) : mix(vec3(.90,.84,.68), vec3(.12,.39,.50), v * 2. - 1.);
}
const mat3 TURN = mat3(.36,.48,-.8, -.8,.6,0., .48,.64,.6);                                          // askew, or the lattice of the noise shows in straight edges
float mpp;                                // metres on the ground under one pixel
/** Noise in waves of L metres, gone where they are finer than some pixels. xyz slope, w height. */
vec4 wave(vec3 at, float L) { float g = smoothstep(L * .55, L * .20, mpp); return g > 0. ? noise(at / L) * g : vec4(0.); }

void main() {
  vec3 pos = uEyeHi + (uEyeLo + vRel), d = normalize(pos), V = -normalize(vRel);
  float dist = length(vRel), fw = dist * uPx, ndv = sat(dot(d, V)), h = vLand.x, off = vLand.y; mpp = fw * ${f(1 / M)} / sqrt(max(ndv, .12));          // seen from the side a pixel covers more ground
  // the shore: where the ground dips under the water. One pixel soft; its line has been cut by the squares themselves
  float shoreW = max(length(vec2(dFdx(off), dFdy(off))), 1e-4), ground = sat(.5 - off / shoreW), edge = abs(off) / shoreW, wet = (exp(vLand.w) - 1.) * 2. * sat(off * 2.);
  if (uMask == 1) { gl_FragColor = vec4(vec3(1. - ground), 1.); return; }
  vec3 T1, T2; faceTangents(vFace, d, T1, T2);
  vec3 slope = T1 * vSlope.x + T2 * vSlope.y; float steep = length(slope), valley = vWood.z, bend = vWood.w, K = ${f(1 / M)};
  vec3 at = d * K;                                                                               // metres from the middle of the planet: good to some centimetres; vHere to less than one, but starts again every 1024 m

  // ---- small unevenness for colour and light, in waves of fixed length
  vec4 w1 = wave(at.yzx, 5200.), w2 = wave(at, 1700.), w3 = wave(at.zxy, 560.), w4 = wave(at, 190.), w5 = wave(at.yzx, 64.), w6 = mpp < 9. ? wave(vHere, 16.) : vec4(0.), w7 = mpp < 2. ? wave(vHere.zxy, 4.) : vec4(0.), w8 = mpp < .5 ? wave(vHere, 1.) : vec4(0.);
  float far_ = smoothstep(4., 60., vLand.z);                                                       // up close a crease is a crease, no shading by hand
  float big = w1.w * .6 + w2.w * .5, mid = w3.w * .6 + w4.w * .5, small = w5.w * .45 + w6.w * .55 + w7.w * .5 + w8.w * .3;

  // ---- the recording. Read a little off to the side, or the net of cells would show
  float cell = 1.5708 / uN;
  vec3 wob = noise(d / cell * .8 + 2.).xyz * .34 + noise(d / cell * 2.3).xyz * .17 + noise(d / cell * 6.1 + 7.).xyz * .07; vec3 fd = normalize(d + wob * cell), fuv = faceUV(fd);
  vec4 F0 = tuned0(fieldUV(0, fuv)), F1 = fieldUV(1, fuv), F2 = tuned2(fieldUV(2, fuv));
  float temp = mix(uTemp.x, uTemp.y, F0.r), moist = F0.a, snowB = min(1., F0.g + F0.b * .8), dirt = F1.b, ash = F1.a;                    // the sea has ice where the land has snow: together, or the coasts of a white land would be bare
  float damp = moist + (valley - .25) * .22 * smoothstep(320., 20., mpp) - bend * .10 * far_ + (big + mid) * .10;                    // water gathers in the valleys, ridges dry out
  float cool = temp - max(h - 900., 0.) * .004;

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
  float rock = sat(smoothstep(.16, .42, steep + mid * .05) * .75 + smoothstep(.2, .9, bend) * .16 * far_ + smoothstep(uHigh.y * .75, uHigh.y * 1.5, h + (big + mid) * uHigh.y * .25) * .5);
  col = mix(col, mix(vec3(.665,.580,.525), vec3(.560,.520,.510), sat(.5 + big)), rock * .72);
  col *= 1. + (big * .05 + mid * .11 + small * .10) + bend * .06 * far_;

  // ---- woods: the very groves whose trees stand there (land/wood.js). The recorded share as it is, not frayed, because the trees ask for it so
  float forest = fieldUV(1, faceUV(d)).r, wood = woodCover(forest, vWood.x, vWood.y) * ground;
  // the colour is the mean of the trees one finds there (leafOf and needles in shaders/region.js), with the shade between them: broad ones, and needle trees where it is cold all the year
  float spruce = smoothstep(.2, .8, abs(d.z) * 1.25 + h / 3800. - .36 + w2.w * .35 + w3.w * .25), lush_ = smoothstep(16., 26., temp) * smoothstep(.45, .8, damp);
  vec3 broad = mix(vec3(.345,.420,.262), vec3(.395,.440,.270), sat(.45 + big * .7 + mid * .5)); broad = mix(broad, vec3(.245,.375,.245), lush_ * .6); broad = mix(broad, vec3(.440,.450,.285), smoothstep(.42, .12, damp) * .5);
  broad = mix(broad, vec3(.600,.375,.205), smoothstep(11., 5., temp) * smoothstep(-6., 2., temp) * .80); broad = mix(broad, vec3(.385,.355,.325), smoothstep(1., -8., temp) * .8);
  vec3 needle = mix(vec3(.245,.335,.250), vec3(.560,.440,.220), .24 * smoothstep(9., 4., temp) * smoothstep(-8., 0., temp)); needle = mix(needle, vec3(.300,.320,.300), smoothstep(-8., -25., temp) * .6);
  vec3 leaf = mix(broad, needle, spruce);
  vec4 crown = wood > .02 && mpp < 60. ? wave(TURN * at, 131.) * .5 + wave(at * TURN, 53.) * .7 + (mpp < 13. ? wave(TURN * at.zxy, 23.) : vec4(0.)) : vec4(0.);          // tree tops, some 15 m apart
  wood = mix(wood, smoothstep(.12, .88, wood + crown.w * .34), smoothstep(15., 6., mpp) * smoothstep(1.2, 3.5, mpp));                    // its edge is made of trees, and none is ruled with a knife
  if (uMask == 3) { gl_FragColor = vec4(vec3(wood), 1.); return; }
  float floor_ = smoothstep(6., 1.6, mpp);                                                                // lower down the trees themselves stand there, on a dark floor
  col = mix(col, leaf * (1. + crown.w * .42 + mid * .22 + small * .16) * mix(1., .92, floor_), wood * mix(mix(.86, .62, smoothstep(5., 24., mpp)), .76, floor_)  * mix(1.18, 1., smoothstep(.25, .7, ndv)));          // seen aslant the trees hide the ground between them
           // from high up woodland is a quiet tint, not the loudest thing on the map

  // ---- standing on it: grass in clumps, dry patches, bare earth, the odd flower ----
  float turf = sat(log2(48. / mpp) / 6.) * ground;        // blades and clumps come evenly over many steps of coming closer, and round the very colour the land has from afar: where you arrive is what you aimed at
  if (turf > 0.) {
    vec4 g1 = w5, g2 = w6, g3 = w7, g4 = w8; float gs = g4.w;
    if (mpp < .07) gs = gs * .7 + (noise(vHere.zxy * vec3(4., 8., 4.)).w * .55 + noise(vHere * vec3(16., 8., 16.)).w * .45 * smoothstep(.03, .012, mpp)) * smoothstep(.07, .03, mpp);          // blades
    float lush = sat(smoothstep(.10, .55, damp + g1.w * .16 + g2.w * .10) * smoothstep(-3., 7., temp)), clump = g3.w * .55 + gs * .50 + g2.w * .55 + g1.w * .40;
    vec3 grass = col * mix(vec3(1.), mix(vec3(1.05,.99,.88), vec3(.93,1.01,.84), lush), .55); float patchy = clamp((g2.w * .7 + g1.w * .5 - g3.w * .3) * 2.2, -1., 1.);
    grass *= 1. + clump * mix(.30, .48, lush); grass *= 1. + patchy * vec3(.085,.015,-.05);
    float bloom = smoothstep(.55, .72, gs + g2.w * .35) * lush * smoothstep(8., 14., temp) * smoothstep(.10, .03, mpp);
    grass = mix(grass, fract(sin(dot(floor(vHere), vec3(12.99, 78.23, 37.72))) * 43758.55) > .5 ? vec3(.93,.86,.55) : vec3(.86,.62,.60), bloom * .8);
    col = mix(col, grass, turf * .92 * (1. - wood * .72) * (1. - rock * .7));
  }
  // a beach as wide as it is: the last two metres above the water where the land is flat
  col = mix(col, vec3(.900,.825,.680), smoothstep(2.6 + mid, .4, h) * smoothstep(.25, .08, steep) * .85);

  // ---- stains: pollution creeps, ash lies ----
  float grime = smoothstep(.05, .75, dirt + (big * .10 + mid * .08) * smoothstep(0., .15, dirt));
  col = mix(col, col * vec3(.52,.44,.42) + vec3(.02,.0,.03), grime * .7 * mix(.55, 1., smoothstep(1., 30., uEyeH)));
  float soot = smoothstep(.10, .85, ash + big * .10 * smoothstep(0., .2, ash));

  // ---- the peoples: pigment that lies in the hollows and is thin on the ridges, so that it follows the land from every height
  vec2 fray = vec2(dot(noise(d / cell * 9.).xyz, T1), dot(noise(d / cell * 9. + 4.).xyz, T2)) * .6 / uDyeRes; vec3 duv = vec3(bakedUV(vAB, uDyeRes) + fray, vFace);
  vec4 dye = mix(texture(uDyeA, duv), texture(uDyeB, duv), uDyeMix), net = mix(texture(uNetA, duv), texture(uNetB, duv), uDyeMix); dye.a *= uHaveDye; net.rg *= uHaveDye;
  float near = smoothstep(170., 14., uEyeH), dens = -log(1.002 - dye.a) * (1. + (valley - .4) * .5 - bend * .35 + (big + mid) * .22);
  float a = max(0., 1. - exp(-dens * 1.55)) * mix(1., .24, smoothstep(7.6, 2.8, log2(max(uEyeH, 1.)))) * ground;          // from the map of the peoples down to the ground it fades by a little on every step, not all at once
  vec3 ab = -log(clamp(dye.rgb, .06, .97)); ab /= length(ab) + .001;
  vec3 stain = exp(-ab * (1.05 + 1.15 * smoothstep(.35, 2.2, dens) * (1. - near * .8)) * (1.12 - .30 * near));
  vec3 bare = mix(col, vec3(.945,.880,.815), .55 + .35 * near), worn = mix(col, bare, a * .75 * (1. - wood * .45));          // dye was laid on silk, not on moss
  col = mix(col, worn * stain * 1.10, sat(a) * (1. - wood * .25));

  // ---- snow, lying longer in the shade of valleys and high up, sliding off what is steep
  float snow = smoothstep(.40, .62, snowB + big * .20 + mid * .16 + small * .06 + (h - 600.) * .00008 + smoothstep(uHigh.y, uHigh.y * 1.6, h) * smoothstep(9., -3., cool) * .45 - max(0., steep - .1) * .30 - bend * .05), thin = smoothstep(.14, .5, snowB + mid * .12 + small * .08);
  vec3 white = vec3(.815,.850,.890) * (1. + big * .03 + mid * .06 + w5.w * .05);          // its brightness comes from the light, or there is none left for the light to add
  col = mix(col, white, thin * .28); col = mix(col, white, snow * (.97 - .25 * a - wood * .42));

  // ---- fields, streets, yards, roofs from afar: region's ground cloth
  float cloth = 0.; { vec4 p = painted(vRel); p *= ground; cloth = p.a; if (uPaintOnly > .5) { if (p.a < .004) discard; gl_FragColor = vec4(vec3(p.a), 1.); return; } col = col * (1. - p.a) + p.rgb; }

  // ---- sea and lakes, as deep as they are
  float ice = 0.;
  if (ground < 1.) {
    float depth = max(wet, 0.); vec3 sea = mix(vec3(.420,.600,.620), vec3(.330,.505,.550), smoothstep(30., 900., depth)); sea = mix(sea, DEEP * .92, smoothstep(700., 3600., depth));
    sea = mix(sea, SHALLOW, exp(-depth / 34.) * .85); sea = mix(sea, vec3(.830,.835,.700), exp(-depth / 2.4) * .60);
    float iso = depth / 420., line = abs(fract(iso + .5) - .5) / max(fwidth(iso), 1e-4); sea += .030 * smoothstep(1.3, .4, line) * step(.5, iso) * smoothstep(4200., 900., depth) * smoothstep(20., 90., uEyeH);          // sounding lines, as on a chart
    sea *= 1. + big * .11 + (mid * .13 + small * .10) * smoothstep(.25, 3., mpp); sea = mix(sea, sea * vec3(.90,1.06,1.03), sat(.5 + noise(d * 6. + noise(d * 3.).xyz * .8).w * 1.6));          // shot silk: two threads of different blue
    if (mpp < 1.5) {                                                                         // it laps at the shore, and small waves run in
      float t = uTime * .35, lap = depth + .22 * sin(t + w5.w * 5. + w6.w * 3.); sea = mix(sea, vec3(.90,.93,.90), smoothstep(.30, .05, abs(lap - .28)) * .55 * smoothstep(1.5, .3, mpp));
      vec4 s = noise(vHere / 8. + vec3(uTime * .11, uTime * .07, 0.)) * .5 + noise(vHere.yzx / 2. - vec3(0., uTime * .21, uTime * .16)) * .5 * smoothstep(1., .2, mpp); w7.xyz = s.xyz; sea *= 1. + s.w * .10 * smoothstep(1.5, .4, mpp);
    }
    sea = mix(sea, sea * vec3(.66,.70,.58), grime * .5);
    ice = smoothstep(.30, .62, F0.b + big * .16 + mid * .08) * (1. - ground);
    if (ice > 0.) { float lead = smoothstep(.055, .0, abs(noise(d / cell * 2.2 + wob).w)) * smoothstep(1.05, .55, F0.b); 
      // pack ice: floes within floes, with open leads between the great ones and ridges heaped up between the small ones, all of true size
      // a lead opens, narrows and closes again: its width goes by another component of the same noise, so that no line runs round and closes on itself
      vec4 gape = clamp(vec4(w2.x + w1.x, w3.x + w1.y, w4.x + w2.y, w5.x + w3.y) * 2.2 + vec4(-.10, .10, .25, .35), 0., 1.);
      vec2 crack = vec2(.80, .2) * smoothstep(.045 * gape.x, .008 * gape.x, abs(w1.w + w3.w * .10)) * step(.02, gape.x) * smoothstep(1000., 300., mpp);          // x: open water, y: ridge
      crack = max(crack, vec2(.45, .5) * smoothstep(.055 * gape.y, .01 * gape.y, abs(w2.w + w4.w * .10)) * step(.02, gape.y) * smoothstep(330., 100., mpp));
      crack = max(crack, vec2(.12, .7) * smoothstep(.075 * gape.z, .01 * gape.z, abs(w3.w + w5.w * .10)) * step(.02, gape.z) * smoothstep(110., 32., mpp));
      crack = max(crack, vec2(.0, .7) * smoothstep(.090 * gape.w, .02 * gape.w, abs(w4.w + w6.w * .10)) * step(.02, gape.w) * smoothstep(36., 11., mpp)); crack = max(crack, vec2(0., .45) * smoothstep(.090, .02, abs(w5.w)) * smoothstep(12., 4., mpp));
      vec3 floe = mix(vec3(.700,.790,.835), vec3(.850,.885,.905), sat(.55 + big * 1.3 + mid * 1.1 + small * .5)); floe = mix(floe, vec3(.560,.690,.760), crack.y * .42);
      sea = mix(sea, mix(floe, sea * .92, crack.x), ice * (.96 - lead * .7)); }
    col = mix(sea, col, ground);
  }
  // the pen line of a map along the shore, one pixel from afar, nothing close up
  col *= 1. - .34 * smoothstep(1.5, .3, edge) * smoothstep(6., 60., mpp) * (1. - ice);

  float over = uOver.y;
  // ---- overlays: the same land, paler, and the measure over it in steps with a thin line round each, so that it can be read and does not blur
  int id = int(uOver.x + .5), id2 = int(uOver.z + .5);
  if (over > 0. || uOver.w > 0.) { F0 = vec4(0.); for (int i = 0; i < 4; i++) { vec3 z = fd + ((i & 1) == 0 ? T1 : -T1) * cell * .42 + (i < 2 ? T2 : -T2) * cell * .42; F0 += tuned0(field(0, z)) * .25; } temp = mix(uTemp.x, uTemp.y, F0.r); moist = F0.a; }          // rounder than the cells it was measured in
  float tv = sat((temp + 35.) / 70.), wv = moist * ground;
  if (over > 0.) {
    vec3 land = pale(col, ground), c = land; float v = id == 1 ? tv : wv, steps = id == 1 ? 14. : 8., st = v * steps, sw = max(fwidth(st), 1e-4), stepped = (floor(st) + smoothstep(.5 - .5 * min(1., sw), .5 + .5 * min(1., sw), fract(st)) ) / steps;
    float contour = smoothstep(1.2, .3, abs(fract(st) - .5) / sw) * smoothstep(1., .4, sw);
    float relief = dot(col, vec3(.32, .50, .18)) / .72;
    if (id == 1) { c = mix(land, ramp(1, mix(stepped, v, .6)) * mix(1., relief, .40 * ground), mix(.96, .80, ground)); c *= 1. - contour * .16; }          // on the sea nothing shines through: blue under orange is mud
    else if (id == 2) { c = mix(land, ramp(2, mix(stepped, v, .5)) * mix(1., relief, .4), .72 * ground); c *= 1. - contour * .12 * ground; }
    else if (id == 4) {
      vec4 k = fieldUV(3, fuv); float s = length(k.xy - .50196), hu = folkHue(k), live = smoothstep(.045, .10, s); c = mix(land, folkDye(hu) * mix(1., relief, .5), live * (.50 + .30 * F2.g) * ground);
      vec4 kx = field(3, normalize(fd + T1 * cell * .10)), ky = field(3, normalize(fd + T2 * cell * .10)); vec2 q0 = normalize(k.xy - .50196 + 1e-5), qx = normalize(kx.xy - .50196 + 1e-5), qy = normalize(ky.xy - .50196 + 1e-5);
      c = mix(c, vec3(.16,.12,.11), smoothstep(.05, .35, max(1. - dot(q0, qx), 1. - dot(q0, qy)) * live) * .7);
    }                                                                                             // goods and power are marks on the pale land: ui/measures.js
    col = mix(col, mix(c, col, .72 * cloth), over);                                               // towns and fields keep their colours: they say where one is
  }
  if (uOver.w > 0. && id2 != 3 && id2 != 5) {                                            // a second measure on top, as sized stitches
    float v2 = id2 == 1 ? tv : id2 == 2 ? wv : F2.g, pitch = exp2(floor(log2(fw * 9.))); vec2 g1 = fract(vAB * .7854 / pitch) - .5; float dotR = .46 * sqrt(sat(v2));
    col = mix(col, vec3(.12,.10,.13), smoothstep(dotR, dotR - .16, length(g1)) * uOver.w * .75);
  }

  // ---- light. A measure is read by day, at night too
  float nl = mix(dot(d, uSunDir), max(dot(d, uSunDir), .5), over), day = smoothstep(-.10, .20, nl), bold = mix(4.6, 2.4, smoothstep(160., 1.5, uEyeH));          // map relief is drawn bolder from afar
  vec3 G = slope * bold * mix(.10 * smoothstep(20., 200., uEyeH), 1., ground) + (T1 * (net.b - .5) + T2 * (net.a - .5)) * 1.1 * uHaveDye * (1. - near) * ground;
  if (uEyeH > 30.) G += noise(d * 13. + noise(d * 5.).xyz).xyz * .055 * smoothstep(30., 300., uEyeH);                       // the drape of the silk
  float plain = mix(.5, 1., max(snow, rock));                                                              // sand is smoother than snow and rock, or a desert looks like a leopard's skin
  G += ((w2.xyz * .06 + w3.xyz * .10 + w4.xyz * .13 + w5.xyz * .14 * plain) * (1. + snow * 1.1) + (w6.xyz * .15 * plain + w7.xyz * .16 + w8.xyz * .13) * (1. - snow * .72)) * ground * (.5 + rock)          /* snow lies in long drifts and fills what is small */ + crown.xyz * wood * .55 * (1. - floor_) + (w7.xyz * .16 + (w1.xyz * .05 + w2.xyz * .06 + w3.xyz * .07 + w4.xyz * .08 + w5.xyz * .08 + w6.xyz * .07) * (1. + ice * 1.2)) * (1. - ground);
  // woods stand up from the ground like stitches on silk: lit on one side, a shadow on the other
  { vec3 dx = dFdx(vRel), dy = dFdy(vRel), r1 = cross(dy, d), r2 = cross(d, dx); float det = dot(dx, r1); vec3 up = (r1 * clamp(dFdx(wood), -.6, .6) + r2 * clamp(dFdy(wood), -.6, .6)) / (abs(det) < fw * fw * .02 ? 1e9 : det) * max(${f(14 * M)}, fw * .55) * (1. - floor_) * smoothstep(620., 120., mpp) * mix(.40, 1., smoothstep(15., 70., mpp)); up /= 1. + length(up) * .8; G += up * (dot(up, lampDir(d)) < 0. ? .55 : 1.); }
  G -= d * dot(G, d); G /= 1. + length(G) * .72; vec3 N = normalize(d - G), lamp = lampDir(d);
  float lit = dot(N, lamp) / max(.25, dot(d, lamp)), shade = .46 + .56 * pow(clamp(lit, 0., 1.75), 1.15);                    // no valley wall so dark that it could be taken for a river
  shade *= 1. + (bend * .16 * far_ - .02) * ground;
  // weave: over-under threads, always a few pixels wide
  float wl = log2(.7854 / (fw * 5.)), wf = fract(wl); vec2 wq = vAB * exp2(floor(wl)) * 3.14159, c1 = cos(wq * 2.), c2 = cos(wq * 4.), o1 = cos(wq), o2 = cos(wq * 2.);
  float weave = mix(o1.x * o1.y > 0. ? c1.x : c1.y, o2.x * o2.y > 0. ? c2.x : c2.y, smoothstep(.3, .9, wf));
  shade *= 1. + weave * .015 * smoothstep(1.5, 25., uEyeH) * (1. - ice * .8) * smoothstep(.12, .5, ndv) * mix(.5, 1., ground);
  shade = mix(shade, .24 + .80 * shade, snow * ground); vec3 lightCol = warmth(nl), c = col * shade * lightCol;
  // sheen: silk catches light along its folds, dye darker than bare cloth
  vec3 Hv = normalize(lamp + V); float spec = pow(sat(dot(N, Hv)), 34.); c += spec * (.09 * ground + a * .12 + snow * .07) * day * vec3(1.,.96,.88) + pow(1. - ndv, 3.) * .07 * day * vec3(1.,.95,.86);
  if (ground < 1.) {                                              // sea glitter under the real sun
    vec3 Hs = normalize(uSunDir + V), Ns = normalize(d + noise(d * 420. + uTime * .06).xyz * .05 + noise(d * 90.).xyz * .03 + w7.xyz * .10 * smoothstep(1.5, .3, mpp));
    float glit = (pow(sat(dot(Ns, Hs)), 220.) * .55 + pow(sat(dot(d, Hs)), 18.) * .13) * mix(.35, 1., smoothstep(40., 700., uEyeH)); c += glit * (1. - ice) * day * (1. - over) * vec3(1.,.93,.80) * (1. - ground);
  }

  { vec3 o = max(c - .76, 0.); c = c - o + .21 * (1. - exp(-o / .21)); }                          // the brightest folds bend towards white instead of being cut off there

  // ---- night: the same cloth by starlight, and a glow over the towns
  float dark = 1. - day; c = mix(starlight(col, lit) * (1. + snow * .5) * mix(1.22, 1., ground) * mix(vec3(1.), vec3(.88,.82,.69), max(ice, snow * ground)), c, day);          // white by moonlight is grey-blue, not violet;          // the sea shines a little under the moon: a coast is to be seen at night
  float ppl = F2.g * uHaveDye, pw = F2.b; vec3 ember = mix(vec3(1.,.44,.15), vec3(1.,.80,.46), smoothstep(.25, .75, pw));
  vec3 lights = ember * (pow(net.r, 6.) * (1.5 + .6 * pw) + net.r * net.r * net.r * .10 + dye.a * dye.a * .02) * ground;
  c += lights * dark * (1. - over * .7) * uNightGlow * smoothstep(3., 60., uEyeH);                 // closer than this, houses have their own windows

  // ---- air
  if (uCloudOn > 0.) { vec3 sd = normalize(d + (uSunDir - d * nl) * .014); float cov = cloudCover(sd), am = cloudAmount(cloudTex(sd), cov); c *= 1. - am * .30 * day * uCloudOn; }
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
out vec3 vRel; out vec4 vRun; out vec4 vWide; out vec2 vMeet; flat out float vId;
void main() {
  int i = int(aSeg.x + .5) + int(position.x + .5), row = int(aSeg.y + .5); ivec3 at = ivec3((i & 511) * 4, 0, i >> 9); vec4 a = texelFetch(uRiver, at, 0), b = texelFetch(uRiver, at + ivec3(1, 0, 0), 0), c = texelFetch(uRiver, at + ivec3(2, 0, 0), 0), e = texelFetch(uRiver, at + ivec3(3, 0, 0), 0);
  vec4 when = info(row, 2); bool lent = when.z < 0.; vec3 rel = info(row, lent ? 1 : 0).xyz + a.xyz, d = normalize(uEyeHi + (uEyeLo + rel)); float k = lent || when.w < 0. ? 0. : turning(when, length(rel));
  rel += d * (c.x * k * ${f(RELIEF * M)});
  float dist = length(rel), mpp = dist * uPx * ${f(1 / M)} * uDpr, half_ = a.w; vec3 V = -rel / dist, flat_ = V - d * dot(V, d); float ndv = max(dot(V, d), .06), l = length(flat_), along = l > 1e-4 ? abs(dot(b.xyz, flat_ / l)) : 0.;
  float ink = smoothstep(0., 1., clamp(log2(e.x / mpp / .014) * .52, 0., 1.));
  mpp *= mix(1., 1. / ndv, along * along);                                                    // seen from the side a river across the view is squeezed: keep its line
  float seen = max(half_, mix(.62, .90, ink) * mpp), strength = max(ink * .94, smoothstep(.45, 1., half_ / mpp)) * mix(1., smoothstep(.03, .16, dot(V, d)), smoothstep(150000., 400000., dist * ${f(1 / M)})), bank = min(half_ * .30 + .8, 5.) * smoothstep(1.2, .3, mpp), wide = seen + .7 * mpp + bank;
  // a river at the very rim of the planet goes: drawn a little nearer than the ground, one behind the horizon would show over it
  rel += b.xyz * (position.y * wide * ${f(M)}); rel -= rel / dist * min(dist * .0015 + ${f(.04 * M)}, dist * .02);
  vRel = rel; vRun = vec4(b.w, position.y * wide, half_, c.y); vWide = vec4(seen, mpp, strength * info(row, 5).w, bank); vMeet = vec2(e.y + e.z * position.y * wide, c.z); vId = mod(c.w, 97.);
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
export const WATER_FRAG = `precision highp float; precision highp int;
${FIELD_GLSL}${NOISE_GLSL}${LIGHT}
in vec3 vRel; in vec4 vRun; in vec4 vWide; in vec2 vMeet; flat in float vId; uniform int uMask; uniform vec2 uTemp;          // vMeet: half widths from the middle of the greater river that it runs into; metres to the sea
void main() {
  float x = abs(vRun.y), seen = vWide.x, mpp = vWide.y, a = sat((seen - x) / mpp + .5), wide = smoothstep(.8, .2, mpp / vRun.z), half_ = vRun.z, e = abs(vMeet.x);     // wide: is there room for more than a line?
  // out in the sea its water thins out and is the sea's
  float past = half_ * 2.5 + 14., open = mix(1., smoothstep(-1., .05, vMeet.y / past), wide) * step(-past, vMeet.y), salt = smoothstep(past * 3., 0., vMeet.y) * wide;
  a *= mix(1., sat((seen - x) / max(mpp, half_ * .6 * salt)), wide * smoothstep(0., .3, salt));
  float cover = a * vWide.z * vRun.w * open;
  // over the greater river it runs into the two are one water: as deep, here, as the deeper of the two
  float q = sat(1. - x * x / (half_ * half_)), q2 = sat(1. - e * e), within = smoothstep(1.02, .90, e) * wide; q = max(q, q2); cover *= mix(1., smoothstep(.25, .6, e), wide);
  if (uMask == 2) { if (cover < .02) discard; gl_FragColor = vec4(vec3(1.), cover); return; }
  vec3 d = normalize(uEyeHi + (uEyeLo + vRel)), V = -normalize(vRel); float nl = mix(dot(d, uSunDir), max(dot(d, uSunDir), .5), uOver.y), day = smoothstep(-.10, .20, nl), t = uTime, dist = length(vRel), ndv = sat(dot(d, V));
  vec4 F0 = field(0, d); float temp = mix(uTemp.x, uTemp.y, F0.r), ice = smoothstep(-2., -9., temp) * .8;
  vec3 col = mix(vec3(.185,.425,.560), mix(SHALLOW * .92, DEEP * 1.12, sqrt(q)), wide); vec3 G = vec3(0.);
  if (mpp < .6) {                                               // the water runs: streaks along it, crossing ripples, foam at its edge
    float s = vRun.x, y = vRun.y, fine = smoothstep(.6, .1, mpp) * (1. - within); vec4 n1 = noise(vec3(s * .055 - t * .06, y * .30, vId)), n2 = noise(vec3(s * .21 - t * .19, y * .75, vId + 5.)), n3 = noise(vec3(s * .9 - t * .55, y * 1.6, vId + 9.));
    float run = n1.w * .6 + n2.w * .5 + n3.w * .3 * smoothstep(.2, .05, mpp); col *= 1. + run * .20 * fine; col += smoothstep(.34, .60, run) * .16 * fine * vec3(.9,1.,.98) * day; G = vec3(n2.xy * .08 + n3.xy * .10, 0.) * fine;
    float brim = (half_ - x) / max(1., half_ * .12); col = mix(col, vec3(.80,.87,.84), smoothstep(1.2, .1, brim + n2.w * .9 + n3.w * .5) * .30 * fine * (1. - salt));
  }
  col = mix(col, mix(SHALLOW, vec3(.830,.835,.700), .16), salt * .86);
  col = mix(col, vec3(.80,.85,.875), ice * mix(.55, 1., wide));
  cover *= 1. - ice * .35 * (1. - wide);                                                         // a frozen brook lies under the snow
  if (uOver.y > 0.) col = mix(col, mix(vec3(.16,.33,.44), pale(col, 0.) * .86, wide), uOver.y);          // under a measure too the rivers are what one finds one's way by
  vec3 lamp = lampDir(d), N = normalize(d + G); float lit = dot(N, lamp) / max(.25, dot(d, lamp)); vec3 c = col * (.46 + .56 * clamp(lit, 0., 1.75)) * warmth(nl);
  vec3 Hs = normalize(uSunDir + V); c += pow(sat(dot(normalize(d + G * 1.6), Hs)), 90.) * .30 * day * (1. - ice) * wide;
  c = mix(starlight(mix(col, vec3(.72,.92,1.), .70), lit), c, day); float alpha = cover * mix(1., mix(.62, .96, smoothstep(0., .5, q)), smoothstep(.5, .1, mpp));           // by night water is what shines
  // the bank just above the water is wet
  if (vWide.w > 0.) { float w = sat(1. - (x - seen) / vWide.w) * (1. - a) * .34 * vWide.z * vRun.w * smoothstep(0., 12., vMeet.y) * smoothstep(.95, 1.15, e); vec3 mud = vec3(.36,.29,.21) * (.4 + .6 * day); c = mix(mud, c, alpha / max(alpha + w * (1. - alpha), 1e-4)); alpha += w * (1. - alpha); }
  if (alpha < .004) discard; gl_FragColor = vec4(air(c, dist, ndv, nl), alpha);
}`;
