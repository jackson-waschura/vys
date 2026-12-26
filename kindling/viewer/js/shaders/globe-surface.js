// The cloth itself. Vertex: quadtree patches, positions relative to the eye. Fragment: silk, sea, snow, woods and
// fields, the peoples' dye, gold thread, lamps at night, and the measuring overlays.
import { RELIEF, M } from '../grid.js';
import { FIELD_GLSL } from '../textures.js';
import { NOISE_GLSL, CLOUD_GLSL, DYE_GLSL, REMAP_GLSL } from './globe-common.js';
import { BAKED_GLSL, TANGENT_GLSL } from './globe-bake.js';

const f = x => x.toExponential(8);

export const VERT = `${FIELD_GLSL}
in vec4 aPatch;                          // a, b of the corner; size; face
in vec2 aMorph;                          // distances where this patch starts and ends turning into the coarser one
uniform vec3 uEyeHi, uEyeLo; uniform float uGrid, uEyeH;
out vec3 vRel; out vec2 vAB; flat out float vFace; out float vMetres;
vec2 eased(vec2 p) { vec2 i = floor(p), t = p - i; return i + t * t * (3. - 2. * t); }        // as in layers/ground.js: no crease through the towns
vec3 place(vec2 g, out float m) {
  vec2 ab = aPatch.xy + g / uGrid * aPatch.z;
  vec3 d = faceDir(aPatch.w, ab);
  m = landUV(vec3((eased((ab + 1.) * .5 * uN + .5) + .5) / (uN + 2.), aPatch.w)).r;
  // the rim of the whole planet is a clean curve; heights there would only look like dents in it
  float rim = mix(1., .22 + .78 * smoothstep(.10, .55, dot(d, normalize(uEyeHi - d))), smoothstep(260., 620., uEyeH));
  return ((d * (1. + max(m, 0.) * rim * ${f(RELIEF * M)})) - uEyeHi) - uEyeLo;
}
void main() {
  float m; vec2 g = position.xy;
  float far = length(place(g, m));
  g -= fract(g * .5) * 2. * clamp((far - aMorph.x) / (aMorph.y - aMorph.x), 0., 1.);
  vec3 rel = place(g, m);
  vRel = rel; vMetres = m; vFace = aPatch.w; vAB = aPatch.xy + g / uGrid * aPatch.z;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;

export const FRAG = `${FIELD_GLSL}${REMAP_GLSL}${NOISE_GLSL}${BAKED_GLSL}${TANGENT_GLSL}${DYE_GLSL}${CLOUD_GLSL}
in vec3 vRel; in vec2 vAB; flat in float vFace; in float vMetres;
uniform sampler2DArray uGeo, uAux, uDyeA, uDyeB, uNetA, uNetB;
uniform float uGeoRes, uDyeRes, uDyeMix, uPx, uTime, uEyeH, uNightGlow, uHaveDye, uCity;
uniform vec3 uEyeHi, uEyeLo, uSunDir, uRight, uUp;
uniform vec4 uAir, uOver, uCut;          // uOver: overlay ids and strengths; uCut: hole for a closer layer (dir, chord)
uniform int uDetail;
uniform vec2 uTemp;

float sat(float x) { return clamp(x, 0., 1.); }
vec3 sat3(vec3 x) { return clamp(x, 0., 1.); }

// ---- measuring overlays ----
vec3 ramp(int id, float v) {
  if (id == 1) {                        // heat: indigo frost, plain silk at freezing point, madder heat
    vec3 c = v < .5 ? mix(vec3(.17,.24,.44), vec3(.55,.68,.76), v * 2.) : mix(vec3(.94,.86,.70), vec3(.88,.55,.27), (v - .5) * 2.8);
    return v < .857 ? c : mix(vec3(.88,.55,.27), vec3(.56,.14,.11), (v - .857) * 7.);
  }
  if (id == 2) return v < .5 ? mix(vec3(.76,.55,.33), vec3(.90,.84,.68), v * 2.) : mix(vec3(.90,.84,.68), vec3(.12,.39,.50), v * 2. - 1.);
  if (id == 3) return mix(vec3(.90,.84,.74), mix(vec3(.72,.42,.25), vec3(.32,.11,.13), sat(v * 1.6 - .6)), sat(v * 1.6));
  return mix(vec3(.42,.39,.40), mix(vec3(.80,.55,.24), vec3(1.,.89,.58), sat(v * 1.5 - .5)), sat(v * 1.5));
}

float r1p(vec3 p) { return fract(sin(dot(p, vec3(12.99, 78.23, 37.72))) * 43758.55); }
void main() {
  vec3 pos = uEyeHi + (uEyeLo + vRel), d = normalize(pos), V = -normalize(vRel);
  if (uCut.w > 0. && length(d - uCut.xyz) < uCut.w) discard;
  float dist = length(vRel), fw = dist * uPx, ndv = sat(dot(d, V));

  // ---- baked relief, then finer grain in octaves chosen by the size of a pixel ----
  vec2 guv = bakedUV(vAB, uGeoRes);
  vec4 geo = unpackGeo(texture(uGeo, vec3(guv, vFace))), aux = texture(uAux, vec3(guv, vFace));
  float texel = 1.5708 / uGeoRes, h = geo.r * 1000.;
  vec3 T1, T2; faceTangents(vFace, d, T1, T2);
  vec3 slope = T1 * geo.g + T2 * geo.b;                         // rise per run, towards higher ground
  float steep = length(slope), close = smoothstep(texel * .55, texel * .12, fw);
  float fine = 0.; vec3 fineG = vec3(0.);
  if (close > 0.) {
    float lv = log2(1. / (fw * 3.2)), fr = fract(lv), k0 = floor(lv), k1 = log2(1. / (texel * 3.5));
    for (int i = 0; i < uDetail; i++) {
      float k = k0 - float(i), w = smoothstep(k1 - .6, k1 + .6, k) * (i == 0 ? fr : i == uDetail - 1 ? 1. - fr : 1.);
      if (w <= 0.) continue;
      float q = exp2(k);
      // turn the lattice a little every octave so its axes never line up
      vec4 n = noise((k * .5 == floor(k * .5) ? d : d.yzx) * q + k * 1.7);
      fine += n.w * w * exp2(k1 - k);
      fineG += (k * .5 == floor(k * .5) ? n.xyz : n.zxy) * w;
    }
    fineG -= d * dot(fineG, d);
  }
  float rough = .05 + min(steep * 1.1, .5);
  h += fine * texel * ${f(1 / M)} * 3.5 * rough * .22;
  float low = smoothstep(120., 8., uEyeH);                                                     // 1 = close to the ground
  slope += fineG * rough * mix(.30, .55, low) * smoothstep(-40., 40., h);
    float ground = smoothstep(-1., 1., h / max(6., fw * ${f(1 / M)} * (.02 + steep) * 1.3));      // 0 sea, 1 land, one pixel soft

  // ---- the recording, read a little off to the side so that cell edges fray ----
  float cell = 1.5708 / uN;
  vec3 wob = noise(d / cell * .9 + 2.).xyz * .30 + noise(d / cell * 2.7).xyz * .16 + fineG * .12 * close;
  vec3 fd = normalize(d + wob * cell), fuv = faceUV(fd);
  vec4 F0 = tuned0(fieldUV(0, fuv)), F1 = fieldUV(1, fuv), F2 = tuned2(fieldUV(2, fuv));
  float blotch = (aux.g - .5) * 2., blotchF = (aux.a - .5) * 2. + fine * .8;
  float temp = mix(uTemp.x, uTemp.y, F0.r), moist = F0.a, snowB = F0.g, forest = F1.r, farm = F1.g, dirt = F1.b, ash = F1.a;

  // ---- silk ----
  vec3 col = mix(vec3(.945,.880,.815), vec3(.885,.800,.735), smoothstep(300., 2600., h));
  float dry = smoothstep(.34, .06, moist + blotch * .06);
  col = mix(col, vec3(.930,.795,.575), dry * .75 * smoothstep(-8., 12., temp));                       // parched straw
  col = mix(col, vec3(.760,.785,.625), smoothstep(.30, .72, moist + blotch * .10) * smoothstep(-2., 9., temp) * .85);
  col = mix(col, vec3(.800,.765,.700), smoothstep(4., -10., temp) * .5);                             // winter straw
  col = mix(col, vec3(.700,.625,.580), smoothstep(.10, .30, steep) * .55 + smoothstep(2200., 4200., h) * .35);
  float crack = dry * smoothstep(18., 30., temp);
  if (crack > 0.) crack *= smoothstep(.10, .0, abs(noise(fd / cell * 4.3).w + blotchF * .05));
  col *= 1. - crack * .10;
  // woods: stitched tufts that open into single stitches where cover is thin
  vec2 lampAt = normalize(vec2(dot(uUp * .78 - uRight * .72, T1), dot(uUp * .78 - uRight * .72, T2)) + 1e-5);
  float wood = smoothstep(.0, .22, forest * 1.12 - .5 + blotch * .30 + blotchF * .14 + .06);
  wood *= smoothstep(.03, .14, forest);
  vec3 leaf = mix(vec3(.325,.430,.315), vec3(.500,.525,.330), sat(blotchF * .5 + .4));
  leaf = mix(leaf, vec3(.255,.395,.365), smoothstep(12., 2., temp) * .65);                                                // needle woods of the cold
  leaf = mix(leaf, vec3(.565,.560,.350), smoothstep(.42, .12, moist + blotch * .12) * .70);                               // dry scrub
  leaf = mix(leaf, vec3(.225,.400,.270), smoothstep(16., 26., temp) * smoothstep(.45, .8, moist + blotch * .15) * .70);   // wet heat
  leaf = mix(leaf, vec3(.690,.480,.285), smoothstep(11., 5., temp) * smoothstep(-6., 2., temp) * sat(.55 + blotch));      // turning
  leaf = mix(leaf, vec3(.440,.425,.400), smoothstep(1., -10., temp) * .75);
  // from lower down every clump is a French knot, lit on one side
  float knotty = smoothstep(cell / 90., cell / 260., fw) * step(.02, forest) * (uDetail > 3 ? .7 : 0.);
  if (knotty > 0.) {
    float kl = log2(fw * 5.), cover = 0., lite = 0.;
    for (int i = 0; i < 2; i++) {
      float sc = exp2(floor(kl) + float(i)), wgt = i == 0 ? 1. - fract(kl) : 1.;
      vec2 q = vAB * .7854 / sc + vec2(noise(d / sc * .13).x, noise(d / sc * .13 + 5.).y) * 1.4, qi = floor(q);
      vec2 rr = fract(sin(vec2(dot(qi, vec2(127.1, 311.7)), dot(qi, vec2(269.5, 183.3))) + float(i) * 3.) * 43758.5453);
      vec2 o = fract(q) - .5 - (rr - .5) * .42; float rd = .34 + .12 * rr.y;
      float on = step(rr.x, wood * 1.1 + forest * .15) * smoothstep(rd, rd - .14, length(o)) * wgt;
      cover = max(cover, on); lite = mix(lite, dot(o, lampAt) / rd + (rr.y - .5) * .35, on);
    }
    wood = mix(wood, wood * .45, knotty);
    col = mix(col, col * .80, wood * knotty);
    col = mix(col, leaf * (.92 + lite * .42), cover * knotty * .95);
  }
  col = mix(col, leaf * (1. + blotchF * .10), wood * .82);
  // fields: a patchwork of plots, each a little different, following the year
  float plots = smoothstep(.02, .55, farm + blotchF * .05);
  if (plots > 0.) {
    vec3 pd = d / cell * 3.1, pid = floor(pd + noise(pd * .35).xyz * .8);
    float r1 = fract(sin(dot(pid, vec3(12.99, 78.23, 37.72))) * 4375.85), r2 = fract(r1 * 91.7), turn = r1 * 3.14159;
    // strips and furrows inside a plot, each plot ploughed its own way
    vec2 fq = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * vAB * .7854 / cell;
    float seen = smoothstep(.05, .012, fw / cell);
    vec2 sq = fq * vec2(9., 26.) + vec2(floor(fq.y * 26.) * .37, 0.), sid = floor(sq), se = abs(fract(sq) - .5); float r3 = fract(sin(dot(sid, vec2(127.1, 311.7)) + r1 * 60.) * 43758.55);
    float fl = log2(cell / (fw * 7.)), rows = sin(fq.y * exp2(floor(fl)) * 6.2832) * (1. - fract(fl)) + sin(fq.y * exp2(floor(fl) + 1.) * 6.2832) * fract(fl);
    r2 = mix(r2, r3, seen * .6);
    float tone = temp + (r1 - .5) * 5. + (r2 - .5) * mix(6., 17., seen);
    vec3 crop = mix(vec3(.640,.520,.380), vec3(.545,.640,.330), smoothstep(5., 13., tone));
    crop = mix(crop, vec3(.905,.730,.345), smoothstep(16., 23., tone) * .85) * (1. + rows * .045 * seen);
    // balks and hedges between strips once there is room to draw them
    float strip = cell / 26., hedge = max(smoothstep(.5 - max(.06, fw / strip), .5, se.y), smoothstep(.5 - max(.02, fw / strip * .35), .5, se.x));
    crop = mix(crop, mix(vec3(.60,.52,.38), vec3(.36,.44,.27), step(.45, r3)), hedge * .75 * smoothstep(.16, .04, fw / strip));
    plots = mix(plots, max(plots, step(r3, farm * 1.6) * .95), seen);
    col = mix(col, crop * (.93 + .14 * r2), plots * .78 * (1. - wood * .5) * smoothstep(1.5, 9., uEyeH));           // lower down region.js lays out real fields
  }

  // ---- standing on it: grass in clumps, dry patches, bare earth, the odd flower ----
  float turf = smoothstep(34., 5., uEyeH);                                                       // slowly, or the land turns grey between the map and the meadow
  if (turf > 0.) {
    vec3 gd0 = d * ${f(1 / M)}; float mpp = fw * ${f(1 / M)};                                        // metres; metres per pixel
    float g1 = noise(gd0 / 61.).w * smoothstep(28., 12., mpp), g2 = noise(gd0.yzx / 17.).w * smoothstep(8., 3., mpp), g3 = noise(gd0.zxy / 4.7).w * smoothstep(1.6, .5, mpp), g4 = noise(gd0 / 1.3).w * smoothstep(.45, .14, mpp);
    if (mpp < .07) g4 = g4 * .7 + (noise(gd0.zxy * vec3(4.1, 9.7, 4.1)).w * .55 + noise(gd0 * vec3(13., 6., 13.)).w * .45 * smoothstep(.03, .012, mpp)) * smoothstep(.07, .03, mpp);          // blades
    float lush = sat(smoothstep(.10, .55, moist + g1 * .18 + g2 * .10) * smoothstep(-3., 7., temp)), clump = g3 * .55 + g4 * .55 + g2 * .30;
    vec3 grass = mix(vec3(.735,.655,.445), vec3(.475,.555,.310), lush); grass = mix(grass, vec3(.600,.560,.480), smoothstep(5., -6., temp) * .7);
    grass *= 1. + clump * .42; grass = mix(grass, vec3(.655,.560,.430), smoothstep(.16, .42, g2 * .7 + g1 * .5 - g3 * .3) * .55);
    float bloom = smoothstep(.55, .72, g4 + g2 * .35) * lush * smoothstep(8., 14., temp) * smoothstep(.10, .03, mpp);
    grass = mix(grass, r1p(floor(gd0 / .9)) > .5 ? vec3(.93,.86,.55) : vec3(.86,.62,.60), bloom * .8);
    col = mix(col, grass, turf * .72 * (1. - wood * .5) * ground);
    fineG += (noise(gd0.yzx / 9.).xyz * .30 + noise(gd0.zxy / 2.1).zxy * .30 * smoothstep(.7, .2, mpp)) * turf;
  }

  // ---- sea ----
  float depth = max(-h, 0.);
  vec3 sea = mix(vec3(.610,.745,.725), vec3(.365,.545,.575), smoothstep(0., 900., depth));
  sea = mix(sea, vec3(.205,.360,.435), smoothstep(700., 4200., depth));
  float iso = depth / 420.; float line = abs(fract(iso + .5) - .5) / max(fwidth(iso), 1e-4);
  sea += .050 * smoothstep(1.4, .3, line) * smoothstep(3600., 200., depth);                     // sounding lines, as on a chart
  float shoal = smoothstep(70. + 70. * aux.g, 0., depth);                                        // sand shines through clear water, then only the beach is left
  sea = mix(sea, vec3(.640,.835,.800), shoal * .75);
  sea = mix(sea, vec3(.965,.900,.760), smoothstep(16. + 14. * aux.g, 0., depth + fine * 4.) * .80);

  col = mix(sea, col, ground);
  col = mix(col, vec3(.965,.925,.855), smoothstep(26., 0., h) * ground * .4);                   // hem of sand
  // rivers
  float lowR = smoothstep(38., 23., uEyeH);                                                     // region.js draws the real bed from about 25 km down
  float nearR = smoothstep(700., 130., uEyeH) * (1. - lowR);                                    // a thread that shows from orbit would be a lake from here
  float river = smoothstep(.08 + .64 * lowR + .19 * nearR, .34 + .52 * lowR + .24 * nearR, aux.r + fine * .10 * lowR) * ground;
  col = mix(col, mix(vec3(.400,.560,.580), vec3(.860,.900,.900), smoothstep(.25, .7, F0.b)), river * .80);

  // ---- stains: pollution creeps, ash lies ----
  float grime = smoothstep(.05, .75, dirt + (blotch * .10 + blotchF * .10) * smoothstep(0., .15, dirt));
  col = mix(col, col * mix(vec3(.66,.70,.58), vec3(.52,.44,.42), ground) + vec3(.02,.0,.03) * ground, grime * mix(.7, .85, ground) * mix(.55, 1., smoothstep(1., 30., uEyeH)));
  float soot = smoothstep(.10, .85, ash + blotch * .10 * smoothstep(0., .2, ash));

  // ---- the peoples ----
  vec2 fray = (wob.xy * .0 + vec2(dot(fineG, T1), dot(fineG, T2)) * .9 * close + vec2(dot(noise(d / cell * 9.).xyz, T1), dot(noise(d / cell * 9. + 4.).xyz, T2)) * .5) / uDyeRes;
  vec3 duv = vec3(bakedUV(vAB, uDyeRes) + fray, vFace);
  vec4 dye = mix(texture(uDyeA, duv), texture(uDyeB, duv), uDyeMix), net = mix(texture(uNetA, duv), texture(uNetB, duv), uDyeMix);
  dye.a *= uHaveDye; net.rg *= uHaveDye;
  float near = smoothstep(170., 14., uEyeH);                     // from low down the colour thins out and the ground shows
  float dens = -log(1.002 - dye.a), a = (1. - exp(-dens * 1.55)) * (1. - near * .36) * mix(1., .30, smoothstep(16., 2.5, uEyeH));
  a *= mix(.45, 1., ground);
  a *= 1. + blotchF * .16 * (1. - dye.a);
  vec3 ab = -log(clamp(dye.rgb, .06, .97)); ab /= length(ab) + .001;
  vec3 stain = exp(-ab * (1.05 + 1.15 * smoothstep(.35, 2.2, dens) * (1. - near * .8)) * (1.12 - .30 * near));
  vec3 bare = mix(col, vec3(.945,.880,.815), (.55 + .35 * near) * ground);                                     // dye was laid on silk, not on moss
  vec3 worn = mix(col, bare, a * .8);
  col = mix(col, worn * stain * 1.10, sat(a));

  // ---- snow and ice, edges ragged ----
  float snow = smoothstep(.42, .64, snowB + blotch * .11 + blotchF * .09 + (h - 700.) * .00005 - steep * .22) * ground;
  float thin = smoothstep(.16, .5, snowB + blotchF * .10) * ground;
  vec3 white = vec3(.930,.936,.938);
  col = mix(col, white, thin * .28);
  col = mix(col, white, snow * (.90 - .30 * a - wood * .30));
  float ice = smoothstep(.30, .62, F0.b + blotch * .16 + blotchF * .08) * (1. - ground);
  if (ice > 0.) { float lead = smoothstep(.055, .0, abs(noise(d / cell * 2.2 + wob).w)) * smoothstep(1.05, .55, F0.b);
    col = mix(col, mix(vec3(.830,.885,.895), vec3(.945,.955,.950), sat(.5 + blotchF)), ice * (.94 - lead * .7)); }

  // ---- overlays ----
  float over = uOver.y; int id = int(uOver.x + .5), id2 = int(uOver.z + .5);
  float val = 0., val2 = 0.;
  float tv = sat((temp + 35.) / 70.), wv = max(moist * ground, river), gv = max(F2.a * .9, 0.), pv = F2.b;
  if (over > 0.) {
    vec3 cloth = vec3(dot(col, vec3(.35, .45, .2))) * .55 + .33;
    vec3 c = cloth;
    if (id == 1) { val = tv; c = ramp(1, tv) * mix(.93, 1., ground); }
    else if (id == 2) { c = mix(vec3(.55,.68,.71), ramp(2, sat(moist + blotchF * .03)), ground); c = mix(c, vec3(.08,.27,.42), river); c = mix(c, vec3(.97), max(snow, ice) * .8); }
    else if (id == 3) { val = gv; c = mix(vec3(.72,.76,.76), vec3(.90,.84,.74), ground); c = mix(c, ramp(3, gv), smoothstep(.03, .25, gv)); c = mix(c, vec3(.30,.09,.11), smoothstep(.12, .7, net.r) * .85); }
    else if (id == 4) {
      vec4 k = fieldUV(3, fuv); float s = length(k.xy - .50196), hu = folkHue(k);
      float live = smoothstep(.045, .10, s);
      c = mix(vec3(.80,.82,.80), vec3(.90,.85,.77), ground); c = mix(c, folkDye(hu), live * (.60 + .35 * F2.g));
      vec4 kx = field(3, normalize(fd + T1 * cell * .28)), ky = field(3, normalize(fd + T2 * cell * .28));
      vec2 q0 = normalize(k.xy - .50196 + 1e-5), qx = normalize(kx.xy - .50196 + 1e-5), qy = normalize(ky.xy - .50196 + 1e-5);
      float edge = max(1. - dot(q0, qx), 1. - dot(q0, qy)) * live;
      c = mix(c, vec3(.16,.12,.11), smoothstep(.05, .35, edge) * .85);
    } else { val = pv; c = mix(vec3(.30,.33,.37), vec3(.42,.39,.40), ground); c = mix(c, ramp(5, pv), smoothstep(.05, .5, pv)); }
    col = mix(col, c, over * .92);
  }
  if (uOver.w > 0.) {                                            // a second measure on top, as sized stitches
    float v2 = id2 == 1 ? tv : id2 == 2 ? wv : id2 == 3 ? gv : id2 == 4 ? F2.g : pv;
    float pitch = exp2(floor(log2(fw * 9.))), up = fract(log2(fw * 9.));
    vec2 g1 = fract(vAB * .7854 / pitch) - .5;
    float dotR = .46 * sqrt(sat(v2)), dd = smoothstep(dotR, dotR - .16, length(g1));
    col = mix(col, vec3(.12,.10,.13), dd * uOver.w * .75);
  }

  // ---- light ----
  float nl = dot(d, uSunDir), day = smoothstep(-.10, .20, nl);
  float emb = mix(1., .35, close);
  vec3 dg = (T1 * (net.b - .5) + T2 * (net.a - .5)) * 2. * uHaveDye;
  float bold = mix(4.3, 3., smoothstep(700., 25., uEyeH)) * mix(mix(.16, .05, low), 1., ground);
  vec3 G = slope * bold + dg * .85 * emb * (1. - .6 * max(snow, over));
  G += fineG * plots * .12;
  G += vec3(noise(d * 13. + noise(d * 5.).xyz).xyz) * .055 * (1. - close);                       // the drape of the silk
  G += fineG * (wood * .28 + snow * .05) + noise(d / cell * 7.).xyz * wood * .30 * (1. - close);
  G -= d * dot(G, d);
  G /= 1. + length(G) * .42;
  vec3 N = normalize(d - G);
  // The lamp of a map maker, top left, leaning towards wherever the sun really is.
  vec3 lamp = normalize(normalize(uUp * .78 - uRight * .72) * .80 + (uSunDir - d * nl) * .55 + d * .72);
  float lit = dot(N, lamp) / max(.25, dot(d, lamp)), shade = .46 + .56 * clamp(lit, 0., 1.75);
  shade *= 1. - clamp(-geo.a * 1.5, 0., .24) * ground + clamp(geo.a * .5, 0., .08);
  vec3 warm = mix(vec3(1.09,.90,.70), vec3(1.), smoothstep(-.02, .42, nl));
  vec3 lightCol = mix(vec3(1.), warm, .9);

  // weave: over-under threads, always a few pixels wide
  float wl = log2(.7854 / (fw * 5.)), wf = fract(wl); vec2 wq = vAB * exp2(floor(wl)) * 3.14159;
  vec2 c1 = cos(wq * 2.), c2 = cos(wq * 4.), o1 = cos(wq), o2 = cos(wq * 2.);
  float over1 = sign(o1.x * o1.y), over2 = sign(o2.x * o2.y);
  float weave = mix(over1 > 0. ? c1.x : c1.y, over2 > 0. ? c2.x : c2.y, smoothstep(.3, .9, wf));
  float cloth = (1. - ice * .8) * smoothstep(.12, .5, ndv);
  shade *= 1. + weave * .040 * mix(.25, 1., smoothstep(.3, 12., uEyeH)) * cloth * mix(.6, 1., ground);

  shade = mix(shade, .52 + .46 * shade, snow);                                                  // snow fills the folds
  vec3 c = col * shade * lightCol;
  // sheen: silk catches light along its folds, dye darker than bare cloth
  vec3 Hv = normalize(lamp + V); float spec = pow(sat(dot(N, Hv)), 34.);
  c += spec * (.10 * ground + a * .13 + snow * .08) * day * vec3(1.,.96,.88);
  c += pow(1. - ndv, 3.) * .07 * day * vec3(1.,.95,.86);
  // sea glitter under the real sun
  if (ground < 1.) {
    vec3 Hs = normalize(uSunDir + V), Ns = normalize(d + noise(d * 420. + uTime * .06).xyz * .05 + noise(d * 90.).xyz * .03);
    float glit = (pow(sat(dot(Ns, Hs)), 220.) * .55 + pow(sat(dot(d, Hs)), 18.) * .13) * mix(.25, 1., smoothstep(40., 700., uEyeH));
    c += (glit * (1. - ice) * day * (1. - over) * vec3(1.,.93,.80) + noise(vec3(d.xy, d.z) * 60. + uTime * .05).w * .010) * (1. - ground);
  }

  // gold thread where machines give power
  float ply = .5 + .5 * sin((net.g * 9. + fine * .4) * 6.2832);
  float slim = smoothstep(620., 130., uEyeH);                                                   // the cord stays a cord as you come down
  float gold = smoothstep(mix(.10, .50, slim), mix(.55, .74, slim), net.g + (ply - .5) * .10 * near) * mix(1., .55 + .35 * ply, near) * smoothstep(26., 85., uEyeH) * (1. - over * (id == 5 ? .2 : .85));
  vec3 gd = vec3(.86,.62,.25) * (.40 + .80 * clamp(lit, 0., 1.5)) + vec3(1.,.92,.68) * pow(sat(dot(N, Hv)), 10.) * .75;
  c = mix(c, gd * lightCol, gold * .94);

  // ---- night: the same cloth by starlight, and whatever people keep burning ----
  float dark = 1. - day;
  vec3 grey = vec3(dot(col, vec3(.3, .55, .15)));
  vec3 night = mix(grey, col, .45) * mix(vec3(.250,.310,.450), vec3(.165,.205,.310), smoothstep(2., 60., uEyeH)) *             // the eye gets used to the dark on the way down
     (.45 + .75 * clamp(lit, 0., 1.6)) * (1. + snow * .5) + vec3(.004,.006,.013);
  c = mix(night, c, day);
  float ppl = F2.g * uHaveDye, pw = F2.b;
  // hearths and lamps: sparks whose number follows the people (uCity: villages 0, a true city 1) and whose colour follows the power
  float glow = 0.;
  if (dark > 0. && ppl > .04) {
    // three sizes of spark at once; as you come down the coarse ones thin out and finer ones take their place
    float gl = log2(fw * 5.);
    for (int i = 0; i < 3; i++) {
      float sc = exp2(floor(gl) + float(i)), wgt = i == 0 ? 1. - fract(gl) : i == 2 ? fract(gl) : 1.;
      vec2 q = vAB * .7854 / sc + vec2(noise(d / sc * .11).x, noise(d / sc * .11 + 5.).y) * 1.6, qi = floor(q);
      vec2 rr = fract(sin(vec2(dot(qi, vec2(127.1, 311.7)), dot(qi, vec2(269.5, 183.3))) + vFace * 17. + float(i) * 3.) * 43758.5453);
      float many = (smoothstep(.12, .95, ppl) * .20 + net.r * (.12 + .25 * net.r) * step(.1, ppl)) * mix(.05, 1., uCity), on = step(rr.x, many);
      float rad = length(fract(q) - .5 - (vec2(rr.y, fract(rr.x * 997.)) - .5) * .55), flick = .86 + .14 * sin(uTime * (3. + rr.y * 5.) + rr.x * 40.);
      glow += on * smoothstep(.40, .05, rad) * (.45 + .75 * rr.y) * flick * wgt * 1.15;
    }
    glow *= ground;
  }
  float web = (net.r * net.r * .55 + net.g * net.g * 1.5) * (1. - near * .80);
  vec3 ember = mix(vec3(1.,.44,.15), vec3(1.,.80,.46), smoothstep(.25, .75, pw));
  vec3 lights = ember * (glow * smoothstep(10., 45., uEyeH) * (.30 + .85 * pw) + web * smoothstep(.05, .4, max(pw, ppl * .6)) + (dye.a * dye.a * (.05 + .22 * pw) + smoothstep(.45, .95, dye.a) * .16) * (1. - near * .5));
  c += lights * dark * (1. - over * .7) * uNightGlow * smoothstep(4., 30., uEyeH);                 // closer than this, houses have their own windows

  // ---- air ----
  if (uCloudOn > 0.) {
    vec3 sd = normalize(d + (uSunDir - d * nl) * .014);
    float cov = cloudCover(sd, moist, 1. - ground), am = cloudAmount(cloudTex(sd), cov);
    c *= 1. - am * .30 * day * uCloudOn;
  }
  c = mix(c, mix(vec3(.40,.36,.34), c, .35) * mix(vec3(.25,.27,.34), vec3(1.), day), soot * .72 * (1. - over));      // smoke and ash aloft
  vec3 skyC = mix(vec3(.93,.60,.42), mix(vec3(.63,.76,.83), vec3(.80,.79,.74), uAir.w * .5), smoothstep(-.02, .38, nl));
  float rim = pow(1. - ndv, 3.4) * .62 * min(1.3, uAir.x);
  float haze = 1. - exp(-dist * ${f(300)} / (430. / uAir.x) * smoothstep(400., 8., uEyeH) * (.35 + 1.7 * (1. - ndv)));
  c = mix(c, skyC * day + vec3(.035,.050,.085) * dark, sat(max(rim, haze)) * (1. - over * .55) * smoothstep(-.22, .12, nl + .05));

  c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5) / 255.;       // no banding on dark cloth
  gl_FragColor = vec4(c, 1.);
}`;
