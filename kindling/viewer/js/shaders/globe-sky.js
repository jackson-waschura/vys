// Space, stars, sun and the air seen edge on; and the drifting wool of the clouds.
import { FIELD_GLSL } from '../textures.js';
import { NOISE_GLSL, CLOUD_GLSL, REMAP_GLSL } from './globe-common.js';

export const SKY_VERT = /* glsl */`
uniform vec3 uRight, uUp, uBack; uniform vec4 uLens;     // tan half fov x, y; shift
out vec3 vRay;
void main() {
  vec2 p = position.xy;
  vRay = uRight * (p.x * uLens.x + uLens.z) + uUp * (p.y * uLens.y + uLens.w) - uBack;
  gl_Position = vec4(p, 1., 1.);
}`;

export const SKY_FRAG = `${NOISE_GLSL}
in vec3 vRay;
uniform vec3 uEye, uSunDir; uniform vec4 uAir; uniform float uTime, uEyeH, uPx, uVeil;
float sat(float x) { return clamp(x, 0., 1.); }
void main() {
  vec3 r = normalize(vRay);
  float b = dot(uEye, r), near = max(-b, 0.), low = length(uEye + r * near);        // closest approach to the middle
  vec3 at = (uEye + r * near) / low;
  float nl = dot(at, uSunDir), H = .0125 * uAir.x;
  // how much air this ray crosses: a shell of scale height H round the ground, whole if we stand in it
  float eyeR = length(uEye), inside = exp(-max(eyeR - 1., 0.) / H), up = b / eyeR;
  float edge = exp(-max(low - 1., 0.) / H);
  float thick = near > 0. ? edge : inside * exp(-max(up, 0.) * 3.2);
  float wide = near > 0. ? exp(-max(low - 1., 0.) / (H * 4.2)) : inside * exp(-max(up, 0.) * 1.3);
  float day = smoothstep(-.26, .16, nl);
  vec3 high = mix(vec3(.24,.42,.60), vec3(.44,.50,.56), uAir.w * .6), pale = vec3(.80,.86,.87), dusk = vec3(.96,.55,.34);
  vec3 lit = mix(high, pale, thick * .75);
  lit = mix(dusk, lit, smoothstep(-.10, .34, nl));
  float towards = pow(sat(dot(r, uSunDir)), 6.);
  lit = mix(lit, mix(dusk, vec3(1.,.93,.80), smoothstep(0., .4, nl)), towards * .55);
  float dens = sat(max(thick * .92, wide * .52));
  vec3 air = lit * day + vec3(.045,.065,.115) * (1. - day);

  // the night behind it: a dark felt with a paler nap, and few stars
  float dust = noise(r * 2.1 + 3.).w * .6 + noise(r * 5.3).w * .3 + noise(r * 12.).w * .14;
  float off = dot(r, normalize(vec3(.35, -.62, .70))) * 2.7 + dust * .5, band = exp(-off * off);
  vec3 space = vec3(.062,.071,.092) + vec3(.050,.042,.052) * band * (.55 + dust) + vec3(.016,.016,.022) * dust;
  float stars = 0.;
  for (int i = 0; i < 2; i++) {
    float sc = i == 0 ? 95. : 210.; vec3 q = r * sc, qi = floor(q); vec3 h = fract(sin(vec3(dot(qi, vec3(12.9, 78.2, 37.7)), dot(qi, vec3(93.9, 67.3, 21.1)), dot(qi, vec3(45.1, 11.7, 83.3)))) * 43758.5453);
    float s = step(i == 0 ? .987 : .978 - band * .02, h.x), dd = length(fract(q) - .5 - (h.yzx - .5) * .5) / sc;
    float size = max(uPx * (.75 + h.y * .8), .00035);
    stars += s * smoothstep(size * 1.5, size * .3, dd) * (.25 + .75 * h.y * h.y) * (.85 + .15 * sin(uTime * (1. + h.z * 2.) + h.x * 90.));
  }
  float airy = sat(dens * day * 1.4 + thick * .6);
  space += stars * vec3(.95,.90,.82) * (1. - airy);
  float sd = acos(clamp(dot(r, uSunDir), -1., 1.));
  vec3 sun = vec3(1.,.93,.80) * (smoothstep(.030, .026, sd) + exp(-sd * 16.) * .42 + exp(-sd * 4.5) * .10) * mix(.6, 1.1, sat(uAir.z * .6));
  vec3 c = mix(space, air, dens) + sun * (1. - dens * .5);
  c = mix(c, vec3(.42,.38,.36) * (.15 + .85 * day), uVeil * inside);
  c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5) / 255.;
  gl_FragColor = vec4(c, 1.);
}`;

export const CLOUD_VERT = /* glsl */`
uniform vec3 uEyeHi, uEyeLo; uniform float uShell;
out vec3 vRel; out vec3 vDir;
void main() { vDir = position; vRel = (position * uShell - uEyeHi) - uEyeLo; gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * vRel, 1.); }`;

export const CLOUD_FRAG = `${FIELD_GLSL}${REMAP_GLSL}${NOISE_GLSL}${CLOUD_GLSL}
in vec3 vRel; in vec3 vDir;
uniform vec3 uSunDir, uRight, uUp; uniform vec4 uAir; uniform float uPx, uFade;
float sat(float x) { return clamp(x, 0., 1.); }
void main() {
  vec3 d = normalize(vDir), V = -normalize(vRel);
  vec3 fuv = faceUV(d);
  vec4 F0 = fieldUV(0, fuv); float ash = fieldUV(1, fuv).a, sea = smoothstep(500., -900., landUV(fuv).r);
  float cov = cloudCover(d, F0.a, sea);
  vec4 t = cloudTex(d);
  float am = cloudAmount(t, cov);
  if (am < .004) discard;
  float nl = dot(d, uSunDir), day = smoothstep(-.12, .22, nl), ndv = sat(dot(d, V));
  // light from the same lamp as the cloth below: compare with the wool a step towards it
  vec3 lamp = normalize(uUp * .78 - uRight * .72); lamp -= d * dot(lamp, d);
  vec4 t2 = cloudTex(normalize(d + lamp * .013 + (uSunDir - d * nl) * .006));
  float puff = clamp((t.r - t2.r) * 3.4, -.34, .30) * smoothstep(.05, .5, am);
  vec3 c = vec3(.985,.972,.945) * (1.03 + puff * .8);
  c = mix(c * vec3(1.05,.78,.62), c, smoothstep(-.02, .36, nl));
  c = mix(c, vec3(.62,.64,.68), smoothstep(.45, 1., am) * smoothstep(.70, 1., F0.a) * .16);       // rain-heavy
  c = mix(c, vec3(.36,.32,.31), smoothstep(.12, .7, ash) * .8);
  c = c * day + vec3(.045,.055,.085) * (1. - day) * (.7 + puff);
  float wisps = 1. - .30 * t.g * (1. - am);
  float alpha = (1. - (1. - am) * (1. - am)) * wisps * .92 * uFade * smoothstep(.02, .42, ndv);
  alpha *= mix(.45, 1., day) * (1. - .55 * smoothstep(.15, .6, tuned2(fieldUV(2, fuv)).g));           // thinner over the peoples: the story is down there
  gl_FragColor = vec4(c, alpha);
}`;
