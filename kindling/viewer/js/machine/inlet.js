// The river inside a dock: one sheet of water from under the wheels to the middle of the stream, in the river's own colours.
//
// It is painted by the globe's shader for rivers (WATER_FRAG in shaders/globe-surface.js) with the globe's own numbers, so it has the river's
// streaks, its ice, its night and its look under a measure. Beside a machine's idea of water every dock was a basin with a ruled line across its mouth.
// It lies over the river too and thins out towards the middle: there is no bank in the mouth, and so no pale water along one.
import * as THREE from 'three';

const DEEP = .72, WING = 1.7, cl = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = cl((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
/** The sheet for a dock d (plan in pit.js), in the machine's frame. bank(x, z): metres to the water's edge, below 0 in the river.
 *  wet: how far from the middle of a river H wide to each side water of such a depth would be; how much of it there is; light in the corners; how far it is drawn before the ground. */
export function sheet(d, bank) {
  const { s, xs, xe, qa, qb, front, edge, out, flare, level, grade, half } = d, H = cl(half, 2.5, 8), end = edge + half * .7, mid = (xs + xe) / 2, pos = [], wet = [], idx = [];
  const f = q => q <= qa ? 0 : Math.min(1, (q - qa) / (out - qa)) * flare, rows = []; { const c = [qa, qb, front, edge, out, end].filter(q => q >= qa && q <= end).sort((a, b) => a - b); for (let i = 1; i < c.length; i++) { const n = Math.max(1, Math.ceil((c[i] - c[i - 1]) / (c[i] > edge ? Math.min(.7, half * .14) : .7))); if (c[i] - c[i - 1] < 1e-4) continue; for (let j = 0; j < n; j++) rows.push(c[i - 1] + (c[i] - c[i - 1]) * j / n); } rows.push(end); }
  const point = (x, q) => {
    const e = f(q), wing = cl(Math.max(xs - e - x, x - xe - e) / WING, 0, 1), stone = q <= qa ? 9 : Math.min(x - (xs - e), xe + e - x) * (out - qa) / Math.hypot(out - qa, flare), open = smooth(edge - 1, out, q), r = Math.max(0, 1 + bank(x, q * s) / half);          // r: from the middle, 1 at the edge
    const deep = Math.max(DEEP * (.12 + .88 * smooth(0, 1.3, stone) * (1 - open) + .88 * open), 1 - r * r), there = q <= edge - 1 ? 1 : smooth(.36, .8, r) * (wing > 0 ? (1 - smooth(0, 1, wing)) * smooth(1, .9, r) : 1) * smooth(end, end - half * .15, q);
    pos.push(x, level + grade * (x - mid), q * s); wet.push(H * Math.sqrt(1 - Math.min(1, deep)), there, 1 - .34 * Math.exp(-cl(Math.min(stone, q - qa + .15), 0, 9) * 1.6) * (1 - open), open); return pos.length / 3 - 1;
  };
  const piece = (l, r, q0, q1) => { const R = rows.filter(q => q >= q0 - 1e-6 && q <= q1 + 1e-6), m = Math.max(1, Math.ceil(Math.max(...R.map(q => r(q) - l(q))) / .8)); let was = null; for (const q of R) { const now = Array.from({ length: m + 1 }, (_, j) => point(l(q) + (r(q) - l(q)) * j / m, q)); if (was) for (let j = 0; j < m; j++) idx.push(was[j], was[j + 1], now[j + 1], was[j], now[j + 1], now[j]); was = now; } };
  piece(q => xs - f(q), () => xs, qa, end); piece(() => xe, q => xe + f(q), qa, end); piece(() => xs, () => xe, qa, d.dry ? qb : end); if (d.dry) piece(() => xs, () => xe, front, end);          // the dry floor beyond the race stays dry
  piece(q => xs - f(q) - WING, q => xs - f(q), edge, end); piece(q => xe + f(q), q => xe + f(q) + WING, edge, end);          // past the corners of the mouth it thins out as well
  return { pos: new Float32Array(pos), wet: new Float32Array(wet), idx: new Uint16Array(idx), H };
}

const VERT = `in vec4 aWet; uniform vec3 uAt, uDown, uOut, uUpward; uniform vec4 uSpot, uTurn; uniform float uHalf, uPx, uDpr; uniform mat4 uShadowMat;
out vec3 vRel, vIn, vShade; out vec4 vRun, vWide; out vec2 vMeet, vSides; flat out float vId;
void main() {
  vec3 p = position, rel = uAt + uDown * p.x + uUpward * p.y + uOut * p.z; float dist = length(rel); vIn = vec3(aWet.x, aWet.z, aWet.w);
  rel -= rel / dist * min(dist * .0015 + uTurn.z, dist * .02) * aWet.w;                                      // over the river as the river itself: a little before the ground
  vRel = rel; vRun = vec4(p.x + uTurn.w, p.z, uHalf, aWet.y * uSpot.w); vWide = vec4(uHalf + 1., dist * uPx * 3e5 * uDpr, 1., 0.); vMeet = vec2(9., 1e6); vSides = vec2(0.); vId = mod(uTurn.w, 97.);
  vShade = (uShadowMat * vec4(uSpot.x + uTurn.x * p.x + uTurn.y * p.z, uSpot.y + p.y, uSpot.z + uTurn.x * p.z - uTurn.y * p.x, 1.)).xyz * .5 + .5;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.);
}`;
/** What of the river's shader is said otherwise here. If the globe changes these words the water still runs, only less finely: tests/picture/yard.mjs tells. */
export const WORDS = [['float x = abs(vRun.y)', 'float x = vIn.x'], ['vec4(air(c, dist, ndv, nl), alpha)', 'vec4(air(c * vIn.y * shaded(), dist, ndv, nl), alpha)'], ['void main() {', `in vec3 vIn, vShade; precision highp sampler2DShadow; uniform highp sampler2DShadow uShadow; uniform float uShadowOn;
float shaded() { vec3 q = vShade; if (uShadowOn < .5 || any(lessThan(q.xy, vec2(.005))) || any(greaterThan(q.xy, vec2(.995))) || q.z > 1.) return 1.; q.z -= .001; float e = 1.2 / float(textureSize(uShadow, 0).x); return mix(.58, 1., max(vIn.z, (texture(uShadow, q + vec3(-e, -.4 * e, 0.)) + texture(uShadow, q + vec3(.4 * e, -e, 0.)) + texture(uShadow, q + vec3(e, .4 * e, 0.)) + texture(uShadow, q + vec3(-.4 * e, e, 0.))) * .25)); }          // on the open river no machine throws a shadow, so they fade on the way there
void main() {`]];

export class Inlets {
  constructor(scene, yard) { this.scene = scene; this.yard = yard; const r = this.river = scene.getObjectByName?.('rivers')?.material; if (!r?.fragmentShader) { this.river = null; return; } this.frag = WORDS.reduce((f, [a, b]) => { const i = f.lastIndexOf(a); return i < 0 ? f : f.slice(0, i) + b + f.slice(i + a.length); }, r.fragmentShader); this.mat = this.material(1); }
  material(H) {
    const v = () => ({ value: new THREE.Vector3() }), w = () => ({ value: new THREE.Vector4() }), { uShadow, uShadowMat, uShadowOn } = this.yard.u;
    return new THREE.ShaderMaterial({ uniforms: { ...this.river.uniforms, uShadow, uShadowMat, uShadowOn, uAt: v(), uDown: v(), uOut: v(), uUpward: v(), uSpot: w(), uTurn: w(), uHalf: { value: H } }, vertexShader: VERT, fragmentShader: this.frag, transparent: true, depthWrite: false, side: THREE.DoubleSide });
  }
  /** Water for one dock: {mesh, u, dispose}, or null where no river is drawn. */
  add(m) {
    if (!this.river) return null; const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(m.pos, 3)); g.setAttribute('aWet', new THREE.BufferAttribute(m.wet, 4)); g.setIndex(new THREE.BufferAttribute(m.idx, 1));
    const mat = this.material(m.H), mesh = new THREE.Mesh(g, mat); mesh.name = 'dock water'; mesh.frustumCulled = false; mesh.renderOrder = 2; mesh.visible = false; this.scene.add(mesh);
    return { mesh, u: mat.uniforms, dispose: () => { this.scene.remove(mesh); g.dispose(); mat.dispose(); } };
  }
  dispose() { this.mat?.dispose(); }
}
