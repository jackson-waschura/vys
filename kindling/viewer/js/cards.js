// The far form of a tree is a picture of the near one. Once, at the start, each of the solid shapes (props.js) is drawn from all sides into one picture: from 16 directions round it and
// 7 heights, from level to straight down. A tree far off is one triangle that faces the eye and shows the two of those that come nearest (CARD_VERT in shaders/region.js). What the picture
// holds is not colour but the shape: which way the surface looks, how high up on the tree it is, and how much of the spot it covers. So the light, the snow and the season on it are worked out by
// the very same words as on the solid one, and nothing changes when one becomes the other. Smaller copies (mipmaps) hold the mean, so thin twigs become a veil and not a sieve.
import * as THREE from 'three';

export const TURNS = 16, RISES = 7, KINDS = 3, BROAD = 7.4, FIR = 8.6;        // KINDS: broad in leaf, needles, broad and bare
const TILE = [96, 128], PAD = 6;

/** From each height: [lowest, highest point on the picture, half the width of the bottom of the triangle, how high its tip is (below 0: it stands on its tip)], heights in the shape's own metres, the triangle in
 *  shares of the box; it holds the tree seen from this height and from the next. Broad trees in leaf and bare ones share theirs. wide: half the width of the box. */
export function outlines(points) {
  let wide = 0; for (const p of points) wide = Math.max(wide, Math.hypot(p[0], p[2])); wide *= 1.01;
  // Only points with nothing above them that is farther out can touch a side of the triangle, and of some hundred thousand they are a few dozen. edge[r]: those of a height, from the top and from the bottom, as x, y, x, y ...
  const rows = [], n = points.length * TURNS, X = new Float64Array(n), Y = new Float64Array(n), edge = [];
  for (let r = 0; r < RISES; r++) {
    const e = r / (RISES - 1) * Math.PI / 2, c = Math.cos(e), s = Math.sin(e); let lo = 1e9, hi = -1e9, o = 0;
    for (let k = 0; k < TURNS; k++) { const a = k / TURNS * 2 * Math.PI, hx = Math.sin(a), hz = Math.cos(a); for (const [x, y, z] of points) { X[o] = Math.abs((x * hz - z * hx) / wide) + .02; const v = Y[o++] = y * c - (x * hx + z * hz) * s; if (v < lo) lo = v; if (v > hi) hi = v; } }
    const h = hi - lo; for (let i = 0; i < n; i++) Y[i] = (Y[i] - lo) / h; edge.push([rim(X, Y, false), rim(X, Y, true)]); rows.push([lo, hi, 0, 0]);
  }
  rows.forEach((row, r) => { let best = 1e9; for (const turn of [false, true]) { const near = [edge[r][+turn], edge[Math.min(RISES - 1, r + 1)][+turn]]; for (let tip = 1.04; tip < 4; tip += .04) { let w = 0; for (const at of near) for (let i = 0; i < at.length; i += 2) w = Math.max(w, at[i] * (tip + .02) / (tip - at[i + 1])); if (w * tip < best) { best = w * tip; row[2] = w; row[3] = turn ? -tip : tip; } } } });
  return { rows, wide };
}
/** The points that no other one hides: none is both as far out and as high (turn: as low, and heights are counted from the top). */
function rim(X, Y, turn) {
  const B = 1024, far = new Float64Array(B + 2).fill(-1), n = X.length, up = turn ? i => 1 - Y[i] : i => Y[i]; for (let i = 0; i < n; i++) { const b = Math.floor(up(i) * B); if (X[i] > far[b]) far[b] = X[i]; }
  for (let b = B; b >= 0; b--) far[b] = Math.max(far[b], far[b + 1]);
  const keep = []; for (let i = 0; i < n; i++) if (X[i] >= far[Math.floor(up(i) * B) + 1]) keep.push(i);          // what is lower than a whole step and nearer in is out at once
  keep.sort((a, b) => up(b) - up(a) || X[b] - X[a]); const out = []; let most = -1; for (const i of keep) if (X[i] > most) { most = X[i]; out.push(X[i], up(i)); } return out;
}
const corners = (...shapes) => { const out = new Map(); for (const g of shapes) { const p = g.attributes.position.array; for (let i = 0; i < p.length; i += 3) { const q = [p[i], Math.max(0, p[i + 1]), p[i + 2]]; out.set(q.map(v => v.toFixed(2)).join(), q); } } return [...out.values()]; };

/** Uniforms: which picture, the boxes, and half their widths. fine: false for half the size, on slow phones. shapes: {broad, fir, bare}. */
export function bakeCards(renderer, { broad, fir, bare }, fine = true) {
  const boxes = [outlines(corners(broad, bare)), outlines(corners(fir))], [tw, th] = TILE.map(v => fine ? v : v / 2), W = tw * TURNS, H = th * RISES, box = [...boxes[0].rows, ...boxes[1].rows].map(r => new THREE.Vector4(...r));
  const atlas = new THREE.WebGLRenderTarget(W, H * KINDS, { depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter }), sharp = new THREE.WebGLRenderTarget(W, H, { samples: 4, generateMipmaps: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  const own = { uBox: { value: null }, uWide: { value: 1 }, uTall: { value: 1 }, uStem: { value: 0 } }, ink = new THREE.ShaderMaterial({ uniforms: own, side: THREE.DoubleSide, transparent: true, depthWrite: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
    vertexShader: `in vec4 aPart; in float aTile; uniform vec4 uBox[${RISES}]; uniform float uWide, uTall, uStem; out vec4 vV; out float vThere;
void main() {
  float turn = mod(aTile, ${TURNS}.), rise = floor(aTile / ${TURNS}.), a = turn * ${(2 * Math.PI / TURNS).toFixed(9)}, e = rise * ${(Math.PI / 2 / (RISES - 1)).toFixed(9)}; vec3 h = vec3(sin(a), 0., cos(a)), V = h * cos(e) + vec3(0., sin(e), 0.), U = vec3(0., cos(e), 0.) - h * sin(e), R = cross(U, V), p = position; vec4 box = uBox[int(rise + .5)]; vThere = 1.;
  bool bough = aPart.x > 9.5 && aPart.x < 10.5 && aPart.y > 90.; if (bough) { vec3 along = normal; along.y *= .9; float w = aPart.w, least = uWide / ${f1(tw / 2 - PAD)} * .6; p += normalize(cross(along, V) + 1e-6) * aPart.z * max(w, least); vThere = min(1., w / least * 1.2); }
  vec2 q = vec2(dot(p, R) / uWide, (dot(p, U) - box.x) / (box.y - box.x) * 2. - 1.) * vec2(${f1(1 - 2 * PAD / TILE[0])}, ${f1(1 - 2 * PAD / TILE[1])});
  vV = vec4(dot(normal, R), dot(normal, U), dot(normal, V), aPart.x < 9.5 || bough ? .2 + .8 * max(0., p.y) / uTall : 0.);
  if (uStem > .5 && aPart.x < 9.5) { gl_Position = vec4(2., 2., 2., 1.); return; }          // the trunk alone
  gl_Position = vec4((vec2(turn, rise) + .5 + q * .5) / vec2(${TURNS}., ${RISES}.) * 2. - 1., -(dot(p, V)) / 20., 1.);
}`, fragmentShader: `in vec4 vV; in float vThere; void main() { vec3 n = normalize(vV.xyz); if (n.z < 0.) n.xy = normalize(n.xy + 1e-5); gl_FragColor = vec4(n.xy * .5 + .5, vV.w, 1.) * vThere; }` });
  const copy = new THREE.ShaderMaterial({ uniforms: { uFrom: { value: sharp.texture } }, depthTest: false, depthWrite: false, blending: THREE.NoBlending, vertexShader: 'void main() { gl_Position = vec4(position.xy * 2., 0., 1.); }', fragmentShader: 'uniform sampler2D uFrom; uniform ivec2 uAt; void main() { gl_FragColor = texelFetch(uFrom, ivec2(gl_FragCoord.xy) - uAt, 0); }' }); copy.uniforms.uAt = { value: new THREE.Vector2() };
  const scene = new THREE.Scene(), camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), sheet = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), copy), tiles = new THREE.InstancedBufferAttribute(Float32Array.from({ length: TURNS * RISES }, (_, i) => i), 1);
  const was = renderer.getRenderTarget(), colour = renderer.getClearColor(new THREE.Color()), alpha = renderer.getClearAlpha(), auto = renderer.autoClear; renderer.setClearColor(0, 0); renderer.autoClear = false; atlas.scissorTest = true;
  [broad, fir, bare].forEach((shape, kind) => {
    const of = from => { const g = new THREE.InstancedBufferGeometry(); for (const n of ['position', 'normal', 'aPart']) g.setAttribute(n, from.attributes[n].clone()); g.setAttribute('aTile', tiles); g.instanceCount = TURNS * RISES; return g; }, m = new THREE.Mesh(of(shape), ink), b = boxes[kind === 1 ? 1 : 0]; m.frustumCulled = sheet.frustumCulled = false; own.uBox.value = b.rows.map(r => new THREE.Vector4(...r)); own.uWide.value = b.wide; own.uTall.value = kind === 1 ? FIR : BROAD;
    scene.add(m); renderer.setRenderTarget(sharp); renderer.clear(); renderer.render(scene, camera); m.geometry.dispose();
    if (kind === 2) { m.geometry = of(broad); own.uStem.value = 1; ink.uniformsNeedUpdate = true; renderer.render(scene, camera); m.geometry.dispose(); own.uStem.value = 0; } scene.remove(m);
    atlas.viewport.set(0, H * kind, W, H); atlas.scissor.set(0, H * kind, W, H); copy.uniforms.uAt.value.set(0, H * kind); scene.add(sheet); renderer.setRenderTarget(atlas); renderer.clear(); renderer.render(scene, camera); scene.remove(sheet);
  });
  renderer.setRenderTarget(was); renderer.setClearColor(colour, alpha); renderer.autoClear = auto; sharp.dispose(); ink.dispose(); copy.dispose(); sheet.geometry.dispose();
  return { atlas, uniforms: { uCards: { value: atlas.texture }, uCardBox: { value: box }, uCardWide: { value: new THREE.Vector2(boxes[0].wide, boxes[1].wide) }, uCardTile: { value: new THREE.Vector2(tw, th) } }, dispose: () => atlas.dispose() };
}
/** For the shader of the cards. q: where in the box, x -1..1, y 0..1; turn: which direction; rise: 0..6, how steeply seen; kind; lod. -> which way the surface looks to the right and up, how high up it is (below .1: the
 *  trunk), all three times the share that it covers, which is the fourth. */
export const CARDS_GLSL = /* glsl */`uniform sampler2D uCards;
vec4 cardAt(vec2 q, float turn, float rise, float kind, float lod) {
  vec2 p = vec2(turn + .5 + clamp(q.x, -1.03, 1.03) * ${f1(.5 - PAD / TILE[0])}, .5 + (clamp(q.y, -.015, 1.015) - .5) * ${f1(1 - 2 * PAD / TILE[1])} + kind * ${RISES}.) / vec2(${TURNS}., ${RISES * KINDS}.); float r = min(floor(rise), ${RISES - 2}.), k = rise - r, y = ${f1(1 / RISES / KINDS)};
  return mix(textureLod(uCards, p + vec2(0., r * y), lod), textureLod(uCards, p + vec2(0., (r + 1.) * y), lod), k);
}`;
function f1(x) { return x.toFixed(8); }
