// What moves between the towns: loads on the roads, bands of settlers and raiders, the lines from followers to their
// leaders, and the marks that quakes, fires, floods, inventions, deaths and the rest leave where and when they happen.
//
// Trade. A recording gives, per site, up to six partners and t/week sent to each. The way they take is found here on
// the recorded roads (course.js). From above every trading pair is a thread; loads run along it as beads whose number
// follows log(t/week), each direction in its own lane and in the sender's dye, with lanterns at night. Close up the
// thread becomes a road with carts on it. All motion happens in shaders; a new recorded frame costs one small buffer.
//
// What counts as much is measured against the busiest of the recording (course.js `measure`): where the greatest trade is
// a hundred kilograms a week, that is drawn as a great route, and a cart stands for a small load.
//
// ctx.opts.authority   falsy | true | uid of a person or of a tree's root: arcs from towns to their leader's town
// ctx.opts.trade === false hides trade;  ctx.opts.marks === false hides event marks
// ctx.flows            {stats, authority(uid|true|null), routeOf(uidA, uidB) -> {points: Float64Array unit vectors, n, km} | null}
import * as THREE from 'three';
import { M, RELIEF, RADIUS_KM } from '../grid.js';
import { shared } from '../shaders/globe-common.js';
import { courses, larger, hash } from '../course.js';
import { shape } from '../props.js';
import { BUILD_FRAG } from '../shaders/region.js';
import * as G from '../shaders/flows.js';
import { eased } from './ground.js';

/** Math.hypot, but quick and without leaving anything behind for the garbage collector. */
const span3 = (x, y, z = 0) => Math.sqrt(x * x + y * y + z * z);

const P = 80, ROWS = 32;                                                           // points per way; ways per texture layer
const TIER = [{ ways: 256, roads: 26, carts: 40 }, { ways: 512, roads: 40, carts: 90 }, { ways: 1024, roads: 48, carts: 160 }, { ways: 1536, roads: 56, carts: 240 }];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };

// Event kind (core/names.py EVENTS) -> mark. s: style in MARK_FRAG, c: colour or 'folk', km: true size, or 0 for a town-sized
// mark, px: least radius on screen, f: how many recorded frames it lasts, up: plume style, from: afar even when unimportant
const GOLD = [.90, .66, .24], INK = [.20, .13, .17], MARKS = {
  1: { s: 0, c: 'folk', px: 26, f: 5 }, 2: { s: 0, c: 'folk', px: 15, f: 3 }, 3: { s: 6, c: [.42, .37, .36], px: 16, f: 5 }, 4: { s: 0, c: GOLD, px: 20, f: 3 }, 5: { s: 0, c: [1, .80, .34], px: 32, f: 5 },
  6: { s: 0, c: [.72, .52, .28], px: 9, f: 2 }, 7: { s: 2, c: INK, px: 16, f: 3, up: 1 }, 8: { s: 6, c: [.50, .40, .32], px: 9, f: 2 }, 9: { s: 6, c: [.32, .28, .42], px: 18, f: 5 }, 10: { s: 6, c: [.55, .42, .18], px: 24, f: 6 },
  11: { s: 5, c: INK, px: 22, f: 4 }, 12: { s: 6, c: [.36, .46, .20], px: 24, f: 6 }, 13: { s: 1, c: INK, km: 46, px: 34, f: 3 }, 14: { s: 2, c: INK, km: 15, px: 26, f: 10, up: 0 }, 15: { s: 3, c: INK, km: 13, px: 24, f: 4 }, 16: { s: 4, c: INK, km: 34, px: 28, f: 7 },
  17: { s: 5, c: INK, km: 34, px: 28, f: 6 }, 18: { s: 2, c: INK, km: 8, px: 18, f: 4, up: 1 }, 19: { s: 0, c: 'folk', px: 18, f: 3 }, 20: { s: 6, c: [.30, .20, .36], px: 16, f: 4 }, 21: { s: 9, c: 'folk', px: 30, f: 6 }, 22: { s: 10, c: 'folk', px: 26, f: 5 },
  23: { s: 8, c: INK, px: 26, f: 4 }, 24: { s: 8, c: INK, px: 34, f: 6 }, 25: { s: 6, c: [.40, .34, .30], px: 15, f: 4 }, 26: { s: 10, c: GOLD, px: 14, f: 3 }, 27: { s: 0, c: [.36, .66, .62], px: 20, f: 4 }, 28: { s: 0, c: 'folk', px: 11, f: 2 },
  29: { s: 0, c: [1, .95, .82], px: 30, f: 4, up: 3 }, 30: { s: 7, c: INK, km: 26, px: 34, f: 9, up: 2 }, 31: { s: 6, c: [.17, .10, .12], px: 38, f: 9 }
};
const MARCH = { 2: 0, 23: 1, 24: 2 }, MAXM = 48, MAXP = 40, MAXA = 400, MAXR = 24;

export function create(ctx) {
  const { scene, data, grid, view, rig, bus, tex, clock } = ctx, sh = shared(ctx), course = courses(ctx, sh.uniforms.uNoise.value), S = data.S, E = rig.eye;
  const heightOf = eased(grid);
  const group = new THREE.Group(); group.name = 'flows'; scene.add(group);
  let T = TIER[ctx.opts.quality];
  const LAYERS = Math.ceil((TIER[3].ways + MAXR + TIER[3].roads) / ROWS), ways = new Float32Array(P * 2 * ROWS * LAYERS * 4), wayTex = new THREE.DataArrayTexture(ways, P * 2, ROWS, LAYERS);
  Object.assign(wayTex, { format: THREE.RGBAFormat, type: THREE.FloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false, unpackAlignment: 4 }); wayTex.needsUpdate = true;
  const U = {
    ...tex.uniforms, ...sh.uniforms, uRight: { value: rig.right }, uUp: { value: rig.up }, uBack: { value: rig.back }, uWays: { value: wayTex }, uEyeHi: { value: new THREE.Vector3() }, uEyeLo: { value: new THREE.Vector3() }, uEye: { value: new THREE.Vector3() },
    uPx: { value: .001 }, uPxM: { value: 1 }, uTime: { value: 0 }, uEyeH: { value: 900 }, uK: { value: 1 }, uLeast: { value: 1 }, uUnit: { value: 1 }, uOff: { value: 0 }, uGap: { value: 1 }, uStrength: { value: 1 }, uLamps: { value: 0 }, uShow: { value: 0 }, uDark: { value: 0 }
  };
  const stats = { pairs: 0, ways: 0, queue: 0, roads: 0, carts: 0, marks: 0, arcs: 0, routeMs: 0 };
  const over = { transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor };
  /** An instanced mesh with vec4 attributes from one interleaved array. */
  function instanced(base, names, max, vert, frag, order, extra) {
    const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', base.attributes.position); for (const n of ['normal', 'aPart']) if (base.attributes[n] && base.isInstancedBufferGeometry) g.setAttribute(n, base.attributes[n]); if (base.index) g.setIndex(base.index);
    const st = names.length * 4, a = new Float32Array(max * st), buf = new THREE.InstancedInterleavedBuffer(a, st).setUsage(THREE.DynamicDrawUsage); names.forEach((n, i) => g.setAttribute(n, new THREE.InterleavedBufferAttribute(buf, 4, i * 4)));
    const mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: U, vertexShader: vert, fragmentShader: frag, ...(extra || over) })); mesh.frustumCulled = false; mesh.renderOrder = order; mesh.visible = false; g.instanceCount = 0; group.add(mesh);
    return { mesh, a, st, max, show(n) { g.instanceCount = n; mesh.visible = n > 0; if (n) { buf.clearUpdateRanges(); buf.addUpdateRange(0, n * st); buf.needsUpdate = true; } } };
  }
  const strip = n => { const g = new THREE.BufferGeometry(), p = [], ix = []; for (let i = 0; i <= n; i++) p.push(i / n, -1, 0, i / n, 1, 0); for (let i = 0; i < n; i++) { const a = i * 2; ix.push(a, a + 1, a + 3, a, a + 3, a + 2); } g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.setIndex(ix); return g; };
  const threads = instanced(strip(P - 1), ['aL', 'aT', 'aH'], TIER[3].ways, G.threadVert(P, ROWS), G.THREAD_FRAG, 2);
  const roads = instanced(strip((P - 1) * 5), ['aL', 'aEa', 'aEb'], TIER[3].roads, G.roadVert(P, ROWS), G.ROAD_FRAG, 1.5);
  const marches = instanced(strip((P - 1) * 2), ['aL', 'aT'], MAXR, G.marchVert(P, ROWS), G.MARCH_FRAG, 8);
  const arcs = instanced(strip(28), ['aA', 'aB', 'aP'], MAXA, G.ARC_VERT, G.ARC_FRAG, 9, { ...over, depthTest: true });
  const disc = new THREE.PlaneGeometry(1, 1, 20, 20), marks = instanced(disc, ['aAt', 'aUp', 'aM', 'aC'], MAXM, G.MARK_VERT, G.MARK_FRAG, 7);
  const lamps = instanced(new THREE.PlaneGeometry(1, 1), ['aAt'], 512, G.LAMP_VERT, G.LAMP_FRAG, 6);
  const post = new THREE.PlaneGeometry(1, 1).translate(0, .42, 0), plumes = instanced(post, ['aAt', 'aUp', 'aM', 'aC'], MAXP, G.PLUME_VERT, G.PLUME_FRAG, 10);
  const cartShape = shape('cart'), carts = instanced(cartShape, ['aAt', 'aGo', 'aC'], TIER[3].carts, `
#define M ${M.toExponential(9)}
in vec4 aAt, aGo, aC; in vec4 aPart;    // place relative to the eye + size in metres | forward, metres rolled | folk colour, seed
uniform vec3 uEye; uniform float uSnow; out vec3 vRel, vN, vD, vObj; flat out vec3 vFolk; flat out vec4 vS, vT; out vec4 vP; flat out float vPart;
void main() {
  vec3 p = position, n = normal, up = normalize(uEye + aAt.xyz), f = normalize(aGo.xyz - up * dot(aGo.xyz, up)), s = cross(f, up);
  if (aPart.w > 0.) { float a = -aGo.w / .7, c = cos(a), q = sin(a); vec2 o = vec2(-.4, aPart.w); p.xy = o + mat2(c, q, -q, c) * (p.xy - o); n.xy = mat2(c, q, -q, c) * n.xy; }
  else if (p.x > 2.5) p.y += sin(aGo.w * 2.2 + p.x) * .05;
  vRel = aAt.xyz + (f * p.x + up * p.y + s * p.z) * aAt.w * M; vN = f * n.x + up * n.y + s * n.z; vD = up; vObj = position; vFolk = aC.rgb; vS = vec4(aC.a, 0., 1., uSnow * .8); vT = vec4(.3, 0., 10., 0.); vP = vec4(aPart.yz, position.y + 1.2, n.y); vPart = aPart.x;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * vRel, 1.);
}`, BUILD_FRAG, 3, { side: THREE.DoubleSide });
  U.uSnow = { value: 0 }; carts.mesh.material.uniforms = U;

  // ---- ways -------------------------------------------------------------------------------------------------------------
  const free = Array.from({ length: TIER[3].ways + MAXR + TIER[3].roads }, (_, i) => TIER[3].ways + MAXR + TIER[3].roads - 1 - i);
  function store(row, pts) {
    const layer = (row / ROWS) | 0; let o = row * P * 8;
    for (let i = 0; i < P; i++) { const x = pts[i * 3], y = pts[i * 3 + 1], z = pts[i * 3 + 2], hx = Math.fround(x), hy = Math.fround(y), hz = Math.fround(z); ways[o] = hx; ways[o + 1] = hy; ways[o + 2] = hz; ways[o + 4] = x - hx; ways[o + 5] = y - hy; ways[o + 6] = z - hz; o += 8; }
    wayTex.addLayerUpdate(layer); wayTex.needsUpdate = true;
  }
  const at = new Float64Array(3);
  let held = null, heldT = 0;
  /** The roads now. When years fly past they are looked at twice a second, not at every recorded frame. */
  function web() {
    if (held && (clock.playing || ctx.app.headSpeed > 2) && Math.abs(view.t - heldT) < Math.max(clock.playing ? clock.rate : 0, ctx.app.headSpeed) * .5) return held;
    heldT = view.t; return held = course.graph(view.mix < .5 ? view.a : view.b, S.cell);
  }
  /** Along the roads if there is a way over land; otherwise a straight crossing. */
  function findWay(ca, cb) {
    const cells = ca === cb ? null : course.route(ca, cb, view.land, web(), 5000); if (cells && cells.length > 1) return course.way(cells, web(), P);
    const X = grid.xyz, pts = new Float64Array(P * 3), km = Math.acos(clamp(X[ca * 3] * X[cb * 3] + X[ca * 3 + 1] * X[cb * 3 + 1] + X[ca * 3 + 2] * X[cb * 3 + 2], -1, 1)) * RADIUS_KM;
    for (let i = 0; i < P; i++) { const t = i / (P - 1); let l = 0; for (let d = 0; d < 3; d++) { at[d] = X[ca * 3 + d] * (1 - t) + X[cb * 3 + d] * t; l += at[d] * at[d]; } l = 1 / Math.sqrt(l || 1); for (let d = 0; d < 3; d++) pts[i * 3 + d] = at[d] * l; }
    return { points: pts, n: P, fine: pts, m: P, km: Math.max(km, .01), cells: [], at: [] };
  }

  // ---- who trades with whom ------------------------------------------------------------------------------------------------
  let readAt = -9; const pairs = new Map(), BIG = 1 << 21; let stamp = 0, lastA = null, lastB = null, wanted = [], queue = [], sortAt = new THREE.Vector3(), sortD = 0;
  const cellOf = uid => { let r = view.a.sites.find(uid); if (r >= 0) return view.a.sites.at(r, S.cell); r = view.b.sites.find(uid); return r >= 0 ? view.b.sites.at(r, S.cell) : data.sites[uid]?.cell ?? -1; };
  const hueOf = uid => { for (const f of [view.a, view.b]) { const r = f.sites.find(uid); if (r >= 0) return f.sites.at(r, S.folk); } return 0; };
  function read() {
    stamp++; lastA = view.a; lastB = view.b; const few = Math.max(.002, .02 * course.scale);          // two kilograms a week are not a trade route
    for (let k = 0; k < 2; k++) {
      const t = (k ? view.b : view.a).sites, R = t.rows;
      for (let r = 0; r < t.n; r++) {
        const o = r * t.stride, me = R[o];
        for (let i = 0; i < 6; i++) {
          const you = R[o + S.l0 + i * 2], w = R[o + S.t0 + i * 2]; if (!(you >= 0) || !(w > few) || you === me) continue;
          const lo = Math.min(me, you), key = lo * BIG + Math.max(me, you); let p = pairs.get(key);
          if (!p) { p = { key, a: lo, b: Math.max(me, you), t: [0, 0, 0, 0], stamp: 0, way: null, row: -1, land: -1, when: 0, fade: 0, ca: -1, cb: -1, score: 0, ha: 0, hb: 0, wait: false }; pairs.set(key, p); }
          if (p.stamp !== stamp) { p.stamp = stamp; p.t[0] = p.t[1] = p.t[2] = p.t[3] = 0; p.ca = cellOf(p.a); p.cb = cellOf(p.b); p.ha = hueOf(p.a); p.hb = hueOf(p.b); }
          p.t[k * 2 + (me === lo ? 0 : 1)] = w;
        }
      }
    }
    for (const [k, p] of pairs) if (p.stamp !== stamp) { if (p.row >= 0) { free.push(p.row); p.row = -1; } if (stamp - p.stamp > 40) pairs.delete(k); }
    stats.pairs = pairs.size; choose();
    let n = 0; const A = lamps.a, X = grid.xyz, t = view.a.sites;
    for (let r = 0; r < t.n && n < lamps.max; r++) { const pop = t.at(r, S.pop), c = t.at(r, S.cell) * 3, o = n * 4; if (!(pop > 0)) continue; A[o] = X[c]; A[o + 1] = X[c + 1]; A[o + 2] = X[c + 2]; A[o + 3] = pop; n++; }
    lamps.show(n);
  }
  const load = p => Math.max(p.t[0] + p.t[1], p.t[2] + p.t[3]);
  /** Which pairs get a way and a place in the buffers: the busiest, and those near the focus. */
  function choose() {
    sortAt.copy(rig.focus); sortD = rig.dist; wanted.length = 0; queue.length = 0; const X = grid.xyz, f = rig.focus, scale = Math.max(.03, rig.dist * 1.2);
    for (const p of pairs.values()) {
      if (p.stamp !== stamp || p.ca < 0 || p.cb < 0) continue;
      const a = p.ca * 3, b = p.cb * 3, d = Math.max(0, span3(X[a] + X[b] - 2 * f.x, X[a + 1] + X[b + 1] - 2 * f.y, X[a + 2] + X[b + 2] - 2 * f.z) / 2 - scale * .4) / scale; p.score = load(p) / (1 + d * d * 6); wanted.push(p);
    }
    wanted.sort((a, b) => b.score - a.score);
    for (let i = T.ways; i < wanted.length; i++) { const p = wanted[i]; if (p.row >= 0) { free.push(p.row); p.row = -1; } }
    if (wanted.length > T.ways) wanted.length = T.ways;
    const g = web(); rough = ctx.app.headSpeed > 2;
    for (const p of wanted) if (p.row < 0 || !p.way || !rough && (stale(p) || course.moved(p.way, g))) queue.push(p);
    dirty = true;
  }
  const stale = p => !p.way || p.land !== view.land.key || Math.abs(p.when - view.t) > 60;
  let dirty = false, rough = false;      // rough: years are flying past and the ways are those of a while ago
  function route() {
    const shot = ctx.app.opts.shot, t0 = performance.now(), until = t0 + (shot ? 1e9 : 2.5); let n = 0;
    while (queue.length && performance.now() < until) {
      const p = queue.shift(); if (p.stamp !== stamp) continue;
      const t1 = performance.now();
      if (!p.way || !rough && stale(p)) { p.way = findWay(p.ca, p.cb); p.land = view.land.key; p.when = view.t; }
      else if (!rough && course.moved(p.way, web())) p.way = course.way(p.way.cells, web(), P);
      if (p.row < 0) { if (!free.length) break; p.row = free.pop(); p.fade = shot ? 1 : 0; }
      store(p.row, p.way.points); n++; stats.routeMs = Math.max(stats.routeMs * .97, performance.now() - t1);
    }
    if (n) dirty = true; stats.queue = queue.length;
  }
  function fill() {
    dirty = false; let n = 0; const a = threads.a;
    for (const p of wanted) { if (p.row < 0 || !p.way) continue; const o = n++ * 12; a[o] = p.row; a[o + 1] = p.way.km; a[o + 2] = hash(p.a, p.b); a[o + 3] = 1; for (let i = 0; i < 4; i++) a[o + 4 + i] = p.t[i]; a[o + 8] = p.ha; a[o + 9] = p.hb; }
    threads.show(n); stats.ways = n;
  }

  // ---- roads and carts, close up ----------------------------------------------------------------------------------------------
  const v = new THREE.Vector3(), w = new THREE.Vector3(), near = []; let rolled = 0;
  // One strip per pair of neighbouring cells that a load passes, however many loads share it.
  const roadPool = Array.from({ length: TIER[3].roads }, () => ({ key: -1, a: 0, b: 0, row: -1, km: 0, seen: 0, way: null, frame: null, ga: new Float64Array(4), gb: new Float64Array(4) })), roadBy = new Map(), line = new Float64Array(P * 3); let turn = 0;
  /** How far a road's end must move so that it meets the nearest street of the town there: from[3] is the town's reach. */
  function gate(cell, pts, o, step, out) {
    const uid = siteAt.get(cell), s = uid === undefined ? null : ctx.region?.town(uid); out[0] = out[1] = out[2] = out[3] = 0; if (!s || !(s.radius > 0) || s.K <= 0) return;
    const R = Math.max(26, s.radius); out[3] = R * s.K * M;
    // where the road is when it comes within the town's reach
    let i = o, x = 0, y = 0, z = 0; for (let k = 0; k < P - 1; k++, i += step * 3) { x = pts[i] - s.dir.x; y = pts[i + 1] - s.dir.y; z = pts[i + 2] - s.dir.z; if (x * x + y * y + z * z > out[3] * out[3]) break; }
    let l = span3(x, y, z) || 1; x /= l; y /= l; z /= l; const px = (x * s.X.x + y * s.X.y + z * s.X.z) * R, pz = (x * s.Z.x + y * s.Z.y + z * s.Z.z) * R; let bd = 1e9, bx = px, bz = pz;
    for (const arm of s.plan.arms) { let e = arm[0]; for (const p of arm) if (span3(p[0], p[1]) <= R + 6) e = p; const d = span3(e[0] - px, e[1] - pz); if (d < bd) { bd = d; bx = e[0]; bz = e[1]; } }
    bx -= px; bz -= pz; for (let d = 0; d < 3; d++) { const k = d ? d === 1 ? 'y' : 'z' : 'x'; out[d] = (s.X[k] * bx + s.Z[k] * bz) * s.K * M; }
  }
  const siteAt = new Map(); let sitesOf = null;
  function roadOf(a, b, g) {
    const lo = Math.min(a, b), hi = Math.max(a, b), key = lo * 1e6 + hi; let r = roadBy.get(key);
    if (!r) { for (const x of roadPool) if (x.seen < turn && (!r || x.seen < r.seen)) r = x; if (!r || !(r.row >= 0) && !free.length) return null; if (r.key >= 0) roadBy.delete(r.key); r.key = key; r.a = lo; r.b = hi; r.frame = null; if (r.row < 0) r.row = free.pop(); roadBy.set(key, r); }
    if (r.frame !== g.frame) {
      if (!r.way) r.way = new Float64Array(P * 3); course.edge(g, lo, hi, P, line); let same = r.frame !== null; if (same) for (let i = 0; i < line.length; i += 21) if (Math.abs(line[i] - r.way[i]) > 1e-9) { same = false; break; }
      r.frame = g.frame; if (!same) { r.way.set(line); let l = 0; for (let i = 3; i < line.length; i += 3) l += span3(line[i] - line[i - 3], line[i + 1] - line[i - 2], line[i + 2] - line[i - 1]); r.km = l * RADIUS_KM; store(r.row, r.way); }
    }
    r.seen = turn; gate(lo, r.way, 0, 1, r.ga); gate(hi, r.way, (P - 1) * 3, -1, r.gb); return r;
  }
  function ground(dist, dt) {
    const show = smooth(25, 16, dist), K = U.uK.value; U.uShow.value = show; near.length = 0; let nr = 0, nc = 0;
    if (show > .01 && ctx.opts.trade !== false) {
      const g = web(), f = rig.focus, reach = Math.max(4, dist * 2.6) / RADIUS_KM; turn++;
      if (sitesOf !== view.a) { sitesOf = view.a; siteAt.clear(); const t = view.a.sites; for (let r = 0; r < t.n; r++) { const c = t.at(r, S.cell); if (!siteAt.has(c)) siteAt.set(c, t.at(r, 0)); } }
      for (const p of wanted) {
        if (p.row < 0 || !p.way) continue;
        const q = p.way.fine, m = p.way.m; let best = 9, bi = 0; for (let i = 0; i < m; i += 3) { const d = (q[i * 3] - f.x) ** 2 + (q[i * 3 + 1] - f.y) ** 2 + (q[i * 3 + 2] - f.z) ** 2; if (d < best) { best = d; bi = i; } }
        p.near = Math.sqrt(best); p.at = bi / (m - 1); if (p.near < reach + 2 / RADIUS_KM) near.push(p);
      }
      near.sort((a, b) => a.near - b.near);
      const X = grid.xyz, wide = (reach + 1.1 * course.cell) ** 2;
      for (const p of near) { const c = p.way.cells; for (let i = 0; i + 1 < c.length && nr < T.roads; i++) {
        const a = c[i] * 3, b = c[i + 1] * 3; if (((X[a] + X[b]) / 2 - f.x) ** 2 + ((X[a + 1] + X[b + 1]) / 2 - f.y) ** 2 + ((X[a + 2] + X[b + 2]) / 2 - f.z) ** 2 > wide) continue;
        const have = roadBy.get(Math.min(c[i], c[i + 1]) * 1e6 + Math.max(c[i], c[i + 1])); if (have && have.seen === turn) continue;
        const r = roadOf(c[i], c[i + 1], g); if (!r) continue; const o = nr++ * 12, A = roads.a; A[o] = r.row; A[o + 1] = r.km; A[o + 2] = hash(r.a, r.b); A[o + 3] = 1; for (let k = 0; k < 4; k++) { A[o + 4 + k] = r.ga[k]; A[o + 8 + k] = r.gb[k]; }
      } }
      rolled += dt * 2.1 * K;
      const lv = Math.log2(K), l0 = Math.floor(lv), fr = lv - l0, sp = 95 * 2 ** l0;
      U.uSnow.value = view.a.field('snow')[grid.locate(f.x, f.y, f.z)] / 255;
      const win = Math.max(260, dist * 1500);
      for (const p of near) {
        // carts: evenly spaced places that roll along, some of them taken
        const L = p.way.km * 1000, Q = p.way.fine, m = p.way.m, cells = p.way.cells, legs = cells.length - 1; if (legs < 1) continue;
        for (let dir = 0; dir < 2; dir++) {
          const t = p.t[dir] * (1 - view.mix) + p.t[dir + 2] * view.mix; if (t < .05 * course.scale) continue;
          const dens = clamp(.12 + .22 * Math.log2(1 + t / course.scale), 0, .95), mid = (dir ? 1 - p.at : p.at) * L, j0 = Math.ceil((Math.max(0, mid - win) - rolled) / sp), j1 = Math.floor((Math.min(L, mid + win) - rolled) / sp);
          for (let j = j0; j <= j1 && nc < T.carts; j++) {
            if (hash(p.a * 31 + dir, p.b, j * 2 ** l0) > dens) continue;
            const size = (j & 1 ? 1 - smooth(.3, .9, fr) : 1) * show; if (size < .02) continue;
            const s = j * sp + rolled, u = (dir ? 1 - s / L : s / L) * (m - 1), i = clamp(Math.floor(u), 0, m - 2), h = u - i, i0 = Math.max(0, i - 1) * 3, i1 = i * 3, i2 = i1 + 3, i3 = Math.min(m - 1, i + 2) * 3;
            for (let d = 0; d < 3; d++) { const A = Q[i0 + d], B = Q[i1 + d], C = Q[i2 + d], D = Q[i3 + d]; at[d] = B + .5 * h * (C - A + h * (2 * A - 5 * B + 4 * C - D + h * (3 * (B - C) + D - A))); }
            w.set(Q[i2] - Q[i1], Q[i2 + 1] - Q[i1 + 1], Q[i2 + 2] - Q[i1 + 2]).normalize(); if (dir) w.negate();
            // the road's own bend towards the gates of the towns at its two ends
            let inside = 1; v.set(at[0], at[1], at[2]);
            for (let leg = Math.max(0, Math.floor(u / (m - 1) * legs) - 1), z = Math.min(legs - 1, leg + 2); leg <= z; leg++) {
              const r = roadBy.get(Math.min(cells[leg], cells[leg + 1]) * 1e6 + Math.max(cells[leg], cells[leg + 1])); if (!r || r.seen !== turn) continue;
              for (let e = 0; e < 2; e++) { const G = e ? r.gb : r.ga; if (!(G[3] > 0)) continue; const c = (e ? r.b : r.a) * 3, d = span3(at[0] - X[c], at[1] - X[c + 1], at[2] - X[c + 2]); inside = Math.min(inside, smooth(G[3] * .9, G[3] * 1.1, d)); const k = near2(r, at) ? smooth(G[3] * 5, G[3], d) : 0; v.x += G[0] * k; v.y += G[1] * k; v.z += G[2] * k; }
            }
            if (inside < .02) continue; v.normalize();
            const cx = v.y * w.z - v.z * w.y, cy = v.z * w.x - v.x * w.z, cz = v.x * w.y - v.y * w.x, off = -1.5 * K * M; v.x += cx * off; v.y += cy * off; v.z += cz * off; v.normalize();
            const r = 1 + Math.max(0, heightOf(view.land.height, v.x, v.y, v.z)) * RELIEF * M, e = nc++ * 12, c = carts.a, col = sh.folkColor(dir ? p.hb : p.ha, rgb);
            c[e] = v.x * r - E.x; c[e + 1] = v.y * r - E.y; c[e + 2] = v.z * r - E.z; c[e + 3] = K * size * inside * 1.12; c[e + 4] = w.x; c[e + 5] = w.y; c[e + 6] = w.z; c[e + 7] = (s / K) % 1000; c[e + 8] = col[0]; c[e + 9] = col[1]; c[e + 10] = col[2]; c[e + 11] = hash(j, p.a);
          }
        }
      }
    }
    roads.show(nr); carts.show(nc); stats.roads = nr; stats.carts = nc;
  }
  /** Is this point on road r? Roads that meet in a town leave by different gates. */
  function near2(r, at) { let b = 1; for (let i = 0; i < P; i += 4) { const d = (r.way[i * 3] - at[0]) ** 2 + (r.way[i * 3 + 1] - at[1]) ** 2 + (r.way[i * 3 + 2] - at[2]) ** 2; if (d < b) b = d; } return b < (r.km / RADIUS_KM / 30) ** 2; }
  const rgb = [0, 0, 0];

  // ---- events ---------------------------------------------------------------------------------------------------------------------
  let ev = [];                                    // {e, t, mark, folk, dir}
  function ledger() {
    ev = []; for (const e of data.events) { const k = typeof e.kind === 'number' ? e.kind : data.manifest.names.events.indexOf(e.kind), m = MARKS[k];       // a recording gives the name of the kind
      if (!m || !(e.cell >= 0)) continue; ev.push({ e, k, t: Math.floor((e.step - data.step0) / data.stepsPerFrame + 1e-6), m, hue: null, seed: hash(e.id, 11), march: null, px: 0, py: 0, seen: 0 }); }
    ev.sort((a, b) => a.t - b.t);
  }
  const LONGEST = 12, live = [], marchRows = [];
  function origin(x) {                          // where the people of a march set out: the head town of the attackers, or for settlers the nearest older town of their dye
    const e = x.e, f = data.nearest(x.t) || view.a, t = f.sites, X = grid.xyz; let best = -1, bd = 1e9, bh = 0;
    const d2 = c => (X[c * 3] - X[e.cell * 3]) ** 2 + (X[c * 3 + 1] - X[e.cell * 3 + 1]) ** 2 + (X[c * 3 + 2] - X[e.cell * 3 + 2]) ** 2;
    if (MARCH[x.k]) for (let r = 0; r < t.n; r++) { const c = t.at(r, S.cell); if (c === e.cell) continue; const k = t.at(r, S.root_uid) === e.a ? 1 : t.at(r, S.head_uid) === e.a ? .2 : 0; if (!k) continue; const d = d2(c) * k; if (d < bd) { bd = d; best = c; bh = t.at(r, S.folk); } }
    else { const me = t.find(e.site_uid), hue = me >= 0 ? t.at(me, S.folk) : null; for (let r = 0; r < t.n; r++) { const c = t.at(r, S.cell); if (c === e.cell || t.at(r, 0) === e.site_uid) continue; const h = t.at(r, S.folk), dh = hue === null ? 0 : Math.abs(((h - hue + 1.5) % 1) - .5); const d = d2(c) * (1 + dh * 60); if (d < bd) { bd = d; best = c; bh = h; } } }
    return best < 0 ? null : { cell: best, hue: bh };
  }
  function events(dist) {
    let nm = 0, np = 0, nr = 0; live.length = 0; const t = view.t, playing = clock.playing, rate = playing ? clock.rate : 0, slow = .55 + rate * 2.4, km = dist, pxw = view.px;
    if (ctx.opts.marks !== false && ev.length) {
      const span = Math.max(LONGEST, slow * 1.2); let lo = 0, hi = ev.length; while (lo < hi) { const m = (lo + hi) >> 1; if (ev[m].t < t - span) lo = m + 1; else hi = m; }
      for (let i = lo; i < ev.length && ev[i].t < t + span; i++) {
        const x = ev[i], e = x.e, m = x.m, last = Math.max(m.f, slow), lead = Math.max(1.2, rate * 1.8), dtE = t - x.t, X = grid.xyz, c = e.cell * 3; if (dtE > last || dtE < -lead) continue;
        const ux = X[c], uy = X[c + 1], uz = X[c + 2]; if (ux * E.x + uy * E.y + uz * E.z < .985) continue;                             // beyond the horizon
        let age = clamp(dtE / last, 0, 1), s = (dtE < 0 ? 0 : 1) * (.45 + .55 * clamp((e.score ?? .5) + (e.mag ?? .5) * .5, 0, 1));
        if (!playing && dtE >= 0 && dtE < 1.2) age = Math.max(age, (view.time * .16 + x.seed) % 1 * .85);             // standing still at the moment it happens: let it play over and over
        s *= clamp(smooth(.05, .3, (e.score ?? .5) + smooth(260, 60, km) * .4), 0, 1); if (age >= 1) continue;
        const metres = Math.max(0, view.land.height[e.cell]), r = 1 + metres * RELIEF * M, rx = ux * r - E.x, ry = uy * r - E.y, rz = uz * r - E.z, away = span3(rx, ry, rz), P1 = pxw * away / rig.dist;
        const K = U.uK.value, real = (m.km ? m.km * (.55 + .45 * (e.mag ?? .5)) : .20 * Math.min(K, 9) * (.7 + .5 * (e.mag ?? .5))) / RADIUS_KM, R = Math.max(real, m.px * P1 * (.7 + .6 * (e.mag ?? .5))), Rpx = R / P1;
        const calm = m.km ? smooth(5, 1.6, Rpx / view.h) * .85 + .15 : smooth(.75, .4, Rpx / view.h) * (m.s === 6 ? smooth(6, 30, km) : m.s === 8 || m.s === 9 ? smooth(2, 12, km) : smooth(.12, .5, km));   // signs for a map; on the grass a blot reads as dirt and a slash as paint
        if (m.c === 'folk') { if (x.hue === null) { const q = view.a.sites.find(e.site_uid), q2 = q < 0 ? view.b.sites.find(e.site_uid) : -1; if (q >= 0) x.hue = view.a.sites.at(q, S.folk); else if (q2 >= 0) x.hue = view.b.sites.at(q2, S.folk); } sh.folkColor(x.hue ?? .12, rgb); } else { rgb[0] = m.c[0]; rgb[1] = m.c[1]; rgb[2] = m.c[2]; }
        if (s * calm > .01 && nm < MAXM && dtE >= 0) {
          const o = nm++ * 16, a = marks.a; a[o] = rx; a[o + 1] = ry; a[o + 2] = rz; a[o + 3] = Math.min(R, .6); a[o + 4] = ux; a[o + 5] = uy; a[o + 6] = uz; a[o + 7] = metres; a[o + 8] = m.s; a[o + 9] = age; a[o + 10] = s * calm; a[o + 11] = x.seed; a[o + 12] = rgb[0]; a[o + 13] = rgb[1]; a[o + 14] = rgb[2]; a[o + 15] = Rpx;
          // where it is on screen, for picking
          const z = -(rx * rig.back.x + ry * rig.back.y + rz * rig.back.z), tan = Math.tan(rig.fov * Math.PI / 360); x.px = (rx * rig.right.x + ry * rig.right.y + rz * rig.right.z) / (z * tan) * view.h / 2 + view.w / 2 + rig.shift.x; x.py = view.h / 2 - (rx * rig.up.x + ry * rig.up.y + rz * rig.up.z) / (z * tan) * view.h / 2 + rig.shift.y; if (s > .15 && z > 0) live.push(x);
        }
        if (m.up !== undefined && np < MAXP - 6) {
          const post = (style, high, wide, ag, st, dx = 0, dy = 0, seed = x.seed) => { if (st <= .005) return; const o = np++ * 16, a = plumes.a; a[o] = rx + rig.right.x * dx + rig.up.x * dy; a[o + 1] = ry + rig.right.y * dx + rig.up.y * dy; a[o + 2] = rz + rig.right.z * dx + rig.up.z * dy; a[o + 3] = high; a[o + 4] = ux; a[o + 5] = uy; a[o + 6] = uz; a[o + 7] = wide; a[o + 8] = style; a[o + 9] = ag; a[o + 10] = st; a[o + 11] = seed; a[o + 12] = rgb[0]; a[o + 13] = rgb[1]; a[o + 14] = rgb[2]; a[o + 15] = 0; };
          if (m.up === 0) { const h = Math.max(30 / RADIUS_KM * (.6 + .5 * e.mag), 84 * P1); post(0, h, h * .78, playing ? age : age * .5, s); }
          else if (m.up === 1) { const h = Math.max(m.km ? 1.6 / RADIUS_KM : .03 * K / RADIUS_KM, 17 * P1), n = m.km ? 5 : 2; for (let j = 0; j < n; j++) { const q = hash(e.id, j, 3), q2 = hash(e.id, j, 4), rr = R * (.15 + .5 * age) * (j ? 1 : 0); post(1, h * (.6 + .6 * q), h * .72, age, s, Math.cos(q2 * 6.28) * rr, Math.sin(q2 * 6.28) * rr, q); } }
          else if (m.up === 2) { const fall = dtE < 0 ? clamp(1 + dtE / lead, 0, 1) : 1, h = Math.max(120 / RADIUS_KM, 260 * P1); if (dtE < .01) post(2, h, h * .16, dtE < 0 ? fall : 1, clamp(e.score + .4, 0, 1) * smooth(0, .2, fall)); }
          else post(3, Math.max(26 / RADIUS_KM, 150 * P1), Math.max(3 / RADIUS_KM, 26 * P1), age, s * .85);
        }
        const mk = MARCH[x.k];
        if (mk !== undefined && nr < MAXR && e.score + (mk ? .4 : 0) + smooth(200, 60, km) * .3 > .25) {
          if (!x.march) { const from = view.land && (data.frame(x.t) || !ctx.clock.playing) ? origin(x) : null; if (from) { const row = free.length ? free.pop() : -1; if (row >= 0) { const way = findWay(from.cell, e.cell); store(row, way.points); x.march = { row, km: way.km, hue: from.hue }; marchRows.push(x); } } }
          const q = x.march; if (q) {
            const come = playing ? clamp((dtE + lead) / lead, 0, 1) : dtE >= 0 ? 1 : clamp((dtE + lead) / lead, 0, 1), go = dtE <= 0 ? 1 : 1 - smooth(.2, 1, dtE / Math.min(last, Math.max(2.5, slow))); x.seen = view.time;
            if (go > 0) { const o = nr++ * 8, a = marches.a; a[o] = q.row; a[o + 1] = q.km; a[o + 2] = x.seed; a[o + 3] = go * clamp(.5 + e.score, 0, 1) * smooth(.8, 4, km); a[o + 4] = come; a[o + 5] = mk; a[o + 6] = q.hue; a[o + 7] = age; }
          }
        }
      }
      for (let i = marchRows.length - 1; i >= 0; i--) { const x = marchRows[i]; if (view.time - x.seen > 6) { free.push(x.march.row); x.march = null; marchRows.splice(i, 1); } }
    }
    marks.mesh.material.depthTest = dist < 12;                     // from above, hills must not cut holes in a wide mark
    marks.show(nm); plumes.show(np); marches.show(nr); stats.marks = nm;
  }

  // ---- authority ---------------------------------------------------------------------------------------------------------------------
  const bonds = []; let bondsAt = null, bondsFor, shown = 0; const headSite = new Map();
  function follow(only) {
    bondsAt = view.a; bondsFor = only; bonds.length = 0; headSite.clear(); const t = view.a.sites, p = view.a.people, C = data.P;
    for (let r = 0; r < t.n; r++) headSite.set(t.at(r, S.head_uid), r);
    const siteOf = uid => { const q = p.find(uid); if (q >= 0) { const r = t.find(p.at(q, C.site_uid)); if (r >= 0) return r; } return headSite.get(uid) ?? -1; };
    let root = null; if (typeof only === 'number') { const q = p.find(only), r = q >= 0 ? siteOf(only) : headSite.get(only) ?? -1; root = r >= 0 ? t.at(r, S.root_uid) : only; }
    for (let r = 0; r < t.n && bonds.length < MAXA; r++) {
      const mine = t.at(r, S.root_uid); if (root !== null && mine !== root) continue;
      const q = p.find(t.at(r, S.head_uid)); let to = -1;
      if (q >= 0) { let up = p.at(q, C.leader_uid), hops = 0; while (up >= 0 && hops++ < 8) { const s = siteOf(up); if (s >= 0 && s !== r) { to = s; break; } const n = p.find(up); up = n >= 0 ? p.at(n, C.leader_uid) : -1; } }
      if (to < 0) to = siteOf(mine); if (to < 0 || to === r) continue;
      bonds.push({ a: t.at(r, S.cell), b: t.at(to, S.cell), hue: t.at(to, S.folk), w: clamp(Math.log10(1 + t.at(r, S.pop)) / 3.5, .1, 1), seed: hash(r, to) });
    }
  }
  function authority(dt) {
    const only = ctx.opts.authority, on = only !== undefined && only !== null && only !== false; shown = clamp(shown + (on ? dt : -dt) * (ctx.app.opts.shot ? 99 : 2.5), 0, 1); if (shown <= 0) { if (arcs.mesh.visible) arcs.show(0); return; }
    if (on && (bondsAt !== view.a || bondsFor !== only)) follow(only);
    const a = arcs.a, X = grid.xyz; let n = 0;
    for (const b of bonds) {
      const o = n * 12; let vis = 0; for (let k = 0; k < 2; k++) { const c = (k ? b.b : b.a) * 3, r = 1 + Math.max(0, view.land.height[c / 3]) * RELIEF * M + 2e-5, q = o + k * 4; if (X[c] * E.x + X[c + 1] * E.y + X[c + 2] * E.z > .98) vis++; a[q] = X[c] * r - E.x; a[q + 1] = X[c + 1] * r - E.y; a[q + 2] = X[c + 2] * r - E.z; }
      if (!vis) continue; a[o + 3] = b.hue; a[o + 7] = b.w; a[o + 8] = b.seed; a[o + 9] = shown * .92; n++;
    }
    arcs.show(n); stats.arcs = n;
  }

  const offs = [bus.on('data', e => { if (e.name === 'events' || e.name === 'sites') ledger(); }), bus.on('grow', () => { if (ev.length !== data.events.length) ledger(); }), bus.on('quality', q => { T = TIER[q]; lastA = null; })];
  ledger();
  const api = ctx.flows = { stats, authority(x) { ctx.opts.authority = x; }, routeOf(a, b) { const p = pairs.get(Math.min(a, b) * BIG + Math.max(a, b)); return p?.way || null; } };

  return {
    update(vw, dt) {
      group.visible = !!(view.a && view.land && tex.ready); if (!group.visible) return;
      const dist = rig.dist * RADIUS_KM, hi = U.uEyeHi.value, lo = U.uEyeLo.value; hi.set(Math.fround(E.x), Math.fround(E.y), Math.fround(E.z)); lo.set(E.x - hi.x, E.y - hi.y, E.z - hi.z); U.uEye.value.copy(E);
      U.uTime.value = view.time % 3600; U.uEyeH.value = view.height_km; U.uPx.value = view.px / rig.dist; U.uPxM.value = view.px / rig.dist / view.dpr / M; U.uK.value = larger(dist); U.uDark.value = 1 - view.day;
      if (course.busyVersion !== data.busiest.version) { courses(ctx, sh.uniforms.uNoise.value); held = null; lastA = null; }
      if ((view.a !== lastA || view.b !== lastB) && (clock.playing || ctx.app.headSpeed <= 2 || view.time - readAt > .15)) { readAt = view.time; read(); }
      else if (Math.abs(Math.log(rig.dist / sortD)) > .5 || sortAt.distanceTo(rig.focus) > Math.max(.02, rig.dist * .4)) choose();
      if (rough && ctx.app.headSpeed <= 2) { rough = false; choose(); }
      if (queue.length) route();
      if (dirty) fill();
      // from far away only the great routes, near by every one; the number of threads on screen stays about the same
      U.uUnit.value = course.scale; U.uLeast.value = (.10 + 2.6 * Math.pow(dist / 500, 1.5)) * course.scale; const gap = view.px * RADIUS_KM * 30; U.uGap.value = gap; U.uOff.value = (U.uOff.value + dt * gap * .85) % 4096;
      U.uStrength.value = ctx.opts.trade === false ? 0 : smooth(16, 27, dist) * .95; threads.mesh.visible = U.uStrength.value > .01 && threads.mesh.geometry.instanceCount > 0;
      U.uLamps.value = smooth(45, 160, dist); lamps.mesh.visible = U.uLamps.value > 0 && lamps.mesh.geometry.instanceCount > 0;
      ground(dist, dt); events(dist); authority(dt);
    },
    pick(ray) {
      let best = null, bd = ray.radius; for (const x of live) { const d = span3(x.px - ray.x, x.py - ray.y); if (d < bd) { bd = d; best = x; } }
      return best ? { kind: 'event', id: best.e.id, distance: bd + 3 } : null;
    },
    ready() { return !group.visible || queue.length === 0; },
    dispose() { offs.forEach(f => f()); scene.remove(group); group.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); wayTex.dispose(); if (ctx.flows === api) ctx.flows = null; }
  };
}
