// The measures laid over the map as marks: how much machine power every town has, as a disc, and how much is carried on every road and sea way, as
// a line. Coming near, the disc of a town opens into one for each of its machines: a pin that stands on the machine, beside it its power in figures. More is wider and in the next colour of the legend. The legend is made here too, of the same numbers, so it cannot say anything else.
//
// Colour and width go evenly from one step of the legend to the next: 55 kg looks like something between 30 and 100, not like 100. The figure for a place is what
// the busiest way there carries, also what only passes through, for that is what the line shows. A line is never half transparent: it goes by growing thin.
//
// What counts as much depends on the planet: the scale ends at a round number just above the most there ever was in what has been read of the
// recording, and goes down from there in five steps, each a third of the one before. The marks are ink on a map: pixels wide, on the true place.
// A disc takes the place of the town's own spot. From far off all discs shrink together, and those in the legend with them, so that they do not hide the
// land; where two still meet they are drawn as open rings. The number for the place looked at stays in the legend at every height.
//
// The recording has the power of a whole town only. A machine's own is its share of that, by what the workshop measured for its design in the water and
// cold of the place (`conditions`), so that all of them together make the town's.
//
// ctx.measure   {choose(overlay | null), size: what the discs are drawn at now, 1 as in the legend, legend(overlay) -> {title, marks: [{label, css, px}]}, items(overlay) -> [{id, value, px}], here(overlay) -> {name, value} | null, heatAt(degrees) -> [r, g, b]}
import * as THREE from 'three';
import { M, RADIUS_KM, groundRadius } from '../grid.js';
import { heatAt } from '../shaders/heat.js';
import { conditions, sortOf } from '../machine/compile.js';
import { Site, PLACE, wanted } from '../machine/site.js';
import { h, townHere } from './kit.js';

const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const hex = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16) / 255), STEPS = 5;
export const MEASURES = {
  power: { title: 'Machine power', ink: ['#9a766a', '#bd6b30', '#e09a35', '#f3c754', '#fff0b8'], px: [6.6, 17.5], units: [[1000, 'MW', .1], [1, 'kW', 0]] },          // radius of the disc
  goods: { title: 'Goods', ink: ['#f4dba2', '#ecab58', '#d9713a', '#a93732', '#5c1430'], px: [2.2, 11], units: [[1, 't a week', .1], [.001, 'kg a week', 0]] }          // width of the line
};
/** The top of the scale for the most there is: 1, 3, 10, 30 ... */
export const topOf = most => { if (!(most > 0)) return 1; const e = Math.floor(Math.log10(most) + 1e-9), m = most / 10 ** e; return m <= 1.0001 ? 10 ** e : m <= 3 ? 3 * 10 ** e : 10 ** (e + 1); };
/** The five values the legend shows, small to great. */
export const stopsOf = top => { const e = Math.floor(Math.log10(top) + 1e-9), three = top / 10 ** e > 2; return Array.from({ length: STEPS }, (_, i) => { const k = STEPS - 1 - i, half = three ? k : k + 1; return three ? (k % 2 ? 10 ** (e - (k - 1) / 2) : 3 * 10 ** (e - k / 2)) : (k % 2 ? 3 * 10 ** (e - half / 2) : 10 ** (e - k / 2)); }); };
/** Where a value stands on the scale, 0 at the least mark, 1 at the top; its colour lies as far between those of the steps. */
export const placeOn = (v, top) => clamp(1 + Math.log10(Math.max(v, 1e-12) / top) / ((STEPS - 1) / 2), 0, 1);
export const stepOf = (v, top) => placeOn(v, top) * (STEPS - 1);          // 0..4, where it stands between the steps
export const inkOf = (kind, v, top) => { const k = stepOf(v, top), i = Math.min(STEPS - 2, Math.floor(k)), a = hex(MEASURES[kind].ink[i]), b = hex(MEASURES[kind].ink[i + 1]); return a.map((c, j) => c + (b[j] - c) * (k - i)); };
const INKS = 'uniform vec3 uInk[5]; vec3 inkAt(float k) { int i = int(clamp(k, 0., 3.99)); return mix(uInk[i], uInk[i + 1], k - float(i)); }';
const wide = (m, v, top) => m.px[0] + (m.px[1] - m.px[0]) * placeOn(v, top);
/** A number for people: 3 kW, 300 W, 30 kg a week. all: the numbers that share one unit. */
export function said(kind, v, all = [v]) { const U = MEASURES[kind].units, u = U.find(([k, , least]) => Math.min(...all) >= k * least * .9995), n = v / u[0]; return [n >= 100 ? Math.round(n).toLocaleString('en') : String(+n.toPrecision(2)), u[1]]; }

const NEAR = .02 * M, INK = 'vec3(.145,.095,.11)', VIEW = `uniform vec2 uHalf; vec4 clip(vec3 rel) { return projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.); }`;
/** A stretch of a line: a capsule, so that corners close by themselves. Drawn twice, first all the dark edges, then all the colour. */
const LINE_VERT = `in vec4 aA, aB; in vec2 aC; uniform vec3 uRef, uEye; uniform float uEdge, uShow; ${VIEW} ${INKS} out vec2 vP; flat out vec3 vL; flat out vec4 vC;
void main() {
  vec3 a = aA.xyz + uRef, b = aB.xyz + uRef; vec4 p = clip(a), q = clip(b); float face = min(dot(normalize(uEye + a), -normalize(a)), dot(normalize(uEye + b), -normalize(b)));
  gl_Position = vec4(2., 2., 2., 1.); const float N = ${NEAR.toExponential(6)}; if (p.w < N && q.w < N || face <= .015) return;
  if (p.w < N) p = mix(p, q, (N - p.w) / (q.w - p.w)); if (q.w < N) q = mix(q, p, (N - q.w) / (p.w - q.w));                       // the part behind the eye
  vec2 s = p.xy / p.w * uHalf, e = q.xy / q.w * uHalf, d = e - s; float l = length(d); vec2 t = l > 1e-4 ? d / l : vec2(1., 0.), n = vec2(-t.y, t.x); float k = uShow * aC.y * smoothstep(.015, .09, face), h = (aA.w * .5 + uEdge) * k, w = h + 1.;
  vec2 at = (position.x < .5 ? s - t * w : e + t * w) + n * position.y * w; vP = vec2(position.x < .5 ? -w : l + w, position.y * w); vL = vec3(l, h, 0.); vC = vec4(uEdge > 0. ? ${INK} : inkAt(aC.x), min(1., 1.5 * h)); gl_Position = vec4(at / uHalf, 0., 1.);
}`;
const LINE_FRAG = `precision highp float; in vec2 vP; flat in vec3 vL; flat in vec4 vC;
void main() { float r = length(vP - vec2(clamp(vP.x, 0., vL.x), 0.)), a = clamp(vL.y + .5 - r, 0., 1.) * vC.a; if (a < .004) discard; gl_FragColor = vec4(vC.rgb, a); }`;
/** A disc, standing on its place or lifted off it on a stem. aA: place from the eye, radius px; aC: step of the legend, strength, height of its middle over the place in px, how far it is open 0..1. */
const DISC_VERT = `in vec4 aA, aC; uniform vec3 uEye; ${VIEW} ${INKS} out vec2 vP; flat out vec3 vR; flat out vec4 vC;
void main() { vec4 p = clip(aA.xyz); float face = dot(normalize(uEye + aA.xyz), -normalize(aA.xyz)), pin = step(.5, aC.z); gl_Position = vec4(2., 2., 2., 1.); if (p.w < ${NEAR.toExponential(6)} || max(face, pin) <= .015) return; vR = vec3(aA.w, aC.z, aC.w); float R = aA.w + 2.5;
  vP = vec2(position.x * R, position.y > 0. ? R : -max(R, aC.z + 3.)); vC = vec4(aC.x < -.5 ? vec3(.80,.76,.68) : inkAt(aC.x), aC.y * max(smoothstep(.015, .09, face), pin)); gl_Position = vec4(p.xy / p.w + (vP + vec2(0., aC.z)) / uHalf, 0., 1.); }`;
const DISC_FRAG = `precision highp float; in vec2 vP; flat in vec3 vR; flat in vec4 vC; uniform float uShow;
void main() {
  float r = length(vP), R = vR.x, body = clamp(R + .5 - r, 0., 1.), rim = clamp(R + 1.8 - r, 0., 1.), hole = clamp(R - max(2.6, R * .28) + .5 - r, 0., 1.) * vR.z, line = clamp(R - max(2.6, R * .28) + 1.5 - r, 0., 1.) * vR.z - hole;
  vec4 c = vec4(mix(${INK}, vC.rgb, body), rim); c.rgb = mix(c.rgb, ${INK}, line * .6); c.a *= 1. - hole * .86;
  if (vR.y > .5) { float stem = clamp(1.6 - abs(vP.x), 0., 1.) * step(vP.y, -R) * clamp(vP.y + vR.y + .5, 0., 1.), foot = clamp(2.9 - length(vP + vec2(0., vR.y)), 0., 1.), k = max(stem, foot) * (1. - rim); c = mix(c, vec4(${INK}, 1.), k); float edge = clamp(2.4 - abs(vP.x), 0., 1.) * step(vP.y, -R) * step(-vR.y, vP.y) * (1. - max(k, rim)); c = mix(c, vec4(.96,.92,.84, .75), edge); }
  float a = c.a * vC.a * uShow; if (a < .004) discard; gl_FragColor = vec4(c.rgb, a);
}`;

export function create(ctx) {
  const { scene, rig, data, view, opts } = ctx, S = data.S, E = rig.eye, still = !!ctx.app.opts.shot, group = new THREE.Group(); group.name = 'measures'; scene.add(group);
  const common = { uRef: { value: new THREE.Vector3() }, uEye: { value: new THREE.Vector3() }, uHalf: { value: new THREE.Vector2(200, 400) } }, most = { power: 0, goods: 0 }, top = { power: 1, goods: 1 }, show = { power: 0, goods: 0 };
  function mesh(base, names, order, vert, frag, uniforms) {
    const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(base, 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.instanceCount = 0;
    const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: { ...common, ...uniforms }, vertexShader: vert, fragmentShader: frag, transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide })); m.frustumCulled = false; m.renderOrder = order; m.visible = false; group.add(m);
    return m;
  }
  /** Instances in one growing array, shared by several meshes. */
  function pool(meshes, parts, stride) {
    const o = { a: new Float32Array(0), n: 0, buf: null, room(k) { if ((o.n + k) * stride <= o.a.length) return; const old = o.a; o.a = new Float32Array(Math.ceil(Math.max(64, (o.n + k) * 1.6)) * stride); o.a.set(old.subarray(0, o.n * stride)); o.buf = null; },
      done() { if (!o.n) { for (const m of meshes) m.geometry.instanceCount = 0; return; } if (!o.buf) { o.buf = new THREE.InstancedInterleavedBuffer(o.a, stride).setUsage(THREE.DynamicDrawUsage); for (const m of meshes) { m.geometry.dispose(); parts.forEach(([name, size, at]) => m.geometry.setAttribute(name, new THREE.InterleavedBufferAttribute(o.buf, size, at))); m.geometry._maxInstanceCount = undefined; } } o.buf.clearUpdateRanges(); o.buf.addUpdateRange(0, o.n * stride); o.buf.needsUpdate = true; for (const m of meshes) m.geometry.instanceCount = o.n; } }; return o;
  }
  const strip = [0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0], square = [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], ink = k => ({ uInk: { value: MEASURES[k].ink.map(c => new THREE.Vector3(...hex(c))) }, uShow: { value: 0 } });
  const goods = ink('goods'), power = ink('power'), edge = mesh(strip, null, 6.25, LINE_VERT, LINE_FRAG, { ...goods, uEdge: { value: 1.3 } }), core = mesh(strip, null, 6.3, LINE_VERT, LINE_FRAG, { ...goods, uEdge: { value: 0 } }), disc = mesh(square, null, 7.6, DISC_VERT, DISC_FRAG, power);
  const lines = pool([edge, core], [['aA', 4, 0], ['aB', 4, 4], ['aC', 2, 8]], 10), discs = pool([disc], [['aA', 4, 0], ['aC', 4, 4]], 8);

  // ---- what there is: kW of every town, t a week on every piece of way --------------------------------------------------------------------
  const kw = new Map(), tons = new Map(), read = new Set(); let epoch = data.epoch, kwA = null, kwB = null, kwMix = -1;
  /** The most that any town had in what has been read so far: the scale must not change with the year shown. */
  function greatest() {
    if (epoch !== data.epoch) { epoch = data.epoch; read.clear(); most.power = most.goods = 0; }
    const look = f => { if (!f || read.has(f.i)) return; read.add(f.i); const t = f.sites; for (let r = 0; r < t.n; r++) most.power = Math.max(most.power, t.at(r, S.power)); };
    for (const f of data.keys.values()) look(f); look(view.a); look(view.b); most.goods = Math.max(most.goods, data.busiest.trade || 0); for (const k in most) top[k] = topOf(most[k]);
  }
  function census() {
    if (kwA === view.a && kwB === view.b && kwMix === view.mix) return; kwA = view.a; kwB = view.b; kwMix = view.mix; kw.clear();
    for (const [f, k] of [[view.a, 1 - view.mix], [view.b, view.mix]]) { const t = f.sites; if (k > 0) for (let r = 0; r < t.n; r++) { const u = t.at(r, 0); kw.set(u, (kw.get(u) || 0) + t.at(r, S.power) * k); } }
  }
  function carried() { tons.clear(); ctx.roads?.each(p => { const w = p.go + p.back; if (w > 0) for (const { key } of p.way.pieces) tons.set(key, (tons.get(key) || 0) + w); }); }
  const least = k => top[k] * 1e-3;                             // less than a thousandth of the greatest is as good as nothing

  // ---- drawing --------------------------------------------------------------------------------------------------------------------------
  const ref = new Float64Array(3), order = []; let laid = { version: -1, t: NaN, mix: 0, dist: 0, top: 0, at: -1 };
  function lay() {
    carried(); ref[0] = E.x; ref[1] = E.y; ref[2] = E.z; lines.n = 0; const R = ctx.roads, eye = E.length(), pixel = view.px / rig.dist / M * .4, m = MEASURES.goods; if (!R) return lines.done(); order.length = 0;
    for (const [key, w] of tons) { const q = R.pieces.get(key); if (q && w >= least('goods')) order.push([w, q]); } order.sort((a, b) => a[0] - b[0]);          // the greatest on top
    for (const [w, q] of order) {
      const l = q.line, c = l.mid, off = Math.hypot(c[0] - E.x, c[1] - E.y, c[2] - E.z); if ((c[0] * E.x + c[1] * E.y + c[2] * E.z) / eye < 1 / eye - .012 - l.r) continue;
      const ix = l.points(Math.max(0, off - l.r) * pixel), p = l.p, W = wide(m, w, top.goods), k = stepOf(w, top.goods), alive = Math.min(1, q.alive); lines.room(ix.length); let last = -1; const a = lines.a;
      for (let j = 0; j < ix.length; j++) {
        const i = ix[j]; if (l.worth[i] < Math.hypot(p[i * 3] - E.x, p[i * 3 + 1] - E.y, p[i * 3 + 2] - E.z) * pixel) continue;
        if (last >= 0) { const o = lines.n++ * 10; for (let d = 0; d < 3; d++) { a[o + d] = p[last * 3 + d] - ref[d]; a[o + 4 + d] = p[i * 3 + d] - ref[d]; } a[o + 3] = W; a[o + 7] = 0; a[o + 8] = k; a[o + 9] = alive; } last = i;
      }
    }
    lines.done();
  }
  /** How large the discs are, by height in km: as the legend was drawn over a region, smaller over half the planet and beside single machines. */
  const sized = km => 1 - .5 * smooth(180, 900, km) - .25 * smooth(12, 4, km);
  // ---- the machines of a town: where each stands and its share of the town's power
  const yards = new Map(), P3 = [0, 0, 0];
  /** How fast the river of a cell runs: the simulation's own rule, as in layers/machines.js. */
  function current(cell) {
    const land = view.land, b = land?.river?.[cell] || 0, d = land?.down?.[cell] ?? -1, X = ctx.grid.xyz; if (!b) return 0; const flow = .1 * 1e5 ** ((b - 1) / 254); let slope = .002;
    if (d >= 0) { const a = Math.acos(clamp(X[cell * 3] * X[d * 3] + X[cell * 3 + 1] * X[d * 3 + 1] + X[cell * 3 + 2] * X[d * 3 + 2], -1, 1)) * RADIUS_KM; slope = clamp((land.height[cell] - Math.max(land.height[d], 0)) / a / 1000, 2e-4, .08); }
    return clamp((flow / 20) ** .14 * (slope / .006) ** .3 * smooth(.15, 2, flow), 0, 6);
  }
  /** {list: [{dir, up, share}], open} of a town whose plan is there, or null. */
  function yard(uid) {
    const plan = ctx.region?.town(uid)?.plan, f = view.a, r = f.sites.find(uid); let y = yards.get(uid); if (y && y.f === f && y.plan === plan) return y.list.length ? y : null; if (!plan || r < 0) return null;
    const t = f.sites, kinds = [], land = ctx.land.now, n = ctx.roads?.seat.get(uid), seat = n === undefined ? null : land?.seat(n); if (!seat) return null;
    for (let i = 0; i < 6; i++) { const k = t.at(r, S['n' + i]), d = data.designById.get(t.at(r, S['d' + i])); if (k > 0 && d) kinds.push({ d, k, sort: sortOf(d) }); }
    const cell = t.at(r, S.cell), key = kinds.map(q => `${q.d.id}x${q.k}`).join(' ') + '@' + view.land?.key; if (y && y.key === key && y.plan === plan) { y.f = f; return y.list.length ? y : null; }
    const speed = current(cell), temp = data.lut.temp?.[f.field('temp')[cell]] ?? 15, does = new Map(kinds.map(q => [q.d, Math.max(0, conditions(q.d, sortOf(q.d) === 'water' || speed ? speed : 0, 7, temp).power)])); let all = 0, many = 0; for (const q of kinds) { all += q.k * does.get(q.d); many += q.k; }
    const site = y?.plan === plan ? y.site : new Site(land, uid, seat, plan), list = [];
    for (const w of wanted(kinds, seat.reach >= 0)) { const e = w.kind === 'water' && plan.docks ? site.dock(w.n) : null, s = e || site.yard(PLACE[w.kind], w.n); if (!s) continue; const x = e ? e.x - e.nx * 4 : s.x, z = e ? e.z - e.nz * 4 : s.z; site.at(x, z, P3); list.push({ name: `${w.design.id}:${w.kind}${w.n}`, dir: new THREE.Vector3(...P3), up: Math.max(land.height(...P3), 0), share: all > 0 ? does.get(w.design) / all : 1 / many, word: null, dx: 0 }); }
    if (y) for (const m of y.list) m.word?.remove(); yards.set(uid, y = { f, key, plan, site, list, many, open: y?.open || 0 }); return list.length ? y : null;
  }

  const marks = [], tan = () => Math.tan(rig.fov * Math.PI / 360), foot = new THREE.Vector3(); let nm = 0, scale = 1, wroteAt = 0;
  /** One more disc to be drawn; where it comes to lie on the screen decides which of them meet. */
  function mark(dir, r, v, W, alpha, pin) {
    const m = marks[nm] ||= { rel: new THREE.Vector3(), tag: null }, d = m.rel.set(dir.x * r - E.x, dir.y * r - E.y, dir.z * r - E.z), deep = -d.dot(rig.back); if (deep <= 0 || alpha < .004) return null; nm++;
    const k = view.h / 2 / (deep * tan()); m.x = d.dot(rig.right) * k + view.w / 2 + rig.shift.x; m.y = view.h / 2 - d.dot(rig.up) * k + rig.shift.y - (m.lift = pin * (W + 9 + Math.min(46, k * M * 3.2))); m.v = v; m.R = W; m.a = alpha; m.open = 0; m.tag = null; return m;
  }
  function dot(dt) {
    census(); nm = 0; const T = ctx.flows?.towns || [], km = rig.dist * RADIUS_KM, now = performance.now(), low = least('power'), W = ctx.workshop; scale = sized(km);
    for (const y of yards.values()) y.near = 0;
    for (const q of T) {
      const v = kw.get(q.uid) || 0; q.disc = 0; if (v < low || !q.seen) continue;          // what is beyond the horizon must not open those in front
      // from where its machines lie apart on the screen they have a mark each
      const apart = smooth(22, 44, 150 * q.px), y = apart > 0 ? yard(q.uid) : null; if (y) { y.open = still ? 1 : Math.min(1, y.open + dt * 2.5); y.near = apart * y.open; }
      const whole = 1 - (y ? y.near : smooth(40, 90, 150 * q.px)), size = wide(MEASURES.power, v, top.power) * scale; if (whole > .004) mark(q.dir, groundRadius(q.up), v, size, .95 * whole, 0); q.disc = size * whole * power.uShow.value;
      if (y) for (const m of y.list) {
        const own = v * m.share, real = W?.uid === q.uid ? W.machines.find(x => x.name === m.name && !x.leaving) : null; let dir = m.dir, r = groundRadius(m.up) + 3 * M; if (real) { foot.set(real.cx, real.y + (real.dock ? 2 : real.top * .7), real.cz).applyMatrix4(W.group.matrix); r = foot.length(); dir = foot.divideScalar(r); }
        const dim = own < low, k = mark(dir, r, own, dim ? 3.6 : wide(MEASURES.power, own, top.power) * scale, .97 * y.near, smooth(30, 75, 150 * q.px)); if (k) { k.dim = dim; k.tag = m; k.said = 150 * q.px > 42; }
      }
    }
    order.length = 0; for (let i = 0; i < nm; i++) { const p = marks[i]; order.push(p); for (let j = 0; j < i; j++) { const q = marks[j], in_ = p.R + q.R + 1 - Math.hypot(p.x - q.x, p.y - q.y); if (in_ > 0) { const o = smooth(0, .3, in_ / Math.min(p.R, q.R)) * Math.min(1, 1.4 * Math.min(p.a, q.a)); p.open = Math.max(p.open, o); q.open = Math.max(q.open, o); } } }
    order.sort((a, b) => b.R - a.R);                            // the small ones lie on the great ones
    discs.n = 0; discs.room(nm); const a = discs.a; for (const m of order) { const o = discs.n++ * 8; a[o] = m.rel.x; a[o + 1] = m.rel.y; a[o + 2] = m.rel.z; a[o + 3] = m.R; a[o + 4] = m.tag && m.dim ? -1 : stepOf(m.v, top.power); a[o + 5] = m.a; a[o + 6] = m.lift; a[o + 7] = m.open; } discs.done();
    if (now - wroteAt > (still ? 0 : 160)) { wroteAt = now; write(); }
    for (const m of order) { const g = m.tag; if (!g?.word) continue; put(g.word, m, g.dx); if (g.fresh && !--g.fresh) g.word.classList.add('on'); if (g.left) put(g.left, m, g.was); }
    for (let i = leaving.length; i--;) if (now - leaving[i].at > 400) { const { el, g } = leaving[i]; el.remove(); if (g.left === el) g.left = null; leaving.splice(i, 1); }
    for (const [uid, y] of yards) if (!y.near) { for (const m of y.list) if (m.word) { m.word.remove(); m.word = null; } if (yards.size > 12) yards.delete(uid); }
  }
  // the figures beside the pins, where there is room: the strongest first, and never on another pin or figure. One that is there stays; a new one, or one that changes sides, needs 6 px to spare
  const words = h('div', { 'aria-hidden': 'true' }), taken = [], none = [], leaving = [], put = (el, m, dx) => { el.style.transform = `translate(${(m.x + dx).toFixed(1)}px, ${(m.y - 9).toFixed(1)}px)`; }; ctx.ui.root.prepend(words);
  /** It changes sides: what is seen fades where it is, and a new one comes up on the other side. */
  const over = g => { g.left?.remove(); g.left = g.word; g.was = g.dx; leaving.push({ el: g.left, g, at: performance.now() }); g.word = g.left.cloneNode(true); g.word.classList.remove('on'); g.left.classList.remove('on'); words.append(g.word); g.fresh = 2; };
  let lastWrite = 0;
  function write() {
    const now = performance.now(), dt = (now - lastWrite) / 1000; lastWrite = now; for (const m of order) if (m.tag) { const g = m.tag; g.vx = dt < .5 && g.wrote ? (m.x - g.lx) / dt : 0; g.lx = m.x; g.wrote = true; }          // and it must still have its room in 1.2 s
    taken.length = 0; for (const y of yards.values()) for (const m of y.list) m.live = false; for (const m of order) taken.push([m.x - m.R - 1, m.y - m.R - 1, m.x + m.R + 1, m.y + m.R + 1, m]);
    for (const m of order) {
      const g = m.tag; if (!g) continue; let ok = 0; g.live = true; const text = m.dim ? '0 kW' : said('power', m.v).join(' '), w = text.length * 7.6 + 6, on = !still && !!g.word && (g.fresh > 0 || g.word.classList.contains('on'));
      if (m.said && power.uShow.value > .5) for (const dx of g.dx > 0 || !g.dx ? [m.R + 5, -m.R - 5 - w] : [-m.R - 5 - w, m.R + 5]) { const b = [m.x + dx, m.y - 9, m.x + dx + w, m.y + 9, m], p = still || on && dx > 0 === g.dx > 0 ? 0 : 6; if (b[0] < 4 + p || b[2] > view.w - 4 - p || p && !still && (b[0] + g.vx * 1.2 < 4 || b[2] + g.vx * 1.2 > view.w - 4) || taken.some(q => q[4] !== m && q[0] < b[2] + p && q[2] > b[0] - p && q[1] < b[3] + p && q[3] > b[1] - p)) continue; ok = dx; taken.push(b); break; }
      if (ok) { if (!g.word) { words.append(g.word = h('div.name.watts', text)); g.word.dataset.pin = g.name; } else { if (on && ok > 0 !== g.dx > 0) over(g); if (g.word.textContent !== text) g.word.textContent = text; } g.dx = ok; if (!g.fresh) g.word.classList.add('on'); } else if (g.word) { g.fresh = 0; g.word.classList.remove('on'); }
    }
    for (const y of yards.values()) for (const m of y.list) if (!m.live && m.word) { m.fresh = 0; m.word.classList.remove('on'); }
  }

  // ---- for the legend and the exam ----------------------------------------------------------------------------------------------------
  const ax = new THREE.Vector3(), ay = new THREE.Vector3(), ROUND = [0, 1, 2, 3].map(i => Math.max(0, 1 - Math.abs(i * .4 - .42)) + Math.max(0, 1 - i * .4 - .42));
  const api = ctx.measure = {
    heatAt: t => heatAt(t).map(v => v * 255), choose(o) { opts.overlay = o; ctx.bus.emit('measure', o); }, get tops() { return top; }, get size() { return edge.visible ? Math.max(.3, goods.uShow.value) : scale; }, ink: (k, v) => inkOf(k, v, top[k]).map(x => x * 255), /** What the pins and their figures cover, for other words on the map: [left, top, right, bottom]. */ get covered() { return disc.visible ? taken.filter(q => q[4].tag) : none; },
    /** The machines that have a mark of their own now: for the exam. */
    pins: () => marks.slice(0, nm).filter(m => m.tag).map(m => ({ name: m.tag.name, value: m.v, x: m.x, y: m.y, footY: m.y + m.lift, r: m.R, alpha: m.a * power.uShow.value, dir: m.tag.dir.toArray() })), discs: () => marks.slice(0, nm).filter(m => !m.tag).map(m => ({ value: m.v, x: m.x, y: m.y, r: m.R, open: m.open, alpha: m.a * power.uShow.value })),
    legend(k) { const m = MEASURES[k]; if (!m) return null; greatest(); const s = stopsOf(top[k]); return { title: m.title, unit: said(k, s[0], s)[1], marks: s.map((v, i) => ({ value: v, label: said(k, v, s)[0], css: m.ink[i], px: wide(m, v, top[k]) })) }; },
    items(k) { return k === 'power' ? [...kw].filter(([, v]) => v >= least(k)).map(([id, value]) => ({ id, value, px: wide(MEASURES[k], value, top[k]) * scale })) : k === 'goods' ? [...tons].filter(([, v]) => v >= least(k)).map(([id, value]) => ({ id, value, px: wide(MEASURES[k], value, top[k]) })) : []; },
    /** Warmth and water at the very place looked at. */
    field(k) {
      const name = { heat: 'temp', water: 'moist' }[k], l = data.lut[name], a = view.a?.field(name); if (!l || !a) return null; const f = view.focus, b = view.b?.field(name) || a, c = ctx.grid.cell_km / RADIUS_KM;
      // as round as the map shows it (globe-surface.js): the mean over the cells about, or the figure would not be that of the colour
      ax.set(-f.y, f.x, 0); if (ax.lengthSq() < 1e-9) ax.set(1, 0, 0); ax.normalize(); ay.crossVectors(f, ax); let sum = 0, all = 0;
      for (let i = -3; i <= 3; i++) for (let j = -3; j <= 3; j++) { const w = ROUND[Math.abs(i)] * ROUND[Math.abs(j)], q = foot.copy(f).addScaledVector(ax, i * .4 * c).addScaledVector(ay, j * .4 * c).normalize(), n = ctx.grid.locate(q.x, q.y, q.z); sum += w * (l[a[n]] * (1 - view.mix) + l[b[n]] * view.mix); all += w; }
      return { sea: ctx.surface.metres(f) < 0, value: sum / all };
    },
    /** The town looked at, or the whole planet from far off: its power, or what the busiest way there carries. */
    here(k) {
      if (!MEASURES[k] || !view.a) return null; const km = rig.dist * RADIUS_KM; census(); const town = townHere(ctx, 2 + Math.min(km, 90) * .25), uid = town ? town.uid : -1;
      let sum = 0; if (uid < 0) { if (k === 'power') for (const v of kw.values()) sum += v; else ctx.roads?.each(p => { sum += p.go + p.back; }); return { uid: -1, value: sum }; }
      if (k === 'power') return { uid, value: kw.get(uid) || 0 }; const R = ctx.roads, d = town.dir, room = 400 * M;
      for (const [key, w] of tons) { const l = R?.pieces.get(key)?.line; if (!l || w <= sum) continue; const m = l.mid, r = Math.hypot(...m), off = (a, b, c) => Math.hypot(a / r - d.x, b / r - d.y, c / r - d.z); if (off(m[0], m[1], m[2]) > l.r + room) continue; for (let i = 0; i < l.n; i++) if (off(l.p[i * 3], l.p[i * 3 + 1], l.p[i * 3 + 2]) < room) { sum = w; break; } }
      return { uid, value: sum, road: true };
    }
  };
  let masked = false, off = null, gone = false, at = -1e9; import('../probe.js').then(({ Probe }) => { if (!gone) off = (ctx.probe ||= new Probe()).register('measures', { kinds: [], items() {}, mask(kind) { masked = kind !== null; group.visible = !masked; } }); });
  return {
    update(v, dt) {
      const o = Array.isArray(opts.overlay) ? opts.overlay : [opts.overlay], dist = rig.dist * RADIUS_KM, there = smooth(1.1, 2.6, dist), now = performance.now(); group.visible = !masked && !!view.a;
      for (const k in show) show[k] = clamp(show[k] + (o.includes(k) ? 1 : -1) * (still ? 1 : dt * 4), 0, 1); power.uShow.value = show.power; goods.uShow.value = Math.sqrt(show.goods * there);          // how wide a line is of its full width
      edge.visible = core.visible = show.goods * there > .004 && !!ctx.roads; const dots = show.power > .004; if (!dots && disc.visible) { for (const q of ctx.flows?.towns || []) q.disc = 0; words.replaceChildren(); for (const y of yards.values()) for (const m of y.list) m.word = null; } disc.visible = dots; if (!view.a || !(show.power + show.goods)) return;
      if (now - at > 900) { at = now; greatest(); }
      common.uEye.value.copy(E); common.uHalf.value.set(view.w / 2, view.h / 2); if (disc.visible) dot(dt); else scale = 1;
      if (edge.visible) {
        const R = ctx.roads, moved = Math.hypot(E.x - ref[0], E.y - ref[1], E.z - ref[2]), L = laid, fresh = L.version !== R.version || L.t !== view.t || L.mix !== view.mix || L.top !== top.goods; if (!R.pieces.size) return;
        let growing = false; for (const q of R.pieces.values()) if (q.alive > 0 && q.alive < 1) { growing = true; break; }
        if ((fresh || growing) && (still || now - L.at > 70) || moved > rig.dist * .05 || Math.abs(Math.log(rig.dist / (L.dist || 1e-9))) > .05) { L.version = R.version; L.t = view.t; L.mix = view.mix; L.top = top.goods; L.dist = rig.dist; L.at = now; lay(); }
        common.uRef.value.set(ref[0] - E.x, ref[1] - E.y, ref[2] - E.z);
      }
    },
    dispose() { gone = true; words.remove(); off?.(); scene.remove(group); for (const m of [edge, core, disc]) { m.geometry.dispose(); m.material.dispose(); } if (ctx.measure === api) ctx.measure = null; }
  };
}
