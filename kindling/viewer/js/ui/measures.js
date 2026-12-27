// The measures laid over the map as marks: how much machine power every town has, as a disc, and how much is carried on every road and sea way, as
// a line. More is wider and in the next colour of the legend. The legend is made here too, of the same numbers, so it cannot say anything else.
//
// What counts as much depends on the planet: the scale ends at a round number just above the most there ever was in what has been read of the
// recording, and goes down from there in five steps, each a third of the one before. The marks are ink on a map: pixels wide, on the true place.
// A disc takes the place of the town's own spot. Come down among the houses and they fade; the number for the place looked at stays in the legend.
//
// ctx.measure   {choose(overlay | null), legend(overlay) -> {title, marks: [{label, css, px}]}, items(overlay) -> [{id, value, px}], here(overlay) -> {name, value} | null, heatAt(degrees) -> [r, g, b]}
import * as THREE from 'three';
import { M, RADIUS_KM, groundRadius } from '../grid.js';
import { heatAt } from '../shaders/heat.js';

const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const hex = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16) / 255), STEPS = 5;
export const MEASURES = {
  power: { title: 'Machine power', ink: ['#8a5a44', '#bd6b30', '#e09a35', '#f3c754', '#fff0b8'], px: [6.6, 17.5], units: [[1000, 'MW', .1], [1, 'kW', 0]] },          // radius of the disc
  goods: { title: 'Goods on the way', ink: ['#f4dba2', '#ecab58', '#d9713a', '#a93732', '#5c1430'], px: [2.2, 11], units: [[1, 't a week', .1], [.001, 'kg a week', 0]] }          // width of the line
};
/** The top of the scale for the most there is: 1, 3, 10, 30 ... */
export const topOf = most => { if (!(most > 0)) return 1; const e = Math.floor(Math.log10(most) + 1e-9), m = most / 10 ** e; return m <= 1.0001 ? 10 ** e : m <= 3 ? 3 * 10 ** e : 10 ** (e + 1); };
/** The five values the legend shows, small to great. */
export const stopsOf = top => { const e = Math.floor(Math.log10(top) + 1e-9), three = top / 10 ** e > 2; return Array.from({ length: STEPS }, (_, i) => { const k = STEPS - 1 - i, half = three ? k : k + 1; return three ? (k % 2 ? 10 ** (e - (k - 1) / 2) : 3 * 10 ** (e - k / 2)) : (k % 2 ? 3 * 10 ** (e - half / 2) : 10 ** (e - k / 2)); }); };
/** Where a value stands on the scale, 0 at the least mark, 1 at the top; its colour is that of the nearest step. */
export const placeOn = (v, top) => clamp(1 + Math.log10(Math.max(v, 1e-12) / top) / ((STEPS - 1) / 2), 0, 1);
export const classOf = (v, top) => Math.round(placeOn(v, top) * (STEPS - 1));
const wide = (m, v, top) => m.px[0] + (m.px[1] - m.px[0]) * placeOn(v, top);
/** A number for people: 3 kW, 300 W, 30 kg a week. all: the numbers that share one unit. */
export function said(kind, v, all = [v]) { const U = MEASURES[kind].units, u = U.find(([k, , least]) => Math.min(...all) >= k * least * .9995), n = v / u[0]; return [n >= 100 ? Math.round(n).toLocaleString('en') : String(+n.toPrecision(2)), u[1]]; }

const NEAR = .02 * M, INK = 'vec3(.145,.095,.11)', VIEW = `uniform vec2 uHalf; vec4 clip(vec3 rel) { return projectionMatrix * vec4(mat3(viewMatrix) * rel, 1.); }`;
/** A stretch of a line: a capsule, so that corners close by themselves. Drawn twice, first all the dark edges, then all the colour. */
const LINE_VERT = `in vec4 aA, aB; in vec2 aC; uniform vec3 uRef, uEye; uniform float uEdge; ${VIEW} out vec2 vP; flat out vec3 vL; flat out vec4 vC; uniform vec3 uInk[5];
void main() {
  vec3 a = aA.xyz + uRef, b = aB.xyz + uRef; vec4 p = clip(a), q = clip(b); float face = min(dot(normalize(uEye + a), -normalize(a)), dot(normalize(uEye + b), -normalize(b)));
  gl_Position = vec4(2., 2., 2., 1.); const float N = ${NEAR.toExponential(6)}; if (p.w < N && q.w < N || face <= .015) return;
  if (p.w < N) p = mix(p, q, (N - p.w) / (q.w - p.w)); if (q.w < N) q = mix(q, p, (N - q.w) / (p.w - q.w));                       // the part behind the eye
  vec2 s = p.xy / p.w * uHalf, e = q.xy / q.w * uHalf, d = e - s; float l = length(d); vec2 t = l > 1e-4 ? d / l : vec2(1., 0.), n = vec2(-t.y, t.x); float h = aA.w * .5 + uEdge, w = h + 1.;
  vec2 at = (position.x < .5 ? s - t * w : e + t * w) + n * position.y * w; vP = vec2(position.x < .5 ? -w : l + w, position.y * w); vL = vec3(l, h, 0.); vC = vec4(uEdge > 0. ? ${INK} : uInk[int(aC.x + .5)], aC.y * smoothstep(.015, .09, face)); gl_Position = vec4(at / uHalf, 0., 1.);
}`;
const LINE_FRAG = `precision highp float; in vec2 vP; flat in vec3 vL; flat in vec4 vC; uniform float uShow;
void main() { float r = length(vP - vec2(clamp(vP.x, 0., vL.x), 0.)), a = clamp(vL.y + .5 - r, 0., 1.) * vC.a * uShow; if (a < .004) discard; gl_FragColor = vec4(vC.rgb, a); }`;
const DISC_VERT = `in vec4 aA; in vec2 aC; uniform vec3 uEye; ${VIEW} out vec2 vP; flat out float vR; flat out vec4 vC; uniform vec3 uInk[5];
void main() { vec4 p = clip(aA.xyz); float face = dot(normalize(uEye + aA.xyz), -normalize(aA.xyz)); gl_Position = vec4(2., 2., 2., 1.); if (p.w < ${NEAR.toExponential(6)} || face <= .015) return; vR = aA.w; vP = position.xy * (vR + 2.); vC = vec4(uInk[int(aC.x + .5)], aC.y * smoothstep(.015, .09, face)); gl_Position = vec4(p.xy / p.w + vP / uHalf, 0., 1.); }`;
const DISC_FRAG = `precision highp float; in vec2 vP; flat in float vR; flat in vec4 vC; uniform float uShow;
void main() { float r = length(vP), a = clamp(vR + 1.8 - r, 0., 1.) * vC.a * uShow; if (a < .004) discard; gl_FragColor = vec4(mix(vC.rgb, ${INK}, clamp(r - vR + .5, 0., 1.)), a); }`;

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
  const lines = pool([edge, core], [['aA', 4, 0], ['aB', 4, 4], ['aC', 2, 8]], 10), discs = pool([disc], [['aA', 4, 0], ['aC', 2, 4]], 6);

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
      const ix = l.points(Math.max(0, off - l.r) * pixel), p = l.p, W = wide(m, w, top.goods), k = classOf(w, top.goods), alive = Math.min(1, q.alive); lines.room(ix.length); let last = -1; const a = lines.a;
      for (let j = 0; j < ix.length; j++) {
        const i = ix[j]; if (l.worth[i] < Math.hypot(p[i * 3] - E.x, p[i * 3 + 1] - E.y, p[i * 3 + 2] - E.z) * pixel) continue;
        if (last >= 0) { const o = lines.n++ * 10; for (let d = 0; d < 3; d++) { a[o + d] = p[last * 3 + d] - ref[d]; a[o + 4 + d] = p[i * 3 + d] - ref[d]; } a[o + 3] = W; a[o + 7] = 0; a[o + 8] = k; a[o + 9] = alive; } last = i;
      }
    }
    lines.done();
  }
  function dot() {
    census(); discs.n = 0; const T = ctx.flows?.towns || []; order.length = 0; for (const q of T) { const v = kw.get(q.uid) || 0; q.disc = 0; if (v >= least('power')) order.push([v, q]); } order.sort((a, b) => b[0] - a[0]);          // the small ones lie on the great ones
    discs.room(order.length); for (const [v, q] of order) { const r = groundRadius(q.up), o = discs.n++ * 6, a = discs.a, W = wide(MEASURES.power, v, top.power); a[o] = q.dir.x * r - E.x; a[o + 1] = q.dir.y * r - E.y; a[o + 2] = q.dir.z * r - E.z; a[o + 3] = W; a[o + 4] = classOf(v, top.power); a[o + 5] = .95; q.disc = W * power.uShow.value; } discs.done();
  }

  // ---- for the legend and the exam ----------------------------------------------------------------------------------------------------
  const place = E.clone();
  const api = ctx.measure = {
    heatAt: t => heatAt(t).map(v => v * 255), choose(o) { opts.overlay = o; ctx.bus.emit('measure', o); }, get tops() { return top; },
    legend(k) { const m = MEASURES[k]; if (!m) return null; greatest(); const s = stopsOf(top[k]); return { title: m.title, unit: said(k, s[0], s)[1], marks: s.map((v, i) => ({ value: v, label: said(k, v, s)[0], css: m.ink[i], px: wide(m, v, top[k]) })) }; },
    items(k) { return k === 'power' ? [...kw].filter(([, v]) => v >= least(k)).map(([id, value]) => ({ id, value, px: wide(MEASURES[k], value, top[k]) })) : k === 'goods' ? [...tons].filter(([, v]) => v >= least(k)).map(([id, value]) => ({ id, value, px: wide(MEASURES[k], value, top[k]) })) : []; },
    /** The town looked at, or the whole planet from far off: its power, or what goes through its gates. */
    here(k) {
      if (!MEASURES[k] || !view.a) return null; const km = rig.dist * RADIUS_KM; census(); let near = Math.cos((2 + Math.min(km, 90) * .25) / RADIUS_KM), uid = -1; for (const q of ctx.flows?.towns || []) { const d = q.dir.dot(rig.focus); if (d > near) { near = d; uid = q.uid; } }
      let sum = 0; if (uid < 0) { if (k === 'power') for (const v of kw.values()) sum += v; else ctx.roads?.each(p => { sum += p.go + p.back; }); return { uid: -1, value: sum }; }
      if (k === 'power') sum = kw.get(uid) || 0; else ctx.roads?.each(p => { if (p.a === uid || p.b === uid) sum += p.go + p.back; }); return { uid, value: sum };
    }
  };
  let masked = false, off = null, gone = false, at = -1e9; import('../probe.js').then(({ Probe }) => { if (!gone) off = (ctx.probe ||= new Probe()).register('measures', { kinds: [], items() {}, mask(kind) { masked = kind !== null; group.visible = !masked; } }); });
  return {
    update(v, dt) {
      const o = Array.isArray(opts.overlay) ? opts.overlay : [opts.overlay], dist = rig.dist * RADIUS_KM, there = smooth(1.1, 2.6, dist), now = performance.now(); group.visible = !masked && !!view.a;
      for (const k in show) show[k] = clamp(show[k] + (o.includes(k) ? 1 : -1) * (still ? 1 : dt * 4), 0, 1); power.uShow.value = show.power * there; goods.uShow.value = show.goods * there;
      edge.visible = core.visible = show.goods * there > .004 && !!ctx.roads; const dots = show.power * there > .004; if (!dots && disc.visible) for (const q of ctx.flows?.towns || []) q.disc = 0; disc.visible = dots; if (!view.a || !(show.power + show.goods)) return;
      if (now - at > 900) { at = now; greatest(); }
      common.uEye.value.copy(E); common.uHalf.value.set(view.w / 2, view.h / 2); if (disc.visible) dot();
      if (edge.visible) {
        const R = ctx.roads, moved = Math.hypot(E.x - ref[0], E.y - ref[1], E.z - ref[2]), L = laid, fresh = L.version !== R.version || L.t !== view.t || L.mix !== view.mix || L.top !== top.goods; if (!R.pieces.size) return;
        let growing = false; for (const q of R.pieces.values()) if (q.alive > 0 && q.alive < 1) { growing = true; break; }
        if ((fresh || growing) && (still || now - L.at > 70) || moved > rig.dist * .05 || Math.abs(Math.log(rig.dist / (L.dist || 1e-9))) > .05) { L.version = R.version; L.t = view.t; L.mix = view.mix; L.top = top.goods; L.dist = rig.dist; L.at = now; lay(); }
        common.uRef.value.set(ref[0] - E.x, ref[1] - E.y, ref[2] - E.z);
      }
    },
    dispose() { gone = true; off?.(); scene.remove(group); for (const m of [edge, core, disc]) { m.geometry.dispose(); m.material.dispose(); } if (ctx.measure === api) ctx.measure = null; }
  };
}
