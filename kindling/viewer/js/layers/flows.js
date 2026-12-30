// What moves between the towns, and what is written on the map: the roads, the loads on them, lines of trade, bands of settlers and
// raiders, the lines from followers to their leaders, town marks, and the marks that quakes, fires, floods, inventions and
// the rest leave where and when they happen.
//
// Everything has one place and one size (docs/CONTRACTS.md, "The laws of the picture"). Which roads there are is worked out in ways.js,
// their lines and the seats of towns come from the land. A road is drawn in its true width, but never thinner than a pixel and a
// half; from far off only the points that one could tell apart are drawn, on the very same line. Where two roads run side by side before
// they part, the ground between them is trodden too, so that they are one road that forks. A cart walks at 1.4 metres a second, on the
// water it is a boat; where it stands depends on the hour alone, never on what one looked at before. Trade is a fine line of ink on the roads
// it takes, with pale stitches running along it for the loads; both fade as the road itself comes to be seen.
//
// What counts as much is the same on every planet and in every year (LOAD in ways.js): some kilograms a week make a road, and a cart stands for a small load.
//
// ctx.opts.authority   falsy | true | uid of a person or of a tree's root: arcs from towns to their leader's town
// ctx.opts.trade === false hides the threads of trade and what travels, never the roads;  ctx.opts.marks === false hides event marks and town marks
// ctx.roads            the roads there are: see ways.js, "for everybody"
// ctx.flows            {stats, authority(uid|true|null), routeOf(uidA, uidB) -> way | null, towns: [{uid, dir, pop, x, y, px, r, face, show, seen}]}
import * as THREE from 'three';
import { M, RADIUS_KM, RELIEF, groundRadius } from '../grid.js';
import { shared } from '../shaders/globe-common.js';
import { LandSource, wayAt, newWater } from '../land/index.js';
import { shape } from '../props.js';
import { Ways, Line, SEA } from '../ways.js';
import * as G from '../shaders/flows.js';
import { soften } from '../shaders/fade.js';

/** Math.hypot, but quick and without leaving anything behind for the garbage collector. */
const span3 = (x, y, z = 0) => Math.sqrt(x * x + y * y + z * z);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const hash = (a, b = 0, c = 0) => {
  let h = Math.imul(a | 0, 0x27d4eb2d) ^ Math.imul((b | 0) + 0x165667b1, 0x9e3779b1) ^ Math.imul((c | 0) + 0x3c6ef372, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d); h = Math.imul(h ^ (h >>> 12), 0x297a2d39); h ^= h >>> 15; return (h >>> 0) / 4294967296;
};
const TIER = [{ carts: 80 }, { carts: 100 }, { carts: 140 }, { carts: 200 }];
const STEP = 12, SLOT = 130, GAP = 34, WALK = 1.4;          // numbers for a point of a line; metres from one possible cart to the next; css pixels at least between places for stitches from afar; m/s
const TOWN = 300;                                          // metres across: a town of some size. Its mark goes when that is seen

// Event kind (core/names.py EVENTS) -> mark. s: style in MARK_FRAG, c: colour or 'folk', km: true size, or 0 for a town-sized
// mark, px: least radius on screen, f: how many recorded frames it lasts, up: plume style, from: afar even when unimportant
const GOLD = [.90, .66, .24], INK = [.20, .13, .17], MARKS = {
  1: { s: 0, c: 'folk', px: 26, f: 5 }, 2: { s: 0, c: 'folk', px: 15, f: 3 }, 3: { s: 6, c: [.42, .37, .36], px: 16, f: 5 }, 4: { s: 0, c: GOLD, px: 20, f: 3 }, 5: { s: 0, c: [1, .80, .34], px: 32, f: 5 },
  6: { s: 0, c: [.72, .52, .28], px: 9, f: 2 }, 7: { s: 2, c: INK, px: 16, f: 3, up: 1 }, 8: { s: 6, c: [.50, .40, .32], px: 9, f: 2 }, 9: { s: 6, c: [.32, .28, .42], px: 18, f: 5 }, 10: { s: 6, c: [.55, .42, .18], px: 20, f: 6 },
  11: { s: 5, c: INK, px: 15, f: 4 }, 12: { s: 6, c: [.36, .46, .20], px: 20, f: 6 }, 13: { s: 1, c: INK, px: 30, f: 3 }, 14: { s: 2, c: INK, km: 15, px: 26, f: 10, up: 0 }, 15: { s: 3, c: INK, px: 15, f: 4 }, 16: { s: 4, c: INK, px: 15, f: 7 },
  17: { s: 5, c: INK, px: 15, f: 6 }, 18: { s: 2, c: INK, km: 8, px: 18, f: 4, up: 1 }, 19: { s: 0, c: 'folk', px: 18, f: 3 }, 20: { s: 6, c: [.30, .20, .36], px: 16, f: 4 }, 21: { s: 9, c: 'folk', px: 30, f: 6 }, 22: { s: 10, c: 'folk', px: 26, f: 5 },
  23: { s: 8, c: INK, px: 26, f: 4 }, 24: { s: 8, c: INK, px: 34, f: 6 }, 25: { s: 6, c: [.40, .34, .30], px: 15, f: 4 }, 26: { s: 10, c: GOLD, px: 14, f: 3 }, 27: { s: 0, c: [.36, .66, .62], px: 20, f: 4 }, 28: { s: 0, c: 'folk', px: 11, f: 2 },
  29: { s: 0, c: [1, .95, .82], px: 30, f: 4, up: 3 }, 30: { s: 7, c: INK, km: 26, px: 34, f: 9, up: 2 }, 31: { s: 6, c: [.17, .10, .12], px: 24, f: 9 }
};
const MARCH = { 2: 0, 23: 1, 24: 2 }, MAXM = 48, MAXP = 40, MAXA = 400;

/** A boat with boards to stand on: seen from above there was the sea in it. */
function floored(g) {
  const p = g.attributes.position, n = g.attributes.normal, q = g.attributes.aPart, N = p.count, out = new THREE.BufferGeometry(), K = [[-2.2, 0], [-1.25, -.42], [1.05, -.42], [2.4, 0], [1.05, .42], [-1.25, .42]]; let like = 0; for (let i = 0; i < N; i++) if (Math.abs(p.getY(i) - .1) < .01) { like = i; break; }
  for (const [name, a] of [['position', p], ['normal', n], ['aPart', q]]) { const k = a.itemSize, v = new Float32Array((N + 6) * k); for (let i = 0; i < N; i++) for (let d = 0; d < k; d++) v[i * k + d] = a.getComponent(i, d); K.forEach(([x, z], j) => { for (let d = 0; d < k; d++) v[(N + j) * k + d] = name === 'position' ? [x, .3, z][d] : name === 'normal' ? [0, 1, 0][d] : a.getComponent(like, d); }); out.setAttribute(name, new THREE.BufferAttribute(v, k)); }
  const ix = g.index ? [...g.index.array] : Array.from({ length: N }, (_, i) => i); for (let j = 1; j < 5; j++) ix.push(N, N + j + 1, N + j); out.setIndex(ix); return out;
}

export function create(ctx) {
  const { scene, data, grid, view, rig, bus, clock } = ctx, sh = shared(ctx), S = data.S, E = rig.eye, shot = !!ctx.app.opts.shot;
  const source = ctx.land ||= new LandSource(grid), ways = new Ways(data, source, { now: shot }); let T = TIER[ctx.opts.quality];
  const warm = data.manifest.fields.find(x => x.name === 'temp') || { lo: 0, hi: 1 }, temps = new THREE.Vector2(warm.lo, warm.hi);
  const group = new THREE.Group(); group.name = 'flows'; scene.add(group);
  const U = {
    ...ctx.tex.uniforms, ...sh.uniforms, uRight: { value: rig.right }, uUp: { value: rig.up }, uBack: { value: rig.back }, uEye: { value: new THREE.Vector3() }, uRef: { value: new THREE.Vector3() }, uPx: { value: .001 }, uPxM: { value: 1 }, uTime: { value: 0 }, uEyeH: { value: 900 },
    uNear: { value: .1 }, uFarther: { value: .002 }, uTrade: { value: 1 }, uDark: { value: 0 }, uFlat: { value: 0 }, uOpen: { value: 0 }, uTemp: { value: temps }, uStitch: { value: new THREE.Vector3(1000, 0, 0) }
  };
  const stats = { pairs: 0, ways: 0, queue: 0, roads: 0, points: 0, carts: 0, marks: 0, arcs: 0, linesMs: 0 };
  const over = { transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor }, ink = { ...over, depthTest: false };
  const KIND = new Map();                                 // mesh -> what the probe calls it
  const mesh = (g, vert, frag, order, kind, extra = over) => { const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: U, vertexShader: vert, fragmentShader: frag, ...extra })); if (frag === G.ROLL_FRAG) soften(ctx.renderer, m.material); m.frustumCulled = false; m.renderOrder = order; m.visible = false; g.instanceCount = 0; group.add(m); KIND.set(m, kind); return m; };
  /** An instanced mesh with vec4 attributes from one interleaved array. */
  function instanced(base, names, max, vert, frag, order, kind, extra) {
    const g = new THREE.InstancedBufferGeometry(); for (const n of ['position', 'normal', 'aPart']) if (base.attributes[n]) g.setAttribute(n, base.attributes[n]); if (base.index) g.setIndex(base.index);
    const st = names.length * 4, a = new Float32Array(max * st), buf = new THREE.InstancedInterleavedBuffer(a, st).setUsage(THREE.DynamicDrawUsage); names.forEach((n, i) => g.setAttribute(n, new THREE.InterleavedBufferAttribute(buf, 4, i * 4)));
    const m = mesh(g, vert, frag, order, kind, extra), o = { mesh: m, a, st, max, n: 0, show(n) { o.n = n; g.instanceCount = n; m.visible = n > 0; if (n) { buf.clearUpdateRanges(); buf.addUpdateRange(0, n * st); buf.needsUpdate = true; } } }; return o;
  }
  /** Lines in one buffer of points; every stretch between two points is an instance that looks at four of them. */
  function lines(vert, frag, order, kind, extra) {
    const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([0, -1, 0, 0, 1, 0, 1, 1, 0, 1, -1, 0], 3)); g.setIndex([0, 3, 2, 0, 2, 1]); const m = mesh(g, vert, frag, order, kind, extra);
    const o = { mesh: m, a: null, n: 0, buf: null, room(k) {
      if (o.a && (o.n + k) * STEP <= o.a.length) return; const old = o.a; o.a = new Float32Array(Math.ceil(Math.max(512, (o.n + k) * 1.6)) * STEP); if (old) o.a.set(old.subarray(0, o.n * STEP)); if (o.buf) g.dispose();
      o.buf = new THREE.InstancedInterleavedBuffer(o.a, STEP).setUsage(THREE.DynamicDrawUsage); ['aA', 'aB', 'aC', 'aD'].forEach((n, i) => g.setAttribute(n, new THREE.InterleavedBufferAttribute(o.buf, 4, i * STEP))); [['aQ', 4 + STEP], ['aR', 4 + 2 * STEP], ['aS', 8 + STEP], ['aT', 8 + 2 * STEP]].forEach(([n, at]) => g.setAttribute(n, new THREE.InterleavedBufferAttribute(o.buf, 4, at))); g._maxInstanceCount = undefined;
    }, stop(p) { o.room(1); const j = o.n * STEP; o.a.fill(0, j, j + STEP); o.a[j + 3] = -1; if (p) { for (let d = 0; d < 3; d++) o.a[j + d] = p[d] - ref[d]; o.a[j + 3] = -.5; } o.n++; }, done() { const k = o.n - 3; m.visible = k > 0; g.instanceCount = Math.max(0, k); if (k > 0) { o.buf.clearUpdateRanges(); o.buf.addUpdateRange(0, o.n * STEP); o.buf.needsUpdate = true; } } }; o.room(1); return o;
  }
  const strip = n => { const g = new THREE.BufferGeometry(), p = [], ix = []; for (let i = 0; i <= n; i++) p.push(i / n, -1, 0, i / n, 1, 0); for (let i = 0; i < n; i++) { const a = i * 2; ix.push(a, a + 1, a + 3, a, a + 3, a + 2); } g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.setIndex(ix); return g; };
  const plane = new THREE.PlaneGeometry(1, 1);
  const roads = lines(G.ROAD_VERT, G.ROAD_FRAG, 1.5, 'road'), trade = lines(G.TRADE_VERT, G.TRADE_FRAG, 6.2, 'trade'), marches = lines(G.MARCH_VERT, G.MARCH_FRAG, 8, 'march');
  const roll = afloat => ({ side: THREE.DoubleSide, uniforms: { ...U, uAfloat: { value: afloat } } });
  const carts = instanced(shape('cart'), ['aAt', 'aGo', 'aUp', 'aC'], TIER[3].carts, G.ROLL_VERT, G.ROLL_FRAG, 3, 'cart', roll(0)), boats = instanced(floored(shape('boat')), ['aAt', 'aGo', 'aUp', 'aC'], 60, G.ROLL_VERT, G.ROLL_FRAG, 3, 'boat', roll(1));
  const shades = mesh(plane.clone(), G.SHADE_VERT, G.SHADE_FRAG, 2.9, 'shade'); { const g = new THREE.InstancedBufferGeometry(), from = carts.mesh.geometry; g.setAttribute('position', plane.attributes.position); g.setIndex(plane.index); for (const n of ['aAt', 'aGo', 'aUp']) g.setAttribute(n, from.attributes[n]); g.instanceCount = 0; shades.geometry = g; }
  const arcs = instanced(strip(28), ['aA', 'aB', 'aP'], MAXA, G.ARC_VERT, G.ARC_FRAG, 9, 'arc');
  const disc = new THREE.PlaneGeometry(1, 1, 20, 20), marks = instanced(disc, ['aAt', 'aUp', 'aM', 'aC'], MAXM, G.MARK_VERT, G.MARK_FRAG, 7, 'event', ink);
  const spots = instanced(plane, ['aAt', 'aUp', 'aC', 'aL'], 512, G.TOWN_VERT, G.TOWN_FRAG, 7.5, 'townmark', ink);
  const plumes = instanced(new THREE.PlaneGeometry(1, 1).translate(0, .42, 0), ['aAt', 'aUp', 'aM', 'aC'], MAXP, G.PLUME_VERT, G.PLUME_FRAG, 10, 'event');

  // ---- where things are ------------------------------------------------------------------------------------------------------------
  const rgb = [0, 0, 0], at = { dir: new Float64Array(3), ahead: new Float64Array(3), up: 0, kind: 0 }, wat = newWater(), v = new THREE.Vector3();
  const seatOf = uid => { const n = ways.seat.get(uid), L = source.now; return n === undefined || !L ? null : L.seat(n); };
  const places = new Map(); let placesOf = null;
  /** The seat of a town; else, for a place in the wilds, the middle of its cell. {x, y, z, up}. null: a town we have not been told of yet (on a planet that lives, its frame comes before the list of
   *  towns). It is not drawn until we are: it stood in the middle of its cell for a second, without a name, and then jumped up to 8 km. */
  function placeOf(uid, cell) {
    if (uid >= 0 && !ways.seat.has(uid)) return null; const key = uid >= 0 ? 'u' + uid : 'c' + cell; let p = places.get(key); if (p) return p; const L = source.now, s = uid >= 0 ? seatOf(uid) : null; if (!s && !(cell >= 0)) return null;
    const X = grid.xyz, x = s ? s.dir[0] : X[cell * 3], y = s ? s.dir[1] : X[cell * 3 + 1], z = s ? s.dir[2] : X[cell * 3 + 2]; p = { x, y, z, up: Math.max(0, s ? s.up : L ? L.height(x, y, z) : view.land.height[cell]) }; if (L) places.set(key, p); return p;
  }
  const hues = new Map(); let huesOf = null;
  const hueOf = uid => { if (huesOf !== view.a) { huesOf = view.a; hues.clear(); for (const f of [view.b, view.a]) { const t = f.sites; for (let r = 0; r < t.n; r++) hues.set(t.at(r, 0), t.at(r, S.folk)); } } return hues.get(uid) ?? data.sites[uid]?.folk ?? 0; };

  // ---- roads and trade: the points that can be told apart from here, relative to where the eye was when they were laid ------------------------
  const ref = new Float64Array(3); let laidDist = 0, laidFor = '', laidT = NaN, laidMix = NaN, growing = false; let spare = 0;
  /** How much higher or lower the edges of a road lie than its middle, 2.6 m off. Worked out as one comes near, a little in every picture. */
  function lean(l, i, o, a) {
    if (!l.left) { l.left = new Float32Array(l.n).fill(NaN); l.right = new Float32Array(l.n); l.due = new Uint8Array(l.n).fill(1); }
    if (l.due[i] && spare <= 0) { growing = true; if (l.left[i] !== l.left[i]) return; } else if (l.due[i]) {
      l.due[i] = 0; spare--; const L = source.now, D = l.dir, j = i ? i - 1 : 0, k = i + 1 < l.n ? i + 1 : i, x = D[i * 3], y = D[i * 3 + 1], z = D[i * 3 + 2], tx = D[k * 3] - D[j * 3], ty = D[k * 3 + 1] - D[j * 3 + 1], tz = D[k * 3 + 2] - D[j * 3 + 2];
      let sx = y * tz - z * ty, sy = z * tx - x * tz, sz = x * ty - y * tx; const n = 2.6 * M / (span3(sx, sy, sz) || 1); sx *= n; sy *= n; sz *= n; const up = l.up[i], h = L.height(x, y, z);
      if (l.kind[i] || up > h + .3) l.left[i] = l.right[i] = 0; else { l.left[i] = clamp(L.height(x - sx, y - sy, z - sz) - up, -1.2, 1.2) * 2; l.right[i] = clamp(L.height(x + sx, y + sy, z + sz) - up, -1.2, 1.2) * 2; }
    }
    a[o + 8] = l.left[i]; a[o + 9] = l.right[i];
  }
  /** Where another road runs along beside this one, how far this one reaches towards it: to the middle between them while they are no more than
   *  some ten metres apart, and then it draws back within a few metres, so that they fork. Not worked out for what is far off. */
  const FORK = 11.5, PART = 8.5; let siblings = [], sidesLeft = 0;
  function beside(q) {
    const l = q.line; if (l.sideOf === ways.version && l.sideUse === round5) return l.side; if (sidesLeft <= 0 && !shot) { growing = true; return l.side; } l.sideOf = ways.version; l.sideUse = round5; let S = null; const p = l.p, h0 = ways.half(q.use), s0 = q.alive * q.show, D = l.dir;
    for (const o of siblings) {
      if (o === q) continue; const k = o.line, room = l.r + k.r + 20 * M, mx = l.mid[0] - k.mid[0], my = l.mid[1] - k.mid[1], mz = l.mid[2] - k.mid[2]; if (mx * mx + my * my + mz * mz > room * room) continue; const h1 = ways.half(o.use), s1 = o.alive * o.show, like = Math.min(1, s1 / s0); if (s1 < .02) continue; const c = k.p; let on = -1;                                  // far from the other road one may leave out points: up to `on` metres along there is nothing
      for (let i = 0; i < l.n; i++) {
        if (l.kind[i] || l.s[i] < on) continue; const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2]; if ((x - k.mid[0]) ** 2 + (y - k.mid[1]) ** 2 + (z - k.mid[2]) ** 2 > (k.r + 20 * M) ** 2) continue;
        const a = i ? i - 1 : 0, b = i + 1 < l.n ? i + 1 : i; let tx = p[b * 3] - p[a * 3], ty = p[b * 3 + 1] - p[a * 3 + 1], tz = p[b * 3 + 2] - p[a * 3 + 2]; const tl = 1 / (span3(tx, ty, tz) || 1); tx *= tl; ty *= tl; tz *= tl; let best = FORK, side = 0, off = 1e9; sidesLeft -= k.n;
        for (let j = 1; j < k.n; j++) {
          if (k.kind[j] || k.kind[j - 1]) continue; const ax = c[j * 3 - 3] - x, ay = c[j * 3 - 2] - y, az = c[j * 3 - 1] - z, e2 = ax * ax + ay * ay + az * az; if (e2 < off) off = e2; if (e2 > 6e-8) continue; const ex = c[j * 3] - x - ax, ey = c[j * 3 + 1] - y - ay, ez = c[j * 3 + 2] - z - az, ee = ex * ex + ey * ey + ez * ez || 1e-30, u = -(ax * ex + ay * ey + az * ez) / ee; if (u < -.02 || u > 1.02) continue;
          const vx = ax + ex * u, vy = ay + ey * u, vz = az + ez * u, d = span3(vx, vy, vz) / M; if (d >= best || Math.abs(ex * tx + ey * ty + ez * tz) < .86 * Math.sqrt(ee)) continue; best = d; side = vx * (D[i * 3 + 1] * tz - D[i * 3 + 2] * ty) + vy * (D[i * 3 + 2] * tx - D[i * 3] * tz) + vz * (D[i * 3] * ty - D[i * 3 + 1] * tx);
        }
        on = l.s[i] + Math.sqrt(off) / M - 60; if (best >= FORK || best < .7) continue; const to = (best / 2 - h0 + (h0 - h1) / 2 + .5) * (best > PART ? smooth(FORK, PART, best) : 1), e = to * (to > 0 || s0 > s1 ? like : 1);
        S ||= Uint8Array.from({ length: l.n * 2 }, () => G.EDGE.none); const w = i * 2 + (side > 0 ? 1 : 0); S[w] = G.EDGE.of(S[w] === G.EDGE.none ? e : Math.min(e, S[w] / 16 - 4));
      }
    }
    return l.side = S;
  }
  /** Put a line into a buffer, leaving out what is beyond the horizon and points nobody would miss. fill(a, o, i): what else is known at point i. */
  function put(buf, l, fill, close, keep = null) {
    const eye = Math.sqrt(E.x * E.x + E.y * E.y + E.z * E.z), m = l.mid, off = span3(m[0] - E.x, m[1] - E.y, m[2] - E.z), pixel = view.px / rig.dist / M * .33; if ((m[0] * E.x + m[1] * E.y + m[2] * E.z) / eye < 1 / eye - .012 - l.r) return 0;
    const ix = l.points(Math.max(0, off - l.r) * pixel), p = l.p, worth = l.worth; buf.room(ix.length + 2); let run = false, last = -1; const from = buf.n, near = close && off - l.r < 700 * M; let sx = 9, sy = 9, sz = 9;
    for (let k = 0; k < ix.length; k++) {
      const i = ix[k], x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2], d = span3(x - E.x, y - E.y, z - E.z); if (run && k < ix.length - 1 && Math.abs(x - sx) + Math.abs(y - sy) + Math.abs(z - sz) < .2 * M) continue; if (worth[i] < d * pixel && !(keep && (keep[i * 2] < 127 || keep[i * 2 + 1] < 127 || keep[i * 2 + 2] < 127 || keep[i * 2 + 3] < 127 || keep[i * 2 - 2] < 127 || keep[i * 2 - 1] < 127))) continue;
      if ((x * E.x + y * E.y + z * E.z) / eye < 1 / eye - .012) { if (run) { buf.stop(); run = false; } continue; }
      sx = x; sy = y; sz = z; if (!run) { buf.stop(near && !i ? l.pre : null); run = true; } buf.room(2); const a = buf.a, o = buf.n * STEP; a[o] = x - ref[0]; a[o + 1] = y - ref[1]; a[o + 2] = z - ref[2]; a[o + 3] = l.s[i]; a[o + 8] = a[o + 9] = 0; fill(a, o, i); if (close && d < 700 * M && source.now) lean(l, i, o, a); buf.n++; last = i;
    }
    if (run) buf.stop(near && last === l.n - 1 ? l.post : null); return buf.n - from;
  }
  /** Metres to where a landing stage begins, below 0 on it and on the water. */
  const quay = (l, s) => { let d = 1e3; for (const [a, b] of l.gaps || []) d = Math.min(d, Math.max(a - s, s - b)); return Math.max(d, -1e3); };
  /** Of all the places for a load along a road, how many are taken: more where more is carried. */
  const share = (p, w) => w ? (.05 + .8 * ways.use(w)) * p.busy * smooth(0, .12, w / (p.go + p.back)) : 0; let round5 = 0; const full = new Map(), FULL = .8;
  function lay(dist) {
    const t0 = performance.now(); ref[0] = E.x; ref[1] = E.y; ref[2] = E.z; laidDist = rig.dist; laidT = view.t; laidMix = view.mix; growing = false; spare = shot ? 1e9 : 60; roads.n = trade.n = 0; sidesLeft = 1e5; let nr = 0, nw = 0;
    const every = ctx.opts.trade !== false;
    siblings.length = 0; round5 = Math.round(view.t * 2); if (dist < 4) for (const q of ways.pieces.values()) { const m = q.line.mid; if (q.alive * q.show >= .02 && !q.line.ferry && span3(m[0] - E.x, m[1] - E.y, m[2] - E.z) - q.line.r < 4500 * M) siblings.push(q); }
    for (const q of ways.pieces.values()) {
      const l = q.line, half = ways.half(q.use), strength = q.alive * q.show; if (strength < .004) continue; if (q.alive < 1 && !shot) growing = true;
      const h = q.home;                                  // 0 at the start, 1 at the end, -1 nowhere: at which end there is a town. Metres along run evenly between points, so any few of them will do
      const side = siblings.length > 1 && siblings.includes(q) ? beside(q) : null;
      if (put(roads, l, (a, o, i) => { a[o + 4] = G.EDGE.pack(half, side ? side[i * 2] : G.EDGE.none, side ? side[i * 2 + 1] : G.EDGE.none); a[o + 5] = (l.kind[i] === SEA || l.ferry && l.kind[i]) && (!i || l.kind[i - 1]) && (i === l.n - 1 || l.kind[i + 1]) ? 0 : strength; a[o + 6] = q.use; a[o + 7] = l.kind[i] === 1 && !l.ferry ? 1 : 0; a[o + 10] = quay(l, l.s[i]); a[o + 11] = h < 0 ? 1e5 : h ? q.len - l.s[i] : l.s[i]; }, dist < 1.5, side)) nr++;
    }
    // many pairs may share one road: together they fill no more than `FULL` of its places, or the strokes run together into a white tape
    full.clear(); if (every && U.uStitch.value.z > .01) for (const p of ways.list) if (p.line && p.go + p.back) for (const q of p.way.pieces) full.set(q.key, (full.get(q.key) || 0) + share(p, p.go) + share(p, p.back));
    if (every && U.uStitch.value.z > .01) for (const p of ways.list) {
      const l = p.line, w = p.go + p.back; if (!l || !w) continue; let most = FULL; for (const q of p.way.pieces) most = Math.max(most, full.get(q.key)); const thin = .6 * FULL / most; const strength = p.busy * p.alive; if (strength < .01) continue; const use = ways.use(w), ha = hueOf(p.from), hb = hueOf(p.to), L = p.way.length, go = share(p, p.go) * thin, back = share(p, p.back) * thin, seed = hash(p.a, p.b);
      if (put(trade, l, (a, o, i) => { a[o + 4] = strength; a[o + 5] = use; a[o + 6] = l.s[i] / L; a[o + 7] = go; a[o + 8] = ha; a[o + 9] = hb; a[o + 10] = back; a[o + 11] = seed; }, false)) nw++;
    }
    roads.done(); trade.done(); stats.roads = nr; stats.ways = nw; stats.points = roads.n + trade.n;
    // the part of each way along which carts can be seen
    const reach = Math.max(1.2, dist * 2.4) / RADIUS_KM, r2 = reach * reach, eye = Math.sqrt(E.x * E.x + E.y * E.y + E.z * E.z);
    for (const p of ways.list) {
      p.lo = Infinity; p.hi = -Infinity; const l = p.line; if (!l) continue; const m = l.mid, f = rig.focus; if (span3(m[0] - f.x, m[1] - f.y, m[2] - f.z) - l.r > reach) continue; const ix = l.points(Math.min(30, dist * 2)); let last = 0;
      for (let k = 0; k < ix.length; k++) { const i = ix[k], q = l.p, near = (q[i * 3] - f.x) ** 2 + (q[i * 3 + 1] - f.y) ** 2 + (q[i * 3 + 2] - f.z) ** 2 < r2 && (q[i * 3] * E.x + q[i * 3 + 1] * E.y + q[i * 3 + 2] * E.z) / eye > 1 / eye - .01; if (near) { p.lo = Math.min(p.lo, last); p.hi = Math.max(p.hi, l.s[ix[Math.min(ix.length - 1, k + 1)]]); } last = l.s[i]; }
    }
    stats.linesMs = performance.now() - t0;
  }

  // ---- loads on their way ------------------------------------------------------------------------------------------------------------
  /** s metres along a way: on the road's right-hand side, on the ground or the deck. Fills `at` and v (unit vector). false: nowhere to stand. */
  function stand(p, s, back, aside) {
    wayAt(p.way, s, at); const D = at.dir, A = at.ahead; if (back) { A[0] = -A[0]; A[1] = -A[1]; A[2] = -A[2]; }
    const cx = A[1] * D[2] - A[2] * D[1], cy = A[2] * D[0] - A[0] * D[2], cz = A[0] * D[1] - A[1] * D[0], k = aside * M / (span3(cx, cy, cz) || 1); v.set(D[0] + cx * k, D[1] + cy * k, D[2] + cz * k).normalize();
  }
  function traffic(dist) {
    let nc = 0, nb = 0; const L = source.now, rolled = WALK * view.time, tan = Math.tan(rig.fov * Math.PI / 360), wide = tan * view.w / view.h;
    if (ctx.opts.trade !== false && dist < 14) for (const p of ways.list) {
      if (!p.line || !(p.lo < p.hi)) continue; const len = p.way.length, seas = ways.seas(p);
      for (let dir = 0; dir < 2; dir++) {
        const part = share(p, dir ? p.back : p.go); if (!part) continue; const run = rolled + hash(p.a, p.b, dir) * SLOT, s0 = dir ? len - p.hi : p.lo, s1 = dir ? len - p.lo : p.hi;
        for (let j = Math.ceil((s0 - run) / SLOT), end = Math.floor((s1 - run) / SLOT); j <= end; j++) {
          const there = smooth(0, .03, part - hash(p.a * 31 + dir, p.b, j)); if (!there) continue; const s = j * SLOT + run, u = dir ? len - s : s; if (u < 0 || u > len) continue; const ends = Math.min(u, len - u);
          let sea = null, shore = 1e9; for (const q of seas) { if (u > q.a && u < q.b) sea = q; shore = Math.min(shore, Math.abs(u - q.a), Math.abs(u - q.b)); }
          stand(p, u, dir, sea ? 5 : 1.3); let up = sea ? sea.up : at.up; const r = groundRadius(up), x = v.x * r - E.x, y = v.y * r - E.y, z = v.z * r - E.z, far = span3(x, y, z), px = (sea ? 5 : 3.4) * M / (far * view.px / rig.dist);          // how large it is seen
          if (px < 1.4) continue; let real = there * p.alive * p.show * smooth(1.4, 3, px) * smooth(48, 70, ends) * (sea ? smooth(6, 22, shore) : smooth(3, 14, shore)); if (real < .02) continue;
          { const deep = -(x * rig.back.x + y * rig.back.y + z * rig.back.z) + 40 * M; if (deep < 0 || Math.abs(x * rig.right.x + y * rig.right.y + z * rig.right.z) > deep * wide * 1.3 + 40 * M || Math.abs(x * rig.up.x + y * rig.up.y + z * rig.up.z) > deep * tan * 1.3 + 40 * M) continue; }       // out of the picture
          if (sea) { if (nb >= boats.max) continue; if (L && L.water(v.x, v.y, v.z, wat).kind === '') continue; }
          else { if (nc >= T.carts) continue; if (!at.kind && L) { const h = L.height(v.x, v.y, v.z); up = up > h + .3 ? up : h; } }
          const R = groundRadius(up), pool = sea ? boats : carts, X = v.x * R - E.x, Y = v.y * R - E.y, Z = v.z * R - E.z; let ok = true;            // two that share a road do not drive through each other
          for (let q = 0, n = sea ? nb : nc; q < n; q++) { const o = q * 16, a = pool.a; if (Math.abs(a[o] - X) + Math.abs(a[o + 1] - Y) + Math.abs(a[o + 2] - Z) < 9 * M && a[o + 4] * at.ahead[0] + a[o + 5] * at.ahead[1] + a[o + 6] * at.ahead[2] > 0) { ok = false; break; } } if (!ok) continue;
          let gx = at.ahead[0], gy = at.ahead[1], gz = at.ahead[2];
          if (!sea) { wayAt(p.way, clamp(u + (dir ? -2 : 2), 0, len), next); const a = next.up; wayAt(p.way, clamp(u + (dir ? 2 : -2), 0, len), next); const rise = clamp((a - next.up) / 4 * 2, -.35, .35); gx += v.x * rise; gy += v.y * rise; gz += v.z * rise; }
          const o = (sea ? nb++ : nc++) * 16, a = pool.a; sh.folkColor(hueOf(dir ? p.to : p.from), rgb); a[o] = X; a[o + 1] = Y; a[o + 2] = Z; a[o + 3] = real; a[o + 4] = gx; a[o + 5] = gy; a[o + 6] = gz; a[o + 7] = s % 1000; a[o + 8] = v.x; a[o + 9] = v.y; a[o + 10] = v.z; a[o + 11] = 0; a[o + 12] = rgb[0]; a[o + 13] = rgb[1]; a[o + 14] = rgb[2]; a[o + 15] = hash(j, p.a * 2 + dir, p.b);
        }
      }
    }
    carts.show(nc); shades.geometry.instanceCount = nc; shades.visible = nc > 0; boats.show(nb); stats.carts = nc;
  }
  const next = { dir: new Float64Array(3), ahead: new Float64Array(3), up: 0, kind: 0 };

  // ---- towns on the map -----------------------------------------------------------------------------------------------------------------
  const towns = [], known = new Map(); let round = 0, townsA = null, townsB = null, townsMix = -1, townsLand = null;
  /** Radius of a town's mark in pixels, by people. */
  const markOf = pop => clamp(1.5 + 1.05 * Math.log2(1 + pop / 14), 2.3, 6.5);
  function census() {
    if (townsA !== view.a || townsB !== view.b || townsLand !== placesOf) {
      townsA = view.a; townsB = view.b; townsLand = placesOf; townsMix = -1; towns.length = 0; round++;
      for (let k = 0; k < 2; k++) { const t = (k ? view.b : view.a).sites; for (let r = 0; r < t.n; r++) { const uid = t.at(r, 0), pop = t.at(r, S.pop); let q = known.get(uid); if (!q) known.set(uid, q = { uid, dir: new THREE.Vector3(), a: 0, b: 0, pop: 0, up: 0, x: 0, y: 0, px: 0, r: 0, face: 0, show: 0, seen: false, hue: 0, stamp: 0 }); if (q.stamp !== round) { q.stamp = round; q.a = q.b = 0; q.hue = t.at(r, S.folk); const p = placeOf(uid, t.at(r, S.cell)); if (!p) continue; q.dir.set(p.x, p.y, p.z); q.up = p.up; towns.push(q); } if (k) q.b = pop; else q.a = pop; } }
    }
    if (townsMix !== view.mix) { townsMix = view.mix; for (const q of towns) q.pop = q.a + (q.b - q.a) * view.mix; towns.sort((x, y) => x.pop - y.pop || y.uid - x.uid); }        // the great ones are drawn last
  }
  function mark(dist) {
    census(); const a = spots.a, tan = Math.tan(rig.fov * Math.PI / 360), W = view.w / 2, H = view.h / 2, small = 1 - .3 * smooth(500, 2200, dist), on = ctx.opts.marks !== false; let n = 0;
    for (const q of towns) {
      const r = groundRadius(q.up), d = q.dir, x = d.x * r - E.x, y = d.y * r - E.y, z = d.z * r - E.z, far = span3(x, y, z), deep = -(x * rig.back.x + y * rig.back.y + z * rig.back.z); q.seen = deep > 0 && d.x * E.x + d.y * E.y + d.z * E.z > 1.0003; if (!q.seen || n >= spots.max) { q.show = 0; continue; }
      q.x = (x * rig.right.x + y * rig.right.y + z * rig.right.z) / (deep * tan) * H + W + rig.shift.x; q.y = H - (x * rig.up.x + y * rig.up.y + z * rig.up.z) / (deep * tan) * H + rig.shift.y; q.px = M / (far * view.px / rig.dist);        // pixels to a metre there
      q.face = -(d.x * x + d.y * y + d.z * z) / far;                    // seen edge-on, along the ground, there is no spot and no name
      q.r = markOf(q.pop) * small; q.show = on ? smooth(.5, 6, q.pop) * smooth(62, 26, TOWN * q.px) : 0;
      // its lamps after dark: a point from afar, a pool of light as wide as the town as one comes down, and gone only when every window can be seen for itself
      const wide = Math.min(700, 40 + 8 * Math.sqrt(q.pop)) * q.px, lamp = smooth(.5, 12, q.pop) * smooth(300, 70, wide); if (q.show < .01 && lamp < .01) continue;
      const o = n++ * 16; a[o + 12] = lamp; a[o + 13] = wide; a[o + 14] = a[o + 15] = 0; a[o] = x; a[o + 1] = y; a[o + 2] = z; a[o + 3] = q.r; a[o + 4] = d.x; a[o + 5] = d.y; a[o + 6] = d.z; a[o + 7] = smooth(180, 420, q.pop); sh.folkColor(q.hue, rgb); a[o + 8] = rgb[0]; a[o + 9] = rgb[1]; a[o + 10] = rgb[2]; a[o + 11] = q.show;
    }
    spots.show(n);
  }

  // ---- events ---------------------------------------------------------------------------------------------------------------------
  let ev = [];                                    // {e, t, mark, folk, dir}
  /** The town where it happened. A raid is written down under the town that set out, but in the cell of the one that was struck. */
  function townOf(e) {
    if (data.sites[e.site_uid]?.cell === e.cell) return e.site_uid; if (inCell.n !== data.sites) { inCell.clear(); inCell.n = data.sites; for (const u in data.sites) { const c = data.sites[u].cell; if (!inCell.has(c)) inCell.set(c, []); inCell.get(c).push(+u); } }
    let best = -1; for (const u of inCell.get(e.cell) || []) { const q = data.sites[u]; if ((q.founded_step ?? 0) <= e.step && (q.ended_step == null || q.ended_step >= e.step)) best = u; } return best;
  }
  const inCell = new Map();
  function ledger() {
    ev = []; inCell.n = null; for (const e of data.events) { const k = typeof e.kind === 'number' ? e.kind : data.manifest.names.events.indexOf(e.kind), m = MARKS[k];       // a recording gives the name of the kind
      if (!m || !(e.cell >= 0)) continue; ev.push({ e, k, uid: townOf(e), t: Math.floor((e.step - data.step0) / data.stepsPerFrame + 1e-6), m, hue: null, seed: hash(e.id, 11), march: null, px: 0, py: 0, seen: 0 }); }
    ev.sort((a, b) => a.t - b.t);
  }
  const LONGEST = 12, live = [], first = new Map();
  function origin(x) {                          // where the people of a march set out: the head town of the attackers, or for settlers the nearest older town of their dye
    const e = x.e, f = data.nearest(x.t) || view.a, t = f.sites, X = grid.xyz; let best = -1, bd = 1e9, bh = 0, bu = -1;
    const d2 = c => (X[c * 3] - X[e.cell * 3]) ** 2 + (X[c * 3 + 1] - X[e.cell * 3 + 1]) ** 2 + (X[c * 3 + 2] - X[e.cell * 3 + 2]) ** 2;
    if (MARCH[x.k]) for (let r = 0; r < t.n; r++) { const c = t.at(r, S.cell); if (c === e.cell) continue; const k = t.at(r, S.root_uid) === e.a ? 1 : t.at(r, S.head_uid) === e.a ? .2 : 0; if (!k) continue; const d = d2(c) * k; if (d < bd) { bd = d; best = c; bu = t.at(r, 0); bh = t.at(r, S.folk); } }
    else { const me = t.find(x.uid), hue = me >= 0 ? t.at(me, S.folk) : null; for (let r = 0; r < t.n; r++) { const c = t.at(r, S.cell); if (c === e.cell || t.at(r, 0) === x.uid) continue; const h = t.at(r, S.folk), dh = hue === null ? 0 : Math.abs(((h - hue + 1.5) % 1) - .5); const d = d2(c) * (1 + dh * 60); if (d < bd) { bd = d; best = c; bu = t.at(r, 0); bh = h; } } }
    return best < 0 ? null : { uid: bu, hue: bh };
  }
  function events(dist) {
    let nm = 0, np = 0; live.length = 0; marches.n = 0; const t = view.t, playing = clock.playing, rate = playing ? clock.rate : 0, slow = .55 + rate * 2.4, km = dist, pxw = view.px;
    if (ctx.opts.marks !== false && ev.length) {
      const span = Math.max(LONGEST, slow * 1.2); let lo = 0, hi = ev.length; while (lo < hi) { const m = (lo + hi) >> 1; if (ev[m].t < t - span) lo = m + 1; else hi = m; }
      // where several signs would lie on each other the weightiest is drawn, the others are words alone
      first.clear(); for (let i = lo; i < ev.length && ev[i].t <= t; i++) { const x = ev[i]; if (x.m.km || t - x.t > Math.max(x.m.f, slow) * .9) continue; const k = x.uid >= 0 ? x.uid : -1 - x.e.cell, o = first.get(k); if (!o || (x.e.score ?? .5) > (o.e.score ?? .5)) first.set(k, x); }
      for (let i = lo; i < ev.length && ev[i].t < t + span; i++) {
        const x = ev[i], e = x.e, m = x.m, last = Math.max(m.f, slow), lead = Math.max(1.2, rate * 1.8), dtE = t - x.t; if (dtE > last || dtE < -lead) continue;
        const at = e.site_uid >= 0 && !data.sites[e.site_uid] ? null : placeOf(x.uid, e.cell); if (!at) continue; const ux = at.x, uy = at.y, uz = at.z; if (ux * E.x + uy * E.y + uz * E.z < 1.0004) continue;                             // beyond the horizon
        let age = clamp(dtE / last, 0, 1), s = (dtE < 0 ? 0 : 1) * (.45 + .55 * clamp((e.score ?? .5) + (e.mag ?? .5) * .5, 0, 1));
        if (!playing && dtE >= 0 && dtE < 1.2) age = Math.max(age, (view.time * .16 + x.seed) % 1 * .85);             // standing still at the moment it happens: let it play over and over
        s *= clamp(smooth(.05, .3, (e.score ?? .5) + smooth(260, 60, km) * .4), 0, 1); if (age >= 1) continue;
        const r = groundRadius(at.up), rx = ux * r - E.x, ry = uy * r - E.y, rz = uz * r - E.z, away = span3(rx, ry, rz), P1 = pxw * away / rig.dist;
        const real = m.km ? m.km * (.55 + .45 * (e.mag ?? .5)) / RADIUS_KM : 0, sky = m.s > 2 && m.s < 6, R = sky ? m.px * P1 : Math.max(real, m.px * P1 * (.7 + .6 * (e.mag ?? .5))), Rpx = R / P1;          // sky: water, drought and frost have a small sign that stands upright over the place, always as large. Drawn as wide as the land they struck, the waves of a flood were taken for three more rivers
        const calm = m.km ? smooth(.46, .24, Rpx / Math.min(view.w, view.h)) : smooth(4, 11, km);   // a sign on a map, always as small: it goes when the houses come, among which a ring would lie like a thing
        if (m.c === 'folk') { if (x.hue === null) { const q = view.a.sites.find(x.uid), q2 = q < 0 ? view.b.sites.find(x.uid) : -1; if (q >= 0) x.hue = view.a.sites.at(q, S.folk); else if (q2 >= 0) x.hue = view.b.sites.at(q2, S.folk); } sh.folkColor(x.hue ?? .12, rgb); } else { rgb[0] = m.c[0]; rgb[1] = m.c[1]; rgb[2] = m.c[2]; }
        if (s * calm > .01 && nm < MAXM && dtE >= 0) {
          const alone = m.km || first.get(x.uid >= 0 ? x.uid : -1 - e.cell) === x ? 1 : 0, o = (alone ? nm++ : nm) * 16, a = marks.a; a[o] = rx; a[o + 1] = ry; a[o + 2] = rz; a[o + 3] = Math.min(R, .6); a[o + 4] = ux; a[o + 5] = uy; a[o + 6] = uz; a[o + 7] = 0; a[o + 8] = m.s; a[o + 9] = age; a[o + 10] = s * calm; a[o + 11] = x.seed; a[o + 12] = rgb[0]; a[o + 13] = rgb[1]; a[o + 14] = rgb[2]; a[o + 15] = Rpx;
          // where it is on screen, for picking
          const z = -(rx * rig.back.x + ry * rig.back.y + rz * rig.back.z), tan = Math.tan(rig.fov * Math.PI / 360); x.px = (rx * rig.right.x + ry * rig.right.y + rz * rig.right.z) / (z * tan) * view.h / 2 + view.w / 2 + rig.shift.x; x.py = view.h / 2 - (rx * rig.up.x + ry * rig.up.y + rz * rig.up.z) / (z * tan) * view.h / 2 + rig.shift.y; x.r = Rpx; if (sky) x.py -= Rpx + 9; x.word = s * calm * (playing ? 1 - age : 1); if (s > .15 && z > 0) live.push(x);
        }
        if (m.up !== undefined && np < MAXP - 6) {
          const post = (style, high, wide, ag, st, dx = 0, dy = 0, seed = x.seed) => { if (st <= .005) return; const o = np++ * 16, a = plumes.a; a[o] = rx + rig.right.x * dx + rig.up.x * dy; a[o + 1] = ry + rig.right.y * dx + rig.up.y * dy; a[o + 2] = rz + rig.right.z * dx + rig.up.z * dy; a[o + 3] = high; a[o + 4] = ux; a[o + 5] = uy; a[o + 6] = uz; a[o + 7] = wide; a[o + 8] = style; a[o + 9] = ag; a[o + 10] = st; a[o + 11] = seed; a[o + 12] = rgb[0]; a[o + 13] = rgb[1]; a[o + 14] = rgb[2]; a[o + 15] = 0; };
          if (m.up === 0) { const h = Math.max(30 / RADIUS_KM * (.6 + .5 * e.mag), 84 * P1); post(0, h, h * .78, playing ? age : age * .5, s); }
          else if (m.up === 1) { const h = Math.max(m.km ? 1.6 / RADIUS_KM : .03 / RADIUS_KM, 17 * P1), n = m.km ? 5 : 2; for (let j = 0; j < n; j++) { const q = hash(e.id, j, 3), q2 = hash(e.id, j, 4), rr = R * (.15 + .5 * age) * (j ? 1 : 0); post(1, h * (.6 + .6 * q), h * .72, age, s, Math.cos(q2 * 6.28) * rr, Math.sin(q2 * 6.28) * rr, q); } }
          else if (m.up === 2) { const fall = dtE < 0 ? clamp(1 + dtE / lead, 0, 1) : 1, h = Math.max(120 / RADIUS_KM, 260 * P1); if (dtE < .01) post(2, h, h * .16, dtE < 0 ? fall : 1, clamp(e.score + .4, 0, 1) * smooth(0, .2, fall)); }
          else post(3, Math.max(26 / RADIUS_KM, 150 * P1), Math.max(3 / RADIUS_KM, 26 * P1), age, s * .85);
        }
        const mk = MARCH[x.k];
        if (mk !== undefined && e.score + (mk ? .4 : 0) + smooth(200, 60, km) * .3 > .25) {
          if (!x.march && source.now && (data.frame(x.t) || !playing)) { const from = origin(x), A = from ? ways.seat.get(from.uid) : undefined, B = ways.seat.get(x.uid), q = x.march = { line: null, back: A > B, hue: from?.hue || 0, km: 0 }; if (A !== undefined && B !== undefined && A !== B) source.way(A, B, 45).then(w => { if (w) { q.line = new Line(w.dir, w.up, w.s, w.kind, w.n); q.km = w.length / 1000; } }); }
          const q = x.march; if (q?.line) {
            const come = clamp((dtE + lead) / lead, 0, 1), go = dtE <= 0 ? 1 : 1 - smooth(.2, 1, dtE / Math.min(last, Math.max(2.5, slow))), strong = go * clamp(.5 + e.score, 0, 1) * smooth(4, 12, km), len = q.km * 1000;
            if (strong > .01) put(marches, q.line, (a, o, i) => { if (q.back) a[o + 3] = Math.max(0, len - q.line.s[i]); a[o + 4] = come * len; a[o + 5] = mk; a[o + 6] = x.seed; a[o + 7] = 0; a[o + 8] = q.hue; a[o + 9] = q.km; a[o + 10] = 0; a[o + 11] = strong; }, false);
          }
        }
      }
    }
    marks.show(nm); plumes.show(np); marches.done(); stats.marks = nm;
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
      const pa = placeOf(t.at(r, 0), t.at(r, S.cell)), pb = placeOf(t.at(to, 0), t.at(to, S.cell)); if (pa && pb) bonds.push({ a: pa, b: pb, hue: t.at(to, S.folk), w: clamp(Math.log10(1 + t.at(r, S.pop)) / 3.5, .1, 1), seed: hash(r, to) });
    }
  }
  function authority(dt) {
    const only = ctx.opts.authority, on = only !== undefined && only !== null && only !== false; shown = clamp(shown + (on ? dt : -dt) * (ctx.app.opts.shot ? 99 : 2.5), 0, 1); if (shown <= 0) { if (arcs.mesh.visible) arcs.show(0); return; }
    if (on && (bondsAt !== view.a || bondsFor !== only)) follow(only);
    const a = arcs.a; let n = 0;
    for (const b of bonds) {
      const o = n * 12; let vis = 0; for (let k = 0; k < 2; k++) { const p = k ? b.b : b.a, r = groundRadius(p.up) + 2e-5, q = o + k * 4; if (p.x * E.x + p.y * E.y + p.z * E.z > .98) vis++; a[q] = p.x * r - E.x; a[q + 1] = p.y * r - E.y; a[q + 2] = p.z * r - E.z; }
      if (!vis) continue; a[o + 3] = b.hue; a[o + 7] = b.w; a[o + 8] = b.seed; a[o + 9] = shown * .92; n++;
    }
    arcs.show(n); stats.arcs = n;
  }

  const offs = [bus.on('data', e => { if (e.name === 'events' || e.name === 'sites') { ledger(); ways.sites(); places.clear(); townsA = bondsAt = null; } }), bus.on('grow', () => { if (ev.length !== data.events.length) ledger(); ways.sites(); places.clear(); }), bus.on('quality', q => { T = TIER[q]; }), source.on(() => { places.clear(); placesOf = source.now; bondsAt = null; for (const l of ways.pieces.values()) l.line.due?.fill(1); laidDist = 0; })];
  ledger();
  const api = ctx.flows = { stats, towns, signs: live, authority(x) { ctx.opts.authority = x; }, routeOf(a, b) { return ways.pairs.get(Math.min(a, b) * (1 << 21) + Math.max(a, b))?.way || null; } }; ctx.roads = ways;

  // ---- for the picture exam: what is drawn now, from the numbers that went to the graphics chip ---------------------------------------------------
  const kinds = ['road', 'cart', 'boat', 'trade', 'townmark'], item = { kind: '', id: '', what: '', dir: new Float64Array(3), up: 0, size: [0, 0, 0], yaw: 0, alpha: 1, mark: false }; let only = null; const wasVisible = new Map();
  const yawOf = (d, g) => { const ex = -d[1], ey = d[0], l = Math.hypot(ex, ey) || 1, e = (g[0] * ex + g[1] * ey) / l, n = (-g[0] * d[2] * d[0] - g[1] * d[2] * d[1]) / l + g[2] * l; return Math.atan2(e, n); };
  const put3 = (x, y, z) => { const l = span3(x, y, z); item.dir[0] = x / l; item.dir[1] = y / l; item.dir[2] = z / l; return (l - ctx.surface.radius(v.set(x, y, z).multiplyScalar(1 / l))) / M; };
  const fill = (kind, id, up, l, h, w, yaw, alpha, mark = false) => { item.kind = item.what = kind; item.id = id; item.up = up; item.size[0] = l; item.size[1] = h; item.size[2] = w; item.yaw = yaw; item.alpha = alpha; item.mark = mark; return item; };
  function items(kind, visit) {
    if (kind === 'road' && roads.mesh.visible) for (const q of ways.pieces.values()) { const l = q.line, i = l.n >> 1, a = q.alive * q.show; if (a < .004 || l.kind[i]) continue; const p = l.p, up = put3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]), g = [p[i * 3] - p[i * 3 - 3], p[i * 3 + 1] - p[i * 3 - 2], p[i * 3 + 2] - p[i * 3 - 1]]; visit(fill(kind, q.key, up, q.len, .1, 2 * ways.half(q.use), yawOf(item.dir, g), a)); }
    else if (kind === 'cart' || kind === 'boat') { const o = kind === 'cart' ? carts : boats, a = o.a; if (o.mesh.visible) for (let k = 0; k < o.n; k++) { const j = k * 16; let up = put3(E.x + a[j], E.y + a[j + 1], E.z + a[j + 2]); if (kind === 'boat' && source.now) { const q = source.now.water(item.dir[0], item.dir[1], item.dir[2], wat); if (q.kind === 'river') up -= (q.level - q.height) * RELIEF; }          // a boat stands on the water, not on the bed
      visit(kind === 'cart' ? fill(kind, 'c' + a[j + 15].toFixed(7), up, 6.9, 1.85, 2.26, yawOf(item.dir, [a[j + 4], a[j + 5], a[j + 6]]), a[j + 3]) : fill(kind, 'b' + a[j + 15].toFixed(7), up, 5.6, 4.6, 1.44, yawOf(item.dir, [a[j + 4], a[j + 5], a[j + 6]]), a[j + 3])); } }
    else if (kind === 'townmark' && spots.mesh.visible) for (const q of towns) { if (!q.seen || q.show < .01) continue; put3(q.dir.x, q.dir.y, q.dir.z); const d = 2 * q.r / q.px; visit(fill(kind, 't' + q.uid, 0, d, 0, d, 0, q.show, true)); }
    else if (kind === 'trade' && trade.mesh.visible) for (const p of ways.list) { const l = p.line, w = p.go + p.back; if (!l || !w) continue; put3(l.mid[0], l.mid[1], l.mid[2]); visit(fill(kind, p.key, 0, p.way.length, 0, 1, 0, p.busy * p.alive * U.uTrade.value * .8, true)); }
  }
  /** One kind alone, flat white; '' nothing; null all as always. */
  function mask(kind) { if (only !== null) for (const [m, was] of wasVisible) m.visible = was; only = kind; U.uFlat.value = kind === null ? 0 : 1; if (kind !== null) for (const [m, k] of KIND) { wasVisible.set(m, m.visible); if (k !== kind) m.visible = false; } }
  let unprobe = null; import('../probe.js').then(({ Probe }) => { if (!gone) unprobe = (ctx.probe ||= new Probe()).register('flows', { kinds, items, mask }); }); let gone = false;

  let asked = 0, laidAt = 0, laidVersion = -1, laidTrade; const look = { x: 0, y: 0, z: 0, dist: 1, eye: E };
  return {
    update(vw, dt) {
      group.visible = !!(view.a && view.land); if (!group.visible) return; if (only !== null) mask(null);
      const dist = rig.dist * RADIUS_KM; U.uEye.value.copy(E); U.uTime.value = view.time % 3600; U.uEyeH.value = view.height_km; U.uPx.value = view.px / rig.dist; U.uPxM.value = view.px / rig.dist / view.dpr / M; U.uDark.value = 1 - view.day;
      U.uTrade.value = smooth(9, 30, dist); { const lv = Math.log2(Math.max(SLOT, view.px / M * GAP) / SLOT), l0 = Math.floor(lv); U.uStitch.value.set(SLOT * 2 ** l0, smooth(.25, .9, lv - l0), smooth(7, 14, dist)); } U.uFarther.value = .002 + .006 * smooth(6, 60, dist); U.uOpen.value = smooth(1.3, .6, dist);
      const wasLand = ways.land; ways.tell(view, dt);
      if (shot || view.time - asked > .3 || view.time < asked) { asked = view.time; look.x = rig.focus.x; look.y = rig.focus.y; look.z = rig.focus.z; look.dist = Math.max(rig.dist, 4 / RADIUS_KM); look.eye = E; ways.ask(look); }
      for (const p of ways.list) if (p.way && p.alive < 1) { p.alive = Math.min(1, p.alive + dt / .8); growing = true; }
      const moved = span3(E.x - ref[0], E.y - ref[1], E.z - ref[2]);
      if (((growing || laidVersion !== ways.version || laidT !== view.t || laidMix !== view.mix) && (shot || view.time - laidAt > .07 || view.time < laidAt)) || wasLand !== ways.land || laidTrade !== ctx.opts.trade || moved > rig.dist * .05 || Math.abs(Math.log(rig.dist / (laidDist || 1e-9))) > .05) { laidTrade = ctx.opts.trade; laidAt = view.time; laidVersion = ways.version; lay(dist); }
      U.uRef.value.set(ref[0] - E.x, ref[1] - E.y, ref[2] - E.z); trade.mesh.visible = U.uStitch.value.z > .01 && trade.n > 3; stats.pairs = ways.list.length; stats.queue = ways.missing || 0;
      traffic(dist); mark(dist); events(dist); authority(dt);
    },
    pick(ray) {
      let best = null, bd = ray.radius; for (const x of live) { const d = span3(x.px - ray.x, x.py - ray.y); if (d < bd) { bd = d; best = x; } }
      const hit = best ? { kind: 'event', id: best.e.id, distance: bd + 3 } : null; let town = null, td = ray.radius; for (const q of towns) { if (!q.seen || q.show < .3 || q.face < .09) continue; const d = Math.max(0, span3(q.x - ray.x, q.y - ray.y) - q.r); if (d < td) { td = d; town = q; } }
      return town && (!hit || td < hit.distance) ? { kind: 'site', id: town.uid, distance: td } : hit;
    },
    ready() { return !group.visible || source.settled && !ways.missing && !growing && !(shot && (ways.lacking || !data.live && data.keys.size * data.perChunk < data.frames && data.keyBytes < data.budget / 4)); },
    dispose() { gone = true; unprobe?.(); offs.forEach(f => f()); ways.dispose(); scene.remove(group); group.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); if (ctx.flows === api) ctx.flows = null; if (ctx.roads === ways) ctx.roads = null; }
  };
}
