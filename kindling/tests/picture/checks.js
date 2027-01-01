// What the picture exam judges, as plain functions on what was drawn. No browser here, so tests/picture/selftest.js can feed each
// one a good picture and a bad one. Every check returns findings: {check, law, value, limit, unit, note, box?}; value over limit fails.
// A mask is {W, H, a} with 0..255. "Shot" = {cam, masks: {kind: mask}, colour, warps, items, heights, compass}.
const { sample, dilate, rewarp, regions, blur, inside, skeleton, clamp } = require('./image');
const STEP = 4, ON = 128;                                     // pixels between warp points; a mask counts from half strength
const LIMIT = {
  shift: 1.5, blob: 3, jump: 128,                             // px of tolerance, px across that may appear at once, change of opacity in one step
  pop: 34, still: .5, grow: 1.05, ground: .3, line: 2.5
};
/** True metres, [least, most] of [height, length, width]; null = not judged. */
const REAL = {
  person: { h: [1.0, 2.2] }, house: { h: [2.2, 14], l: [2.5, 32] }, tree: { h: [.4, 32] }, cart: { h: [1, 4.5], l: [2, 9], w: [1, 3] }, boat: { l: [2.5, 35] },
  road: { w: [1, 9] }, bridge: { w: [1.8, 12] }, field: { l: [8, 500] }, works: { l: [.8, 60] }, machine: { l: [.3, 80] }, river: { w: [.15, 2500] }
};
const LAND = ['sea', 'river', 'road', 'bridge', 'house', 'works', 'field', 'tree', 'wood', 'machine', 'townmark'];
const median = a => { if (!a.length) return NaN; const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };
const quant = (a, q) => { const b = [...a].sort((x, y) => x - y); return b[clamp(Math.floor(q * b.length), 0, b.length - 1)]; };
const F = (check, law, value, limit, unit, note, more) => ({ check, law, value: +(+value).toPrecision(4), limit, unit, note, ...more, fail: !(value <= limit) });
const px = b => ({ x: b.x0, y: b.y0, w: b.x1 - b.x0 + 1, h: b.y1 - b.y0 + 1 });
const across = b => Math.max(b.x1 - b.x0, b.y1 - b.y0) + 1;

/** Laws 1 and 3. Both masks show the same ground; the older one is moved over the newer by `warp`. What is there in one and,
 *  within 1.5 px, not in the other, is a pop or a move. `away`: how far from its place, when it is a move. */
function steady(kind, was, is, warp, mpp, { tol = LIMIT.shift, jump = LIMIT.jump, edge = 6 } = {}) {
  const { W, H } = is, A = rewarp(was, warp, W, H, STEP), a2 = dilate(A, tol), i2 = dilate(is, tol), known = i => A.a[i] >= 0, d = new Float32Array(W * H), g = new Float32Array(W * H);
  for (let y = edge; y < H - edge; y++) for (let x = edge; x < W - edge; x++) { const i = y * W + x; if (!known(i)) continue; d[i] = is.a[i] - a2.a[i]; g[i] = A.a[i] - i2.a[i]; }
  let worst = null; const find = (D, how) => { const L = regions({ W, H, a: D }, v => v > jump).list.filter(b => b.n >= 9 && across(b) > LIMIT.blob); if (L.length && (!worst || across(L[0]) > across(worst.b))) worst = { b: L[0], how, n: L.reduce((s, b) => s + b.n, 0) }; };
  find(d, 'appears'); find(g, 'vanishes');
  if (!worst) return F(`steady ${kind}`, 3, 0, LIMIT.blob, 'px', 'nothing moved');
  const other = worst.how === 'appears' ? A : is, far = inside(other, v => v < 64), at = Math.round(worst.b.y) * W + Math.round(worst.b.x), off = far.a[at], moved = off < 1e5;
  return F(`steady ${kind}`, 3, across(worst.b), LIMIT.blob, 'px', `${kind} ${worst.how} at once, ${across(worst.b)} px (${dist(across(worst.b) * mpp)}) long${moved ? `; the nearest ${kind} is ${off.toFixed(0)} px (${dist(off * mpp)}) away` : ''}`, { box: px(worst.b), how: worst.how, metres: across(worst.b) * mpp, off: moved ? off * mpp : null, area: worst.n });
}
/** What is left to be seen of a mask under what is drawn over it. The masks of sea and wood are those of the ground, and tell nothing of a river that covers it: when the bed under its water came, sea "appeared" where nothing changed in the picture. */
const uncovered = (m, over) => over ? { W: m.W, H: m.H, a: m.a.map((v, i) => v * (255 - over.a[i]) / 255) } : m;
/** Tall things lean outward in a picture taken from nearby, and lean differently one step closer: pixels to allow for that. */
const TALL = { house: 8, works: 14, machine: 6, tree: 17, bridge: 2 };
const lean = (kind, cam, tilt) => LIMIT.shift + Math.min(26, .15 * cam.H / 2 * (TALL[kind] || 0) / Math.max(20, cam.dist * 1000) * (tilt ? 3 : 1));
const dist = m => m >= 1500 ? `${(m / 1000).toPrecision(3)} km` : `${m.toPrecision(3)} m`;

/** Law 3 in ordinary colours: the older picture moved over the newer; blurred over 7 px, so that finer grain does not count. */
function pops(was, is, warp, W, H, marks = []) {
  // map marks keep their size in pixels, so they do change against the ground: left out (steady() watches them)
  const hide = marks.filter(Boolean).map(m => dilate(m, 5)), A = rewarp({ W: was.W, H: was.H, a: was.a }, warp, W, H, STEP, 3), D = new Float32Array(W * H), one = [0, 1, 2].map(k => [blur(A, 3, 3, k), blur({ W, H, a: is.a }, 3, 3, k)]);
  let sum = 0, n = 0; for (let y = 8; y < H - 8; y++) for (let x = 8; x < W - 8; x++) { const i = y * W + x; if (one[0][0].a[i] < 0 || hide.some(m => m.a[i] > 20)) continue; let m = 0; for (const [p, q] of one) m = Math.max(m, Math.abs(p.a[i] - q.a[i])); D[i] = m; sum += m; n++; }
  const L = regions({ W, H, a: D }, v => v > LIMIT.pop).list.filter(b => b.n >= 25), peak = L.length ? Math.max(...L.map(b => b.peak)) : D.reduce((a, b) => Math.max(a, b), 0);
  return F('colour pop', 3, L.length ? peak : Math.min(peak, LIMIT.pop), LIMIT.pop, 'of 255', L.length ? `${L.reduce((s, b) => s + b.n, 0)} px change colour at once, the largest patch ${across(L[0])} px across` : 'gradual', { mean: +(sum / Math.max(1, n)).toFixed(2), ...(L.length ? { box: px(L[0]) } : {}) });
}
/** The same world twice (other route, other quality, other hour, the camera moved by nothing): masks must agree to the pixel or nearly. */
function same(kind, a, b, law = 1, name = `same ${kind}`) {
  const { W, H } = a, A = dilate(a, 1), B = dilate(b, 1), d = new Float32Array(W * H); for (let i = 0; i < W * H; i++) d[i] = Math.max(b.a[i] - A.a[i], a.a[i] - B.a[i]);
  const L = regions({ W, H, a: d }, v => v > 100).list, n = L.reduce((s, r) => s + r.n, 0); return F(name, law, n, 6, 'px', n ? `${kind}: ${n} px differ` : 'the same', L.length ? { box: px(L[0]) } : {});
}

/** A road may be laid or given up in time, but not shifted: that much must not vanish while about as much appears. */
function jumps(kind, a, b) {
  const { W, H } = a, A = dilate(a, LIMIT.shift), B = dilate(b, LIMIT.shift), count = (p, q) => { const d = new Float32Array(W * H); for (let i = 0; i < W * H; i++) d[i] = p.a[i] - q.a[i]; const l = regions({ W, H, a: d }, v => v > 100).list.filter(r => r.n >= 9 && across(r) > 8); return [l.reduce((s, r) => s + r.n, 0), l[0]]; }, [came, box] = count(b, A), [went] = count(a, B), n = Math.min(came, went);
  return F(`does not jump: ${kind}`, 7, n, 40, 'px', n ? `${went} px of ${kind} vanish and ${came} px appear` : 'in place', box ? { box: px(box) } : {});
}

/** Where a river, road or coast is close up it must also be from afar. points: [{x, y, r, width}] in world units, from a close picture. */
function seen(kind, shots, points, project) {
  const out = []; for (const s of shots) {
    const m = s.masks[kind]; if (!m) continue; const w = median(points.map(p => p.width)), to = clamp(w * 8, 40, 600); if (s.cam.km > to) continue;
    const M2 = dilate(m, LIMIT.shift), far = inside(m, v => v < 40); let miss = 0, n = 0, off = 0; for (const p of points) { const q = project(s.cam, p); if (!q || q[0] < 3 || q[1] < 3 || q[0] > m.W - 3 || q[1] > m.H - 3) continue; n++; const o = Math.floor(q[1]) * m.W + Math.floor(q[0]); if (M2.a[o] < 25) { miss++; off = Math.max(off, Math.min(far.a[o], 1e4)); } }
    if (n) out.push(F(`seen from afar: ${kind}`, 3, miss / n, .1, 'share missing', miss ? `${kind} ${w.toFixed(0)} m wide close up; from ${s.cam.km.toPrecision(3)} km ${Math.round(100 * miss / n)} % of it is not in its place, ${off >= 1e4 ? `and no ${kind} is drawn at all` : `the drawn one is up to ${dist(off * s.cam.mpp)} away`}` : 'in its place', { km: s.cam.km, off: off * s.cam.mpp }));
  }
  return out;
}
/** Law 2: true width of a line-like thing against its width in this picture (hairline allowed). near: metres, close up. */
function thickness(m) { const d = inside(m, v => v >= ON), s = skeleton(m, v => v >= ON), t = []; for (let i = 0; i < d.a.length; i++) if (s.a[i]) t.push(d.a[i] * 2 - 1); return t.length < 12 ? NaN : median(t); }
function width(kind, shot, near) { const t = thickness(shot.masks[kind]); if (!(t > 0) || !(near > 0)) return null; const m = t * shot.cam.mpp, most = Math.max(LIMIT.line * shot.cam.mpp, near * 1.4 + 1.5 * shot.cam.mpp); return F(`width of ${kind}`, 2, m / most, 1, 'x allowed', `${kind} drawn ${t.toFixed(1)} px = ${dist(m)} wide from ${shot.cam.km.toPrecision(3)} km; close up it is ${dist(near)}`); }

/** Laws 1 and 2: the same thing in two pictures has one size and one place. */
function constant(shots) {
  const by = new Map(), out = []; for (const s of shots) for (const t of s.items || []) { if (t.mark || t.alpha < .6 || t.kind === 'cart' || t.kind === 'person' || t.kind === 'boat') continue; const k = t.kind + ':' + t.id; let e = by.get(k); if (!e) by.set(k, e = []); e.push([s.cam.km, t]); }
  const kinds = {}; for (const e of by.values()) { if (e.length < 2) continue; const t = e[0][1], K = kinds[t.kind] ||= { n: 0, size: 1, move: 0, up: 0 }; K.n++;
    for (const [km, q] of e) { const ref = e[e.length - 1][1]; for (const k of [0, 1, 2]) if (ref.size[k] > .2) { const x = Math.max(q.size[k] / ref.size[k], ref.size[k] / Math.max(1e-6, q.size[k])); if (x > K.size) { K.size = x; K.a = [km, q, e[e.length - 1][0], ref, k]; } } const mv = Math.hypot(...q.dir.map((v, i) => v - ref.dir[i])) * 3e5; if (mv > K.move) { K.move = mv; K.b = [km, e[e.length - 1][0]]; } } }
  for (const [kind, K] of Object.entries(kinds)) { const a = K.a; out.push(F(`one size: ${kind}`, 2, K.size, LIMIT.grow, 'x', a ? `${a[1].what} ${a[1].size[a[4]].toFixed(1)} m from ${a[0].toPrecision(3)} km, ${a[3].size[a[4]].toFixed(1)} m from ${a[2].toPrecision(3)} km` : `${K.n} compared`), F(`one place: ${kind}`, 1, K.move, LIMIT.still, 'm', K.b ? `moved ${dist(K.move)} between ${K.b[0].toPrecision(3)} and ${K.b[1].toPrecision(3)} km` : `${K.n} compared`)); }
  return out;
}
/** Law 2: life-sized things. */
function lifelike(items, cam) {
  const out = [], by = {}; for (const t of items) if (!t.mark && t.alpha > .8) (by[t.kind] ||= []).push(t);
  for (const [kind, r] of Object.entries(REAL)) { const l = by[kind]?.filter(t => !/yard|square|green/.test(t.what)); if (!l?.length) continue; for (const [k, i, word] of [['h', 1, 'high'], ['l', 0, 'long'], ['w', 2, 'wide']]) if (r[k]) { const v = l.map(t => k === 'l' ? Math.max(t.size[0], t.size[2]) : t.size[i]), bad = v.map(x => Math.max(x / r[k][1], r[k][0] / Math.max(x, 1e-3))), m = Math.max(...bad), share = bad.filter(b => b > 1).length / bad.length; out.push(F(`true size: ${kind} ${word}`, 2, m, 1.001, 'x beyond real', `${l.length} from ${cam.km.toPrecision(3)} km: median ${median(v).toFixed(2)} m, ${Math.min(...v).toFixed(2)} to ${Math.max(...v).toFixed(2)} m; real is ${r[k][0]} to ${r[k][1]}; ${Math.round(share * 100)} % outside`)); } }
  const hi = k => by[k]?.length ? median(by[k].map(t => t.size[1])) : NaN, p = hi('person'), h = hi('house'), tr = by.tree ? median(by.tree.filter(t => t.what !== 'bush').map(t => t.size[1])) : NaN;
  if (h > 0 && p > 0) out.push(F('people against houses', 2, p / h, .7, 'x', `person ${p.toFixed(2)} m, house ${h.toFixed(2)} m`));
  if (h > 0 && tr > 0) out.push(F('trees against houses', 2, tr / h, 3, 'x', `tree ${tr.toFixed(1)} m, house ${h.toFixed(1)} m`));
  // the roads that carts use, not a town's footpaths, which are narrower than any cart
  if (by.cart && by.road?.some(t => t.what === 'road')) { const c = median(by.cart.map(t => t.size[2])), w = median(by.road.filter(t => t.what === 'road').map(t => t.size[2])); if (w > 0) out.push(F('carts against roads', 2, c / w, 1, 'x', `cart ${c.toFixed(1)} m wide, road ${w.toFixed(1)} m`)); }
  return out;
}

const DRY = ['road', 'field', 'house', 'tree', 'machine', 'works', 'cart', 'person'], WETTABLE = /weir|jett|mill|wharf|ferry|bridge|landing/;
/** Law 5, from straight above: nothing in water that does not belong there. */
function dry(shot) {
  const { sea, river, bridge } = shot.masks, out = []; const src = sea || river; if (!src) return out; const { W, H } = src, wet = { W, H, a: new Float32Array(W * H) }; for (let i = 0; i < W * H; i++) wet.a[i] = Math.max(sea ? sea.a[i] : 0, river ? river.a[i] : 0);
  const deck = bridge ? dilate(bridge, 2) : null, deep = inside(wet, v => v >= ON), mpp = shot.cam.mpp;
  for (const k of ['road', 'field']) { const m = shot.masks[k]; if (!m) continue; const d = new Float32Array(W * H); for (let i = 0; i < W * H; i++) d[i] = m.a[i] >= 90 && deep.a[i] > 1.8 && !(deck && deck.a[i] >= 60) ? 1 : 0; const L = regions({ W, H, a: d }, v => v > 0).list.filter(b => b.n >= 6), n = L.reduce((s, b) => s + b.n, 0); out.push(F(`${k} in water`, 5, n * mpp * mpp, 2, 'square m', n ? `${n} px of ${k} lie in water, ${L.length} place${L.length > 1 ? 's' : ''}, the longest ${dist(across(L[0]) * mpp)}` : 'dry', L.length ? { box: px(L[0]) } : {})); }
  const count = {}; for (const t of shot.items || []) { if (!DRY.includes(t.kind) || t.kind === 'road' || t.kind === 'field' || t.mark || t.alpha < .3 || t.px < 2 || t.py < 2 || t.px >= W - 2 || t.py >= H - 2) continue; const c = count[t.kind] ||= { n: 0, bad: [], deep: 0 }; c.n++; if ((t.kind === 'works' || t.kind === 'machine') && WETTABLE.test(t.what + ' ' + t.id)) continue; const o = Math.floor(t.py) * W + Math.floor(t.px), into = deep.a[o]; if (into > 1.8 && into * mpp > .4 && !(deck && deck.a[o] >= 60)) { c.bad.push(t); c.deep = Math.max(c.deep, into * mpp); } }
  for (const [k, c] of Object.entries(count)) out.push(F(`${k} in water`, 5, c.bad.length, 0, 'things', c.bad.length ? `${c.bad.length} of ${c.n} (${c.bad[0].what}), up to ${dist(Math.min(c.deep, 1e6))} from the bank` : `${c.n} dry`, c.bad.length ? { box: { x: c.bad[0].px - 6, y: c.bad[0].py - 6, w: 12, h: 12 } } : {}));
  return out;
}
/** What a layer says it draws is really in the picture: a kind that is told of but covers nothing would pass every other check. */
function told(shot) {
  const by = {}, { W, H, mpp } = shot.cam; for (const t of shot.items || []) {
    const m = shot.masks[t.kind], r = Math.max(t.size[0], t.size[2]) / mpp / 2; if (!m || t.mark || t.alpha < .9 || r < 2.5 || t.kind === 'road' || t.kind === 'river' || t.px < 8 || t.py < 8 || t.px >= W - 8 || t.py >= H - 8) continue;
    const c = by[t.kind] ||= { n: 0, none: [] }, k = Math.min(12, Math.ceil(r) + 2); c.n++; let there = false; for (let y = -k; y <= k && !there; y++) for (let x = -k; x <= k; x++) { const X = Math.floor(t.px) + x, Y = Math.floor(t.py) + y; if (X >= 0 && Y >= 0 && X < W && Y < H && m.a[Y * W + X] > 100) { there = true; break; } } if (!there) c.none.push(t); }
  return Object.entries(by).map(([k, c]) => F(`told and drawn: ${k}`, 3, c.none.length, 0, 'things', c.none.length ? `${c.none.length} of ${c.n} are not in the picture (${c.none[0].what})` : `all ${c.n} there`, c.none.length ? { box: { x: c.none[0].px - 6, y: c.none[0].py - 6, w: 12, h: 12 } } : {}));
}
/** Law 5: a deck lies along the road, over the water, and both ends are dry and joined to a road. Straight above, from the masks alone. */
function decks(shot) {
  const { bridge, road, sea, river } = shot.masks, out = []; if (!bridge || !road) return out; const { W, H } = bridge, mpp = shot.cam.mpp, R = regions(bridge, v => v >= ON), at = (m, x, y) => m ? Math.max(0, sample(m, x, y)) : 0, wet = (x, y) => Math.max(at(sea, x, y), at(river, x, y));
  // a landing of a ferry ends over the water, at one end; the other must be joined to the road like any deck
  const ferry = b => (shot.items || []).some(t => t.kind === 'bridge' && t.what === 'ferry' && Math.hypot(t.px - b.x, t.py - b.y) * mpp < 16);
  let ends = 0, loose = 0, bent = 0, met = 0, lost = 0, n = 0, bad = null, bend = '';
  for (const b of R.list) { if (b.n < 60 || b.x0 < 12 || b.y0 < 12 || b.x1 > W - 13 || b.y1 > H - 13) continue; n++; let xx = 0, xy = 0, yy = 0; for (let y = b.y0; y <= b.y1; y++) for (let x = b.x0; x <= b.x1; x++) if (R.labels[y * W + x] === b.id) { xx += (x - b.x) ** 2; xy += (x - b.x) * (y - b.y); yy += (y - b.y) ** 2; }
    const an = .5 * Math.atan2(2 * xy, xx - yy), ux = Math.cos(an), uy = Math.sin(an), half = [0, 0]; for (let y = b.y0; y <= b.y1; y++) for (let x = b.x0; x <= b.x1; x++) if (R.labels[y * W + x] === b.id) { const s = (x - b.x) * ux + (y - b.y) * uy; half[0] = Math.min(half[0], s); half[1] = Math.max(half[1], s); }
    let any = false; for (let s = half[0]; s <= half[1]; s += .5) if (wet(b.x + .5 + ux * s, b.y + .5 + uy * s) >= ON) any = true; if (!any) { lost++; bad ||= b; }
    for (const s of half) { ends++; const sg = Math.sign(s), X = b.x + .5 + ux * (s - sg), Y = b.y + .5 + uy * (s - sg); if (wet(X, Y) >= ON) { if (ferry(b) && s === half[wet(b.x + .5 + ux * (half[0] + 1), b.y + .5 + uy * (half[0] + 1)) >= ON ? 0 : 1]) continue; loose++; bad = b; continue; }
      // the road must go on from the end of the deck, and in its direction: look along an arc 2 to 5 m out
      const r = Math.max(4, 3.5 / mpp); let best = null; for (let a = -90; a <= 90; a += 3) { const q = Math.atan2(uy * sg, ux * sg) + a * Math.PI / 180; if (at(road, X + Math.cos(q) * r, Y + Math.sin(q) * r) >= 90 && (best === null || Math.abs(a) < Math.abs(best))) best = a; } if (best === null) { loose++; bad = b; } else if (++met && Math.abs(best) > bent) { bent = Math.abs(best); if (bent > 20) bad = b; } } }
  if (!n) return out; const box = bad ? { box: px(bad) } : {};
  out.push(F('deck ends', 5, loose, 0, 'ends', `${loose} of ${ends} deck ends are in water or touch no road`, box), ...(met ? [F('deck in line', 5, bent, 20, 'degrees', `road leaves the deck at up to ${bent} degrees`, box)] : []), F('deck over water', 5, lost, 0, 'decks', `${lost} of ${n} decks have no water under them`, box)); return out;
}
/** Law 5: the deck is above the water, not under it. */
function deckHigh(shot) {
  const b = shot.heights?.bridge, r = shot.heights?.river; if (!b || !r) return null; const d = [], W = shot.cam.W, m = shot.masks; for (let j = 0, o = 0; j < b.gh; j++) for (let i = 0; i < b.gw; i++, o += 2) { const q = j * b.every * W + i * b.every; if (m.bridge.a[q] > 200 && m.river.a[q] > 200 && b.a[o] === b.a[o] && r.a[o] === r.a[o]) d.push(r.a[o] - b.a[o]); }
  return d.length < 4 ? null : F('deck above water', 5, median(d), -.2, 'm', `the water is ${Math.abs(median(d)).toFixed(2)} m ${median(d) > 0 ? 'above' : 'below'} the deck`);
}
/** Laws 2 and 5: things stand on the ground they are drawn on; travellers may be on a deck. */
function standing(shot) {
  const by = {}, d = shot.masks.bridge ? dilate(shot.masks.bridge, 2) : null, out = []; for (const t of shot.items || []) { if (t.mark || t.kind === 'river' || t.kind === 'bridge' || t.alpha < .3) continue; if ((t.kind === 'cart' || t.kind === 'person') && d) { const x = Math.floor(t.px), y = Math.floor(t.py); if (x >= 0 && y >= 0 && x < d.W && y < d.H && d.a[y * d.W + x] >= 60) continue; } (by[t.kind] ||= []).push(Math.abs(t.up)); }
  for (const [k, l] of Object.entries(by)) out.push(F(`on the ground: ${k}`, 4, Math.max(...l), LIMIT.ground, 'm', `${l.filter(x => x > LIMIT.ground).length} of ${l.length} float or sink`)); return out;
}
/** Law 4: the drawn ground is the ground things stand on. hide: masks of what may cover it. */
function groundTrue(shot, name = 'all') {
  const h = shot.heights?.[name]; if (!h) return null; const hide = Object.entries(shot.masks).filter(([k]) => !['wood', 'field', 'road', 'sea', 'townmark'].includes(k)).map(([, m]) => dilate(m, 3)), d = []; for (let j = 0, o = 0; j < h.gh; j++) for (let i = 0; i < h.gw; i++, o += 2) { const x = i * h.every, y = j * h.every, q = y * shot.cam.W + x; if (!(h.a[o] === h.a[o]) || hide.some(m => m.a[q] > 20) || shot.masks.sea?.a[q] > 20) continue; d.push(Math.abs(h.a[o] - h.a[o + 1])); }
  if (d.length < 30) return null; return F('drawn ground is real ground', 4, quant(d, .9), LIMIT.ground + .002 * shot.cam.dist * 1000, 'm', `drawn and stood-on ground differ by ${quant(d, .5).toFixed(2)} m (median), ${quant(d, .9).toFixed(2)} m (one in ten)`);
}
/** How drawn water slopes at a point of the grid of heights: metres per step to the right and down, from the water up to four steps off. Across a brook one step wide nothing is known, and it is taken as level. */
function fall(h, m, i, j) {
  const mid = h.a[(j * h.gw + i) * 2]; let xx = .5, xy = 0, yy = .5, xz = 0, yz = 0; for (let b = -4; b <= 4; b++) for (let a = -4; a <= 4; a++) { const p = i + a, q = j + b; if (p < 0 || q < 0 || p >= h.gw || q >= h.gh || m.a[q * h.every * m.W + p * h.every] < 200) continue; const v = h.a[(q * h.gw + p) * 2] - mid; if (v !== v) continue; xx += a * a; xy += a * b; yy += b * b; xz += a * v; yz += b * v; }
  const d = xx * yy - xy * xy; return [(xz * yy - yz * xy) / d, (yz * xx - xz * xy) / d];
}
/** Law 4: water lies in its bed, below the banks. */
function banks(shot) {
  // water as drawn against the bank as drawn: the picture of the river alone has the bare ground in it, without the trees. From 350 m the ground is drawn with points a metre or two apart, and the small valley of a brook is half a metre shallower there,
  // ground and water alike; against the true ground (the second of the heights) sound water stood over its banks. Where the river's picture ends with the river (no ground in it) the true ground has to do. Whether the land itself is right is asked by land-downhill.mjs
  // the bank nearest to each spot of water, not the lowest near it: a brook may fall by five in a hundred, and the lowest bank is always the one downstream
  // and with the water as it would stand there, not as it stands some pixels up the stream: `fall` is how the water round the spot slopes, the plane through it. Brooks that fall by one in ten stood over their banks by what they fall on the way to the next spot of bank
  const h = shot.heights?.river, g = shot.heights?.all, m = shot.masks.river; if (!h || !g || !m) return null; const { W, H } = m, e = h.every, out = inside(m, v => v < 40), over = [], side = Math.max(8, 1.6 * e * shot.cam.mpp); let at = null, top = -1e9;
  for (let j = 0; j < h.gh; j++) for (let i = 0; i < h.gw; i++) { const x = i * e, y = j * e; if (m.a[y * W + x] < 200) continue; const lev = h.a[(j * h.gw + i) * 2]; if (lev !== lev) continue; const [fx, fy] = fall(h, m, i, j); let low = 1e9, close = 1e9; for (let b = -4; b <= 4; b++) for (let a = -4; a <= 4; a++) { const p = i + a, q = j + b; if (p < 0 || q < 0 || p >= h.gw || q >= h.gh) continue; const o = q * e * W + p * e; if (out.a[o] > 2 && out.a[o] * shot.cam.mpp < side) { const z = (q * h.gw + p) * 2, v = (h.a[z] === h.a[z] ? h.a[z] : g.a[z + 1]) - a * fx - b * fy, far = a * a + b * b; if (v === v && far <= close) { low = far < close ? v : Math.min(low, v); close = far; } } } if (low < 1e8) { over.push(lev - low); if (lev - low > top) { top = lev - low; at = { x: x - 5, y: y - 5, w: 10, h: 10 }; } } }
  if (over.length < 8) return null; return F('river below its banks', 4, quant(over, .9), .1 + .002 * shot.cam.dist * 1000, 'm', `water stands ${quant(over, .5).toFixed(2)} m (median) and up to ${top.toFixed(2)} m above the bank beside it`, { box: at });
}
/** Laws 2, 4 and 5: boats as they are drawn, straight from above: as long as they are told to be, in water all round, and with their hull at its surface. The items only say what the layer meant. */
function boats(shot) {
  const { W, H } = shot.cam, m = shot.masks.boat, h = shot.heights?.boat, mpp = shot.cam.mpp, out = []; if (!m) return out; const told = (shot.items || []).filter(t => t.kind === 'boat' && !t.mark && t.alpha > .9), R = regions(m, v => v >= ON); let n = 0, size = [1, null, 0], dry = [0, null], high = [-1e9, null], deep = [1e9, null];
  for (const b of R.list) { if (b.n < 60 || b.x0 < 3 || b.y0 < 3 || b.x1 > W - 4 || b.y1 > H - 4) continue; const t = told.filter(t => Math.hypot(t.px - b.x, t.py - b.y) < across(b)).sort((p, q) => Math.hypot(p.px - b.x, p.py - b.y) - Math.hypot(q.px - b.x, q.py - b.y))[0]; if (!t) continue; n++;
    let wet = 0, xx = 0, xy = 0, yy = 0; const P = []; for (let y = b.y0; y <= b.y1; y++) for (let x = b.x0; x <= b.x1; x++) if (R.labels[y * W + x] === b.id) { P.push([x - b.x, y - b.y]); if (Math.max(shot.masks.sea?.a[y * W + x] || 0, shot.masks.river?.a[y * W + x] || 0) >= ON) wet++; xx += (x - b.x) ** 2; xy += (x - b.x) * (y - b.y); yy += (y - b.y) ** 2; }
    const an = .5 * Math.atan2(2 * xy, xx - yy), s = P.map(([x, y]) => x * Math.cos(an) + y * Math.sin(an)), long = (Math.max(...s) - Math.min(...s) + 1) * mpp, r = Math.max(long / t.size[0], t.size[0] / long); if (r > size[0]) size = [r, b, long, t.size[0]]; if (1 - wet / P.length > dry[0]) dry = [1 - wet / P.length, b];
    const l = []; if (h) for (let y = Math.ceil(b.y0 / h.every); y * h.every <= b.y1; y++) for (let x = Math.ceil(b.x0 / h.every); x * h.every <= b.x1; x++) if (R.labels[y * h.every * W + x * h.every] === b.id) { const v = h.a[(y * h.gw + x) * 2], q = shot.masks.river?.a[y * h.every * W + x * h.every] >= ON ? shot.heights.river?.a[(y * h.gw + x) * 2] : 0; if (v === v && q === q) l.push(v - q); }
    if (l.length > 2) { const v = quant(l, .15), w = quant(l, .9); if (v > high[0]) high = [v, b]; if (w < deep[0]) deep = [w, b]; } }
  if (!n) return out; const box = b => b ? { box: px(b) } : {};
  out.push(F('drawn size: boat', 2, size[0], 1.25, 'x', size[1] ? `drawn ${dist(size[2])} long, told ${dist(size[3])}` : `${n} as told`, box(size[1])), F('boat in the water', 5, dry[0], .03, 'share on land', `${n} boats`, box(dry[1])));
  if (high[1]) out.push(F('boat at the surface', 4, Math.max(high[0] - 1.2, .15 - deep[0], 0), 0, 'm', `the low parts of a hull lie up to ${high[0].toFixed(2)} m above the water, the high ones of one no more than ${deep[0].toFixed(2)} m`, box(high[0] > 1.2 ? high[1] : deep[1]))); return out;
}
/** Law 4: water runs downhill. levels: metres above the sea along the river's length, either way round. */
function descends(levels, slack = .3) { if (levels.length < 4) return null; const run = l => { let low = l[0], up = 0; for (const v of l) { up = Math.max(up, v - low); low = Math.min(low, v); } return up; }, up = Math.min(run(levels), run([...levels].reverse())); return F('river runs downhill', 4, up, slack, 'm', `climbs ${up.toFixed(2)} m on its way, over ${levels.length} points`); }

/** Nothing solid stands in anything else. Uses the largest circle inside each footprint, so it never cries wolf over a turned corner. */
function apart(items) {
  const S = items.filter(t => ['house', 'works', 'machine', 'tree', 'cart'].includes(t.kind) && !t.mark && t.alpha > .8 && t.what !== 'bush'), out = {}, cell = new Map(), M = 3e5, big = 12, key = (a, b, c) => `${a},${b},${c}`, P = S.map(t => t.dir.map(v => v * M));
  const r = t => (t.kind === 'tree' ? .12 : .5) * Math.min(t.size[0], t.size[2]); P.forEach((p, i) => { const k = key(...p.map(v => Math.floor(v / big))); (cell.get(k) || cell.set(k, []).get(k)).push(i); });
  let n = 0, worst = 0, note = 'free', box; P.forEach((p, i) => { const q = p.map(v => Math.floor(v / big)); for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) for (const j of cell.get(key(q[0] + a, q[1] + b, q[2] + c)) || []) { if (j <= i || S[i].kind === 'tree' && S[j].kind === 'tree') continue; if (S[i].kind === 'machine' && S[j].kind === 'works' || S[j].kind === 'machine' && S[i].kind === 'works') continue; const d = Math.hypot(p[0] - P[j][0], p[1] - P[j][1], p[2] - P[j][2]), deep = r(S[i]) + r(S[j]) - d; if (deep > .3) { n++; if (deep > worst) { worst = deep; note = `${S[i].what} in ${S[j].what}, ${deep.toFixed(1)} m deep`; box = { x: S[i].px - 8, y: S[i].py - 8, w: 16, h: 16 }; } } } });
  return F('things stand apart', 5, n, 0, 'pairs', `${note}; ${S.length} things`, box ? { box } : {});
}
/** Law 5: no house in a road. Masks do not hide each other, so a road under a house shows. */
function roadClear(shot) {
  const m = shot.masks.road; if (!m) return null; const l = (shot.items || []).filter(t => t.kind === 'house' && t.alpha > .8 && !t.mark && t.ppm * Math.min(t.size[0], t.size[2]) > 6), bad = l.filter(t => { const r = t.ppm * Math.min(t.size[0], t.size[2]) * .3; let n = 0, k = 0; for (let y = -r; y <= r; y += 1) for (let x = -r; x <= r; x += 1) if (x * x + y * y <= r * r) { const v = sample(m, t.px + x, t.py + y); if (v < 0) continue; k++; if (v >= ON) n++; } return k && n / k > .35; });
  return l.length ? F('houses clear of roads', 5, bad.length, 0, 'houses', `${bad.length} of ${l.length} stand in a road`, bad.length ? { box: { x: bad[0].px - 8, y: bad[0].py - 8, w: 16, h: 16 } } : {}) : null;
}
/** Law 5: a field is not laid over a road, a house or a tree. */
function fieldClear(shot) {
  const f = shot.masks.field, r = shot.masks.road; if (!f || !f.a.some(v => v >= 90)) return []; const { W, H } = f, mpp = shot.cam.mpp, d = new Float32Array(W * H); if (r) for (let i = 0; i < W * H; i++) d[i] = Math.min(f.a[i], r.a[i]) >= 90 ? 1 : 0;
  const L = regions({ W, H, a: d }, v => v > 0).list.filter(b => b.n >= 9), n = L.reduce((s, b) => s + b.n, 0), out = [F('fields clear of roads', 5, n * mpp * mpp, 25, 'square m', n ? `a road lies under a field for ${dist(across(L[0]) * mpp)}` : 'clear', L.length ? { box: px(L[0]) } : {})];
  for (const [kind, free] of [['house', 0], ['tree', .02]]) { const l = (shot.items || []).filter(t => t.kind === kind && t.what !== 'bush' && t.alpha > .8 && !t.mark && t.px > 1 && t.py > 1 && t.px < W - 1 && t.py < H - 1), bad = l.filter(t => sample(f, t.px, t.py) >= 90); if (l.length) out.push(F(`fields clear of ${kind}s`, 5, bad.length / l.length, free, 'share', `${bad.length} of ${l.length} stand in a field`, bad.length ? { box: { x: bad[0].px - 8, y: bad[0].py - 8, w: 16, h: 16 } } : {})); }
  return out;
}
/** Law 4: a river comes out of nothing gently and ends in a sea or lake, never with a cut end on dry land. */
function riverEnds(shot) {
  const m = shot.masks.river, sea = shot.masks.sea; if (!m || !(thickness(m) >= 6)) return null; const { W, H } = m, on = v => v >= ON, d = inside(m, on), typical = thickness(m) / 2, by = sea ? dilate(sea, 4) : null, L = [];
  // along each stretch of water, look for places where all of a wide river stops within about its own width
  const s = skeleton(m, on); for (let y = 3; y < H - 3; y++) for (let x = 3; x < W - 3; x++) { const o = y * W + x; if (!s.a[o]) continue; let n = 0; for (const k of [-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1]) n += s.a[o + k]; if (n !== 1) continue;
    const e = typical * 2.5 + 4; if (x < e || y < e || x > W - e || y > H - e || by && by.a[o] > 60) continue; let wide = 0, q = o, from = -1; for (let i = 0; i < typical * 1.5; i++) { wide = Math.max(wide, d.a[q]); let to = -1; for (const k of [-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1]) if (s.a[q + k] && q + k !== from) { to = q + k; break; } if (to < 0) break; from = q; q = to; }
    if (wide > typical * .7) L.push([x, y, wide]); }
  return F('river ends on dry land', 4, L.length, 0, 'ends', L.length ? `a river ${dist(L[0][2] * 2 * shot.cam.mpp)} wide stops short on dry land` : 'none', L.length ? { box: { x: L[0][0] - 12, y: L[0][1] - 12, w: 24, h: 24 } } : {});
}
/** Roads lead somewhere: a full-width end must be at a door, a yard, a deck or the edge of the picture. */
function ends(shot, wide = 2.4) {
  const m = shot.masks.road; if (!m) return []; const { W, H } = m, mpp = shot.cam.mpp; if (wide / mpp < 5) return []; const s = skeleton(m, v => v >= 90), d = inside(m, v => v >= 90), stop = [], L = [], next = [-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1];
  // the middle line of a square runs into its corners too: there it widens at once on the way back, a road does not
  const blob = (o, w) => { let q = o, from = -1; for (let i = 0; i < w * 3; i++) { const to = next.find(k => s.a[q + k] && q + k !== from && q + k !== o); if (to === undefined) return i < w; from = q; q += to; if (d.a[q] > w * 1.7) return true; } return false; };
  for (const t of shot.items || []) if (['house', 'works', 'machine', 'bridge', 'field'].includes(t.kind)) stop.push([t.px, t.py, t.kind === 'field' ? 6 / mpp : (Math.hypot(t.size[0], t.size[2]) / 2 + 8) / mpp]);
  for (let y = 14; y < H - 14; y++) for (let x = 14; x < W - 14; x++) { const o = y * W + x; if (!s.a[o]) continue; let n = 0; for (const k of [-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1]) n += s.a[o + k]; if (n !== 1 || d.a[o] * 2 * mpp < wide * .8) continue; const w = d.a[o]; if (blob(o, w)) continue; if (x < w + 14 || y < w + 14 || x > W - w - 14 || y > H - w - 14 || stop.some(q => Math.hypot(q[0] - x, q[1] - y) < q[2])) continue; L.push([x, y, w]); }
  let gap = 0, g = null; for (let i = 0; i < L.length; i++) for (let j = i + 1; j < L.length; j++) { const q = Math.hypot(L[i][0] - L[j][0], L[i][1] - L[j][1]) * mpp; if (q > L[i][2] * 2 * mpp && q < 20) { gap++; g = L[i]; } }
  const b = p => p ? { box: { x: p[0] - 10, y: p[1] - 10, w: 20, h: 20 } } : {}; return [F('loose road ends', 5, L.length, 0, 'ends', `${L.length} full-width road ends lead nowhere`, b(L[0])), F('gaps in roads', 5, gap, 0, 'gaps', `${gap} pairs of ends face each other within 20 m`, b(g))];
}
/** Carts and people going somewhere are on a road or a deck. */
function onRoad(shot) { const m = shot.masks.road; if (!m) return null; const b = shot.masks.bridge, R = dilate(m, Math.max(2, 1.5 / shot.cam.mpp)), l = (shot.items || []).filter(t => t.kind === 'cart' && t.px > 3 && t.py > 3 && t.px < m.W - 3 && t.py < m.H - 3 && t.alpha > .5), off = l.filter(t => { const o = Math.floor(t.py) * m.W + Math.floor(t.px); return R.a[o] < 60 && !(b && b.a[o] >= 60); }); return l.length ? F('carts on roads', 5, off.length, 0, 'carts', `${off.length} of ${l.length} are beside the road`, off.length ? { box: { x: off[0].px - 8, y: off[0].py - 8, w: 16, h: 16 } } : {}) : null; }

/** A plan only grows: what stood before still stands in its place. */
function grows(before, after, kind = 'house') { const a = before.items.filter(t => t.kind === kind && t.alpha > .9 && !t.mark), b = after.items.filter(t => t.kind === kind && !t.mark); if (a.length < 3 || b.length < a.length) return null; const lost = a.filter(t => !b.some(q => Math.hypot(...q.dir.map((v, i) => v - t.dir[i])) * 3e5 < 1)); return F(`plan only grows: ${kind}`, 7, lost.length / a.length, .1, 'share', `${lost.length} of ${a.length} are not where they were, though the town grew to ${b.length}`); }

/** Flicker: the camera moved by a hair, so almost nothing may change. */
function flicker(a, b, W, H) { let n = 0, box; for (let i = 0; i < W * H; i++) { const d = Math.max(Math.abs(a[i * 3] - b[i * 3]), Math.abs(a[i * 3 + 1] - b[i * 3 + 1]), Math.abs(a[i * 3 + 2] - b[i * 3 + 2])); if (d > 48) { n++; box ||= { x: i % W - 5, y: Math.floor(i / W) - 5, w: 10, h: 10 }; } } return F('flicker', 3, 100 * n / W / H, .15, '% of pixels', `${n} px change by more than 48 of 255 when the camera moves a fiftieth of a pixel`, box ? { box } : {}); }
/** Holes: the clear colour, made magenta, seen where there is ground. ground(x, y): does this pixel's ray meet the planet? */
function holes(a, W, H, ground) { let n = 0, box; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const o = (y * W + x) * 3; if (a[o] > 225 && a[o + 1] < 40 && a[o + 2] > 225 && ground(x, y)) { n++; box ||= { x: x - 4, y: y - 4, w: 8, h: 8 }; } } return F('holes', 4, n, 0, 'px', n ? `${n} px show the empty behind the planet` : 'none', box ? { box } : {}); }
/** Broken numbers show as lone pixels of pure black or pure light. */
function sparks(a, W, H) { let n = 0, box; const lum = i => a[i * 3] + a[i * 3 + 1] + a[i * 3 + 2]; for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x, v = lum(i); if (v > 6 && v < 750) continue; let near = 0, m = 0; for (const k of [-W, W, -1, 1, -W - 1, -W + 1, W - 1, W + 1]) { const q = lum(i + k); m += q / 8; if (Math.abs(q - v) < 120) near++; } if (near < 2 && Math.abs(m - v) > 240) { n++; box ||= { x: x - 4, y: y - 4, w: 8, h: 8 }; } } return F('broken pixels', 4, n, 3, 'px', n ? `${n} lone black or white pixels` : 'none', box ? { box } : {}); }
/** A cube edge must not show: the colour step across it against the step across lines beside it. at(k, off) -> pixel or null. */
function seam(I, pairs) { const step = l => { const d = []; for (const [p, q] of l) { let m = 0; for (let k = 0; k < 3; k++) { const a = sample(I, p[0], p[1], 3, k), b = sample(I, q[0], q[1], 3, k); if (a < 0 || b < 0) { m = -1; break; } m += (b - a) / 3; } if (m !== -1) d.push(m); } return d; }, mean = d => d.reduce((a, b) => a + b, 0) / d.length; const on = step(pairs.on), by = pairs.beside.map(step).filter(d => d.length > 20); if (on.length < 20 || by.length < 3) return null; const v = Math.abs(mean(on)), o = Math.max(...by.map(d => Math.abs(mean(d)))); return F('cube edge shows', 6, Math.max(0, v - o), 3, 'of 255', `mean step ${v.toFixed(1)} across the edge, at most ${o.toFixed(1)} beside it`); }

/** Pixel of a world point in a kept camera; null when behind the planet or the eye. */
function project(C, p) { const x = p.x - C.eye[0], y = p.y - C.eye[1], z = p.z - C.eye[2], a = C.axes, q = C.proj, X = a[0] * x + a[1] * y + a[2] * z, Y = a[4] * x + a[5] * y + a[6] * z, Z = a[8] * x + a[9] * y + a[10] * z; if (Z >= 0 || p.x * C.eye[0] + p.y * C.eye[1] + p.z * C.eye[2] < p.x * p.x + p.y * p.y + p.z * p.z) return null; return [((q[0] * X + q[8] * Z) / -Z * .5 + .5) * C.W, (.5 - (q[5] * Y + q[9] * Z) / -Z * .5) * C.H]; }

module.exports = { told, steady, uncovered, lean, pops, same, jumps, seen, width, thickness, constant, lifelike, dry, decks, deckHigh, standing, groundTrue, banks, boats, descends, apart, roadClear, fieldClear, riverEnds, ends, onRoad, grows, flicker, holes, sparks, seam, project, F, LIMIT, LAND, REAL, STEP, median, quant, dist };
