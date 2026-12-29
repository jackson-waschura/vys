// A design's blocks in, one animated model out.
//
// train.js says what moves with what; this file carves the wood, casts the metal and lays the brick, and writes down
// where fire, water, sparks and hands belong. Everything is one vertex buffer; each vertex names the rigid motion
// it follows (motion.js). Units are metres, one block is one metre, y is up, the ground is y = 0.
import { Kit, v3, basis, hash } from './kit.js';
import { readTrain, AXES, angleOf, CRANK_R } from './train.js';
import { Motions, Pin, slideAt, lift } from './motion.js';
import { X } from './looks.js';

const TAU = Math.PI * 2, UP = [0, 1, 0];
const { add, sub, mul, dot, cross, len, unit } = v3;
const MASONRY = new Set(['ceramic', 'brick', 'stone', 'earth', 'grain']);
const FLUID = new Set(['vessel', 'pipe', 'valve', 'piston', 'screw']);
const DENS = { beam: .3, plate: .8, wheel: .25, gear: .35, pinion: .15, stone: .7, drum: .45, vessel: .75, grate: .5, piston: .5, hammer: .35, weight: .6, screw: .4, pipe: .25, valve: .25 };
export const MAX_BODIES = 72;

/** What moves a design most, from what the workshop measured in different water, wind and fuel: 'water' | 'wind' | 'fire' | 'crew'.
 *  Only paddles in the lowest row reach the river (workshop/physics.py), so only a design that has one there belongs beside it. */
export function sortOf(d) {
  const P = d?.power || [], still = Math.max(P[0] || 0, 0), top = Math.max(1, ...P), wet = Math.max(P[1] || 0, P[2] || 0) - still, airy = Math.max(P[3] || 0, P[4] || 0) - still;
  if (wet > .06 * top && lowPaddle(d)) return 'water';
  if (airy > .06 * top) return 'wind';
  return Math.max(0, ...(d?.fuel || [])) > 0 ? 'fire' : 'crew';
}
const PADDLE = 8, lowPaddle = d => { for (let i = 0; i < 120; i++) if (d.part[i] === PADDLE && ((i % 20) / 4 | 0) === 0) return true; return false; };

/** looks: from looks.makeLooks. detail 0.5..1 trims segments. -> see the return at the end.
 *  site: 'show' on a turntable, with a stream of its own; 'river' in a pit beside a real river (pit.js), whose water comes in at both
 *  ends of the race; 'dry' where there is no river: its water wheels stand still in the air. */
export function compile(...args) { const g = compiling(...args); for (;;) { const r = g.next(); if (r.done) return r.value; } }
/** The same in small steps: a generator that returns it. */
export function* compiling(design, looks, detail = 1, k = new Kit(), net = readTrain(design), site = 'show') {
  const { cells, near, bodies, sliders, across, DIRS } = net;
  k.cap2 = { [X.log]: X.peg };
  const kind = m => looks.list[m]?.kind || 'wood', seg = n => Math.max(6, Math.round(n * detail));
  const motions = [Motions.still()], bodyOf = new Map(), blocks = [], emitters = [], stations = [], lights = [], beats = [];
  const newBody = f => { if (motions.length >= MAX_BODIES) return 0; motions.push(f); return motions.length - 1; };
  const solid = c => c && ['beam', 'plate', 'vessel', 'grate'].includes(c.part);
  const eff = design.effect || [], sum = e => eff.reduce((m, r) => Math.max(m, r[e] || 0), 0);
  const does = { crush: sum(0), cut: sum(1), lift: sum(2), warm: sum(3), smelt: sum(4), haul: sum(5), press: sum(6), spin: sum(7) };

  // ---- pace ------------------------------------------------------------------------------------------------
  // Real speeds are kept in proportion to one another; only the whole machine is slowed until the eye can follow.
  const fastest = Math.max(1e-6, ...bodies.map(b => Math.abs(b.w)), ...sliders.map(s => Math.abs(s.w || 0)));
  const big = Math.max(0, ...bodies.filter(b => b.cells.length > 3).map(b => Math.abs(b.w)));
  const pace = Math.min(1, 7 / fastest, big ? 1.9 / big : 1);
  const moving = fastest > .005;
  for (const b of bodies) {
    b.v = b.w * pace;
    b.angle = T => b.a + b.v * T;
    b.k = newBody(Motions.turn(b.at, AXES[b.ax], b.angle));
  }

  // ---- what drives it ---------------------------------------------------------------------------------------
  const P = design.power || [], base = Math.max(P[0] || 0, 0), water = Math.max(P[1] || 0, P[2] || 0) - base, wind = Math.max(P[3] || 0, P[4] || 0) - base;
  const topP = Math.max(1, ...P), known = P.some(x => x > 0);
  const isWater = known ? water > .06 * topP : null, isWind = known ? wind > .06 * topP : null;
  const drive = { water: false, wind: false, fire: cells.some(c => c.part === 'grate'), crew: cells.some(c => c.part === 'handle') };
  const freeAround = c => across(c.ax).every(d => { const n = near(c, d); return !n || n.body === c.body && n.body; });
  const tint = c => { k.mat = c.mat; k.seed = hash(c.k, c.mat); k.block = c.k + 1; k.heat = 0; };
  const iron = m => kind(m) === 'metal' ? m : X.iron;

  // ---- heat spreads from grates ------------------------------------------------------------------------------
  const hot = new Map(), fires = cells.filter(c => c.part === 'grate');
  {
    const q = fires.map(c => [c, 1]);
    while (q.length) {
      const [c, h] = q.shift();
      if ((hot.get(c) || 0) >= h) continue;
      hot.set(c, h);
      for (const d of DIRS) { const n = near(c, d); if (n && ['vessel', 'pipe', 'plate', 'weight'].includes(n.part)) { const up = d[1] > 0 ? .8 : n.part === 'plate' ? .45 : .5; if (h * up > .16) q.push([n, h * up]); } }
    }
  }
  const topTemp = Math.max(0, ...(design.temp || [0]));

  // ================================================ turning parts ================================================
  const wooden = m => ['wood', 'cloth', 'leather', 'rope'].includes(kind(m));
  const wet = [];
  for (const b of bodies) { yield;
    const a = AXES[b.ax], [u, w] = basis(a), C = b.at, on = s => add(C, a, s), mid = c => c.xyz[b.ax] - C_idx(b);
    k.body = b.k;
    const hub = b.hub.cells, first = hub[0], last = hub[hub.length - 1];
    const sh = hub.find(c => c.part === 'shaft') || hub.find(c => c.part !== 'paddle' && c.part !== 'stone' && c.part !== 'handle') || first;
    const axMat = kind(sh.mat) === 'cloth' || MASONRY.has(kind(sh.mat)) ? X.plank : sh.mat, thick = wooden(axMat) ? .085 : .055;
    // axle, long enough to sit in whatever carries it
    let s0 = mid(first) - .5, s1 = mid(last) + .5;
    const e0 = near(first, mul(a, -1)), e1 = near(last, a), carry = c => c && (c.part === 'beam' || c.part === 'plate');
    let held = 0;
    if (carry(e0)) { s0 -= .5; held++; } if (carry(e1)) { s1 += .5; held++; }
    if (first.bevel?.own && dot(first.bevel.side, a) > 0 === false) s0 = Math.min(s0, mid(first) - .5);
    if (first.part === 'handle') s0 = mid(first) + .1; if (last.part === 'handle') s1 = mid(last) - .1;
    if (last.part === 'stone' && b.ax === 1 && hub.length > 1) s1 = mid(last) + .12;
    if (s1 - s0 > .2) {
      tint(sh); k.mat = axMat;
      k.push().at(on((s0 + s1) / 2), a).cyl(thick, s1 - s0, seg(wooden(axMat) ? 8 : 12), { c: .02 }).pop();
      k.mat = X.iron;
      for (const c of hub) if (c.part === 'shaft') for (const o of [-.44, .44]) k.push().at(on(mid(c) + o), a).tube(thick + .022, thick * .8, .05, seg(12)).pop();
      // a key and a painted mark so that a plain shaft is seen to turn
      for (const c of hub) if (c.part === 'shaft') { k.mat = X.peg; k.push().at(add(on(mid(c)), u, thick), a, u).box(.03, .5, .05, .008).pop(); }
    }
    // bearings where a beam or wall stands under or beside the axle
    for (const c of hub) for (const d of across(b.ax)) {
      const n = near(c, d);
      if (!carry(n) || c.part === 'stone') continue;
      held++;
      k.push(); k.body = 0; tint(n); k.mat = kind(n.mat) === 'metal' ? n.mat : X.plank;
      const y0 = thick + .01, y1 = n.part === 'beam' ? .62 : .5;
      k.at(add(on(mid(c)), d, (y0 + y1) / 2), d, a).box(.2, y1 - y0, .24, .03, 1);
      k.mat = X.iron; k.at(on(mid(c)), a).tube(thick + .06, thick + .004, .16, seg(14)); k.pop();
    }
    for (const [n, s] of [[e0, s0], [e1, s1]]) if (carry(n)) { k.push(); k.body = 0; k.mat = X.iron; k.block = n.k + 1; k.at(on(s + (n === e0 ? .36 : -.36)), a).tube(thick + .08, thick + .003, .1, seg(14)); k.pop(); }
    if (hub.some(c => c.part === 'stone' && b.ax === 1) || hub.some(c => c.part === 'screw')) held += 2;
    if (!held || (held === 1 && b.ax !== 1 && s1 - s0 > 1.6 && !carry(e0) !== !carry(e1) && hub.length > 2)) stand(b, first, last, s0, s1, held ? (carry(e0) ? [1] : [0]) : [0, 1], thick);

    // rotors: neighbouring planes of wheels and paddles become one wheel
    const planes = new Map();
    for (const c of b.cells) if (c.part === 'wheel' || c.part === 'paddle') { const s = c.xyz[b.ax]; if (!planes.has(s)) planes.set(s, []); planes.get(s).push(c); }
    const keys = [...planes.keys()].sort((p, q) => p - q);
    for (let i = 0; i < keys.length;) {
      let j = i; while (j + 1 < keys.length && keys[j + 1] === keys[j] + 1) j++;
      const list = keys.slice(i, j + 1).flatMap(s => planes.get(s)), n = j - i + 1;
      rotor(b, list, (mid(planes.get(keys[i])[0]) + mid(planes.get(keys[j])[0])) / 2, n, thick);
      i = j + 1;
    }
    for (const c of b.cells) {
      tint(c); k.body = b.k;
      const at = on(mid(c));
      if (c.rings) gearCell(c, at, a, thick);
      if (c.bevel) bevelCell(c, at, a, thick);
      if (c.part === 'stone') millstone(b, c, at, a);
      if (c.part === 'blade') sawDisc(b, c, at, a, thick);
      if (c.part === 'drum') drum(b, c, at, a);
      if (c.part === 'handle') axleGrip(b, c, at, a, thick);
    }
    // screws in line are one screw
    for (let i = 0; i < hub.length; i++) if (hub[i].part === 'screw') { let j = i; while (hub[j + 1]?.part === 'screw') j++; screw(b, hub[i], hub[j], on, mid, a); i = j; }
  }
  function C_idx(b) { return b.hub.cells[0].xyz[b.ax]; }

  /** Legs for an axle nobody built a frame for. The drawing adds them so nothing hangs in the air. */
  function stand(b, first, last, s0, s1, ends, thick) {
    const a = AXES[b.ax], C = b.at;
    k.push(); k.body = 0; k.mat = X.plank; k.block = 0; k.seed = hash(b.id, 3);
    if (b.ax === 1) {
      const y = C[1] + s0, under = near(first, [0, -1, 0]);
      if (!under && y > .15) for (let i = 0; i < 3; i++) { const t = i * TAU / 3 + .4; k.bar([C[0] + Math.sin(t) * .5, 0, C[2] + Math.cos(t) * .5], [C[0], y + .1, C[2]], .07); }
    } else {
      const f = b.ax === 0 ? [0, 0, 1] : [1, 0, 0];
      for (const e of ends) {
        const s = e ? s1 - .06 : s0 + .06, top = add(C, a, s), c = e ? last : first;
        let blocked = false;
        for (let y = c.y - 1; y >= 0; y--) if (net.get(c.x, y, c.z)) blocked = true;
        if (blocked || top[1] < .3) { if (top[1] >= .3) { k.mat = X.iron; k.push().at(top, a).tube(thick + .05, thick + .003, .1, seg(12)).pop(); k.mat = X.plank; } continue; }
        const spread = Math.min(.42, top[1] * .32);
        for (const q of [-1, 1]) k.bar([top[0] + f[0] * q * spread, 0, top[2] + f[2] * q * spread], add(top, UP, .12), .09, .11);
        const y = top[1] * .4, w = spread * (1 - y / top[1]);
        k.bar([top[0] + f[0] * w, y, top[2] + f[2] * w], [top[0] - f[0] * w, y, top[2] - f[2] * w], .07);
        k.mat = X.iron; k.push().at(top, a).tube(thick + .05, thick + .003, .12, seg(14)).pop(); k.mat = X.plank;
      }
    }
    k.pop();
  }

  function rotor(b, list, s, n, thick) {
    const a = AXES[b.ax], [u, w] = basis(a), C = add(b.at, a, s), pads = list.filter(c => c.part === 'paddle'), wheels = list.filter(c => c.part === 'wheel');
    const off = c => { const d = sub(c.at, b.at); return Math.hypot(dot(d, u), dot(d, w)); };
    const lead = wheels[0] || pads[0], W = n - .16;
    const open = list.every(c => freeAround(c)), y = C[1];
    const far = Math.max(0, ...pads.map(off));
    k.push(); k.body = b.k; tint(lead);
    if (!pads.length) {                                                     // a bare wheel: flywheel, roller
      let R = open ? .86 : .48; R = Math.min(R, b.ax === 1 ? R : y + .02);
      k.at(C, a); spokedWheel(R, Math.min(.3, W), lead.mat, thick); k.pop(); return;
    }
    const pm = pads[0].mat, cloth = kind(pm) === 'cloth';
    // the river reaches the lowest row, the wind the third and up; between them, and where neither gives anything, it is a fan
    const lowest = Math.min(...pads.map(c => c.y)), highest = Math.max(...pads.map(c => c.y));
    const type = isWater !== false && lowest === 0 ? 'water' : isWind !== false && highest >= (known ? 2 : 0) ? 'wind' : 'fan';
    let R = far > .2 ? far + .48 : open && type !== 'fan' ? .95 : .48;
    if (type === 'wind' && far > .2) R = Math.min(far + .7, b.ax === 1 ? 9 : y - .08);
    if (type === 'water' && b.ax !== 1) R = Math.min(R, y + .02 + (far ? 0 : .1));
    tint(pads[0]);
    if (type === 'wind') { drive.wind = true; b.ax === 1 ? vanes(C, a, R, W, pm, thick) : sails(b, C, a, R, pm, thick, lead); }
    else if (type === 'water') { if (site !== 'dry') drive.water = true; paddleWheel(C, a, R, W, wheels.length ? lead.mat : pm, pm, thick); if (site !== 'dry') wet.push({ b, C, R, W, y, ax: b.ax }); }
    else {
      k.at(C, a);
      for (let i = 0; i < 8; i++) { k.push().turnY(i * TAU / 8); k.sheet((p, q) => [(p - .5) * .16 * (1 - q * .2) , (p - .5) * W * .8, thick + q * (R - thick) - .1 * (p - .5) ** 2], 3, 4, { thick: .025, pu: W, pv: R }); k.pop(); }
      k.mat = iron(pm); k.cyl(thick + .05, W * .7, seg(12));
    }
    k.pop();
  }

  function spokedWheel(R, W, m, thick) {                                    // frame: axle along y
    const kd = kind(m);
    if (MASONRY.has(kd) || kd === 'glass') {
      k.lathe([[thick, W / 2], [R * .3, W / 2], [R * .34, W / 2 - .03], [R * .8, W / 2 - .03], [R * .84, W / 2], [R - .03, W / 2], [R, W / 2 - .03], [R, -W / 2 + .03], [R - .03, -W / 2], [R * .84, -W / 2], [R * .8, -W / 2 + .03], [R * .34, -W / 2 + .03], [R * .3, -W / 2], [thick, -W / 2]], seg(28));
      k.mat = X.iron; k.push(); k.tube(thick + .05, thick * .7, W + .04, 4); k.pop();
      for (const q of [-1, 1]) for (let i = 0; i < 4; i++) { k.push().turnY(i * TAU / 4).move(0, q * W / 2, R * .57); k.mat = X.peg; k.box(.05, .02, R * .3, .008); k.pop(); }
      return;
    }
    if (kd === 'metal') {
      k.lathe([[R * .84, W * .3], [R * .84, -W * .3], [R * .9, -W * .5], [R - .015, -W * .5], [R, -W * .4], [R, W * .4], [R - .015, W * .5], [R * .9, W * .5], [R * .84, W * .3]], seg(34));
      k.lathe([[thick * .8, W * .5], [thick + .06, W * .5], [thick + .075, 0], [thick + .06, -W * .5], [thick * .8, -W * .5]], seg(16));
      for (let i = 0; i < 6; i++) { k.push().turnY(i * TAU / 6); k.sheet((p, q) => [Math.sin(q * Math.PI) * R * .1 + (p - .5) * (.09 - .035 * q), 0, thick + .04 + q * (R * .85 - thick - .04)], 1, 6, { thick: W * .22, pu: .1, pv: R }); k.pop(); }
      return;
    }
    // wood: felloes with visible joints, tapered spokes, an iron-bound nave
    const nf = R > .7 ? 8 : 6, sp = R > .7 ? 8 : 6;
    for (let i = 0; i < nf; i++) {
      k.push(); k.seed += .13 * i;
      k.lathe([[R * .84, W * .38], [R * .84, -W * .38], [R * .87, -W * .5], [R * .98, -W * .5], [R, -W * .42], [R, W * .42], [R * .98, W * .5], [R * .87, W * .5], [R * .84, W * .38]], Math.max(3, seg(4)), { a0: i * TAU / nf + .012, arc: TAU / nf - .024 });
      k.pop();
    }
    for (let i = 0; i < sp; i++) { k.push().turnY((i + .5) * TAU / sp); k.seed += i * .07; k.move(0, 0, (R * .86 + thick) / 2).turnX(Math.PI / 2).box(.065, R * .86 - thick, .05, .012, 1); k.pop(); }
    k.lathe([[thick * .8, W * .62], [thick + .05, W * .62], [thick + .085, W * .2], [thick + .085, -W * .2], [thick + .05, -W * .62], [thick * .8, -W * .62]], seg(14));
    k.mat = X.iron;
    for (const q of [-1, 1]) { k.push().move(0, q * W * .45, 0).tube(thick + .075, thick + .02, .035, seg(14)).pop(); }
    k.tube(R + .012, R - .004, W * .5, seg(34), .006);
  }

  function paddleWheel(C, a, R, W, rimMat, pm, thick) {
    const N = R > 1.7 ? 16 : R > 1.2 ? 12 : R > .7 ? 10 : 8, Ri = R * .72, wood = kind(rimMat) !== 'metal';
    k.at(C, a);
    const sides = W > .7 ? [-1, 1] : [0];
    k.mat = rimMat;
    for (const q of sides) {
      k.push().move(0, q * (W / 2 - .05), 0);
      for (let i = 0; i < N / 2; i++) {                                     // shroud, in overlapping boards
        k.push(); k.seed += i * .11; k.move(0, (i & 1) * .012, 0);
        k.lathe([[Ri, .035], [Ri, -.035], [R * .92, -.035], [R * .92, .035], [Ri, .035]], Math.max(3, seg(5)), { a0: i * TAU / (N / 2), arc: TAU / (N / 2) + .02 });
        k.pop();
      }
      const sp = R > 1 ? 8 : 6;
      for (let i = 0; i < sp; i++) { k.push().turnY(i * TAU / sp + .1); k.seed += i * .07; k.move(0, wood ? .045 : 0, (Ri + .06) / 2).turnX(Math.PI / 2).box(wood ? .1 : .05, Ri + .12, wood ? .055 : .025, .012, 1); k.pop(); }
      k.pop();
    }
    k.mat = X.peg;
    for (const q of sides) for (let i = 0; i < N; i++) { k.push().turnY((i + .5) * TAU / N).move(0, q * (W / 2 - .05) + (q || 1) * .045, Ri + (R * .92 - Ri) * .5); k.cyl(.02, .04, 5); k.pop(); }
    k.mat = rimMat;
    k.lathe([[thick * .7, W * .5], [thick + .07, W * .5], [thick + .1, W * .3], [thick + .1, -W * .3], [thick + .07, -W * .5], [thick * .7, -W * .5]], seg(14));
    k.mat = X.iron;
    for (const q of [-1, 1]) k.push().move(0, q * W * .42, 0).tube(thick + .105, thick, .05, seg(14)).pop();
    k.mat = pm;
    for (let i = 0; i < N; i++) {                                           // floats, raked a little into the water
      k.push().turnY(i * TAU / N); k.seed += i * .17;
      k.move(0, 0, R * .84).turnY(.12);
      if (kind(pm) === 'metal') k.sheet((p, q) => [-.05 * Math.cos((q - .5) * 3), (p - .5) * (W - .1), (q - .5) * R * .34], 2, 4, { thick: .02 });
      else { k.push().move(0, 0, R * .085).box(.035, W - .1, R * .16, .008, 1); k.pop(); k.seed += .5; k.push().move(.012, 0, -R * .08).box(.035, W - .1, R * .16, .008, 1); k.pop(); }
      k.pop();
    }
  }

  function sails(b, C, a, R, pm, thick, lead) {
    const front = b.hub.cells.length && lead.xyz[b.ax] <= 2 ? -1 : 1, N = R > 1.4 ? 4 : 6, cloth = kind(pm) === 'cloth' || kind(pm) === 'leather';
    const twist = (b.v >= 0 ? 1 : -1) * front;
    k.at(add(C, a, front * .12), a);
    k.mat = X.plank; k.lathe([[thick * .7, .17], [thick + .1, .17], [thick + .13, .1], [thick + .13, -.1], [thick + .1, -.17], [thick * .7, -.17]], seg(12));
    k.mat = X.iron; k.push().move(0, front * .17, 0); front > 0 ? k.lathe([[.09, 0], [.07, .1], [0, .16]], seg(10)) : k.lathe([[0, -.16], [.07, -.1], [.09, 0]], seg(10)); k.pop();
    for (let i = 0; i < N; i++) {
      k.push().turnY(i * TAU / N);
      k.mat = X.plank; k.seed += .21 * i;
      k.push().move(0, front * .04, R * .5).turnX(Math.PI / 2).box(.075, R, .075, .015, 1).pop();
      const w0 = R * .30, r0 = R * .24, r1 = R * .985, tw = .34;
      const surf = (p, q) => { const x = -.02 + p * w0 * (1 - .1 * q), bel = cloth ? .06 * Math.sin(p * Math.PI) * Math.sin(q * Math.PI) * R * .6 : 0; return [x * twist, front * .04 - x * tw * (1.25 - q * .6) * front - bel * front, r0 + q * (r1 - r0)]; };
      k.mat = X.plank;                                                      // lattice behind the cloth
      const bars = 5;
      for (let j = 0; j <= bars; j++) { const q = j / bars, p0 = surf(0, q), p1 = surf(1.02, q); k.bar(k.p(p0[0], p0[1] + front * .02, p0[2]), k.p(p1[0], p1[1] + front * .02, p1[2]), .022, .022, .004); }
      for (const p of [.5, 1]) { const p0 = surf(p, 0), p1 = surf(p, 1); k.bar(k.p(p0[0], p0[1] + front * .03, p0[2]), k.p(p1[0], p1[1] + front * .03, p1[2]), .02, .02, .004); }
      k.mat = pm; k.heat = 1; k.sheet(surf, 5, 8, { thick: .014, pu: w0, pv: r1 - r0 }); k.heat = 0;
      k.pop();
    }
    k.at(C, a);
    emitters.push({ kind: 'wind', at: add(C, a, front * 1.6), dir: mul(a, -front), size: R, body: 0 });
  }

  function vanes(C, a, R, W, pm, thick) {                                    // upright axle: curved cloths that catch wind on one side
    k.at(C, a); const H = Math.max(.7, W);
    for (let i = 0; i < 4; i++) {
      k.push().turnY(i * TAU / 4); k.mat = X.plank;
      for (const q of [-1, 1]) k.push().move(0, q * H * .46, R * .5).turnX(Math.PI / 2).box(.05, R, .05, .01, 1).pop();
      k.push().move(0, 0, R * .97).cyl(.022, H, 6).pop();
      k.mat = pm; k.heat = 1; k.sheet((p, q) => [Math.sin(q * Math.PI) * R * .26, (p - .5) * H * .9, R * .22 + q * R * .74], 3, 7, { thick: .015, pu: H, pv: R }); k.heat = 0;
      k.pop();
    }
    k.mat = X.plank; k.cyl(thick + .05, H * .3, seg(12));
    emitters.push({ kind: 'wind', at: add(C, [-1.6, 0, 0]), dir: [1, 0, 0], size: R, body: 0 });
  }

  function gearRing(r, N, T, m, thick, { lantern = false, bevel = null } = {}) {   // frame: axle along y, a tooth at angle 0
    const pitch = TAU * r / N, h = Math.min(.075, pitch * .42), wood = wooden(m), W = T;
    if (bevel) {
      const { taper, side } = bevel;                                        // +y side is the small end when side > 0
      k.push(); if (side < 0) { k.turnX(Math.PI); k.turnY(0); }
      const flip = side < 0 ? -1 : 1, ph = side < 0 ? Math.PI : 0;
      const n = N * 4, prof = i => { const t = Math.floor(i / 4), j = i % 4, a = (t + [-.30, -.17, .17, .30][j]) * TAU / N; return [j === 1 || j === 2 ? r + h : r - h, ph + flip * a]; };
      k.plateau(n, flip > 0 ? prof : i => prof(n - 1 - i), Math.max(thick, r * .55), W, { taper });
      k.lathe([[thick * .7, W * .5], [r * .6, W * .5 * taper], [r * .6, -W * .3], [thick + .05, -W * .5], [thick * .7, -W * .5]], seg(16));
      k.pop(); return;
    }
    if (lantern && wood) {                                                  // two discs and round staves
      for (const q of [-1, 1]) k.push().move(0, q * W * .5, 0).cyl(r + pitch * .3 + .02, .045, seg(18)).pop();
      k.mat = X.peg;
      for (let i = 0; i < N; i++) k.push().turnY(i * TAU / N).move(0, 0, r).cyl(Math.min(.035, pitch * .25), W, 6).pop();
      return;
    }
    if (wood) {                                                             // a turned rim with pegs driven in
      const Ro = r - h * .9, Ri = Math.max(thick + .03, r > .3 ? r * .7 : 0);
      if (Ri > thick + .06) {
        k.lathe([[Ri, W * .5], [Ri, -W * .5], [Ro - .012, -W * .5], [Ro, -W * .5 + .012], [Ro, W * .5 - .012], [Ro - .012, W * .5], [Ri, W * .5]], seg(26));
        for (let i = 0; i < 2; i++) for (const q of [-1, 1]) { k.push().turnY(i * TAU / 4 + .3); k.seed += .2; k.move(q * (thick + .035), (i ? .022 : -.022), 0).turnX(Math.PI / 2).box(.06, Ri * 2 + .06, .045, .01, 1); k.pop(); }
        k.cyl(thick + .06, W * 1.15, seg(12));
      } else k.lathe([[thick * .7, W * .5], [Ro - .01, W * .5], [Ro, W * .5 - .01], [Ro, -W * .5 + .01], [Ro - .01, -W * .5], [thick * .7, -W * .5]], seg(22));
      k.mat = X.peg;
      const tw = pitch * .40;
      for (let i = 0; i < N; i++) { k.push().turnY(i * TAU / N); k.seed = i * .37; k.move(0, 0, r - h * .1); k.box(tw, W * .72, h * 2, tw * .25, 2); k.pop(); }
      return;
    }
    // cut metal teeth
    const n = N * 4, solidWeb = r < .24, ri = solidWeb ? thick * .8 : r * .74;
    k.plateau(n, i => { const t = Math.floor(i / 4), j = i % 4; return [j === 1 || j === 2 ? r + h : r - h, (t + [-.31, -.16, .16, .31][j]) * TAU / N]; }, ri, W * .8);
    if (!solidWeb) {
      for (let i = 0; i < 5; i++) { k.push().turnY(i * TAU / 5 + .2); k.sheet((p, q) => [(p - .5) * (.1 - .04 * q), 0, thick + .03 + q * (ri - thick)], 1, 2, { thick: W * .3 }); k.pop(); }
      k.lathe([[thick * .8, W * .55], [thick + .045, W * .55], [thick + .06, W * .3], [thick + .06, -W * .3], [thick + .045, -W * .55], [thick * .8, -W * .55]], seg(16));
    }
  }
  function gearCell(c, at, a, thick) {
    for (const g of c.rings) { k.push().at(add(at, a, g.lane * .3), a); tint(c); gearRing(g.r, g.N, .2, c.mat, thick, { lantern: c.part === 'pinion' && g.r < .4 }); k.pop(); }
    if (!c.rings.length && !c.bevel) { k.push().at(at, a); tint(c); const r = c.part === 'gear' ? .45 : .17; gearRing(r, c.part === 'gear' ? 24 : 9, .2, c.mat, thick, { lantern: c.part === 'pinion' }); k.pop(); }
  }
  function bevelCell(c, at, a, thick) {
    const g = c.bevel, s = g.side ? dot(g.side, a) : -1, T = Math.min(.15, g.off * .5), taper = 1 - T / Math.max(g.off, T * 1.4) * .8;
    // the wide end sits g.off away from where the axles cross
    const centre = g.own ? add(at, a, s * (1 - g.off - T * .4)) : add(at, a, -s * (g.off + T * .1));
    k.push().at(centre, a); tint(c); if (g.extra) k.mat = iron(c.mat);
    const small = g.own ? s : s;
    gearRing(g.r, g.N, T, k.mat, thick, { bevel: { taper, side: g.own ? small : s } }); k.pop();
  }

  function millstone(b, c, at, a) {
    const open = freeAround(c);
    if (b.ax === 1) {
      const R = open ? .66 : .47, y = c.at[1] - .5;
      k.push(); k.body = 0; k.at([at[0], y, at[2]], a);
      const bed = c.y ? .1 : .16;
      if (kind(c.mat) !== 'wood') k.lathe([[.06, bed + .2], [R + .015, bed + .2], [R + .05, bed + .17], [R + .05, bed], [0, bed]], seg(26), { wob: .008 }); else k.push().move(0, bed + .1, 0).cyl(R + .04, .2, seg(24)).pop();
      if (c.y) { k.mat = X.plank; for (const q of [-1, 1]) k.push().move(q * R * .6, bed - .06, 0).box(.12, .12, R * 2.1, .02).pop(); k.push().move(0, bed - .06, 0).box(R * 2.1, .08, .12, .02).pop(); }
      k.mat = X.plank; k.push().move(0, bed * .5, 0); if (!c.y) k.tube(R + .2, R + .02, bed, seg(24)); k.pop();
      k.mat = X.flour; k.seed = c.k; k.lathe([[R + .05, bed + .05], [R + .1, bed + .02], [R + .17, bed]], seg(26), { wob: .02 });
      k.pop();
      tint(c); k.push().at([at[0], y + bed + .345, at[2]], a);
      k.lathe([[.1, .1], [.13, .12], [R - .05, .1], [R, .06], [R + .005, -.11], [.1, -.11], [.1, .1]], seg(28), { wob: .008 });
      k.mat = X.iron; k.push().move(0, -.03, 0).tube(R + .018, R - .01, .05, seg(28), .006).pop();
      k.push().move(0, .125, 0).box(.32, .03, .06, .008).pop(); k.push().move(0, .125, 0).box(.06, .03, .32, .008).pop();
      k.mat = c.mat; k.seed += .5;
      for (let i = 0; i < 8; i++) { k.push().turnY(i * TAU / 8).move(.05, .108, R * .6).turnY(.25).box(.035, .022, R * .5, .006); k.pop(); }
      k.pop();
      emitters.push({ kind: does.crush || does.spin ? 'flour' : 'dust', at: [at[0], y + bed + .22, at[2]], dir: UP, size: R + .06, body: b.k, ring: true, v: b.v });
      stations.push({ kind: 'tend', cell: c, at: [at[0], 0, at[2]], reach: R + .55, h: y + bed + .4, pour: true });
    } else {
      const R = Math.min(open ? .72 : .47, at[1] - .02), W = .3;
      k.push().at(at, a); tint(c);
      k.lathe([[.07, W / 2], [R - .05, W / 2], [R, W / 2 - .05], [R + .004, 0], [R, -W / 2 + .05], [R - .05, -W / 2], [.07, -W / 2]], seg(28), { wob: .006 });
      k.mat = X.iron; for (const q of [-1, 1]) { k.push().move(0, q * (W / 2 + .012), 0).box(.24, .03, .24, .008).pop(); for (let i = 0; i < 4; i++) k.push().turnY(i * TAU / 4 + .39).move(0, q * (W / 2 + .006), R * .55).box(.03, .014, R * .55, .004).pop(); }
      k.pop();
      const f = b.ax === 0 ? [0, 0, 1] : [1, 0, 0], y0 = at[1] - R;
      k.push(); k.body = 0;
      if (does.spin > does.crush) {                                         // fibre on a distaff, thread on a bobbin
        spinner(c, at, a, f, R);
      } else if (y0 < 1.05) {
        k.mat = X.plank; for (const q of [-1, 1]) k.push().at(add([at[0], y0 + .04, at[2]], a, q * (W / 2 + .07)), UP, f).box(R * 2.3, .24, .05, .012).pop();
        k.push().at([at[0], y0 - .02, at[2]], UP, f).box(R * 2.3, .05, W + .18, .012).pop();
        for (const q of [-1, 1]) k.push().at(add([at[0], y0 + .04, at[2]], f, q * R * 1.13), UP, f).box(.05, .24, W + .18, .012).pop();
        if (y0 > .15) for (const p of [-1, 1]) for (const q of [-1, 1]) { const o = add(add([at[0], 0, at[2]], f, p * R * .95), a, q * W * .5); k.bar(o, add(o, UP, y0 - .03), .07); }
        k.mat = does.crush ? X.flour : X.ash; k.push().at(add([at[0], y0 + .05, at[2]], f, R * .5), UP, f).lump(R * .42, .1, W * .45, .2, 8, 4).pop();
        k.push().at(add([at[0], y0 + .05, at[2]], f, -R * .55), UP, f).lump(R * .36, .08, W * .45, .2, 8, 4).pop();
        emitters.push({ kind: does.crush ? 'flour' : 'dust', at: [at[0], y0 + .1, at[2]], dir: UP, size: .22, body: b.k, v: b.v });
      }
      k.pop();
      stations.push({ kind: 'tend', cell: c, at: [at[0], 0, at[2]], reach: .75, h: at[1], side: a, pour: true });
    }
  }
  function spinner(c, at, a, f, R) {
    const p = add([at[0], 0, at[2]], f, R + .5);
    k.mat = X.plank; k.bar(p, add(p, UP, 1.35), .06); k.push().at(add(p, UP, .03), UP, f).box(.5, .06, .12, .015).pop(); k.push().at(add(p, UP, .03), UP, a).box(.5, .06, .12, .015).pop();
    k.mat = X.canvas; k.push().at(add(p, UP, 1.45), UP).lump(.15, .27, .15, .22, 9, 7).pop();
    k.mat = X.rope; k.hose([add(p, UP, 1.25), add(add(at, f, R * .3), a, .22)], .008, 4);
    k.body = c.body.k; k.mat = X.canvas; k.push().at(add(at, a, .24), a).lathe([[.04, -.08], [.13, -.05], [.15, 0], [.13, .05], [.04, .08]], seg(14)).pop();
  }

  function sawDisc(b, c, at, a, thick) {
    const R = Math.min(freeAround(c) ? .62 : .47, b.ax === 1 ? 9 : at[1] - .04), N = Math.round(R * 44), m = c.mat, s = b.v < 0 ? -1 : 1;
    k.push().at(at, a);
    k.plateau(N * 2, i => { const t = Math.floor(i / 2), h = i & 1; return s > 0 ? [h ? R + .035 : R - .03, (t + (h ? .9 : 0)) * TAU / N] : [h ? R - .03 : R + .035, (t + (h ? 1 : .1)) * TAU / N]; }, thick, .02);
    k.mat = iron(m); for (const q of [-1, 1]) k.push().move(0, q * .02, 0).cyl(thick + .07, .03, seg(14)).pop();
    for (let i = 0; i < 4; i++) k.push().turnY(i * TAU / 4).move(0, 0, R * .6).tube(.05, .03, .024, 8).pop();
    k.pop();
    if (b.ax === 1) { emitters.push({ kind: 'chips', at, dir: UP, size: R, body: b.k, v: b.v, ring: true }); return; }
    const f = b.ax === 0 ? [0, 0, 1] : [1, 0, 0], d = f.map(x => Math.round(x));
    const side = !near(c, d) ? 1 : !near(c, mul(d, -1)) ? -1 : 0;
    if (!side) return;
    k.push(); k.body = newBody(Motions.slide(mul(f, -side), T => .28 * (.5 - .5 * Math.cos(T * .16))));
    k.mat = X.log; const y = at[1] + .04;
    k.hose([add([at[0], y, at[2]], f, side * (R * .55)), add([at[0], y, at[2]], f, side * (R + 1.5))], .16, seg(12));
    k.body = 0; k.mat = X.plank;
    for (const s2 of [R + .2, R + 1.1]) { const o = add([at[0], 0, at[2]], f, side * s2); k.bar(add(o, a, -.28), add(add(o, UP, y - .13), a, .1), .06); k.bar(add(o, a, .28), add(add(o, UP, y - .13), a, -.1), .06); k.bar(add(add(o, UP, y - .2), a, -.2), add(add(o, UP, y - .2), a, .2), .07); }
    k.pop();
    emitters.push({ kind: 'chips', at: add(at, f, side * R * .8), dir: add(mul(UP, -s * side * Math.sign(b.ax === 0 ? -1 : 1)), f, side * .4), size: .05, body: b.k, v: b.v });
    stations.push({ kind: 'tend', cell: c, at: add([at[0], 0, at[2]], f, side * (R + 1.1)), reach: .7, h: y, side: a });
  }

  function drum(b, c, at, a) {
    const R = .24;
    k.push().at(at, a);
    k.cyl(R, 1, seg(18), { c: .005 });
    const before = near(c, mul(a, -1))?.part === 'drum', after = near(c, a)?.part === 'drum';
    for (const [q, no] of [[-1, before], [1, after]]) if (!no) { k.push().move(0, q * .46, 0); k.lathe([[.04, .035], [.36, .035], [.38, .02], [.38, -.02], [.36, -.035], [.04, -.035]], seg(24)); k.mat = X.iron; k.tube(.392, .372, .03, seg(24), .005); k.mat = c.mat; for (let i = 0; i < 4; i++) k.push().turnY(i * TAU / 4).move(0, q * .042, .22).box(.05, .02, .24, .006).pop(); k.pop(); }
    k.mat = X.rope; const turns = 11, prof = [];
    for (let i = 0; i <= turns * 4; i++) { const y = -.38 + .76 * i / (turns * 4); prof.push([R + .012 + .026 * Math.abs(Math.sin(i / 4 * Math.PI)), y]); }
    k.lathe(prof, seg(18)); k.pop();
    if (before) return;                                                     // one rope per drum however long
    const f0 = b.ax === 0 ? [0, 0, 1] : b.ax === 2 ? [1, 0, 0] : [0, 0, 1];
    const room = s => cells.filter(n => dot(sub(n.at, at), f0) * s > .3 && Math.abs(dot(sub(n.at, at), b.ax === 1 ? [1, 0, 0] : a)) < .7).length;
    const f = mul(f0, room(1) <= room(-1) ? 1 : -1), D = 7.2, up = b.ax === 1 ? cross(f, UP) : UP, r = R + .03;
    // endless rope: out along one side of the drum, round a post far away, back along the other
    const turn = Math.sign(dot(cross(a, up), f)) * Math.sign(b.v || 1);      // which way the top of the drum moves
    const top = add(at, up, r), low = add(at, up, -r), end = add([at[0], Math.max(.55, Math.min(1.5, at[1])), at[2]], f, D);
    k.push(); k.body = 0; k.mat = X.rope; k.block = c.k + 1;
    const pr = .2, eT = add(end, up, pr), eL = add(end, up, -pr);
    k.hose([top, eT], .02, 5, { ends: false }); k.hose([low, eL], .02, 5, { ends: false });
    k.hose(Array.from({ length: 9 }, (_, i) => { const t = Math.PI * i / 8; return add(add(end, up, Math.cos(t) * pr), f, Math.sin(t) * pr); }), .02, 5, { ends: false });
    k.mat = X.plank;
    const side = b.ax === 1 ? UP : a;
    k.bar(add([end[0], 0, end[2]], side, b.ax === 1 ? 0 : .12), add([end[0], end[1] + .35, end[2]], side, b.ax === 1 ? 0 : .12), .12);
    if (b.ax !== 1) k.bar([end[0] - a[0] * .12, 0, end[2] - a[2] * .12], [end[0] - a[0] * .12, end[1] + .35, end[2] - a[2] * .12], .12);
    k.bar(add([end[0], 0, end[2]], f, .8), add(end, UP, .1), .08);
    k.body = newBody(Motions.turn(end, b.ax === 1 ? UP : a, T => b.v * r / pr * T)); k.mat = X.peg;
    k.push().at(end, b.ax === 1 ? UP : a).lathe([[.02, .05], [pr + .03, .05], [pr - .01, 0], [pr + .03, -.05], [.02, -.05]], seg(18)); for (let i = 0; i < 3; i++) { k.mat = X.iron; k.push().turnY(i * TAU / 3).move(0, .055, pr * .5).box(.03, .015, pr * .7, .004).pop(); } k.pop();
    const path = turn > 0 ? [eL, low] : [eT, top], n = 3;
    if (Math.abs(b.v) > .01) for (let i = 0; i < n; i++) {
      k.body = newBody(Motions.ride(path, T => Math.abs(b.v) * r * T, i / n));
      if (!k.body) break;
      load(path[0][1], f, does.cut > 0 ? 1 : i);
    }
    k.pop();
    stations.push({ kind: 'tend', cell: c, at: add([at[0], 0, at[2]], f, D * .82), reach: .8, h: .9, side: b.ax === 1 ? up : a, haul: true });
  }
  function load(h, f, i) {                                                   // origin rides the rope, h above ground
    k.o = [0, 0, 0]; k.push(); k.mat = X.rope;
    if (h > 1.15) { k.hose([[0, 0, 0], [0, -.3, 0]], .012, 4); k.mat = X.canvas; k.seed = i; k.push().at([0, -.62, 0], UP, f).lathe([[0, -.24], [.13, -.23], [.2, -.12], [.2, .02], [.13, .16], [.05, .22], [.05, .25], [.09, .31], [0, .3]], 11, { wob: .05 }).pop(); k.mat = X.rope; k.push().at([0, -.385, 0], UP).torus(.055, .014, 10, 5).pop(); }
    else {
      k.hose([[0, 0, 0], add([0, .22 - h, 0], f, .3)], .012, 4);
      const q = p => add(add([0, .14 - h, 0], f, .75), p);
      k.mat = X.plank; k.push().at(q([0, 0, 0]), UP, f).box(.9, .05, .5, .012).pop();
      for (const s of [-1, 1]) k.push().at(q(add([0, -.07, 0], cross(f, UP), s * .2)), UP, f).box(1.05, .07, .07, .02).pop();
      for (let j = 0; j < 4; j++) { k.seed = j + i; k.mat = i % 3 === 1 ? X.log : X.canvas; const o = q(add(add([0, .14, 0], f, (j % 2 - .5) * .4), cross(f, UP), (j > 1 ? .5 : -.5) * .24)); if (i % 3 === 1) { if (j < 3) { const g = add(add(q([0, 0, 0]), UP, j === 2 ? .26 : .11), cross(f, UP), j === 2 ? 0 : (j - .5) * .22); k.hose([add(g, f, -.5), add(g, f, .5)], .1, 9); } } else k.push().at(o, UP, f).lump(.19, .14, .14, .12, 8, 5).pop(); }
    }
    k.pop();
  }

  function axleGrip(b, c, at, a, thick) {
    const out = mul(c.reach, -1), R = b.ax === 1 && c.y === 0 ? .3 : .34, m = c.mat, [u] = basis(a);
    const vertical = b.ax === 1, capstan = vertical && freeAround(c) && (design.crew || 0) >= 2 && c.y === 1;
    if (capstan) {
      const L = 1.35; k.push().at(at, a); k.mat = X.plank;
      k.cyl(thick + .09, .34, seg(12)); k.mat = m;
      for (let i = 0; i < 2; i++) { k.push().turnY(i * TAU / 4).turnX(Math.PI / 2).cyl(.04, L * 2, 8).pop(); }
      k.pop();
      for (let i = 0; i < 4; i++) stations.push({ kind: 'capstan', cell: c, body: b, centre: at, r: L * .86, phase: i * TAU / 4, h: at[1] });
      return;
    }
    const s0 = add(at, c.reach, .12), arm = add(s0, u, R), tip = add(arm, out, .42);
    k.push(); k.mat = iron(m); k.push().at(s0, a).cyl(thick + .045, .12, seg(12)).pop();
    k.mat = m; k.bar(add(s0, u, -.09), add(arm, u, .05), .075, .055, .015, a);
    k.mat = X.peg; k.hose([add(arm, out, -.03), tip], .024, 8); k.push().at(add(arm, out, .22), a).cyl(.034, .3, 10).pop();
    k.pop();
    const [, w] = basis(a);
    stations.push({ kind: 'crank', cell: c, body: b, centre: add(s0, out, .24), r: R, u, w, vertical, side: a });
  }

  function screw(b, c0, c1, on, mid, a) {
    const s0 = mid(c0) - .48, s1 = mid(c1) + .46, mode = does.lift > 0 || drive.wind, sg = b.v < 0 ? 1 : -1, m = c0.mat;
    k.push(); tint(c0); k.body = b.k; k.at(on(0), a);
    k.helix(.05, .235, .42 * sg, s0, s1, .028, seg(16));
    k.body = 0; k.mat = X.plank;
    const C = on(0), n = 12;
    for (let i = 0; i < n; i++) if (i < 8) {                                 // staves, open on one side to show the flight
      const t = (i / n) * TAU + 2.2; k.push().turnY(t).move(0, (s0 + s1) / 2, .272); k.seed += i * .1; k.box(.135, s1 - s0, .03, .006, 1); k.pop();
    }
    k.mat = X.iron;
    for (let s = s0 + .12; s < s1; s += .52) { k.push().move(0, s, 0).tube(.305, .285, .045, seg(20), .006).pop(); }
    if (b.ax === 1) {
      const y1 = C[1] + s1, fluid = mode ? X.water : X.flour;
      if (c0.y === 0) { k.mat = X.plank; k.at([C[0], 0, C[2]], UP); k.tube(.46, .42, .5, seg(16)); k.mat = X.iron; k.push().move(0, .14, 0).tube(.47, .45, .04, seg(20), .005).pop(); k.mat = fluid; k.push().move(0, .18, 0).lathe([[0, .01], [.42, 0]], seg(16)).pop(); }
      // spout towards a neighbour that can take it, else outwards
      const top = c1, d = DIRS.find(d => !d[1] && FLUID.has(near(top, d)?.part)) || DIRS.find(d => !d[1] && !near(top, d)) || [1, 0, 0], met = near(top, d);
      k.push(); k.mat = X.plank; const o = [C[0], y1 - .12, C[2]], L = met ? .55 : 1.0;
      const lat = cross(d, UP), dn = [0, -.12, 0];
      k.bar(add(o, d, .2), add(add(o, d, L), dn), .24, .03, .008, lat); for (const q of [-1, 1]) k.bar(add(add(o, d, .2), add(mul(lat, q * .12), UP, .05)), add(add(add(o, d, L), dn), add(mul(lat, q * .12), UP, .05)), .025, .12, .006, lat);
      k.mat = fluid; flow([add(add(o, d, .2), UP, .035), add(add(add(o, d, L), dn), UP, .035)], .2, lat, 1.2);
      if (!met) {
        const e = add(add(o, d, L), dn), yb = .32;
        if (mode) { const pts = []; for (let i = 0; i <= 6; i++) { const t = i / 6; pts.push([e[0] + d[0] * .32 * t, e[1] + .03 + (yb - e[1]) * t * t, e[2] + d[2] * .32 * t]); } flow(pts, .16, lat, 2.4); emitters.push({ kind: 'splash', at: [e[0] + d[0] * .32, yb, e[2] + d[2] * .32], dir: UP, size: .12, body: b.k, v: b.v }); }
        trough([e[0] + d[0] * .5, 0, e[2] + d[2] * .5], lat, fluid);
      }
      k.pop();
    }
    k.pop();
  }
  function trough(o, along, fluid) {
    k.push(); k.mat = X.plank; k.at(o, UP, along); const L = 1.5, W = .5, H = .36;
    for (const q of [-1, 1]) { k.push().move(0, H / 2 + .04, q * W / 2).box(L, H, .05, .012).pop(); k.push().move(q * (L / 2 - .02), H / 2 + .04, 0).box(.05, H, W, .012).pop(); }
    k.push().move(0, .06, 0).box(L, .05, W, .012).pop();
    k.mat = fluid; k.push().move(0, H - .06, 0); k.sheet((p, q) => [(p - .5) * (L - .06), 0, (q - .5) * (W - .05)], 4, 2, { thick: .001, pu: W, pv: L }); k.pop();
    k.pop();
  }
  /** A ribbon of moving water along points; pat.y runs with the stream so the shader can scroll it. */
  function flow(pts, W, lat, speed) {
    let s = 0; const v = [];
    k.push(); k.o = [0, 0, 0]; k.X = [1, 0, 0]; k.Y = [0, 1, 0]; k.Z = [0, 0, 1]; k.seed = 0;
    for (let i = 0; i < pts.length; i++) {
      if (i) s += len(sub(pts[i], pts[i - 1]));
      const t = unit(sub(pts[Math.min(pts.length - 1, i + 1)], pts[Math.max(0, i - 1)]));
      let n = cross(lat, t); if (n[1] < 0 || (Math.abs(n[1]) < .2 && dot(n, sub(pts[pts.length - 1], pts[0])) < 0)) n = mul(n, -1);
      v.push([-1, 0, 1].map(q => { const p = add(pts[i], lat, q * W / 2); return k.v(p[0], p[1], p[2], n[0], n[1], n[2], q * W / 2, s, speed, speed / 6); }));
      if (i) { k.quad(v[i - 1][0], v[i - 1][1], v[i][1], v[i][0]); k.quad(v[i - 1][1], v[i - 1][2], v[i][2], v[i][1]); }
    }
    k.pop();
  }

  // belts between axles running side by side
  for (const b of bodies) for (const e of b.edges) if (e.kind === 'belt' && e.a.body === b) {
    const a = AXES[b.ax], p = e.a.at, q = e.b.at, d = unit(sub(q, p)), n = cross(a, d), r = .17, pts = [];
    for (const [c, bb] of [[p, e.a], [q, e.b]]) { k.push(); k.body = bb.body.k; k.block = bb.k + 1; k.mat = X.peg; k.seed = bb.i; k.at(c, a).cyl(r - .008, .16, seg(18)); k.mat = X.iron; for (let i = 0; i < 3; i++) k.push().turnY(i * TAU / 3).move(0, .084, r * .55).box(.04, .012, .08, .003).pop(); k.pop(); }
    for (let i = 0; i <= 8; i++) { const t = Math.PI * i / 8 + Math.PI / 2; pts.push(add(add(p, n, Math.sin(t) * r), d, Math.cos(t) * r)); }
    for (let i = 0; i <= 8; i++) { const t = Math.PI * i / 8 - Math.PI / 2; pts.push(add(add(q, n, Math.sin(t) * r), d, Math.cos(t) * r)); }
    pts.push(pts[0]);
    k.push(); k.body = 0; k.mat = X.leather; k.block = e.a.k + 1;
    for (let i = 1; i < pts.length; i++) k.bar(pts[i - 1], pts[i], .1, .014, .003, a);
    k.pop();
  }

  // ================================================ cranks and sliders ============================================
  const cranks = cells.filter(c => c.part === 'crank');
  const groups = new Map();
  for (const c of cranks) { const g = groups.get(c.axle) || groups.set(c.axle, []).get(c.axle); c.turnOff = 0; g.push(c); }
  for (const g of groups.values()) g.forEach((c, i) => { c.turnOff = i * TAU / g.length; });
  for (const c of cranks) { yield;
    if (!c.axle) continue;
    const b = c.axle, a = AXES[b.ax], [u, w] = basis(a), C = c.centre, m = iron(c.mat), th = c.turnOff;
    c.pin = new Pin(C, a, u, w, CRANK_R, T => b.angle(T) + th);
    const dir = add(mul(u, Math.cos(th)), w, Math.sin(th));
    k.push(); tint(c); k.mat = kind(c.mat) === 'wood' ? c.mat : m; k.body = b.k;
    const wood = k.mat === c.mat && kind(c.mat) === 'wood';
    for (const q of [-1, 1]) {
      const o = add(C, a, q * .13);
      k.bar(add(o, dir, -.12), add(o, dir, CRANK_R + .07), wood ? .13 : .1, .06, .018, cross(a, dir));
      if (!wood) k.push().at(add(o, dir, -.13), a).cyl(.12, .058, seg(14)).pop();
    }
    k.mat = X.iron; k.push().at(add(C, dir, CRANK_R), a).cyl(.034, .34, 10).pop();
    k.pop();
  }

  for (const s of sliders) { yield;
    const c = s.c, u = s.u;
    if (s.how === 'rod') {
      const b = s.crank.axle, C = s.crank.centre, D = Math.abs(dot(sub(c.at, C), s.e)), L = Math.max(.42, D - (c.part === 'piston' ? .02 : .26)), pin = s.crank.pin;
      s.disp = T => slideAt(pin, s.e, L, T) - L; s.sense = dot(u, s.e); s.wrist = add(C, s.e, L);
      const ang = angleOf(s.e, b.ax);
      s.beat = T => frac(((b.angle(T) + s.crank.turnOff - ang) * Math.sign(b.v || 1)) / TAU + (dot(c.dir, s.e) < 0 ? .5 : 0));
      s.v = Math.abs(b.v);
      s.k = newBody(Motions.slide(s.e, s.disp));
      k.push(); tint(s.crank); k.body = newBody(Motions.rod(pin, s.e, L));    // the rod itself
      k.mat = kind(s.crank.mat) === 'metal' ? s.crank.mat : X.plank;
      const a = AXES[b.ax];
      k.bar(add(C, s.e, .05), add(C, s.e, L - .03), .075, .06, .014, a);
      k.mat = X.iron; k.push().at(C, a).tube(.068, .036, .1, seg(12)).pop(); k.push().at(add(C, s.e, L), a).tube(.056, .02, .1, seg(12)).pop();
      k.pop();
    } else if (s.how === 'yoke') {
      const b = s.crank.axle, pin = s.crank.pin, C = s.crank.centre, a = AXES[b.ax];
      s.disp = T => { const p = pin.at(T); return dot(sub(p, C), u); };
      const ang = angleOf(u, b.ax); s.beat = T => frac((b.angle(T) + s.crank.turnOff - ang) * Math.sign(b.v || 1) / TAU); s.v = Math.abs(b.v);
      s.k = newBody(Motions.slide(u, s.disp));
      k.push(); tint(s.crank); k.body = s.k; k.mat = kind(s.crank.mat) === 'metal' ? s.crank.mat : X.plank;
      const o = add(C, a, .21), h = CRANK_R + .1;                            // slotted yoke the pin slides in
      for (const q of [-1, 1]) k.bar(add(add(o, u, q * .055), s.e, -h), add(add(o, u, q * .055), s.e, h), .045, .05, .01, u);
      for (const q of [-1, 1]) k.bar(add(add(o, s.e, q * h), u, -.08), add(add(o, s.e, q * h), u, .08), .05, .05, .01);
      k.bar(add(o, s.e, h), add(add(c.at, a, .21), s.e, .04), .06, .05, .012); k.bar(add(c.at, a, .24), c.at, .07, .07, .012);
      k.pop();
    } else if (s.how === 'swash') {
      const b = s.crank.axle; s.disp = T => CRANK_R * Math.sin(b.angle(T)); s.v = Math.abs(b.v); s.beat = T => frac(b.angle(T) * Math.sign(b.v || 1) / TAU - .25); s.k = newBody(Motions.slide(u, s.disp));
    } else if (s.how === 'stiff') {
      const f = s.from.slide; Object.assign(s, { disp: f.disp, beat: dot(c.dir, f.u) < 0 ? T => frac(f.beat(T) + .5) : f.beat, v: f.v });
      s.k = c.part === 'handle' ? newBody(Motions.slide(f.how === 'rod' ? f.e : f.u, s.disp)) : f.k; s.u = f.how === 'rod' ? f.e : f.u;
      k.push(); tint(c); k.body = f.k; k.mat = X.plank; const p = add(s.from.at, sub(c.at, s.from.at), .2); k.bar(p, add(s.from.at, sub(c.at, s.from.at), .85), .07, .07, .015); k.pop();
    } else if (s.how === 'bell') {
      const f = s.from.slide, e = sub(c.at, s.from.at), g = dot(f.how === 'rod' ? f.e : f.u, e);
      const d1 = T => f.disp(T) * (g || 1);
      s.disp = T => -d1(T); s.beat = T => frac(f.beat(T) + .5); s.v = f.v; s.k = newBody(Motions.slide(u, s.disp));
      const Q = add(add(c.at, e, -.3), u, -.3), n = cross(e, u), arm = .3;
      k.push(); tint(c); k.mat = X.iron; k.body = newBody(Motions.turn(Q, n, T => -Math.asin(Math.max(-.95, Math.min(.95, d1(T) / arm)))));
      k.bar(Q, add(Q, u, arm + .04), .06, .06, .012); k.bar(Q, add(Q, e, arm + .04), .06, .06, .012); k.push().at(Q, n).cyl(.055, .14, 10).pop();
      k.body = f.k; k.bar(add(s.from.at, e, .1), add(add(Q, u, arm), n, .07), .05, .05, .01);
      k.body = 0; k.mat = X.plank; k.bar([Q[0] + n[0] * .13, 0, Q[2] + n[2] * .13], add(Q, n, .13), .09);
      k.pop();
    } else if (s.how === 'cam') {
      const b = s.body, to = sub(c.at, s.by.at), ph = Math.abs(dot(to, AXES[b.ax])) > .5 ? 0 : angleOf(unit(to), b.ax), A = .3, sg = Math.sign(b.v || 1);
      const x = T => (b.angle(T) - ph) * sg / TAU + .36;
      s.disp = T => -A * lift(x(T)); s.beat = T => frac(x(T) - .86); s.v = Math.abs(b.v); s.k = newBody(Motions.slide(u, s.disp)); s.top = true;
      k.push(); tint(c); k.mat = X.iron; k.body = b.k; const a = AXES[b.ax], [bu] = basis(a);
      k.bar(s.by.at, add(s.by.at, bu, .5), .14, .16, .03, a);
      k.body = s.k; k.bar(add(c.at, u, -.3), add(add(c.at, u, -.3), mul(to, -1), .55), .1, .07, .02); k.pop();
    } else {
      const v = (s.w || 0) * pace, A = .17;
      s.disp = T => A * Math.sin(v * T); s.beat = T => frac(v * T / TAU - .25); s.v = Math.abs(v); s.k = newBody(v ? Motions.slide(u, s.disp) : Motions.still());
    }
    if (s.how !== 'rod') s.e = s.e || u;
    s.move = s.how === 'rod' ? s.e : u;
  }
  function frac(x) { return x - Math.floor(x); }

  for (const s of sliders) { yield;
    const c = s.c, u = c.part === 'handle' ? s.move : dot(c.dir, s.move) < 0 ? mul(s.move, -1) : s.move;   // the way it strikes
    const A = s.how === 'cam' ? 0 : s.how === 'free' ? .17 : CRANK_R;
    tint(c);
    if (c.part === 'hammer') ram(s, c, u, A);
    else if (c.part === 'blade') sash(s, c, u);
    else if (c.part === 'piston') pump(s, c);
    else if (c.part === 'weight') weight(c, s.k);
    else if (c.part === 'spring') spring(s, c, u);
    else if (c.part === 'handle') pushGrip(s, c);
    if (c.part !== 'handle') bodyOf.set(c, s.k);
  }

  function ram(s, c, u, A) {
    let S = .5, hit = null;
    for (let i = 1; i < 6; i++) { const n = near(c, u.map(x => Math.round(x)), i); if (n) { hit = n; break; } S = i + .5; if (c.at[1] + u[1] * S < .05) break; }
    if (hit && !solid(hit) && hit.part !== 'stone') hit = null, S = .5;
    let ground = false;
    if (!hit && u[1] < -.5) { S = c.at[1]; ground = true; } else if (!hit) S = Math.min(S, .62);
    const mass = kind(c.mat), stony = MASONRY.has(mass), anvilH = ground ? Math.min(.3, S - .3) : 0;
    if (hit && u[1] < -.5 && hit.part === 'plate') { hit.anvil = true; S -= .5 - .32; }
    S -= anvilH;
    const tip = Math.max(.22, S - A), H = Math.min(.46, tip + .12), [b1] = basis(u);
    k.push(); k.body = s.k; k.at(add(c.at, u, tip - H / 2), mul(u, 1), b1);
    if (stony) { k.lathe([[0, -H / 2], [.12, -H / 2], [.19, -H * .3], [.21, H * .1], [.18, H * .38], [.1, H / 2], [0, H / 2]], seg(12), { wob: .05 }); k.mat = X.rope; for (const q of [-.06, .02]) k.push().move(0, q, 0).torus(.2, .016, seg(16), 5).pop(); }
    else if (mass === 'metal') { k.box(.3, H * .7, .3, .03, 1); k.push().move(0, H * .4, 0).box(.24, H * .22, .24, .02, 1).pop(); k.mat = X.iron; k.push().move(0, -H * .25, 0).box(.33, .06, .33, .01).pop(); }
    else { k.box(.32, H, .32, .03, 1); k.mat = X.iron; k.push().move(0, H / 2 - .05, 0).box(.345, .1, .345, .015).pop(); k.push().move(0, -H / 2 + .06, 0).box(.34, .05, .34, .01).pop(); }
    const back = s.wrist ? Math.abs(dot(sub(s.wrist, c.at), u)) : .42, stemTop = s.wrist && dot(sub(s.wrist, c.at), u) > 0 ? .3 : -back;
    k.mat = X.plank; k.seed += .3; k.bar(add(c.at, u, stemTop), add(c.at, u, tip - H + .04), .13, .13, .02);
    if (s.wrist) { k.mat = X.iron; k.push().at(s.wrist, AXES[s.crank.axle.ax]).cyl(.03, .2, 8).pop(); }
    k.body = 0; k.mat = X.plank;                                             // guides that keep the stem straight
    const g = add(c.at, u, Math.min(.05, tip - H - .1)); const [gx, gz] = basis(u);
    for (const q of [-1, 1]) { k.bar(add(add(g, gx, q * .105), gz, -.17), add(add(g, gx, q * .105), gz, .17), .05, .07, .01); k.bar(add(add(g, gz, q * .15), gx, -.15), add(add(g, gz, q * .15), gx, .15), .05, .05, .01); }
    if (Math.abs(u[1]) > .5 && !near(c, gx) && !near(c, mul(gx, -1))) for (const q of [-1, 1]) for (const p of [-1, 1]) k.bar([g[0] + gx[0] * q * .24 + gz[0] * p * .15, 0, g[2] + gx[2] * q * .24 + gz[2] * p * .15], add(add(g, gx, q * .13), gz, p * .15), .06);
    const face = add(c.at, u, S);
    if (ground) {
      k.block = 0; k.mat = design.mat ? stonyIn() : X.ash; k.push().at([face[0], anvilH / 2, face[2]], UP); k.lathe([[0, -anvilH / 2], [.4, -anvilH / 2], [.42, 0], [.34, anvilH / 2 - .03], [.3, anvilH / 2], [0, anvilH / 2]], seg(14), { wob: .03 }); k.pop();
    }
    k.pop();
    const work = does.press > does.crush ? 'sparks' : does.crush ? 'chipsStone' : 'dust';
    const seat = add(face, u, -.02);
    k.push(); k.body = 0; k.block = 0;
    if (work === 'sparks') { k.mat = X.charge; k.heat = 1; k.push().at(add(seat, UP, .02), UP).box(.3, .05, .16, .015).pop(); }
    else if (u[1] < -.5) { k.mat = does.crush ? X.flour : X.ash; for (let i = 0; i < 7; i++) { const t = i * 2.4, r = .2 + .1 * hash(i, 5); k.seed = i; k.push().at([seat[0] + Math.sin(t) * r, face[1] + .02, seat[2] + Math.cos(t) * r], UP).lump(.06, .04, .06, .3, 6, 4).pop(); } }
    k.pop();
    emitters.push({ kind: work, at: seat, dir: mul(u, -1), size: .15, beat: s.beat, v: s.v });
    beats.push({ at: seat, beat: s.beat, v: s.v });
    stations.push({ kind: 'tend', cell: c, at: [c.at[0], 0, c.at[2]], reach: .85, h: Math.min(1.2, face[1]), side: s.crank ? cross(UP, AXES[s.crank.axle.ax]) : null });
  }
  function stonyIn() { const c = cells.find(q => kind(q.mat) === 'stone'); return c ? c.mat : X.ash; }

  function sash(s, c, u) {
    const [b1, b2] = basis(u), vert = Math.abs(u[1]) > .5, L = .96;
    // teeth face the side with room for the log
    const opts = vert ? [b1, mul(b1, -1), b2, mul(b2, -1)] : [[0, -1, 0]];
    const f = opts.find(d => !near(c, d.map(x => Math.round(x)))) || opts[0], n = cross(u, f);
    k.push(); k.body = s.k; k.at(c.at, u, f);
    k.mat = X.plank;
    for (const q of [-1, 1]) k.push().move(-.1, q * (L / 2 + .02), 0).box(.42, .07, .07, .015).pop();
    k.push().move(-.28, 0, 0).box(.055, L, .06, .012).pop();
    k.mat = c.mat; const N = 16, W = .13;
    for (let i = 0; i < N; i++) {                                            // toothed strip, one quad and one tooth at a time
      const y0 = (i / N - .5) * L, y1 = ((i + 1) / N - .5) * L, h = .045;
      for (const q of [-1, 1]) { const z = q * .006; const v = [[-.02, y0], [W - .02, y0], [W - .02, y1], [-.02, y1]].map(p => k.v(p[0], p[1], z, 0, 0, q)); k.quad(...v); const t = [[W - .02, y0], [W - .02 + h, y0 + (y1 - y0) * .25], [W - .02, y1]].map(p => k.v(p[0], p[1], z, 0, 0, q)); k.tri(...t); }
    }
    k.mat = X.iron; for (const q of [-1, 1]) k.push().move(.045, q * (L / 2 - .02), 0).box(.12, .06, .05, .008).pop();
    if (s.wrist) { k.at([0, 0, 0], UP); k.bar(add(c.at, u, dot(sub(s.wrist, c.at), u) > 0 ? L / 2 : -L / 2), s.wrist, .05, .05, .01); }
    k.pop();
    k.push(); k.mat = X.log; k.block = 0;
    if (vert) {
      const y = Math.max(.42, c.at[1] - .05), R = .19;
      k.body = newBody(Motions.slide(f, T => -.3 * (.5 - .5 * Math.cos(T * .13))));
      k.hose([add([c.at[0], y, c.at[2]], f, .12), add([c.at[0], y, c.at[2]], f, 2.2)], R, seg(12));
      k.body = 0; k.mat = X.plank;
      for (const q of [.45, 1.5]) { const o = add([c.at[0], 0, c.at[2]], f, q); for (const p of [-1, 1]) k.bar(add(o, n, p * .3), add(add(o, UP, y - R + .02), n, p * .1), .07); k.bar(add(add(o, UP, y - R - .03), n, -.26), add(add(o, UP, y - R - .03), n, .26), .08); }
      emitters.push({ kind: 'chips', at: add([c.at[0], y - .15, c.at[2]], f, .1), dir: add(mul(UP, -1), f, .3), size: .06, beat: null, v: s.v });
      stations.push({ kind: 'tend', cell: c, at: add([c.at[0], 0, c.at[2]], f, 1.5), reach: .7, h: y + .15, side: n });
    } else {
      const y = Math.max(.2, c.at[1] - .27); k.hose([add([c.at[0], y, c.at[2]], n, -.9), add([c.at[0], y, c.at[2]], n, .9)], .2, seg(12));
      k.mat = X.plank; for (const q of [-.6, .6]) { const o = add([c.at[0], 0, c.at[2]], n, q); for (const p of [-1, 1]) k.bar(add(o, u, p * .3), add(add(o, UP, y - .02), u, -p * .16), .06); }
      emitters.push({ kind: 'chips', at: [c.at[0], y + .05, c.at[2]], dir: add(u, UP, .4), size: .06, beat: null, v: s.v });
    }
    k.pop();
  }

  function pump(s, c) {
    const kd = kind(c.mat), toward = s.how === 'rod' ? mul(s.e, -1) : s.how === 'stiff' && s.from ? sub(s.from.at, c.at) : null;
    const next = toward ? null : DIRS.map(d => [d, near(c, d)]).find(([d, n]) => n && Math.abs(dot(d, s.move)) > .5 && (n.slide || n.part === 'crank' || n.part === 'handle'));
    const r = toward || next?.[0] || c.dir, [b1] = basis(r);                 // the rod comes out this way
    const L = .74, C = add(c.at, r, -.1);
    if (kd === 'leather' || kd === 'wood' || kd === 'cloth') {
      const x0 = dot(c.at, r) - .44, x1 = dot(c.at, r) + .16, R = .36, sgn = dot(s.move, r);
      k.push(); k.mat = X.plank; k.body = 0; k.at(add(c.at, r, -.45), r, b1).cyl(R + .05, .06, seg(18));
      k.mat = X.iron; k.push().move(0, -.1, 0).lathe([[.05, -.16], [.055, -.05], [.1, .05]], seg(10)).pop();
      k.mat = kd === 'wood' ? X.leather : c.mat; k.body = newBody(Motions.stretch(r, x0, x1, T => s.disp(T) * sgn));
      k.at(add(c.at, r, -.44), r, b1); const pr = []; for (let i = 0; i <= 12; i++) pr.push([i % 2 ? R * .74 : R, i * .05]); k.lathe(pr, seg(18));
      k.body = s.k; k.mat = X.plank; k.at(add(c.at, r, .19), r, b1).cyl(R + .03, .06, seg(18)); k.push().move(0, .05, 0).box(.5, .05, .08, .012).pop();
      k.mat = X.iron; k.bar(add(c.at, r, .2), add(c.at, r, .5), .05); k.pop();
    } else {
      k.push(); k.body = 0; k.at(C, r, b1);
      k.lathe([[.0, -L / 2 - .03], [.24, -L / 2 - .03], [.33, -L / 2 - .03], [.34, -L / 2 - .02], [.34, -L / 2 + .04], [.27, -L / 2 + .05], [.27, L / 2 - .05], [.34, L / 2 - .04], [.34, L / 2 + .02], [.33, L / 2 + .03], [.08, L / 2 + .03], [.08, L / 2 + .09], [.05, L / 2 + .09]], seg(22));
      k.mat = X.iron; for (const q of [-.16, .16]) k.push().move(0, q, 0).tube(.285, .265, .04, seg(22), .006).pop();
      for (let i = 0; i < 8; i++) for (const q of [-1, 1]) { k.push().turnY(i * TAU / 8 + .2).move(0, q * (L / 2 - .0), .306); if (q < 0) k.turnX(Math.PI); k.rivet(0, .03, 0, .02); k.pop(); }
      k.mat = kd === 'metal' ? c.mat : X.iron; k.body = s.k; k.hose([add(c.at, r, -.1), add(c.at, r, .56)], .04, 9);
      k.push().at(add(c.at, r, .56), basis(r)[0]).cyl(.05, .12, 9).pop();
      k.body = 0; if (Math.abs(r[1]) < .5) { k.mat = X.plank; for (const q of [-.22, .22]) { const o = add(C, r, q); if (o[1] > .45 && !near(c, [0, -1, 0])) k.bar([o[0], 0, o[2]], add(o, UP, -.27), .16, .1); else k.push().at(add(o, UP, -.36), UP, r).box(.1, .2, .4, .015).pop(); } }
      k.pop();
      stubs(c, r);
    }
    if (drive.fire && hot.size) emitters.push({ kind: 'steam', at: add(C, basis(r)[1], .28), dir: add(basis(r)[1], UP, .8), size: .05, beat: s.beat, v: s.v, small: true });
  }

  function weight(c, body) {
    const kd = kind(c.mat);
    k.push(); k.body = body || 0;
    if (kd === 'coal' || (hot.has(c) && kd !== 'metal' && kd !== 'stone')) { for (let i = 0; i < 16; i++) { const t = i * 2.4, r = .36 * Math.sqrt((i % 8) / 8), y = i < 8 ? 0 : .16; k.seed = i * .3; k.heat = hot.has(c) ? .7 * hash(i, 2) : 0; k.push().at([c.at[0] + Math.sin(t) * r, c.at[1] - .38 + y, c.at[2] + Math.cos(t) * r], UP).lump(.13, .1, .12, .3, 6, 4).pop(); } k.pop(); return; }
    k.at(c.at, UP);
    if (kd === 'metal') { k.lathe([[0, -.34], [.28, -.34], [.3, -.31], [.24, .22], [.14, .28], [0, .28]], seg(20)); }
    else if (kd === 'wood') k.box(.56, .56, .56, .03, 1);
    else k.lathe([[0, -.34], [.24, -.34], [.32, -.24], [.33, .1], [.24, .26], [.1, .3], [0, .3]], seg(14), { wob: .04 });
    k.mat = X.iron; k.push().move(0, .36, 0).turnX(Math.PI / 2).torus(.075, .018, 14, 6).pop();
    for (const q of [0, 1]) k.push().turnY(q * Math.PI / 2).turnX(Math.PI / 2).torus(.335, .014, seg(22), 5).pop();
    const over = near(c, UP); if (over) { k.mat = X.rope; k.hose([add(c.at, UP, .42), add(c.at, UP, .9)], .02, 6); }
    k.pop();
  }
  function spring(s, c, u) {
    const x0 = dot(c.at, u) - .45, r = .17, n = 5, pts = [], [b1, b2] = basis(u);
    k.push(); k.body = newBody(Motions.stretch(u, x0, x0 + .9, T => s.disp(T) * dot(s.move, u)));
    if (kind(c.mat) === 'wood') { for (const q of [-1, 1]) k.sheet((p, t) => { const v = add(add(add(c.at, u, (t - .5) * .8), b1, q * Math.sin(t * Math.PI) * .24), b2, (p - .5) * .1); return k.d(0, 0, 0).map((_, i) => v[i]); }, 1, 8, { thick: .03 }); }
    else { for (let i = 0; i <= n * 10; i++) { const t = i / 10 * TAU; pts.push(add(add(add(c.at, u, -.42 + .84 * i / (n * 10)), b1, Math.cos(t) * r), b2, Math.sin(t) * r)); } k.hose(pts, .024, 6); }
    k.pop();
  }
  function pushGrip(s, c) {
    const d = c.reach, side = Math.abs(d[1]) > .5 ? basis(d)[0] : cross(d, UP), o = c.at;
    k.push(); k.body = s.k; k.mat = c.mat; k.bar(add(o, d, .5), add(o, d, -.12), .06, .06, .014);
    k.mat = X.peg; k.hose([add(add(o, d, -.12), side, -.34), add(add(o, d, -.12), side, .34)], .028, 8); k.pop();
    stations.push({ kind: 'push', cell: c, body: s, centre: add(o, d, -.12), u: s.move, disp: s.disp, d, side });
  }
  for (const c of cells) if (c.part === 'handle' && c.grip === 'rim') {
    const b = c.target.body, a = AXES[b.ax], d = c.reach, [u, w] = basis(a);  // a peg standing on the rim, walked or pushed round
    const R = b.ax === 1 && c.target.part === 'stone' ? .42 : .38, vertical = b.ax === 1, base0 = add(b.at, a, dot(sub(c.target.at, b.at), a));
    const lift0 = vertical ? .02 : .24, o = add(base0, a, lift0);
    k.push(); tint(c); k.body = b.k; k.hose([add(o, u, R), add(add(o, u, R), a, .34)], .03, 8); k.mat = X.peg; k.push().at(add(add(o, u, R), a, .24), a).cyl(.042, .2, 9).pop(); k.pop();
    stations.push({ kind: 'crank', cell: c, body: b, centre: add(o, a, .26), r: R, u, w, vertical, side: a, from: mul(d, -1) });
  }
  for (const c of cells) if (c.part === 'handle' && c.grip === 'idle') { k.push(); tint(c); k.bar([c.at[0], c.at[1] - .5, c.at[2]], add(c.at, UP, .4), .06); k.pop(); }

  // ================================================ what stands still ============================================
  k.body = 0;
  /** Is a still block carried by anything? If not, posts are drawn down to the ground so that it does not float. */
  const carried = new Set(), still = c => !c.body && !c.slide && c.part !== 'handle' && !c.hub;
  { const st = cells.filter(c => still(c) && (c.y === 0 || near(c, [0, -1, 0])?.part === 'beam')); st.forEach(c => carried.add(c)); while (st.length) { const c = st.pop(); for (const d of DIRS) { const n = near(c, d); if (n && still(n) && !carried.has(n)) { carried.add(n); st.push(n); } } } }
  let kiln = null;
  // openings to feed the fire through
  for (const g of fires) {
    const walls = DIRS.filter(d => !d[1]).map(d => [d, near(g, d)]).filter(([, n]) => n && n.part === 'plate' && MASONRY.has(kind(n.mat)));
    const best = [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]].map(d => walls.find(([q]) => q[0] === d[0] && q[2] === d[2])).filter(Boolean).filter(([d, n]) => !near(n, d));
    for (const [d, n] of best.slice(0, 2)) n.mouth = d;
    g.closed = walls.length >= 3; g.mouth = best[0]?.[0] || [[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]].find(d => !near(g, d)) || [0, 0, 1];
  }
  const beamDone = new Set();
  for (const c of cells) { yield;
    tint(c); k.body = 0;
    if (still(c)) props(c);
    if (c.part === 'beam' && !beamDone.has(c)) beam(c);
    else if (c.part === 'plate') plate(c);
    else if (c.part === 'vessel') vessel(c);
    else if (c.part === 'pipe') pipe(c);
    else if (c.part === 'valve') valve(c);
    else if (c.part === 'grate') grate(c);
  }

  function props(c) {
    if (c.part === 'vessel' && c.y > 0 && net.get(c.x, c.y - 1, c.z)?.part === 'grate') {   // a pot over a fire stands on an iron trivet
      k.push(); k.mat = X.iron; k.block = 0; const Y = c.at[1] - .40;
      k.push().at([c.at[0], Y, c.at[2]], UP).torus(.36, .022, seg(18), 6).pop();
      for (let i = 0; i < 3; i++) { const t = i * TAU / 3 + .52, s = Math.sin(t), q = Math.cos(t); k.hose([[c.at[0] + s * .62, 0, c.at[2] + q * .62], [c.at[0] + s * .36, Y, c.at[2] + q * .36]], .024, 6); }
      k.pop(); carried.add(c); return;
    }
    if (carried.has(c) || c.ax === 1 && c.part === 'beam') return;
    let y = 0; for (let q = c.y - 1; q >= 0; q--) if (net.get(c.x, q, c.z)) { y = q + 1; break; }
    const top = c.at[1] - (c.part === 'plate' && c.ax === 1 ? .04 : c.part === 'pipe' ? .12 : .46), w = y > 0 ? .56 : .42;
    k.push(); k.mat = X.plank; k.block = 0;
    for (const p of [-1, 1]) for (const q of [-1, 1]) { k.seed = hash(c.k, p, q); k.bar([c.at[0] + p * w, 0, c.at[2] + q * w], [c.at[0] + p * .4, top, c.at[2] + q * .4], .075); }
    for (const p of [-1, 1]) { k.bar([c.at[0] + p * .43, top - .03, c.at[2] - .46], [c.at[0] + p * .43, top - .03, c.at[2] + .46], .07); if (top > 1.2) k.bar([c.at[0] - w, top * .3, c.at[2] + p * w], [c.at[0] + w, top * .62, c.at[2] + p * .42], .05); }
    k.pop();
    for (const d of DIRS) { const n = near(c, d); if (n && still(n)) carried.add(n); } carried.add(c);
  }
  /** Sills rest on the ground unless an axle sits right above them. */
  function lies(c) {
    if (c.ax === 1 || c.y) return false;
    for (const s of [1, -1]) for (let n = c; n && n.part === 'beam' && n.ax === c.ax; n = near(n, mul(AXES[c.ax], s))) if (near(n, UP)?.body) return false;
    return true;
  }
  function beam(c) {
    const a = AXES[c.ax], line = [c]; beamDone.add(c);
    for (let n; (n = near(line[line.length - 1], a)) && n.part === 'beam' && n.ax === c.ax && n.mat === c.mat;) { line.push(n); beamDone.add(n); }
    const kd = kind(c.mat), W = kd === 'metal' ? .13 : MASONRY.has(kd) ? .36 : .2, e0 = near(c, mul(a, -1)), e1 = near(line[line.length - 1], a);
    const reach = (n, d) => !n ? .5 : n.part === 'beam' ? (n.ax === c.ax ? .5 : .5 + .5 - W * .3) : n.body ? .5 : solid(n) ? .55 : .5;
    const p0 = add(c.at, a, -reach(e0)), p1 = add(line[line.length - 1].at, a, reach(e1));
    if (c.ax === 1 && c.y === 0) p0[1] = 0;
    if (c.ax === 1 && c.y === 1 && e0 && e0.part === 'beam' && e0.ax !== 1 && lies(e0)) p0[1] = W * .4;
    const jig = (hash(c.k, 9) - .5) * .012;
    const q0 = add(p0, basis(a)[0], jig), q1 = add(p1, basis(a)[0], -jig);
    if (lies(c)) { q0[1] = q1[1] = W * .5; }   // a sill lies on the ground
    c.low = q0[1];
    if (MASONRY.has(kd)) { k.bar(q0, q1, W, W, .035); }
    else k.bar(q0, q1, W, W, .022);
    if (kd === 'wood') {
      k.mat = X.peg; for (const [p, s] of [[q0, 1], [q1, -1]]) { const o = add(p, a, s * .13), [b1] = basis(a); k.push().at(add(o, b1, W / 2), b1).cyl(.018, .02, 6).pop(); }
      if (c.ax === 1 && c.y <= 1 && line.length >= 1) {                      // knee braces to a sill or the earth
        const f = e0 && e0.part === 'beam' ? AXES[e0.ax] : null; k.mat = c.mat; k.seed += .4;
        const y0 = e0 ? .22 : 0;
        const h = Math.min(.85, q1[1] - .1);
        for (const d of f ? [f, mul(f, -1)] : []) { if (Math.abs(d[1]) > .5) continue; const n = near(c, d.map(Math.round)), m = near(e0, d.map(Math.round)); if (n || !m || m.part !== 'beam') continue; k.bar([q0[0] + d[0] * .5, y0, q0[2] + d[2] * .5], [q0[0] + d[0] * .06, y0 + h * .75, q0[2] + d[2] * .06], .09, .09, .015); }
        if (!e0) { k.mat = X.plank; k.push().at([q0[0], .05, q0[2]], UP).box(.42, .1, .42, .02, 0).pop(); }
      }
    }
  }

  function plate(c) {
    const kd = kind(c.mat), n = AXES[c.ax];
    k.push();
    if (MASONRY.has(kd)) {
      const up = near(c, UP), top = !up || !(up.part === 'plate' && MASONRY.has(kind(up.mat)));
      k.seed = 0;                                                            // courses run on from block to block
      const from = k.n, wall = d => { const q = near(c, d); return q && q.part === 'plate' && !q.anvil && MASONRY.has(kind(q.mat)); };
      const lap = d => wall(d) ? .06 : 0, x0 = lap([-1, 0, 0]), x1 = lap([1, 0, 0]), z0 = lap([0, 0, -1]), z1 = lap([0, 0, 1]), yu = lap(UP), yd = lap([0, -1, 0]);
      const full = () => boxAt([c.at[0] + (x1 - x0) / 2, c.at[1] + (yu - yd) / 2, c.at[2] + (z1 - z0) / 2], 1 + x0 + x1, 1 + yu + yd, 1 + z0 + z1);
      const o = c.at, g = (w, y0, y1, dd, off = [0, 0, 0], ht = 0) => { k.heat = ht; k.push().at([0, 0, 0], UP, [1, 0, 0]); boxAt(add([o[0], o[1] - .5 + (y0 + y1) / 2, o[2]], off), w, y1 - y0, dd); k.pop(); k.heat = 0; };
      if (c.anvil) { k.seed = hash(c.k); g(.74, 0, .82, .74); k.push().at([o[0], o[1] - .38, o[2]], UP).box(.9, .24, .9, .04).pop(); }
      else if (c.mouth) {
        const m = c.mouth, lat = cross(m, UP), al = Math.abs(lat[0]) > .5;
        for (const q of [-1, 1]) g(al ? .24 : 1, 0, 1, al ? 1 : .24, mul(lat, q * .38), 0);
        g(1, .66, 1, 1); g(1, 0, .1, 1);
        k.heat = .55; const cen = [o[0], o[1] - .5 + .46, o[2]];               // arch ring, glowing from within
        k.push().at(add(cen, m, .47), m); if (dot(k.X, UP) === 0) k.turnY(0);
        const a0 = angleIn(k, UP); k.heat = .18; for (let i = 0; i < 7; i++) { k.seed = i * .3; k.push().turnY(a0 + (i - 3) * .47).move(0, .02, .3).box(.125, .12, .11, .015, 2).pop(); }
        k.pop();
        k.heat = 1; k.mat = X.ember; k.push().at(add([o[0], o[1] - .38, o[2]], m, .12), UP).lump(.22, .07, .2, .4, 8, 4).pop();
        k.heat = 0; k.mat = X.ash; k.push().at(add([o[0], .0, o[2]], m, .85), UP).lump(.34, .05, .26, .3, 9, 4).pop();
        lights.push({ at: add(add(o, m, .62), [0, -.05, 0]), power: .9, mouth: true });
        emitters.push({ kind: 'embers', at: add(o, m, .5), dir: add(m, UP, 1.2), size: .12, body: 0 });
      } else full();
      if (top && !c.anvil) { k.seed = .4; boxAt([c.at[0] + (x1 - x0) / 2, c.at[1] + .52, c.at[2] + (z1 - z0) / 2], 1.1 + x0 + x1 - (x0 ? .05 : 0) - (x1 ? .05 : 0), .11, 1.1 + z0 + z1 - (z0 ? .05 : 0) - (z1 ? .05 : 0)); }
      if (!c.y && !c.anvil) { const op = DIRS.filter(q => !q[1] && !near(c, q)); for (const q of op) { if (c.mouth && dot(q, c.mouth) > .5) continue; k.push(); boxAt(add([o[0], o[1] - .40, o[2]], q, .5), q[0] ? .18 : 1.12, .2, q[2] ? .18 : 1.12); k.pop(); } }
      if (!c.anvil) {                                                         // walls lean in as they rise, as laid walls do
        if (!kiln) { const w = cells.filter(q => q.part === 'plate' && !q.anvil && MASONRY.has(kind(q.mat))); kiln = [0, 2].map(j => (Math.min(...w.map(q => q.at[j])) + Math.max(...w.map(q => q.at[j]))) / 2); }
        for (let i = from; i < k.n; i++) { const y = Math.max(0, k.pos[i * 3 + 1]), s = 1 - .035 * y; k.pos[i * 3] = kiln[0] + (k.pos[i * 3] - kiln[0]) * s; k.pos[i * 3 + 2] = kiln[1] + (k.pos[i * 3 + 2] - kiln[1]) * s; }
      }
    } else if (c.anvil) {
      if (kd === 'metal') { const y = c.at[1] - .5; k.at([c.at[0], y, c.at[2]], UP); k.lathe([[0, .46], [.2, .46], [.16, .6], [.17, .66], [.3, .72], [.31, .82], [0, .82]], 4, { a0: Math.PI / 4 }); k.mat = X.log; k.push().move(0, .23, 0).cyl(.33, .46, seg(16)).pop(); k.mat = X.iron; k.push().move(0, .36, 0).tube(.345, .32, .05, seg(18), .006).pop(); }
      else { k.mat = c.mat; k.push().at([c.at[0], c.at[1] - .09, c.at[2]], UP).cyl(.36, .82, seg(16)).pop(); k.mat = X.iron; k.push().at([c.at[0], c.at[1] + .2, c.at[2]], UP).tube(.375, .35, .06, seg(18), .006).pop(); }
    } else {
      let o = c.at; const floor = c.ax === 1 && c.y === 0;
      if (floor) o = [c.at[0], .06, c.at[2]]; else if (c.ax === 1 && near(c, [0, -1, 0])) o = [c.at[0], c.at[1] - .28, c.at[2]];
      k.at(o, n, c.ax === 1 ? [1, 0, 0] : UP);
      if (kd === 'metal') {
        k.box(.98, .035, .98, .008); k.mat = c.mat;
        for (const q of [-1, 1]) { k.push().move(q * .46, .03, 0).box(.06, .025, .98, .006).pop(); for (let i = 0; i < 6; i++) k.rivet(q * .46, .042, -.42 + i * .168, .018); }
      } else if (kd === 'glass') { k.box(.86, .02, .86, .004); k.mat = X.plank; for (const q of [-1, 1]) { k.push().move(q * .46, 0, 0).box(.07, .07, .98, .01).pop(); k.push().move(0, 0, q * .46).box(.98, .07, .07, .01).pop(); } k.box(.03, .05, .9, .006); }
      else if (kd === 'cloth' || kd === 'leather') { k.sheet((p, q) => [(p - .5) * .88, -.05 * Math.sin(p * 3.1) * Math.sin(q * 3.1), (q - .5) * .88], 5, 5); k.mat = X.plank; for (const q of [-1, 1]) { k.push().move(q * .46, 0, 0).box(.05, .05, 1, .01).pop(); k.push().move(0, 0, q * .46).box(1, .05, .05, .01).pop(); } }
      else {
        for (let i = 0; i < 4; i++) { k.push(); k.seed += i * .23; k.move((hash(c.k, i) - .5) * .02, (hash(i, c.k) - .5) * .012, (i - 1.5) * .247).box(1, .045, .236, .01, 0); k.pop(); }
        for (const q of [-1, 1]) k.push().move(q * .34, -.045, 0).box(.09, .045, .98, .01).pop();
        k.mat = X.iron; for (const q of [-1, 1]) for (let i = 0; i < 4; i++) k.rivet(q * .34, .022, (i - 1.5) * .247, .014);
      }
    }
    k.pop();
  }
  function boxAt(o, w, h, d) { k.push(); k.o = o; k.X = [1, 0, 0]; k.Y = [0, 1, 0]; k.Z = [0, 0, 1]; const s = k.n; k.box(w, h, d, .035, 1); for (let i = s; i < k.n; i++) { k.pat[i * 3] += o[0]; k.pat[i * 3 + 1] += o[1]; k.pat[i * 3 + 2] += o[2]; } k.pop(); }
  function angleIn(q, dir) { return Math.atan2(dot(dir, q.X), dot(dir, q.Z)); }

  function vessel(c) {
    const kd = kind(c.mat), below = near(c, [0, -1, 0]), h = hot.get(c) || 0, y0 = c.at[1] - .5;
    const links = DIRS.map(d => [d, near(c, d)]).filter(([d, n]) => n && FLUID.has(n.part) && n.part !== 'screw' && (n.part !== 'vessel') && (n.part === 'pipe' || n.part === 'valve' ? Math.abs(dot(AXES[n.ax], d)) > .5 : true));
    const boiler = h > .3 && links.length && (kd === 'metal' || links.some(([, n]) => n.part !== 'pipe'));
    const beside = DIRS.map(d => near(c, d)).filter(Boolean);
    k.push(); k.at([c.at[0], y0, c.at[2]], UP);
    if (below?.part === 'stone' && !boiler) {                               // a hopper feeding the stones
      for (let i = 0; i < 4; i++) { k.push().turnY(i * TAU / 4); k.seed += .2; k.sheet((p, q) => [(p - .5) * (.18 + .72 * q), .18 + q * .62, .09 + q * .36], 2, 3, { thick: .035, pu: .8, pv: .8 }); k.pop(); }
      k.mat = X.plank; for (const p of [-1, 1]) for (const q of [-1, 1]) k.bar(k.p(p * .46, -.02, q * .46), k.p(p * .42, .82, q * .42), .06);
      k.mat = X.flour; k.push().move(0, .7, 0).lathe([[0, .12], [.16, .07], [.38, .0]], seg(12), { wob: .05 }).pop();
      k.mat = X.leather; k.push().move(0, .1, 0).cyl(.07, .2, 8).pop(); k.pop(); return;
    }
    if (boiler) {
      const e = kd === 'metal' ? .43 : .42;
      k.heat = 0; k.lathe([[0, .02], [.3, .02], [e - .03, .07], [e, .15], [e, .7], [e - .04, .82], [.26, .93], [.1, .98], [0, .985]], seg(26), { heat: p => Math.max(0, .5 - p[1] * 1.6) * h });
      k.mat = kd === 'metal' ? c.mat : X.iron;
      for (const y of [.18, .45, .69]) k.push().move(0, y, 0).tube(e + .016, e - .01, .055, seg(26), .008).pop();
      for (const y of [.18, .69]) for (let i = 0; i < 14; i++) k.push().turnY(i * TAU / 14).move(0, y, e + .014).turnX(Math.PI / 2).rivet(0, 0, 0, .017).pop();
      k.push().move(0, .98, 0).cyl(.09, .06, 12).pop(); k.mat = X.iron; k.push().move(0, 1.03, 0).turnX(Math.PI / 2).torus(.06, .016, 12, 5).pop();
      emitters.push({ kind: 'steam', at: [c.at[0] + .2, y0 + .92, c.at[2]], dir: add(UP, [.3, 0, 0]), size: .05, small: true });
      k.pop(); stubs(c); return;
    }
    const dusty = beside.some(n => n.part === 'stone' || n.part === 'hammer'), fill = h > .25 ? (topTemp > 450 ? 'melt' : 'boil') : dusty ? 'flour' : beside.some(n => ['screw', 'pipe', 'valve', 'piston'].includes(n.part)) ? 'water' : 'grain';
    const cover = near(c, UP), tall = cover && (cover.part === 'pipe' || cover.part === 'vessel');
    if (kd === 'wood') {
      const n = 12; for (let i = 0; i < n; i++) { k.push(); k.seed += i * .19; k.lathe([[.36, .72], [.36, .06], [.38, .02], [.425, .05], [.45, .36], [.425, .72], [.36, .72]], 1, { a0: i * TAU / n + .01, arc: TAU / n - .02 }); k.pop(); }
      k.mat = X.iron; for (const [y, r] of [[.12, .44], [.36, .455], [.6, .443]]) k.push().move(0, y, 0).tube(r + .008, r - .02, .045, seg(24), .005).pop();
    } else if (kd === 'metal') {
      k.lathe([[.38, .74], [.39, .3], [.3, .1], [0, .06], [0, .02], [.32, .05], [.42, .28], [.42, .7], [.45, .72], [.45, .75], [.38, .74]], seg(26), { heat: p => h * .7 * Math.max(0, 1 - p[1] * 1.8) });
      for (let i = 0; i < 12; i++) k.push().turnY(i * TAU / 12).move(0, .62, .42).turnX(Math.PI / 2).rivet(0, 0, 0, .017).pop();
    } else if (kd === 'stone') { k.lathe([[.32, .7], [.3, .2], [0, .16], [0, 0], [.4, 0], [.46, .08], [.46, .66], [.42, .72], [.32, .7]], seg(12), { wob: .012 }); }
    else {
      const top = tall ? 1 : .8;
      k.lathe([[.3, top], [.34, .4], [.2, .1], [0, .08], [0, .0], [.26, 0], [.4, .16], [.45, .4], [.4, .66], [.345, .72], [.37, top - .03], [.35, top], [.3, top]], seg(24), { wob: .012, heat: p => h * .5 * Math.max(0, 1 - p[1]) });
      k.mat = X.peg; k.push().move(0, .5, 0).torus(.44, .012, seg(24), 5).pop();
    }
    if (!tall) {
      const y = kd === 'wood' ? .6 : .58;
      if (fill === 'melt') { k.mat = X.charge; k.heat = 1; k.push().move(0, y, 0).lathe([[0, .01], [.2, .005], [.36, 0]], seg(18)).pop(); lights.push({ at: add(c.at, UP, .5), power: .7 }); emitters.push({ kind: 'embers', at: add(c.at, UP, .2), dir: UP, size: .2 }); }
      else if (fill === 'flour' || fill === 'grain') { k.mat = X.flour; k.push().move(0, y, 0).lathe([[0, .16], [.15, .11], [.36, -.02]], seg(14), { wob: .06 }).pop(); }
      else { k.mat = X.water; k.heat = .02; k.push().move(0, y, 0).lathe([[0, 0], [.37, 0]], seg(18)).pop(); if (fill === 'boil') emitters.push({ kind: 'steam', at: add(c.at, UP, .15), dir: UP, size: .28 }); }
    }
    if (h > .25) stations.push({ kind: 'tend', cell: c, at: [c.at[0], 0, c.at[2]], reach: .95, h: c.at[1], fire: true });
    k.pop(); stubs(c);
  }
  /** Short necks to every neighbour that opens this way. */
  function stubs(c, skip) {
    k.body = 0;
    for (const d of DIRS) {
      const n = near(c, d);
      if (!n || !FLUID.has(n.part) || n.part === 'screw' || (skip && dot(d, skip) > .5)) continue;
      if ((n.part === 'pipe' || n.part === 'valve') && Math.abs(dot(AXES[n.ax], d)) < .5) continue;
      if (n.part === 'piston' && c.part === 'vessel' && kind(n.mat) !== 'metal' && Math.abs(dot(n.dir, d)) > .5) continue;
      if (n.k < c.k && !['pipe', 'valve'].includes(n.part) && c.part !== 'pipe') continue;
      k.push(); k.mat = kind(n.mat) === 'ceramic' || kind(n.mat) === 'brick' ? n.mat : iron(n.mat); k.at(add(c.at, d, .4), d).cyl(.1, .36, seg(12)); k.mat = X.iron; k.push().move(0, .1, 0).cyl(.15, .04, seg(14)).pop(); k.pop();
    }
  }

  function pipe(c) {
    const a = AXES[c.ax], h = hot.get(c) || 0, kd = kind(c.mat), chimney = c.ax === 1 && h > .15;
    const R = chimney && kd !== 'metal' ? .27 : .13, r = R * .68;
    const n0 = near(c, mul(a, -1)), n1 = near(c, a), same = n => n && n.part === 'pipe' && n.ax === c.ax;
    k.push().at(c.at, a);
    const flare = !same(n1) && chimney ? .05 : 0;
    k.lathe([[r, .5 + flare], [r, -.5], [R, -.5], [R, .38], [R + flare, .46 + flare], [R + flare, .5 + flare], [r, .5 + flare]], seg(chimney ? 18 : 14), { wob: kd === 'ceramic' ? .005 : 0, heat: p => chimney ? h * .4 * (p[0] <= r + .001 ? 1 : .15) : 0 });
    if (kd === 'metal' || !chimney) { k.mat = kd === 'metal' ? X.iron : c.mat; for (const y of [-.46, .46]) { k.push().move(0, y, 0).cyl(R + .045, .05, seg(16)).pop(); if (kd === 'metal') for (let i = 0; i < 6; i++) k.push().turnY(i * TAU / 6).move(0, y + .02, R + .02).rivet(0, 0, 0, .014).pop(); } }
    else { k.mat = X.iron; k.push().move(0, .2, 0).tube(R + .014, R - .01, .04, seg(18), .005).pop(); }
    k.pop();
    for (const d of DIRS) { const n = near(c, d); if (n && Math.abs(dot(d, a)) < .5 && ['pipe', 'valve'].includes(n.part) && Math.abs(dot(AXES[n.ax], d)) > .5) { k.push(); tint(c); k.at(add(c.at, d, .3), d).cyl(R * .92, .42, seg(12)); k.pop(); } }
    // open ends breathe
    const end = !n1 ? add(c.at, a, .55) : !n0 && c.ax !== 1 ? add(c.at, a, -.55) : null;
    if (end) {
      let src = null; const S = new Set(), q = [c]; while (q.length) { const x = q.pop(); if (S.has(x)) continue; S.add(x); if (x.part === 'vessel' && hot.get(x) > .3 && kind(x.mat) === 'metal') src = 'steam'; if (x.part === 'grate') { src = src || 'smoke'; continue; } for (const d of DIRS) { const n = near(x, d); if (n && (FLUID.has(n.part) || n.part === 'grate') && n.part !== 'screw') q.push(n); } }
      if (src) emitters.push({ kind: src, at: end, dir: !n1 ? a : mul(a, -1), size: R * .8 });
    }
  }
  function valve(c) {
    const a = AXES[c.ax], [b1] = basis(a), up = Math.abs(a[1]) > .5 ? b1 : UP, m = c.mat;
    k.push().at(c.at, a);
    k.lathe([[.09, .5], [.09, -.5], [.13, -.5], [.13, -.3], [.24, -.18], [.27, 0], [.24, .18], [.13, .3], [.13, .5], [.09, .5]], seg(18));
    k.mat = kind(m) === 'metal' ? X.iron : m; for (const y of [-.46, .46]) k.push().move(0, y, 0).cyl(.18, .05, seg(14)).pop();
    k.mat = iron(m); k.at(add(c.at, up, .24), up).cyl(.13, .1, seg(12)); k.push().move(0, .08, 0).cyl(.05, .12, 9).pop();
    const mate = DIRS.map(d => near(c, d)).find(n => n?.part === 'piston') || cells.find(n => n.part === 'piston');
    const s = mate?.slide, Q = add(c.at, up, .4), n = cross(a, up);
    k.body = s ? newBody(Motions.turn(Q, n, T => .32 * Math.tanh(4 * Math.sin((s.beat(T) + (c.sg > 0 ? 0 : .5)) * TAU)))) : 0;
    k.mat = X.iron; k.bar(add(Q, a, -.22), add(Q, a, .22), .05, .035, .01); k.mat = X.peg; k.push().at(add(Q, a, .22), up).lump(.05, .05, .05, 0, 8, 6).pop();
    k.pop();
  }
  function grate(c) {
    const o = c.at, y = o[1] - .5, dirt = c.y === 0;
    k.push(); k.at([o[0], y, o[2]], UP); k.mat = iron(c.mat); k.heat = .35;
    for (let i = -3; i <= 3; i++) k.push().move(i * .13, .2, 0).box(.04, .045, .88, .008).pop();
    for (const q of [-1, 1]) k.push().move(0, .18, q * .42).box(.9, .06, .05, .01).pop();
    k.heat = .1; if (!c.closed) for (const p of [-1, 1]) for (const q of [-1, 1]) k.push().move(p * .4, .09, q * .4).box(.05, .2, .05, .01).pop();
    if (!c.closed && dirt) { k.mat = kind(c.mat) === 'metal' ? stonyIn() : c.mat; k.heat = 0; for (let i = 0; i < 11; i++) { if (DIRS.some(d => !d[1] && near(c, d) && dot(d, [Math.sin(i * TAU / 11), 0, Math.cos(i * TAU / 11)]) > .6)) continue; k.seed = i * .31; k.push().turnY(i * TAU / 11).move(0, .08, .62).lump(.15, .13, .12, .3, 7, 5).pop(); } }
    k.mat = X.ash; k.heat = .25; k.push().move(0, .02, 0).lump(.36, .07, .36, .3, 9, 4).pop();
    const logs = !cells.some(n => n.part === 'weight' && kind(n.mat) === 'coal');
    for (let i = 0; i < 14; i++) { const t = i * 2.4, r = .34 * Math.sqrt(i / 14); k.mat = X.ember; k.heat = .45 + .55 * hash(i, 1); k.seed = i * .3; k.push().move(Math.sin(t) * r, .27 + .05 * (1 - i / 14), Math.cos(t) * r).lump(.1, .075, .09, .35, 6, 4).pop(); }
    if (logs) for (let i = 0; i < 4; i++) { const t = i * .8 + .3; k.mat = X.log; k.heat = .35; k.seed = i; k.push().turnY(t).turnZ(0).move(0, .33 + i * .045, 0); k.hose([k.p(-.32, .02 * (i & 1), 0), k.p(.32, .05, 0)], .055, 7); k.pop(); }
    k.pop();
    if (!c.closed || !near(c, UP)) lights.push({ at: add(o, UP, .15), power: 1 });
    emitters.push({ kind: 'fire', at: [o[0], y + .28, o[2]], dir: UP, size: .34 });
    if (!near(c, UP)) emitters.push({ kind: 'smoke', at: [o[0], y + 1.1, o[2]], dir: UP, size: .3 });
    emitters.push({ kind: 'embers', at: [o[0], y + .4, o[2]], dir: UP, size: .3 });
    const m = c.mouth, st = c.closed ? 1.75 : 1.25;
    stations.unshift({ kind: 'stoke', cell: c, at: add([o[0], 0, o[2]], m, st), face: mul(m, -1), h: y + .3, reach: 0 });
    k.push(); k.mat = X.log; const lat = cross(m, UP), W = add(add([o[0], 0, o[2]], m, st + .2), lat, 1.25);   // fuel stacked within reach
    for (let i = 0; i < 9; i++) { const row = i < 4 ? 0 : i < 7 ? 1 : 2, q = row === 0 ? i - 1.5 : row === 1 ? i - 5 : i - 7.5; k.seed = i * .7; k.block = 0; const p = add(add(W, lat, q * .2), UP, .1 + row * .17); k.hose([add(p, m, -.35 + .06 * hash(i)), add(p, m, .35 + .06 * hash(i, 2))], .09, 8); }
    k.pop();
  }

  // ================================================ the river =====================================================
  // It runs along +x, as in the workshop, past every wheel in the lowest row, between two rows of boards that keep the rest dry.
  if (wet.length) {
    const own = site === 'river', side = q => q.ax === 2 ? q.W / 2 : q.R * (q.ax === 1 ? .95 : .8), dip = q => q.ax === 1 ? q.y - .02 : q.y - q.R + Math.min(.46, q.R * .5);
    const bottom = Math.min(...wet.map(q => q.ax === 1 ? q.y - .1 : q.y - q.R)), level = Math.min(.62, Math.max(.24, ...wet.map(dip)));
    const z0 = Math.min(...wet.map(q => q.C[2] - side(q))) - .14, z1 = Math.max(...wet.map(q => q.C[2] + side(q))) + .14, W = z1 - z0, zc = (z0 + z1) / 2;
    const xa = Math.min(...wet.map(q => q.C[0] - q.R)), xb = Math.max(...wet.map(q => q.C[0] + q.R)), X0 = Math.min(...cells.map(c => c.at[0])) - .5, X1 = Math.max(...cells.map(c => c.at[0])) + .5;
    const xs = own ? Math.min(xa - .5, X0 - 1.15) : xa - 3.4, xe = own ? Math.max(xb + .5, X1 + 1.15) : xb + 3.4, bed = own ? Math.min(level - .5, bottom - .06) : level - Math.min(.3, level - .06), top = level + (own ? .17 : .13);
    k.push(); k.body = 0; k.block = 0; k.seed = 1; k.at([0, 0, 0], UP, [1, 0, 0]);
    const boards = Math.ceil((xe - xs) / 1.6), bl = (xe - xs) / boards;
    for (let i = 0; i < boards; i++) {
      const x = xs + (i + .5) * bl; k.mat = X.plank; k.seed = i * .37;
      for (const z of [z0 - .03, z1 + .03]) k.push().move(x, (top + bed) / 2, z).box(bl - .015, top - bed + .06, .055, .012, 0).pop();
      k.push().move(x, bed - .03, zc).box(bl - .015, .05, W, .01, 0).pop();
      const px = xs + i * bl + .12;
      for (const z of [z0 - .1, z1 + .1]) k.push().move(px, (top + .09) / 2, z).box(.09, top + .09, .09, .015, 1).pop();
      if (!own) k.push().move(px, bed - .09, zc).box(.09, .08, W + .3, .015, 2).pop();
    }
    k.mat = X.water;                                                            // in a dock the river itself runs through (inlet.js)
    if (!own) flow([[xs - .1, level, zc], [xa, level, zc], [(xa + xb) / 2, level - .015, zc], [xb, level - .02, zc], [xe, level - .06, zc]], W, [0, 0, 1], 1.6);
    if (!own) {                                                                // a gate at the head, and somewhere for the water to come from and go to
      k.mat = X.plank; for (const z of [z0 - .12, z1 + .12]) k.push().move(xs + .5, (level + 1) / 2, z).box(.12, level + 1, .12, .02, 1).pop(); k.push().move(xs + .5, level + .95, zc).box(.12, .12, W + .5, .02).pop(); k.push().move(xs + .5, level + .46, zc).box(.05, .7, W - .02, .012, 1).pop();
      k.mat = X.iron; k.push().move(xs + .5, level + .95, zc).box(.03, .5, .05, .008).pop();
      pond(xs - .9, zc, 1.3); pond(xe + .9, zc, 1.4);
    }
    k.pop();
    for (const q of wet) { const up = q.ax === 1; emitters.push({ kind: 'splash', at: [q.C[0] + (up ? 0 : q.R * .45), level, q.C[2] + (up ? .3 : 0)], dir: [.5, 1, 0], size: q.ax === 2 ? q.W * .5 : .3, body: q.b.k, v: q.b.v, water: true }); }
    net.water = { z0, z1, level, bed, xs, xe, top, own };
  }
  function pond(x, z, R) {
    k.push(); k.at([x, .07, z], UP); k.mat = X.water; k.heat = .03; k.lathe([[0, 0], [R * .6, 0], [R, -.02]], seg(20), { wob: .06 }); k.heat = 0;
    k.mat = stonyIn(); for (let i = 0; i < 18; i++) { const t = i * TAU / 18 + hash(i) * .2; k.seed = i * .41; const s = .1 + .1 * hash(i, 3); k.push().at([x + Math.sin(t) * R * 1.02, .03, z + Math.cos(t) * R * 1.02], UP).lump(s * 1.3, s * .8, s, .3, 7, 4).pop(); }
    k.pop();
  }

  // a torch at the corner, lit when it is dark
  {
    const X1 = Math.max(...cells.map(c => c.at[0])) + 1.05, Z1 = Math.max(...cells.map(c => c.at[2])) + 1.0, q = net.water && Z1 < net.water.z1 + .4 ? net.water.z1 + .5 : Z1;
    k.push(); k.body = 0; k.block = 0; k.mat = X.plank; k.bar([X1, 0, q], [X1, 1.75, q], .075); k.mat = X.iron; k.push().move(X1, 1.78, q).lathe([[.05, 0], [.10, .16], [.085, .16], [.03, .02], [0, .02]], 8).pop(); k.pop();
    emitters.push({ kind: 'fire', at: [X1, 1.92, q], dir: [0, 1, 0], size: .17, small: true, torch: true }); lights.push({ at: [X1, 2.15, q], power: .85, torch: true });
  }

  // steps for a crew whose handles are out of reach, and boards over the race for one that stands where it runs
  const inRace = (x, z, r = .25) => net.water && z > net.water.z0 - r && z < net.water.z1 + r && x > net.water.xs - r && x < net.water.xe + r;
  /** Boards across the race under (x, z), r metres to each side. Returns the height to stand at. */
  function bridge(x, z, r) {
    const { z0, z1, top } = net.water, y = top + .07, a = Math.max(z0 - .2, z - r), b = Math.min(z1 + .2, z + r), n = Math.max(2, Math.round(2 * r / .3)); k.push(); k.body = 0; k.block = 0; k.mat = X.plank;
    for (let i = 0; i < n; i++) { const p = x - r + (i + .5) * 2 * r / n; if (wet.some(q => Math.abs(p - q.C[0]) < q.R + .1 && Math.abs((a + b) / 2 - q.C[2]) < (q.ax === 2 ? q.W / 2 : q.R) + (b - a) / 2)) continue; k.seed = i * .3; k.push().move(p, y - .03, (z0 + z1) / 2).box(2 * r / n - .02, .06, z1 - z0 + .3, .01, 2).pop(); }
    k.pop(); return y;
  }
  { const ring = stations.filter(s => s.kind === 'capstan'); if (net.water && ring.length) { const c = ring[0].centre, r = ring[0].r + .45; if (c[2] + r > net.water.z0 && c[2] - r < net.water.z1 && c[0] + r > net.water.xs) { const y = bridge(c[0], c[2], r); for (const s of ring) s.y = y; } } }
  for (const s of stations) if (s.kind === 'crank' || s.kind === 'push') placeCrew(s); else if (s.kind === 'stoke' && inRace(s.at[0], s.at[2])) s.at = [s.at[0], bridge(s.at[0], s.at[2], .4), s.at[2]];
  function placeCrew(s) {
    const c = s.cell, h = s.centre[1]; let foot, face;
    if (s.kind === 'crank') {
      if (s.from) { foot = add([c.at[0], 0, c.at[2]], s.from, .05); face = mul(s.from, -1); if (s.vertical) foot = add([s.centre[0], 0, s.centre[2]], s.from, .95); }
      else if (s.vertical) { const d = [[0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, 0, -1]].find(d => !near(c, d) && !(c.y && net.get(c.x + d[0], c.y - 1, c.z + d[2]))) || [0, 0, 1]; foot = add([s.centre[0], 0, s.centre[2]], d, .60); face = mul(d, -1); }
      else { const f = cross(s.side, UP), g = near(c, f.map(Math.round)) ? -1 : 1; foot = add([s.centre[0], 0, s.centre[2]], f, g * .66); face = mul(f, -g); }
    } else {
      const d = s.d; if (Math.abs(d[1]) > .5) { const q = [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]].find(d => !near(c, d) && !net.get(c.x + d[0], 0, c.z + d[2])) || [0, 0, 1]; foot = add([s.centre[0], 0, s.centre[2]], q, .52); face = mul(q, -1); } else { foot = add([s.centre[0], 0, s.centre[2]], d, -.5); face = d; }
    }
    // not in the water, if the other side of the handle is dry
    if (inRace(foot[0], foot[2])) { const n = [0, 0, 0].map((_, i) => 2 * [s.centre[0], 0, s.centre[2]][i] - foot[i]); if (!inRace(n[0], n[2]) && !net.get(Math.floor(n[0] + 3), 0, Math.floor(n[2] + 2))) { foot = n; face = mul(face, -1); } }
    const need = Math.max(0, h - 1.18), wade = need <= .12 && inRace(foot[0], foot[2]); s.wade = wade && h < 1;
    if (wade && h >= 1) { s.at = [foot[0], bridge(foot[0], foot[2], .4), foot[2]]; s.face = face; return; }
    s.at = [foot[0], need > .12 ? need : 0, foot[2]]; s.face = face;
    if (need > .12) {
      k.push(); k.body = 0; k.block = 0; k.mat = X.plank; const n = Math.ceil(need / .24), lat = cross(face, UP);
      for (let i = 0; i < n; i++) { const top = need * (n - i) / n; k.seed = i * .3; const o = add([foot[0], 0, foot[2]], face, -i * .3); k.push().at([o[0], top - .03, o[2]], UP, lat).box(.8, .06, i ? .32 : .62, .012, 0).pop(); for (const q of [-1, 1]) { const p = add(o, lat, q * .36); k.bar(p, [p[0], top - .05, p[2]], .06); } }
      k.pop();
    }
  }

  // ================================================ shade, bounds, blocks =======================================
  const D = new Float32Array(8 * 7 * 6), di = (x, y, z) => ((x + 1) * 7 + y + 1) * 6 + z + 1;
  for (const c of cells) D[di(c.x, c.y, c.z)] = (c.part === 'plate' && !MASONRY.has(kind(c.mat)) ? .4 : DENS[c.part] || .12);
  k.bakeShade((x, y, z) => {
    let fx = x + 2.5, fy = y - .5, fz = z + 1.5;
    if (fx <= -1 || fy <= -1 || fz <= -1 || fx >= 6 || fy >= 5 || fz >= 4) return 0;
    const i = Math.floor(fx), j = Math.floor(fy), l = Math.floor(fz); fx -= i; fy -= j; fz -= l;
    let v = 0; for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < 2; c++) v += D[di(i + a, j + b, l + c)] * (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * (c ? fz : 1 - fz);
    return v;
  });
  const mesh = k.done(), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let i = 0; i < mesh.n; i++) for (let j = 0; j < 3; j++) { const v = mesh.pos[i * 3 + j]; if (v < lo[j]) lo[j] = v; if (v > hi[j]) hi[j] = v; }
  const core = { lo: [1e9, 0, 1e9], hi: [-1e9, 0, -1e9] };
  for (const c of cells) { for (const j of [0, 2]) { core.lo[j] = Math.min(core.lo[j], c.at[j] - .5); core.hi[j] = Math.max(core.hi[j], c.at[j] + .5); } core.hi[1] = Math.max(core.hi[1], c.at[1] + .5); }
  for (const c of cells) blocks.push({ cell: c.k, part: c.part, mat: c.mat, at: c.at, x: c.x, y: c.y, z: c.z, w: c.body ? c.body.w : c.w, grip: c.grip });
  /** Every body's matrix at machine time T, 12 floats each, into out from offset o. */
  const pose = (T, out, o = 0) => { for (let i = 0; i < motions.length; i++) motions[i](T, out, o + i * 12); };
  return { mesh, pose, bodies: motions.length, blocks, emitters, stations, lights, beats, drive, moving, pace, lo, hi, core, water: net.water, does, net };
}

/** What share of its best a machine reaches in given conditions, by the mechanical power measured at the nearest
 *  test conditions (the same nearness for water, wind and frost as the workshop's own blending). 0..1 */
export const PROBES = [[0, 1, 15], [1, 1, 15], [2.5, 1, 15], [0, 7, 15], [0, 14, 15], [1, 7, 15], [0, 1, -20], [0, 7, -20]];
export function weights(speed, wind, temp, out = new Float64Array(8)) {
  if (temp <= -4) speed = 0;                                                 // the river is frozen
  let s = 0;
  for (let i = 0; i < 8; i++) {
    const [v, w, t] = PROBES[i], a = ((speed / 2.5) ** 2 - (v / 2.5) ** 2) * 2, b = ((wind / 14) ** 2 - (w / 14) ** 2) * 2, c = (temp - t) / 25;
    s += out[i] = 1 / (a * a + b * b + c * c + 1e-3) ** 2;
  }
  for (let i = 0; i < 8; i++) out[i] /= s;
  return out;
}
const tmpW = new Float64Array(8);
export function conditions(design, speed, wind, temp) {
  const w = weights(speed, wind, temp, tmpW), P = design.power || [], mix = a => { let v = 0; for (let i = 0; i < 8; i++) v += w[i] * (a?.[i] || 0); return v; };
  const top = Math.max(...(P.length ? P : [0])), effect = Array.from({ length: 8 }, (_, e) => { let v = 0; for (let i = 0; i < 8; i++) v += w[i] * (design.effect?.[i]?.[e] || 0); return v; });
  const power = mix(P);
  return { power, share: top > 0 ? power / top : 1, temp: mix(design.temp), fuel: mix(design.fuel), effect, weights: Array.from(w) };
}
