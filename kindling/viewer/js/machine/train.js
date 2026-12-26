// Reading a machine out of its blocks: which blocks turn together, what meshes with what, what a crank drives.
//
// Nothing here knows a mill or an engine. It follows the same touching rules as the workshop: turning parts in line
// share an axle, toothed parts side by side mesh, a crank moves what it points at, blocks that slide push on.
// Speeds come from the measured `omega`. In a gear train they are nudged to whole numbers of teeth, so teeth really
// interlock for ever instead of drifting through each other.
import { v3, basis } from './kit.js';

export const PARTS = ['empty', 'beam', 'plate', 'shaft', 'wheel', 'gear', 'pinion', 'crank', 'paddle', 'handle', 'hammer', 'blade', 'stone', 'screw', 'drum', 'vessel', 'pipe', 'valve', 'piston', 'grate', 'weight', 'spring'];
export const AXES = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const TAU = Math.PI * 2;
const set = s => new Set(s.split(' '));
const ROT = set('shaft wheel gear pinion paddle stone screw drum'), SLIDE = set('hammer piston weight spring'), TOOTH = set('gear pinion');
export const CRANK_R = .2;

const wrap01 = x => x - Math.floor(x);
export const angleOf = (d, axis) => { const [u, w] = basis(AXES[axis]); return Math.atan2(v3.dot(d, w), v3.dot(d, u)); };

export function readBlocks(design) {
  const cells = [], grid = new Map(), { part, orient, mat, omega } = design;
  for (let i = 0; i < 120; i++) {
    const p = part[i];
    if (!p) continue;
    const x = (i / 20) | 0, y = ((i % 20) / 4) | 0, z = i % 4, o = orient[i] || 0;
    const c = { i, k: cells.length, x, y, z, xyz: [x, y, z], part: PARTS[p] || 'beam', ax: o >> 1, sg: o & 1 ? -1 : 1, dir: DIRS[o], mat: mat[i] || 0, w: +(omega?.[i] || 0), at: [x - 2.5, y + .5, z - 1.5], body: null, grip: null };
    cells.push(c); grid.set(i, c);
  }
  const get = (x, y, z) => x < 0 || y < 0 || z < 0 || x > 5 || y > 4 || z > 3 ? null : grid.get(x * 20 + y * 4 + z) || null;
  const near = (c, d, k = 1) => get(c.x + d[0] * k, c.y + d[1] * k, c.z + d[2] * k);
  return { cells, get, near };
}

export function readTrain(design) {
  const { cells, get, near } = readBlocks(design);
  const along = a => [AXES[a], v3.mul(AXES[a], -1)];
  const across = a => DIRS.filter((_, i) => i >> 1 !== a);
  const turns = c => c && (ROT.has(c.part) || c.spin);

  // a blade on the end of an axle is a disc; otherwise it saws to and fro
  for (const c of cells) if (c.part === 'blade') c.spin = along(c.ax).some(d => { const n = near(c, d); return n && ROT.has(n.part) && n.ax === c.ax; });
  // which way does a crank's axle run? square to its stroke, preferring something already on that axle
  for (const c of cells) if (c.part === 'crank') {
    const opt = [0, 1, 2].filter(a => a !== c.ax);
    c.stroke = c.ax; c.strokeDir = c.dir;
    let best = -1, hub = null;
    for (const a of opt) for (const d of along(a)) {
      const n = near(c, d), s = n && (turns(n) && n.ax === a ? 3 : n.part === 'crank' ? 2 : n.part === 'handle' && n.ax === a ? 3 : 0);
      if (s > best) { best = s; c.ca = a; }
    }
    if (best < 3) for (const d of along(c.stroke)) {                 // or it is the rod itself, between an axle and what it pushes
      const n = near(c, d);
      if (turns(n) && n.ax !== c.stroke) { hub = n; c.ca = n.ax; break; }
    }
    if (best < 1 && !hub) { const n = DIRS.map(d => near(c, d)).find(turns); c.ca = n && n.ax !== c.stroke ? n.ax : opt[opt.length - 1]; }
    c.hub = hub; c.ax = c.ca;
    c.spin = !hub;
  }
  for (const c of cells) if (c.part === 'handle') {
    const movers = n => n && (turns(n) || SLIDE.has(n.part) || n.part === 'blade');
    let t = near(c, c.dir), d = c.dir;
    if (!movers(t)) for (const q of DIRS) { const n = near(c, q); if (movers(n)) { t = n; d = q; break; } }
    if (!movers(t)) { c.grip = 'idle'; continue; }
    c.target = t; c.reach = d;
    if (!turns(t)) c.grip = 'push';
    else if (AXES[t.ax].some((v, i) => v && d[i])) { c.grip = 'axle'; c.ax = t.ax; c.spin = true; }
    else c.grip = 'rim';
  }

  // ---- axles: runs of turning parts in line, then paddles on the rim ---------------------------------------
  const runs = [];
  const agree = (a, b) => !a.w || !b.w || Math.abs(a.w - b.w) < .06 * Math.abs(a.w) || Math.abs(a.w + b.w) < .06 * Math.abs(a.w);
  // a paddle on the rim of a wheel belongs to that wheel, not to an axle end it happens to touch
  const onRim = c => c.part === 'paddle' && across(c.ax).some(d => { const n = near(c, d); return n && n.part === 'wheel' && n.ax === c.ax && agree(n, c); });
  const inLine = (a, b) => agree(a, b) && (a.part === b.part || onRim(a) === onRim(b));
  for (const c of cells) if (turns(c) && !c.run) {
    const run = { ax: c.ax, cells: [], body: null };
    let s = c;
    for (let n; (n = near(s, v3.mul(AXES[c.ax], -1))) && turns(n) && n.ax === c.ax && !n.run && inLine(n, s);) s = n;
    for (let n = s; n && turns(n) && n.ax === c.ax && !n.run && (n === s || inLine(near(n, v3.mul(AXES[c.ax], -1)), n)); n = near(n, AXES[c.ax])) { n.run = run; run.cells.push(n); }
    run.solid = run.cells.some(n => n.part !== 'paddle' && n.part !== 'blade');
    runs.push(run);
  }
  const bodies = [];
  const body = run => { const b = { id: bodies.length, ax: run.ax, hub: run, at: run.cells[0].at, cells: [], w: 0, a: 0, k: 0, edges: [] }; bodies.push(b); return b; };
  const join = (run, b) => { run.body = b; for (const c of run.cells) { c.body = b; b.cells.push(c); } };
  for (const r of runs) if (r.solid) join(r, body(r));
  const rimOf = r => { for (const c of r.cells) for (const d of across(r.ax)) { const n = near(c, d); if (turns(n) && n.ax === r.ax && n.run.body && agree(n, c) && (n.part === 'wheel' || n.part === 'paddle' || n.part === 'shaft' || n.part === 'drum')) return n.run.body; } return null; };
  for (let go = true; go;) { go = false; for (const r of runs) if (!r.body) { const b = rimOf(r); if (b) { join(r, b); go = true; } } }
  for (const r of runs) if (!r.body) {
    join(r, body(r));
    for (let go = true; go;) { go = false; for (const q of runs) if (!q.body) { const b = rimOf(q); if (b) { join(q, b); go = true; } } }
  }
  for (const b of bodies) {
    const hub = b.hub.cells, src = [...b.cells].sort((p, q) => Math.abs(q.w) - Math.abs(p.w))[0];
    b.w = src ? src.w : 0;
    b.lo = Math.min(...hub.map(c => c.xyz[b.ax])); b.hi = Math.max(...hub.map(c => c.xyz[b.ax]));
    for (const c of b.cells) { b.lo = Math.min(b.lo, c.xyz[b.ax]); b.hi = Math.max(b.hi, c.xyz[b.ax]); }
  }
  // a crank that is only a rod lends its motion from the axle it reaches to
  for (const c of cells) if (c.part === 'crank') { c.axle = c.hub ? c.hub.body : c.body; c.centre = c.hub ? c.hub.at : c.at; }

  // ---- teeth, bevels and belts ------------------------------------------------------------------------------
  const ringFor = (c, r, lane) => { let g = c.rings.find(q => Math.abs(q.r - r) < .13 * r); if (!g) { g = { r, N: 0, lane: c.rings.length ? 1 : lane || 0 }; c.rings.push(g); } return g; };
  for (const c of cells) if (TOOTH.has(c.part)) c.rings = [];
  const ratio = (a, b) => {
    if (a.w && b.w) return Math.min(6, Math.max(1 / 6, Math.abs(b.w / a.w)));
    const R = c => c.part === 'pinion' ? 1 : 3;
    return R(a) / R(b);
  };
  const seen = new Set();
  for (const c of cells) if (c.rings) for (const d of DIRS) {
    const n = near(c, d);
    if (!n || !n.rings || n.body === c.body || seen.has(n.k + ':' + c.k)) continue;
    seen.add(c.k + ':' + n.k);
    const k = ratio(c, n);                                                  // speed of n over speed of c = r_c / r_n
    if (n.ax === c.ax) {
      if (d[c.ax]) continue;
      const r1 = k / (1 + k), g1 = ringFor(c, r1), r2 = 1 - g1.r, g2 = ringFor(n, r2, g1.lane);
      if (!g1.N) { const T = Math.max(32, Math.ceil(7 / Math.min(g1.r, r2)), g2.N ? Math.round(g2.N / r2) : 0); g1.N = Math.max(6, Math.round(g1.r * T)); }
      if (!g2.N) g2.N = Math.max(6, Math.round(g1.N * g2.r / g1.r));
      c.body.edges.push({ to: n.body, kind: 'mesh', c, n, g1, g2, d }); n.body.edges.push({ to: c.body, kind: 'mesh', c: n, n: c, g1: g2, g2: g1, d: v3.mul(d, -1) });
    } else if (d[c.ax] || d[n.ax]) {
      // bevel pair: cones meeting where the two axles cross. a = the gear whose own axle points at the other
      const [a, b, da] = d[c.ax] ? [c, n, d] : [n, c, v3.mul(d, -1)], kk = a === c ? k : 1 / k;
      if (a.bevel || b.bevel) continue;
      const big = .46, ra = kk >= 1 ? big : Math.max(.13, big * kk), rb = kk >= 1 ? Math.max(.13, big / kk) : big;
      const T = Math.max(44, Math.ceil(7 / Math.min(ra, rb))), Na = Math.max(7, Math.round(ra * T)), Nb = Math.max(7, Math.round(rb * T));
      a.bevel = { r: ra, N: Na, off: rb, side: da, own: true }; b.bevel = { r: rb, N: Nb, off: ra, side: null };
      const e = { kind: 'bevel', a, b, da };
      a.body.edges.push({ ...e, to: b.body }); b.body.edges.push({ ...e, to: a.body });
    }
  }
  // sides by side at one speed with nothing between them: a belt. Square to each other: small mitre wheels.
  const linked = (p, q) => { const S = new Set([p]), st = [p]; while (st.length) { const b = st.pop(); if (b === q) return true; for (const e of b.edges) if (!S.has(e.to)) { S.add(e.to); st.push(e.to); } } return false; };
  for (const c of cells) if (c.body) for (const d of DIRS) {
    const n = near(c, d);
    if (!n || !n.body || n.body === c.body || n.k < c.k || !c.w || !n.w || linked(c.body, n.body)) continue;
    if (Math.abs(Math.abs(c.w) - Math.abs(n.w)) > .06 * Math.abs(c.w)) continue;
    if (n.ax === c.ax && !d[c.ax]) { const e = { kind: 'belt', a: c, b: n }; c.body.edges.push({ ...e, to: n.body }); n.body.edges.push({ ...e, to: c.body }); }
    else if (n.ax !== c.ax && (d[c.ax] || d[n.ax])) {
      const [a, b, da] = d[c.ax] ? [c, n, d] : [n, c, v3.mul(d, -1)];
      if (a.bevel || b.bevel) continue;
      a.bevel = { r: .24, N: 12, off: .24, side: da, own: true, extra: a.part !== 'gear' && a.part !== 'pinion' }; b.bevel = { r: .24, N: 12, off: .24, side: null, extra: b.part !== 'gear' && b.part !== 'pinion' };
      const e = { kind: 'bevel', a, b, da };
      a.body.edges.push({ ...e, to: b.body }); b.body.edges.push({ ...e, to: a.body });
    }
  }
  // ---- walk each train from its busiest body, fixing speeds and tooth phases -------------------------------
  const done = new Set(), order = [...bodies].sort((p, q) => q.cells.length - p.cells.length || Math.abs(q.w) - Math.abs(p.w));
  let trains = 0;
  for (const root of order) if (!done.has(root)) {
    done.add(root); root.train = trains++;
    const queue = [root];
    while (queue.length) {
      const b = queue.shift();
      for (const e of b.edges) {
        const t = e.to;
        if (e.kind === 'bevel' && !e.b.bevel.side) {
          // the second cone sits on whichever side makes both turn the way they were measured to
          const s1 = -(e.da[0] + e.da[1] + e.da[2]), wa = e.a.body.w, wb = e.b.body.w;
          const s2 = wa * wb ? (-Math.sign(wa * wb) * s1) : -1;
          e.b.bevel.side = v3.mul(AXES[e.b.ax], -s2); e.b.bevel.s = s2; e.a.bevel.s = s1;
        }
        if (done.has(t)) continue;
        done.add(t); t.train = root.train;
        if (e.kind === 'belt') { t.w = b.w; t.a = b.a; }
        else if (e.kind === 'mesh') {
          const b1 = angleOf(e.d, b.ax), f1 = wrap01((b1 - b.a) * e.g1.N / TAU), b2 = angleOf(v3.mul(e.d, -1), t.ax);
          t.w = -b.w * e.g1.N / e.g2.N; t.a = b2 - TAU / e.g2.N * (.5 - f1);
        } else {
          const fa = e.a.body === b, G = fa ? e.a : e.b, H = fa ? e.b : e.a, sA = e.a.bevel.s, sB = e.b.bevel.s;
          // contact seen from the centre of each cone's face
          const dG = v3.mul(AXES[H.ax], fa ? sB : sA), dH = v3.mul(AXES[G.ax], fa ? sA : sB);
          const rot = -Math.sign(sA * sB), f1 = wrap01((angleOf(dG, G.ax) - b.a) * G.bevel.N / TAU);
          t.w = rot * b.w * G.bevel.N / H.bevel.N * bevelSign(G, H, dG, dH) * rot;
          const same = Math.sign(t.w) === Math.sign(b.w) || !b.w, f2 = same ? f1 - .5 : .5 - f1;
          t.a = angleOf(dH, H.ax) - TAU / H.bevel.N * f2;
        }
        queue.push(t);
      }
    }
  }

  // ---- things that go to and fro -----------------------------------------------------------------------------
  const slides = c => c && (SLIDE.has(c.part) || (c.part === 'blade' && !c.spin) || (c.part === 'handle' && c.grip === 'push'));
  const sliders = [], start = (c, how) => { if (c.slide) return; c.slide = { c, id: sliders.length, ...how }; sliders.push(c.slide); flow.push(c); };
  const flow = [];
  const e3 = (p, q) => v3.sub(q.xyz, p.xyz);
  for (const k of cells) if (k.part === 'crank' && k.axle) {
    for (const s of [1, -1]) {
      const e = v3.mul(k.strokeDir, s), n = near(k, e);
      if (!slides(n) || n.slide || k.drives) continue;
      const u = n.part === 'handle' ? e : n.dir;
      const par = Math.abs(v3.dot(u, e)) > .5, flat = Math.abs(v3.dot(u, AXES[k.ax])) > .5;
      k.drives = n;
      start(n, { how: par ? 'rod' : flat ? 'swash' : 'yoke', crank: k, e, u: par ? e : u });
    }
  }
  const pushOn = () => {
    while (flow.length) {
      const c = flow.shift(), s = c.slide;
      for (const d of DIRS) {
        const n = near(c, d);
        if (!slides(n) || n.slide) continue;
        const u = n.part === 'handle' ? null : n.dir;
        const onLine = Math.abs(v3.dot(d, s.u)) > .5;
        if (u && !onLine && Math.abs(v3.dot(d, u)) < .5 && c.part !== 'handle') continue;     // merely beside each other
        if (!u || Math.abs(v3.dot(u, s.u)) > .5) start(n, { how: 'stiff', from: c, u: s.u });
        else start(n, { how: 'bell', from: c, u, e: onLine ? v3.mul(d, Math.sign(v3.dot(d, s.u)) || 1) : s.u, on: onLine && v3.dot(d, s.u) > 0 ? 1 : -1 });
      }
    }
  };
  pushOn();
  const free = ['piston', 'blade', 'hammer', 'weight', 'spring', 'handle'];
  for (const p of free) for (const c of cells) if (c.part === p && slides(c) && !c.slide) {
    const rot = DIRS.map(d => near(c, d)).find(n => n && n.body && n.ax !== c.ax && !(n.part === 'handle'));
    const hand = cells.find(h => h.part === 'handle' && h.grip === 'push' && h.target === c);
    if (rot && rot.w && c.w && !hand && p !== 'piston') start(c, { how: 'cam', body: rot.body, by: rot, u: p === 'handle' ? c.reach : c.dir });
    else start(c, { how: 'free', w: c.w || (hand ? hand.w : 0), u: p === 'handle' ? c.reach : c.dir });
    pushOn();
  }
  return { cells, get, near, bodies, sliders, trains, DIRS, across, along, turns };
}

/** +1 or -1: does H turn the same way about its axis as G, given where their faces touch? */
function bevelSign(G, H, dG, dH) {
  // the rims share a velocity at the contact: wG aG x (dG rG) = wH aH x (dH rH)
  const vG = v3.cross(AXES[G.ax], dG), vH = v3.cross(AXES[H.ax], dH);
  return Math.sign(v3.dot(vG, vH)) || 1;
}
