// Where everything in a town stands. Pure arithmetic from the site's uid and the lie of the land: the same town
// comes out on every visit, at every time and in every direction of scrubbing. Nothing here depends on how big the
// town is: each thing has a category and an index, and is there while the count of its category (homes, stores,
// water works, ...) exceeds the index. So a town grows from its hearth outwards simply by raising numbers.
//
// Metres around the middle of the site's cell. x east, z south, yaw about y (0 = the front looks to +z).
// Items are [kind, x, z, yaw, size, height, category, index, seed 0..1].
import { hash } from './land/noise.js';
const seeded = seed => { let i = 0; return () => hash(seed, ++i, 77); };
// The plan as it was before the land module. To be deleted with the last layer that uses `laying`.

export const CAT = { home: 0, store: 1, water: 2, wind: 3, fire: 4, crew: 5, field: 6, pit: 7 };
export const MAX = { home: 420, store: 26, water: 8, wind: 7, fire: 8, crew: 6, field: 260, pit: 3 };
export const KIND = ['hut', 'gable', 'hip', 'store', 'hall', 'shed', 'mill', 'windmill', 'furnace', 'headframe', 'well', 'stall', 'stack', 'pile', 'boat', 'bridge', 'weir', 'jetty', 'heap', 'bush'];
/** Ground paint. Same item layout, with size = length and height = width in metres. */
export const PAINT = { street: 0, yard: 1, field: 2, pit: 3, green: 4 };

const sin = Math.sin, cos = Math.cos, PI = Math.PI;

/** How many homes stand for `pop` people: about one for every five or six in a village, fewer drawn in a city. */
export const homes = pop => { const h = pop / 5.5; return pop <= 0 ? 0 : Math.min(MAX.home, Math.max(1, h / Math.pow(1 + Math.pow(h / 330, 1.3), .5))); };

/** Circles in a wrapped grid of 12 m squares, to ask quickly whether a spot is free. */
class Near {
  constructor(max) { this.head = new Int16Array(128 * 128).fill(-1); this.next = new Int16Array(max); this.c = new Float64Array(max * 3); this.n = 0; this.max = max; }
  add(x, z, r) { if (this.n >= this.max) return; const i = this.n++, k = (Math.floor(x / 12) & 127) * 128 + (Math.floor(z / 12) & 127); this.c[i * 3] = x; this.c[i * 3 + 1] = z; this.c[i * 3 + 2] = r; this.next[i] = this.head[k]; this.head[k] = i; }
  hit(x, z, r) {
    const { head, next, c } = this, a = Math.floor(x / 12), b = Math.floor(z / 12);
    for (let i = a - 2; i <= a + 2; i++) for (let j = b - 2; j <= b + 2; j++) for (let k = head[(i & 127) * 128 + (j & 127)]; k >= 0; k = next[k]) { const o = k * 3, dx = c[o] - x, dz = c[o + 1] - z, R = c[o + 2] + r; if (dx * dx + dz * dz < R * R) return true; }
    return false;
  }
}
/** Where a town begins: beside its river, never in it. */
function seat(uid, river) {
  const R = seeded(uid * 7919 + 13), half = river ? river.half : 0, rx = river ? cos(river.angle) : 1, rz = river ? sin(river.angle) : 0;
  const side = R() < .5 ? 1 : -1, nx = -rz * side, nz = rx * side;                 // towards the town's own bank
  const off = river ? half + 40 + R() * 14 : 0;
  return { R, half, rx, rz, nx, nz, px: nx * off, pz: nz * off };                   // p: the hearth
}
/** The hearth alone, long before the rest is laid out. */
export function hearthOf(uid, river) { const s = seat(uid, river); return { x: s.px, z: s.pz }; }
/** arms: directions (radians, atan2(z, x)) in which roads leave. river: {angle, half} or null, through (0, 0). */
export function layout(uid, arms, river) { const g = laying(uid, arms, river); for (;;) { const r = g.next(); if (r.done) return r.value; } }
/** The same in small steps, so that a picture need not wait for a whole town: each next() is about a millisecond of work. */
export function* laying(uid, arms, river) {
  const { R, half, rx, rz, nx, nz, px, pz } = seat(uid, river), items = [], paint = [], add = (...a) => items.push(a), lay = (...a) => paint.push(a);
  const across = (x, z) => x * nx + z * nz;                                         // > half: town side; < -half: far bank
  const wet = (x, z, m) => river && Math.abs(across(x, z)) < half + m;

  // ---- who stands where: a coarse hash of circles --------------------------------------------------------------
  const taken = new Near(1200), lanes = new Near(1600);
  const free = (x, z, r) => !taken.hit(x, z, r), take = (x, z, r) => taken.add(x, z, r);
  take(px, pz, 15);

  // ---- streets ------------------------------------------------------------------------------------------------
  const streets = [];
  const bridgeable = half > 0 && half < 48;
  let bridge = null;
  const walk = (x, z, dir, length, from, main) => {
    const pts = [[x, z, from]], bend = (R() - .5) * .10, wig = R() * 9;
    for (let s = 0; s < length; s += 12) {
      dir += bend * .35 + sin(s * .031 + wig) * .055;
      const qx = x + cos(dir) * 12, qz = z + sin(dir) * 12;
      if (wet(qx, qz, 7)) {
        if (!main || !bridgeable || Math.abs(across(qx, qz)) >= half + 7) break;
        if (bridge && Math.hypot(bridge.x - qx, bridge.z - qz) > half + 50) break;
        // straight over, square to the water
        const start = across(x, z), sgn = start > 0 ? -1 : 1, gap = Math.abs(start) + half + 9;
        bridge ||= { x: x - nx * start, z: z - nz * start };
        x += nx * sgn * gap; z += nz * sgn * gap; dir = Math.atan2(nz * sgn, nx * sgn) + (R() - .5) * .5;
        pts.push([x, z, from + s + gap, true]);
        s += gap;
        continue;
      }
      if (s > 20 && lanes.hit(qx, qz, 13)) { pts.push([qx, qz, from + s + 12]); break; }
      x = qx; z = qz; pts.push([x, z, from + s + 12]);
    }
    const st = { pts, main }; streets.push(st); for (let i = 2; i < pts.length; i++) lanes.add(pts[i][0], pts[i][1], 0);
    return st;
  };
  const ways = arms.slice(0, 6);
  while (ways.length < 3) {                                                            // a village without neighbours still has lanes
    const a = R() * 2 * PI;
    if (ways.every(b => Math.abs(Math.atan2(sin(a - b), cos(a - b))) > .8) || R() < .05) ways.push(a);
  }
  if (river) ways.push(river.angle + (R() - .5) * .1, river.angle + PI + (R() - .5) * .1);
  const mains = ways.map((a, i) => walk(px + cos(a) * 13, pz + sin(a) * 13, a, 330 - i * 22, 13 + Math.max(0, i - 1) * 26, true));
  // a ring lane grows once the town is big enough, and side lanes off every arm
  yield;
  for (const m of mains) {
    let flip = R() < .5 ? 1 : -1;
    for (let i = 2 + Math.floor(R() * 2); i < m.pts.length - 1; i += 3 + Math.floor(R() * 2.2)) {
      const p = m.pts[i], b = m.pts[i - 1]; if (p[3] || m.pts[i + 1][3]) continue;
      const a = Math.atan2(p[1] - b[1], p[0] - b[0]);
      for (const f of R() < .4 ? [1, -1] : [flip]) walk(p[0], p[1], a + f * (PI / 2 + (R() - .5) * .35), 45 + R() * 95, p[2] + 6, false);
      flip = -flip;
    }
  }

  yield;
  // ---- works, before homes fill the ground ------------------------------------------------------------------------
  const works = [[], [], [], [], [], []];
  const work = (cat, kind, x, z, yaw, r) => { const list = works[cat]; list.push({ x, z, yaw }); add(kind, x, z, yaw, 1, .92 + R() * .2, cat, list.length - 1, R()); take(x, z, r); };
  const face = (x, z) => Math.atan2(px - x, pz - z);                                  // the front towards the hearth
  if (river) {
    // the wheel (local +x) hangs over the water
    const yaw = Math.atan2(nz, -nx);
    for (let i = 0; i < 40 && works[2].length < MAX.water; i++) {
      const s = (i & 1 ? 1 : -1) * (26 + (i >> 1) * 23 + R() * 6), d = half + 4.1;
      const x = rx * s + nx * d, z = rz * s + nz * d;
      if (!free(x, z, 8) || bridge && Math.hypot(bridge.x - x, bridge.z - z) < half + 14) continue;
      work(2, 'mill', x, z, yaw, 8);
    }
    const s = 118 + R() * 20;
    if (half < 40) add('weir', -rx * s, -rz * s, Math.atan2(-nz, nx), half * 2 + 4, 1, 2, 2, R());
  }
  if (bridge) for (const s of [1, -1]) take(bridge.x + nx * s * (half + 9), bridge.z + nz * s * (half + 9), 9);      // the way on and off stays clear
  const smoky = R() * 2 * PI;
  for (let i = 0; i < 60 && works[4].length < MAX.fire; i++) {
    const a = smoky + (R() - .5) * 1.3, d = 72 + i * 2.6 + R() * 26, x = px + cos(a) * d, z = pz + sin(a) * d;
    if (wet(x, z, 14) || across(x, z) < 0 && river || !free(x, z, 9.5)) continue;
    work(4, 'furnace', x, z, face(x, z), 9.5);
  }
  for (let i = 0; i < 80 && works[3].length < MAX.wind; i++) {
    const a = smoky + PI + (R() - .5) * 4.2, d = 120 + R() * 150, x = px + cos(a) * d, z = pz + sin(a) * d;
    if (wet(x, z, 16) || !free(x, z, 13)) continue;
    work(3, 'windmill', x, z, R() * 2 * PI, 13);
  }
  for (let i = 0; i < 60 && works[5].length < MAX.crew; i++) {
    const a = R() * 2 * PI, d = 27 + i * 1.4 + R() * 12, x = px + cos(a) * d, z = pz + sin(a) * d;
    if (wet(x, z, 12) || !free(x, z, 7)) continue;
    work(5, 'shed', x, z, face(x, z), 7);
  }
  works.forEach((list, c) => list.forEach((w, i) => lay('yard', w.x, w.z, w.yaw, c === 3 ? 22 : 19, c === 3 ? 22 : 16, c, i, R())));
  // the pit, well away from the hearth
  let pit = null;
  for (let i = 0; i < 40 && !pit; i++) { const a = smoky + (R() - .5) * 2.4, d = 270 + R() * 90, x = px + cos(a) * d, z = pz + sin(a) * d; if (!wet(x, z, 60) && !(river && across(x, z) < 0)) pit = { x, z }; }
  if (pit) {
    take(pit.x, pit.z, 46);
    for (let i = 0; i < 3; i++) lay('pit', pit.x + (R() - .5) * 26 * i, pit.z + (R() - .5) * 26 * i, R() * PI, 62 + i * 16, 52 + i * 12, CAT.pit, i, R());
    add('headframe', pit.x + 6, pit.z - 24, R() * PI, 1, 1, CAT.pit, 0, R()); add('headframe', pit.x - 32, pit.z + 10, R() * PI, .85, .85, CAT.pit, 1.5, R());
    for (let i = 0; i < 6; i++) { const a = R() * 2 * PI, d = 42 + R() * 16; add('heap', pit.x + cos(a) * d, pit.z + sin(a) * d, R() * PI, 1 + R() * .9, 1 + R() * .6, CAT.pit, i * .45, R()); }
    streets.push({ pts: line(px, pz, pit.x, pit.z, 14, R), main: false, cat: CAT.pit });
  }

  yield;
  // ---- homes along the lanes, nearest to the hearth first ------------------------------------------------------------
  const lots = [];
  for (const st of streets) {
    if (st.cat !== undefined) continue;
    for (let i = 1; i < st.pts.length; i++) {
      const [ax, az, da] = st.pts[i - 1], [bx, bz, db, over] = st.pts[i]; if (over) continue;
      const a = Math.atan2(bz - az, bx - ax);
      for (const s of [1, -1]) {
        const back = (st.main ? 10 : 8.5) + R() * 3, t = .3 + R() * .4;
        const x = ax + (bx - ax) * t - sin(a) * back * s, z = az + (bz - az) * t + cos(a) * back * s;
        lots.push({ x, z, yaw: Math.atan2(sin(a) * s, -cos(a) * s) + (R() - .5) * .22, d: (da + (db - da) * t) * (1 + R() * .5) + R() * 34 + (st.main ? 0 : 16), st, i, r: R(), q: R() });
      }
    }
  }
  // gardens behind get filled in late
  const infill = lots.length;
  for (let i = 0; i < infill; i++) { const l = lots[i], b = 15 + l.q * 5; lots.push({ x: l.x - sin(l.yaw) * b, z: l.z - cos(l.yaw) * b, yaw: l.yaw + (l.r - .5) * .6, d: l.d * 1.12 + 24, st: l.st, i: l.i, r: l.q, q: l.r }); }
  lots.sort((a, b) => a.d - b.d);
  const far = new Float32Array(MAX.home + 1).fill(24);
  let home = 0, store = 0, reach = 24;
  yield;
  let step = 0;
  for (const l of lots) {
    if (home >= MAX.home) break;
    if (++step % 60 === 0) yield;
    if (wet(l.x, l.z, 9)) continue;
    const isHall = home === 3, isStore = !isHall && store < MAX.store && home >= store * 12 + 6, size = isHall ? 11 : 6.3;
    if (!free(l.x, l.z, size)) continue;
    take(l.x, l.z, size);
    l.st.pts[l.i].need = Math.min(l.st.pts[l.i].need ?? 1e9, home);
    if (isStore) { add('store', l.x, l.z, l.yaw, .95 + l.r * .3, .95 + l.q * .25, CAT.store, store++, R()); continue; }
    const kind = isHall ? 'hall' : l.r < .30 + home / 1500 ? 'hut' : l.r < .78 ? 'gable' : 'hip';
    add(kind, l.x, l.z, l.yaw, isHall ? 1 : .86 + l.q * .3, isHall ? 1 : .85 + R() * .35, CAT.home, home, R());
    reach = Math.max(reach, Math.hypot(l.x - px, l.z - pz)); far[home] = reach;
    // something beside the house
    const u = R(), bx = l.x + cos(l.yaw) * (6.5 + R() * 2) , bz = l.z - sin(l.yaw) * (6.5 + R() * 2);
    if (u < .5 && free(bx, bz, 1.6) && !wet(bx, bz, 3)) add(u < .2 ? 'pile' : u < .34 ? 'stack' : 'bush', bx, bz, R() * 6, .8 + R() * .5, .8 + R() * .5, CAT.home, home + 2, R());
    home++;
  }
  for (let i = home; i <= MAX.home; i++) far[i] = reach;

  yield;
  // ---- lanes appear with the first house that needs them ----------------------------------------------------------------
  for (const st of streets) {
    let need = 1e9;
    if (st.cat === undefined) for (let i = st.pts.length - 1; i > 0; i--) { need = Math.min(need, st.pts[i].need ?? 1e9); st.pts[i].on = need; }
    for (let i = 1; i < st.pts.length; i++) {
      const [ax, az] = st.pts[i - 1], [bx, bz, , over] = st.pts[i], on = st.cat === undefined ? st.pts[i].on : .2;
      if (on > MAX.home) break;
      const len = Math.hypot(bx - ax, bz - az), x = (ax + bx) / 2, z = (az + bz) / 2, yaw = Math.atan2(-(bz - az), bx - ax);
      if (over) { if (bridge && !bridge.done) { bridge.done = true; add('bridge', x, z, yaw, len, st.main ? 1 : .7, CAT.home, Math.max(6, on - 1), R()); } continue; }
      lay('street', x, z, yaw, len + 5, st.main ? 7 : 4.6, st.cat ?? CAT.home, Math.max(0, on - 2), R());
    }
  }
  lay('yard', px, pz, 0, 38, 36, CAT.home, 0, R());
  add('well', px + 4, pz + 3, 0, 1, 1, CAT.home, 2, R());
  for (let i = 0; i < 9; i++) { const a = i / 9 * 2 * PI + R() * .2; add('stall', px + cos(a) * 11.5, pz + sin(a) * 11.5, Math.atan2(-cos(a), -sin(a)), 1, 1, CAT.home, 14 + i * 9, R()); }
  if (river) {
    const jx = nx * (half - 1), jz = nz * (half - 1), yaw = Math.atan2(nz, -nx);
    for (let i = 0; i < 4; i++) { const s = (R() - .5) * 60 + (i - 1.5) * 34; if (bridge && Math.hypot(bridge.x - rx * s, bridge.z - rz * s) < 12) continue; if (i < 2) add('jetty', jx + rx * s, jz + rz * s, yaw, 1, 1, CAT.home, 10 + i * 30, R()); add('boat', nx * (half - 5) * (half > 7 ? 1 : .2) + rx * (s + 5), nz * (half - 5) * (half > 7 ? 1 : .2) + rz * (s + 5), Math.atan2(-rz, rx) + (R() - .5) * .3, .9 + R() * .4, 1, CAT.home, 8 + i * 22, R()); }
  }

  yield;
  // ---- fields: blocks of strips, each block ploughed its own way ------------------------------------------------------------
  const plots = [], B = 122, tw = R() * PI, tc = cos(tw), ts = sin(tw);
  for (let i = -5; i <= 5; i++) for (let j = -5; j <= 5; j++) {
    if (j === -5 && i % 3 === 0) yield;
    const u = (i + (j & 1) * .5 + (R() - .5) * .10) * B, w = (j + (R() - .5) * .10) * B * .98, x = px + tc * u - ts * w, z = pz + ts * u + tc * w, d = Math.hypot(x - px, z - pz);
    if (d > 610 || pit && Math.hypot(pit.x - x, pit.z - z) < 96) continue;
    const yaw = -tw + (R() - .5) * .30 + (R() < .5 ? PI / 2 : 0), n = 3 + Math.floor(R() * 3), len = 100 + R() * 12, c = cos(yaw), s = sin(yaw);
    for (let k = 0; k < n; k++) {
      const wd = 108 / n, o = (k - (n - 1) / 2) * wd, l = len * (.86 + R() * .14), sh = (R() - .5) * 7, fx = x + s * o + c * sh, fz = z + c * o - s * sh;
      if ([-1, -.5, 0, .5, 1].some(q => wet(fx + c * q * l / 2, fz - s * q * l / 2, 9 + wd / 2))) continue;
      plots.push({ x: fx, z: fz, yaw, w: wd - 2.6, l, d: d + k * 6 + R() * 50 });
    }
  }
  yield;
  plots.sort((a, b) => a.d - b.d);
  plots.slice(0, MAX.field).forEach((p, i) => { lay('field', p.x, p.z, p.yaw, p.l, p.w, CAT.field, i, R()); });
  return { uid, items, paint, far, homes: home, works, pit, half, hearth: { x: px, z: pz }, bank: { x: nx, z: nz }, river, arms: mains.map(m => m.pts) };
}

function line(ax, az, bx, bz, step, R) {
  const n = Math.max(2, Math.round(Math.hypot(bx - ax, bz - az) / step)), out = [], a = (R() - .5) * 46, dx = bx - ax, dz = bz - az, l = Math.hypot(dx, dz);
  for (let i = 1; i <= n; i++) { const t = i / n, w = sin(t * PI) * a; out.push([ax + dx * t - dz / l * w, az + dz * t + dx / l * w, t * l]); }
  return out;
}
