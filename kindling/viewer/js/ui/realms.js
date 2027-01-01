// Room for the names of the peoples on the map of the peoples: whose colour lies where on the screen, by the rule the globe paints it with (DyeBake in
// shaders/globe-bake.js), read every STEP pixels; and from that the place of a name: across its own land where that is wide enough, else beside it, on
// ground that is nobody's or in the sea, with a line that leads in. Never on the land of others.
import * as THREE from 'three';
import { coarse } from './coarse.js';
import { hits, crosses, cut, STAY } from './place.js';
import { shared } from '../shaders/globe-common.js';

const STEP = 10, RIM = .32;
/** How far the land of a town of so many people goes (radians), and how much its word counts: as in DyeBake.threads. */
export const reachOf = pop => { const big = Math.min(1, Math.log10(1 + pop) / 3.6); return [(15 + 17 * big) / 300 * 1.6, .55 + .45 * big]; };
/** What a town claims of a place r2 (distance / reach, squared) away: [near, wide]. */
export const claim = (r2, weight) => { const q = r2 * 2.56, w = q < 1 ? Math.exp(-q * 3.2) * (1 - q) * weight * .5 : 0; return [w, r2 < 1 ? Math.exp(-r2 * 2.4) * (1 - r2) * (1 - r2) * weight * .25 : 0]; };
export const inked = (near, wide) => Math.min(1, near) * 2 + Math.max(0, Math.min(1, wide) * 2 - .42) * .9 > RIM;

/** The xyz of the shaders' noise(p) (NOISE_GLSL): out += amp * it. */
function swing(img, x, y, z, amp, out) {
  const n = img.width, m = n - 1, D = img.data; x = x * n / 16 - .5; y = y * n / 16 - .5; z = z * n / 16 - .5; const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), u = x - i, v = y - j, w = z - k;
  for (let c = 0; c < 8; c++) { const o = (((k + (c >> 2)) & m) * n * n + ((j + (c >> 1 & 1)) & m) * n + ((i + (c & 1)) & m)) * 4, q = (c & 1 ? u : 1 - u) * (c & 2 ? v : 1 - v) * (c & 4 ? w : 1 - w) * amp; out.x += (D[o] / 127.5 - 1) * q; out.y += (D[o + 1] / 127.5 - 1) * q; out.z += (D[o + 2] / 127.5 - 1) * q; }
}

export function create(ctx) {
  const { rig, view } = ctx, C = coarse(ctx), v = new THREE.Vector3(), E = rig.eye; let W = 0, H = 0, own = new Int16Array(0), key = '';
  const e1 = new THREE.Vector3(), g1 = new THREE.Vector3(), S = { near: 0, wide: 0, who: -1 };
  const claims = (p, T) => { let most = 0; S.near = S.wide = 0; S.who = -1; for (const q of T) { const x = p.x - q[0], y = p.y - q[1], z = p.z - q[2], r2 = (x * x + y * y + z * z) / q[3]; if (r2 >= 1) continue; const [w, z2] = claim(r2, q[4]); S.near += w; S.wide += z2; if (w + z2 > most) { most = w + z2; S.who = q[5]; } } return S.who; };
  /** Whose the place v is, or -1: the line round a land swings, and a border between two peoples wanders, both as in DyeBake. */
  function whose(T) {
    const N = shared(ctx).uniforms.uNoise.value.image, a = g1.set(0, 0, 0); swing(N, v.x * 9 + 5, v.y * 9 + 5, v.z * 9 + 5, .022, a); swing(N, v.x * 21, v.y * 21, v.z * 21, .0075, a); e1.copy(a).addScaledVector(v, 1 - v.dot(a)).normalize(); const mine = claims(e1, T); if (mine < 0 || !inked(S.near, S.wide)) return -1;
    const t = Math.max(0, Math.min(1, (S.near - .16) / .18)), free = 1 - t * t * (3 - 2 * t); if (free <= 0) return mine; a.set(0, 0, 0); swing(N, v.x * 15 + 9, v.y * 15 + 9, v.z * 15 + 9, .062 * free, a); swing(N, v.x * 27, v.y * 27, v.z * 27, .030 * free, a);
    a.addScaledVector(e1, 1 - e1.dot(a)).normalize(); const there = claims(a, T); return there < 0 ? mine : there;
  }
  /** In steps. Fills `own`: -1 nobody's land, -2 not the planet, else the number of the people. towns: [{dir, pop, who}] */
  function* survey(towns, stamp) {
    const k = [stamp, view.w, view.h, C.of !== null, ...[E, rig.right, rig.up].flatMap(q => [q.x, q.y, q.z].map(x => x.toFixed(5))), rig.shift.x | 0, rig.shift.y | 0].join(); if (k === key) return; key = k;
    W = Math.ceil(view.w / STEP); H = Math.ceil(view.h / STEP); if (own.length !== W * H) own = new Int16Array(W * H);
    const t = Math.tan(rig.fov * Math.PI / 360) / (view.h / 2), dry = C.ready(), c = E.lengthSq() - 1, T = towns.map(q => { const [reach, weight] = reachOf(q.pop); return [q.dir.x, q.dir.y, q.dir.z, reach * reach, weight, q.who]; });
    // the eye as it is now: this goes on over several pictures, while the camera moves
    const e = E.clone(), R = rig.right.clone(), U = rig.up.clone(), B = rig.back.clone(), sx = rig.shift.x, sy = rig.shift.y, w0 = view.w / 2, h0 = view.h / 2;
    for (let j = 0; j < H; j++) { yield; for (let i = 0; i < W; i++) {
      const a = ((i + .5) * STEP - w0 - sx) * t, b = (h0 + sy - (j + .5) * STEP) * t, o = j * W + i; v.copy(B).multiplyScalar(-1).addScaledVector(R, a).addScaledVector(U, b).normalize(); const m = v.dot(e), D = m * m - c; if (D < 0 || m > 0) { own[o] = -2; continue; } v.multiplyScalar(-m - Math.sqrt(D)).add(e);
      own[o] = !dry || (C.read(v.x, v.y, v.z), C.coast > 0) ? whose(T) : -1;
    } }
  }
  const at = (x, y) => { const i = Math.floor(x / STEP), j = Math.floor(y / STEP); return i < 0 || j < 0 || i >= W || j >= H ? -2 : own[j * W + i]; };
  /** Of a box, how much is the land of `who`, how much that of others, and how much is no planet. */
  function shares(b, who, pad = 0) { let n = 0, mine = 0, theirs = 0, sky = 0; for (let y = b[1] - pad; ; y += STEP / 2) { y = Math.min(y, b[3] + pad); for (let x = b[0] - pad; ; x += STEP / 2) { x = Math.min(x, b[2] + pad); const o = at(x, y); n++; if (o === who) mine++; else if (o >= 0) theirs++; else if (o === -2) sky++; if (x >= b[2] + pad) break; } if (y >= b[3] + pad) break; } return [mine / n, theirs / n, sky / n]; }
  /** In steps. Where the name of `who` goes, w x h large: {x, y (its middle), lead: null | [x, y, u, v], small: written in the smaller size}, or null.
   *  heart: the middle of its towns; was: where it stands now, {x, y, small, lead}, or null; live: the map moves under it, so a new place needs room to spare, and it stays where it is ({stays: true}) while that will do; w2, h2: its smaller size; lines: those to other names. First every name that fits is written across
   *  its land; the others come after the towns have theirs (`beside`), for they can stand anywhere round about. */
  function* find(who, w, h, w2, h2, heart, was, hard, boxes, lines, beside, live) {
    const cells = []; for (let o = 0; o < own.length; o++) if (own[o] === who) cells.push([(o % W + .5) * STEP, (Math.floor(o / W) + .5) * STEP]); if (!cells.length) return null;
    const boxOf = (x, y, w, h) => [x - w / 2, y - h / 2, x + w / 2, y + h / 2], clear = (b, e = live ? 14 : 6, p = live ? 10 : 4, o = live ? 4 : 2) => b[0] >= e && b[1] >= e && b[2] <= view.w - e && b[3] <= view.h - e && !hard.some(q => hits(b, q, p)) && !boxes.some(q => hits(b, q, o)); let best = null, low = Infinity;
    const stay = (x, y) => was && Math.hypot(x - was.x, y - was.y) < STEP * 1.5 ? 34 : 0;
    // may it stay? What it touches counts, not what comes near; and somewhere else must be much better
    let here = Infinity; if (was && live) { const a = was.small ? w2 : w, b = was.small ? h2 : h, full = boxOf(was.x, was.y, a, b); if (clear(full, STAY.edge, STAY.hard, STAY.box)) {
      if (!was.lead) { const [mine, theirs] = shares(boxOf(was.x, was.y, a - 8, b - 10), who); if (mine >= .8 && theirs <= .04) here = Math.hypot(was.x - heart[0], (was.y - heart[1]) * 1.3) + (was.small ? 60 : 0); }
      else if (beside) { const [, theirs, sky] = shares(full, who), l = was.lead; if (theirs <= .03 && sky <= .03 && at(l[0], l[1]) === who && !boxes.some(q => crosses(q, ...l, -1)) && !lines.some(o => crosses(full, ...o) || cut(o, l))) return { stays: true }; }
    } }
    // across its own land. Four corners tell most places from hopeless ones
    let n = 0; const corners = (x, y, w, h, f) => f(at(x - w / 2, y - h / 2)) + f(at(x + w / 2, y - h / 2)) + f(at(x - w / 2, y + h / 2)) + f(at(x + w / 2, y + h / 2)), mineAt = o => o === who ? 1 : 0, badAt = o => o !== who && o !== -1 ? 1 : 0;
    if (!beside) for (const small of [false, true]) { const a = small ? w2 : w, b = small ? h2 : h; for (const [x, y] of cells) { if (++n % 60 === 0) yield; const c = Math.hypot(x - heart[0], (y - heart[1]) * 1.3) + (small ? 60 : 0) - stay(x, y); if (c >= low || corners(x, y, a - 8, b - 10, mineAt) < 3) continue; const box = boxOf(x, y, a - 8, b - 10), [mine] = shares(box, who); if (mine < .93 || shares(box, who, 6)[1] > 0) continue; const full = boxOf(x, y, a, b); if (!clear(full)) continue; low = c; best = { x, y, lead: null, small, box: full }; } }
    if (!beside) return here < Infinity && low > here - 70 ? { stays: true } : best;
    // beside it: from every point of its land that is well inside, or as far inside as there is, outwards
    const deep = cells.map(([x, y]) => { let n = 0; for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) if (at(x + i * STEP, y + j * STEP) === who) n++; return [x, y, n]; }), most = Math.max(...deep.map(c => c[2])), inner = deep.filter(c => c[2] >= Math.min(most, 8)), apart = inner.filter(c => !boxes.some(q => q[5] && Math.hypot((q[0] + q[2]) / 2 - c[0], (q[1] + q[3]) / 2 - c[1]) < 15)), from = apart.length ? apart : inner;          // a line that ends at a town names the town
    for (let a = 0; a < 24; a++) for (let far = 18; far <= 150; far += 12) { const ux = Math.cos(a * Math.PI / 12), uy = Math.sin(a * Math.PI / 12); yield; for (let i = 0; i < from.length; i += Math.max(1, from.length >> 4)) {
      const [px, py] = from[i], x = px + ux * (far + w2 / 2 * Math.abs(ux)), y = py + uy * (far + h2 / 2), c = far * 1.4 + Math.hypot(px - heart[0], py - heart[1]) * .3 - stay(x, y); if (c >= low || corners(x, y, w2, h2, badAt)) continue; const box = boxOf(x, y, w2, h2); if (!clear(box)) continue; const [mine, theirs, sky] = shares(box, who, 5); if (theirs > 0 || sky > 0 || mine > .3) continue;
      const u = Math.max(box[0] + 2, Math.min(box[2] - 2, px)), v = Math.max(box[1] + 4, Math.min(box[3] - 4, py)), l = Math.hypot(u - px, v - py); if (l < 8 || boxes.some(q => crosses(q, px, py, u, v, 1)) || lines.some(o => crosses(box, ...o, 2) || cut(o, [px, py, u, v]))) continue; let over = false; for (let s = 0; s < l; s += 4) { const o = at(px + (u - px) * s / l, py + (v - py) * s / l); if (o >= 0 && o !== who) { over = true; break; } } if (over) continue;
      low = c; best = { x, y, lead: [px, py, u, v], small: true, box };
    } }
    return best;
  }
  return { survey, find, at, shares, STEP };
}
