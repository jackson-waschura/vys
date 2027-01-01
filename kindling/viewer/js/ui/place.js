// Where a name goes beside its spot on the map. Pure arithmetic, in pixels, so that Node can test it (tests/picture/names.mjs).
// As a map maker does it: close beside the spot, right of it if possible, else on another side or a corner; and where neighbours leave no room,
// a little way off with a thin line leading to it. The great names are placed first, so it is the small ones that give way.
// A box is [left, top, right, bottom, id, is it a spot, and how it moves: x, y]; boxes with the id of the name itself (its own spot) do not count.
export const hits = (a, b, room) => a[0] < b[2] + room && a[2] > b[0] - room && a[1] < b[3] + room && a[3] > b[1] - room;
const near = (b, x, y) => Math.hypot(Math.max(b[0] - x, 0, x - b[2]), Math.max(b[1] - y, 0, y - b[3]));
/** Does the line from (x, y) to (u, v) touch the box? */
export function crosses(b, x, y, u, v, room = 0) {
  let lo = 0, hi = 1; for (const [p, d, l, h] of [[x, u - x, b[0] - room, b[2] + room], [y, v - y, b[1] - room, b[3] + room]]) { if (Math.abs(d) < 1e-9) { if (p < l || p > h) return false; continue; } let s = (l - p) / d, t = (h - p) / d; if (s > t) [s, t] = [t, s]; lo = Math.max(lo, s); hi = Math.min(hi, t); if (lo > hi) return false; }
  return true;
}
// right, left, above, below; the four corners; above and below, pushed to one side
const CLOSE = [[1, 0], [-1, 0], [0, -1], [0, 1], [.72, -.72], [.72, .72], [-.72, -.72], [-.72, .72], [0, -1, .3], [0, 1, .3], [0, -1, -.3], [0, 1, -.3]], TURN = 16, FAR = [15, 27, 41, 57, 75];
export const PLACES = CLOSE.length + TURN * FAR.length, led = k => k >= CLOSE.length;
/** The box of a name w x h at place k beside a spot at (x, y); off: how far its near edge keeps from the middle of the spot. */
export function boxAt(k, x, y, off, w, h, out = [0, 0, 0, 0, 0]) {
  let cx, cy; if (!led(k)) { const [sx, sy, push = 0] = CLOSE[k], corner = sx && sy; cx = x + sx * off + (sx ? Math.sign(sx) * w / 2 : push * w); cy = y + sy * off + (sy ? Math.sign(sy) * h / 2 : 0); if (corner) cy -= Math.sign(sy) * h * .22; }          // a line of letters has air above and below
  else { const j = k - CLOSE.length, a = (j % TURN) * Math.PI * 2 / TURN, far = off + FAR[Math.floor(j / TURN)], ux = Math.cos(a), uy = Math.sin(a); cx = x + ux * far + Math.max(-1, Math.min(1, ux * 1.6)) * w / 2; cy = y + uy * far + Math.max(-1, Math.min(1, uy * 1.6)) * h / 2; }
  out[0] = cx - w / 2; out[1] = cy - h / 2; out[2] = cx + w / 2; out[3] = cy + h / 2; return out;
}
/** The line from the spot to a name that stands off: [x, y, u, v], from the rim of the spot to the nearest edge of the letters. */
export function lineTo(b, x, y, r) { const u = Math.max(b[0] + 1, Math.min(b[2] - 1, x)), v = Math.max(b[1] + 4, Math.min(b[3] - 4, y)), l = Math.hypot(u - x, v - y) || 1, k = Math.min(1, (r + 1) / l), e = Math.max(k, 1 - 1.5 / l); return [x + (u - x) * k, y + (v - y) * k, x + (u - x) * e, y + (v - y) * e]; }
// How much room a name must have, in pixels: from panels, from names and spots, from lines; and how much nearer it must be to its own spot than to others (of its distance; 0: that is not asked).
// One that is there stays as long as it touches nothing (STAY); a new one, and one that changes sides, needs room to spare (COME), so that it does not go again a moment later. PLAIN: a picture by itself.
export const STAY = { hard: -4, box: 0, line: 0, near: .6, edge: -6 }, COME = { hard: 12, box: 5, line: 3, near: .8, edge: 12 }, PLAIN = { hard: 4, box: 2.5, line: 1.5, near: .8, edge: 6 }, HOME = { hard: 14, box: 9, line: 7, near: .8, edge: 14 };
/** What the greatest make do with while the map moves, rather than go: they lie over spots and lines and slide a little under the edge, but never on a name. */
const HOLD = { ...STAY, hard: -10, edge: -20, near: 0, over: true };
/** So many seconds ahead a new name must still have its room, as the map moves now. Nobody can read one that is gone sooner. */
export const AHEAD = 1.2;
const box = [0, 0, 0, 0, 0], inside = (b, W, H, e, x = 0, y = 0) => b[0] + x >= e && b[1] + y >= e && b[2] + x <= W - e && b[3] + y <= H - e;
const over = [0, 0, 0, 0], meets = (b, x, y) => { over[0] = b[0] - box[2] + box[0]; over[1] = b[1] - box[3] + box[1]; over[2] = b[2]; over[3] = b[3]; return crosses(over, box[0], box[1], box[0] + x, box[1] + y); };          // does the last box, going so far, meet b on its way?
/** Is place k free for t with so much room? ahead: and later too, 1: as to the edge and the panels, 2: as to other names as well. See `arrange`. */
function free(t, k, R, S, ahead, time = AHEAD) {
  boxAt(k, t.x, t.y, t.off, t.w, t.h, box); if (!inside(box, S.W, S.H, R.edge)) return false; const x = ahead ? (t.vx || 0) * time : 0, y = ahead ? (t.vy || 0) * time : 0, goes = x !== 0 || y !== 0; if (goes && !inside(box, S.W, S.H, 2, x, y)) return false; for (const b of S.hard) if (hits(box, b, R.hard) || goes && meets(b, x, y)) return false;          // the cheapest questions first
  const own = R.near && !led(k) ? near(box, t.x, t.y) * R.near : 0; for (const b of S.boxes) if (b[4] !== t.id && !(R.over && b[5]) && (hits(box, b, R.box) || own && b[5] && near(box, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) < own)) return false;          // nearer to another spot than to its own, it would be read as the name of that one
  if (!R.over) for (const l of S.lines) if (crosses(box, ...l, R.line)) return false;
  if (led(k)) { const l = lineTo(box, t.x, t.y, t.r); for (const b of S.boxes) if (b[4] !== t.id && !(R.over && b[5]) && crosses(b, ...l, R === STAY || R.over ? 0 : 1.5)) return false; if (!R.over) for (const o of S.lines) if (cut(l, o)) return false; }
  if (ahead > 1) {
    // when the map only slides, all go together; when it shrinks or turns they come upon each other
    for (const b of S.boxes) if (b[4] !== t.id && b.length > 7) { const u = x - b[6] * time, v = y - b[7] * time; if (Math.abs(u) + Math.abs(v) > 3 && meets(b, u, v)) return false; }
  }
  return S.landed(box, R);                                                       // the dearest question last
}
/** May the name of a spot be there? 0: no, its place has left the picture or lies under a panel; 1: it may stay; 2: it may come too. */
export function standing(t, S) {
  const { x, y } = t, X = x + (t.vx || 0) * AHEAD, Y = y + (t.vy || 0) * AHEAD, out = (x, y, e) => x < e || y < e || x > S.W - e || y > S.H - e, under = (b, x, y, e) => x > b[0] - e && y > b[1] - e && x < b[2] + e && y < b[3] + e;
  if (out(x, y, -12)) return 0; let may = out(x, y, 8) || out(X, Y, 3) ? 1 : 2; for (const b of S.hard) { if (under(b, x, y, -14)) return 0; if (under(b, x, y, 5) || crosses(b, x, y, X, Y)) may = 1; } return may;
}
/** Finds places for names that are to stand still while the map moves.
 *  list: the names, the greatest first: {id, x, y, r, off, w, h; was: the place where it is shown now, or -1; vx, vy: how its spot moves, pixels a second; may: may it come if it is not there; lead: may it stand off;
 *    order: only these places, the best first; size(): asked for w and h when they are 0; bar(t): true when it must not be there after all}
 *  S: {W, H, hard: panels, boxes: spots and other words, lines: [x, y, u, v] drawn already, landed(box, room): is that ground, most: so many names, leads: so many that stand off, still: a picture by itself, nothing is remembered;
 *    settle: it has just come to rest, s: seconds since the last time; moving: the map moves, or has just stopped, closing: how fast it shrinks (1 a second: to a third), mixing: spots pass each other, rest: nothing has moved for a while; room, stay: instead of COME and STAY}
 *  Sets `to` of each: its place from now on, or -1; adds what is taken to boxes and lines. While the map moves a name goes to another side at most twice, one that lost its room comes back only after 3 s, to its own spot and with more room, and few come to stand off. The five greatest whose spots are well in sight must not be missing: they lie over spots and lines if they must (HOLD), go where they can stay longest, and when they have changed twice they stay or go like the others. When the map shrinks fast the greatest change from moment to moment; there seven count as such;
 *  the rest is set right when the map lies still, as if one had come straight here. */
export function arrange(list, S) {
  if (!S.settle || S.still) return lay(list, S);
  // The map has come to rest: who would be named for one that came straight here? Speeds of a moment ago no longer count. Those come first now, where they stand if they can; when some of them find no room so, all is laid as for the other.
  const b = S.boxes.length, l = S.lines.length, was = list.map(t => t.was); for (const t of list) { t.was = -1; t.vx = t.vy = 0; } for (const q of S.boxes) if (q.length > 7) q[6] = q[7] = 0; const n = lay(list, S), plain = list.map(t => t.to), B = S.boxes.splice(b), L = S.lines.splice(l);
  list.forEach((t, i) => { t.was = was[i]; }); const F = list.filter((t, i) => plain[i] >= 0), great = list.slice(0, 5), m = lay([...F, ...list.filter((t, i) => plain[i] < 0)], S); if (F.filter(t => t.to < 0).length <= n * .05 && !F.some(t => t.to < 0 && great.includes(t))) return m;
  S.boxes.length = b; S.lines.length = l; S.boxes.push(...B); S.lines.push(...L); list.forEach((t, i) => { t.to = plain[i]; }); return n;
}
/** Is a spot well inside the picture? The greatest of those are what one looks at; a greater one at the edge is about to go. */
const well = (t, S) => t.x > 40 && t.y > 40 && t.x < S.W - 40 && t.y < S.H - 40 && !S.hard.some(b => t.x > b[0] - 40 && t.x < b[2] + 40 && t.y > b[1] - 40 && t.y < b[3] + 40);
function lay(list, S) {
  const { still, moving, rest } = S, come = S.room || (still ? PLAIN : COME), stay = S.stay || STAY, few = Math.min(3, S.most >> 2); let n = 0, off = 0, seen = 0;
  if (!still) for (const t of list) t.now = t.was >= 0 && t.w ? boxAt(t.was, t.x, t.y, t.off, t.w, t.h, [0, 0, 0, 0, t.id]) : null;
  for (let i = 0; i < list.length; i++) {
    const t = list[i], on = !still && t.was >= 0, mid = well(t, S), big = t.big = i < 5 || mid && seen < (S.closing > .3 ? 7 : 5) || on && !!t.big && mid && seen < 8; if (mid) seen++; const room = t.lost && moving ? HOME : come; t.to = -1; t.now = null; if (!moving) { t.lost = false; t.moves = 0; } else if (on) { t.lost = true; t.minor = !big || t.moves > 1; } t.out = on ? 0 : (t.out || 0) + (S.s || 0); t.age = on ? (t.age || 0) + (S.s || 0) : 0;
    if (n >= S.most + (still || rest ? 0 : on ? 2 : moving ? -few : 0)) continue; const able = still || on && t.may !== false && !(t.moves > 1) || !on && t.may !== false && !(S.closing > .3 && i > 2 && !(big && mid)) && !(t.lost && moving && (!big && S.mixing || t.minor && t.out < 3)); if (!on && !able) continue; if (!t.w && t.size) t.size(); if (!t.w || t.bar && t.bar(t)) continue; let k = -1, last = -1;
    if (on && free(t, t.was, stay, S)) { k = t.was; if (led(k) && !moving) for (const j of NEAR) if (free(t, j, HOME, S, 2) && clear(list, i, HOME)) { k = j; break; } }          // it comes back to its spot when there is room to spare
    else if (able) for (const part of t.order ? [t.order] : t.lead && off < S.leads && !(moving && !big && (on || t.lost || i > 7)) ? [NEAR, WIDE] : [NEAR]) {
      let second = -1; for (const j of part) if (free(t, j, room, S, still ? 0 : i < 3 && S.closing > .3 ? 1 : 2)) { if (still || clear(list, i, room)) { k = j; break; } if (second < 0 && (i < 5 || !moving)) second = j; }          // rather where no smaller one has to go
      if (k >= 0) break; if (last < 0) last = second;
    }
    if (k < 0) k = last;
    // the greatest do not go as long as their spot is in sight
    if (k < 0 && moving && !t.order && big && (on || able)) { if (on && free(t, t.was, HOLD, S)) k = t.was; else if (!(on && t.minor)) search: for (const [time, how] of on ? LONG : S.closing > .3 ? [...LONG.slice(0, 3), [.8, 2]] : LONG.slice(0, 4)) for (const R of [PLAIN, HOLD]) for (const j of t.lead && off < S.leads ? ALL : NEAR) if (free(t, j, R, S, how, time)) { k = j; break search; } }          // where it can stay longest
    if (k < 0) continue; if (on && k !== t.was) t.moves = (t.moves || 0) + 1; t.to = k; t.lost = false; n++;
    const b = boxAt(k, t.x, t.y, t.off, t.w, t.h, [0, 0, 0, 0, -5, false, t.vx || 0, t.vy || 0]); S.boxes.push(b); if (led(k)) { off++; S.lines.push(lineTo(b, t.x, t.y, t.r)); }
  }
  return n;
}
/** Whom to ask first: the more people the sooner, and one that is there a little sooner still, or two of nearly the same size would take turns. When all lies still nothing can, and it is people alone. */
export const weight = (pop, on, S, age = 9) => pop * (on && !S.still && !S.rest ? age < 1 ? 2.5 : 1.3 : 1);
const NEAR = CLOSE.map((_, k) => k), WIDE = Array.from({ length: TURN * FAR.length }, (_, k) => k + CLOSE.length), ALL = [...NEAR, ...WIDE], LONG = [[5, 2], [2.5, 2], [AHEAD, 2], [AHEAD, 1], [0, 0]];
/** Would the last box asked for leave all the smaller names that are there now where they are? */
const clear = (list, i, R) => { for (let j = i + 1; j < list.length; j++) if (list[j].now && hits(box, list[j].now, R.box)) return false; return true; };
/** The best free place of one name in a picture by itself, or -1; `was`: the place it has now or -1. hard, boxes, lines: as above; fits(box): is it in the picture. */
export function place(t, hard, boxes, lines, fits) {
  const S = { W: Infinity, H: Infinity, hard, boxes, lines, landed: fits }, all = { ...PLAIN, edge: -1e9 }; if (t.was >= 0 && free(t, t.was, all, S)) { if (!led(t.was)) return t.was; for (const k of NEAR) if (free(t, k, { ...HOME, edge: -1e9 }, S)) return k; return t.was; }
  for (const k of t.lead ? [...NEAR, ...WIDE] : NEAR) if (free(t, k, all, S)) return k; return -1;
}
const side = (a, b, c, d, x, y) => Math.sign((c - a) * (y - b) - (d - b) * (x - a));
/** Do two lines cross? */
export const cut = (l, o) => side(...l, o[0], o[1]) !== side(...l, o[2], o[3]) && side(...o, l[0], l[1]) !== side(...o, l[2], l[3]);
