// Where a name goes beside its spot on the map. Pure arithmetic, in pixels, so that Node can test it (tests/picture/names.mjs).
// As a map maker does it: close beside the spot, right of it if possible, else on another side or a corner; and where neighbours leave no room,
// a little way off with a thin line leading to it. The great names are placed first, so it is the small ones that give way.
// A box is [left, top, right, bottom, id]; boxes with the id of the name itself (its own spot) do not count.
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
/** The best free place, or -1.
 *  t: {id, x, y, r, off, w, h, was: the place it has now or -1, lead: may it stand off};  hard: what lies over the map (panels);  boxes: spots and names there already;
 *  lines: those drawn already, [x, y, u, v];  fits(box): is it in the picture. Nothing is changed. */
export function place(t, hard, boxes, lines, fits) {
  const box = [0, 0, 0, 0, t.id], free = (k, more) => {
    boxAt(k, t.x, t.y, t.off, t.w, t.h, box); if (!fits(box)) return false; for (const b of hard) if (hits(box, b, 4 + more)) return false;
    const own = near(box, t.x, t.y); for (const b of boxes) if (b[4] !== t.id && (hits(box, b, 2.5 + more) || b[5] && !led(k) && near(box, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) < own * .8)) return false;          // nearer to another spot than to its own, it would be read as the name of that one
    for (const l of lines) if (crosses(box, ...l, 1.5 + more)) return false;
    if (led(k)) { const l = lineTo(box, t.x, t.y, t.r); for (const b of boxes) if (b[4] !== t.id && crosses(b, ...l, 1.5)) return false; for (const o of lines) if (cut(l, o)) return false; }
    return true;
  };
  if (t.was >= 0 && free(t.was, 0)) { if (!led(t.was)) return t.was; for (let k = 0; k < CLOSE.length; k++) if (free(k, 7)) return k; return t.was; }          // it stays where it is while it can, and comes back to its spot when there is room to spare
  for (let k = 0; k < (t.lead ? PLACES : CLOSE.length); k++) if (free(k, 0)) return k;
  return -1;
}
const side = (a, b, c, d, x, y) => Math.sign((c - a) * (y - b) - (d - b) * (x - a));
/** Do two lines cross? */
export const cut = (l, o) => side(...l, o[0], o[1]) !== side(...l, o[2], o[3]) && side(...o, l[0], l[1]) !== side(...o, l[2], l[3]);
