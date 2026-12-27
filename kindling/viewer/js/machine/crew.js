// Where a machine's crew stands and what their hands hold. Used by the yard (layers/people.js) and the workbench.
// Everything here is in the machine's own metres.

/** A free place to stand at a station: [x, z, facing x, facing z]. d: the dock the machine stands in (pit.js), whose boards one keeps to; null when none is dry. */
export function beside(m, s, d = null) {
  if (s.kind === 'stoke' || s.kind === 'crank' || s.kind === 'push') return [s.at[0], s.at[2], s.face[0], s.face[2]];
  if (s.kind === 'capstan') return [s.centre[0], s.centre[2], 0, 1];
  if (d) {
    let best = null, bd = 0; for (let i = 0; i < 32; i++) {
      const a = i * Math.PI / 8, r = i < 16 ? s.reach : s.reach * .6 + .3, x = s.at[0] + Math.sin(a) * r, z = s.at[2] + Math.cos(a) * r, q = z * d.s; if (x < d.xs + .35 || x > d.xe - .35 || !(q > .35 - d.back && q < d.qa - .22 || d.dry && q > d.qb + .22 && q < d.front - .3)) continue;
      let f = 1 - (i > 15) * .1; for (const b of m.blocks) if (b.y < 2) f = Math.min(f, Math.max(Math.abs(b.at[0] - x), Math.abs(b.at[2] - z)) - .55); if (f > bd) { bd = f; best = [x, z, -Math.sin(a), -Math.cos(a)]; }
    } return best;
  }
  let best = null, bd = -1e9; const mx = (m.core.lo[0] + m.core.hi[0]) / 2, mz = (m.core.lo[2] + m.core.hi[2]) / 2, w = m.water;
  for (let i = 0; i < 16; i++) {
    const a = i * Math.PI / 8, x = s.at[0] + Math.sin(a) * s.reach, z = s.at[2] + Math.cos(a) * s.reach; let d = Math.min(.8, (Math.hypot(x - mx, z - mz) - Math.hypot(s.at[0] - mx, s.at[2] - mz)) * .3);
    for (const b of m.blocks) if (b.y < 2) d = Math.min(d, Math.hypot(b.at[0] - x, b.at[2] - z) - .75);
    if (w && x > w.xs - 1.4 && x < w.xe + 1.6 && z > w.z0 - .35 && z < w.z1 + .35) d -= 3;
    if (d > bd) { bd = d; best = [x, z, -Math.sin(a), -Math.cos(a)]; }
  }
  return best;
}
const APART = .72;                                      // m between two people
/** Everybody who can work at m: [{s, spot}], those who are needed most first, each with room of their own. Of two grips or fires that are served from
 *  one spot, one above the other say, the second has nobody; a crank is then turned from its other side, if there is room. */
export function posts(m, d = null) {
  const out = [], round = r => Math.hypot(r.r, .4), rings = []; let tends = 0;
  // the way round a capstan is taken too; of two ways that cross, only the first is walked
  for (const s of m.stations) if (s.kind === 'capstan' && !rings.some(r => r.centre !== s.centre && Math.hypot(r.centre[0] - s.centre[0], r.centre[2] - s.centre[2]) < round(r) + round(s) + APART)) rings.push(s);
  const taken = (s, q) => out.some(o => o.s.kind !== 'capstan' && Math.hypot(o.spot[0] - q[0], o.spot[1] - q[1]) < APART) || rings.some(r => Math.abs(Math.hypot(q[0] - r.centre[0], q[1] - r.centre[2]) - round(r)) < APART);
  for (const s of [...m.stations].sort((a, b) => need(a) - need(b))) {
    if (s.kind === 'tend' && tends > 1) continue; let q = beside(m, s, d); if (!q) continue;
    if (s.kind === 'capstan' && !rings.includes(s)) continue;
    if (s.kind !== 'capstan' && taken(s, q)) { q = s.kind === 'crank' && s.at[1] < .05 ? other(m, s, d) : null; if (!q || taken(s, q)) continue; }
    if (s.kind === 'tend') tends++; out.push({ s, spot: q });
  }
  return out;
}
/** Across the crank from where its hand would stand, or null. */
function other(m, s, d) {
  const x = 2 * s.centre[0] - s.at[0], z = 2 * s.centre[2] - s.at[2], q = d && z * d.s, w = m.water; for (const b of m.blocks) if (b.y < 2 && Math.max(Math.abs(b.at[0] - x), Math.abs(b.at[2] - z)) < .75) return null;
  if (d ? x < d.xs + .35 || x > d.xe - .35 || q < .35 - d.back || q > d.qa - .22 && !(d.dry && q > d.qb + .22 && q < d.front - .3) : w && x > w.xs - .3 && x < w.xe + .3 && z > w.z0 - .3 && z < w.z1 + .3) return null; return [x, z, -s.face[0], -s.face[2]];
}
/** How badly a station needs someone; lower comes first. */
export const need = s => s.kind === 'crank' || s.kind === 'push' ? 0 : s.kind === 'capstan' ? .2 : s.kind === 'stoke' ? .4 : 1;

/** One worker at station s standing at q = beside(m, s). D, o: the body matrices of the machine as `pose` wrote them.
 *  a: numbers for MOVES (a[0] is the stride, kept between calls); k: 1 / size of the figure.
 *  out: [x, y, z, facing angle]. Returns the name of the move. */
export function hold(s, q, D, o, fast, dt, k, a, out, pours) {
  let act = s.kind, y = act === 'tend' ? 0 : s.at?.[1] || 0, X = q[0], Z = q[1], yaw = Math.atan2(q[2], q[3]);
  if (act === 'crank' || act === 'push' || act === 'capstan') {
    let gx, gy, gz; o += s.body.k * 12;
    if (act === 'crank') { gx = s.centre[0] + s.u[0] * s.r; gy = s.centre[1] + s.u[1] * s.r; gz = s.centre[2] + s.u[2] * s.r; }
    else if (act === 'push') { gx = s.centre[0]; gy = s.centre[1]; gz = s.centre[2]; }
    else { gx = s.centre[0] + Math.sin(s.phase) * s.r; gy = s.centre[1]; gz = s.centre[2] + Math.cos(s.phase) * s.r; }
    const hx = D[o] * gx + D[o + 1] * gy + D[o + 2] * gz + D[o + 3], hy = D[o + 4] * gx + D[o + 5] * gy + D[o + 6] * gz + D[o + 7], hz = D[o + 8] * gx + D[o + 9] * gy + D[o + 10] * gz + D[o + 11];
    if (act === 'capstan') {
      const v = s.body.v ?? 1, sg = v < 0 ? -1 : 1, rx = hx - s.centre[0], rz = hz - s.centre[2], l = Math.hypot(rx, rz) || 1, tx = rz / l * sg, tz = -rx / l * sg, w = Math.abs(v) * fast;
      X = hx - tx * .40; Z = hz - tz * .40; yaw = Math.atan2(tx, tz); y = s.y || 0; a[0] += w * s.r * dt * .78; a[1] = w * s.r; a[2] = 0; a[4] = (gy - y) * k; a[5] = .40 * k;
    } else {
      const c = Math.cos(yaw), n = Math.sin(yaw), ux = hx - X, uz = hz - Z, b = s.side; a[3] = (c * ux - n * uz) * k; a[4] = (hy - y) * k; a[5] = (n * ux + c * uz) * k;
      a[6] = c * b[0] - n * b[2]; a[7] = b[1]; a[8] = n * b[0] + c * b[2]; act = 'crank';
    }
  } else { a[4] = (s.h || 1) * k; if (s.pour && pours) act = 'pour'; }
  if (fast < .03 && act !== 'tend' && act !== 'stoke') act = 'stand';
  out[0] = X; out[1] = y; out[2] = Z; out[3] = yaw;
  return act;
}
