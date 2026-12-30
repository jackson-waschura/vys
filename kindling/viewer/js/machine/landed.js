// Is the ground at a place drawn as fine as it ought to be from here, or does a coarser square still stand in for it?
// A coarse square draws its river with straight strokes, up to some hundred metres beside the bed: whatever stands on the bank waits until this says no.
import { faceCoords } from '../grid.js';

/** globe: ctx.globe (null: there is none, and nothing to wait for). dir: [x, y, z]. A place out of the picture is not coarse. */
export function coarse(globe, dir) {
  const s = globe?.squares; if (!s?.list) return false; const { f, a, b } = faceCoords(dir[0], dir[1], dir[2]), u = (a + 1) / 2, v = (b + 1) / 2;
  for (let k = 0; k < s.count; k++) {
    const t = s.list[k], q = s.quad[k]; if (t.face !== f) continue; const L = 2 ** t.level, x = u * L - t.i, y = v * L - t.j; if (x < 0 || y < 0 || x >= 1 || y >= 1) continue;
    if (q >= 0 && q === (x >= .5 ? 1 : 0) + (y >= .5 ? 2 : 0)) return true;          // a quarter of a square, drawn because the finer one is not here
    if (q < 0) return !!t.stale || t.born < 1;                                       // of an older land, or only just growing out of the coarser one
  }
  return false;
}
