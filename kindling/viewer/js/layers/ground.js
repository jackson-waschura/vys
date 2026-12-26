// TO BE DELETED once the globe draws the land's tiles (land/index.js): `land.height` is the ground from then on.
// Ground height between the recorded cells. Straight lines from cell to cell put a crease through every cell centre, and
// that is just where the towns stand: rivers, fields and lanes broke over it. The weights are eased instead, so the ground
// is level where a cell was measured and slopes in between. The same easing is in the shaders: `eased` in
// shaders/globe-surface.js (what is drawn) and `metresAt` in shaders/region.js (what stands on it). Change all three together.
import { faceCoords, dirs } from '../grid.js';

const v = new Float64Array(3);

/** (heights per cell, x, y, z) -> metres. Any direction, no allocation. */
export function eased(grid) {
  const n = grid.n, ease = a => { const u = (a + 1) * n / 2 + .5, i = Math.floor(u), t = u - i; return (i + t * t * (3 - 2 * t) - .5) * 2 / n - 1; };
  return (heights, x, y, z) => { const c = faceCoords(x, y, z), f = c.f, a = ease(c.a), b = ease(c.b); dirs(f, a, b, v); return grid.sample(heights, v[0], v[1], v[2]); };
}
