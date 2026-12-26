// Builds lands, draws their tiles and finds their roads away from the page. One message in, one out: {id, do, ...}.
import { Grid } from '../grid.js';
import { Land } from './land.js';
import { Roads } from './roads.js';

let grid = null, land = null, roads = null, version = 0;
export function work(q) {
  if (q.do === 'land') { if (grid?.n !== q.n) grid = new Grid(q.n); const old = q.before && q.before === version ? land : null; land = new Land(grid, q.land); version = q.version; roads = new Roads(land); return { pack: land.pack(), changed: old && old.grid === grid ? land.changed(old) : null }; }
  if (q.do === 'tile') return land.tile(q.face, q.level, q.i, q.j, q.n);
  if (q.do === 'way') return roads.way(q.a, q.b);
  if (q.do === 'ribbons') return land.ribbons(q.level, q.half);
}
const buffers = (o, out = new Set()) => { if (ArrayBuffer.isView(o)) out.add(o.buffer); else if (o && typeof o === 'object') for (const k in o) buffers(o[k], out); return out; };
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) self.onmessage = ({ data: q }) => {
  try { let r = work(q); if (q.do === 'land' || q.do === 'way') r = structuredClone(r); self.postMessage({ id: q.id, r }, [...buffers(r)]); } catch (e) { self.postMessage({ id: q.id, error: String(e.stack || e) }); }
};
