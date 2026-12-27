import { compile } from './compile.js';
import { figure } from './folk.js';
import { tagFloats } from './kit.js';
import { dock, over } from './pit.js';
/** The two figures of a crowd, near and far, with everything the graphics chip wants. */
export const figures = () => [1, .45].map(fine => { const m = figure(fine); return { pos: m.pos, pat: m.pat, nrm: m.nrm, idx: m.idx, n: m.n, tris: m.tris, tagF: tagFloats(m.tag, m.n, true) }; });
if (typeof WorkerGlobalScope !== 'undefined') self.onmessage = ({ data: { id, design, kinds, detail, people, site, dock: dug, grid } }) => {
  if (people) { const m = figures(); self.postMessage({ id, people: m }, [...new Set(m.flatMap(x => [x.pos, x.pat, x.nrm, x.idx, x.tagF].map(a => a.buffer)))]); return; }
  const all = mesh => [...new Set([mesh.tagF, mesh.pos, mesh.nrm, mesh.tag, mesh.pat, mesh.idx].map(a => a.buffer))];
  try {
    if (dug) { const mesh = dock(dug, over(dug, grid), detail); mesh.tagF = tagFloats(mesh.tag, mesh.n); self.postMessage({ id, mesh }, all(mesh)); return; }
    const { mesh, lo, hi } = compile(design, { list: kinds }, detail, undefined, undefined, site); mesh.tagF = tagFloats(mesh.tag, mesh.n); self.postMessage({ id, mesh, lo, hi }, all(mesh)); }
  catch (e) { self.postMessage({ id, error: String(e?.stack || e) }); }
};
