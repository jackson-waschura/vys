import { compile } from './compile.js';
self.onmessage = ({ data: { id, design, kinds, detail } }) => {
  try { const { mesh, lo, hi } = compile(design, { list: kinds }, detail); self.postMessage({ id, mesh, lo, hi }, [...new Set([mesh.pos, mesh.nrm, mesh.tag, mesh.pat, mesh.idx].map(a => a.buffer))]); }
  catch (e) { self.postMessage({ id, error: String(e?.stack || e) }); }
};
