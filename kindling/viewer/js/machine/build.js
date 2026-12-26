// Modelling a machine takes tens of milliseconds, which would show as a hitch, so the shape is made in a worker and
// only the light part (how it moves, where the crew stands) is worked out on the page. Without workers it is all done here.
import { compile } from './compile.js';
import { Ghost } from './kit.js';

let worker, seq = 0; const waiting = new Map();
function start() {
  if (worker !== undefined) return worker;
  try {
    worker = new Worker(new URL('./build-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data }) => { const w = waiting.get(data.id); waiting.delete(data.id); if (data.error) w?.no(new Error(data.error)); else w?.ok(data); };
    worker.onerror = () => { worker = null; for (const w of waiting.values()) w.no(new Error('no worker')); waiting.clear(); };
  } catch { worker = null; }
  return worker;
}
/** Promise of the same thing `compile` returns. */
export async function build(design, looks, detail = 1) {
  if (start()) {
    try {
      const got = await new Promise((ok, no) => { const id = ++seq; waiting.set(id, { ok, no }); worker.postMessage({ id, design: { ...design, text: '' }, kinds: looks.list.map(l => ({ kind: l?.kind })), detail }); });
      return { ...compile(design, looks, detail, new Ghost()), mesh: got.mesh, lo: got.lo, hi: got.hi };
    } catch (e) { if (worker) throw e; }
  }
  return compile(design, looks, detail);
}
