// Modelling a machine takes tens of milliseconds, which would show as a hitch, so the shape is made in a worker and
// only the light part (how it moves, where the crew stands) is worked out on the page. Without workers it is all done here.
import { compile, compiling } from './compile.js';
import { readTrain } from './train.js';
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
let folk = null;
/** Promise of the two figures a crowd is drawn with, near and far. Made once, however many ask. */
export function figures() {
  return folk ||= (async () => {
    if (start()) try { return (await new Promise((ok, no) => { const id = ++seq; waiting.set(id, { ok, no }); worker.postMessage({ id, people: true }); })).people; } catch { /* made here, then */ }
    return (await import('./build-worker.js')).figures();
  })();
}
/** Promise of the same thing `compile` returns. rest: awaited between two portions of work on the page. */
export async function build(design, looks, detail = 1, rest = null) {
  if (start()) {
    try {
      const got = await new Promise((ok, no) => { const id = ++seq; waiting.set(id, { ok, no }); worker.postMessage({ id, design: { ...design, text: '' }, kinds: looks.list.map(l => ({ kind: l?.kind })), detail }); });
      await rest?.(); const net = readTrain(design); await rest?.();
      const steps = compiling(design, looks, detail, new Ghost(), net); let light;
      for (let until = performance.now() + 4; ;) { const r = steps.next(); if (r.done) { light = r.value; break; } if (rest && performance.now() > until) { await rest(); until = performance.now() + 4; } }
      return { ...light, mesh: got.mesh, lo: got.lo, hi: got.hi };
    } catch (e) { if (worker) throw e; }
  }
  return compile(design, looks, detail);
}
