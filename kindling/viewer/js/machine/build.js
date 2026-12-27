// Modelling a machine takes tens of milliseconds, which would show as a hitch, so the shape is made in a worker and
// only the light part (how it moves, where the crew stands) is worked out on the page. Without workers it is all done here.
import { compile, compiling } from './compile.js';
import { readTrain } from './train.js';
import { Ghost } from './kit.js';
import { dock, over } from './pit.js';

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
/** Promise of the same thing `compile` returns; site as there. rest: awaited between two portions of work on the page. */
export async function build(design, looks, detail = 1, rest = null, site = 'show') {
  if (start()) {
    try {
      const got = await new Promise((ok, no) => { const id = ++seq; waiting.set(id, { ok, no }); worker.postMessage({ id, design: { ...design, text: '' }, kinds: looks.list.map(l => ({ kind: l?.kind })), detail, site }); });
      await rest?.(); const net = readTrain(design); await rest?.();
      const steps = compiling(design, looks, detail, new Ghost(), net, site); let light;
      for (let until = performance.now() + 4; ;) { const r = steps.next(); if (r.done) { light = r.value; break; } if (rest && performance.now() > until) { await rest(); until = performance.now() + 4; } }
      return { ...light, mesh: got.mesh, lo: got.lo, hi: got.hi };
    } catch (e) { if (worker) throw e; }
  }
  return compile(design, looks, detail, undefined, undefined, site);
}
/** The mesh of a dock (pit.js), its corners worked out in the worker. ground(x, z): in the machine's frame. */
export async function digging(d, ground, detail = 1, rest = null) {
  const plain = { ...d, m: null }, N = 61, W = d.xe - d.xs + 2 * d.flare + 1, x0 = d.xs - d.flare - .5, L = d.out + d.back + 1, q0 = -d.back - .5, g = new Float32Array(N * N);
  for (let i = 0; i < N; i++) { for (let j = 0; j < N; j++) g[i * N + j] = ground(x0 + W * j / (N - 1), (q0 + L * i / (N - 1)) * d.s); if (i % 4 === 3) await rest?.(); }
  const grid = { N, x0, q0, W, L, g };
  if (start()) try { return (await new Promise((ok, no) => { const id = ++seq; waiting.set(id, { ok, no }); worker.postMessage({ id, dock: plain, grid, detail }); })).mesh; } catch (e) { if (worker) throw e; }
  return dock(plain, over(plain, grid), detail);
}
