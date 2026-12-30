// The real simulation, running in this browser. A module worker: new Worker(new URL('./simworker.js', import.meta.url), {type: 'module'})
// It needs no shared memory and no special headers, and fetches only viewer/sim/kindling.json and kindling.bin, relative to itself.
//
// Requests are {id, type, ...}; each is answered once by {id, ok: result} or {id, error: 'sentence', refused: true if a god
// action made no sense}. They are carried out in order. Messages without an id arrive on their own:
//   {event: 'loading', share}                     0..1 while the module downloads
//   {event: 'frame', frame, step, ms}             a season was recorded; frame is its number, ms the mean time of one week
//   {event: 'rewound', frame}                     history now ends at this frame; forget later ones
//   {event: 'replay', share}                      0..1 while going back
//   {event: 'state', running, speed, reason?}     started, paused, or stopped by itself (reason says why)
//   {event: 'error', message}                     the run broke; it is paused
//
// type        fields                              result
// load                                            {cfg, limits, acts, names, packages, source}   (create does it too)
// causes      seed                                the numbers a planet of this seed grows from; nothing is changed
// create      seed, causes?: {tilt, sun, ...}     manifest. Frame 0 is the planet at the start; the run is paused
// run         speed: weeks a second or 'max', until?: frame     state
// pause                                           state, once the week under way is done
// god         action, frame?                      {action, frame, step}. With an earlier frame, history is first taken back to it
// restore     frame                               {frame, step}: go back and forget what came after
// checkpoint                                      {frame}: keep the state of the last frame, which makes restoring to it quick
// peek                                            how it looks right now, e.g. just after a god action: a frame plus height, plate, river
// getFrame    frame                               {frame, step, fields: Uint8Array [F,C], sites, people: Float32Array rows}
// getLand     frame                               {frame, height: Int16Array, plate, river: Uint8Array} in force at that frame
// getDesigns  ids?: [id]                          rows as in designs.json
// getTable    name: events|cast|sites|peoples|designs, since?: event id    as in the file of that name
// file        name                                any file of the recording format, .json as object (text: true: as its words), .bin as bytes; null if none.
//                                                 'manifest.json' has live: true. This is all that a reader of recordings needs.
// stats                                           {ms_step, ms_frame, ms_book, ms_create, wasm_MB, history_MB, checkpoints_MB, ...}
import { Machine } from '../sim/machine.js';
import { Recording, BadAction, gunzip } from '../sim/recording.js';

const SIM = new URL('../sim/', import.meta.url);
const HISTORY_MB = 160;                 // stop by itself beyond this much compressed history
const SLICE_MS = 24;                    // look at the mailbox at least this often (a week in progress is never cut)

let machine = null, loading = null, rec = null;
let running = false, speed = 'max', until = Infinity, due = 0, last = 0;
const inbox = [];
let busy = false;

const say = (m, move) => postMessage(m, move || []);
const pause = new MessageChannel();
let wake = null;
pause.port1.onmessage = () => { const w = wake; wake = null; w?.(); };
/** Let messages in. Not a timer: those are held back to 4 ms and more. */
const breathe = () => new Promise(r => { wake = r; pause.port2.postMessage(0); });
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function download(name) {
  const r = await fetch(new URL(name, SIM));
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  const total = Number(r.headers.get('content-length')) || 0;
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); n += value.length;
    if (total) say({ event: 'loading', share: Math.min(1, n / total) });
  }
  const b = new Uint8Array(n);
  n = 0;
  for (const p of parts) { b.set(p, n); n += p.length; }
  return b;
}
async function load() {
  loading ||= (async () => {
    const layout = JSON.parse(new TextDecoder().decode(await download('kindling.json')));
    let bytes = await download('kindling.bin').catch(() => download('kindling.wasm'));
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) bytes = await gunzip(bytes);
    machine = await Machine.load(bytes, layout);
  })().catch(e => { loading = null; throw new Error(`The simulation could not be loaded (${e.message}).`); });
  await loading;
  const L = machine.layout;
  return { cfg: L.cfg, limits: L.limits, acts: L.acts, names: L.names, packages: L.packages, source: L.source };
}

const state = reason => ({ running, speed, ...(reason ? { reason } : {}) });
function stop(reason) { running = false; say({ event: 'state', ...state(reason) }); }
const planet = () => { if (!rec) throw new Error('There is no planet yet.'); return rec; };
async function back(frame) {
  let t = performance.now();
  await planet().rewind(frame, async () => { if (performance.now() - t > 100) { await breathe(); t = performance.now(); } }, share => say({ event: 'replay', share }));
  say({ event: 'rewound', frame });
}
const copy = f => ({ step: f.step, fields: f.fields.slice(), sites: f.sites.slice(), people: f.people.slice() });
const buffers = o => Object.values(o).filter(ArrayBuffer.isView).map(v => v.buffer);

const TYPES = {
  load,
  async causes({ seed }) { await load(); return machine.causes(seed | 0); },
  async create({ seed = 1, causes = {} }) {
    running = false;
    await load();
    rec = null;                           // the old history can go before the new one needs room
    rec = new Recording(machine).create(seed | 0, causes || {});
    say({ event: 'rewound', frame: 0 });
    return rec.manifest();
  },
  run({ speed: s = 'max', until: u }) {
    planet();
    speed = s === 'max' ? s : Math.max(0, Number(s) || 0);
    until = Number.isFinite(u) ? u : Infinity;
    running = true; due = 0; last = performance.now();
    say({ event: 'state', ...state() });
    return state();
  },
  pause() { stop(); return state(); },
  async god({ action, frame }) {
    const r = planet();
    if (Number.isFinite(frame) && frame < r.frames - 1 || r.k) await back(Number.isFinite(frame) ? Math.max(0, Math.round(frame)) : r.frames - 1);
    const done = r.act(action);
    return { action: done, frame: r.frames - 1, step: machine.step };
  },
  async restore({ frame }) { await back(Math.round(frame)); return { frame: rec.frames - 1, step: machine.step }; },
  async checkpoint() { const r = planet(); if (r.k) await back(r.frames - 1); if (r.checkpoints.at(-1).frame !== r.frames - 1) r.checkpoint(); return { frame: r.frames - 1 }; },
  peek() { return planet().peek(); },
  async getFrame({ frame }) { const f = await planet().frame(frame ?? rec.frames - 1); return f && { frame: frame ?? rec.frames - 1, ...copy(f) }; },
  getLand({ frame }) { const l = planet().landAt(frame ?? rec.frames - 1); return l && { frame: l.frame, height: l.height.slice(), plate: l.plate.slice(), river: l.river.slice() }; },
  getDesigns({ ids }) { const d = planet().book.table('designs'); return ids ? d.filter(x => ids.includes(x.id)) : d; },
  getTable({ name, since }) { const t = planet().book.table(name); return name === 'events' && since !== undefined ? t.slice(since) : t; },
  async file({ name, text }) { const v = await planet().file(String(name)); return v instanceof Uint8Array ? v.slice() : text && v !== null ? JSON.stringify(v) : v; },
  stats() { return { running, speed, ...planet().stats() }; }
};

async function answer(m) {
  try {
    const f = Object.hasOwn(TYPES, m.type) && TYPES[m.type];
    if (!f) throw new Error(`The simulation does not know '${m.type}'.`);
    const ok = await f(m) ?? null;
    say({ id: m.id, ok }, ok instanceof Uint8Array ? [ok.buffer] : ok && ['peek', 'getFrame', 'getLand'].includes(m.type) ? buffers(ok) : []);
  } catch (e) {
    say({ id: m.id, error: e.message || String(e), refused: e instanceof BadAction });
    if (!(e instanceof BadAction)) console.warn('simulation:', m.type, e);
  }
}

async function work() {
  if (busy) return;
  busy = true;
  while (inbox.length || running) {
    while (inbox.length) await answer(inbox.shift());
    if (!running) continue;
    const t0 = performance.now();
    if (speed !== 'max') {
      due = Math.min(due + (t0 - last) / 1000 * speed, 26);       // after a stall, do not race to catch up
      last = t0;
      if (due < 1) { await sleep(Math.min(40, (1 - due) * 1000 / Math.max(speed, .01))); continue; }
    }
    try {
      do {
        due--;
        if (rec.tick()) {
          say({ event: 'frame', frame: rec.frames - 1, step: machine.step, ms: rec.ms.step });
          const size = rec.frames % 16 ? 0 : rec.stats();
          if (rec.frames - 1 >= until) stop('reached');
          else if (size && size.history_MB + size.checkpoints_MB > HISTORY_MB) stop('memory');
          break;
        }
      } while (performance.now() - t0 < SLICE_MS && (speed === 'max' || due >= 1));
    } catch (e) {
      running = false;
      say({ event: 'error', message: e.message || String(e) });
      stop('error');
    }
    await breathe();
  }
  busy = false;
}

onmessage = ({ data }) => { inbox.push(data); work(); };
