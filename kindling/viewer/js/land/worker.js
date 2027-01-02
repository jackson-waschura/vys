// The work behind LandSource: builds lands, finds roads, draws squares. The same function `work` runs in one or more workers
// or, where there are none, in the page. The first worker builds; it hands each land it has built to the others itself.
import { Grid } from '../grid.js';
import { Land } from './land.js';
import { Roads } from './roads.js';
import { trees, fields } from './wood.js';
import { Book, OPEN, landName } from './book.js';
import { roadsBy, layTown } from '../town.js';

export class Work {
  constructor() { this.grid = null; this.land = null; this.roads = null; this.version = 0; this.before = null; this.pages = null; this.name = ''; }
  /** The land of a version. The one before is let go as soon as the page asks for the new one: it takes 30 MB. */
  has(version) { if (this.version === version) { this.before = null; return this.land; } return this.before?.version === version ? this.before.land : null; }
  take(land, version) { this.before = this.land && { land: this.land, version: this.version }; this.land = land; this.version = version; }
  gridOf(n) { return this.grid?.n === n ? this.grid : this.grid = new Grid(n); }
  /** From the outlines alone: the whole planet for the first picture. */
  early(q) { const L = Land.bare(this.gridOf(q.n), q.land), t = []; for (let f = 0; f < 6; f++) t.push(L.tile(f, 0, 0, 0, q.points)); return t; }
  /** changed: against the land built before, null for the first. */
  build(q) { const grid = this.gridOf(q.n), old = this.land, land = new Land(grid, q.land), changed = old && old.grid === grid ? land.changed(old) : null; this.roads = new Roads(land, this.roads, changed); this.take(land, q.version); this.name = landName(q.land.height, q.land.down); const book = this.look(); this.before = null; return { pack: land.pack(), changed, book }; }
  /** A book of roads (book.js) has come: bytes. */
  book(q) { this.pages = new Book(q.bytes); return this.look(); }
  look() { return this.pages && this.roads ? this.roads.consult(this.pages, this.name) : -1; }
  adopt(q) {
    this.take(Land.from(this.gridOf(q.n), q.pack), q.version); const old = this.held, was = this.before; this.held = q.pack; if (!old) return;
    // 30 MB that nobody would clear away in a worker with nothing to do. Every array of it came with that land alone and none is given out, so it can go at once
    setTimeout(() => { if (this.before === was) this.before = null; for (const b of buffers(old)) b.transfer?.(0); }, 4000);
  }
  // null: of a land no longer here. The page has the newer one by now and asks again
  tile(q) { return this.has(q.version)?.tile(q.face, q.level, q.i, q.j, q.n) || null; }
  trees(q) { const L = this.has(q.version); return L ? trees(L, q.face, q.level, q.i, q.j, q.young) : null; }
  *way(q) { const w = yield* this.roads.walk(q.a, q.b); this.roads.trim(); return w; }
  *fields(q) { const ways = []; for (const b of q.to) { const w = yield* this.roads.walk(q.seat, b); if (w) ways.push(w); } this.roads.trim(); return fields(this.land, this.land.seat(q.seat), { ways, most: q.most }); }
  /** How much is remembered of roads, and how much may be: {kind: [now, at most]}. For tools/phone_check.js. */
  sizes() { return Object.fromEntries((this.roads?.room || []).map(([k, most]) => [k, [this.roads[k]?.size || 0, most]]).concat(this.pages ? [['book', [this.pages.open.size, OPEN]]] : [])); }
  /** The plan of a town: town.js. */
  *town(q) { const ways = yield* roadsBy(this.roads, q.seat); this.roads.trim(); return yield* layTown(this.land, q.seat, q.uid, ways); }
}
export const buffers = (o, out = new Set()) => { if (ArrayBuffer.isView(o)) out.add(o.buffer); else if (o && typeof o === 'object') for (const k in o) buffers(o[k], out); return out; };

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  const W = new Work(), line = [], tick = new MessageChannel(), others = []; let running = false, awake = null; tick.port1.onmessage = () => awake();
  const pause = () => new Promise(done => { awake = done; tick.port2.postMessage(0); });           // lets messages in
  const send = (id, r, copy) => { if (copy) r = structuredClone(r); self.postMessage({ id, r }, [...buffers(r)]); };
  // a land goes before all else; roads give way to squares
  const next = () => { let best = -1, k = 9; line.forEach((q, i) => { const w = q.do === 'early' ? 0 : q.do === 'build' || q.do === 'book' ? 1 : q.do === 'tile' || q.do === 'trees' ? W.version >= q.version ? 2 : 9 : W.version === q.version ? 3 : W.version > q.version ? 2 : 9; if (w < k) { k = w; best = i; } }); return best < 0 ? null : line.splice(best, 1)[0]; };
  const run = async () => {
    if (running) return; running = true;
    for (let q; q = next();) {
      try {
        if (q.do === 'build') { const r = W.build(q); for (const p of others) { const c = structuredClone(r.pack); p.postMessage({ do: 'adopt', n: q.n, pack: c, version: q.version }, [...buffers(c)]); } send(q.id, r, true); }
        else if (q.do === 'way' || q.do === 'fields' || q.do === 'town') { if (W.version !== q.version) { send(q.id, null); continue; } const g = W[q.do](q); let r; do { const until = performance.now() + 5; do r = g.next(); while (!r.done && performance.now() < until); if (!r.done) { await pause(); if (line.some(e => e.do === 'build')) break; } } while (!r.done); if (r.done) send(q.id, r.value ?? null, true); else line.unshift(q); }
        else send(q.id, W[q.do](q));
      } catch (e) { self.postMessage({ id: q.id, error: String(e.stack || e) }); }
      await pause();
    }
    running = false;
  };
  const hear = ({ data: q }) => { if (q.do === 'adopt') W.adopt(q); else if (q.do === 'port') { if (q.builder) others.push(q.port); else q.port.onmessage = hear; return; } else line.push(q); run(); };
  self.onmessage = hear;
}
