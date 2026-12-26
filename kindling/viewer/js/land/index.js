// The land for a page: `ctx.land ||= new LandSource(ctx.grid)`. It builds in a worker, so the picture never waits, and hands out
//   source.now            the Land shown (heights, water, places for towns), or null in the first second
//   source.set(record)    tell it view.land; the same ground again costs nothing
//   source.on(f)          f(land, changed) for every new Land, at once if there is one; changed: see Land.changed, null = everything
//   source.tile(...)      a promise of ground to draw. source.way(seatA, seatB): a promise of the road between two towns
// Everything about the land is asked of these; no layer works out its own. docs/CONTRACTS.md, "The land module", has examples.
import { Land } from './land.js';
import { PATCH } from './rivers.js';
import { work } from './worker.js';
export { Land, newWater, M, METRE } from './land.js';
export { seats } from './seats.js';
export { wayAt, Roads, LAND, DECK, SEA } from './roads.js';
export { grove, soft, cover, COVER_GLSL, trees, fields, TREES } from './wood.js';

const same = (a, b) => { if (a === b) return true; if (!a || !b || a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; };
export class LandSource {
  constructor(grid, { worker = typeof Worker !== 'undefined', keep = 220 } = {}) {
    this.grid = grid; this.now = null; this.version = 0; this.shown = 0; this.record = null; this.keep = keep; this.tiles = new Map(); this.ways = new Map(); this.listeners = new Set(); this.jobs = new Map(); this.line = []; this.busy = 0; this.next = 0; this.worker = null;
    if (worker) try { const w = this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' }); w.onmessage = ({ data }) => this.answer(data); w.onerror = () => this.alone(); } catch { this.worker = null; }
  }
  on(f) { this.listeners.add(f); if (this.now) f(this.now, null); return () => this.listeners.delete(f); }
  /** record: what data.land gives. The Land follows some moments later; until then `now` is the one before. */
  set(record) {
    const old = this.record; if (!record || old && (old === record || same(old.z || old.height, record.z || record.height) && same(old.down, record.down))) return; this.record = record;
    const land = { height: record.z || record.height, down: record.down || null, key: record.key }, version = ++this.version;
    for (const [id, j] of this.jobs) if (j.q.do === 'land') this.jobs.delete(id); this.line = this.line.filter(j => j.q.do !== 'land');
    this.ask({ do: 'land', n: this.grid.n, land, version, before: this.shown }, -1e9, version).then(r => {
      if (!r || version !== this.version) return; const L = this.now = Land.from(this.grid, r.pack), { changed } = r; this.shown = version;
      this.ways.clear(); if (!changed) this.tiles.clear(); else for (const [k, t] of this.tiles) if (this.touched(changed, t.at)) this.tiles.delete(k); for (const f of this.listeners) f(L, changed);
    });
  }
  /** Does a square of the map look different after a change? */
  touched(changed, { face, level, i, j }) { const N = this.grid.n * PATCH, s = N / 2 ** level, a = Math.max(0, Math.floor(i * s - 1)), b = Math.min(N - 1, Math.ceil((i + 1) * s)), c = Math.max(0, Math.floor(j * s - 1)), d = Math.min(N - 1, Math.ceil((j + 1) * s)); for (let y = c; y <= d; y++) for (let x = a; x <= b; x++) if (changed[(face * N + y) * N + x]) return true; return false; }
  /** Land.tile, elsewhere and remembered. urgency: least first. Ask again for the same one freely. */
  tile(face, level, i, j, n = 64, urgency = level) {
    const key = face + '/' + level + '/' + i + '/' + j + '/' + n; let t = this.tiles.get(key); if (t) { this.tiles.delete(key); this.tiles.set(key, t); return t.p; }
    t = { at: { face, level, i, j }, p: null }; t.p = this.ask({ do: 'tile', face, level, i, j, n }, urgency, this.version).then(r => { if (!r && this.tiles.get(key) === t) this.tiles.delete(key); return r; }); this.tiles.set(key, t); if (this.tiles.size > this.keep) this.tiles.delete(this.tiles.keys().next().value); return t.p;
  }
  /** The road between two towns' places (numbers from `seats`), or null where there is none. See roads.js `lay` for what it says. */
  way(a, b, urgency = 50) { const key = Math.min(a, b) + '-' + Math.max(a, b); let p = this.ways.get(key); if (!p) this.ways.set(key, p = this.ask({ do: 'way', a, b }, urgency, this.version)); return p; }
  ribbons(level, half, urgency = 5) { return this.ask({ do: 'ribbons', level, half }, urgency, this.version); }

  ask(q, urgency, version) { return new Promise(done => { const j = { q, urgency, version, done, id: ++this.next }; let i = this.line.length; this.line.push(j); while (i && this.line[i - 1].urgency > urgency) { this.line[i] = this.line[i - 1]; i--; } this.line[i] = j; this.pump(); }); }
  pump() {
    while (this.busy < 2 && this.line.length) {
      const j = this.line.shift(); if (j.version !== this.version) { j.done(null); continue; } this.busy++; this.jobs.set(j.id, j); j.q.id = j.id;
      if (this.worker) this.worker.postMessage(j.q); else setTimeout(() => { let r = null; try { r = work(j.q); } catch (e) { console.error(e); } this.answer({ id: j.id, r }); });
    }
  }
  answer({ id, r, error }) { this.busy--; if (error) console.error('land:', error); const j = this.jobs.get(id); this.jobs.delete(id); this.pump(); j?.done(j.version === this.version ? r : null); }
  /** No worker to be had: do it here. */
  alone() { this.worker?.terminate(); this.worker = null; const j = [...this.jobs.values()]; this.jobs.clear(); this.busy = 0; if (this.record && !j.some(e => e.q.do === 'land')) j.unshift({ q: { do: 'land', n: this.grid.n, land: { height: this.record.z || this.record.height, down: this.record.down || null, key: this.record.key }, version: this.version }, urgency: -1e9, version: this.version, done() {}, id: ++this.next }); j.sort((a, b) => a.urgency - b.urgency); this.line.unshift(...j); this.pump(); }
  dispose() { this.worker?.terminate(); this.worker = null; this.listeners.clear(); this.line.length = 0; }
}
