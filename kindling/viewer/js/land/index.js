// The land for a page: `ctx.land ||= new LandSource(ctx.grid)`. All slow work is done in workers, so the picture never waits.
//   source.set(record)     tell it view.land; the same ground again costs nothing
//   source.early           promise of the whole planet as six coarse squares, long before the first Land
//   source.now             the Land shown (heights, water, places for towns), or null at first
//   source.high            [m, m] where this planet's heights begin, and its peaks: for colouring them. Changes only when another planet comes
//   source.on(f)           f(land, changed) for every new Land, at once if there is one
//   source.tile(..) trees(..) way(..) fields(..)   promises of squares of ground, of trees, of roads, of fields; source.forget(promise)
// Everything about the land is asked of these; no layer works out its own. docs/CONTRACTS.md, "The land module", has examples.
import { Land } from './land.js';
import { PATCH } from './rivers.js';
import { Work } from './worker.js';
import { landName } from './book.js';
import { Opening } from './opening.js';
export { Land, newWater, M, METRE } from './land.js';
export { seats } from './seats.js';
export { wayAt, Roads, LAND, DECK, SEA } from './roads.js';
export { grove, soft, cover, COVER_GLSL, trees, fields, TREES } from './wood.js';

const same = (a, b) => { if (a === b) return true; if (!a || !b || a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; };
const alike = (a, b) => a === b || same(a.z || a.height, b.z || b.height) && same(a.down, b.down);
/** Where the heights of this very planet begin and where only its peaks are, in metres: of 100 places on land 65 lie below the one and 97 below the other. */
const heights = z => { const dry = Array.from(z).filter(v => v > 0).sort((a, b) => a - b), at = q => dry[Math.floor(q * dry.length)] || 0, low = Math.max(60, at(.65)); return [low, Math.max(low + 200, at(.97))]; };
/** Are these the heights of another planet, and not of the same one after somebody has dug in it? Two planets have nothing to do with each other: their heights do not go together. */
const other = (a, b) => { const n = a.length; if (n !== b.length) return true; let p = 0, q = 0; for (let i = 0; i < n; i++) { p += a[i]; q += b[i]; } p /= n; q /= n; let ab = 0, aa = 0, bb = 0; for (let i = 0; i < n; i++) { const x = a[i] - p, y = b[i] - q; ab += x * y; aa += x * x; bb += y * y; } return ab < .5 * Math.sqrt(aa * bb); };
const ROADS = new Set(['way', 'fields', 'town']);                          // what only the builder can answer
/** About what an answer takes up: the plan of a town is a megabyte of small lists, and none of it in buffers. */
const bytes = r => { const seen = new Set(); let n = 200; const go = o => { if (typeof o === 'number') n += 16; else if (ArrayBuffer.isView(o)) { n += 100; if (!seen.has(o.buffer)) { seen.add(o.buffer); n += o.buffer.byteLength; } } else if (o && typeof o === 'object') { n += 40; for (const k in o) go(o[k]); } }; go(r); return n; };
const cores = () => typeof navigator !== 'undefined' && navigator.hardwareConcurrency || 2;

export class LandSource {
  /** workers: how many; 0: all in the page. keep: megabytes of squares and trees to remember. */
  constructor(grid, { workers = typeof Worker === 'undefined' ? 0 : cores() >= 6 ? 3 : 2, keep = 64, make = () => new Worker(new URL('./worker.js', import.meta.url), { type: 'module' }) } = {}) {
    this.grid = grid; this.now = null; this.shown = 0; this.version = 0; this.record = null; this.building = null; this.wanted = null; this.keep = keep * 1e6; this.held = 0; this.asked = new Map(); this.line = []; this.jobs = new Map(); this.next = 0; this.listeners = new Set(); this.crew = []; this.closed = false; this.early = new Promise(done => { this.gaveEarly = done; }); this.opened = null; this.opening = Promise.resolve(null);
    if (workers) try {
      for (let i = 0; i < workers; i++) { const w = make(); w.onmessage = ({ data }) => this.answer(data); w.onerror = e => { e.preventDefault?.(); this.alone(); }; this.crew.push({ w, busy: 0 }); }
      for (let i = 1; i < workers; i++) { const { port1, port2 } = new MessageChannel(); this.crew[0].w.postMessage({ do: 'port', builder: true, port: port1 }, [port1]); this.crew[i].w.postMessage({ do: 'port', port: port2 }, [port2]); }
    } catch { this.crew.forEach(c => c.w.terminate()); this.crew = []; }
    if (!this.crew.length) this.own = new Work();
  }
  /** A promise of the bytes of a book of roads (book.js), as recordings may have one. Roads wait for it, but not for ever. */
  book(coming) { this.reading = true; const go = () => { if (this.reading) { this.reading = false; this.pump(); } }; setTimeout(go, 20000); coming.then(bytes => { if (this.closed) return; this.pages = bytes; this.send({ do: 'book', bytes }, 0, n => { this.booked = n; go(); }); }).catch(e => { console.warn('no book of roads: ' + e.message); go(); }); }
  /** A promise of the bytes of an opening (opening.js), after `set`: `opened` is then what is known of the land before there is one, for the coarsest squares and for where towns
   *  stand. `opening` tells when: a promise of it, or of null if it does not fit or the land itself was sooner. */
  open(coming) { const land = this.building; this.opening = coming.then(bytes => this.closed || this.now || !land ? null : this.opened = new Opening(bytes, landName(Float32Array.from(land.z || land.height), land.down || null))).catch(e => { console.warn('no opening: ' + e.message); return null; }); }
  on(f) { this.listeners.add(f); if (this.now) f(this.now, null); return () => this.listeners.delete(f); }
  /** Is the land that `set` was last told about the one shown? If not, it is on its way. */
  get settled() { return !!this.now && !this.building && !this.wanted; }
  /** record: what data.land gives. The Land follows some moments later; until then `now` is the one before, and squares and roads of it
   *  are still to be had. Told faster than it can build, it shows what it has finished and goes on with the newest. */
  set(record) {
    if (!record || this.closed) return; const last = this.wanted || this.building || this.record; if (last && (last === record || last.key !== undefined && last.key === record.key && last.height === record.height || alike(last, record))) return;
    if (this.building) { this.wanted = this.building !== record && !alike(this.building, record) ? record : null; return; } if (this.record && alike(this.record, record)) { this.wanted = null; return; } this.build(record);
  }
  build(record) {
    this.building = record; const land = { height: record.z || record.height, down: record.down || null, key: record.key }, n = this.grid.n, version = ++this.version;
    if (!this.high || other(this.tall, land.height)) this.high = heights(land.height); this.tall = land.height;
    if (version === 1) this.send({ do: 'early', n, land, points: 128 }, this.crew.length > 1 ? 1 : 0, r => this.gaveEarly(r));          // by another than the one that builds, which begins at once
    this.send({ do: 'build', n, land, version }, 0, r => {
      this.building = null; if (r) { this.record = record; this.booked = r.book; const was = this.now, L = this.now = Land.from(this.grid, r.pack), { changed } = r; this.shown = version; this.gaveEarly(null);
        // what was finished and looks different now is thrown away; what is under way will be worked out again without anybody asking
        for (const [key, t] of this.asked) if (t.done && (!changed || !t.at || this.touched(changed, t.at))) this.drop(key, t); else if (t.done) renumber(t.r, was, L);
        for (const f of [...this.listeners]) try { f(L, changed); } catch (e) { console.error(e); } }
      const w = this.wanted; this.wanted = null; if (w && !alike(w, record)) this.build(w); this.pump();
    });
  }
  /** Does a square of the map look different after a change? */
  touched(changed, { face, level, i, j }) { if (!changed) return true; const N = this.grid.n * PATCH, s = N / 2 ** level, a = Math.max(0, Math.floor(i * s - .3)), b = Math.min(N - 1, Math.floor((i + 1) * s + .3)), c = Math.max(0, Math.floor(j * s - .3)), d = Math.min(N - 1, Math.floor((j + 1) * s + .3)); for (let y = c; y <= d; y++) for (let x = a; x <= b; x++) if (changed[(face * N + y) * N + x]) return true; return false; }

  // ---- asking: every promise is kept as long as somebody wants it. It gives null only for what does not exist, or was forgotten.
  /** Land.tile. urgency: the least first; ask again for the same square to change it, that costs nothing. */
  tile(face, level, i, j, n = 32, urgency = level) { return this.ask('t' + face + '/' + level + '/' + i + '/' + j + '/' + n, { do: 'tile', face, level, i, j, n }, urgency, { face, level, i, j }); }
  /** The trees of a square: see wood.js `trees`; young: the younger ones beside them too, which takes three times as long. */
  trees(face, level, i, j, urgency = 20, young = false) { return this.ask((young ? 'y' : 'w') + face + '/' + level + '/' + i + '/' + j, { do: 'trees', face, level, i, j, young }, urgency, { face, level, i, j }); }
  /** The road between two towns' places (numbers from `seats`), or null where there is none. See roads.js `lay` for what it says. */
  way(a, b, urgency = 50) { return this.ask('r' + Math.min(a, b) + '-' + Math.max(a, b), { do: 'way', a, b }, urgency, null); }
  /** The fields of the town at a place, clear of its roads to the places in `to`: see wood.js `fields`. */
  fields(seat, to = [], urgency = 60, most = 260) { to = [...to].sort((a, b) => a - b); return this.ask('f' + seat + ':' + to + ':' + most, { do: 'fields', seat, to, most }, urgency, null); }
  /** The plan of the town `uid` at a place: see town.js. null for a drowned one. */
  town(seat, uid, urgency = 40) { return this.ask('p' + seat + ':' + uid, { do: 'town', seat, uid }, urgency, null); }
  ask(key, q, urgency, at) {
    let t = this.asked.get(key); if (t) { if (t.done) { this.asked.delete(key); this.asked.set(key, t); } else t.urgency = urgency; return t.p; }
    t = { key, q, at, urgency, done: false, sent: 0, size: 0, p: null, give: null }; t.p = new Promise(give => { t.give = give; }); t.p.landKey = key; if (this.closed) { t.give(null); return t.p; } this.asked.set(key, t); this.line.push(t); this.pump(); return t.p;
  }
  /** Not wanted any more: frees the place in the queue. Takes the promise, which then gives null if it had not been kept yet. */
  forget(p) { const t = p && this.asked.get(p.landKey); if (!t || t.p !== p || t.done) return; this.asked.delete(t.key); const i = this.line.indexOf(t); if (i >= 0) this.line.splice(i, 1); t.give(null); }
  /** A promise of how much the one that seeks roads remembers: worker.js `sizes`. */
  sizes() { return new Promise(done => this.send({ do: 'sizes', version: this.shown }, 0, done)); }
  drop(key, t) { this.asked.delete(key); this.held -= t.size; }
  /** How many squares and roads are still to come. */
  get waiting() { let n = 0; for (const t of this.asked.values()) if (!t.done) n++; return n; }

  pump() {
    if (!this.shown || this.closed) return; const hands = this.crew.length || 1;
    for (;;) {
      // the most urgent for which somebody is free: only the builder knows roads, and it draws squares when it has nothing else to do
      let best = null, who = -1; for (const t of this.line) { if (best && t.urgency >= best.urgency) continue; const road = ROADS.has(t.q.do); let w = -1; for (let h = hands - 1; h >= 0; h--) if ((!road || !h) && (h || hands < 2 || road || !this.building && !this.roads) && this.room(h, road)) { w = h; break; } if (w >= 0) { best = t; who = w; } }
      if (!best) return; this.line.splice(this.line.indexOf(best), 1); this.give(best, who);
    }
  }
  room(h, road) { if (road && this.reading) return false; const c = this.crew[h]; if (!c) return !this.mine; return road ? !this.roads : c.busy < 2; }
  give(t, h) {
    const version = this.shown, road = ROADS.has(t.q.do); if (road) this.roads = true; const from = this.now;
    this.send({ ...t.q, version }, h, (r, error) => {
      if (road) this.roads = false; if (this.asked.get(t.key) !== t) { this.pump(); return; }
      if (!error && (t.at && !r || this.now !== from && !(t.at && this.unchanged(version, t.at)))) { this.line.push(t); this.pump(); return; }          // the land changed under it, or had gone already (a square is never nothing): once more
      if (this.now !== from) renumber(r, from, this.now); t.done = true; t.r = r; if (error) this.asked.delete(t.key); else { t.size = bytes(r); this.held += t.size; for (const [k, e] of this.asked) { if (this.held <= this.keep) break; if (e.done && e !== t) this.drop(k, e); } } t.give(r ?? null); this.pump();
    });
  }
  unchanged(version, at) { if (version !== this.shown - 1 || !this.lastChanged) return false; return !this.touched(this.lastChanged, at); }

  // ---- the crew
  send(q, h, done) {
    q.id = ++this.next; const c = this.crew[h]; this.jobs.set(q.id, { q, h, done }); if (c) { c.busy++; c.w.postMessage(q); return; }
    this.mine = q.do === 'tile' || q.do === 'trees' || ROADS.has(q.do) ? q.id : this.mine;
    setTimeout(async () => { let r = null, error = null; try { const g = this.own[q.do](q); if (g && typeof g.next === 'function') { let s; for (let t = now(); !(s = g.next()).done;) if (now() - t > 8) { await new Promise(f => setTimeout(f)); t = now(); } r = s.value; } else r = g; } catch (e) { error = String(e.stack || e); } this.answer({ id: q.id, r, error }); });
  }
  answer({ id, r, error }) { const j = this.jobs.get(id); if (!j) return; this.jobs.delete(id); const c = this.crew[j.h]; if (c) c.busy--; else if (this.mine === id) this.mine = 0; if (error) console.error('land:', error); if (j.q.do === 'build' && r) this.lastChanged = r.changed; j.done(error ? null : r, error); }
  /** No worker to be had, or one broke down: from now on here. */
  alone() { if (!this.crew.length || this.closed) return; for (const c of this.crew) c.w.terminate(); this.crew = []; this.own = new Work(); if (this.pages) this.own.book({ bytes: this.pages }); this.roads = false; this.mine = 0; const record = this.wanted || this.building || this.record; this.jobs.clear(); this.building = this.wanted = null; for (const t of this.asked.values()) if (!t.done && !this.line.includes(t)) this.line.push(t); if (record) this.build(record); }
  dispose() { this.closed = true; for (const c of this.crew) c.w.terminate(); this.crew = []; for (const t of this.asked.values()) if (!t.done) t.give(null); this.asked.clear(); this.line.length = 0; this.jobs.clear(); this.listeners.clear(); this.gaveEarly(null); }
}
/** The rivers of a square that stayed the same over a change of the land: the same lines, but the list of reaches they are named by may have been counted anew. */
const renumber = (r, a, b) => { const l = r?.rivers?.reach; if (l && a && b) for (let i = 0; i < l.length; i++) l[i] = b.rivers.reachOf[a.rivers.cellOf[l[i]]]; };
const now = () => performance.now();
