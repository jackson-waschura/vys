// A history being made: the machine, the book, and every frame so far, in memory and in the recording format of
// docs/CONTRACTS.md. `file(name)` answers like the directory of a recording, so whatever reads recordings can read this.
import { Book } from './book.js';
import { applyAction, BadAction } from './god.js';

export { BadAction };
const pad = (n, w = 5) => String(n).padStart(w, '0');
const num = x => Number.isFinite(x) ? Number(Number(x).toPrecision(6)) : 0;

async function through(bytes, stream) {
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());
}
export const gzip = b => through(b, new CompressionStream('gzip'));
export const gunzip = b => through(b, new DecompressionStream('gzip'));

export class Recording {
  /** everyFrames: a checkpoint is kept every so many frames, thinned to at most `keep` on long histories. */
  constructor(machine, { perChunk = 16, everyFrames = 8, keep = 40, cap = 24 } = {}) {
    Object.assign(this, { m: machine, L: machine.layout, per: perChunk, every: everyFrames, keep, cap });
    this.C = 6 * this.L.cfg.n_face ** 2; this.SEASON = this.L.steps_per_frame;
    this.ms = { step: 0, frame: 0, book: 0, create: 0, steps: 0 };
  }

  create(seed, given = {}) {
    const m = this.m, t = performance.now();
    this.causes = m.causes(seed, given); this.seed = seed;
    m.create(seed, this.causes);
    if (!m.views.has('grid.ready')) { m.x.grid(); m.views.set('grid.ready', new Uint8Array(1)); }
    m.x.rain(); m.x.bed();                                // the size its rivers have over many years
    m.x.lore();
    this.ms.create = performance.now() - t;
    this.book = new Book(m, seed, { cap: this.cap });
    this.step0 = m.step; this.k = 0;                      // k: weeks into the running season
    this.frames = 0; this.closed = []; this.open = []; this.land = []; this.digests = []; this.checkpoints = []; this.actions = [];
    this.summary = { pop: [], sites: [], machines: [], power: [], designs: [] };
    this.bad = 0;
    m.x.look();
    this.book.notes();
    this.takeFrame();
    return this;
  }

  /** One week. True when that completed a season, which has then been recorded. */
  tick() {
    const m = this.m, t0 = performance.now();
    m.x.step();
    const t1 = performance.now();
    this.book.notes();
    this.ms.step += (t1 - t0 - this.ms.step) * (this.ms.steps < 20 ? 1 / (this.ms.steps + 1) : .05); this.ms.steps++;
    this.k++;
    if (this.k < this.SEASON) return false;
    this.k = 0;
    this.takeFrame();
    return true;
  }

  takeFrame() {
    const m = this.m, f = k => m.f('frame.' + k), t0 = performance.now();
    m.x.frame();
    const t1 = performance.now(), i = this.frames, S = f('sites').shape[1], P = f('cast').shape[1];
    this.open.push({ step: m.step, fields: f('fields').slice(), sites: f('sites').slice(0, f('n_sites')[0] * S), people: f('cast').slice(0, f('n_cast')[0] * P) });
    if (i === 0 || f('land')[0]) this.land.push({ frame: i, height: f('height').slice(), plate: f('plate').slice(), river: f('river').slice(), down: f('down').slice(), fine: f('fine').slice() });
    for (const k of Object.keys(this.summary)) this.summary[k].push(num(f('sum.' + k)[0]));
    this.bad += f('bad')[0];
    this.digests.push(f('digest')[0]);
    this.book.frame(i, this.step0);
    this.frames = i + 1;
    if (this.open.length === this.per) this.close();
    if (i % this.every === 0) this.checkpoint();
    this.ms.frame = t1 - t0; this.ms.book = performance.now() - t1;
  }

  // ---- chunks ---------------------------------------------------------------------------------------------------------
  chunkBytes(frames) {
    const n = frames.reduce((a, f) => a + f.fields.length + 4 + f.sites.byteLength + f.people.byteLength, 0), b = new Uint8Array(n);
    let o = 0, prev = null;
    for (const f of frames) {
      if (prev) for (let k = 0; k < f.fields.length; k++) b[o + k] = f.fields[k] - prev[k]; else b.set(f.fields, o);
      prev = f.fields; o += f.fields.length;
      for (const [rows, w] of [[f.sites, this.L.site_fields.length], [f.people, this.L.person_fields.length]]) {
        const c = rows.length / w;
        b[o] = c & 255; b[o + 1] = c >> 8;
        b.set(new Uint8Array(rows.buffer, rows.byteOffset, rows.byteLength), o + 2);
        o += 2 + rows.byteLength;
      }
    }
    return b;
  }
  splitChunk(b, count) {
    const F = this.L.fields.length * this.C, out = [];
    let o = 0, prev = null;
    while (out.length < count) {
      const fields = b.slice(o, o + F), rows = [];
      if (prev) for (let k = 0; k < F; k++) fields[k] += prev[k];
      prev = fields; o += F;
      for (const w of [this.L.site_fields.length, this.L.person_fields.length]) {
        const bytes = (b[o] | b[o + 1] << 8) * w * 4;
        rows.push(new Float32Array(b.slice(o + 2, o + 2 + bytes).buffer));
        o += 2 + bytes;
      }
      out.push({ step: 0, fields, sites: rows[0], people: rows[1] });
    }
    return out;
  }
  close() {
    const c = { bytes: this.chunkBytes(this.open), zipped: false };
    this.closed.push(c);
    this.open = [];
    c.job = gzip(c.bytes).then(z => { c.bytes = z; c.zipped = true; });
  }
  async frame(i) {
    if (i < 0 || i >= this.frames) return null;
    const k = Math.floor(i / this.per), j = i - k * this.per;
    if (k >= this.closed.length) return this.open[j];
    const c = this.closed[k];
    if (this.cached?.c !== c) this.cached = { c, frames: this.splitChunk(c.zipped ? await gunzip(c.bytes) : c.bytes, this.per) };
    const f = this.cached.frames[j];
    f.step = this.step0 + i * this.SEASON;
    return f;
  }
  landAt(i) { return this.land.findLast(l => l.frame <= i); }

  // ---- the past ---------------------------------------------------------------------------------------------------------
  checkpoint() {
    const c = { frame: this.frames - 1, bytes: this.m.save(), zipped: false };
    c.job = gzip(c.bytes).then(z => { c.bytes = z; c.zipped = true; });
    this.checkpoints.push(c);
    const ck = this.checkpoints;
    while (ck.length > this.keep) {                          // drop the one whose loss lengthens a rerun least, as history.store
      const now = ck.at(-1).frame, gap = i => (ck[i + 1].frame - ck[i - 1].frame) / Math.sqrt(now - ck[i].frame + now * .25);
      let best = 1;
      for (let i = 2; i < ck.length - 2; i++) if (gap(i) < gap(best)) best = i;
      ck.splice(best, 1);
    }
  }

  /** Go back to frame f. What came after it is forgotten, god actions at f included. `rest()` is awaited between weeks so
   *  that a worker can still answer. Throws if the rerun is not bit for bit the history it replaces. */
  async rewind(f, rest = null, progress = null) {
    if (!(f >= 0 && f < this.frames)) throw new Error(`there is no frame ${f}`);
    const m = this.m, stepOf = i => this.step0 + i * this.SEASON;
    const ck = this.checkpoints.findLast(c => c.frame <= f);
    m.restore(ck.zipped ? await gunzip(ck.bytes) : ck.bytes);
    for (let i = ck.frame; i < f; i++) {
      for (const a of this.actions) if (a.step === stepOf(i)) { this.apply(a.action); m.x.look(); }
      for (let k = 0; k < this.SEASON; k++) { m.x.step(); if (rest) await rest(); }
      m.x.frame();
      progress?.((i + 1 - ck.frame) / (f - ck.frame));
      if (m.f('frame.digest')[0] !== this.digests[i + 1]) throw new Error(`the rerun differs from the recorded history at frame ${i + 1}`);
    }
    if (f + 1 < this.frames || this.actions.some(a => a.step >= stepOf(f))) {
      const k = Math.floor((f + 1) / this.per), left = f + 1 - k * this.per;
      if (k < this.closed.length) {
        const c = this.closed[k];
        this.open = left ? this.splitChunk(c.zipped ? await gunzip(c.bytes) : c.bytes, left) : [];
        this.closed.length = k;
      } else this.open.length = left;
      this.open.forEach((x, j) => { x.step = stepOf(k * this.per + j); });
      this.cached = null;
      this.frames = f + 1;
      this.digests.length = f + 1;
      for (const v of Object.values(this.summary)) v.length = f + 1;
      this.land = this.land.filter(l => l.frame <= f);
      this.checkpoints = this.checkpoints.filter(c => c.frame <= f);
      this.actions = this.actions.filter(a => a.step < stepOf(f));
      const last = await this.frame(f);
      this.book.rewind(f, stepOf(f), last.sites, this.L.site_fields.length);
    }
    this.k = 0;
  }

  /** An action, and what it does to the rivers: a new climate fills them differently for good. */
  apply(action) {
    const m = this.m, R = m.layout.regions.w.leaves.filter(l => l.name.startsWith('causes.')).map(l => m.f('w.' + l.name)), was = R.map(v => v[0]);
    const done = applyAction(m, action);
    if (R.some((v, i) => v[0] !== was[i])) m.x.rain();
    return done;
  }

  /** Do what a god asks, now. Returns the completed action; throws BadAction with a sentence for the person. */
  act(action) {
    const m = this.m, before = m.save();
    let done;
    try { done = this.apply(action); } catch (e) { m.restore(before); throw e; }
    this.actions.push({ step: m.step, action: done });
    m.x.look();
    this.book.notes(done);
    return done;
  }

  /** How the world looks at this moment, without recording it. */
  peek() {
    const m = this.m, eye = m.eye.slice(), f = k => m.f('frame.' + k);
    m.x.frame();
    const out = { step: m.step, fields: f('fields').slice(), sites: f('sites').slice(0, f('n_sites')[0] * f('sites').shape[1]),
      people: f('cast').slice(0, f('n_cast')[0] * f('cast').shape[1]), height: f('height').slice(), plate: f('plate').slice(), river: f('river').slice(), down: f('down').slice(), fine: f('fine').slice() };
    m.eye.set(eye);
    return out;
  }

  // ---- as a directory -----------------------------------------------------------------------------------------------------
  manifest() {
    const L = this.L, n = this.closed.length + (this.open.length ? 1 : 0);
    return { version: 1, live: true, title: this.book.names.planet(), seed: this.seed,
      causes: Object.fromEntries(Object.entries(this.causes).map(([k, v]) => [k, num(v)])), planet_text: '', n_face: L.cfg.n_face, radius_km: L.radius_km,
      step0: this.step0, steps_per_frame: this.SEASON, n_frames: this.frames, frames_per_chunk: this.per,
      chunks: Array.from({ length: n }, (_, i) => `chunk_${pad(i)}.bin`), land: this.land.map(l => ({ frame: l.frame, path: `land_${pad(l.frame)}.bin`, steady: true })),
      fields: L.fields, site_fields: L.site_fields, person_fields: L.person_fields, names: L.names, mats: this.book.mats, summary: this.summary,
      events: 'events.json', designs: 'designs.json', cast: 'cast.json', sites: 'sites.json', peoples: 'peoples.json', why: null,
      bad_numbers: this.bad, events_dropped: this.book.dropped, branch: null };
  }
  /** Contents of a file of this recording: an object for .json, bytes for .bin (plain or gzip), null if there is none. */
  async file(name) {
    if (name === 'manifest.json') return this.manifest();
    if (name === 'actions.json') return this.actions;
    if (name.endsWith('.json')) return this.book.table(name.slice(0, -5));
    const i = Number(name.slice(-9, -4));
    if (name.startsWith('chunk_')) {
      const c = this.closed[i];
      if (c) { await c.job; return c.bytes; }
      return i === this.closed.length && this.open.length ? gzip(this.chunkBytes(this.open)) : null;
    }
    const l = name.startsWith('land_') && this.land.find(l => l.frame === i);
    if (!l) return null;
    const C = this.C, b = new Uint8Array(C * 6);
    b.set(new Uint8Array(l.height.buffer)); b.set(l.plate, C * 2); b.set(l.river, C * 3); b.set(l.down, C * 4); b.set(l.fine, C * 5);
    return gzip(b);
  }
  stats() {
    const size = l => l.reduce((a, c) => a + c.bytes.length, 0);
    return { ms_step: this.ms.step, ms_frame: this.ms.frame, ms_book: this.ms.book, ms_create: this.ms.create, weeks: this.ms.steps,
      frames: this.frames, step: this.m.step, wasm_MB: this.m.memoryMB, history_MB: (size(this.closed) + this.land.length * this.C * 6) / 1048576,
      checkpoints_MB: size(this.checkpoints) / 1048576, checkpoints: this.checkpoints.length, bad_numbers: this.bad,
      source: this.L.source, packages: this.L.packages, cfg: this.L.cfg };
  }
}
