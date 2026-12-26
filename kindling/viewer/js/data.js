// Everything the viewer knows about a recording. Nothing here blocks: ask for a frame, get what is there.
//
//   data.frame(i)    decoded frame or null; asking also schedules loading
//   data.nearest(i)  closest frame already in memory or null
//   frame            { i, step, raw: Uint8Array [F*C], field(name) -> Uint8Array [C], sites: Table, people: Table }
//   Table            { n, stride, rows: Float32Array, at(row, col), find(uid) -> row or -1 }
//   data.S, data.P   column numbers by name: frame.sites.rows[r * frame.sites.stride + data.S.pop]
//   data.lut[name]   Float32Array(256): byte -> physical value. data.value(name, byte) does the same.
//   data.land(i)     { height: Int16Array [C] m, plate, river: Uint8Array [C], key, index } or null
//   data.events, data.designs, data.cast, data.sites, data.why, data.mats   (empty until loaded; bus 'data' {name})
//   data.eventById / designById: Map
import { load } from './worker.js';

const MB = 1 << 20;

export class Table {
  constructor(rows, stride, a, b) {
    this.rows = rows.subarray(a * stride, b * stride);
    this.stride = stride;
    this.n = b - a;
    this.index = null;
  }
  at(row, col) { return this.rows[row * this.stride + col]; }
  /** Row whose first column (uid) matches, or -1. Indexed on first use. */
  find(uid) {
    if (!this.index) {
      this.index = new Map();
      for (let r = 0; r < this.n; r++) this.index.set(this.rows[r * this.stride], r);
    }
    return this.index.get(uid) ?? -1;
  }
}

class Frame {
  constructor(data, i, raw, sites, people) {
    this.data = data; this.i = i; this.step = data.step0 + i * data.stepsPerFrame;
    this.raw = raw; this.sites = sites; this.people = people;
  }
  field(name) {
    const k = this.data.F[name], C = this.data.C;
    return k === undefined ? null : this.raw.subarray(k * C, (k + 1) * C);
  }
}

export class Data {
  constructor(bus, opts = {}) {
    this.bus = bus;
    this.budget = (opts.memoryMB || defaultBudget()) * MB;
    this.events = []; this.designs = []; this.cast = {}; this.sites = {}; this.why = {}; this.mats = [];
    this.eventById = new Map(); this.designById = new Map();
    this.manifest = null;
    this.stats = { loaded: 0, evicted: 0, failed: 0, bytes: 0, lastMs: 0 };
    this.chunks = new Map();       // chunk index -> { frames, bytes, used }
    this.keys = new Map();         // chunk index -> first frame, kept for instant scrubbing
    this.keyBytes = 0;
    this.lands = new Map();
    this.jobs = new Map();         // name -> { id, kind, ... }
    this.failed = new Map();       // name -> { until, tries }
    this.want = [];
    this.asked = new Map();
    this.tick = 0;
    this.cur = 0; this.dir = 1; this.rate = 0;
    this.version = 0;              // grows whenever something new can be drawn
    this.workers = []; this.calls = new Map(); this.nextId = 1; this.turn = 0;
  }

  async open(url, { live = false } = {}) {
    this.base = url.endsWith('/') ? url : url + '/';
    const m = await this.json('manifest.json').catch(e => { throw new Error(`No recording could be read at ${url} (${e.message}).`); });
    if (!m || m.version !== 1) throw new Error('This is not a Kindling recording (manifest version 1).');
    this.startWorkers();
    this.apply(m);
    this.live = live || m.live === true;
    const first = this.loadLand(0);
    this.side();
    this.focus(0, 1, 0);
    await first;
    if (this.live) this.connect();
    return m;
  }

  apply(m) {
    this.manifest = m;
    this.n = m.n_face; this.C = 6 * m.n_face ** 2;
    this.step0 = m.step0 || 0; this.stepsPerFrame = m.steps_per_frame;
    this.perChunk = m.frames_per_chunk; this.frames = m.n_frames;
    this.F = {}; this.lut = {};
    m.fields.forEach((f, k) => { this.F[f.name] = k; this.lut[f.name] = lut(f); });
    this.S = Object.fromEntries(m.site_fields.map((n, i) => [n, i]));
    this.P = Object.fromEntries(m.person_fields.map((n, i) => [n, i]));
    this.mats = m.mats || [];
    this.replan = true;
  }
  value(name, byte) { return this.lut[name][byte]; }

  async json(name) {
    const r = await fetch(new URL(name, new URL(this.base, globalThis.location?.href)), { cache: 'no-cache' });
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    return r.json();
  }

  /** The side files. Each lands on its own; a missing one is noted, not fatal. */
  side(names = ['events', 'designs', 'cast', 'sites', 'why']) {
    return Promise.all(names.map(async name => {
      const file = this.manifest[name] === undefined ? name + '.json' : this.manifest[name];
      if (!file) return;
      try {
        const v = await this.json(file);
        this[name] = v;
        if (name === 'events') this.eventById = new Map(v.map(e => [e.id, e]));
        if (name === 'designs') this.designById = new Map(v.map(d => [d.id, d]));
        this.bus?.emit('data', { name });
      } catch (e) { console.info(`recording has no ${file} (${e.message})`); }
    }));
  }

  // ---- frames ---------------------------------------------------------------------------------------------

  frame(i) {
    i = Math.round(i);
    if (i < 0 || i >= this.frames) return null;
    const k = Math.floor(i / this.perChunk), c = this.chunks.get(k), j = i - k * this.perChunk;
    if (c) {
      c.used = ++this.tick;
      if (c.frames[j]) return c.frames[j];
      if (performance.now() - c.time > 1000) c.stale = true;       // live: the chunk has grown since we read it
    }
    if (j === 0 && this.keys.has(k)) { this.ask(k); return this.keys.get(k); }
    this.ask(k);
    return null;
  }
  ask(k) {
    if (this.asked.has(k)) return;
    this.asked.set(k, 1);
    if (this.asked.size > 3) this.asked.delete(this.asked.keys().next().value);    // forget old wishes while scrubbing
    this.replan = true;
  }

  nearest(i) {
    let best = null, d = Infinity;
    const P = this.perChunk;
    const look = f => { if (f) { const e = Math.abs(f.i - i); if (e < d) { d = e; best = f; } } };
    for (const [k, c] of this.chunks) {
      if (!c.frames.length) continue;
      look(c.frames[Math.min(c.frames.length - 1, Math.max(0, Math.round(i - k * P)))]);
    }
    for (const f of this.keys.values()) look(f);
    return best;
  }

  /** Called every rendered frame with the playhead. Plans what to load and starts it. */
  focus(t, dir = 1, rate = 0) {
    const k = Math.floor(t / this.perChunk);
    if (k !== this.cur || dir !== this.dir || Math.abs(rate - this.rate) > this.rate * .3 + .01) this.replan = true;
    this.cur = k; this.dir = dir; this.rate = rate; this.t = t;
    if (this.replan) this.plan();
    this.pump();
  }

  plan() {
    this.replan = false;
    const last = Math.ceil(this.frames / this.perChunk) - 1, w = [], k = this.cur;
    const add = (c, first) => {
      if (c < 0 || c > last) return;
      const name = (first ? 'k' : 'c') + c;
      if (!w.some(x => x.name === name)) w.push({ name, k: c, first });
    };
    add(k);
    // the frame after the last one of this chunk is needed to blend
    if (this.t % this.perChunk > this.perChunk - 1.5) add(k + 1);
    for (const c of this.asked.keys()) add(c);
    const ahead = Math.min(4, 1 + Math.ceil(this.rate * 3 / this.perChunk));
    for (let a = 1; a <= ahead; a++) add(k + a * this.dir);
    add(k - this.dir);
    // keyframes: coarse to fine over the whole recording, so any scrub lands near something
    if (this.keyBytes < this.budget / 4) {
      let step = 1; while (step <= last) step *= 2;
      for (; step >= 1; step /= 2) for (let c = 0; c <= last; c += step) if (!this.keys.has(c)) add(c, true);
    }
    this.want = w;
  }

  pump() {
    const limit = this.workers.length > 1 ? 3 : 2;
    const wanted = j => j.kind !== 'chunk' || this.want.some(w => w.name === j.name);
    const now = performance.now();
    for (const w of this.want) {
      const c = this.chunks.get(w.k);
      if (w.first ? (this.keys.has(w.k) || c) : (c && !c.stale)) {
        if (w.first && c && !this.keys.has(w.k)) this.keep(w.k, c.frames[0]);
        continue;
      }
      if (this.jobs.has(w.name)) continue;
      if ((this.failed.get(w.name)?.until || 0) > now) continue;
      if (this.jobs.size >= limit) {
        if (w.first) return;                              // background work waits its turn
        // the playhead moved: give up a download nobody wants any more
        for (const j of this.jobs.values()) if (!wanted(j)) { this.abort(j); break; }
        if (this.jobs.size >= limit) return;
      }
      this.fetchChunk(w);
    }
  }

  async fetchChunk({ name, k, first }) {
    const path = this.manifest.chunks[k];
    if (!path) { this.asked.delete(k); return; }
    const c = this.chunks.get(k), t0 = performance.now();
    const job = { name, kind: 'chunk' };
    this.jobs.set(name, job);
    try {
      const d = await this.call({ type: 'chunk', url: this.url(path), F: this.manifest.fields.length, C: this.C, first: !!first,
        nSite: this.manifest.site_fields.length, nPerson: this.manifest.person_fields.length, fresh: this.live || !!c?.stale }, job);
      if (job.aborted) return;
      this.failed.delete(name);
      const FC = this.manifest.fields.length * this.C, frames = d.at.map((o, j) => new Frame(this, k * this.perChunk + j,
        d.fields.subarray(o, o + FC), new Table(d.sites, this.manifest.site_fields.length, d.siteAt[j], d.siteAt[j + 1]),
        new Table(d.people, this.manifest.person_fields.length, d.personAt[j], d.personAt[j + 1])));
      if (!frames.length) throw new Error('empty chunk');
      if (first) { this.keys.set(k, frames[0]); this.keyBytes += FC; }
      else {
        if (c) this.stats.bytes -= c.bytes;
        const bytes = d.fields.byteLength + d.sites.byteLength + d.people.byteLength;
        this.chunks.set(k, { frames, bytes, used: ++this.tick, time: t0 });
        this.stats.bytes += bytes;
        this.asked.delete(k);
        if (!this.keys.has(k)) this.keep(k, frames[0]);
        this.evict();
      }
      this.stats.loaded++; this.stats.lastMs = performance.now() - t0;
      this.version++;
      this.bus?.emit('loaded', { chunk: k, first: !!first });
    } catch (e) {
      if (!job.aborted) {
        const tries = (this.failed.get(name)?.tries || 0) + 1;
        this.failed.set(name, { tries, until: performance.now() + Math.min(30000, 500 * 2 ** tries) });
        this.stats.failed++;
        this.asked.delete(k);
        if (tries === 1) console.warn(`could not load ${path}: ${e.message}`);
      }
    }
    if (this.jobs.get(name) === job) this.jobs.delete(name);
    this.replan = true;
  }

  /** Copy a frame's fields so the keyframe does not hold its whole chunk in memory. */
  keep(k, f) {
    if (!f || this.keyBytes >= this.budget / 4) return;
    const t = f.sites, p = f.people;
    this.keys.set(k, new Frame(this, f.i, f.raw.slice(), new Table(t.rows.slice(), t.stride, 0, t.n), new Table(p.rows.slice(), p.stride, 0, p.n)));
    this.keyBytes += f.raw.byteLength;
  }

  evict() {
    while (this.stats.bytes + this.keyBytes > this.budget && this.chunks.size > 2) {
      let old = -1, used = Infinity;
      for (const [k, c] of this.chunks) if (c.used < used && Math.abs(k - this.cur) > 1) { used = c.used; old = k; }
      if (old < 0) return;
      this.stats.bytes -= this.chunks.get(old).bytes;
      this.chunks.delete(old);
      this.stats.evicted++;
    }
  }

  // ---- land -----------------------------------------------------------------------------------------------

  landIndex(i) {
    const L = this.manifest.land;
    let k = 0;
    for (let j = 1; j < L.length; j++) if (L[j].frame <= i) k = j;
    return k;
  }
  /** Terrain in force at frame i, or the closest one loaded while the right one is on its way. */
  land(i) {
    if (!this.manifest) return null;
    const want = this.landIndex(i);
    const hit = this.lands.get(want);
    if (hit) return hit;
    this.loadLand(want);
    for (let k = want - 1; k >= 0; k--) if (this.lands.has(k)) return this.lands.get(k);
    return this.lands.values().next().value || null;
  }
  async loadLand(index) {
    const e = this.manifest.land[index], name = 'l' + index;
    if (!e || this.jobs.has(name) || (this.failed.get(name)?.until || 0) > performance.now()) return;
    const job = { name, kind: 'land' };
    this.jobs.set(name, job);
    try {
      const d = await this.call({ type: 'land', url: this.url(e.path), C: this.C, fresh: this.live }, job);
      if (job.aborted) return;
      d.index = index; d.key = e.path + '#' + this.nextId;
      this.lands.set(index, d);
      this.version++;
      this.bus?.emit('land', { index, frame: e.frame });
    } catch (err) {
      if (job.aborted) return;
      this.failed.set(name, { until: performance.now() + 5000 });
      console.warn(`could not load ${e.path}: ${err.message}`);
    }
    this.jobs.delete(name);
  }

  // ---- workers --------------------------------------------------------------------------------------------

  url(path) { return new URL(path, new URL(this.base, globalThis.location?.href)).href; }

  startWorkers() {
    if (typeof Worker === 'undefined' || this.workers.length) return;
    const n = (navigator.hardwareConcurrency || 4) > 4 ? 2 : 1;
    try {
      for (let i = 0; i < n; i++) {
        const w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
        w.onmessage = ({ data: m }) => {
          const c = this.calls.get(m.id);
          this.calls.delete(m.id);
          m.ok ? c?.yes(m.ok) : c?.no(new Error(m.error));
        };
        w.onerror = e => {                                // the worker itself is broken: decode on this thread
          console.warn('decoder worker failed, decoding on the main thread', e.message || '');
          this.workers = this.workers.filter(x => x !== w);
          for (const [id, c] of this.calls) if (c.w === w) { this.calls.delete(id); load(c.msg).then(c.yes, c.no); }
        };
        this.workers.push(w);
      }
    } catch (e) { console.warn('no decoder worker', e); }
  }
  call(msg, job) {
    msg.id = job.id = this.nextId++;
    if (!this.workers.length) return load(msg);
    const w = job.w = this.workers[this.turn++ % this.workers.length];
    return new Promise((yes, no) => { this.calls.set(msg.id, { yes, no, w, msg }); w.postMessage(msg); });
  }
  abort(job) {
    job.aborted = true;
    job.w?.postMessage({ type: 'abort', id: job.id });
    this.jobs.delete(job.name);
  }

  // ---- live server ----------------------------------------------------------------------------------------

  connect() {
    const u = new URL('live', new URL(this.base, location.href));
    u.protocol = u.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = this.ws = new WebSocket(u);
    ws.onopen = () => { this.connected = true; this.retry = 500; this.bus.emit('live', { connected: true }); };
    ws.onmessage = e => {
      let m; try { m = JSON.parse(e.data); } catch { return; }
      if (m.frame !== undefined) this.grow(m.frame);
      this.bus.emit('server', m);
    };
    ws.onclose = () => {
      if (this.connected) this.bus.emit('live', { connected: false });
      this.connected = false;
      this.retry = Math.min(15000, (this.retry || 500) * 2);
      if (!this.closed) setTimeout(() => this.connect(), this.retry);
    };
  }
  /** Send a message to the live server. Returns false when watching a file. */
  send(msg) {
    if (!this.connected) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }
  /** A frame was appended. The manifest and side files are refetched at most once a second. A frame number
   *  lower than what we have means history was rewritten (a god act in the past), so later frames are dropped. */
  grow(frame) {
    if (frame + 1 < this.frames) this.rewind(frame);
    this.pendingFrame = frame;
    if (this.refreshing) return;
    this.refreshing = setTimeout(async () => {
      try {
        const m = await this.json('manifest.json');
        const k = Math.floor(this.pendingFrame / this.perChunk), c = this.chunks.get(k);
        this.apply(m);
        if (c && c.frames.length < Math.min(this.perChunk, m.n_frames - k * this.perChunk)) c.stale = true;
        this.replan = true;
        this.bus.emit('grow', { n: m.n_frames });
        await this.side(['events', 'designs', 'cast', 'sites', 'why']);
      } catch (e) { console.info('live refresh failed', e.message); }
      this.refreshing = null;
    }, 1000);
  }
  rewind(frame) {
    for (const j of [...this.jobs.values()]) this.abort(j);       // whatever is on its way belongs to the old history
    const k0 = Math.floor(frame / this.perChunk);
    for (const [k, c] of this.chunks) if (k >= k0) { this.stats.bytes -= c.bytes; this.chunks.delete(k); }
    for (const k of [...this.keys.keys()]) if (k * this.perChunk >= frame) { this.keys.delete(k); this.keyBytes -= this.manifest.fields.length * this.C; }
    for (const i of [...this.lands.keys()]) if (this.manifest.land[i]?.frame >= frame) this.lands.delete(i);
    this.failed.clear();
    this.replan = true;
    this.version++;
  }

  dispose() {
    this.closed = true;
    this.ws?.close();
    for (const w of this.workers) w.terminate();
  }
}

function lut({ lo, hi, log }) {
  const t = new Float32Array(256);
  for (let b = 0; b < 256; b++) t[b] = log ? (b ? lo * Math.pow(hi / lo, b / 255) : 0) : lo + (hi - lo) * b / 255;
  return t;
}
function defaultBudget() {
  const gb = globalThis.navigator?.deviceMemory || 8;
  return gb >= 8 ? 768 : gb >= 4 ? 384 : 192;
}
