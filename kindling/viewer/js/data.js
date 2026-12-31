// Everything the viewer knows about a recording. Nothing here blocks: ask for a frame, get what is there.
//
//   data.frame(i)    decoded frame or null; asking also schedules loading
//   data.nearest(i)  closest frame already in memory or null
//   frame            { i, step, raw: Uint8Array [F*C], field(name) -> Uint8Array [C], sites: Table, people: Table }
//   Table            { n, stride, rows: Float32Array, at(row, col), find(uid) -> row or -1 }
//   data.S, data.P   column numbers by name: frame.sites.rows[r * frame.sites.stride + data.S.pop]
//   data.lut[name]   Float32Array(256): byte -> physical value. data.value(name, byte) does the same.
//   data.land(i)     { height: Int16Array [C] m, z: Float32Array [C] m (the same to 1/256 m; use it wherever water has to run
//                    downhill), plate, river: Uint8Array [C], down: Int32Array [C] (the cell that takes this one's water, -1 for
//                    the sea and hollows without an outlet) or null in old recordings, key, index } or null.
//                    `river` is what the river carries over many years: it stays the same until the land or the climate is changed
//   data.keys        Map: frames kept in memory to scrub and to rush over, by i / frames per chunk, so keys.get(3) is the
//                    first of chunk 3 and keys.get(3.25) one a quarter further; every one lies `data.every` after the last
//   data.busiest     {goods, road: greatest byte of these fields, trade: t/week from one town to another, version} in all frames
//                    seen so far; the files that hold moments from all of time come first, so it settles in the first seconds
//   data.epoch       grows when history was rewritten and frames known by their number are no longer the same
//   data.peoples, data.dyes   the peoples of the history, and which dye each has: dyes.js. `folk` of a town in frame.sites is that dye; what was recorded is
//                    in frame.sites.kin[row]. Told on the bus as 'data' {name: 'peoples'}
//   data.events, data.designs, data.cast, data.sites, data.why, data.mats   (empty until loaded; bus 'data' {name})
//   data.eventById / designById: Map
//
// Where a planet comes from: open(folder), open(folder, {live: true}) with a server, or open('sim:', {seed, causes}) for
// one simulated in this browser (viewer/sim). A simulated planet answers data.send(...) and speaks on the bus as 'server'
// exactly as the live server does (src/kindling/server/app.py), so panels need not know which of the two it is; `data.sim`
// tells. send({new: {seed, causes}}) while watching a plain recording asks the page to switch to a simulated planet
// (bus 'open' {url: 'sim:', seed, causes}); bus 'open' {url: null} goes back to the recording the page began with.
// While files arrive: bus 'progress' {got, need, what}: bytes so far, bytes the first picture needs (0 when not known).
import { load, inflate } from './worker.js';
import { Grid } from './grid.js';
import { Dyes } from './dyes.js';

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
    if (k === undefined) return null;
    return (this.parts ||= [])[k] ||= this.raw.subarray(k * C, (k + 1) * C);          // asked for some hundred times a picture
  }
}

export class Data {
  constructor(bus, opts = {}) {
    this.bus = bus;
    this.budget = (opts.memoryMB || defaultBudget()) * MB;
    this.events = []; this.designs = []; this.cast = {}; this.sites = {}; this.why = {}; this.mats = [];
    this.peoples = {}; this.dyes = new Dyes();
    this.eventById = new Map(); this.designById = new Map();
    this.manifest = null;
    this.stats = { loaded: 0, evicted: 0, failed: 0, bytes: 0, lastMs: 0 };
    this.chunks = new Map();       // chunk index -> { frames, bytes, used }
    this.keys = new Map();         // chunk index -> first frame, kept for instant scrubbing
    this.busiest = { goods: 0, road: 0, trade: 0, version: 0 };
    this.keyBytes = 0; this.every = Infinity; this.epoch = 0;
    this.lands = new Map();
    this.jobs = new Map();         // name -> { id, kind, ... }
    this.failed = new Map();       // name -> { until, tries }
    this.want = [];
    this.asked = new Map();
    this.tick = 0;
    this.cur = 0; this.dir = 1; this.rate = 0;
    this.version = 0;              // grows whenever something new can be drawn
    this.workers = []; this.calls = new Map(); this.nextId = 1; this.turn = 0;
    this.sizes = opts.sizes || {};
    this.net = { got: 0, files: new Map() };
    this.times = [];               // the last loads: {path, ms, bytes}
  }

  async open(url, { live = false, frame = 0, seed, causes, kept } = {}) {
    if (url === 'sim:') return this.openSim({ seed, causes, kept });
    this.base = url.endsWith('/') ? url : url + '/';
    const m = await this.json('manifest.json').catch(e => { throw new Error(`No recording could be read at ${url} (${e.message}).`); });
    if (!m || m.version !== 1) throw new Error('This is not a Kindling recording (manifest version 1).');
    this.startWorkers();
    this.apply(m);
    this.live = live || m.live === true;
    frame = Math.min(m.n_frames - 1, Math.max(0, frame || 0));
    const land = this.landIndex(frame), first = this.loadLand(land), told = Promise.race([this.teach(), new Promise(ok => setTimeout(ok, 5000))]);          // a small file, wanted before the first town is painted
    this.firstNeeds = [m.land[land].path, m.chunks[Math.floor(frame / this.perChunk)]];
    // the first picture gets the line to itself: names and stories come right after it
    const later = () => { off?.(); clearTimeout(slow); if (!this.closed && !this.sided) { this.sided = true; this.coarse(); } };
    const off = this.bus?.on('loaded', later), slow = setTimeout(later, off ? 6000 : 0);
    await told; this.focus(frame, 1, 0);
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
    // an old history still being made: the first whole year has come in, and with it the size of the rivers
    if (this.live) for (const i of this.lands.keys()) if (m.land[i] && !m.land[i].steady && i === this.landCount - 1 && m.land.length > this.landCount) this.loadLand(i);
    this.landCount = m.land.length;
    this.replan = true;
  }
  value(name, byte) { return this.lut[name][byte]; }

  /** A file of the recording, read. again: a living planet's files are asked for every second and seldom say anything new: if the words are the same as last time the answer is undefined, and nobody
   *  has had to take them apart, let alone compare them thing by thing (which took some 40 ms in a long history, and more with every year). */
  async json(name, again = false) {
    if (this.live && again) {
      let t; if (this.sim) t = await this.sim.ask('file', { name, text: true }); else { const r = await fetch(new URL(name, new URL(this.base, globalThis.location?.href)), { cache: 'no-cache' }); if (!r.ok) throw new Error(`${name}: ${r.status}`); t = await r.text(); }
      if (t === null) throw new Error(`${name}: none`); const said = this.said ||= new Map(); if (said.get(name) === t) return undefined; const v = JSON.parse(t); said.set(name, t); return v;
    }
    if (this.sim) { const v = await this.sim.ask('file', { name }); if (v === null) throw new Error(`${name}: none`); return v; }
    const r = await fetch(new URL(name, new URL(this.base, globalThis.location?.href)), { cache: 'no-cache' });
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    const v = await r.json();
    this.count(name, this.sizes[name] || 0);
    return v;
  }
  /** Read which peoples there are, and give each its dye. */
  async teach() {
    if (this.manifest.peoples === null) return; let p; try { p = await this.json(this.manifest.peoples || 'peoples.json', true); } catch { return; } if (this.closed || p === undefined) return;
    this.peoples = p; if (this.dyes.learn(p, this.manifest.dyes)) { for (const f of this.keys.values()) this.dyes.dress(f); for (const c of this.chunks.values()) for (const f of c.frames) this.dyes.dress(f); } this.bus?.emit('data', { name: 'peoples' });
  }
  /** The bytes of a file beside the manifest, unpacked. */
  async file(name) {
    const r = await fetch(new URL(name, new URL(this.base, globalThis.location?.href))); if (!r.ok) throw new Error(`${name}: ${r.status}`);
    const b = await inflate(r.body); this.count(name, this.sizes[name] || 0); return b;
  }
  /** Bytes of `name` that have arrived. `sizes` (from tools/build_artifact.py) says how many there will be. */
  count(name, got) {
    this.net.got += got - (this.net.files.get(name) || 0);
    this.net.files.set(name, got);
    if (this.pictured) return;
    let need = 0, have = 0;
    for (const n of ['manifest.json', ...(this.firstNeeds || [])]) {
      const s = n.startsWith('chunk') ? Math.ceil((this.sizes[n] || 0) / 3) : this.sizes[n] || 0;       // only the head of a chunk is read
      need += s; have += Math.min(s || Infinity, this.net.files.get(n) || 0);
    }
    this.bus?.emit('progress', { got: have, need: need > 1 ? need : 0, what: 'planet' });
  }

  /** Moments spread over all of time, in one or two files (`coarse` in the manifest, made by tools/build_artifact.py), then
   *  names and stories, then the moments between those. A recording without such files has the head of each chunk read. */
  async coarse() {
    const list = (this.manifest.coarse || []).filter(c => this.keyBytes + c.frames.length * this.manifest.fields.length * this.C < this.budget / 4);
    this.sowing = list.length > 0;
    const sow = async c => {
      const m = this.manifest, t0 = performance.now();
      try {
        const d = await this.call({ type: 'chunk', path: c.path, F: m.fields.length, C: this.C, nSite: m.site_fields.length, nPerson: m.person_fields.length }, {});
        if (this.closed) return;
        for (const [j, f] of this.framesOf(d, j => c.frames[j]).entries()) { const k = c.frames[j] / this.perChunk; if (!this.keys.has(k)) { this.keys.set(k, f); this.keyBytes += f.raw.length; } }
        this.every = Math.min(this.every, c.every);
        this.note(c.path, t0); this.version++;
        this.bus?.emit('loaded', { coarse: true });
      } catch (e) { console.warn(`could not load ${c.path}: ${e.message}`); }
    };
    if (list[0]) await Promise.all([sow(list[0]), this.side()]); else this.side();
    for (const c of list.slice(1)) await sow(c);
    this.sowing = false; this.replan = true;
  }
  framesOf(d, number) {
    const m = this.manifest, FC = m.fields.length * this.C, B = this.busiest, S = this.S, stride = m.site_fields.length;
    let goods = d.most?.[this.F.flowgoods] || 0, road = d.most?.[this.F.road] || 0, trade = 0;
    if (S.l0 !== undefined) for (let r = 0; r < d.sites.length; r += stride) for (let i = 0; i < 6; i++) if (d.sites[r + S.l0 + i * 2] >= 0) trade = Math.max(trade, d.sites[r + S.t0 + i * 2]);
    // small rises are let pass: every step means painting the roads anew
    if (goods > B.goods + 5 || road > B.road * 1.15 || trade > B.trade * 1.15) { B.goods = Math.max(B.goods, goods); B.road = Math.max(B.road, road); B.trade = Math.max(B.trade, trade); B.version++; }
    return d.at.map((o, j) => this.dyes.dress(new Frame(this, number(j), d.fields.subarray(o, o + FC), new Table(d.sites, m.site_fields.length, d.siteAt[j], d.siteAt[j + 1]),
      new Table(d.people, m.person_fields.length, d.personAt[j], d.personAt[j + 1]))));
  }

  /** The side files. Each lands on its own; a missing one is noted, not fatal. */
  side(names = ['events', 'designs', 'cast', 'sites', 'why'], tries = 0) {
    return Promise.all(names.map(async name => {
      const file = this.manifest[name] === undefined ? name + '.json' : this.manifest[name];
      if (!file) return;
      try {
        const v = await this.json(file, true); if (v === undefined) return;          // nothing new
        this[name] = v;
        if (name === 'events') this.eventById = new Map(v.map(e => [e.id, e]));
        if (name === 'designs') this.designById = new Map(v.map(d => [d.id, d]));
        this.bus?.emit('data', { name });
      } catch (e) {
        console.info(`could not read ${file} (${e.message})`);
        // not there is an answer; a connection that broke off is not
        if (!this.live && !this.closed && tries < 4 && !/: 40\d$|: none$/.test(e.message)) setTimeout(() => this.closed || this.side([name], tries + 1), 2000 * 3 ** tries);
      }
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
    const key = this.keys.get(i / this.perChunk) || null;
    if (!key || !this.rush) this.ask(k);
    return key;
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

  /** Has the part with frame i been asked for in vain, twice or more? It is still tried again, less and less often. */
  gone(i) {
    const k = Math.floor(i / this.perChunk);
    return !this.chunks.has(k) && (this.failed.get('c' + k)?.tries || 0) > 1;
  }

  /** Called every rendered frame with the playhead, which moves `rate` frames a second. Plans what to load and starts it.
   *  rush: so fast that the moments kept in memory have to do, and whole chunks would come too late. */
  focus(t, dir = 1, rate = 0, rush = false) {
    const k = Math.floor(t / this.perChunk);
    const spread = this.keys.size * this.perChunk >= this.frames;
    if (spread && this.every > this.perChunk) this.every = this.perChunk;
    rush = rush && spread;
    if (rush !== this.rush || k !== this.cur || dir !== this.dir || Math.abs(rate - this.rate) > this.rate * .3 + .01) this.replan = true;
    this.cur = k; this.dir = dir; this.rate = rate; this.t = t; this.rush = rush;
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
    if (!this.pictured) add(k, true);           // the head of a chunk is enough for a first picture
    if (!this.rush) add(k);
    // the frame after the last one of this chunk is needed to blend
    for (const c of this.asked.keys()) add(c);
    if (!this.rush) {
      if (this.t % this.perChunk > this.perChunk - 1.5) add(k + 1);
      const ahead = Math.min(4, 1 + Math.ceil(this.rate * 3 / this.perChunk));
      for (let a = 1; a <= ahead; a++) add(k + a * this.dir);
      add(k - this.dir);
    }
    // keyframes: coarse to fine over the whole recording, so any scrub lands near something
    if (!this.sowing && this.keyBytes < this.budget / 4) {
      let step = 1; while (step <= last) step *= 2;
      for (; step >= 1; step /= 2) for (let c = 0; c <= last; c += step) if (!this.keys.has(c)) add(c, true);
    }
    this.want = w;
  }

  pump() {
    const limit = !this.pictured || this.starting?.() ? 1 : this.workers.length > 1 ? 3 : 2;         // starting: set by the page, true while its own parts are still being fetched and built: they come first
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
      const d = await this.call({ type: 'chunk', path, F: this.manifest.fields.length, C: this.C, first: !!first,
        nSite: this.manifest.site_fields.length, nPerson: this.manifest.person_fields.length, fresh: this.live || !!c?.stale }, job);
      if (job.aborted) return;
      this.failed.delete(name);
      const frames = this.framesOf(d, j => k * this.perChunk + j);
      if (!frames.length) throw new Error('empty chunk');
      if (first) { this.keys.set(k, frames[0]); this.keyBytes += frames[0].raw.length; }
      else {
        if (c) this.stats.bytes -= c.bytes;
        const bytes = d.fields.byteLength + d.sites.byteLength + d.people.byteLength;
        this.chunks.set(k, { frames, bytes, used: ++this.tick, time: t0 });
        this.stats.bytes += bytes;
        this.asked.delete(k);
        if (!this.keys.has(k)) this.keep(k, frames[0]);
        this.evict();
      }
      this.stats.loaded++; this.stats.lastMs = performance.now() - t0; this.pictured = true;
      this.note(path + (first ? ' (first frame)' : ''), t0);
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
    if (!f || this.keys.has(k) || this.keyBytes >= this.budget / 4) return;
    const t = f.sites, p = f.people;
    const g = new Frame(this, f.i, f.raw.slice(), new Table(t.rows.slice(), t.stride, 0, t.n), new Table(p.rows.slice(), p.stride, 0, p.n)); g.sites.kin = t.kin?.slice(); this.keys.set(k, g);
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
    const job = { name, kind: 'land' }, t0 = performance.now();
    this.jobs.set(name, job);
    try {
      const d = e.steady ? await this.call({ type: 'land', path: e.path, C: this.C, fresh: this.live }, job) : await this.oldLand(index);
      if (job.aborted) return;
      this.lands.set(index, this.dress(d, index, e.path));
      this.version++;
      this.note(e.path, t0);
      this.bus?.emit('land', { index, frame: e.frame });
    } catch (err) {
      if (job.aborted) return;
      this.failed.set(name, { until: performance.now() + 5000 });
      console.warn(`could not load ${e.path}: ${err.message}`);
    }
    this.jobs.delete(name);
  }
  dress(d, index, path) {
    const { C } = this, { height, to, fine } = d, z = Float32Array.from(height);
    if (fine) for (let c = 0; c < C; c++) z[c] += fine[c] / 256;
    let down = null;
    if (to) {
      const { nbr } = this.grid ||= new Grid(this.n);
      down = new Int32Array(C);
      for (let c = 0; c < C; c++) down[c] = to[c] < 4 ? nbr[c * 4 + to[c]] : -1;
    }
    return { height, z, plate: d.plate, river: d.river, down, index, key: path + '#' + this.nextId++ };
  }

  /** Recordings from before `steady` hold the rivers of one year each, half or twice as large as the next year's, and a new
   *  terrain every few years for that reason alone. A river must not change while nobody changes the land, so all terrains
   *  between two great changes of the ground (75 m somewhere: more than a volcano piles up, so gods) get the same rivers: the mean of them all, or, in a history still being made, those of its first whole
   *  year (the second terrain), since a mean would go on shifting. That takes all terrains, whichever is asked for. */
  async oldLand(index) {
    const L = this.manifest.land, own = this.oldRaw(index), all = await Promise.all(L.map((e, i) => e.steady ? null : i === index ? own : this.oldRaw(i).catch(() => null)));
    const d = all[index], group = [];
    let a = index, b = index;
    const like = (i, k) => all[i] && all[k] && all[i].height.every((h, c) => Math.abs(h - all[k].height[c]) <= 75);
    while (a > 0 && like(a - 1, a)) a--;
    while (b < L.length - 1 && like(b + 1, b)) b++;
    for (let i = a; i <= b; i++) group.push(i);
    if (this.live) return { ...d, river: all[Math.min(a + 1, b)].river };
    const flow = new Float64Array(this.C);
    let time = 0;
    for (const i of group) {
      const w = (L[i + 1]?.frame ?? this.frames) - L[i].frame, r = all[i].river;
      time += w;
      for (let c = 0; c < flow.length; c++) if (r[c]) flow[c] += w * FLOW[r[c]];
    }
    return { ...d, river: Uint8Array.from(flow, q => (q /= time) < FLOW[1] ? 0 : Math.min(255, Math.round(1 + 254 * Math.log(q / FLOW[1]) / Math.log(FLOW[255] / FLOW[1])))) };
  }
  oldRaw(i) {
    const { path } = this.manifest.land[i], raws = this.raws ||= new Map();
    if (!raws.has(path)) raws.set(path, (async () => {
      while (this.fetching >= 6) await new Promise(ok => (this.queue ||= []).push(ok));
      this.fetching = (this.fetching || 0) + 1;
      try { return await this.call({ type: 'land', path, C: this.C, fresh: this.live }, {}); }
      catch (e) { raws.delete(path); throw e; }
      finally { this.fetching--; this.queue?.shift()?.(); }
    })());
    return raws.get(path);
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
          if (m.got !== undefined) { if (c) this.count(c.path, m.got); return; }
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
  async call(msg, job) {
    const path = msg.path;
    msg.id = job.id = this.nextId++;
    if (this.sim) {
      msg.bytes = await this.sim.ask('file', { name: path });
      if (!msg.bytes) throw new Error('the simulation no longer has it');
      if (job.aborted) return null;
    } else msg.url = this.url(path);
    if (!this.workers.length) return load(msg, undefined, got => this.count(path, got));
    const w = job.w = this.workers[this.turn++ % this.workers.length];
    return new Promise((yes, no) => { this.calls.set(msg.id, { yes, no, w, msg, path }); w.postMessage(msg); });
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
  /** Send a message to the live server or the simulation in this browser. Returns false when watching a file. */
  send(msg) {
    if (this.sim) { this.simDo(msg); return true; }
    if (!this.connected && msg.new && !this.live) {
      setTimeout(() => { this.bus.emit('server', { new: msg.new, run: 'sim', re: msg.re }); this.bus.emit('open', { url: 'sim:', ...msg.new }); });
      return true;
    }
    if (!this.connected) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }
  /** A frame was appended. The manifest and side files are refetched at most once a second. A frame number
   *  lower than what we have means history was rewritten (a god act in the past), so later frames are dropped. */
  grow(frame, fresh = false) {
    if (frame + 1 < this.frames || fresh) { this.rewind(frame); this.frames = frame + 1; this.bus.emit('grow', { n: this.frames }); }
    this.pendingFrame = frame;
    if (this.refreshing) return;
    const asked = frame; this.refreshing = setTimeout(async () => {
      try {
        const m = await this.json('manifest.json');
        if (this.closed) return;
        const k = Math.floor(this.pendingFrame / this.perChunk), c = this.chunks.get(k);
        this.apply(m);
        if (c && c.frames.length < Math.min(this.perChunk, m.n_frames - k * this.perChunk)) c.stale = true;
        this.replan = true;
        this.bus.emit('grow', { n: m.n_frames });
        await this.teach(); await this.side(this.sim ? ['events', 'designs', 'cast', 'sites'] : ['events', 'designs', 'cast', 'sites', 'why']);
      } catch (e) { console.info('live refresh failed', e.message); }
      this.refreshing = null;
      // a frame that came while this was under way: without another look the page would stay one behind for as long as the planet stands still
      if (!this.closed && this.pendingFrame >= this.frames && (this.pendingFrame !== asked || (this.late = (this.late || 0) + 1) < 5)) this.grow(this.pendingFrame); else this.late = 0;
    }, this.sim ? 1600 : 1000);
  }
  rewind(frame) {
    for (const j of [...this.jobs.values()]) this.abort(j);       // whatever is on its way belongs to the old history
    const k0 = Math.floor(frame / this.perChunk);
    for (const [k, c] of this.chunks) if (k >= k0) { this.stats.bytes -= c.bytes; this.chunks.delete(k); }
    for (const k of [...this.keys.keys()]) if (k * this.perChunk >= frame) { this.keys.delete(k); this.keyBytes -= this.manifest.fields.length * this.C; }
    for (const i of [...this.lands.keys()]) if (this.manifest.land[i]?.frame >= frame) this.lands.delete(i);
    this.raws?.clear();                                             // the same names will hold other ground
    this.failed.clear();
    this.replan = true;
    this.version++; this.epoch++;
  }

  // ---- a planet simulated in this browser ---------------------------------------------------------------------

  /** Hand the simulation on, history and all, to the Data that comes after this one: the graphics chip may drop the page, but nobody's planet dies of it. */
  keepSim() { const k = this.sim && this.manifest && { sim: this.sim, state: this.simState }; if (!k) return null; this.sim = null; k.sim.news = () => {}; return k; }
  async openSim({ seed = 1, causes = {}, kept }) {
    const { Sim } = kept ? {} : await import('../sim/client.js');
    this.base = 'sim:'; this.live = this.inBrowser = true; this.canWhy = this.canDetail = false;
    this.budget = Math.min(this.budget, 128 * MB);            // the simulation keeps its own history beside ours
    const S = this.simState = kept?.state || { run: 'sim', frame: 0, step: 0, paused: true, speed: 1, pace: 0, busy: 'Starting the simulation', error: null };
    this.seen = [];
    this.sim = kept?.sim || new Sim(() => {}); this.sim.news = m => this.simNews(m);
    this.bus?.emit('progress', { got: 0, need: 0, what: 'simulation' });
    const m = kept ? await this.json('manifest.json') : await this.sim.ask('create', { seed, causes: causes || {} });
    S.busy = null;
    this.startWorkers();
    this.apply(m);
    this.connected = true;
    const first = this.loadLand(this.landIndex(this.frames - 1)); await this.teach();
    this.side(['events', 'designs', 'cast', 'sites']);
    this.focus(this.frames - 1, 1, 0);
    await first;
    // a hidden tab must not go on burning the battery
    this.onHide = () => {
      if (document.hidden && !S.paused) { this.napping = true; this.sim.ask('pause').catch(() => {}); }
      else if (!document.hidden && this.napping) { this.napping = false; this.simRun().catch(() => {}); }
    };
    globalThis.document?.addEventListener('visibilitychange', this.onHide);
    setTimeout(() => { this.bus?.emit('live', { connected: true }); this.simTell(); });
    return m;
  }
  simTell() { this.bus?.emit('server', { status: { ...this.simState } }); }
  simNews(m) {
    const S = this.simState;
    if (this.closed) return;
    if (m.event === 'loading') this.bus?.emit('progress', { got: m.share, need: 1, what: 'simulation' });
    else if (m.event === 'frame') {
      const now = performance.now(), seen = this.seen;
      S.frame = m.frame; S.step = m.step; S.ms = m.ms;
      seen.push(now); if (seen.length > 8) seen.shift();
      S.pace = seen.length > 1 ? +((seen.length - 1) * 1000 / Math.max(1, now - seen[0])).toFixed(2) : 0;
      this.grow(m.frame);
      this.bus?.emit('server', { frame: m.frame });
      if (now - (this.told || 0) > 1000) { this.told = now; this.simTell(); }
    } else if (m.event === 'rewound') {
      S.frame = m.frame; this.seen.length = 0;
      if (this.manifest) this.grow(m.frame, true);
    } else if (m.event === 'replay') { S.busy = m.share < 1 ? `Going back, ${Math.round(m.share * 100)} %` : null; this.simTell(); }
    else if (m.event === 'state') {
      if (m.running || !this.napping) S.paused = !m.running;
      this.seen.length = 0; S.pace = 0;
      if (m.reason === 'memory') this.bus?.emit('server', { notice: 'The history has filled the memory set aside for it. Go back to an earlier time or start a new planet.' });
      this.simTell();
    } else if (m.event === 'error') {
      S.error = `The simulation stopped: ${m.message}`; S.busy = null;
      console.error(S.error);
      this.bus?.emit('server', { error: S.error }); this.simTell();
    }
  }
  simRun(until) { const x = this.simState.speed; return this.sim.ask('run', { speed: x === null ? 'max' : x * this.stepsPerFrame, until }); }
  /** What the live server does with the same message; answers go out on the bus as 'server'. */
  async simDo(msg) {
    const S = this.simState, say = m => this.bus?.emit('server', msg.re === undefined ? m : { ...m, re: msg.re });
    const what = ['god', 'speed', 'pause', 'new', 'why', 'detail', 'drafts', 'open'].find(k => k in msg);
    try {
      if (what === 'pause') { this.napping = false; await (msg.pause ? this.sim.ask('pause') : this.simRun()); }
      else if (what === 'speed') { S.speed = msg.speed === null ? null : Math.min(50, Math.max(.05, +msg.speed || 1)); if (!S.paused) await this.simRun(); else this.simTell(); }
      else if (what === 'god') {
        const past = msg.at_step !== null && msg.at_step !== undefined && msg.at_step < S.step;
        const frame = past ? Math.max(0, Math.floor((msg.at_step - this.step0) / this.stepsPerFrame)) : undefined, was = S.paused;
        if (past) { S.busy = 'Rewriting history'; this.simTell(); }
        const done = await this.sim.ask('god', { action: msg.god, frame });
        S.busy = null; S.frame = done.frame; S.step = done.step;
        say({ god: done.action, at_step: done.step });
        if (was) await this.sim.ask('run', { speed: 'max', until: done.frame + 1 });      // one season, so that the deed shows
        else this.simTell();
      } else if (what === 'new') {
        const run = !S.paused;
        S.busy = 'Growing a planet'; S.error = null; this.simTell();
        const seed = msg.new.seed ?? Math.floor(Math.random() * 1e6), m = await this.sim.ask('create', { seed, causes: msg.new.causes || {} });
        S.busy = null; S.frame = 0; S.step = m.step0;
        say({ new: { seed, causes: m.causes }, run: 'sim' });
        this.simTell();
        if (run) await this.simRun();
      } else if (what === 'drafts') {
        const { key = 0, n = 12 } = msg.drafts || {}, out = [];
        for (let i = 0; i < Math.min(24, n); i++) {
          const seed = (Math.imul(key + 1, 7919) + i * 104729 & 0x7fffffff) % 1000000, causes = await this.sim.ask('causes', { seed });
          out.push({ seed, causes, text: inWords(causes), height: null });
        }
        say({ drafts: out });
      } else throw new Error(what === 'why' ? 'Rerunning history to find causes needs the full simulation, not the small one in this page.'
        : what === 'detail' ? 'The simulation in this page does not list everyone living in a place.' : 'The simulation in this page cannot do that.');
    } catch (e) {
      S.busy = null; this.simTell();
      say({ error: e.message, about: what });
    }
  }

  note(path, t0) {
    this.times.push({ path, ms: performance.now() - t0, bytes: this.net.files.get(path.split(' ')[0]) || 0 });
    if (this.times.length > 60) this.times.shift();
  }

  dispose() {
    this.closed = true;
    clearTimeout(this.refreshing);
    this.sim?.close();
    globalThis.document?.removeEventListener('visibilitychange', this.onHide);
    this.chunks.clear(); this.keys.clear(); this.lands.clear();
    this.ws?.close();
    for (const w of this.workers) w.terminate();
  }
}

const FLOW = Float64Array.from({ length: 256 }, (_, b) => b ? .1 * 1e5 ** ((b - 1) / 254) : 0);       // m3/s of a river byte
function lut({ lo, hi, log }) {
  const t = new Float32Array(256);
  for (let b = 0; b < 256; b++) t[b] = log ? (b ? lo * Math.pow(hi / lo, b / 255) : 0) : lo + (hi - lo) * b / 255;
  return t;
}
/** A planet's causes as a sentence, from the numbers alone. */
function inWords(c) {
  const say = [];
  say.push(c.sun < .9 ? 'a dim sun' : c.sun > 1.12 ? 'a fierce sun' : 'a mild sun');
  say.push(c.tilt > 38 ? 'violent seasons' : c.tilt < 10 ? 'hardly any seasons' : 'steady seasons');
  if (c.year_scale > 4) say.push(`years ${Math.round(c.year_scale)} times as long as ours`);
  say.push(c.water > .7 ? 'mostly sea' : c.water < .4 ? 'little water' : 'land and sea in balance');
  if (c.tectonics > .65) say.push('restless ground'); else if (c.tectonics < .3) say.push('quiet ground');
  say.push(c.metal > .6 ? 'rich in metal' : c.metal < .3 ? 'poor in metal' : 'some metal');
  const s = say.join(', ');
  return s[0].toUpperCase() + s.slice(1) + '.';
}
function defaultBudget() {
  // a phone tab is closed without a word when it takes too much, whatever deviceMemory says
  if (globalThis.matchMedia?.('(pointer: coarse)').matches) return 160;
  const gb = globalThis.navigator?.deviceMemory || 8;
  return gb >= 8 ? 768 : gb >= 4 ? 384 : 192;
}
