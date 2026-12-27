// Port of src/kindling/god to JavaScript, acting on the memory of the compiled simulation.
//
//   applyAction(m, action) -> the completed action, or throws BadAction with a sentence for the person who asked
//
// The Python original runs on the host in numpy (heaps, loops over settlements, its own dice), so it cannot be compiled.
// This is the same arithmetic in the same order with the same dice (random.js is numpy's generator). What the original
// asks of other packages is asked of their compiled code: `kill`, `reroute`, fault strength, where minerals form, and
// the workshop. tests/test_web.py runs every action both ways and compares the worlds.
import { Philox, crc32 } from './random.js';

export class BadAction extends Error {}
const bad = s => { throw new BadAction(s); };
const clip = (x, a, b) => Math.min(Math.max(x, a), b);

// ---- cleaning what arrives ------------------------------------------------------------------------------------------------

function number(name, v, whole) {
  if (typeof v !== 'number') bad(`'${name}' must be a number`);
  if (!Number.isFinite(v) || Math.abs(v) > 1e15) bad(`'${name}' must be an ordinary finite number`);
  if (whole && v !== Math.trunc(v)) bad(`'${name}' must be a whole number`);
  return v + 0;
}
function cellNumber(name, v, C, low = 0) {
  const c = number(name, v, true);
  if (!(c >= low && c < C)) bad(`'${name}' is ${c}, but this planet's cells run from 0 to ${C - 1}`);
  return c;
}
function blocks(d, L) {
  if (!d || typeof d !== 'object' || Array.isArray(d)) bad("'design' must be an object with part, orient and mat");
  const out = {};
  for (const [k, top] of [['part', L.names.parts.length], ['orient', L.names.orients.length], ['mat', L.n_mats]]) {
    if (!Array.isArray(d[k])) bad(`'design.${k}' must be a list of 120 whole numbers`);
    const flat = d[k].flat(3);
    if (flat.length !== 120) bad(`'design.${k}' must hold exactly 120 blocks`);
    out[k] = flat.map(x => { const i = number(`design.${k}`, x, true); if (!(i >= 0 && i < top)) bad(`'design.${k}' holds ${i}; it must be 0 to ${top - 1}`); return i; });
  }
  if (!out.part.some(Boolean)) bad('the design has no blocks in it');
  out.orient = out.orient.map((o, i) => out.part[i] ? o : 0);
  out.mat = out.mat.map((o, i) => out.part[i] ? o : 0);
  return out;
}

/** Untrusted object -> complete action. Numbers outside their range are brought inside it. */
export function clean(action, L) {
  if (!action || typeof action !== 'object' || Array.isArray(action)) bad('an action must be an object such as {"type": "raise", "cell": 12}');
  const spec = L.acts.find(a => a.type === action.type), kind = action.type, C = 6 * L.cfg.n_face ** 2;
  if (!spec) bad(`unknown action '${String(kind).slice(0, 40)}'`);
  const out = { type: kind }, uid = action.uid ?? -1, none = v => v === undefined || v === null;
  if (!L.no_place.includes(kind)) {
    if (L.cell_optional.includes(kind) && uid !== -1) out.cell = none(action.cell) ? -1 : cellNumber('cell', action.cell, C, -1);
    else if (none(action.cell)) bad(`'${kind}' needs a cell`);
    else out.cell = cellNumber('cell', action.cell, C);
  }
  if (kind === 'ore' && none(action.mineral) && !none(action.slot)) action = { ...action, mineral: number('slot', action.slot, true) - 4 };
  for (const p of spec.params) {
    const v = action[p.name];
    if (none(v)) {
      if (!none(p.default)) out[p.name] = p.default;
      else if (kind !== 'climate') bad(`'${kind}' needs '${p.name}'`);
    } else if (p.name === 'design') out.design = blocks(v, L);
    else if (p.choices) { if (!p.choices.includes(v)) bad(`'${p.name}' must be one of ${p.choices.join(', ')}`); out[p.name] = v; }
    else if (p.name === 'to_cell') out.to_cell = cellNumber('to_cell', v, C, p.low);
    else if (p.name === 'mineral') { const n = number('mineral', v, true); if (!(n >= p.low && n <= p.high)) bad(`'mineral' must be ${p.low} to ${p.high}`); out.mineral = n; }
    else {
      const n = number(p.name, v, p.whole);
      if (p.name === 'uid' && n < p.low) bad("'uid' is not a person");
      out[p.name] = clip(n, p.low, p.high);
    }
  }
  if (kind === 'climate') {
    if (spec.params.every(p => none(action[p.name]))) bad('\'climate\' needs something to change: ' + spec.params.map(p => p.name).join(', '));
    if (!none(out.water) && out.sea_m) bad("give either 'water' or 'sea_m', not both");
  }
  return out;
}

/** The action as Python prints it, which is what seeds the dice. */
function python(a, spec) {
  const one = (k, v) => {
    if (typeof v === 'string') return `'${v}'`;
    if (k === 'cell' || spec.params.find(p => p.name === k)?.whole) return String(v);
    if (Number.isInteger(v)) return `${Object.is(v, -0) ? '-0' : v}.0`;
    const s = String(v);
    if (Math.abs(v) >= 1e-4) return s;
    const [m, e] = v.toExponential().split('e');
    return `${m}e-${String(-Number(e)).padStart(2, '0')}`;
  };
  return '[' + Object.entries(a).filter(([k]) => k !== 'design').sort(([x], [y]) => x < y ? -1 : 1).map(([k, v]) => `('${k}', ${one(k, v)})`).join(', ') + ']';
}

// ---- the world opened up ----------------------------------------------------------------------------------------------------

const SITE_REACH = 12, CARRY_T = .06, LOW = -11000, HIGH = 12000, ESCAPE_KM = 60;

class Hand {
  constructor(m, action, spec) {
    this.m = m; this.L = m.layout; this.act = action; this.told = [];
    this.C = 6 * m.cfg.n_face ** 2; this.S = m.cfg.max_sites; this.Q = m.cfg.max_people;
    this.area = m.f('grid.area'); this.nbr = m.f('grid.nbr'); this.xyz = m.f('grid.xyz'); this.dist = m.f('grid.dist');
    let a = 0;
    for (let c = 0; c < this.C; c++) a += this.area[c];
    this.total = a; this.size = Math.sqrt(a / this.C);
    let alive = 0;
    for (const x of this.f('ppl.alive')) alive += x;
    this.dice = new Philox([...this.f('key'), m.step, crc32(python(action, spec)), alive, this.f('ev.n')[0]]);
  }
  f(name) { return this.m.f('w.' + name); }
  /** field[c] = fn(old, c) for every element */
  set(name, fn) { const v = this.f(name); for (let c = 0; c < v.length; c++) v[c] = fn(v[c], c); }
  cells(fn) { const v = new Float64Array(this.C); for (let c = 0; c < this.C; c++) v[c] = fn(c); return v; }
  tell(kind, cell, mag, a = -1, b = -1) { this.told.push([this.L.ev[kind], cell, a, b, clip(mag, 0, 1)]); }
  finish() {
    const E = this.L.ev, N = this.L.events_per_step, ev = k => this.f('ev.' + k);
    const rank = t => [t[0] !== E.god_act, t[0] === E.site_founded || t[0] === E.site_abandoned, -t[4]].map(Number);
    this.told.sort((x, y) => { const a = rank(x), b = rank(y); return a[0] - b[0] || a[1] - b[1] || a[2] - b[2]; });
    this.told.slice(0, N).forEach((t, i) => ['kind', 'cell', 'a', 'b', 'mag'].forEach((k, j) => { ev(k)[i] = t[j]; }));
    ev('n')[0] = Math.min(this.told.length, N);
  }

  // places
  km(cell) {
    const X = this.xyz, a = X[cell * 3], b = X[cell * 3 + 1], c = X[cell * 3 + 2], R = 2 * this.L.radius_km;
    return this.cells(i => R * Math.asin(clip(Math.sqrt((X[i * 3] - a) ** 2 + (X[i * 3 + 1] - b) ** 2 + (X[i * 3 + 2] - c) ** 2) / 2, 0, 1)));
  }
  bump(cell, radius) { const k = this.km(cell), r = Math.max(radius, 1e-3); return k.map(x => clip(1 - (x / r) ** 2, 0, 1) ** 2); }
  land() { return Uint8Array.from(this.f('land.height'), h => h > 0 ? 1 : 0); }
  dry() { const l = this.f('water.lake'); return this.land().map((x, c) => x && l[c] < .5 ? 1 : 0); }
  sites() { const a = this.f('sites.alive'), c = this.f('sites.cell'), out = []; for (let r = 0; r < this.S; r++) if (a[r] && c[r] >= 0) out.push(r); return out; }
  atSites(x) { const out = new Float64Array(this.S), c = this.f('sites.cell'); for (const r of this.sites()) out[r] = x[c[r]]; return out; }
  nearestSite(cell, within = Infinity, but = []) {
    const km = this.km(cell), c = this.f('sites.cell');
    let best = -1, d = Infinity;
    for (const r of this.sites()) if (!but.includes(r) && km[c[r]] < d) { d = km[c[r]]; best = r; }
    return d <= within ? best : -1;
  }
  care(x) {
    const c = this.f('sites.cell'), pop = this.f('sites.pop');
    let best = -1, top = 0;
    for (const r of this.sites()) { const v = x[c[r]] * pop[r]; if (v > top) { top = v; best = c[r]; } }
    if (best >= 0) return best;
    best = 0;
    for (let i = 1; i < x.length; i++) if (x[i] > x[best]) best = i;
    return best;
  }

  // people
  person(uid) {
    const u = this.f('ppl.uid'), a = this.f('ppl.alive');
    for (let r = 0; r < this.Q; r++) if (a[r] && u[r] === uid) return r;
    return bad(`nobody alive has the number ${uid}`);
  }
  members(v) {
    const s = this.f('ppl.site'), a = this.f('ppl.alive'), out = new Float64Array(this.Q);
    for (let r = 0; r < this.Q; r++) if (a[r] && s[r] >= 0 && s[r] < this.S) out[r] = v[s[r]];
    return out;
  }
  kill(who) {
    const a = this.f('ppl.alive'), arg = this.m.f('kill.in.who');
    let n = 0;
    for (let r = 0; r < this.Q; r++) n += arg[r] = who[r] && a[r] ? 1 : 0;
    if (n) this.m.x.kill();
    return n;
  }
  chance(p) { const u = this.dice.many(p.length); return Uint8Array.from(p, (x, r) => u[r] < x ? 1 : 0); }
  harm(loss, death) {
    const S = this.S, at = loss.map(x => clip(x, 0, 1));
    if (!at.some(x => x > 0) && !death.some(x => x > 0)) return 0;
    this.set('sites.house', (x, s) => x * Math.fround(1 - at[s]));
    const M = this.L.n_mats, count = this.f('sites.count'), mach = this.f('sites.machine'), wear = this.f('sites.wear'), K = count.length / S;
    this.set('sites.stock', (x, i) => x * Math.fround(1 - .8 * at[Math.floor(i / M)]));
    const u = this.dice.many(S * K);
    for (let i = 0; i < u.length; i++) {
      const a = at[Math.floor(i / K)], lose = a > .02 ? Math.floor(count[i] * a + u[i]) : 0;
      count[i] = Math.max(count[i] - lose, 0);
      if (count[i] <= 0 && lose > 0) { mach[i] = -1; wear[i] = 0; }
    }
    const died = this.kill(this.chance(this.members(death.map(x => clip(x, 0, 1)))));
    const hurt = this.members(at.map((x, s) => Math.max(x, death[s]))), a = this.f('ppl.alive');
    this.set('ppl.health', (x, r) => a[r] ? x * (1 - .6 * hurt[r]) : x);
    return died;
  }
  countPeople() {
    const site = this.f('ppl.site'), a = this.f('ppl.alive'), pop = this.f('sites.pop'), head = this.f('sites.head');
    pop.fill(0);
    for (let r = 0; r < this.Q; r++) if (a[r] && site[r] >= 0 && site[r] < this.S) pop[site[r]]++;
    for (let s = 0; s < this.S; s++) if (head[s] >= 0 && (!a[head[s]] || site[head[s]] !== s)) head[s] = -1;
  }
  /** Bring these people to the settlement at `cell`, or have them found one there, with what they can carry. Returns its row, or -1.
   *  Keeps `sites.pop` right; call countPeople() when everyone has arrived. but: settlements that take nobody in. */
  settle(rows, cell, within = SITE_REACH, but = []) {
    const home = this.f('ppl.site'), S = this.S, M = this.L.n_mats, stock = this.f('sites.stock'), pop = this.f('sites.pop');
    let to = this.nearestSite(cell, Math.max(within, .8 * this.size), [...new Set([...rows.map(r => home[r]), ...but])]);
    const fresh = to < 0;
    if (fresh) { to = this.f('sites.alive').indexOf(0); if (to < 0) return -1; }
    const bag = new Float64Array(M), from = new Map();
    for (const r of rows) from.set(home[r], (from.get(home[r]) || 0) + 1);
    const order = [3, 2, ...Array.from({ length: M }, (_, i) => i).filter(i => i !== 2 && i !== 3)];
    for (const [s, n] of [...from].sort((a, b) => a[0] - b[0])) {
      if (!(s >= 0 && s < S) || s === to) continue;
      const share = Math.min(1, n / Math.max(pop[s], 1)), fair = Array.from({ length: M }, (_, k) => stock[s * M + k] * share);
      let left = CARRY_T * n;
      pop[s] -= n;
      for (const k of order) { const x = Math.min(fair[k], left); bag[k] += x; stock[s * M + k] -= Math.fround(x); left -= x; }
    }
    if (fresh) this.found(to, cell, rows.length, bag);
    else { pop[to] += rows.length; for (let k = 0; k < M; k++) stock[to * M + k] += Math.fround(bag[k]); }
    for (let i = 0; i < stock.length; i++) if (!(stock[i] > 0)) stock[i] = 0;
    for (const r of rows) home[r] = to;
    return to;
  }
  row(name, r, v) { const f = this.f(name), w = f.length / f.shape[0]; if (typeof v === 'number') f.fill(v, r * w, (r + 1) * w); else f.set(v, r * w); }
  found(r, cell, n, bag) {
    const uid = this.f('next_site_uid');
    for (const [k, v] of Object.entries({ alive: 1, cell, uid: uid[0], founded: this.m.step, pop: n, head: -1, stock: bag, house: .4 * n, warm: .75, fed: .9, machine: -1, link: -1, path: -1,
      labour: 0, wear: 0, count: 0, output: 0, want: 0, value: 0, cost: 0, traded: 0 })) this.row('sites.' + k, r, v);
    this.f('life.plague')[r] = 0;
    uid[0]++;
    if (this.Q > this.S + 1) {
      const note = [...this.L.graves.fresh];
      note[this.L.graves.left] = this.m.step;
      this.row('ppl.skill', this.Q - this.S + r, note);
    }
    this.tell('site_founded', cell, n / 60, this.f('sites.uid')[r]);
  }
  /** pop: how many lived there before it ended. */
  endSite(r, pop) {
    this.tell('site_abandoned', this.f('sites.cell')[r], pop / (pop + 60), this.f('sites.uid')[r]);
    this.f('sites.alive')[r] = 0;
    this.row('sites.machine', r, -1); this.row('sites.count', r, 0); this.row('sites.stock', r, 0);
  }
  /** Mineral that forms in this kind of place here. */
  habit(name) { return this.m.f('lore.habits').indexOf(this.L.habits.indexOf(name)); }
}

// ---- ground and sea -------------------------------------------------------------------------------------------------------------

function seaRise(h, area, volume, total) {
  if (volume <= 0) return 0;
  let lo = Infinity, hi = -Infinity;
  for (const x of h) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
  hi += volume / total + 1;
  for (let k = 0; k < 50; k++) {
    const z = (lo + hi) / 2;
    let v = 0;
    for (let c = 0; c < h.length; c++) v += area[c] * Math.max(z - h[c], 0);
    if (v < volume) lo = z; else hi = z;
  }
  return (lo + hi) / 2;
}

function reshape(H, height, { keepVolume = true, drown = .1 } = {}) {
  const h = H.f('land.height'), h0 = Float64Array.from(h), C = H.C;
  let rise = 0;
  if (keepVolume) {
    let v = 0;
    for (let c = 0; c < C; c++) v += H.area[c] * Math.max(-h0[c], 0);
    rise = seaRise(height, H.area, v, H.total);
    if (Math.abs(rise) < .01) rise = 0;
  }
  let moved = false, lost = false;
  const lapse = .0065 * clip(H.f('causes.gravity')[0] / 9.8, .3, 2.2), temp = H.f('sky.temp');
  const reset = [['land.soil', .12, 0], ['water.moist', .6, 1], ['water.flow', 0, 0], ['water.speed', 0, 0], ['water.lake', 0, 0], ['sky.snow', 0, 0],
    ['life.forest', 0, 0], ['life.farm', 0, 0], ['life.crop', 0, 0], ['life.game', .1, .3], ['road', 0, 0]].map(([k, a, b]) => [H.f(k), a, b]);
  for (let c = 0; c < C; c++) {
    h[c] = clip(height[c] - rise, LOW, HIGH);
    if (h[c] === 0) h[c] = -.01;                                 // no cell exactly at sea level: systems differ on what that is
    temp[c] = clip(temp[c] - lapse * (Math.max(h[c], 0) - Math.max(h0[c], 0)), -110, 95);
    const was = h0[c] > 0, now = h[c] > 0;
    if (was !== now) { for (const [v, a, b] of reset) v[c] = now ? a : b; moved = true; lost ||= was; }
    moved ||= Math.abs(h[c] - h0[c]) > .5;
  }
  if (moved) H.m.x.reroute();
  if (lost) flee(H, drown);
  return rise;
}

function flee(H, drown) {
  const h = H.f('land.height'), cellOf = H.f('sites.cell'), all = H.sites(), under = all.filter(r => h[cellOf[r]] <= 0), N = H.nbr;
  if (!under.length) return;
  const lived = H.f('sites.pop').slice(), doomed = new Float64Array(H.S), alive = H.f('ppl.alive'), site = H.f('ppl.site');
  for (const r of under) doomed[r] = drown;
  H.kill(H.chance(H.members(doomed)));
  const at = new Map(under.map(r => [r, []]));
  for (let q = 0; q < H.Q; q++) if (alive[q]) at.get(site[q])?.push(q);
  const free = H.dry();
  for (const s of all) free[cellOf[s]] = 0;
  // the nearest dry ground, seen from a drowned place, is always on the edge of some dry ground
  let shore = [];
  for (let c = 0; c < H.C; c++) if (free[c] && !(free[N[c * 4]] && free[N[c * 4 + 1]] && free[N[c * 4 + 2]] && free[N[c * 4 + 3]])) shore.push(c);
  const lost = [];
  for (const r of under) {
    const who = at.get(r), cell = cellOf[r];
    if (who.length) {
      let to = H.nearestSite(cell, ESCAPE_KM, under);
      if (to >= 0) to = H.settle(who, cellOf[to]);
      else {
        const edge = shore.filter(c => free[c]);
        if (edge.length) {
          const km = H.km(cell);
          let best = edge[0];
          for (const c of edge) if (km[c] < km[best]) best = c;
          to = H.settle(who, best, 0, under);
          free[best] = 0;
          shore = edge.concat(Array.from(N.subarray(best * 4, best * 4 + 4)).filter(c => free[c]));
        }
      }
      if (to < 0) lost.push(...who);                             // nowhere to go
    }
    H.endSite(r, lived[r]);
  }
  if (lost.length) { const gone = new Uint8Array(H.Q); for (const q of lost) gone[q] = 1; H.kill(gone); }
  H.countPeople();
}

function newEarth(H, add) {
  const land = H.land(), keep = add.map(x => Math.exp(-Math.abs(x) / 60));
  for (const f of ['life.forest', 'life.crop', 'life.farm', 'life.game']) H.set(f, (x, c) => x * (land[c] ? keep[c] : 1));
  H.set('road', (x, c) => x * keep[c]);
  H.set('land.soil', (x, c) => land[c] ? clip(x * (.35 + .65 * keep[c]), 0, 1) : 0);
}

/** Let x [C] improve along the grid from the cells `start` until nothing changes. go(from, value, km) -> value on arrival;
 *  enter(cell, value) -> may it. Smaller is better. */
function spread(H, x, start, go, enter) {
  const N = H.nbr, D = H.dist;
  let edge = start;
  while (edge.length) {
    const to = [], val = [];
    for (const a of edge) for (let q = a * 4; q < a * 4 + 4; q++) {
      const b = N[q], v = go(a, x[a], D[q]);
      if (enter(b, v) && v < x[b] - 1e-6) { to.push(b); val.push(v); }
    }
    for (let i = 0; i < to.length; i++) if (val[i] < x[to[i]]) x[to[i]] = val[i];
    edge = [...new Set(to)].sort((a, b) => a - b);
  }
  return x;
}

function seaPath(H, cell) {
  const land = H.land(), d = new Float64Array(H.C).fill(Infinity);
  d[cell] = 0;
  spread(H, d, [cell], (a, x, km) => x + km, b => !land[b]);
  const straight = H.km(cell);
  return d.map((x, c) => x < 1.45 * straight[c] + 2 * H.size ? straight[c] : x / 1.2);
}

function runUp(H, wave) {
  const h = H.f('land.height'), land = H.land(), N = H.nbr, x = H.cells(c => land[c] ? 0 : -2 * wave[c]), coast = [];
  for (let c = 0; c < H.C; c++) if (x[c] < 0 && (land[N[c * 4]] || land[N[c * 4 + 1]] || land[N[c * 4 + 2]] || land[N[c * 4 + 3]])) coast.push(c);
  spread(H, x, coast, (a, v, km) => v + (land[a] ? 1 : .5) * km, (b, v) => land[b] && -v > h[b]);
  return x.map((v, c) => land[c] && v < 0 ? clip(-v - h[c], 0, 60) : 0);
}

function inundate(H, depth, { sudden, salt = false }) {
  const land = H.land();
  depth = depth.map((x, c) => land[c] ? clip(x, 0, 40) : 0);
  const wet = depth.map(x => 1 - Math.exp(-x / .5));
  H.set('water.lake', (x, c) => Math.max(x, depth[c]));
  H.set('water.moist', (x, c) => Math.max(x, Math.min(2 * wet[c], 1) * land[c]));
  H.set('life.crop', (x, c) => x * (1 - Math.min(2 * wet[c], 1)));
  H.set('sky.snow', (x, c) => x * (1 - wet[c]));
  H.set('life.forest', (x, c) => x * (1 - (sudden ? .6 : .1) * wet[c] * clip(depth[c] / 6, 0, 1)));
  H.set('life.game', (x, c) => x * (1 - .5 * wet[c]));
  H.set('land.soil', (x, c) => land[c] ? clip(salt ? x * (1 - .35 * wet[c]) : x + .06 * wet[c] * (1 - x), 0, 1) : 0);
  const d = H.atSites(depth);
  return H.harm(d.map(x => clip(x / (sudden ? 6 : 12), 0, .95)), d.map(x => clip((x - 1) / (sudden ? 12 : 120), 0, .9)));
}

class Heap {                                                   // smallest [distance, cell, low] first, like Python's heapq on tuples
  constructor() { this.a = []; }
  less(x, y) { for (let k = 0; k < x.length; k++) if (x[k] !== y[k]) return x[k] < y[k]; return false; }
  push(x) {
    const a = this.a;
    let i = a.push(x) - 1;
    while (i && this.less(a[i], a[i - 1 >> 1])) { const p = i - 1 >> 1; [a[i], a[p]] = [a[p], a[i]]; i = p; }
  }
  pop() {
    const a = this.a, top = a[0], last = a.pop();
    if (a.length) {
      a[0] = last;
      for (let i = 0; ;) {
        let k = 2 * i + 1;
        if (k >= a.length) break;
        if (k + 1 < a.length && this.less(a[k + 1], a[k])) k++;
        if (!this.less(a[k], a[i])) break;
        [a[i], a[k]] = [a[k], a[i]]; i = k;
      }
    }
    return top;
  }
}

function channel(H, cell, to, cut) {
  const h = H.f('land.height'), goal = c => c === to || (to < 0 && h[c] <= 0);
  const best = new Map([[cell, 0]]), back = new Map(), heap = new Heap();
  heap.push([0, cell, h[cell]]);
  let end = -1;
  while (heap.a.length) {
    const [d, c, low] = heap.pop();
    if (d > best.get(c)) continue;
    if (goal(c) && c !== cell) { end = c; break; }
    if (h[c] <= 0) continue;
    for (let q = c * 4; q < c * 4 + 4; q++) {
      const n = H.nbr[q], nd = d + H.dist[q] * (1 + Math.max(h[n] - low, 0) / 25);
      if (nd < (best.get(n) ?? Infinity)) { best.set(n, nd); back.set(n, c); heap.push([nd, n, Math.min(low, h[n])]); }
    }
  }
  if (end < 0) return [[], []];
  const path = [end];
  while (path[path.length - 1] !== cell) path.push(back.get(path[path.length - 1]));
  path.reverse();
  const n = path.length - 1, foot = h[end] > 0 ? h[end] : .5, top = Math.max(h[cell] - cut, foot + .05 * n);
  const bed = path.map((c, i) => Math.min(h[c], top + (foot - top) * i / n));
  bed[n] = h[end];
  let low = foot;
  for (let i = n - 1; i >= 0; i--) low = bed[i] = Math.max(bed[i], low + .03);
  return [path, bed];
}

function loops(down) {
  let p = Int32Array.from(down);
  for (let k = 0; k < Math.floor(Math.log2(down.length)) + 1; k++) p = p.map(x => p[x]);
  return p.some(x => down[x] !== x);
}

// ---- falling rocks -------------------------------------------------------------------------------------------------------------

const ROCK = 3000, CRUST = 2700, SEA = 1000, SIN = Math.sin(Math.PI / 4);
const transient = (d, v, g, target) => 1.161 * (ROCK / target) ** (1 / 3) * d ** .78 * v ** .44 * g ** -.22 * SIN ** (1 / 3);
function crater(tc, g) {
  tc /= 1000;
  const turn = 3.2 * 9.8 / g, final = 1.25 * tc;
  if (final > turn) { const f = 1.17 * tc ** 1.13 / turn ** .13; return [f / 2, Math.min(.4 * f ** .3, .2 * f)]; }
  return [final / 2, .2 * final];
}
function rockFor(radius, v, g) {
  let lo = 1, hi = 20000;
  for (let k = 0; k < 60; k++) { const mid = Math.sqrt(lo * hi); if (crater(transient(mid, v, g, CRUST), g)[0] < radius) lo = mid; else hi = mid; }
  return Math.sqrt(lo * hi);
}
function bowl(H, km, radius, depth) {
  const r = Math.max(radius, .75 * H.size), x = km.map(k => k / r), A = H.area;
  const hole = x.map(x => x < 1 ? (1 - x ** 2) * depth * 1000 * (radius / r) ** 2 : 0);
  let out = x.map(x => x < .8 || x >= 8 ? 0 : x < 1 ? (x - .8) / .2 : Math.max(x, 1) ** -3), dug = 0, total = 0;
  for (let c = 0; c < H.C; c++) { dug += hole[c] * A[c]; total += out[c] * A[c]; }
  if (total <= 0) {
    const edge = km.slice().sort()[4];
    out = km.map(k => k > 0 && k <= edge ? 1 : 0);
    for (let c = 0; c < H.C; c++) total += out[c] * A[c];
  }
  return [hole, out.map(o => o * .9 * dug / total), x.map(x => clip(1 - x ** 2, 0, 1))];
}

function burn(H, near) {
  const f = k => H.f(k), forest = f('life.forest'), crop = f('life.crop'), farm = f('life.farm'), moist = f('water.moist'), snow = f('sky.snow'), land = H.land(), C = H.C;
  const dry = H.cells(c => clip((Math.max(forest[c], .35 * crop[c] * farm[c]) - .1) / .4, 0, 1) * clip((.45 - moist[c]) / .3, .08, 1) * (snow[c] < 5 ? 1 : 0) * land[c]);
  let u = H.dice.many(C), lit = Uint8Array.from(dry, (d, c) => near[c] * d > u[c] ? 1 : 0);
  for (let k = 0; k < Math.max(1, Math.floor(25 / H.size)); k++) {
    u = H.dice.many(C);
    const n = lit.slice(), N = H.nbr;
    for (let c = 0; c < C; c++) if ((lit[N[c * 4]] || lit[N[c * 4 + 1]] || lit[N[c * 4 + 2]] || lit[N[c * 4 + 3]]) && .55 * dry[c] > u[c]) n[c] = 1;
    lit = n;
  }
  H.set('sky.ash', (x, c) => clip(x + .3 * lit[c] * forest[c], 0, 1));
  H.set('life.forest', (x, c) => x * (1 - .85 * lit[c]));
  H.set('life.game', (x, c) => x * (1 - .5 * lit[c]));
  H.set('life.crop', (x, c) => x * (1 - lit[c]));
  return lit;
}

// ---- the actions: each returns [importance, subject] -------------------------------------------------------------------------------

function raise(H, a, sign = 1) {
  const add = H.bump(a.cell, a.radius_km).map(x => sign * a.amount * x), h = H.f('land.height');
  newEarth(H, add);
  reshape(H, add.map((x, c) => h[c] + x));
  return [.3 + .7 * Math.min(1, a.amount / 2000) * Math.min(1, a.radius_km / 60), -1];
}

const ACTS = {
  raise: (H, a) => raise(H, a), lower: (H, a) => raise(H, a, -1),
  flood(H, a) {
    const h = H.f('land.height'), km = H.km(a.cell);
    if (h[a.cell] <= 0) bad('that is already sea');
    const reach = Math.max(a.radius_km, .7 * H.size), depth = km.map((k, c) => k <= reach ? clip(h[a.cell] + a.amount - h[c], 0, 2 * a.amount) : 0);
    inundate(H, depth, { sudden: false });
    H.tell('flood', H.care(depth), Math.min(1, .3 + a.amount / 15));
    return [.3 + Math.min(.7, a.amount / 20), -1];
  },
  river(H, a) {
    const c0 = a.cell, h = Float64Array.from(H.f('land.height')), C = H.C;
    if (h[c0] <= 0) bad('a river has to start on land');
    if (a.to_cell === c0) bad('a river cannot end where it starts');
    if (a.to_cell < 0 && !h.some(x => x <= 0)) bad("this planet has no sea for a river to reach; give 'to_cell'");
    if (a.to_cell >= 0 && h[a.to_cell] >= h[c0]) bad('water does not run uphill, and that place lies higher than the source');
    let [path, bed] = channel(H, c0, a.to_cell, a.amount);
    if (!path.length && a.to_cell >= 0 && h[a.to_cell] <= 0) [path, bed] = channel(H, c0, -1, a.amount);      // out at sea: any coast will do
    if (!path.length) bad('no way over land was found for that river');
    const cut = h.slice(), near = H.bump(c0, Math.max(a.radius_km, 1.3 * H.size)), km = H.km(c0);
    path.forEach((c, i) => { cut[c] = bed[i]; });
    const dip = H.cells(c => h[c] > 0 ? Math.max(bed[0] + .5 + .5 * km[c], h[c] - a.amount * near[c]) : h[c]);
    for (const c of path) dip[c] = cut[c];
    for (let c = 0; c < C; c++) if (near[c] > 0) cut[c] = Math.min(cut[c], dip[c]);
    newEarth(H, cut.map((x, c) => (x - h[c]) * .3));
    reshape(H, cut, { keepVolume: false });
    const down = H.f('land.down'), old = down.slice();
    for (let i = 0; i + 1 < path.length; i++) down[path[i]] = path[i + 1];
    if (loops(down)) down.set(old);
    const line = new Uint8Array(C), land = H.land(), N = H.nbr;
    for (const c of path) line[c] = 1;
    H.set('water.moist', (x, c) => land[c] && (line[c] || line[N[c * 4]] || line[N[c * 4 + 1]] || line[N[c * 4 + 2]] || line[N[c * 4 + 3]]) ? Math.max(x, .7) : x);
    return [.35 + .5 * Math.min(1, path.length * H.size / 200), -1];
  },
  fault(H, a) {
    const c0 = a.cell, X = H.xyz, p = [X[c0 * 3], X[c0 * 3 + 1], X[c0 * 3 + 2]], plate = H.f('land.plate'), seed = H.f('causes.seed')[0];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], len = v => Math.hypot(...v);
    let e = cross(p, Math.abs(p[2]) < .9 ? [0, 0, 1] : [1, 0, 0]);
    const l = len(e);
    e = e.map(x => x / l);
    const e2 = cross(p, e), ph = Array.from(H.dice.many(3), x => x * 2 * Math.PI), km = H.km(c0), N = H.nbr;
    const piece = H.cells(c => {
      const d = [0, 1, 2].map(k => X[c * 3 + k] - p[k]), dot = v => d[0] * v[0] + d[1] * v[1] + d[2] * v[2], t = Math.atan2(dot(e2), dot(e));
      const rim = a.radius_km * (1 + .16 * Math.sin(2 * t + ph[0]) + .1 * Math.sin(3 * t + ph[1]) + .07 * Math.sin(5 * t + ph[2]));
      return km[c] <= Math.max(rim, .75 * H.size) ? 1 : 0;
    });
    const used = new Set(plate), free = Array.from({ length: 256 }, (_, i) => i).filter(i => !used.has(i));
    if (!free.length) bad('the crust cannot break into more pieces');
    const scramble = (x, salt) => {
      x = Math.imul(x, 2654435761) + Math.imul(salt, 40503) >>> 0;
      x = Math.imul(x ^ x >>> 15, 2246822519) >>> 0;
      x = Math.imul(x ^ x >>> 13, 3266489917) >>> 0;
      return ((x ^ x >>> 16) >>> 8) / 16777216;
    };
    const spin = q => [0, 1, 2].map(i => scramble(q, seed * 3 + 11 + i) * 2 - 1), s0 = spin(plate[c0]);
    let fresh = free[0], gap = Infinity;
    for (const q of free) {
      const v = len(cross(spin(q).map((x, k) => x - s0[k]), p)) / 1.4, g = Math.abs(clip(v, 0, 1) - a.amount);
      if (g < gap) { gap = g; fresh = q; }
    }
    for (let c = 0; c < H.C; c++) if (piece[c]) plate[c] = fresh;
    const u = H.dice.many(H.C), four = (c, t) => t(N[c * 4]) || t(N[c * 4 + 1]) || t(N[c * 4 + 2]) || t(N[c * 4 + 3]);
    H.set('land.stress', (x, c) => four(c, n => plate[n] !== plate[c]) && (piece[c] || four(c, n => piece[n])) ? Math.max(x, .35 + .3 * a.amount * u[c]) : x);
    return [.5 + .3 * a.amount, fresh];
  },
  ore(H, a) {
    const land = H.land(), w = H.bump(a.cell, a.radius_km).map((x, c) => x * H.area[c] * land[c]), sum = w.reduce((x, y) => x + y, 0), ore = H.f('land.ore'), N = ore.shape[1];
    if (sum <= 0) bad('there is no land here to put ore in');
    if (a.amount >= 0) for (let c = 0; c < H.C; c++) ore[c * N + a.mineral] = clip(ore[c * N + a.mineral] + a.amount * w[c] / sum, 0, 1e6);
    else {
      let have = 0;
      for (let c = 0; c < H.C; c++) if (w[c] > 0) have += ore[c * N + a.mineral];
      const share = Math.min(1, -a.amount / Math.max(have, 1e-9));
      for (let c = 0; c < H.C; c++) if (w[c] > 0) { const i = c * N + a.mineral; ore[i] = Math.max(ore[i] - Math.fround(ore[i] * share), 0); }
    }
    return [.3 + .4 * Math.min(1, Math.abs(a.amount) / 2e4), a.mineral + 4];
  },
  climate(H, a) {
    const f = k => H.f('causes.' + k), span = { tilt: 20, ecc: .2, year_scale: 5, sun: .15, uv: .4, day_hours: 60, gravity: 6, air: 1.5, tectonics: .5 };
    const was = Object.fromEntries(Object.keys(span).map(k => [k, f(k)[0]]));
    for (const k of Object.keys(span)) if (a[k] !== undefined) f(k)[0] = a[k];
    if (a.d_temp) f('sun')[0] = clip(f('sun')[0] + a.d_temp / 116, .6, 1.6);
    let rise = a.sea_m;
    const h = H.f('land.height');
    if (a.water !== undefined) {
      const o = Array.from(h, (_, i) => i).sort((x, y) => h[x] - h[y] || x - y);
      let k = 0, sum = H.area[o[0]];
      while (k < o.length - 1 && sum / H.total < a.water) sum += H.area[o[++k]];
      rise = h[o[k]];
    }
    if (rise) {
      reshape(H, Float64Array.from(h, x => x - rise), { keepVolume: false, drown: .05 });
      let sea = 0;
      for (let c = 0; c < H.C; c++) if (!(h[c] > 0)) sea += H.area[c];
      f('water')[0] = clip(sea / H.total, .1, .85);
    }
    return [Math.min(1, .4 + Math.max(...Object.entries(span).map(([k, s]) => Math.abs(f(k)[0] - was[k]) / s), Math.abs(rise) / 100)), -1];
  },
  drought(H, a) {
    const land = H.land(), x = H.bump(a.cell, a.radius_km).map((b, c) => a.amount * Math.sqrt(b) * land[c]);
    for (const k of ['water.moist', 'water.flow', 'water.speed', 'water.lake', 'sky.snow']) H.set(k, (v, c) => v * (1 - x[c]));
    for (const [k, s] of [['life.crop', .9], ['life.game', .6], ['life.forest', .15]]) H.set(k, (v, c) => v * (1 - s * x[c]));
    H.tell('drought', H.care(x), .3 + .6 * a.amount);
    return [.3 + .5 * a.amount, -1];
  },
  quake(H, a) {
    const km = H.km(a.cell), strong = H.m.f('lore.strength'), reach = Math.max(a.radius_km, .7 * H.size);
    H.set('land.stress', (x, c) => c === a.cell ? 1 : km[c] <= reach ? Math.max(x, clip(strong[c] - .04 - .5 * (1 - a.amount), 0, 1)) : x);
    return [.3 + .5 * a.amount * Math.min(1, a.radius_km / 60), -1];
  },
  eruption(H, a) {
    const c0 = a.cell, size = a.amount, r = a.radius_km || 8 + 50 * Math.sqrt(size), km = H.km(c0), h = H.f('land.height'), wet = h[c0] < 0;
    const near = km.map(k => clip(1 - k / Math.max(r, .75 * H.size), 0, 1));
    const cone = km.map(k => 2000 * size * clip(1 - k / Math.max(.45 * r, .75 * H.size), 0, 1) ** 1.5 * Math.min(1, (.45 * r / H.size) ** 2) * (wet ? 1.6 : 1));
    const kill = near.map(x => clip(1.6 * x ** 1.2, 0, 1)), plume = km.map(k => clip(1.3 - k / (2.5 * r), 0, 1)), soil = Float64Array.from(H.f('land.soil'));
    const sites = H.atSites(kill);
    H.harm(sites, H.atSites(near).map(x => .8 * clip(x * 1.5 - .15, 0, 1)));
    reshape(H, cone.map((x, c) => h[c] + x));
    const land = H.land();
    H.set('land.soil', (_, c) => land[c] ? clip(Math.max(soil[c], .1) * (1 - .5 * kill[c]) + .15 * plume[c] * (1 - kill[c]), 0, 1) : 0);
    H.set('life.forest', (x, c) => x * (1 - kill[c])); H.set('life.game', (x, c) => x * (1 - .9 * kill[c]));
    H.set('life.crop', (x, c) => x * (1 - clip(kill[c] + .8 * plume[c], 0, 1))); H.set('road', (x, c) => x * (1 - kill[c]));
    H.set('sky.ash', (x, c) => clip(x + .8 * plume[c] * Math.sqrt(size) + .32 * size, 0, 1));
    const m = H.habit('fire mountain'), ore = H.f('land.ore'), N = ore.shape[1];
    for (let c = 0; c < H.C; c++) ore[c * N + m] = clip(ore[c * N + m] + 6 * near[c] ** 2 * size * H.area[c] * land[c], 0, 1e6);
    H.tell('eruption', c0, .25 + size);
    return [.4 + .6 * size, -1];
  },
  meteor(H, a) {
    const c0 = a.cell, C = H.C, g = H.f('causes.gravity')[0], v = a.speed_kms * 1000, size = H.size, A = H.area;
    const rock = a.radius_km > 0 ? clip(rockFor(a.radius_km, v, g), 20, 5000) : a.amount, E = ROCK * Math.PI / 6 * rock ** 3 * v ** 2 / 2;
    const h0 = Float64Array.from(H.f('land.height')), km = H.km(c0), sea = h0[c0] <= 0, water = Math.max(-h0[c0], 0);
    const [radius, depth] = crater(transient(rock, sea ? v * Math.exp(-3 * SEA * .877 * water / (2 * ROCK * rock * SIN)) : v, g, CRUST), g);
    const [hole, thrown, floor] = bowl(H, km, radius, depth);
    if (sea && water > 5) {
      const lip = transient(rock, v, g, SEA) / 2000, first = Math.min(water, .14 * lip * 1000);
      const wave = seaPath(H, c0).map(w => { w = Math.max(w, lip); return Number.isFinite(w) ? first * lip / w : 0; }), deep = runUp(H, wave);
      if (deep.some(x => x > .3)) {
        const hit = H.care(deep);
        inundate(H, deep, { sudden: true, salt: true });
        H.tell('flood', hit, clip(.3 + deep[hit] / 25, 0, 1));
      }
    }
    const blast = 4.6 * (E / 4.184e15) ** (1 / 3) * (sea && water > rock ? .5 : 1), shock = km.map(k => Math.exp(-((k / blast) ** 2) * .7));
    const crushed = km.map(k => k <= Math.max(radius, .75 * size) ? 1 : 0), own = Math.min(1, (radius / (.75 * size)) ** 2);
    H.harm(H.atSites(shock.map((x, c) => crushed[c] ? 1 : clip(1.25 * x, 0, 1))),
      H.atSites(shock.map((x, c) => crushed[c] ? Math.max(.25, Math.min(1, (radius / (.6 * size)) ** 2)) : .75 * x ** 2)));
    H.set('life.forest', (x, c) => x * (1 - .8 * shock[c])); H.set('life.crop', (x, c) => x * (1 - clip(1.5 * shock[c], 0, 1)));
    H.set('life.game', (x, c) => x * (1 - .8 * shock[c]));
    burn(H, km.map(k => .9 * Math.exp(-((k / (1.3 * blast)) ** 2)) * (sea ? .3 : 1)));

    const ore = H.f('land.ore'), N = ore.shape[1], on = h0.map(h => h > 0 ? 1 : 0), spill = thrown.map((x, c) => x * A[c] * on[c]), spilt = spill.reduce((x, y) => x + y, 0);
    const near = H.bump(c0, Math.max(6 * radius, 60)).map((x, c) => x * on[c]), around = Math.max(near.reduce((s, x, c) => s + x * A[c], 0), 1e-9);
    const show = floor.map(x => x * own * Math.min(1, depth / .8)), scar = H.habit('star scar'), metal = H.f('causes.metal')[0];
    for (let m = 0; m < N; m++) {
      const col = H.cells(c => ore[c * N + m]), flung = col.map((x, c) => x * .5 * floor[c] * on[c] * own), sum = flung.reduce((x, y) => x + y, 0);
      if (spilt > 0) for (let c = 0; c < C; c++) col[c] = col[c] - flung[c] + spill[c] / spilt * sum;
      const region = col.reduce((s, x, c) => s + near[c] * x, 0) / around;
      for (let c = 0; c < C; c++) ore[c * N + m] = clip(col[c] + show[c] * A[c] * 2.5 * region + (m === scar ? show[c] * A[c] * 7 * (.4 + metal) : 0), 0, 1e6);
    }
    newEarth(H, hole.map((x, c) => x + 3 * thrown[c]));
    reshape(H, h0.map((h, c) => h - hole[c] + thrown[c]));
    for (const k of ['life.forest', 'life.crop', 'life.farm', 'road']) H.set(k, (x, c) => crushed[c] ? x * (1 - own) : x);
    const veil = (1 - Math.exp(-((E / 4.8e20) ** .6))) * (sea ? .5 : 1);
    H.set('sky.ash', (x, c) => clip(Math.max(x, Math.exp(-km[c] / (6 * radius + 20)) * Math.min(1, 3 * veil + .2)) + veil, 0, 1));
    const M = .67 * Math.log10(Math.max(E, 1)) - 5.87;
    H.set('land.stress', (x, c) => clip(x + .2 * clip((M - 5) / 3, 0, 1) * Math.exp(-km[c] / (20 + 12 * Math.max(M - 5, 0))), 0, 1));
    const big = clip((Math.log10(E) - 16) / 6, .1, 1);
    H.tell('meteor', c0, big);
    return [.4 + .6 * big, -1];
  },
  plague(H, a) {
    const r = Math.max(a.radius_km, .7 * H.size), x = H.atSites(H.bump(a.cell, r).map(Math.sqrt)), near = H.nearestSite(a.cell, r);
    if (near < 0) bad('nobody lives within reach of that');
    x[near] = Math.max(x[near], .6);
    H.set('life.plague', (v, s) => clip(Math.max(v, a.amount * x[s]), 0, 1));
    H.tell('epidemic', H.f('sites.cell')[near], a.amount, H.f('sites.uid')[near]);
    return [.3 + .5 * a.amount, -1];
  },
  protect(H, a) {
    const x = H.bump(a.cell, a.radius_km).map(b => clip(a.amount * Math.sqrt(b), 0, 1)), s = H.atSites(x), W = H.f('sites.wear').length / H.S;
    for (const k of ['land.stress', 'sky.ash', 'life.dirt']) H.set(k, (v, c) => v * (1 - x[c]));
    H.set('life.plague', (v, i) => v * (1 - s[i]));
    H.set('sites.wear', (v, i) => v * (1 - .8 * s[Math.floor(i / W)]));
    const p = H.members(s), alive = H.f('ppl.alive');
    H.set('ppl.health', (v, r) => alive[r] ? Math.max(v, v * (1 - p[r]) + p[r]) : v);
    return [.3 + .2 * a.amount, -1];
  },
  strike(H, a) {
    if (a.uid >= 0) {
      const r = H.person(a.uid), rank = H.f('ppl.rank')[r], s = H.f('ppl.site')[r];
      a.cell = s >= 0 ? H.f('sites.cell')[s] : Math.max(a.cell, 0);
      if (s >= 0 && H.f('sites.head')[s] === r) H.tell('leader_dies', a.cell, .3 + Math.min(.7, rank / 100), a.uid, H.f('sites.uid')[s]);
      const who = new Uint8Array(H.Q);
      who[r] = 1;
      H.kill(who);
      return [.3 + Math.min(.6, rank / 60), a.uid];
    }
    const x = H.bump(a.cell, a.radius_km), lit = burn(H, x), burnt = lit.reduce((s, l, c) => s + l * H.area[c], 0), hit = H.atSites(x);
    H.harm(hit.map(v => .3 * v), hit.map(v => a.amount * v));
    if (burnt > 0) H.tell('fire', H.care(lit), Math.min(1, .1 + Math.log10(burnt + 1) / 4));
    return [.25 + Math.min(.5, burnt / 4000), -1];
  },
  inspire(H, a) {
    const t = H.L.tempers[a.temper], T = H.L.names.temper.length, temper = H.f('ppl.temper');
    let p;
    if (a.uid >= 0) {
      const r = H.person(a.uid);
      p = new Float64Array(H.Q); p[r] = 1;
      const s = H.f('ppl.site')[r];
      a.cell = H.f('sites.cell')[s < 0 ? s + H.S : s];
      H.f('ppl.fame')[r]++;
    } else {
      const reach = Math.max(a.radius_km, .7 * H.size), near = H.nearestSite(a.cell, reach);
      if (near < 0) bad('nobody lives within reach of that');
      const x = H.atSites(H.bump(a.cell, reach).map(Math.sqrt));
      x[near] = 1;
      p = H.members(x);
    }
    for (let r = 0; r < H.Q; r++) temper[r * T + t] = clip(temper[r * T + t] + a.amount * p[r], -1, 1);
    if (a.temper === 'curious' && a.amount > 0) {
      const k = H.L.jobs.invent, skill = H.f('ppl.skill'), J = skill.shape[1], alive = H.f('ppl.alive');
      for (let r = 0; r < H.Q; r++) if (alive[r]) skill[r * J + k] = clip(skill[r * J + k] + .25 * a.amount * p[r], 0, 1);
    }
    return [.25 + .1 * Math.abs(a.amount), a.uid];
  },
  move(H, a) {
    const r = H.person(a.uid), to = a.to_cell, P = Object.fromEntries(['alive', 'site', 'uid', 'mum', 'leader', 'trust', 'folk'].map(k => [k, H.f('ppl.' + k)]));
    a.cell = to;
    const home = P.site[r];
    if (!(H.f('land.height')[to] > 0)) bad('that is open sea; choose a place on land');
    const host = H.nearestSite(to, Math.max(SITE_REACH, .8 * H.size));
    if (host === home && host >= 0) bad('they already live there');
    if (host < 0 && !H.dry()[to]) bad('that place is under water');
    const company = [], tie = new Map();
    for (let q = 0; q < H.Q; q++) {
      if (!P.alive[q] || P.site[q] !== home || q === r) continue;
      const f = Math.fround, turn = f(f(P.folk[q] - P.folk[r]) + .5) % 1, hue = Math.abs(f((turn < 0 ? f(turn + 1) : turn) - .5));      // as float32 has it
      const kin = P.mum[q] === a.uid || (P.mum[r] >= 0 && (P.uid[q] === P.mum[r] || P.mum[q] === P.mum[r]));
      company.push(q);
      tie.set(q, 3 * kin + f(1 + P.trust[q]) * (P.leader[q] === r) + .5 * (P.leader[q] === P.leader[r] && P.leader[r] >= 0) - hue);
    }
    const rows = [r, ...company.sort((x, y) => tie.get(y) - tie.get(x) || x - y).slice(0, a.party)];
    if (host < 0 && !H.f('sites.alive').includes(0)) bad('this world has no room for another settlement');
    H.settle(rows, to);
    H.countPeople();
    H.f('ppl.fame')[r]++;
    return [.25 + Math.min(.5, rows.length / 100), a.uid];
  },
  gift(H, a) {
    const m = H.m, D = m.cfg.max_designs, alive = H.f('mats.alive');
    if (!m.has('measure')) bad('the workshop is not available, so the machine cannot be measured');
    const missing = [...new Set(a.design.mat.filter((_, i) => a.design.part[i] > 0))].sort((x, y) => x - y).find(x => !alive[x]);
    if (missing !== undefined) bad(`material ${missing} does not exist on this planet yet`);
    for (const k of ['part', 'orient', 'mat']) m.f('measure.in.design.' + k).set(a.design[k]);
    m.x.measure();
    if (!m.f('measured.ok')[0]) bad('the workshop finds that this machine falls apart or does nothing');
    const lib = H.f('lib.alive'), mach = H.f('sites.machine'), count = H.f('sites.count'), on = H.f('sites.alive'), K = mach.length / H.S;
    let slot = lib.indexOf(0);
    if (slot < 0) {
      const busy = new Uint8Array(D);
      for (let i = 0; i < mach.length; i++) if (mach[i] >= 0 && on[Math.floor(i / K)] && count[i] > 0) busy[mach[i]] = 1;
      const kn = H.f('lib.knowers'), st = H.f('lib.step');
      slot = Array.from({ length: D }, (_, i) => i).sort((x, y) => busy[x] - busy[y] || kn[x] - kn[y] || st[x] - st[y] || x - y)[0];
      if (busy[slot]) bad('every design in the library is in use somewhere; there is no room for another');
      const know = H.f('ppl.know'), W = know.shape[1], par = H.f('lib.parent'), wear = H.f('sites.wear');
      for (let r = 0; r < H.Q; r++) know[r * W + (slot >> 5)] &= ~(1 << (slot & 31));
      for (let i = 0; i < mach.length; i++) if (mach[i] === slot) { mach[i] = -1; count[i] = 0; wear[i] = 0; }
      for (let i = 0; i < par.length; i++) if (par[i] === slot) par[i] = -1;
    }
    for (const k of ['part', 'orient', 'mat']) H.row('lib.design.' + k, slot, a.design[k]);
    for (const l of m.layout.regions.measured.leaves) H.row('lib.prof.' + l.name, slot, m.f('measured.' + l.name));
    const site = H.nearestSite(a.cell);
    for (const [k, v] of Object.entries({ alive: 1, parent: -1, maker: -1, maker_uid: -1, site, step: m.step, knowers: 0 })) H.row('lib.' + k, slot, v);
    return [.6, slot];
  }
};

export function applyAction(m, action) {
  const L = m.layout, a = clean(action, L), spec = L.acts.find(x => x.type === a.type), done = structuredClone(a);
  // events are cleared first so that only the action's own are left to record; the next week clears them anyway
  m.f('w.ev.kind').fill(0); m.f('w.ev.n')[0] = 0;
  const H = new Hand(m, a, spec), [mag, subject] = ACTS[a.type](H, a);
  H.tell('god_act', a.cell ?? -1, mag, L.acts.indexOf(spec), subject);
  H.finish();
  return done;
}
