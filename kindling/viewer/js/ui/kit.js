// What every panel shares: small DOM helpers, words for things, small drawings, and the desk that places panels.
//
//   h('button.btn', {onclick}, 'Text', child)      element
//   icon('play')                                   drawn icon, takes the text colour
//   world(ctx)                                     names, dates, events by subject, series through time (cached per ctx)
//   desk(ctx)                                      add({id, title, icon, side, el}), open(id), close(id); one sheet on a
//                                                  phone, columns on a wide screen
//   ask(ctx, msg)                                  one question to the live planet, answered as a promise
import { zoomOf } from '../camera.js';
import { RADIUS_KM } from '../grid.js';

const css = new URL('./ui.css', import.meta.url).href;
if (!document.querySelector(`link[href="${css}"]`)) document.head.append(Object.assign(document.createElement('link'), { rel: 'stylesheet', href: css }));

// ---- DOM ------------------------------------------------------------------------------------------------------------

export function h(spec, props, ...kids) {
  const [tag, ...cls] = spec.split('.'), el = document.createElement(tag || 'div');
  if (cls.length) el.className = cls.join(' ');
  if (props && (typeof props !== 'object' || props.nodeType || Array.isArray(props))) { kids.unshift(props); props = null; }
  for (const k in props) {
    const v = props[k];
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'style') el.style.cssText = v;
    else if (k in el && !k.startsWith('aria') && k !== 'list' && k !== 'role') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  put(el, kids);
  return el;
}
export function put(el, kids) {
  for (const k of [kids].flat(9)) if (k !== null && k !== undefined && k !== false) el.append(k.nodeType ? k : String(k));
  return el;
}
export const fill = (el, ...kids) => { el.replaceChildren(); return put(el, kids); };

const PATHS = {
  play: '<path d="M7 4.5v15l12-7.5z" fill="currentColor"/>',
  pause: '<path d="M6.5 5h4v14h-4zM13.5 5h4v14h-4z" fill="currentColor" stroke="none"/>',
  story: '<path d="M4 5.5c3-1.4 5.5-1.2 8 .6 2.5-1.8 5-2 8-.6v13c-3-1.4-5.5-1.2-8 .6-2.5-1.8-5-2-8-.6zM12 6.100v13"/>',
  look: '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
  act: '<path d="M7 12V6.500a1.4 1.4 0 0 1 2.8 0V11m0-6a1.4 1.4 0 0 1 2.8 0v6m0-4.500a1.4 1.4 0 0 1 2.8 0V12m0-3.500a1.4 1.4 0 0 1 2.8 0V15c0 3.5-2.2 5.5-5.4 5.5-2.7 0-4-1.2-5.2-3.200L4.2 13.500c-.9-1.7 1.3-2.7 2.3-1.300L7.8 14"/>',
  planet: '<circle cx="12" cy="12" r="5.5"/><path d="M6.8 14.500C3.5 16.8 2 18.8 2.7 19.700c1.1 1.3 6.3-1.2 11.4-5.600s8.3-9.1 7.2-10.300c-.7-.9-3 0-6 2"/>',
  view: '<path d="M12 4l8.5 4.500L12 13 3.5 8.500zM3.5 12.300L12 16.800l8.5-4.500M3.5 16L12 20.5 20.5 16"/>',
  help: '<circle cx="12" cy="12" r="8.5"/><path d="M9.5 9.500c.2-1.6 1.2-2.4 2.6-2.4 1.5 0 2.6.9 2.6 2.3 0 1.9-2.6 2.1-2.6 4.100M12 16.600v.3"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>', back: '<path d="M14.5 5.500L8 12l6.5 6.5"/>', next: '<path d="M9.5 5.500L16 12l-6.5 6.5"/>',
  search: '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
  go: '<path d="M12 20.500c4-4.5 6-7.7 6-10.500a6 6 0 0 0-12 0c0 2.8 2 6 6 10.500z"/><circle cx="12" cy="10" r="2"/>',
  tree: '<circle cx="12" cy="5" r="2.2"/><circle cx="5.5" cy="18.5" r="2"/><circle cx="12" cy="18.5" r="2"/><circle cx="18.5" cy="18.5" r="2"/><path d="M12 7.200v9.300M12 11.500H5.500v5M12 11.500h6.500v5"/>',
  // themes
  people: '<path d="M4 19.500v-8L12 5l8 6.500v8M4 19.500h16M9.5 19.500v-5h5v5"/>',
  machines: '<circle cx="12" cy="12" r="5.3"/><circle cx="12" cy="12" r="1.6"/><path d="M12 3.500v3.200M12 17.300v3.200M3.5 12h3.200M17.3 12h3.200M6 6l2.3 2.300M15.7 15.700L18 18M18 6l-2.3 2.300M8.3 15.700L6 18"/>',
  leaders: '<path d="M4.5 17.500L3.5 8l5 4L12 5.5 15.5 12l5-4-1 9.500z"/>',
  trouble: '<path d="M12 4.500l8.5 15h-17zM12 10v4.500M12 17v.3"/>',
  sky: '<path d="M3 18.500l5.5-9 3.5 5 2.5-3.5 6.5 7.500zM15.5 6.500a2 2 0 1 0 .1 0"/>',
  hand: '<path d="M12 3v6M12 15v6M3 12h6M15 12h6M6 6l3 3M15 15l3 3M18 6l-3 3M9 15l-3 3"/>',
  // acts
  raise: '<path d="M3 19c4 0 5-9 9-9s5 9 9 9M12 7V2.500M9.5 5L12 2.5 14.5 5"/>',
  lower: '<path d="M3 11c4 0 5 9 9 9s5-9 9-9M12 3v9M9.5 9.500L12 12l2.5-2.5"/>',
  flood: '<path d="M3 9c2-1.8 4-1.8 6 0s4 1.8 6 0 4-1.8 6 0M3 14c2-1.8 4-1.8 6 0s4 1.8 6 0 4-1.8 6 0M3 19c2-1.8 4-1.8 6 0s4 1.8 6 0 4-1.8 6 0"/>',
  river: '<path d="M8 3c-2 4 6 5 5 9s-6 4-4 9M14 3c-1.5 3 5 5 4 9.500S13 17 14.5 21"/>',
  fault: '<path d="M3 9h7l2 3h9M3 15h5l2.5 3H21M12 3l-2 6M14 21l-1.5-3"/>',
  ore: '<path d="M7 5h10l4 5-9 10L3 10zM3 10h18M9.5 10l2.5 10 2.5-10L12 5z"/>',
  climate: '<circle cx="12" cy="12" r="4"/><path d="M12 3v2.500M12 18.500V21M3 12h2.500M18.5 12H21M5.6 5.600l1.8 1.800M16.6 16.600l1.8 1.800M18.4 5.600l-1.8 1.800M7.4 16.600l-1.8 1.8"/>',
  drought: '<path d="M4 6h16v12H4zM9 6l1.5 4L8 13l2 5M10.5 10l5 1.500L20 9M15.5 11.500L14 18"/>',
  quake: '<path d="M2.5 12H7l2-6 3.5 13L15.5 8l2 4h4"/>',
  eruption: '<path d="M3 20l6-10h6l6 10zM10 7c-2-2 1-3 0-5M14 7c2-2-1-3 0-5M12 14v3"/>',
  meteor: '<circle cx="8.5" cy="15.5" r="4.5"/><path d="M12 11l8-8M8 8l4-4M16 16l4-4"/>',
  plague: '<circle cx="12" cy="12" r="4.5"/><path d="M12 7.500V4M12 20v-3.500M7.5 12H4M20 12h-3.500M8.8 8.800L6.5 6.500M17.5 17.500l-2.3-2.300M15.2 8.800l2.3-2.300M6.5 17.500l2.3-2.3"/>',
  protect: '<path d="M12 3.500l7.5 3v5c0 4.5-3 7.5-7.5 9-4.5-1.5-7.5-4.5-7.5-9v-5zM8.5 12l2.5 2.5 4.5-5"/>',
  strike: '<path d="M13.5 2.500L6 13.500h5l-1.5 8L18 10h-5.500z"/>',
  inspire: '<path d="M9 17.500c0-2.5-3-4-3-7.500a6 6 0 0 1 12 0c0 3.5-3 5-3 7.500zM9.5 20.500h5"/>',
  move: '<circle cx="7" cy="6" r="2.5"/><path d="M3.5 15c0-3 1.5-5 3.5-5s3.5 2 3.5 5M12 18.500h8.500M17 15l3.5 3.500L17 22"/>',
  gift: '<path d="M4 9h16v4H4zM5.5 13v7.500h13V13M12 9v11.500M12 9c-5 0-5-5-2.5-5S12 9 12 9zm0 0c5 0 5-5 2.5-5S12 9 12 9z"/>'
};
export function icon(name, cls = '') {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('viewBox', '0 0 24 24'); s.setAttribute('aria-hidden', 'true');
  s.setAttribute('class', `icon ${cls}`);
  s.innerHTML = PATHS[name] || PATHS.look;
  return s;
}

/** Canvas sized for sharp lines; returns a context whose units are CSS pixels. */
export function pencil(canvas, w, hh, dpr = Math.min(3, devicePixelRatio || 1)) {
  const W = Math.round(w * dpr), H = Math.round(hh * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; canvas.style.width = w + 'px'; canvas.style.height = hh + 'px'; }
  const c = canvas.getContext('2d');
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, hh);
  return c;
}
export const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
export const memory = {
  get(k) { try { return localStorage.getItem('kindling.' + k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem('kindling.' + k, v); } catch { /* a sandboxed page may not keep anything */ } }
};

// ---- numbers and words ------------------------------------------------------------------------------------------------

export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const count = n => Math.round(n).toLocaleString('en');
export function amount(x) {
  const a = Math.abs(x);
  if (!Number.isFinite(x)) return 'unknown';
  if (a >= 1e6) return `${+(x / 1e6).toPrecision(3)} million`;
  if (a >= 1000) return Number(x.toPrecision(3)).toLocaleString('en');
  return a >= 100 ? String(Math.round(x)) : a >= 10 ? String(+x.toFixed(1)) : a === 0 ? '0' : String(+x.toPrecision(2));
}
export const plural = (n, one, many = one + 's') => `${count(n)} ${Math.round(n) === 1 ? one : many}`;
export const upper = s => s ? s[0].toUpperCase() + s.slice(1) : s;
export const share = (x, words) => words[Math.min(words.length - 1, Math.floor(clamp(x, 0, .9999) * words.length))];

export const JOB_WORDS = { rest: 'resting', farm: 'farming', forage: 'gathering food', wood: 'cutting wood', mine: 'mining', haul: 'carrying goods', build: 'building', work: 'running machines', invent: 'inventing', fight: 'fighting' };
export const TEMPER_WORDS = { curious: ['set in their ways', 'curious'], bold: ['careful', 'bold'], greedy: ['generous', 'greedy'], loyal: ['independent', 'loyal'],
  patient: ['impatient', 'patient'], harsh: ['gentle', 'harsh'], wander: ['a homebody', 'restless'], teach: ['secretive', 'eager to teach'] };
/** What a machine does: plain verb, unit, a useful week's worth (for the length of a bar). */
export const EFFECT_WORDS = {
  crush: ['Grinds and crushes', 't a week', 40], cut: ['Cuts', 't a week', 40], lift: ['Raises water', 'thousand t of water, 1 m up, a week', 20], warm: ['Warms rooms', 'kW', 20],
  smelt: ['Melts and fires', 't a week', 10], haul: ['Pulls and hoists', 'kW', 10], press: ['Presses', 't a week', 10], spin: ['Spins thread', 't a week', 1] };
export const PROBE_WORDS = ['Still air', 'Slow river', 'Fast river', 'Breeze', 'Gale', 'River and breeze', 'Hard frost', 'Frost and wind'];
const PARTS_PLAIN = { plate: 'wall', pinion: 'small gear', stone: 'grindstone', vessel: 'pot', paddle: 'paddle or sail', grate: 'fire grate', valve: 'one-way flap', blade: 'saw blade' };
export const partWord = n => PARTS_PLAIN[n] || n;

const THEME = {
  people: ['first_people', 'site_founded', 'site_abandoned', 'pop_record', 'trade_opened'],
  machines: ['invention', 'first_of_kind', 'machine_built', 'machine_burst', 'machine_worn_out', 'knowhow_lost', 'new_material'],
  leaders: ['leader_rises', 'leader_dies', 'split', 'merge', 'raid', 'conquest'],
  trouble: ['famine', 'cold_deaths', 'epidemic', 'mine_dry', 'collapse'],
  sky: ['quake', 'eruption', 'flood', 'drought', 'freeze', 'fire', 'meteor'],
  hand: ['god_act']
};
export const THEMES = [['people', 'Settling'], ['machines', 'Machines'], ['leaders', 'Leaders'], ['trouble', 'Hard times'], ['sky', 'Earth and sky'], ['hand', 'Your hand']];
const themeOf = {};
for (const t in THEME) for (const k of THEME[t]) themeOf[k] = t;
const DARK = new Set(['site_abandoned', 'machine_burst', 'knowhow_lost', 'leader_dies', 'split', 'raid', 'conquest', ...THEME.trouble, ...THEME.sky]);
const HEIGHT = { quake: 160, eruption: 160, meteor: 200, drought: 160, freeze: 160, flood: 90, fire: 90, split: 90, merge: 90, raid: 60, conquest: 60, trade_opened: 90,
  invention: .4, first_of_kind: .4, machine_built: .4, machine_burst: .4, machine_worn_out: .4, new_material: .4, leader_rises: .5, leader_dies: .5 };

/** How far the signs reach that show what happened to a whole stretch of land, km (MARKS in layers/flows.js). From lower down they are not drawn: one would stand inside them. */
const REACH = { eruption: 15, flood: 13, drought: 34, freeze: 34, fire: 8, meteor: 26 };

const FALL = ['#b8452f', '#d98a3d', '#dcb14c', '#7f9a5a', '#3f8f86', '#3d6d9c', '#5b4f8f', '#a34a78'];
/** Colour of a people, the same as on the cloth when the globe layer is there. */
export const folkCss = (ctx, hue) => (ctx.app?.cloth?.folkCss || ctx.globe?.folkCss || (x => FALL[Math.floor((((x % 1) + 1) % 1) * 8)]))(hue);

/** The town that the middle of the picture belongs to: near it (km), and itself in the free part of the screen, or right underfoot. Null when there is none, so
 *  that nothing speaks of a place one cannot see. */
export function townHere(ctx, reach) {
  const { rig, view } = ctx, f = rig.focus, i = rig.inset, own = Math.cos(.35 / RADIUS_KM); let near = Math.cos(reach / RADIUS_KM), best = null;
  for (const q of ctx.flows?.towns || []) { const d = q.dir.dot(f); if (d <= near || q.pop < .5) continue; if (d < own && !(q.seen && q.x > i.left + 4 && q.x < view.w - i.right - 4 && q.y > i.top + 4 && q.y < view.h - i.bottom - 4)) continue; near = d; best = q; }
  return best;
}

// ---- the world in words ---------------------------------------------------------------------------------------------------

const worlds = new WeakMap();
export const world = ctx => worlds.get(ctx) || worlds.set(ctx, new Words(ctx)).get(ctx);

class Words {
  constructor(ctx) {
    this.ctx = ctx; this.d = ctx.data; this.peoples = ctx.data.peoples || {}; this.version = 0;
    this.shares = new Map();
    ctx.bus.on('data', ({ name }) => { this.version++; this.cache = null; if (name === 'peoples') { this.peoples = this.d.peoples; this.shares.clear(); } });
    ctx.bus.on('seek', () => { if (this.trip) this.trip.until = 0; });
  }
  kind(e) { return typeof e.kind === 'number' ? this.d.manifest.names.events[e.kind] : e.kind; }
  theme(e) { return themeOf[this.kind(e)] || 'people'; }
  dark(e) { return DARK.has(this.kind(e)); }
  person(uid) { return this.d.cast[uid]?.name || (uid >= 0 ? 'Someone unrecorded' : 'Nobody'); }
  site(uid) { return this.d.sites[uid]?.name || (uid >= 0 ? 'A lost place' : 'The wilds'); }
  design(id) { return this.d.designById.get(id)?.name || 'A forgotten machine'; }
  /** The people led by `root` at `step`. */
  people(root, step = Infinity) {
    let best = null, at = -Infinity;
    for (const k in this.peoples) for (const [s, u] of this.peoples[k].roots || []) if (u === root && s <= step && s > at) { best = this.peoples[k]; at = s; }
    const n = best?.name || this.d.cast[root]?.people;
    return n ? (/^the /i.test(n) ? n : `The ${n}`) : `${this.person(root)}'s people`;
  }
  material(slot, frame = Infinity) {
    let m = null;
    for (const x of this.d.mats) if (x.slot === slot && (x.alive_from_frame <= frame || !m)) m = x;
    return m ? { ...m, name: m.name || m.text } : { slot, name: 'an unknown stuff', text: '' };
  }

  year(step) { return Math.floor(step / 52) + 1; }
  age(born, step) { return Math.max(0, Math.floor((step - born) / 52)); }
  /** Season in the north from the orbit: week 0 is the spring equinox, and a year of the climate may last decades. */
  season(step) {
    const c = this.d.manifest.causes || {}, long = c.year_scale || 1;
    const p = ((step / (52 * long)) % 1 + 1) % 1, k = Math.floor(p * 4), left = ((k + 1) / 4 - p) * long;
    const name = ['spring', 'summer', 'autumn', 'winter'][k];
    const none = (c.tilt ?? 23) < 4 && (c.ecc || 0) < .06;
    return { k, p, name, left, long, text: none ? '' : long > 1.6 ? `northern ${name}, ${left < .75 ? 'nearly over' : left < 1.5 ? 'one more year of it' : `${Math.round(left)} more years of it`}` : `northern ${name}` };
  }
  date(step) { const s = this.season(step); return `Year ${count(this.year(step))}${s.text ? ', ' + s.text : ''}`; }
  short(step) { return `Year ${count(this.year(step))}`; }

  /** Events by subject, built on first use after the data changed. */
  index() {
    if (this.cache) return this.cache;
    const c = { site: new Map(), person: new Map(), design: new Map(), after: new Map(), made: new Map(), kids: new Map() };
    const add = (m, k, v) => { if (k === undefined || k === null || k < 0) return; const a = m.get(k); a ? a.push(v) : m.set(k, [v]); };
    for (const e of this.d.events) {
      add(c.site, e.site_uid, e); if (e.site2_uid !== undefined) add(c.site, e.site2_uid, e);
      add(c.person, e.uid, e); add(c.design, e.design, e);
      for (const k of e.causes || []) add(c.after, k, e);
    }
    for (const x of this.d.designs) add(c.made, x.maker_uid, x);
    for (const u in this.d.cast) add(c.kids, this.d.cast[u].mum, +u);
    return this.cache = c;
  }
  /** Where an event happened, as a cell, or -1. */
  cell(e) { return e.cell >= 0 ? e.cell : this.d.sites[e.site_uid]?.cell ?? -1; }
  height(e) {
    const km = HEIGHT[this.kind(e)] || 14, r = REACH[this.kind(e)], { view, rig } = this.ctx; if (!r) return km;
    return Math.max(km, r * (.55 + .45 * (e.mag ?? .5)) * view.h / (2 * Math.tan(rig.fov * Math.PI / 360) * .24 * Math.min(view.w, view.h)));
  }

  /** The frame nearest to `t` in memory. */
  frame(t = this.ctx.clock.t) { return this.d.nearest(t); }
  siteRow(uid, f = this.frame()) { const r = f ? f.sites.find(uid) : -1; return r < 0 ? null : { f, r, get: k => f.sites.at(r, this.d.S[k]) }; }
  personRow(uid, f = this.frame()) { const r = f ? f.people.find(uid) : -1; return r < 0 ? null : { f, r, get: k => f.people.at(r, this.d.P[k]) }; }

  /** Every frame that is in memory, in order, thinned to about `max`; for drawing change through time. */
  samples(max = 160, from = 0, to = Infinity) {
    const all = [], d = this.d;
    for (const [k, c] of d.chunks) c.frames.forEach((f, j) => { if (f.i >= from && f.i <= to) all.push(f); });
    for (const [k, f] of d.keys) if (!d.chunks.has(k) && f.i >= from && f.i <= to) all.push(f);
    all.sort((a, b) => a.i - b.i);
    const step = Math.ceil(all.length / max);
    return step > 1 ? all.filter((_, i) => i % step === 0) : all;
  }

  /** The town an event belongs to: its own, or the one that its title names, as long as that stands; -1 if there is none. */
  town(e) {
    if (e.site_uid >= 0) return e.site_uid; const c = this.cell(e); if (c < 0 || !e.title) return -1; const X = this.ctx.grid.xyz; let best = -1, bd = 9;
    for (const u in this.d.sites) { const s = this.d.sites[u]; if (!s.name || !e.title.includes(s.name) || (s.founded_step ?? 0) > e.step || s.ended_step != null && s.ended_step < e.step) continue; const d = Math.hypot(...[0, 1, 2].map(k => X[c * 3 + k] - X[s.cell * 3 + k])); if (d < bd) { bd = d; best = +u; } }
    return best;
  }
  /** Go to a moment: a little before it, above the place, then play into it and stop there. Who was playing already goes on. */
  goEvent(e, { play = true, fly = true, open = true } = {}) {
    const { clock, bus, rig, grid } = this.ctx, cell = this.cell(e), { dir, km } = this.look(e), on = clock.playing && !this.trip?.until, mine = this.trip = {};
    const rate = 5 * Math.pow(.004, zoomOf(cell >= 0 && fly ? km : rig.height_km)) * clock.speed;
    clock.pause();
    clock.seek(play ? Math.max(0, e.step ? clock.frameOfStep(e.step) - clamp(rate * 3, .3, 4) : e.frame) : e.frame);
    if (open) bus.emit('select', { kind: 'event', id: e.id, quiet: true });
    const start = () => { if (!play || this.trip !== mine) return; clock.play(); const t = e.step ? clock.frameOfStep(e.step) : e.frame; if (!on) mine.until = Math.min(clock.n - 1, Math.max(t + .05, Math.floor(t) + 1.1)); };
    if (cell < 0 || !fly) return start();
    rig.flyTo({ dir, height_km: km }).then(start);
  }
  /** Called while time runs: at the moment one came to see it stands still, and its sign plays over and over (layers/flows.js). */
  arrive() { const { clock } = this.ctx, T = this.trip; if (!T?.until) return; if (!clock.playing) T.until = 0; else if (clock.t >= T.until) { clock.pause(); clock.seek(T.until); T.until = 0; } }
  /** Where to look from: over the hearth of the town where it happened; and when it happened near a town that its title names, from where one sees both. */
  look(e) {
    const { rig, grid, home } = this.ctx, v = rig.focus.clone(), km = this.height(e); const c = this.cell(e), own = this.d.sites[e.site_uid]?.cell; if (e.site_uid >= 0 && (e.cell < 0 || own === e.cell) && home(e.site_uid, v)) return { dir: v, km };          // a raid is written under the town that set out, in the cell of the one that was struck
    const u = c < 0 ? -1 : this.town(e); if (c >= 0) grid.dir(c, v); const at = v.clone(); if (u < 0 || !home(u, at)) return { dir: v, km };
    const apart = Math.acos(clamp(at.dot(v), -1, 1)) * RADIUS_KM; if (apart > 90) return { dir: v, km }; return { dir: v.add(at).normalize(), km: Math.max(km, apart * 4) };
  }
  goPlace(e) { if (this.cell(e) >= 0) { const { dir, km } = this.look(e); this.ctx.rig.flyTo({ dir, height_km: km }); } }
  goSite(uid, km) { const { rig, home } = this.ctx, v = rig.focus.clone(); if (home(uid, v)) rig.flyTo({ dir: v, height_km: km }); else this.goCell(this.siteRow(uid)?.get('cell') ?? this.d.sites[uid]?.cell ?? -1, km); }
  goCell(cell, km) { const { rig, grid } = this.ctx; if (cell >= 0) rig.flyTo({ dir: grid.dir(cell, rig.focus.clone()), height_km: km }); }
}

// ---- small drawings ---------------------------------------------------------------------------------------------------------

/** A line through time with the playhead on it. points: [[frame, value]...]. Press it to go there. */
export function spark(ctx, points, { label, format = amount, color = 'var(--ink)', height = 46, zero = true, fillTo = true } = {}) {
  const W = 300, H = height, pts = points.filter(p => Number.isFinite(p[1]));
  if (pts.length < 2) return null;
  let lo = zero ? Math.min(0, ...pts.map(p => p[1])) : Math.min(...pts.map(p => p[1])), hi = Math.max(...pts.map(p => p[1]));
  if (hi - lo < 1e-9) hi = lo + 1;
  const x0 = pts[0][0], x1 = pts.at(-1)[0], X = f => (f - x0) / Math.max(1e-9, x1 - x0) * W, Y = v => H - 3 - (v - lo) / (hi - lo) * (H - 8);
  const d = pts.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join('');
  const w = world(ctx), box = h('div.spark', { style: `--c:${color};--h:${H}px` });
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">${fillTo ? `<path class="area" d="${d}L${W} ${H}L0 ${H}Z"/>` : ''}<path class="line" d="${d}"/></svg><i class="now"></i>`;
  const cap = h('div.sparkcap', h('span', label), h('span', format(pts.at(-1)[1])));
  const value = f => { let b = pts[0]; for (const p of pts) if (Math.abs(p[0] - f) < Math.abs(b[0] - f)) b = p; return b; };
  const now = box.querySelector('.now');
  const show = f => { now.style.left = clamp((f - x0) / Math.max(1e-9, x1 - x0), 0, 1) * 100 + '%'; const v = value(f); cap.lastChild.textContent = format(v[1]); };
  const at = e => { const r = box.getBoundingClientRect(); return x0 + clamp((e.clientX - r.left) / r.width, 0, 1) * (x1 - x0); };
  box.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') { const f = at(e); show(f); cap.lastChild.textContent = `${format(value(f)[1])} in ${w.short(ctx.clock.step0 + f * ctx.clock.stepsPerFrame).toLowerCase()}`; } });
  box.addEventListener('pointerleave', () => show(ctx.clock.t));
  box.addEventListener('click', e => ctx.clock.seek(at(e)));
  show(ctx.clock.t);
  const el = h('figure.sparkfig', cap, box);
  el.setAttribute('aria-label', `${label}: ${format(pts[0][1])} at first, at most ${format(hi)}, ${format(pts.at(-1)[1])} at the end`);
  el.setAttribute('role', 'img');
  el.tick = () => show(ctx.clock.t);
  return el;
}

/** A bar for a share 0..1. */
export const meter = (label, x, text, cls = '') => h('div.meter' + (cls ? '.' + cls : ''), h('span', label), h('span.v', text), h('i', { style: `--x:${clamp(x, 0, 1).toFixed(3)}` }));

// The whole planet as a small flat map: relief as cloth, peoples as dye. Used by the time preview.
const maps = new WeakMap(), NODYE = [0, 0, 0];
/** In small steps, for ctx.chore: a generator that has drawn the frame when it is done. */
export function* drawMap(ctx, canvas, frame, W = 144, H = 72) {
  const { grid, data } = ctx;
  let m = maps.get(ctx);
  if (!m || m.W !== W) {
    m = { W, cell: new Int32Array(W * H), land: null, base: new Uint8ClampedArray(W * H * 3), img: new ImageData(W, H) };
    for (let y = 0; y < H; y++) { if (y % 12 === 11) yield; for (let x = 0; x < W; x++) {
      const la = Math.PI / 2 - (y + .5) / H * Math.PI, lo = (x + .5) / W * 2 * Math.PI - Math.PI;
      m.cell[y * W + x] = grid.locate(Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la));
    } }
    maps.set(ctx, m);
  }
  const L = data.land(frame.i);
  if (L && m.land !== L.key) {
    m.land = null;
    for (let p = 0; p < W * H; p++) {
      if (p % 1500 === 1499) yield;
      const c = m.cell[p], z = L.height[c], s = clamp((z - L.height[m.cell[p % W ? p - 1 : p]]) / 900, -.25, .25);
      const k = z < 0 ? [58, 92, 108] : [206, 190, 156];
      for (let i = 0; i < 3; i++) m.base[p * 3 + i] = k[i] * (1 + s + (z < 0 ? clamp(z / 9000, -.35, 0) : 0));
    }
    m.land = L.key;
  }
  // whoever lives nearest has dyed the cell
  const o = m.img.data, ppl = frame.field('people'), snow = frame.field('snow'), cache = {}, T = frame.sites, S = data.S, X = grid.xyz, whose = new Map();
  const dyeAt = c => { let best = -2, r0 = -1; for (let r = 0; r < T.n; r++) { const k = T.at(r, S.cell) * 3, d = X[k] * X[c * 3] + X[k + 1] * X[c * 3 + 1] + X[k + 2] * X[c * 3 + 2]; if (d > best) { best = d; r0 = r; } } const hue = r0 < 0 ? 0 : T.at(r0, S.folk); return cache[hue] ||= rgb(folkCss(ctx, hue)); };
  for (let p = 0; p < W * H; p++) {
    if (p % 1500 === 1499) yield;
    const c = m.cell[p], q = p * 4, a = ppl ? Math.min(1, ppl[c] / 120) : 0, w = snow && snow[c] > 90 ? .55 : 0;
    let dye = NODYE; if (a > .01 && !(dye = whose.get(c))) whose.set(c, dye = dyeAt(c));
    for (let i = 0; i < 3; i++) { const b = m.base[p * 3 + i]; o[q + i] = (b + (235 - b) * w) * (1 - a) + dye[i] * a; }
    o[q + 3] = 255;
  }
  if (canvas.width !== W) { canvas.width = W; canvas.height = H; }
  canvas.getContext('2d').putImageData(m.img, 0, 0);
}
export function rgb(css) {
  if (css[0] === '#') return [1, 3, 5].map(i => parseInt(css.slice(i, i + 2), 16));
  return css.match(/[\d.]+/g).slice(0, 3).map(Number);
}

// ---- asking the live planet ------------------------------------------------------------------------------------------------------

let tag = 0;
export function ask(ctx, msg, wait = 120000) {
  const re = `ui${++tag}`;
  return new Promise((yes, no) => {
    const off = ctx.bus.on('server', m => {
      if (m.re !== re) return;
      done(); m.error ? no(new Error(m.error)) : yes(m);
    });
    const timer = setTimeout(() => { done(); no(new Error('The planet did not answer.')); }, wait);
    const done = () => { off(); clearTimeout(timer); };
    if (!ctx.data.send({ ...msg, re })) { done(); no(new Error('This is a recording, so nobody is there to answer.')); }
  });
}
export const isLive = ctx => !!ctx.data.connected;

// ---- the desk ------------------------------------------------------------------------------------------------------------------------

const desks = new WeakMap();
export const desk = ctx => desks.get(ctx) || desks.set(ctx, new Desk(ctx)).get(ctx);

class Desk {
  constructor(ctx) {
    this.ctx = ctx; this.panels = new Map(); this.shown = []; this.dock = 0; this.size = 'half';
    this.sheet = h('div.sheet', { hidden: true });
    this.cols = { left: ctx.ui.slot('left'), right: ctx.ui.slot('right') };
    ctx.ui.root.append(this.sheet);
    this.off = [ctx.bus.on('resize', () => this.layout())];
    this.key = e => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === 'Escape') { if (this.escape?.()) return; const top = this.shown.at(-1); if (top) { this.close(top); e.preventDefault(); } return; }
      if (e.target?.closest?.('input, textarea, select')) return;
      for (const p of this.panels.values()) if (p.key === e.code) { this.toggle(p.id, true); e.preventDefault(); return; }
      if (e.key === '?') this.toggle('help', true);
    };
    addEventListener('keydown', this.key);
    this.layout();
  }
  get mode() { const { w, h: hh } = this.ctx.view; return hh < 520 && w > hh ? 'side' : w >= 1000 ? 'wide' : 'sheet'; }

  add(p) {
    p.head = h('h2', { tabIndex: -1 }, p.title);
    p.extra = h('div.extra');
    const bar = h('header', h('div.grip', { 'aria-hidden': 'true' }), p.back = h('button.ib.backb', { 'aria-label': 'Back', hidden: true, onclick: () => p.onback?.() }, icon('back')), p.head, p.extra,
      h('button.ib', { 'aria-label': `Close ${p.title.toLowerCase()}`, onclick: () => this.close(p.id) }, icon('close')));
    p.el = h(`section.panel.pane.pane-${p.id}`, { 'aria-label': p.title }, bar, p.body);
    this.dragBar(bar);
    this.panels.set(p.id, p);
    this.ctx.bus.emit('desk', { added: p.id });
    return p;
  }
  title(id, text) { this.panels.get(id).head.textContent = text; }
  isOpen(id) { return this.shown.includes(id); }
  toggle(id, focus) { this.isOpen(id) ? this.close(id) : this.open(id, { focus }); }
  open(id, { focus = false, size } = {}) {
    const p = this.panels.get(id);
    if (!p) return;
    const was = this.isOpen(id);
    if (!was) {
      this.opener = document.activeElement;
      // one panel at a time on a phone; one per side on a wide screen
      for (const o of [...this.shown]) if (this.mode !== 'wide' || this.panels.get(o).side === p.side) this.close(o, true);
      this.shown.push(id);
      this.size = size || p.size || 'half';
    } else if (size) this.size = size;
    this.layout();
    if (!was) p.onopen?.();
    if (focus) p.head.focus({ preventScroll: true });
    this.ctx.bus.emit('desk', { open: id });
  }
  close(id, quiet) {
    const p = this.panels.get(id);
    if (!p || !this.isOpen(id)) return;
    this.shown = this.shown.filter(x => x !== id);
    const had = p.el.contains(document.activeElement);
    p.el.remove();
    p.onclose?.();
    if (!quiet) { this.layout(); if (had && this.opener?.isConnected) this.opener.focus({ preventScroll: true }); }
    this.ctx.bus.emit('desk', { close: id });
  }
  /** Height of the bar of time at the bottom, which panels sit above. */
  setDock(px) { if (px !== this.dock) { this.dock = px; this.layout(); } }

  layout() {
    const { ui, view } = this.ctx, mode = this.mode;
    document.body.dataset.desk = mode; let gap = 999;                     // clear screen above a sheet
    ui.root.style.setProperty('--dock', this.dock + 'px');
    ui.inset('left', 0); ui.inset('right', 0); ui.inset('top', mode === 'sheet' ? 56 : 0); ui.inset('bottom', this.dock);
    const open = this.shown.map(id => this.panels.get(id));
    if (mode === 'sheet') {
      const p = open.at(-1);
      this.sheet.hidden = !p;
      if (p && p.el.parentNode !== this.sheet) this.sheet.replaceChildren(p.el);
      if (p) {
        const room = view.h - this.dock, rest = { peek: Math.min(230, room * .34), half: room * .52, full: room - 58 }[this.size], px = this.dragPx ?? Math.round(this.size === 'full' ? rest : Math.max(rest, Math.min(this.need(p), room * .66)));
        this.px = px; gap = room - px;
        this.sheet.style.height = px + 'px';
        this.sheet.dataset.size = this.size;
        ui.inset('bottom', this.dock + Math.min(px, room * .55));
      }
    } else {
      this.sheet.hidden = true;
      for (const p of open) {
        const col = this.cols[mode === 'side' ? 'right' : p.side];
        if (p.el.parentNode !== col) col.append(p.el);
      }
      for (const side of ['left', 'right']) { const n = this.cols[side].querySelector('.pane'); ui.inset(side, n ? n.offsetWidth + 12 : 0); }
    }
    document.body.classList.toggle('low-sky', gap < 150);
  }
  /** What a panel must have to show all down to its main buttons (p.fit gives their row), so that a card opens with them whole. They also stick to its lower edge, for when it is longer. */
  need(p) { const row = p.fit?.(); return row?.isConnected ? p.el.querySelector('header').offsetHeight + (row.dataset.end ||= this.end(row, p.body)) * 1 : 0; }
  end(row, body) { const pad = row.parentNode, was = row.style.position; row.style.position = 'static'; const y = row.getBoundingClientRect().bottom - pad.getBoundingClientRect().top; row.style.position = was; return Math.ceil(y); }
  /** The panel shows something else: measure again. */
  fit() { if (this.mode === 'sheet' && this.shown.length) this.layout(); }
  dragBar(bar) {
    let from = null;
    bar.addEventListener('pointerdown', e => {
      if (this.mode !== 'sheet' || e.target.closest('button')) return;
      from = { y: e.clientY, px: this.px, t: performance.now() }; bar.setPointerCapture(e.pointerId);
    });
    bar.addEventListener('pointermove', e => { if (from) { this.dragPx = clamp(from.px + from.y - e.clientY, 80, this.ctx.view.h - this.dock - 58); this.sheet.classList.add('held'); this.layout(); } });
    const end = e => {
      if (!from) return;
      const dy = from.y - e.clientY, room = this.ctx.view.h - this.dock, px = this.dragPx ?? from.px, quick = Math.abs(dy) > 24 && performance.now() - from.t < 260;
      const order = ['peek', 'half', 'full'], k = order.indexOf(this.size);
      from = null; this.dragPx = undefined; this.sheet.classList.remove('held');
      if (Math.abs(dy) < 5) this.size = this.size === 'full' ? 'half' : order[Math.min(2, k + 1)];
      else if (quick) { if (dy < 0 && k === 0) return this.close(this.shown.at(-1)); this.size = order[clamp(k + Math.sign(dy), 0, 2)]; }
      else if (px < room * .16) return this.close(this.shown.at(-1));
      else this.size = px < room * .42 ? 'peek' : px < room * .74 ? 'half' : 'full';
      this.layout();
    };
    bar.addEventListener('pointerup', end); bar.addEventListener('pointercancel', end);
  }
  dispose() { removeEventListener('keydown', this.key); this.off.forEach(f => f()); for (const p of this.panels.values()) p.el.remove(); this.sheet.remove(); }
}
