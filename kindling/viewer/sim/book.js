// Port of src/kindling/history/book.py: notes and frames of the compiled simulation -> cast, sites, peoples, designs,
// materials and events, with the texts and scores the recorder writes when `watcher` is not there. (With it, a recording also
// folds small events together and finds stories across seasons; a planet in the browser does neither.)
// tests/test_web.py feeds the same notes to both and compares the results.
import { Names } from './names.js';
import { describeAction, describeDesign, describeMaterial, finite, sig as r4, whole } from './words.js';

const r_ = (x, n = 4) => r4(x, n);
const slice = (v, r, w) => v.subarray(r * w, (r + 1) * w);
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;
const clip = (x, a, b) => Math.min(Math.max(x, a), b);
function nest(v, shape, n = 4) {
  if (shape.length <= 1) return Array.from(v, x => r_(x, n));
  const w = v.length / shape[0];
  return Array.from({ length: shape[0] }, (_, i) => nest(v.subarray(i * w, (i + 1) * w), shape.slice(1), n));
}
const LOW = { curious: 'incurious', bold: 'timid', greedy: 'generous', loyal: 'fickle', patient: 'restless', harsh: 'gentle', wander: 'rooted', teach: 'secretive' };
const HIGH = { wander: 'footloose', teach: 'a born teacher' };
export class Book {
  constructor(m, seed, { cap = 24 } = {}) {
    const L = m.layout;
    this.m = m; this.seed = seed; this.cap = cap; this.L = L; this.names = new Names(L.words, seed);
    this.YEAR = L.steps_per_year; this.SEASON = L.steps_per_frame;
    this.P = Object.fromEntries(L.names.props.map((n, i) => [n, i]));
    const B = L.book;
    this.weight = B.weight; this.WORTH = B.worth; this.MOVES = B.moves;
    this.group = Object.fromEntries(['person_site', 'roots', 'actor_b', 'design_person', 'design_site', 'site', 'nature'].map(k => [k, new Set(B[k])]));
    this.cast = new Map(); this.sites = new Map(); this.designs = new Map(); this.peoples = new Map();
    this.events = []; this.mats = []; this.waiting = [];
    this.deeds = new Map(); this.kinds = new Map(); this.made = new Map(); this.born_of = new Map(); this.rose = new Map();
    this.root2pid = new Map(); this.site2pid = new Map(); this.present = new Set(); this.steps_ended = new Map();
    this.dropped = 0;
    this.buried = new Set();                                // uids whose leader_dies has been told
  }

  // ---- look-ups ---------------------------------------------------------------------------------------------------
  person(uid) { return this.cast.get(uid)?.name ?? (uid >= 0 ? this.names.person(uid, 0) : 'nobody'); }
  site(uid) { return this.sites.get(uid)?.name ?? (uid < 0 ? 'the wilds' : this.names.site(uid, 0)); }
  design(i) { return this.designs.get(i)?.name ?? 'a forgotten machine'; }
  material(slot) { for (let i = this.mats.length; i--;) if (this.mats[i].slot === slot) return this.mats[i].name; return 'an unknown stuff'; }
  /** What a material is in a few words, without its invented name: 'tough cord', 'clean coal'. */
  plainStuff(slot) {
    if (slot >= 0 && slot < this.L.book.living.length) return this.L.book.living[slot];
    const t = (this.mats.findLast(m => m.slot === slot)?.text ?? '').split(' that ')[0].trim();
    return t.replace(/^a /, '').replace(/^an /, '') || 'an unknown stuff';
  }
  /** 'spun from fibre'; '' for what the ground gives. */
  madeFrom([a, b, p]) {
    const how = this.L.names.processes[p];
    return a < 0 || !how ? '' : `${this.L.book.made[how]} ${this.plainStuff(a)}` + (b >= 0 ? ` and ${this.plainStuff(b)}` : '');
  }
  people(root) { const p = this.root2pid.get(root); return p !== undefined ? this.peoples.get(p).name : `${this.person(root)}'s followers`; }
  year(step) { return `year ${Math.floor(step / this.YEAR) + 1}`; }

  // ---- facts ------------------------------------------------------------------------------------------------------
  addPerson(uid, born, mum, siteUid, folk, temper, step, live = true) {
    if (uid < 0) return;
    let c = this.cast.get(uid);
    if (!c || c.stub) {
      const old = c;                                        // a stub's name has been used already, so it stays
      c = { name: old?.name || this.names.person(uid, folk), born_step: born, died_step: null, mum, temper: Array.from(temper, t => r_(t, 3)), text: '',
        folk: r_(folk, 4), seen_step: c ? Math.min(step, c.seen_step) : step, site_uid: siteUid };
      if (old && 'people' in old) c.people = old.people;
      this.cast.set(uid, c);
    }
    if (!live && c.died_step === null) c.died_step = step;
  }
  stub(uid, folk, step) {
    if (uid >= 0 && !this.cast.has(uid)) this.cast.set(uid, { name: this.names.person(uid, folk), born_step: null, died_step: null, mum: -1,
      temper: new Array(this.L.names.temper.length).fill(0), text: '', folk: r_(folk), seen_step: step, site_uid: -1, stub: true });
  }
  addSite(uid, cell, founded, folk) {
    if (this.sites.has(uid)) return;
    // a place never takes the name of one where people still live
    const living = new Set([...this.sites.values()].filter(s => s.ended_step === null).map(s => s.name));
    this.sites.set(uid, { name: this.names.unused('site', uid, folk, living), cell, founded_step: founded, ended_step: null, folk: r_(folk) });
  }
  addDesign(r) {
    const f = k => this.m.f('notes.new.' + k), i = f('id')[r];
    if (i < 0 || this.designs.has(i)) return;
    const row = k => { const v = f(k); return finite(slice(v, r, v.length / v.shape[0]).slice()); }, one = k => finite([f(k)[r]])[0];
    const eff = row('prof.effect'), NP = f('prof.effect').shape[1], NE = f('prof.effect').shape[2];
    const power = row('prof.power'), fuel = row('prof.fuel'), temp = row('prof.temp'), crew = one('prof.crew'), life = one('prof.life'), burst = one('prof.burst');
    const p = Array.from(power, (x, k) => x + eff.subarray(k * NE, (k + 1) * NE).reduce((a, b) => a + b, 0) * 1e-6);
    const still = p[0], water = Math.max(p[1], p[2]), wind = Math.max(p[3], p[4]);
    const src = Math.max(water, wind) > 1.2 * still + 1e-9 ? (water >= wind ? 'river' : 'wind') : crew > 0 && still > 0 && fuel[0] <= 0 ? 'hand'
      : Math.max(...fuel) > 0 ? 'fire' : '';
    const maker = f('maker_uid')[r], step = f('step')[r], [name, what] = this.callIt(maker, src, eff, temp, NP, NE), part = row('design.part'), mass = row('prof.mass');
    this.designs.set(i, { id: i, name, text: describeDesign(part, { effect: eff, mass, temp, fuel, power, crew, life, burst, ok: f('prof.ok')[r] }, this.L), step,
      site_uid: f('site_uid')[r], maker_uid: maker, parent: Array.from(row('parent')).filter(x => x >= 0), part: Array.from(part),
      orient: Array.from(row('design.orient')), mat: Array.from(row('design.mat')), omega: Array.from(row('prof.omega'), x => r_(x, 3)),
      effect: nest(eff, [NP, NE]), temp: nest(temp, [NP]), fuel: nest(fuel, [NP]), crew: r_(crew), life: r_(life),
      burst: r_(burst), power: nest(power, [NP]), source: src, what,
      mass: Object.fromEntries(Array.from(mass, (x, m) => [m, r_(x, 3)]).filter(([m]) => mass[m] > 0)) });
  }
  /** [name, plain kind] of a machine: whose it is, what drives it, and the work it saves people the most of. */
  callIt(maker, src, eff, temp, NP, NE) {
    // a charge no hotter than an open fire melts nothing (economy.needs.melting)
    const smelt = this.L.names.effects.indexOf('smelt'), use = (p, e) => e !== smelt || temp[p] > this.L.book.open_fire ? eff[p * NE + e] : 0;
    const best = Array.from({ length: NE }, (_, e) => { let x = -Infinity; for (let p = 0; p < NP; p++) x = Math.max(x, use(p, e)); return x * this.WORTH[e]; });
    let e = 0;
    for (let k = 1; k < NE; k++) if (best[k] > best[e]) e = k;
    const what = `${src} ${best[e] > 0 ? this.L.book.makes[this.L.names.effects[e]] : 'contraption'}`.trim(), key = `${maker},${what}`, k = this.made.get(key) || 0, ORD = this.L.book.ordinal;
    this.made.set(key, k + 1);
    return [maker >= 0 ? `${this.person(maker)}'s ${k < ORD.length ? ORD[k] : `${k + 1}th `}${what}` : what, what];
  }
  setMats(frame) {
    const f = k => this.m.f('frame.mats.' + k), alive = f('alive'), NP = f('props').shape[1];
    for (let s = 0; s < alive.length; s++) {
      if (!alive[s]) continue;
      const p = finite(slice(f('props'), s, NP).slice()), props = Array.from(p, x => r_(x, 5)), src = Array.from(slice(f('src'), s, 3));
      let last = null;
      for (let i = this.mats.length; i-- && !last;) if (this.mats[i].slot === s) last = this.mats[i];
      if (last && String(last.props) === String(props) && String(last.src) === String(src)) continue;
      this.mats.push({ made: this.madeFrom(src), slot: s, alive_from_frame: frame, text: describeMaterial(p, this.L.names.props), props, src, found_step: f('found')[s],
        name: last ? last.name : s < 4 ? this.L.book.living[s] : this.names.mineral(s) });
    }
  }
  // ---- step notes: call after every m.x.step() or m.x.look() ----------------------------------------------------------
  /** acted: these come from a god action at this step, namely this one. */
  notes(acted = null) {
    const f = k => this.m.f('notes.' + k), step = f('step')[0], id = f('new.id');
    const wi = f('who.i'), wf = f('who.f'), live = f('who.live'), W = wf.shape[1];
    for (let r = 0; r < live.length; r++) {
      if (wi[r * 4] < 0) continue;
      this.addPerson(wi[r * 4], wi[r * 4 + 1], wi[r * 4 + 2], wi[r * 4 + 3], wf[r * W], wf.subarray(r * W + 1, (r + 1) * W), step, !!live[r]);
    }
    for (let r = 0; r < id.length; r++) if (id[r] >= 0) this.addDesign(r);
    const n = Math.min(f('n')[0], this.L.events_per_step);
    let rows = [];
    for (let r = 0; r < n; r++) { const e = this.event(step, f('kind')[r], f('cell')[r], f('a')[r], f('b')[r], f('mag')[r], acted); if (e) rows.push(e); }
    // events of one week are told causes first, whatever order the systems emitted them in
    const rank = e => this.L.book.within_week[e.kind] ?? 1;
    rows.sort((x, y) => rank(x) - rank(y));
    rows = rows.filter(e => !(e.kind === 'leader_dies' && this.buried.has(e.a)));      // a god's strike is noticed by `lead` a week later
    for (const e of rows) if (e.kind === 'leader_dies') this.buried.add(e.a);
    rows.forEach((e, k) => {
      if (acted && k && rows[0].kind === 'god_act') e.from = [rows[0]];
      else if (e.kind === 'quake' && e.a >= 0) { const source = rows.filter(q => q.kind === 'quake' && q.a < 0); e.from = source.length === 1 ? source : []; }
      if (e.kind === 'god_act' && acted) {
        e.said = describeAction(acted);
        if (['strike', 'inspire', 'move'].includes(acted.type) && e.b >= 0) e.uid = e.b;
        else if (acted.type === 'gift') e.design = Array.from(id).find(i => i >= 0 && i % this.L.cfg.max_designs === e.b) ?? -1;
      }
    });
    this.waiting.push(...rows);
  }
  event(step, k, cell, a, b, mag, acted) {
    const kind = this.L.names.events[k], G = this.group;
    if (!(k > 0) || !kind) return null;
    const e = { id: -1, step, frame: 0, kind, cell, a, b, mag: r_(mag, 3), score: 0, title: '', text: '', uid: -1, design: -1, site_uid: -1, causes: [] };
    if (G.person_site.has(kind)) { e.uid = a; e.site_uid = b; }
    else if (G.roots.has(kind)) e.uid = G.actor_b.has(kind) ? b : a;
    else if (G.design_person.has(kind)) { e.design = a; e.uid = b; e.site_uid = this.designs.has(a) && kind !== 'knowhow_lost' ? this.designs.get(a).site_uid : -1; }
    else if (G.design_site.has(kind)) { e.design = a; e.site_uid = b; }
    else if (kind === 'new_material') e.site_uid = b;
    else if (G.site.has(kind)) e.site_uid = a;
    else if (kind === 'trade_opened') { e.site_uid = a; e.site2_uid = b; }
    else if (G.nature.has(kind)) e.site_uid = a;
    if (kind === 'site_abandoned') this.steps_ended.set(a, step);
    if (acted) e.act = true;
    return e;
  }

  // ---- frames: call after m.x.frame() ---------------------------------------------------------------------------------
  frame(i, step0) {
    const f = k => this.m.f('frame.' + k), step = f('step')[0];
    const sites = f('sites'), ns = f('n_sites')[0], SW = sites.shape[1], cast = f('cast'), nc = f('n_cast')[0], CW = cast.shape[1];
    const ci = f('cast_i'), cf = f('cast_f'), TW = cf.shape[1], deaths = f('deaths'), founded = f('founded');
    this.setMats(i);
    for (let r = 0; r < nc; r++) {
      const u = cast[r * CW], su = Math.trunc(cast[r * CW + 2]), c = this.cast.get(u);
      if (!c || c.stub) this.addPerson(u, ci[r * 2], ci[r * 2 + 1], su, cast[r * CW + 7], slice(cf, r, TW), step);
      else if (c.site_uid !== su) c.site_uid = su;
    }
    for (let r = 0; r < deaths.length; r += 2) {
      const c = deaths[r] >= 0 && this.cast.get(deaths[r]);
      if (c && c.died_step === null) c.died_step = deaths[r + 1];
    }
    const here = new Set();
    for (let r = 0; r < ns; r++) {
      const s = slice(sites, r, SW), u = s[0];
      here.add(u);
      if (!this.sites.has(u)) this.addSite(u, s[1], founded[r], s[3]);
      for (const p of [s[4], s[5]]) this.stub(p, s[3], step);
    }
    for (const u of this.present) if (!here.has(u)) {
      const s = this.sites.get(u);
      if (s.ended_step === null) { s.ended_step = this.steps_ended.get(u) ?? step; this.steps_ended.delete(u); }
    }
    this.present = here;
    this.allegiance(sites, ns, SW, step);
    this.publish(i, step0);
  }
  allegiance(rows, n, W, step) {
    const tops = new Map();
    for (let r = 0; r < n; r++) {
      const s = slice(rows, r, W);
      if (s[4] >= 0) { if (!tops.has(s[4])) tops.set(s[4], []); tops.get(s[4]).push([s[0], s[2], s[3]]); }
    }
    const old = this.root2pid, now = new Map();
    for (const t of tops.keys()) if (old.has(t)) now.set(t, old.get(t));
    const taken = new Set(now.values()), size = t => tops.get(t).reduce((a, x) => a + x[1], 0);
    const fresh = [...tops.keys()].filter(t => !now.has(t)).sort((a, b) => size(b) - size(a) || a - b);
    for (const t of fresh) {
      const tally = new Map();
      for (const [u, pop] of tops.get(t)) if (this.site2pid.has(u)) { const p = this.site2pid.get(u); tally.set(p, (tally.get(p) || 0) + pop + 1); }
      const heirs = [...tally].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
      let heir = heirs.find(([p]) => !taken.has(p))?.[0];
      if (heir === undefined) {
        const folk = tops.get(t).reduce((a, z) => z[1] > a[1] ? z : a)[2];
        heir = this.peoples.has(t) ? Math.max(...this.peoples.keys()) + (1 << 24) : t;
        const from = [...tally].reduce((a, z) => !a || z[1] > a[1] ? z : a, null);
        const used = new Set([...this.peoples.values()].map(p => p.name));
        this.peoples.set(heir, { name: this.names.unused('people', heir, folk, used), folk: r_(folk), founded_step: step, ended_step: null, roots: [], from: from ? from[0] : null });
      }
      this.peoples.get(heir).roots.push([step, t]);
      taken.add(heir); now.set(t, heir);
      if (this.cast.has(t)) this.cast.get(t).people = this.peoples.get(heir).name;
    }
    for (const [p, v] of this.peoples) v.ended_step = taken.has(p) ? null : v.ended_step || step;
    const held = new Set(now.values()), next = new Map();
    for (const [t, p] of old) if (!now.has(t) && this.peoples.has(p) && !held.has(p)) next.set(t, p);
    for (const [t, p] of now) next.set(t, p);
    this.root2pid = next;
    this.site2pid = new Map();
    for (const [t, ss] of tops) for (const [u] of ss) this.site2pid.set(u, now.get(t));
  }

  // ---- events -----------------------------------------------------------------------------------------------------------
  publish(f, step0) {
    let W = this.waiting;
    const before = new Map(this.kinds), count = e => this.kinds.set(e.kind, (this.kinds.get(e.kind) || 0) + 1);      // only kept events count in the end
    for (const e of W) { count(e); e.score = r_(this.weight[e.kind] * (.4 + .6 * clip(e.mag, 0, 1)) / (1 + .25 * Math.log(this.kinds.get(e.kind))), 3); }
    this.kinds = before;
    for (const e of W) {
      if (e.site_uid < 0 && this.cast.has(e.uid)) e.site_uid = this.cast.get(e.uid).site_uid;
      this.introduce(e);
      [e.title, e.text] = this.word(e);
    }
    if (W.length > this.cap) {
      const keep = new Set(W.map((_, i) => i).sort((a, b) => W[b].score - W[a].score || a - b).slice(0, this.cap));
      const kept = W.filter((e, i) => keep.has(i) || e.kind === 'first_of_kind');
      this.dropped += W.length - kept.length;
      W = kept;
    }
    for (const e of W) {
      e.id = this.events.length;
      count(e);
      e.frame = Math.min(f, Math.ceil((e.step - step0) / this.SEASON) + (e.act ? 1 : 0));
      e.causes = [...new Set([...e.causes, ...(e.from ?? []).map(q => q.id), ...this.lineage(e)])].filter(c => c >= 0 && c < e.id).sort((a, b) => a - b);
      delete e.from; delete e.said;
      this.events.push(e);
      this.remember(e);
    }
    this.waiting = [];
  }
  /** Nobody and nowhere is named without an entry: a place can be founded and given up between two frames, and a person can be
   *  gone from the tables before anyone looked. */
  introduce(e) {
    for (const u of [e.site_uid, e.site2_uid ?? -1]) if (u >= 0 && !this.sites.has(u)) {
      this.addSite(u, e.cell, e.kind === 'site_founded' || e.kind === 'first_people' ? e.step : e.step - 1, 0);
      this.sites.get(u).ended_step = this.steps_ended.get(u) ?? e.step;
      this.steps_ended.delete(u);
    }
    for (const u of this.group.roots.has(e.kind) ? [e.uid, e.b, e.a] : [e.uid]) this.stub(u, 0, e.step);
  }
  lineage(e) {
    const k = e.kind, d = e.design, B = this.born_of;
    if (k === 'invention' || k === 'first_of_kind') return (this.designs.get(d)?.parent || []).filter(p => B.has(p)).map(p => B.get(p));
    if (d >= 0) return B.has(d) ? [B.get(d)] : [];
    if (k === 'leader_dies') return this.rose.has(e.uid) ? [this.rose.get(e.uid)] : [];
    return [];
  }
  remember(e) {
    const k = e.kind, u = e.uid, d = e.design;
    if ((k === 'invention' || k === 'first_of_kind' || (k === 'god_act' && d >= 0)) && !this.born_of.has(d)) this.born_of.set(d, e.id);
    if (k === 'leader_rises') this.rose.set(u, e.id);
    let a = this.designs.get(d)?.what || 'machine';
    a = `a${'aeiou'.includes(a[0]) ? 'n' : ''} ${a}`;
    const what = { invention: () => `worked out ${a}`, first_of_kind: () => `worked out ${a}, the first of its kind`,
      leader_rises: () => `rose to lead ${this.site(e.site_uid)}`, split: () => this.MOVES[0], merge: () => this.MOVES[1], raid: () => 'led a raid',
      conquest: () => 'brought another place under their people', knowhow_lost: () => `was the last to understand ${this.own(u, d)}` }[k];
    if (u >= 0 && what) { if (!this.deeds.has(u)) this.deeds.set(u, []); this.deeds.get(u).push([this.weight[k], e.step, what()]); }
  }
  own(u, d) { const n = this.design(d), me = this.person(u) + "'s "; return n.startsWith(me) ? 'their ' + n.slice(me.length) : n; }

  word(e) {
    const k = e.kind, who = this.person(e.uid), where = this.site(e.site_uid), what = this.design(e.design);
    const share = `${whole(100 * clip(e.mag, 0, 1))}%`, G = this.group;
    const other = G.roots.has(k) ? this.people(G.actor_b.has(k) ? e.a : e.b) : '', us = G.roots.has(k) ? this.people(e.uid) : '';
    let t = ({ first_people: () => [`First people at ${where}`, `People settle ${where}.`],
      site_founded: () => [`${where} founded`, `People leave home and settle ${where}.`],
      site_abandoned: () => [`${where} abandoned`, `Nobody lives at ${where} any more.`],
      invention: () => [`${who} makes ${this.own(e.uid, e.design)}`, `At ${where}, ${who} works out ${this.own(e.uid, e.design)}.`],
      first_of_kind: () => [`New kind of machine: ${what}`, `At ${where}, ${who} makes a machine unlike any before it.`],
      machine_built: () => [`${where} builds ${what}`, `${what} goes to work at ${where}.`],
      machine_burst: () => [`${what} bursts at ${where}`, `${what} fails violently at ${where}.`],
      machine_worn_out: () => [`${what} wears out`, `The last of ${what} at ${where} is worn out.`],
      knowhow_lost: () => [`${what} forgotten`, `${who} was the last who understood ${what}.`],
      famine: () => [`Famine at ${where}`, `Hunger kills ${share} of ${where}.`],
      cold_deaths: () => [`Killing cold at ${where}`, `Cold kills ${share} of ${where}.`],
      epidemic: () => [`Sickness at ${where}`, `Sickness spreads through ${where}.`],
      leader_rises: () => [`${who} leads ${where}`, `${who} now has the most say at ${where}.`],
      leader_dies: () => [`${who} dies`, `${who}, who led ${where}, is dead.`],
      split: () => [`${who} breaks away`, `${who} and those who follow them leave ${other}.`],
      merge: () => [`${who} joins ${other}`, `${who} brings their followers into ${other}.`],
      raid: () => [`${us} raid ${other}`, `${who} sends fighters against ${other}.`],
      conquest: () => [`${us} take over from ${other}`, `A place that followed ${other} now follows ${who}.`],
      mine_dry: () => [`${where} runs out of ore`, `The ore in reach of ${where} is spent.`],
      trade_opened: () => [`${where} trades with ${this.site(e.b)}`, `Goods start to move between ${where} and ${this.site(e.b)}.`],
      new_material: () => [`New material: ${this.material(e.a)}`, `${where} makes ${this.material(e.a)} for the first time.`],
      pop_record: () => [`${where} has never been larger`, `${where} grows to its largest yet.`],
      collapse: () => [`${where} collapses`, `${where} falls apart.`],
      god_act: () => ['A hand from outside', e.said || 'Something changed that no cause on this planet explains.'] }[k])?.();
    if (!t || k === 'god_act') {
      const near = e.site_uid >= 0 && G.nature.has(k) ? `damages ${where}` : this.near(e.cell, e.step);
      const word = { freeze: 'hard freeze', fire: 'wildfire', quake: 'earthquake', meteor: 'meteor strike' }[k] || k;
      t = t ? [`${t[0]} ${near}`, t[1]] : [`${word} ${near}`, `${word} ${near}.`];
      if (k === 'god_act' && e.uid >= 0) t = [`A hand from outside reaches ${who}`, `${t[1]} It was ${who} of ${where}.`];
      else if (k === 'god_act' && e.cell < 0) t = ['A hand from outside', t[1]];
    }
    return [cap(t[0]), `${cap(this.year(e.step))}. ${cap(t[1])}`];
  }
  /** Where on the map, in terms of the closest living place that stood in that week. */
  near(cell, step) {
    if (cell < 0 || !this.present.size) return 'in the wilds';
    const X = this.xyz();
    let u = -1, best = -Infinity;
    for (const s of [...this.present].sort((a, b) => a - b)) {
      const { cell: c, founded_step } = this.sites.get(s);
      if (founded_step > step) continue;
      const d = X[c * 3] * X[cell * 3] + X[c * 3 + 1] * X[cell * 3 + 1] + X[c * 3 + 2] * X[cell * 3 + 2];
      if (d > best) { best = d; u = s; }
    }
    if (u < 0) return 'in the wilds';
    const km = Math.acos(clip(best, -1, 1)) * this.L.radius_km;
    return km < 15 ? `at ${this.site(u)}` : km < 60 ? `near ${this.site(u)}` : `${Number(whole(km / 10)) * 10} km from ${this.site(u)}`;
  }
  xyz() { return this.m.f('grid.xyz'); }

  life(uid) {
    const c = this.cast.get(uid);
    if (c.stub) return 'Known only by name.';
    const t = c.temper, T = this.L.names.temper;
    const words = t.map((_, i) => i).sort((a, b) => Math.abs(t[b]) - Math.abs(t[a])).slice(0, 2).filter(i => Math.abs(t[i]) > .25)
      .map(i => t[i] > 0 ? HIGH[T[i]] || T[i] : LOW[T[i]]);
    const out = words.length ? [cap(words.join(' and ')) + '.'] : [];
    if (c.mum >= 0 && this.cast.has(c.mum)) out.push(`Child of ${this.person(c.mum)}.`);
    let deeds = this.deeds.get(uid) || [];
    const M = this.MOVES, moves = deeds.filter(d => M.includes(d[2])).map(d => d[1]);
    if (moves.length > 2) deeds = deeds.filter(d => !M.includes(d[2]));
    const best = [...deeds].sort((a, b) => b[0] - a[0]).slice(0, 4).sort((a, b) => a[1] - b[1]).filter((d, n, all) => !n || d[2] !== all[n - 1][2]);
    best.forEach(([, s, x], n) => {
      const verb = ['rose to lead ', 'worked out '].find(v => n && x.startsWith(v) && best[n - 1][2].startsWith(v));
      if (verb) out.push(`${out.pop().slice(0, -1)}, then ${x.slice(verb.length)} in ${this.year(s)}.`);
      else out.push(`${cap(x)} in ${this.year(s)}.`);
    });
    if (moves.length > 2) {
      const a = this.year(Math.min(...moves)), z = this.year(Math.max(...moves));
      out.push(`Changed sides ${moves.length} times, ` + (a === z ? `all in ${a}.` : `from ${a} to ${z}.`));
    }
    if (c.died_step !== null) out.push(`Died in ${this.year(c.died_step)}, aged ${Math.floor(Math.max(0, c.died_step - c.born_step) / this.YEAR)}.`);
    return out.join(' ');
  }

  // ---- as files ------------------------------------------------------------------------------------------------------------
  table(name) {
    if (name === 'events') return this.events;
    if (name === 'designs') return [...this.designs.values()].sort((a, b) => a.id - b.id);
    if (name === 'cast') return Object.fromEntries([...this.cast].map(([u, c]) => [u, { ...c, text: this.life(u) }]));
    if (name === 'sites' || name === 'peoples') return Object.fromEntries(this[name]);
    if (name === 'why') return {};
    return null;
  }

  /** The book as it stood at frame f (step `step`), before any god action there. Same cuts as `Book.load`. */
  rewind(f, step, siteRows, W) {
    const past = s => s !== null && s <= step ? s : null, old = this.peoples;
    for (const [u, c] of this.cast) if (c.seen_step > step) this.cast.delete(u); else { c.died_step = past(c.died_step); delete c.people; }
    for (const [u, s] of this.sites) if (s.founded_step > step) this.sites.delete(u); else s.ended_step = past(s.ended_step);
    this.made.clear();
    for (const [i, d] of this.designs) if (d.step > step) this.designs.delete(i);
    for (const d of this.table('designs')) { const k = `${d.maker_uid},${d.what}`; this.made.set(k, (this.made.get(k) || 0) + 1); }
    this.peoples = new Map();
    for (const [p, v] of old) if (v.founded_step <= step) {
      this.peoples.set(p, { ...v, ended_step: past(v.ended_step), roots: v.roots.filter(r => r[0] <= step) });
    }
    const led = [...this.peoples].flatMap(([p, v]) => v.roots.map(([s, t]) => [s, t, p])).sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    for (const [, t, p] of led) if (this.cast.has(t)) this.cast.get(t).people = this.peoples.get(p).name;
    const events = this.events.filter(e => e.step < step || (e.step === step && !e.act));
    this.events = []; this.deeds.clear(); this.kinds.clear(); this.born_of.clear(); this.rose.clear(); this.steps_ended.clear(); this.buried.clear(); this.waiting = [];
    for (const e of events) {
      this.events.push(e); this.kinds.set(e.kind, (this.kinds.get(e.kind) || 0) + 1); this.remember(e);
      if (e.kind === 'site_abandoned') this.steps_ended.set(e.a, e.step);
      if (e.kind === 'leader_dies') this.buried.add(e.a);
    }
    this.mats = this.mats.filter(m => m.alive_from_frame <= f);
    const rows = Array.from({ length: siteRows.length / W }, (_, r) => slice(siteRows, r, W));
    this.present = new Set(rows.map(r => r[0]));
    const tops = new Set(rows.map(r => r[4]).filter(x => x >= 0)), latest = new Map();
    for (const [p, v] of this.peoples) for (const [s, t] of v.roots) { const l = latest.get(t); if (!l || s > l[0] || (s === l[0] && p >= l[1])) latest.set(t, [s, p]); }
    this.root2pid = new Map();
    for (const [t, [, p]] of latest) { const v = this.peoples.get(p); if (tops.has(t) || (v.ended_step !== null && v.roots.at(-1)[1] === t)) this.root2pid.set(t, p); }
    this.site2pid = new Map();
    for (const r of rows) if (this.root2pid.has(r[4])) this.site2pid.set(r[0], this.root2pid.get(r[4]));
  }
}
