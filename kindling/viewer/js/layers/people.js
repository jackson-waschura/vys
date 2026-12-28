// The people of the nearest settlement, walking between home and work.
//
// Everyone the recording knows by name who lives here is shown first, doing the job recorded for them; the rest are
// anonymous neighbours, up to the size of the town, as many on every device. The recording says who, what and how
// well, not where within the town: homes, paths and the hour's rhythm are filled in here.
//
// They keep to the ground, or to the deck of a bridge: every way they go is worked out beforehand (machine/site.js), along the
// streets, round houses and machines, and down the ladder to those who work in a dock. Who cannot get there does not set out.
//
// Tapping someone known emits select {kind: 'person'}; tapping a neighbour selects the settlement.
import * as THREE from 'three';
import { M } from '../grid.js';
import { Crowd } from '../machine/crowd.js';
import { figures } from '../machine/build.js';
import { MOVES, POSE, wear } from '../machine/folk.js';
import { hash } from '../machine/kit.js';
import { posts, hold, need } from '../machine/crew.js';
import { stair } from '../machine/pit.js';
import { homes as households } from '../town.js';

/** Math.hypot, but quick and without leaving anything behind for the garbage collector. */
const span3 = (x, y, z = 0) => Math.sqrt(x * x + y * y + z * z);

const MOST = 120, APART = .8, NAMES = [4, 6, 7, 8], OUT = 420, SEEN = [1.5, 2.6];     // figures; metres they keep from each other when they stand; labels; metres; px a person is tall when they begin to show, and are all there
const JOB = ['rest', 'farm', 'forage', 'wood', 'mine', 'haul', 'build', 'work', 'invent', 'fight'];
const TOOL = { rest: 'stool', farm: 'hoe', forage: 'basket', wood: 'axe', mine: 'pick', haul: 'sack', build: 'mallet', work: null, invent: 'board', fight: 'spear' };
const ACT = { farm: 'hoe', forage: 'gather', wood: 'chop', mine: 'pick', build: 'mallet', invent: 'think', fight: 'guard', lead: 'lead' };
const HATS = { farm: 'straw', forage: 'hood', wood: 'cap', mine: 'cap', haul: null, build: 'cap', work: null, fight: 'cap' };
const SPREAD = ['farm', 'haul', 'work', 'rest', 'build', 'forage', 'work', 'haul', 'wood', 'farm', 'mine', 'rest'];
const cl = (x, a, b) => Math.min(b, Math.max(a, x)), wrap = a => a - Math.PI * 2 * Math.round(a / (Math.PI * 2));

export function create(ctx) {
  const { data, bus, rig, view } = ctx, P = data.P, S = data.S;
  let crowd = null, yard = null, folk = [], epoch = -1, uid = -1, plan = null, homes = [], seats = [], fields = [], tick = 0, site = null, walls = [], budget = 0, masked = null, chosen = -1, frameRef = null, head = -1, leader = null;
  let shapes = null, fresh = false; const model = () => figures().then(f => { shapes = f; });          // takes a quarter of a second on a phone, so not here and not when the first town comes near
  const v = new THREE.Vector3();
  const names = document.createElement('div'); names.className = 'yard-names'; names.setAttribute('aria-hidden', 'true');
  names.style.cssText = 'position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:0;contain:strict'; (document.querySelector('#view')?.parentNode || document.body).insertBefore(names, document.querySelector('#view')?.nextSibling || null);
  const tags = Array.from({ length: 9 }, () => { const e = document.createElement('div'); e.style.cssText = 'position:absolute;left:0;top:0;display:none;white-space:nowrap;font:500 15px/1.2 var(--serif,serif);color:var(--on-night,#efe7d6);text-shadow:0 0 1px #14202c,0 1px 2px #14202c,0 0 5px #14202ce0,0 0 10px #14202cb0;will-change:transform'; names.append(e); return { e, who: -1, w: 0 }; });

  // ---- where things are in the yard frame ---------------------------------------------------------------------------
  function survey(W) {
    const town = ctx.region?.town(uid), pop = view.a.sites.at(view.a.sites.find(uid), S.pop) || 30; site = W.site; plan = site.plan; homes = []; fields = []; seats = [];
    site.counts = plan ? town?.counts || [households(pop), pop / 60, 9, 9, 9, 9, pop / 4, 3] : null;
    const boxes = W.machines.map(m => {
      const c = m.m.core, d = m.dock, a = d ? d.xs - d.flare : c.lo[0], b = d ? d.xe + d.flare : c.hi[0], e = d ? Math.min(-d.back * d.s, d.out * d.s) : c.lo[2], f = d ? Math.max(-d.back * d.s, d.out * d.s) : c.hi[2], x = (a + b) / 2, z = (e + f) / 2; return m.box = { x: m.x + m.c * x + m.s * z, z: m.z + m.c * z - m.s * x, c: m.c, s: m.s, u: (b - a) / 2 + (d ? .2 : .15), v: (f - e) / 2 + (d ? .2 : .15), m };
    });
    walls = site.walls(boxes);
    const hearth = plan?.hearth || { x: 0, z: 0 };
    if (plan) {
      for (const b of site.solid()) if (b.cat === 0 && b.door && /hut|gable|hip|hall/.test(b.kind) && site.counts[0] > b.index) { const o = site.clear([b.ox + b.s * b.door, b.oz + b.c * b.door], walls, .3); homes.push({ x: o[0], z: o[1], n: b.index }); }
      for (const p of plan.paint) if ((p[0] === 'field' || p[0] === 2) && site.counts[6] > p[7]) fields.push({ x: p[1], z: p[2], yaw: p[3], l: p[4], w: p[5], n: p[7] });
    }
    if (!homes.length) for (let i = 0; homes.length < 24 && i < 200; i++) { const t = i * 2.4, r = 20 + i * 1.1, x = Math.cos(t) * r, z = Math.sin(t) * r; if (site.dry(hearth.x, hearth.z, x, z, 3)) homes.push({ x, z, n: 0 }); }
    W.machines.forEach((m, mi) => { for (const { s, spot } of posts(m.m, m.dock)) { const [x, z] = turn(m, spot[0], spot[1], [0, 0]); seats.push({ m, s, who: null, spot, x, z, rank: need(s) + mi * .3 }); } });
    seats.sort((a, b) => a.rank - b.rank);
  }
  const turn = (m, x, z, o) => { o[0] = m.x + m.c * x + m.s * z; o[1] = m.z + m.c * z - m.s * x; return o; };
  // ---- who ------------------------------------------------------------------------------------------------------------
  function person(id, i) {
    const s = id >= 0 ? id : i * 131 + uid * 17 + 5, h = hash(s, 1);
    return { id, i, seed: h, job: 'rest', health: 1, age: 18 + hash(s, 2) * 48, folk: 0, fame: 0, rank: 0, chief: false, x: 0, z: 0, y: 0, yaw: hash(s, 3) * 6.3, v: 0, phase: h * 7, act: 'stand', was: 'stand', since: 9, goal: { x: 0, z: 0, yaw: null, act: 'stand' }, until: 0, turn: 0, home: null, seat: null, place: 0, bits: 0, size: 1, old: new Float32Array(POSE), hidden: false, boss: -1, stuck: 0, fresh: true, pop: 1, a: new Float32Array(9), there: 0, path: null, leg: 0, from: [0, 0, null], dock: null, sat: null, lost: 0, floor: 0, again: 0 };
  }
  /** Match the cast to the recording's frame; keep walkers who are still here. */
  function roll(W, now0 = false) {
    const f = view.a, t = f.people, r = f.sites.find(uid); if (r < 0) return; frameRef = f;
    const pop = f.sites.at(r, S.pop), hue = f.sites.at(r, S.folk), warm = f.sites.at(r, S.warm), fed = f.sites.at(r, S.fed), most = Math.min(MOST, Math.ceil(pop)); head = f.sites.at(r, S.head_uid);
    const have = new Map(folk.filter(p => p.id >= 0).map(p => [p.id, p])), next = [];
    for (let k = 0; k < t.n && next.length < most * .7; k++) if (t.at(k, P.site_uid) === uid) next.push(k);
    const cast = next.map(k => { const id = t.at(k, P.uid), p = have.get(id) || person(id, 0); p.job = JOB[t.at(k, P.job)] || 'rest'; p.health = cl(t.at(k, P.health), 0, 1); p.age = t.at(k, P.age_years); p.folk = t.at(k, P.folk); p.rank = t.at(k, P.rank); p.boss = t.at(k, P.leader_uid); p.fame = t.at(k, P.fame); return p; });
    let chief = cast.find(p => p.id === head); if (!chief) chief = cast.reduce((a, b) => b.rank > (a?.rank ?? 2) ? b : a, null);
    for (const p of cast) p.chief = p === chief; leader = chief || null;
    const anon = folk.filter(p => p.id < 0);
    for (let i = 0; cast.length < most; i++) { const p = anon[i] || person(-1, i); p.job = SPREAD[i % SPREAD.length]; p.folk = hue; p.health = cl(.35 + .35 * fed + .3 * warm, .2, 1); cast.push(p); }
    for (const s of seats) if (s.who && !cast.includes(s.who)) s.who = null;
    folk = cast; folk.forEach((p, i) => { p.row = i; p.home = p.home || homes[Math.floor(p.seed * homes.length)] || { x: 0, z: 0 }; clothe(p); });
    // hands for the machines: those recorded as workers first, then neighbours
    const free = folk.filter(p => !p.seat && !p.chief && (p.job === 'work' || p.id < 0)); for (const s of seats) if (!s.who && free.length) { const p = free.shift(); s.who = p; p.seat = s; p.job = p.id < 0 ? 'work' : p.job; if (p.id < 0) clothe(p); p.until = 0; if (now0) p.fresh = true; }
    crowd.dirty = true;
  }
  function clothe(p) {
    const h = hash(p.id >= 0 ? p.id : p.i, 21), old = p.age > 58, w = p.chief ? ['cloak', 'tall'] : [], hat = p.chief ? null : p.job === 'work' ? (h < .3 ? 'cap' : null) : h < .75 ? HATS[p.job] : null;
    if (hat) w.push(hat); else if (!p.chief) w.push('crown');
    if (!hat && !p.chief && h > .45 && h < .75) w.push('bun'); if (h > .74 && p.age > 22) w.push('beard');
    if (p.job === 'work' || p.job === 'build') w.push('apron'); if (p.job === 'fight') w.push('shield');
    p.base = wear(...w); p.size = (p.age < 16 ? .55 + p.age * .026 : .95 + .09 * hash(p.i + p.id, 22)) * (old ? .96 : 1); p.dress = true;
  }

  // ---- what next --------------------------------------------------------------------------------------------------------
  const spot = [0, 0];
  function plot(list, p, k) { let best = null, bd = 1e9; for (let i = 0; i < Math.min(list.length, 60); i++) { const f = list[i], d = span3(f.x - p.x, f.z - p.z) + hash(i, Math.floor(p.seed * 999), k) * 60; if (d < bd) { bd = d; best = f; } } return best; }
  function decide(p, W, now) {
    const h = view.hour, up = 5.6 + p.seed * 1.5, down = 18.2 + (p.seed * 7 % 1) * 1.8, bed = down + 1.2 + (p.seed * 13 % 1) * 1.6, g = p.goal, k = ++p.turn; g.yaw = null; g.machine = null;
    const night = h < up || h > bed, hx = plan?.hearth.x ?? 0, hz = plan?.hearth.z ?? 0, tool = TOOL[p.job];
    p.hold = p.chief ? ['banner'] : [];
    if (night && !(p.job === 'fight' && p.seed > .5)) { g.x = p.home.x; g.z = p.home.z; g.act = 'home'; p.until = now + 8; return; }
    if (p.chief) {
      const m = W.machines.length && k % 3 ? W.machines[k % W.machines.length] : null;
      if (m) by(m, k * 1.9 + p.seed * 6, 1.9, g); else { const a = k * 2.1; g.x = hx + Math.sin(a) * 6; g.z = hz + Math.cos(a) * 6; }
      g.act = 'lead'; p.until = now + 16 + p.seed * 14; settle(g, p); return;
    }
    // whoever follows the leader of this place spends part of the day with them: listening at the hearth, or walking the works behind them
    if (leader && h <= down && !(p.seat && !p.seat.s) && (p.boss === leader.id && !p.seat && hash(k, Math.floor(p.seed * 9999), 3) < .4 || p.id < 0 && !p.seat && hash(k, Math.floor(p.seed * 9999), 3) < .07)) {
      const c = leader.goal, ring = attend(p), a = (c.yaw ?? leader.yaw) + (ring.a - .5) * 3.6, r = 1.9 + ring.r;
      g.x = c.x + Math.sin(a) * r; g.z = c.z + Math.cos(a) * r; g.yaw = Math.atan2(c.x - g.x, c.z - g.z); g.act = 'stand'; p.hold = []; p.until = Math.max(now + 6, leader.until + p.seed * 3); settle(g, p); return;
    }
    if (h > down || p.job === 'rest' && k % 4) {                                                // sits by the hearth
      const a = p.seed * 6.283 + k * .3, r = 4.6 + (p.seed * 11 % 1) * 5; g.x = hx + Math.sin(a) * r; g.z = hz + Math.cos(a) * r; g.yaw = a + Math.PI; g.act = p.seed > .35 ? 'rest' : 'stand'; p.hold = g.act === 'rest' ? ['stool'] : []; p.until = now + 20 + p.seed * 20; settle(g, p); return;
    }
    if (p.seat) { const q = p.seat, s = turn(q.m, q.spot[0], q.spot[1], spot); g.x = s[0]; g.z = s[1]; g.machine = q.m; g.act = 'seat'; g.yaw = Math.atan2(q.m.c * q.spot[2] + q.m.s * q.spot[3], q.m.c * q.spot[3] - q.m.s * q.spot[2]); p.hold = q.s.kind === 'stoke' ? ['shovel'] : []; p.until = now + 60; return; }
    if (tool) p.hold = [tool]; g.act = ACT[p.job] || 'stand';
    const j = hash(k, Math.floor(p.seed * 9999)), j2 = hash(k + 7, Math.floor(p.seed * 9999));
    const f0 = p.job === 'farm' && fields.length ? plot(fields, p, 0) : null, close = f0 && (p.id >= 0 || span3(f0.x - p.x, f0.z - p.z) < 70);
    if (close) { const f = f0, c = Math.cos(f.yaw), s = Math.sin(f.yaw), u = (j - .5) * f.l * .8, w = (j2 - .5) * f.w * .6; g.x = f.x + c * u + s * w; g.z = f.z - s * u + c * w; p.until = now + 14 + j * 20; }
    else if (p.job === 'haul' || p.job === 'farm') { const m = W.machines.reduce((a, b) => !a || span3(b.cx - p.x, b.cz - p.z) + 30 * hash(k >> 1, b.row, p.i) < span3(a.cx - p.x, a.cz - p.z) + 30 * hash(k >> 1, a.row, p.i) ? b : a, null); g.act = 'stand'; if (k % 2 && m) { by(m, j * 6.3, 1.2, g); p.hold = ['sack']; } else { const q = plot(homes, p, k), a = j2 * 6.3; g.x = q.x + Math.sin(a) * 1.6 * (1 + p.seed); g.z = q.z + Math.cos(a) * 1.6 * (1 + p.seed); p.hold = p.seed > .55 ? ['basket'] : []; } p.until = now + 2 + j * 2; }
    else if (p.job === 'invent' && W.machines.length) { const m = W.machines[(k + Math.floor(p.seed * 9)) % W.machines.length], a = j * 6.3; by(m, a, 1.8, g); p.hold = ['board', 'stool']; p.until = now + 26; }
    else if (p.job === 'mine' && plan?.pit) { const a = j * 6.3, r = 10 + 26 * j2; g.x = plan.pit.x + Math.sin(a) * r; g.z = plan.pit.z + Math.cos(a) * r; p.until = now + 22; }
    else if (p.job === 'fight') { const a = j * 6.3, r = 14 + 14 * j2; g.x = hx + Math.sin(a) * r; g.z = hz + Math.cos(a) * r; g.yaw = a; p.until = now + 14 + 12 * j; }
    else { const q = plot(homes, p, k), a = j * 6.3; g.x = q.x + Math.sin(a) * (2 + 5 * j2); g.z = q.z + Math.cos(a) * (2 + 5 * j2); p.until = now + 12 + 16 * j; if (p.job === 'rest') { g.act = 'stand'; p.hold = []; } }
    settle(g, p);
  }
  /** A place to look on from: round a machine, or at the edge of its dock. */
  function by(m, a, gap, g) {
    if (m.dock) { const d = m.dock, u = Math.sin(a) * 3, q = turn(m, u, (-d.back - .5 - gap * .5) * d.s, spot); g.x = q[0]; g.z = q[1]; g.yaw = Math.atan2(m.cx - g.x, m.cz - g.z); } else { g.x = m.cx + Math.sin(a) * (m.r + gap); g.z = m.cz + Math.cos(a) * (m.r + gap); g.yaw = a + Math.PI; }
  }
  /** Sort the rows so that whoever can be in the picture comes first; returns how many that is. Everyone keeps their own clothes. */
  function sight(F, E, few) {
    const dx = F[0] - E[0], dy = (F[1] || 0) - E[1], dz = F[2] - E[2], L = span3(dx, dy, dz) || 1, wide = Math.tan(rig.fov * Math.PI / 360) * 1.7;
    byRow.length = folk.length; for (const p of folk) byRow[p.row] = p;
    let n = 0;
    for (let r = 0; r < folk.length; r++) {
      const p = byRow[r], x = p.x - E[0], y = p.top - 1 - E[1], z = p.z - E[2], along = (x * dx + y * dy + z * dz) / L, side = Math.sqrt(Math.max(0, x * x + y * y + z * z - along * along));
      if (!(p.fresh || p.id === chosen || p.chief || p.id >= 0 || p.i < few) || !p.fresh && (along < -4 || side > Math.max(0, along) * wide + 14)) continue;
      if (r !== n) { const q = byRow[n]; byRow[n] = p; byRow[r] = q; p.row = n; q.row = r; p.dress = q.dress = true; p.since = q.since = 9; }
      n++;
    }
    rowsOf = folk; return seen = n;
  }
  const byRow = []; let rowsOf = null, seen = 0;
  /** A place in the half circle in front of the leader, everyone their own. */
  function attend(p) { const n = p.i >= 0 && p.id < 0 ? p.i : p.id; at2.a = (n * .618034 + .1) % 1; at2.r = 1.9 * ((n * .381966) % 1); return at2; }
  const at2 = { a: 0, r: 0 };
  /** Nudge a goal out of buildings, machines and water. */
  function settle(g, p) {
    spot[0] = g.x; spot[1] = g.z; site.clear(spot, walls, .5); g.x = spot[0]; g.z = spot[1]; if (!crowded(p, g.x, g.z)) return;
    for (let n = 1; n < 90; n++) { const a = n * 2.4 + p.seed * 6, d = .45 + .45 * Math.sqrt(n), x = g.x + Math.sin(a) * d, z = g.z + Math.cos(a) * d; if (crowded(p, x, z)) continue; spot[0] = x; spot[1] = z; site.clear(spot, walls, .5); if (span3(spot[0] - x, spot[1] - z) > .01) continue; g.x = x; g.z = z; return; }
  }
  const ring = [0, 0];
  /** Does somebody else stand there, or will before long? */
  function crowded(p, x, z) {
    for (const s of seats) if (s.who && s.who !== p) if (s.s.kind !== 'capstan') { if (span3(s.x - x, s.z - z) < APART) return true; } else { const c = turn(s.m, s.s.centre[0], s.s.centre[2], ring); if (span3(c[0] - x, c[1] - z) < Math.max(s.s.r, .4) + APART) return true; }          // they walk all the way round
    for (const o of folk) if (o !== p && !o.fresh && o.goal.act !== 'home' && !o.seat && (span3(o.goal.x - x, o.goal.z - z) < APART || o.path && span3(o.x - x, o.z - z) < APART)) return true; return false;
  }
  /** Put p somewhere on the way it is about to go, u (0..1) of its length along, or the next free place after that. */
  function onWay(p, u) {
    const P = [p.from, ...p.path], n = P.length - 1, far = i => span3(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]); let all = 0; for (let i = 0; i < n; i++) all += far(i);
    for (let go = 0; go < 12; go++, u = (u + .382) % 1) { let s = u * all, i = 0; while (i < n - 1 && s > far(i)) s -= far(i++); const t = Math.min(1, s / (far(i) || 1)), x = P[i][0] + (P[i + 1][0] - P[i][0]) * t, z = P[i][1] + (P[i + 1][1] - P[i][1]) * t; if (go < 11 && crowded(p, x, z)) continue; p.from = [...P[i]]; p.leg = i; p.x = x; p.z = z; return; }
  }

  // ---- walking ------------------------------------------------------------------------------------------------------------
  /** Many grips are reached from a step: down it at once when leaving, and up it only at the last, not over the whole length of the floor. */
  function steps(p, mine, to) {
    const P = p.path, lean = (a, b, d) => { const l = span3(b[0] - a[0], b[1] - a[1]) || 1, k = Math.min(.45, d / l); return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]; };
    if (to) { const s = p.seat.s, y = s.kind === 'tend' ? 0 : s.kind === 'capstan' ? s.y || 0 : s.at?.[1] || 0; if (y > .05) { const e = P.pop(), b = P.at(-1) || p.from; P.push([...lean(e, b, .4), to.y], [e[0], e[1], to.y + y]); } }
    if (mine && p.y > mine.y + .05) P.unshift([...lean([p.x, p.z], P[0], .4), mine.y]);
    return true;
  }
  /** Work out the way from where p is to its goal. False: there is none. */
  function route(p) {
    const g = p.goal, out = [], to = p.seat && g.act === 'seat' && g.machine?.dock ? g.machine : null, mine = p.dock; p.leg = 0; p.path = null; p.from = [p.x, p.z, mine ? p.y : null];
    const down = (m, x, z) => stair(m.dock, x, z).map(([a, y, b]) => { turn(m, a, b, at2v); return [at2v[0], at2v[1], y === null ? null : m.y + y]; });
    if (mine && mine === to) { p.path = [[g.x, g.z, mine.y]]; return steps(p, mine, to); }
    let x = p.x, z = p.z; const L = [0, 0];
    if (mine) { const dx = p.x - mine.x, dz = p.z - mine.z; L[0] = mine.c * dx - mine.s * dz; L[1] = mine.s * dx + mine.c * dz; const o = down(mine, L[0], L[1]).reverse(); out.push(...o); [x, z] = o.at(-1); }
    const inner = to ? down(to, p.seat.spot[0], p.seat.spot[1]) : null, end = inner ? inner[0] : [g.x, g.z], seated = !to && g.act === 'seat'; if (seated) { spot[0] = g.x; spot[1] = g.z; site.clear(spot, walls, .4); end[0] = spot[0]; end[1] = spot[1]; } spot[0] = x; spot[1] = z; site.clear(spot, walls, .35); x = spot[0]; z = spot[1];
    const w = Math.abs(x - end[0]) + Math.abs(z - end[1]) < .3 ? [] : site.way(x, z, end[0], end[1], walls); if (!w) return false; const ways = w.length; if (seated) w.push([g.x, g.z, null]);
    // keep to the right, off the middle of the road, where the carts go
    const keep = 1.2 + .35 * p.seed; let ax = x, az = z, cx = x, cz = z;       // a: the road's last point, c: ours. From c to the road's next point the way is always free
    for (let i = 0; i < ways; i++) {
      const q = w[i], n = w[i + 1], X = q[0], Z = q[1];
      if (i < ways - 1 && ways > 2) { const dx = n[0] - ax, dz = n[1] - az, l = span3(dx, dz) || 1, nx = X - dz / l * keep, nz = Z + dx / l * keep; if (q[2] !== null || n[2] === null && site.free(cx, cz, nx, nz, walls) && site.free(nx, nz, n[0], n[1], walls)) { q[0] = nx; q[1] = nz; } }
      ax = X; az = Z; cx = q[0]; cz = q[1];
    }
    out.push(...w); if (inner) out.push(...inner, [g.x, g.z, to.y]); if (!out.length) out.push([g.x, g.z, null]);                              // there already
    p.path = out; return steps(p, mine, to);
  }
  const at2v = [0, 0];
  const within = (b, x, z, r) => { const dx = x - b.x, dz = z - b.z; return Math.abs(b.c * dx - b.s * dz) < b.u + r && Math.abs(b.s * dx + b.c * dz) < b.v + r; };
  function step(p, W, dt, now) {
    const g = p.goal; let d = span3(g.x - p.x, g.z - p.z);
    if (!p.path && (d < .5 && now > p.until && g.act !== 'seat' || p.lost && now > p.until || g.act === 'seat' && (now > p.until || !p.seat))) { p.lost = 0; decide(p, W, now); d = span3(g.x - p.x, g.z - p.z); }
    const held = p.sat && p.sat === p.seat && g.act === 'seat';           // a bar that swings takes its pusher along: still in place
    if (held) d = 0;
    if (!p.path && !p.lost && d > .5 && budget > 0) { budget--; if (!route(p)) { p.lost = 1; g.x = p.x; g.z = p.z; g.yaw = null; g.act = 'stand'; p.until = now + 2 + p.seed * 3; } }
    let act = p.path ? 'walk' : d < .5 || p.lost ? g.act : 'stand'; p.hidden = g.act === 'home' && !p.path && d < .6; if (act === 'home') act = 'stand';
    let y; p.sat = act === 'seat' ? p.seat : null;
    if (p.path) {
      const pace = 1.45 * (.55 + .45 * p.health) * (p.age > 60 ? .72 : 1) * (p.hold.includes('sack') ? .82 : 1) * (.92 + .16 * p.seed), n = p.path.length;
      let q = p.path[p.leg], dx = q[0] - p.x, dz = q[1] - p.z, e = span3(dx, dz); const A = p.from, steep = A[2] !== null || q[2] !== null ? Math.abs((q[2] ?? W.height(q[0], q[1])) - (A[2] ?? W.height(A[0], A[1]))) / Math.max(.3, span3(q[0] - A[0], q[1] - A[1])) : 0;
      const left = p.leg === n - 1 ? e : 9, want = Math.atan2(dx, dz); p.yaw += wrap(want - p.yaw) * Math.min(1, dt * 6); p.v += (Math.min(pace / (1 + steep), left * 2.4 + .25) - p.v) * Math.min(1, dt * 4);
      const go = Math.min(p.v * dt * cl(Math.cos(wrap(want - p.yaw)), .1, 1), e); if (e > 1e-4) { p.x += dx / e * go; p.z += dz / e * go; } p.phase += p.v * dt * .78 / p.size;
      if (e - go < (p.leg < n - 1 && q[2] === null && p.path[p.leg + 1][2] === null ? .3 : .06)) { p.from = [p.x, p.z, q[2]]; p.dock = null; if (++p.leg >= n) { p.path = null; p.dock = g.act === 'seat' && g.machine?.dock ? g.machine : null; } }
      const f = p.from, t = p.path?.[p.leg]; if (t && (f[2] !== null || t[2] !== null)) { const L = span3(t[0] - f[0], t[1] - f[1]) || 1, k = cl(1 - span3(t[0] - p.x, t[1] - p.z) / L, 0, 1), a = f[2] ?? W.height(f[0], f[1]), b = t[2] ?? W.height(t[0], t[1]); y = a + (b - a) * k; } else y = p.dock ? p.dock.y : W.height(p.x, p.z);
      p.floor = y;
    } else { p.v = 0; if (g.yaw !== null && act !== 'seat') p.yaw += wrap(g.yaw - p.yaw) * Math.min(1, dt * 5); y = p.floor = p.dock ? p.dock.y : W.height(p.x, p.z); }
    if (act === 'seat') y = p.floor = sit(p, W, now, dt); else { const A = p.a; A[0] = p.phase; A[1] = p.v; A[2] = p.hold.includes('sack') ? 1 : p.chief ? 3 : /hoe|axe|pick|shovel/.test(p.hold[0] || '') ? 2 : p.age > 64 || p.health < .3 ? 4 : 0; }
    if (act !== 'seat' && act !== p.act) { p.old.set(crowd.pose[p.row]); p.was = p.act; p.act = act; p.since = 0; }
    return p.y = y;
  }
  /** At a machine: hands go to the grip, wherever the part it sits on has turned to. Returns the height of the feet. */
  function sit(p, W, now, dt) {
    const { m, s, spot: q } = p.seat, B = W.yard.bones, act = hold(s, q, B.data, B.at(m.row), m.fast, dt, 1 / p.size, p.a, at4, p.seed > .5);
    turn(m, at4[0], at4[2], spot); p.x = spot[0]; p.z = spot[1]; p.yaw += wrap(at4[3] + m.yaw - p.yaw) * (s.kind === 'capstan' ? 1 : Math.min(1, dt * 6));
    if (act !== p.act) { p.old.set(crowd.pose[p.row]); p.act = act; p.since = 0; }
    return m.y + at4[1];
  }
  const at4 = [0, 0, 0, 0];

  // ---- layer ----------------------------------------------------------------------------------------------------------------
  function gone() { crowd?.dispose(); crowd = null; folk = []; seats = []; epoch = -1; uid = -1; tags.forEach(hide); ctx.crew = null; site = null; }
  function hide(t) { if (t.who !== -1) { t.who = -1; t.e.style.display = 'none'; } }
  const offs = [bus.on('select', e => { chosen = e?.kind === 'person' ? e.id : -1; })];
  // ---- being asked what is drawn ------------------------------------------------------------------------------------------------
  const pd = [0, 0, 0], item = { kind: 'person', id: '', what: '', dir: pd, up: 0, size: [.35, 1.7, .5], yaw: 0, alpha: 1, mark: false };
  const unasked = ctx.probe?.register('people', { kinds: ['person'],
    items(kind, visit) {
      const W = ctx.workshop, far = W ? cl((1.7 * W.px - SEEN[0]) / (SEEN[1] - SEEN[0]), 0, 1) : 0; if (!W || !crowd || !site || far <= 0 || !crowd.part.geo.instanceCount && !crowd.plain.instanceCount) return; const a = crowd.part.place.array;
      for (const p of folk) { const o = p.row * 4; if (p.row >= seen || p.there <= 0 || a[o + 1] < -800) continue; site.at(a[o], a[o + 2], pd); item.id = p.id >= 0 ? p.id : `${uid}:n${p.i}.${p.again}`; item.what = p.sat || p.dock ? 'at a machine' : p.path && (p.from[2] !== null || p.path[p.leg]?.[2] != null) ? 'on a bridge or ladder' : p.act; const sat = p.sat && p.seat; item.up = a[o + 1] - (sat ? sat.m.y + (sat.s.kind === 'capstan' ? sat.s.y || 0 : sat.s.kind === 'tend' ? 0 : sat.s.at?.[1] || 0) : p.dock ? p.dock.y : W.height(a[o], a[o + 2])); item.size[1] = 1.72 * p.size; item.yaw = Math.PI - a[o + 3]; item.alpha = p.there * far; visit(item); }
    },
    mask(kind) { masked = kind; if (crowd) crowd.part.mesh.visible = (kind === null || kind === 'person') && crowd.part.geo.instanceCount > 0; if (kind !== null) tags.forEach(hide); } });
  let hourAt = -9; const order = [], byD = (a, b) => a.far - b.far;

  return {
    update(vw, dt) {
      const W = ctx.workshop;
      if (!shapes) { if (W) model(); return; }
      const far = W ? cl((1.7 * W.px - SEEN[0]) / (SEEN[1] - SEEN[0]), 0, 1) : 0;
      if (!W || !view.a || far <= 0) { if (crowd && (!W || W.yard !== yard)) gone(); else { crowd?.part.count(0); tags.forEach(hide); } return; }
      if (W.yard !== yard || !crowd) { gone(); yard = W.yard; crowd = new Crowd(yard, W.group, MOST, shapes); if (!ctx.app.opts.shot) return; }
      if (W.uid !== uid || !site) { folk = []; uid = W.uid; epoch = -1; }
      const now = view.time;
      if (epoch !== W.epoch) { epoch = W.epoch; const had = site; for (const p of folk) { p.seat = null; if (p.dock && !W.machines.includes(p.dock)) p.dock = null; } survey(W); if (site !== had) for (const p of folk) { p.home = null; p.path = null; p.fresh = true; } if (!ctx.app.opts.shot) { fresh = true; return; } roll(W, true); }
      else if (fresh) { fresh = false; roll(W, true); tick++; return; }
      else if (view.a !== frameRef && tick % 20 === 0) roll(W);
      tick++;
      const out = cl(W.dist * 1.7, 38, OUT), few = folk.length, shot = ctx.app.opts.shot, F = W.focus, E = W.eye, rate = shot ? 0 : Math.min(dt, .05); order.length = 0; budget = shot ? 1e9 : 2;
      if (shot && Math.abs(view.hour - hourAt) > .25) { hourAt = view.hour; for (const p of folk) { p.fresh = true; p.turn = Math.floor(p.seed * 50); } }
      const shown = tick % 6 === 1 || rowsOf !== folk ? sight(F, E, few) : seen;
      for (let i = 0; i < folk.length; i++) {
        const p = folk[i], off = span3(p.x - F[0], p.z - F[2]);
        // a neighbour who has wandered out of sight comes back as another, near where you are looking
        const away = p.id < 0 && !p.seat && off > out && !shot; p.there = cl(p.there + (away || p.hidden ? -dt : dt) * 2.2, 0, 1); if (shot) p.there = p.hidden ? 0 : 1;
        if (p.fresh || away && p.there <= 0) {
          if (!p.fresh || p.id < 0 && !p.seat) { let b = null, bd = 1e9; const wide = Math.max(80, out * .9), k = shot ? 0 : tick; for (let q = 0; q < 24; q++) { const c = homes[Math.floor(hash(i, k, q) * homes.length)]; if (!c) break; const e = span3(c.x - F[0], c.z - F[2]) + hash(q, i) * wide; if (e < bd) { bd = e; b = c; } } if (b) p.home = b; }
          p.x = p.home.x; p.z = p.home.z; p.path = null; p.dock = null; p.lost = 0; if (!p.fresh) p.again++; p.there = shot ? 1 : 0; decide(p, W, now);
          if (p.fresh || !away) { const t = hash(i, 5); if (p.seat && p.goal.act === 'seat') { p.x = p.goal.x; p.z = p.goal.z; p.dock = p.goal.machine.dock ? p.goal.machine : null; } else if (p.goal.act !== 'home' && budget > 0 && (budget--, route(p))) {          // somewhere on the way already, or there
            const L = p.path; if (t < .6) { p.x = L.at(-1)[0]; p.z = L.at(-1)[1]; p.path = null; } else onWay(p, (t - .6) * 2.5); } else if (p.goal.act !== 'home') { p.goal.x = p.x; p.goal.z = p.z; settle(p.goal, p); p.x = p.goal.x; p.z = p.goal.z; } p.until = now + t * 14; if (p.seat) p.until = now + 60; }
          if (shot) {                                        // for a picture everyone stays where they were put, in mid-step if on the way: the same scene must give the same picture however many frames it took
            p.until = 1e9; const q = p.path?.[p.leg]; if (q) { p.yaw = Math.atan2(q[0] - p.x, q[1] - p.z); p.v = 1.3; p.phase = p.seed * 6; } else if (p.goal.yaw !== null) p.yaw = p.goal.yaw; }
          p.fresh = false; p.since = 9;
        }
        if (p.row >= shown) { step(p, W, rate, now); continue; }           // out of the picture: goes about its day, but is not drawn
        if (p.dress) { p.dress = false; crowd.dress(p.row, p.folk, p.id >= 0 ? p.id * .013 + 1 : i * .77 + .3, p.age, p.base, p.size, p.chief ? 1 : 0); }
        const y = step(p, W, rate, now), row = p.row, pose = crowd.pose[row], tired = 1 - .5 * (1 - p.health);
        p.since += dt; p.top = y + 1.85 * p.size;
        let bits = p.base; for (let q = 0; q < p.hold.length; q++) bits |= wear1(p.hold[q]); if (p.act === 'walk') { bits &= ~wear1('stool'); if (p.a[2] === 4 && !p.hold.length) bits |= wear1('cane'); } if (p.act === 'walk') bits &= ~wear1('board'); if (p.there <= 0) bits = 0;
        crowd.bits(row, bits);
        crowd.place(row, p.x, p.there <= 0 ? -900 : y, p.z, p.yaw); crowd.there(row, p.there * far);
        (MOVES[p.act] || MOVES.stand)(pose, now * tired, p.seed * 5, p.a);
        if (p.health < .55 && p.act !== 'rest') { const q = (.55 - p.health) * .8; pose[3] += q * .5; pose[6] += q * .6; pose[1] -= q * .06; }           // the ill and hungry stoop
        if (p.age > 60) pose[3] += .10;
        if (p.since < .35) { let q = p.since / .35; q = q * q * (3 - 2 * q); for (let j = 0; j < POSE; j++) pose[j] = p.old[j] + (pose[j] - p.old[j]) * q; }
        crowd.bend(row);
        if (p.id >= 0 && !p.hidden) { p.far = span3(p.x - E[0], y - E[1], p.z - E[2]) * (p.id === chosen ? .001 : p.chief ? .4 : 1); order.push(p); }
      }
      crowd.send(shown, W.dist, ctx.opts.quality); if (masked !== null && masked !== 'person') crowd.part.mesh.visible = false;
      // names
      order.sort(byD); const n = NAMES[ctx.opts.quality]; let used = 0;
      for (let i = 0; i < order.length && used < n && masked === null; i++) {
        const p = order[i], c = data.cast[p.id], me = p.id === chosen; if (!c || p.far > (me || p.chief ? 160 : 48)) continue;
        v.set(p.x, p.top + (p.chief ? 1 : 0), p.z).applyMatrix4(W.group.matrix).project(ctx.camera); if (v.z > 1 || Math.abs(v.x) > 1 || Math.abs(v.y) > 1) continue;
        const x = (v.x * .5 + .5) * view.w, y = (.5 - v.y * .5) * view.h; let clash = false; for (let j = 0; j < used; j++) if (Math.abs(tags[j].x - x) < (tags[j].w + 70) / 2 && Math.abs(tags[j].y - y) < 19) clash = true; if (clash && !me) continue;
        const t = tags[used++]; t.x = x; t.y = y;
        if (t.who !== p.id || t.me !== me) { t.who = p.id; t.me = me; t.e.textContent = c.name; t.w = c.name.length * 8; t.e.style.display = 'block'; t.e.style.fontSize = p.chief || me ? '17px' : '15px'; t.e.style.borderBottom = me ? '2px solid var(--madder,#d8694a)' : p.chief ? '1px solid var(--on-night,#efe7d6)' : 'none'; }
        t.e.style.transform = `translate(${x.toFixed(1)}px,${(y - 6).toFixed(1)}px) translate(-50%,-100%)`;
      }
      for (let i = used; i < tags.length; i++) hide(tags[i]);
      ctx.crew = this;
    },
    pick(ray) {
      const W = ctx.workshop; if (!W || !crowd || W.px * 1.7 < 5) return null;
      const m = W.group.matrix.elements, ox = ray.origin.x - m[12], oy = ray.origin.y - m[13], oz = ray.origin.z - m[14], q = 1 / (M * M), L = (i, x, y, z) => (m[i] * x + m[i + 1] * y + m[i + 2] * z) * q;
      const X = L(0, ox, oy, oz), Y = L(4, ox, oy, oz), Z = L(8, ox, oy, oz), d = ray.dir, dx = L(0, d.x, d.y, d.z) * M, dy = L(4, d.x, d.y, d.z) * M, dz = L(8, d.x, d.y, d.z) * M, k = 2 * Math.tan(rig.fov * Math.PI / 360) / view.h; let best = null;
      for (const p of folk) {
        if (p.hidden) continue; const px = p.x - X, py = p.top - 1 - Y, pz = p.z - Z, t = px * dx + py * dy + pz * dz; if (t <= 0) continue;
        const e = Math.max(0, span3(px - dx * t, (py - dy * t) * .6, pz - dz * t) - .4) / (k * t); if (e > ray.radius || best && e + (p.id < 0 ? 6 : 0) >= best.distance) continue;
        best = p.id >= 0 ? { kind: 'person', id: p.id, distance: e } : { kind: 'site', id: uid, distance: e + 6 };
      }
      return best;
    },
    warm() { model(); return []; },
    ready() { return !ctx.workshop || !!shapes; },
    /** Where a person stands now, as a unit vector on the planet, or null when they are not in the yard. */
    where(id, out = new THREE.Vector3()) { const W = ctx.workshop, p = W && folk.find(q => q.id === id && !q.hidden); return p ? out.set(p.x, p.y, p.z).applyMatrix4(W.group.matrix).normalize() : null; },
    dispose() { offs.forEach(f => f()); unasked?.(); gone(); names.remove(); }
  };
}
const ONE = {}; const wear1 = n => ONE[n] ?? (ONE[n] = wear(n));
