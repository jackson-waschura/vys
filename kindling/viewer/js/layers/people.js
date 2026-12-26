// The people of the nearest settlement, walking between home and work.
//
// Everyone the recording knows by name who lives here is shown first, doing the job recorded for them; the rest are
// anonymous neighbours, up to the size of the town or what the device can draw. The recording says who, what and how
// well, not where within the town: homes, paths and the hour's rhythm are filled in here.
//
// Tapping someone known emits select {kind: 'person'}; tapping a neighbour selects the settlement.
import * as THREE from 'three';
import { M } from '../grid.js';
import { Crowd } from '../machine/crowd.js';
import { MOVES, POSE, wear } from '../machine/folk.js';
import { hash } from '../machine/kit.js';
import { GIRTH } from './machines.js';

const MOST = [36, 64, 120, 170], NAMES = [4, 6, 7, 8], FAR = 700, OUT = 130;     // figures, labels; metres
const JOB = ['rest', 'farm', 'forage', 'wood', 'mine', 'haul', 'build', 'work', 'invent', 'fight'];
const TOOL = { rest: 'stool', farm: 'hoe', forage: 'basket', wood: 'axe', mine: 'pick', haul: 'sack', build: 'mallet', work: null, invent: 'board', fight: 'spear' };
const ACT = { farm: 'hoe', forage: 'gather', wood: 'chop', mine: 'pick', build: 'mallet', invent: 'think', fight: 'guard', lead: 'lead' };
const HATS = { farm: 'straw', forage: 'hood', wood: 'cap', mine: 'cap', haul: null, build: 'cap', work: null, fight: 'cap' };
const SPREAD = ['farm', 'haul', 'work', 'rest', 'build', 'forage', 'work', 'haul', 'wood', 'farm', 'mine', 'rest'];
const cl = (x, a, b) => Math.min(b, Math.max(a, x)), wrap = a => a - Math.PI * 2 * Math.round(a / (Math.PI * 2));

export function create(ctx) {
  const { data, bus, rig, view } = ctx, P = data.P, S = data.S;
  let crowd = null, yard = null, folk = [], epoch = -1, uid = -1, plan = null, homes = [], seats = [], fields = [], tick = 0, near = null, chosen = -1, frameRef = null, head = -1;
  const v = new THREE.Vector3();
  const names = document.createElement('div'); names.className = 'yard-names'; names.setAttribute('aria-hidden', 'true');
  names.style.cssText = 'position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:1;contain:strict'; (document.querySelector('#view')?.parentNode || document.body).insertBefore(names, document.querySelector('#view')?.nextSibling || null);
  const tags = Array.from({ length: 9 }, () => { const e = document.createElement('div'); e.style.cssText = 'position:absolute;left:0;top:0;display:none;white-space:nowrap;font:500 15px/1.2 var(--serif,serif);color:var(--on-night,#efe7d6);text-shadow:0 1px 2px #000c,0 0 6px #0009;will-change:transform'; names.append(e); return { e, who: -1, w: 0 }; });

  // ---- where things are in the yard frame ---------------------------------------------------------------------------
  function survey(W) {
    const town = ctx.region?.town(uid); plan = town?.plan || null; near = new Map(); homes = []; fields = [];
    const mark = (x, z, r, own) => { const c = { x, z, r, own }; for (let i = Math.floor((x - r - 1) / 8); i <= Math.floor((x + r + 1) / 8); i++) for (let j = Math.floor((z - r - 1) / 8); j <= Math.floor((z + r + 1) / 8); j++) { const k = i * 4096 + j; if (!near.has(k)) near.set(k, []); near.get(k).push(c); } };
    if (plan) {
      for (const i of plan.items) {
        const g = GIRTH[i[0]]; if (g) mark(i[1], i[2], g * .92, null);
        if (i[6] === 0 && g) homes.push({ x: i[1] + Math.sin(i[3]) * (g + .8), z: i[2] + Math.cos(i[3]) * (g + .8), n: i[7] });
      }
      for (const p of plan.paint) if (p[0] === 'field') fields.push({ x: p[1], z: p[2], yaw: p[3], l: p[4], w: p[5], n: p[7] });
    }
    if (!homes.length) for (let i = 0; i < 40; i++) { const t = i * 2.4, r = 34 + i * 1.6; homes.push({ x: Math.cos(t) * r, z: Math.sin(t) * r, n: 0 }); }
    seats = [];
    W.machines.forEach((m, mi) => {
      mark(m.cx, m.cz, m.r * .86, m);
      for (const s of m.m.stations) if (s.kind !== 'tend' || seats.filter(q => q.m === m && q.s.kind === 'tend').length < 2) seats.push({ m, s, who: null, spot: beside(m, s), rank: (s.kind === 'crank' || s.kind === 'push' ? 0 : s.kind === 'stoke' ? .4 : s.kind === 'capstan' ? .2 : 1) + mi * .3 });
    });
    seats.sort((a, b) => a.rank - b.rank);
  }
  const turn = (m, x, z, o) => { o[0] = m.x + m.c * x + m.s * z; o[1] = m.z + m.c * z - m.s * x; return o; };
  /** A free place to stand at a station, in the machine's own metres: [x, z, facing x, facing z]. */
  function beside(m, s) {
    if (s.kind === 'stoke' || s.kind === 'crank' || s.kind === 'push') return [s.at[0], s.at[2], s.face[0], s.face[2]];
    if (s.kind === 'capstan') return [s.centre[0], s.centre[2], 0, 1];
    let best = null, bd = -1e9; const mx = (m.m.core.lo[0] + m.m.core.hi[0]) / 2, mz = (m.m.core.lo[2] + m.m.core.hi[2]) / 2, w = m.m.water;
    for (let i = 0; i < 16; i++) {
      const a = i * Math.PI / 8, x = s.at[0] + Math.sin(a) * s.reach, z = s.at[2] + Math.cos(a) * s.reach; let d = Math.min(.8, (Math.hypot(x - mx, z - mz) - Math.hypot(s.at[0] - mx, s.at[2] - mz)) * .3);
      for (const b of m.m.blocks) if (b.y < 2) d = Math.min(d, Math.hypot(b.at[0] - x, b.at[2] - z) - .75);
      if (w && x > w.xs - 1.4 && x < w.xe + 1.6 && z > w.z0 - .35 && z < w.z1 + .35) d -= 3;
      if (d > bd) { bd = d; best = [x, z, -Math.sin(a), -Math.cos(a)]; }
    }
    return best;
  }

  // ---- who ------------------------------------------------------------------------------------------------------------
  function person(id, i) {
    const s = id >= 0 ? id : i * 131 + uid * 17 + 5, h = hash(s, 1);
    return { id, i, seed: h, job: 'rest', health: 1, age: 18 + hash(s, 2) * 48, folk: 0, fame: 0, rank: 0, chief: false, x: 0, z: 0, y: 0, yaw: hash(s, 3) * 6.3, v: 0, phase: h * 7, act: 'stand', was: 'stand', since: 9, goal: { x: 0, z: 0, yaw: null, act: 'stand' }, until: 0, turn: 0, home: null, seat: null, place: 0, bits: 0, size: 1, old: new Float32Array(POSE), hidden: false, stuck: 0, fresh: true, pop: 1, a: new Float32Array(9), sx: 0, sy: 0, vis: false };
  }
  /** Match the cast to the recording's frame; keep walkers who are still here. */
  function roll(W) {
    const f = view.a, t = f.people, r = f.sites.find(uid); if (r < 0) return; frameRef = f;
    const pop = f.sites.at(r, S.pop), hue = f.sites.at(r, S.folk), warm = f.sites.at(r, S.warm), fed = f.sites.at(r, S.fed), most = Math.min(MOST[ctx.opts.quality], Math.ceil(pop)); head = f.sites.at(r, S.head_uid);
    const have = new Map(folk.filter(p => p.id >= 0).map(p => [p.id, p])), next = [];
    for (let k = 0; k < t.n && next.length < most * .7; k++) if (t.at(k, P.site_uid) === uid) next.push(k);
    const cast = next.map(k => { const id = t.at(k, P.uid), p = have.get(id) || person(id, 0); p.job = JOB[t.at(k, P.job)] || 'rest'; p.health = cl(t.at(k, P.health), 0, 1); p.age = t.at(k, P.age_years); p.folk = t.at(k, P.folk); p.rank = t.at(k, P.rank); p.fame = t.at(k, P.fame); return p; });
    let chief = cast.find(p => p.id === head); if (!chief) chief = cast.reduce((a, b) => b.rank > (a?.rank ?? 2) ? b : a, null);
    for (const p of cast) p.chief = p === chief;
    const anon = folk.filter(p => p.id < 0);
    for (let i = 0; cast.length < most; i++) { const p = anon[i] || person(-1, i); p.job = SPREAD[i % SPREAD.length]; p.folk = hue; p.health = cl(.35 + .35 * fed + .3 * warm, .2, 1); cast.push(p); }
    for (const s of seats) if (s.who && !cast.includes(s.who)) s.who = null;
    folk = cast; folk.forEach((p, i) => { p.row = i; p.home = p.home || homes[Math.floor(p.seed * Math.min(homes.length, pop / 5 + 1))]; clothe(p); });
    // hands for the machines: those recorded as workers first, then neighbours
    const free = folk.filter(p => !p.seat && !p.chief && (p.job === 'work' || p.id < 0)); for (const s of seats) if (!s.who && free.length) { const p = free.shift(); s.who = p; p.seat = s; p.job = p.id < 0 ? 'work' : p.job; p.until = 0; }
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
  function plot(list, p, k) { let best = null, bd = 1e9; for (let i = 0; i < Math.min(list.length, 60); i++) { const f = list[i], d = Math.hypot(f.x - p.x, f.z - p.z) + hash(i, Math.floor(p.seed * 999), k) * 60; if (d < bd) { bd = d; best = f; } } return best; }
  function decide(p, W, now) {
    const h = view.hour, up = 5.6 + p.seed * 1.5, down = 18.2 + (p.seed * 7 % 1) * 1.8, bed = down + 1.2 + (p.seed * 13 % 1) * 1.6, g = p.goal, k = ++p.turn; g.yaw = null; g.machine = null;
    const night = h < up || h > bed, hx = plan?.hearth.x ?? 0, hz = plan?.hearth.z ?? 0, tool = TOOL[p.job];
    p.hold = p.chief ? ['banner'] : [];
    if (night && !(p.job === 'fight' && p.seed > .5)) { g.x = p.home.x; g.z = p.home.z; g.act = 'home'; p.until = now + 8; return; }
    if (p.chief) {
      const m = W.machines.length && k % 3 ? W.machines[k % W.machines.length] : null;
      if (m) { const a = k * 1.9 + p.seed * 6; g.x = m.cx + Math.sin(a) * (m.r + 1.9); g.z = m.cz + Math.cos(a) * (m.r + 1.9); g.yaw = a + Math.PI; } else { const a = k * 2.1; g.x = hx + Math.sin(a) * 6; g.z = hz + Math.cos(a) * 6; }
      g.act = 'lead'; p.until = now + 16 + p.seed * 14; return;
    }
    if (h > down || p.job === 'rest' && k % 4) {                                                // sits by the hearth
      const a = p.seed * 6.283 + k * .3, r = 4.6 + (p.seed * 11 % 1) * 5; g.x = hx + Math.sin(a) * r; g.z = hz + Math.cos(a) * r; g.yaw = a + Math.PI; g.act = p.seed > .35 ? 'rest' : 'stand'; p.hold = g.act === 'rest' ? ['stool'] : []; p.until = now + 20 + p.seed * 20; return;
    }
    if (p.seat) { const q = p.seat, s = turn(q.m, q.spot[0], q.spot[1], spot); g.x = s[0]; g.z = s[1]; g.machine = q.m; g.act = 'seat'; g.yaw = Math.atan2(q.m.c * q.spot[2] + q.m.s * q.spot[3], q.m.c * q.spot[3] - q.m.s * q.spot[2]); p.hold = q.s.kind === 'stoke' ? ['shovel'] : []; p.until = now + 60; return; }
    if (tool) p.hold = [tool]; g.act = ACT[p.job] || 'stand';
    const j = hash(k, Math.floor(p.seed * 9999)), j2 = hash(k + 7, Math.floor(p.seed * 9999));
    if (p.job === 'farm' && fields.length) { const f = plot(fields, p, 0), c = Math.cos(f.yaw), s = Math.sin(f.yaw), u = (j - .5) * f.l * .8, w = (j2 - .5) * f.w * .6; g.x = f.x + c * u + s * w; g.z = f.z - s * u + c * w; p.until = now + 14 + j * 20; }
    else if (p.job === 'haul') { const m = W.machines[(k >> 1) % Math.max(1, W.machines.length)]; g.act = 'stand'; if (k % 2 && m) { const a = j * 6.3; g.x = m.cx + Math.sin(a) * (m.r + 1.2); g.z = m.cz + Math.cos(a) * (m.r + 1.2); p.hold = ['sack']; } else { const q = homes[Math.floor(j * Math.min(homes.length, 30))]; g.x = q.x; g.z = q.z; p.hold = []; } p.until = now + 2 + j * 2; }
    else if (p.job === 'invent' && W.machines.length) { const m = W.machines[k % W.machines.length], a = j * 6.3; g.x = m.cx + Math.sin(a) * (m.r + 1.8); g.z = m.cz + Math.cos(a) * (m.r + 1.8); g.yaw = a + Math.PI; p.hold = ['board', 'stool']; p.until = now + 26; }
    else if (p.job === 'mine' && plan?.pit) { const a = j * 6.3, r = 10 + 26 * j2; g.x = plan.pit.x + Math.sin(a) * r; g.z = plan.pit.z + Math.cos(a) * r; p.until = now + 22; }
    else if (p.job === 'fight') { const a = j * 6.3, r = 14 + 14 * j2; g.x = hx + Math.sin(a) * r; g.z = hz + Math.cos(a) * r; g.yaw = a; p.until = now + 14 + 12 * j; }
    else { const q = plot(homes, p, k), a = j * 6.3; g.x = q.x + Math.sin(a) * (2 + 5 * j2); g.z = q.z + Math.cos(a) * (2 + 5 * j2); p.until = now + 12 + 16 * j; if (p.job === 'rest') { g.act = 'stand'; p.hold = []; } }
    settle(g, null);
  }
  /** Nudge a goal out of buildings. */
  function settle(g, own) { for (let n = 0; n < 3; n++) for (const c of near.get(Math.floor(g.x / 8) * 4096 + Math.floor(g.z / 8)) || []) { if (c.own && c.own === own) continue; const dx = g.x - c.x, dz = g.z - c.z, d = Math.hypot(dx, dz) || .01; if (d < c.r + .5) { g.x = c.x + dx / d * (c.r + .6); g.z = c.z + dz / d * (c.r + .6); } } }

  // ---- walking ------------------------------------------------------------------------------------------------------------
  function step(p, W, dt, now) {
    const g = p.goal; let dx = g.x - p.x, dz = g.z - p.z, d = Math.hypot(dx, dz);
    const arrived = d < (p.act === 'walk' ? .12 : .35);
    if (arrived && now > p.until && g.act !== 'seat' || g.act === 'seat' && now > p.until) { decide(p, W, now); dx = g.x - p.x; dz = g.z - p.z; d = Math.hypot(dx, dz); }
    p.hidden = g.act === 'home' && d < 1.2;
    let act = arrived ? g.act : 'walk'; if (act === 'home') act = 'stand';
    if (act === 'walk') {
      const pace = 1.45 * (.55 + .45 * p.health) * (p.age > 60 ? .72 : 1) * (p.hold.includes('sack') ? .82 : 1) * (.92 + .16 * p.seed);
      dx /= d; dz /= d; let px = 0, pz = 0; const X = Math.floor(p.x / 8) * 4096 + Math.floor(p.z / 8), L = near.get(X);
      if (L) for (let i = 0; i < L.length; i++) {
        const c = L[i]; if (c.own && c.own === g.machine && d < c.r + 2.2) continue;
        const ex = p.x - c.x, ez = p.z - c.z, e = Math.hypot(ex, ez) || .01, room = e - c.r; if (room > 1.6) continue;
        const nx = ex / e, nz = ez / e, into = dx * nx + dz * nz; if (into < 0) { const s = -nz * dx + nx * dz >= 0 ? 1 : -1, w = 1 - cl(room / 1.6, 0, 1); dx += (-nx * into + -nz * s * .9) * w; dz += (-nz * into + nx * s * .9) * w; }
        if (room < .35) { px += nx * (.35 - room); pz += nz * (.35 - room); }
      }
      const l = Math.hypot(dx, dz) || 1, want = Math.atan2(dx / l, dz / l), k = Math.min(1, dt * 5); p.yaw += wrap(want - p.yaw) * k;
      p.v += (Math.min(pace, d * 2.4 + .25) - p.v) * Math.min(1, dt * 4); const q = Math.min(p.v * dt, d), f = cl(Math.cos(wrap(want - p.yaw)), .1, 1);
      p.x += dx / l * q * f + px * .3; p.z += dz / l * q * f + pz * .3; p.phase += p.v * dt * .78 / p.size;
      p.stuck = p.stuck * .98 + (p.v * dt > 0 && (px || pz) ? dt : 0); if (p.stuck > 3) { p.stuck = 0; p.x = g.x; p.z = g.z; }
    } else {
      p.v = 0; if (g.yaw !== null && act !== 'seat') p.yaw += wrap(g.yaw - p.yaw) * Math.min(1, dt * 5);
    }
    let y = p.y = W.height(p.x, p.z);
    if (act === 'seat') y = sit(p, W, now, dt); else { const A = p.a; A[0] = p.phase; A[1] = p.v; A[2] = p.hold.includes('sack') ? 1 : p.chief ? 3 : /hoe|axe|pick|shovel/.test(p.hold[0] || '') ? 2 : p.age > 64 || p.health < .3 ? 4 : 0; }
    if (act !== 'seat' && act !== p.act) { p.old.set(crowd.pose[p.row]); p.was = p.act; p.act = act; p.since = 0; }
    return y;
  }
  /** At a machine: hands go to the grip, wherever the part it sits on has turned to. Returns the height of the feet. */
  function sit(p, W, now, dt) {
    const { m, s, spot: q } = p.seat, A = p.a, B = W.yard.bones, o = B.at(m.row) + (s.body?.k || 0) * 12, D = B.data, k = 1 / p.size; let act = s.kind, y = m.y + (s.at?.[1] || 0), X = q[0], Z = q[1], yaw = p.goal.yaw, still = m.fast < .03 && s.kind !== 'tend';
    if (s.kind === 'crank' || s.kind === 'push' || s.kind === 'capstan') {
      let gx, gy, gz;
      if (s.kind === 'crank') { gx = s.centre[0] + s.u[0] * s.r; gy = s.centre[1] + s.u[1] * s.r; gz = s.centre[2] + s.u[2] * s.r; }
      else if (s.kind === 'push') { gx = s.centre[0]; gy = s.centre[1]; gz = s.centre[2]; }
      else { gx = s.centre[0] + Math.sin(s.phase) * s.r; gy = s.centre[1]; gz = s.centre[2] + Math.cos(s.phase) * s.r; }
      const hx = D[o] * gx + D[o + 1] * gy + D[o + 2] * gz + D[o + 3], hy = D[o + 4] * gx + D[o + 5] * gy + D[o + 6] * gz + D[o + 7], hz = D[o + 8] * gx + D[o + 9] * gy + D[o + 10] * gz + D[o + 11];
      if (s.kind === 'capstan') {
        const sg = (s.body.v ?? s.body.w ?? 1) < 0 ? -1 : 1, rx = hx - s.centre[0], rz = hz - s.centre[2], l = Math.hypot(rx, rz) || 1, tx = rz / l * sg, tz = -rx / l * sg; X = hx - tx * .40; Z = hz - tz * .40; yaw = Math.atan2(tx, tz) + m.yaw; y = m.y;
        const w = Math.abs(s.body.v ?? s.body.w ?? 1) * m.fast; p.phase += w * s.r * dt * .78; A[0] = p.phase; A[1] = w * s.r; A[2] = 0; A[4] = gy * k; A[5] = .40 * k;
      } else {
        const f = yaw - m.yaw, c = Math.cos(f), n = Math.sin(f), ux = hx - X, uz = hz - Z; A[3] = (c * ux - n * uz) * k; A[4] = (hy - (s.at?.[1] || 0)) * k; A[5] = (n * ux + c * uz) * k;
        const b = s.kind === 'push' ? s.side : s.side; A[6] = c * b[0] - n * b[2]; A[7] = b[1]; A[8] = n * b[0] + c * b[2]; act = 'crank';
      }
    } else { A[4] = (s.h || 1) * k; if (s.pour && p.seed > .5) act = 'pour'; }
    if (still && s.kind !== 'stoke') act = 'stand';
    turn(m, X, Z, spot); p.x = spot[0]; p.z = spot[1]; p.yaw += wrap(yaw - p.yaw) * (s.kind === 'capstan' ? 1 : Math.min(1, dt * 6));
    if (act !== p.act) { p.old.set(crowd.pose[p.row]); p.act = act; p.since = 0; }
    return y;
  }

  // ---- layer ----------------------------------------------------------------------------------------------------------------
  function gone() { crowd?.dispose(); crowd = null; folk = []; seats = []; epoch = -1; uid = -1; tags.forEach(hide); ctx.crew = null; }
  function hide(t) { if (t.who !== -1) { t.who = -1; t.e.style.display = 'none'; } }
  const offs = [bus.on('select', e => { chosen = e?.kind === 'person' ? e.id : -1; }), bus.on('quality', gone), bus.on('loaded', gone)];
  const order = [], byD = (a, b) => a.far - b.far;

  return {
    update(vw, dt) {
      const W = ctx.workshop;
      if (!W || !view.a || W.dist > FAR) { if (crowd && (!W || W.yard !== yard)) gone(); else { crowd?.part.count(0); tags.forEach(hide); } return; }
      if (W.yard !== yard || !crowd) { gone(); yard = W.yard; crowd = new Crowd(yard, W.group, MOST[ctx.opts.quality]); }
      if (W.uid !== uid || !near) { folk = []; uid = W.uid; epoch = -1; }
      const now = view.time;
      if (epoch !== W.epoch || !plan && tick % 60 === 0 && ctx.region?.town(uid)) { const had = !!plan; epoch = W.epoch; for (const p of folk) p.seat = null; survey(W); if (plan && !had) for (const p of folk) p.home = null; roll(W); }
      else if (view.a !== frameRef && tick % 20 === 0) roll(W);
      tick++;
      const F = W.focus, E = W.eye, rate = Math.min(dt, .05); let shown = 0; order.length = 0;
      for (let i = 0; i < folk.length; i++) {
        const p = folk[i], off = Math.hypot(p.x - F[0], p.z - F[2]);
        // a neighbour who has wandered out of sight comes back as another, near where you are looking
        if (p.fresh || p.id < 0 && !p.seat && off > OUT) {
          if (!p.fresh || p.id < 0 && !p.seat) { let b = null, bd = 1e9; for (let q = 0; q < 24; q++) { const c = homes[Math.floor(hash(i, tick, q) * homes.length)], e = Math.hypot(c.x - F[0], c.z - F[2]) + hash(q, i) * 50; if (e < bd) { bd = e; b = c; } } p.home = b; p.x = b.x; p.z = b.z; }
          else { p.x = p.home.x; p.z = p.home.z; }
          decide(p, W, now); if (p.fresh) { const t = hash(i, 5); if (p.seat || p.chief || t < .7 || p.goal.act === 'home') { p.x = p.goal.x; p.z = p.goal.z; } else { p.x += (p.goal.x - p.x) * t; p.z += (p.goal.z - p.z) * t; } p.until = now + t * 14; }
          p.fresh = false; p.since = 9;
        }
        if (p.dress) { p.dress = false; crowd.dress(i, p.folk, p.id >= 0 ? p.id * .013 + 1 : i * .77 + .3, p.age, p.base, p.size, p.chief ? 1 : 0); }
        const y = step(p, W, rate, now), pose = crowd.pose[i], tired = 1 - .5 * (1 - p.health);
        p.since += dt; p.top = y + 1.85 * p.size;
        let bits = p.base; for (let q = 0; q < p.hold.length; q++) bits |= wear1(p.hold[q]); if (p.act === 'walk') { bits &= ~wear1('stool'); if (p.a[2] === 4 && !p.hold.length) bits |= wear1('cane'); } if (p.act === 'walk') bits &= ~wear1('board'); if (p.hidden) bits = 0;
        crowd.bits(i, bits);
        crowd.place(i, p.x, p.hidden ? -900 : y, p.z, p.yaw);
        (MOVES[p.act] || MOVES.stand)(pose, now * tired, p.seed * 5, p.a);
        if (p.health < .55 && p.act !== 'rest') { const q = (.55 - p.health) * .8; pose[3] += q * .5; pose[6] += q * .6; pose[1] -= q * .06; }           // the ill and hungry stoop
        if (p.age > 60) pose[3] += .10;
        if (p.since < .35) { let q = p.since / .35; q = q * q * (3 - 2 * q); for (let j = 0; j < POSE; j++) pose[j] = p.old[j] + (pose[j] - p.old[j]) * q; }
        crowd.bend(i);
        if (p.id >= 0 && !p.hidden) { p.far = Math.hypot(p.x - E[0], y - E[1], p.z - E[2]) * (p.id === chosen ? .001 : p.chief ? .4 : 1); order.push(p); }
        shown++;
      }
      crowd.send(shown);
      // names
      order.sort(byD); const n = NAMES[ctx.opts.quality]; let used = 0;
      for (let i = 0; i < order.length && used < n; i++) {
        const p = order[i], c = data.cast[p.id], me = p.id === chosen; if (!c || p.far > (me || p.chief ? 160 : 48)) continue;
        v.set(p.x, p.top + (p.chief ? .25 : 0), p.z).applyMatrix4(W.group.matrix).project(ctx.camera); if (v.z > 1 || Math.abs(v.x) > 1 || Math.abs(v.y) > 1) continue;
        const x = (v.x * .5 + .5) * view.w, y = (.5 - v.y * .5) * view.h; let clash = false; for (let j = 0; j < used; j++) if (Math.abs(tags[j].x - x) < (tags[j].w + 70) / 2 && Math.abs(tags[j].y - y) < 19) clash = true; if (clash && !me) continue;
        const t = tags[used++]; t.x = x; t.y = y;
        if (t.who !== p.id || t.me !== me) { t.who = p.id; t.me = me; t.e.textContent = c.name; t.w = c.name.length * 8; t.e.style.display = 'block'; t.e.style.fontSize = p.chief || me ? '17px' : '15px'; t.e.style.borderBottom = me ? '2px solid var(--madder,#d8694a)' : p.chief ? '1px solid var(--on-night,#efe7d6)' : 'none'; }
        t.e.style.transform = `translate(${x.toFixed(1)}px,${(y - 6).toFixed(1)}px) translate(-50%,-100%)`;
      }
      for (let i = used; i < tags.length; i++) hide(tags[i]);
      ctx.crew = this;
    },
    pick(ray) {
      const W = ctx.workshop; if (!W || !crowd || W.dist > FAR * .5) return null;
      const m = W.group.matrix.elements, ox = ray.origin.x - m[12], oy = ray.origin.y - m[13], oz = ray.origin.z - m[14], q = 1 / (M * M), L = (i, x, y, z) => (m[i] * x + m[i + 1] * y + m[i + 2] * z) * q;
      const X = L(0, ox, oy, oz), Y = L(4, ox, oy, oz), Z = L(8, ox, oy, oz), d = ray.dir, dx = L(0, d.x, d.y, d.z) * M, dy = L(4, d.x, d.y, d.z) * M, dz = L(8, d.x, d.y, d.z) * M, k = 2 * Math.tan(rig.fov * Math.PI / 360) / view.h; let best = null;
      for (const p of folk) {
        if (p.hidden) continue; const px = p.x - X, py = p.top - 1 - Y, pz = p.z - Z, t = px * dx + py * dy + pz * dz; if (t <= 0) continue;
        const e = Math.max(0, Math.hypot(px - dx * t, (py - dy * t) * .6, pz - dz * t) - .4) / (k * t); if (e > ray.radius || best && e + (p.id < 0 ? 6 : 0) >= best.distance) continue;
        best = p.id >= 0 ? { kind: 'person', id: p.id, distance: e } : { kind: 'site', id: uid, distance: e + 6 };
      }
      return best;
    },
    /** Where a person stands now, as a unit vector on the planet, or null when they are not in the yard. */
    where(id, out = new THREE.Vector3()) { const W = ctx.workshop, p = W && folk.find(q => q.id === id && !q.hidden); return p ? out.set(p.x, p.y, p.z).applyMatrix4(W.group.matrix).normalize() : null; },
    dispose() { offs.forEach(f => f()); gone(); names.remove(); }
  };
}
const ONE = {}; const wear1 = n => ONE[n] ?? (ONE[n] = wear(n));
