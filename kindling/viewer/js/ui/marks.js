// Words and small marks on the planet: the names of towns, a stitched ring round what is chosen, a pulse where something just happened.
// A sign that an event leaves on the map (layers/flows.js) has its word written beside it, or nobody could tell what a ring means.
// Nothing is written over the sky beside the planet, nor for a place at the rim, seen edge-on: there nobody could tell what it belongs to. On the map of the
// peoples each has its name across its own land, as in an atlas.
// The spots of ink beside the names are drawn by layers/flows.js, which also says where on the screen every town is (ctx.flows.towns). A place with
// fewer than some six people has none, or a faint one: it gets a small open ring here, or the road that leads there would end at nothing.
import * as THREE from 'three';
import { h, world, desk, folkCss, rgb, upper } from './kit.js';
import { M, groundRadius } from '../grid.js';
import { hits, arrange, standing, weight, boxAt, lineTo, led, crosses, AHEAD, STAY, COME, PLAIN } from './place.js';
import { create as createRealms } from './realms.js';

export function create(ctx) {
  const { bus, rig, grid, data, camera, view } = ctx, w = world(ctx), D = desk(ctx), v = new THREE.Vector3(), d = new THREE.Vector3(), e = new THREE.Vector3();
  const root = h('div', { 'aria-hidden': 'true' }); ctx.ui.root.prepend(root);
  const make = cls => { const label = h('span'), el = h(`div.pin.${cls}`, { hidden: true }, label); root.append(el); return { el, label, dir: new THREE.Vector3(), uid: -1, on: false, until: 0 }; };
  const ring = make('ring'), beats = [make('beat'), make('beat'), make('beat')];
  let chosen = null, next = 0, at = 0;
  const cellOf = s => !s ? -1 : s.kind === 'cell' ? s.id : s.kind === 'site' ? data.sites[s.id]?.cell ?? -1 : s.kind === 'event' ? (data.eventById.has(s.id) ? w.cell(data.eventById.get(s.id)) : -1) : s.kind === 'person' ? w.personRow(s.id)?.get('cell') ?? -1 : s.kind === 'people' ? seatOf(s.id)?.get('cell') ?? -1 : -1;
  /** Where the leader of a people lives, else its largest place. */
  function seatOf(root) { const f = w.frame(), S = data.S; if (!f) return null; const p = w.personRow(root, f), at = p && w.siteRow(p.get('site_uid'), f); if (at) return at; let big = 0, u = -1; for (let r = 0; r < f.sites.n; r++) if (f.sites.at(r, S.root_uid) === root && f.sites.at(r, S.pop) > big) { big = f.sites.at(r, S.pop); u = f.sites.at(r, S.uid); } return u < 0 ? null : w.siteRow(u, f); }
  const refresh = () => {
    const c = cellOf(chosen);
    ring.on = c >= 0;
    if (c < 0) return;
    grid.dir(c, ring.dir);
    ring.uid = chosen.kind === 'site' ? chosen.id : chosen.kind === 'event' ? data.eventById.get(chosen.id)?.site_uid ?? -1 : chosen.kind === 'person' ? w.personRow(chosen.id)?.get('site_uid') ?? -1 : chosen.kind === 'people' ? seatOf(chosen.id)?.get('uid') ?? -1 : -1;
    ring.label.textContent = chosen.kind === 'site' ? w.site(chosen.id) : chosen.kind === 'person' ? w.person(chosen.id) : chosen.kind === 'people' ? w.people(chosen.id, ctx.clock.step) : '';
  };
  const offs = [bus.on('marked', s => { chosen = s; refresh(); }), bus.on('moment', e => {
    const c = w.cell(e);
    if (c < 0) return;
    const b = beats[next++ % beats.length];
    e.site_uid >= 0 && ctx.home(e.site_uid, b.dir) || grid.dir(c, b.dir); b.uid = e.site_uid; b.on = true; b.until = performance.now() + 5200; b.el.classList.toggle('dark', w.dark(e));
    b.label.textContent = D.mode === 'wide' && e.site_uid >= 0 ? w.site(e.site_uid) : '';
  })];
  const put = p => {
    let show = p.on;
    if (show) {
      const n = p.uid >= 0 && !p.self ? ctx.roads?.seat.get(p.uid) : undefined, seat = n === undefined ? null : ctx.land?.now?.seat(n); e.copy(p.dir);
      if (seat) { e.set(seat.dir[0], seat.dir[1], seat.dir[2]); d.copy(e).multiplyScalar(groundRadius(seat.up)); } else d.copy(e).multiplyScalar(ctx.surface.radius(e));
      show = e.dot(rig.eye) > 1.0005;                                         // this side of the horizon
      if (show) {
        v.copy(d).project(camera);
        show = v.z < 1 && Math.abs(v.x) < 1.1 && Math.abs(v.y) < 1.1;
        if (show) style(p.el, `translate(${((v.x + 1) / 2 * view.w).toFixed(1)}px, ${((1 - v.y) / 2 * view.h).toFixed(1)}px)`);
      }
    }
    if (p.el.hidden === show) p.el.hidden = !show;
  };
  // ---- places with a handful of people ----------------------------------------------------------------------------------------------
  const specks = new Map(), few = q => q.seen && q.pop >= .5 && q.face > .1 && ctx.opts.marks !== false ? (1 - Math.min(1, q.show / .9)) * Math.min(1, Math.max(0, (62 - 300 * q.px) / 36)) * Math.min(1, Math.max(0, (2400 - rig.dist * 300) / 900)) * (q.disc ? 0 : 1) : 0;
  function small(all) {
    for (const s of specks.values()) s.on = false;
    for (const q of all) { const a = few(q); if (a < .02 || q.x < -9 || q.y < -9 || q.x > view.w + 9 || q.y > view.h + 9) continue; let s = specks.get(q.uid); if (!s) { const el = h('i.speck'); root.append(el); specks.set(q.uid, s = { el, on: true, a: -1 }); } s.on = true; style(s.el, `translate(${q.x.toFixed(1)}px, ${q.y.toFixed(1)}px)`); if (Math.abs(a - s.a) > .01) s.el.style.opacity = (s.a = a).toFixed(2); }
    for (const [uid, s] of specks) if (!s.on) { s.el.remove(); specks.delete(uid); }
  }
  // ---- names ----------------------------------------------------------------------------------------------------------------------
  // The great towns first; a name goes beside its spot (place.js), or where neighbours leave no room a little way off with a thin line to it. It stays
  // where it is while it can, and never lies on another name, on a spot, or under a panel. It keeps off the houses as they come to be seen, and goes when one is among them.
  // Between two layings it goes along with its spot. Whoever changes sides does not leap: a copy fades out where it was (`part`), and it comes up at the new place.
  const spot = [0, 0, 0, 0], tags = new Map(), boxes = [], hard = [], list = [], lines = []; let laidAt = 0, panelsAt = -1e9, still = !!ctx.app.opts.shot; if (still) root.className = 'still';
  const sheet = cls => { const el = h('div.name' + cls), line = h('i.lead', { hidden: true }); root.append(line, el); return { el, line, w: 0, h: 0, on: false, want: false, gone: performance.now() }; };
  // Whole points of the screen: between two of them the letters are smeared, and pale ones go grey.
  const snap = x => (Math.round(x * dpr) / dpr).toFixed(2), style = (el, s) => { if (el.put !== s) el.style.transform = el.put = s; }, move = (el, x, y) => style(el, `translate(${snap(x)}px, ${snap(y)}px)`); let dpr = 1;
  const drop = t => { t.el.remove(); t.line.remove(); };
  const tagOf = q => { let t = tags.get(q.uid); if (!t) { tags.set(q.uid, t = sheet('')); t.el.textContent = w.site(q.uid); Object.assign(t, { id: q.uid, q, at: -1, great: -1, o: 0, sizes: [], size() { let s = t.sizes[t.great]; if (!s) { s = [t.el.offsetWidth, t.el.offsetHeight]; if (s[0]) t.sizes[t.great] = s; } [t.w, t.h] = s; } }); } return t; };
  const put2 = (t, on, now) => { t.on = on; t.gone = now; t.fresh = 0; t.el.classList.toggle('on', on); t.line?.classList.toggle('on', on); };
  /** What is seen of t now stays behind and fades, drawn by draw(copy); t itself goes on with a new sheet, which comes up in the picture after next. */
  const ghosts = [], part = (t, draw, now) => { const { el, line } = t; ghosts.push({ ...t, draw, gone: now }); t.el = el.cloneNode(true); t.el.classList.remove('on'); if (line) { t.line = line.cloneNode(true); t.line.classList.remove('on'); root.append(t.line); line.classList.remove('on'); } root.append(t.el); el.classList.remove('on'); t.fresh = 2; };
  /** Gives t the place `to`, or none (-1), after a laying. */
  const settleAt = (t, to, draw, now) => { if (to < 0) { if (t.on) put2(t, false, now); return; } if (to !== t.at && !still && t.at >= 0 && (t.on || now - t.gone < 300)) { part(t, draw, now); t.on = true; t.gone = now; } else if (!t.on) { if (now - t.gone > 400) t.o = 0; put2(t, true, now); } if (to !== t.at) { t.at = to; t.o = 0; } };
  /** How far a name keeps from its spot goes over gently from one value to the next (a town that is chosen has a wide ring). */
  const ease = (t, goal) => t.o = still || !t.o || Math.abs(goal - t.o) < .5 ? goal : t.o + (goal - t.o) * .25;
  /** Where a place lies on the screen that nobody tells of any more, while its name fades: [x, y]. */
  const lost = dir => { v.copy(dir).multiplyScalar(ctx.surface.radius(dir)).project(camera); return [(v.x + 1) / 2 * view.w, (1 - v.y) / 2 * view.h]; };
  /** Draws the line [x, y, u, v] to a name that stands off, or none. */
  const lead = (t, l) => { if (t.line.hidden !== !l) t.line.hidden = !l; if (!l) return; const a = l[2] - l[0], b = l[3] - l[1]; const s = `translate(${l[0].toFixed(1)}px, ${l[1].toFixed(1)}px) rotate(${Math.atan2(b, a).toFixed(4)}rad)`; if (t.line.put !== s || t.long !== l[2] - l[0]) { t.long = l[2] - l[0]; t.line.style.width = Math.hypot(a, b).toFixed(1) + 'px'; style(t.line, s); } };
  let named = [null, -1]; const townOf = id => { if (named[0] !== id) named = [id, w.town(data.eventById.get(id))]; return named[1]; };
  /** From the spot to the middle of the near edge of its name, in pixels. */
  const rimOf = q => Math.max(q.r, q.disc || 0), offOf = q => Math.max(rimOf(q) + 5, 75 * q.px + 9, chosen && q.uid === ring.uid ? 28 : 0);
  /** Does this pixel show the planet, and not the sky beside it? */
  const onGlobe = (x, y) => { const t = Math.tan(rig.fov * Math.PI / 360) / (view.h / 2), a = (x - view.w / 2 - rig.shift.x) * t, b = (view.h / 2 + rig.shift.y - y) * t, E = rig.eye; v.copy(rig.back).multiplyScalar(-1).addScaledVector(rig.right, a).addScaledVector(rig.up, b); const m = v.dot(E); return m < 0 && m * m > (E.lengthSq() - 1) * v.lengthSq(); };
  const landed = b => onGlobe(b[0], b[1]) && onGlobe(b[2], b[1]) && onGlobe(b[0], b[3]) && onGlobe(b[2], b[3]);
  /** Is a box so far within the picture, and clear of the panels? */
  const fits = (b, R) => b[0] >= R.edge && b[1] >= R.edge && b[2] <= view.w - R.edge && b[3] <= view.h - R.edge && !hard.some(q => hits(b, q, R.hard)) && ground(b, R);
  /** Is a word there on the planet? One that is there may touch the rim, a new one keeps off it. */
  let whole = false; const ground = (b, R) => { if (whole) return true; const p = R === PLAIN || R.plain ? 0 : R.edge < 0 ? -5 : 6; return landed([b[0] - p, b[1] - p, b[2] + p, b[3] + p]); };
  /** How squarely one looks at the place of an event: 0 at the rim. */
  const faceOf = x => { const s = x.e.site_uid >= 0 && ctx.home(x.e.site_uid, d), c = s ? 0 : w.cell(x.e); if (!s) { if (c < 0) return 0; grid.dir(c, d); } e.copy(d).sub(rig.eye); return -d.dot(e) / e.length(); };
  function panels(now) {
    if (now - panelsAt < 900) return; panelsAt = now; hard.length = 0;
    const add = el => { if (el.getAttribute('aria-hidden') === 'true' || el.classList?.contains('toasts')) return; const r = el.getBoundingClientRect(); if (!r.width || !r.height) return; if (r.width > view.w * .9 && r.height > view.h * .6 || getComputedStyle(el).pointerEvents === 'none' && el.children.length > 0 && el.dataset.slot) { for (const k of el.children) add(k); return; } hard.push([r.left, r.top, r.right, r.bottom]); };
    for (const el of ctx.ui.root.children) add(el);
  }
  // How the map moved since names were laid last; `drift` writes down how fast each spot goes (q.vx, q.vy); a hand that pauses will go on, so the speed dies away over half a second.
  const S = { hard, boxes, lines, still, landed: ground, W: 0, H: 0, moving: false, closing: 0, mixing: false, rest: false }, last = { at: 0, n: 0, calm: 0, quiet: 0, dist: 0, key: [], right: new THREE.Vector3() }; let farOff = false;
  const drift = (q, x, y, s) => { const known = s && q.laid === last.n - 1, u = known ? (x - q.lx) / s : 0, v = known ? (y - q.ly) / s : 0, goes = Math.abs(u) + Math.abs(v) > 4; if (!known || last.quiet > 3 || Math.hypot(u, v) > Math.hypot(q.vx, q.vy) * .85) { q.vx = u; q.vy = v; } else { q.vx *= .85; q.vy *= .85; } q.lx = x; q.ly = y; q.laid = last.n; if (goes && x > 0 && y > 0 && x < view.w && y < view.h) S.moving = true; };
  /** Has anything changed that could move a name? If not, there is nothing to lay. */
  function stirred(now) {
    const E = rig.eye, R = rig.right, k = last.key, l = [E.x, E.y, E.z, R.x, R.y, R.z, rig.shift.x, rig.shift.y, view.w, view.h, view.t, ctx.opts.overlay, ctx.opts.marks, ctx.opts.names, chosen, ctx.flows.towns.length]; let same = l.length === k.length; for (let i = 0; same && i < l.length; i++) same = l[i] === k[i];
    if (!same) { last.key = l; last.calm = 0; } else if (last.calm > 5 && now - last.full < 700) { last.at = now; return false; } last.calm++; last.full = now; return true;
  }
  const drawTown = t => { const q = t.q, all = ctx.flows.towns, [x, y] = q.seen && q.stamp === all[0]?.stamp ? [q.x, q.y] : lost(q.dir), b = boxAt(t.at, x, y, ease(t, offOf(q)), t.w, t.h, spot); move(t.el, b[0], b[1]); lead(t, led(t.at) ? lineTo(b, x, y, rimOf(q)) : null); };
  const live = (t, now) => { if (t.fresh && !--t.fresh) { t.el.classList.add('on'); t.line?.classList.add('on'); } return t.on || now - t.gone < 400; };
  function names(now) {
    const F = ctx.flows, all = F?.towns; if (!all) return; dpr = devicePixelRatio || 1; small(all); seekOn(); const near = 300, show = ctx.opts.marks !== false && ctx.opts.names !== false;
    if (now - laidAt > (still ? 0 : 160) && (stirred(now) || still || !laidAt)) {
      laidAt = now; panels(now); const over = Array.isArray(ctx.opts.overlay) ? ctx.opts.overlay[0] : ctx.opts.overlay, wide = D.mode === 'wide', km = rig.dist * 300, dt = (now - last.at) / 1000, s = !still && dt < 1 ? dt : 0; last.at = now; last.n++;
      S.W = view.w; S.H = view.h; S.moving = false; for (const q of all) if (q.seen) drift(q, q.x, q.y, s); S.closing = s && last.dist ? Math.log(rig.dist / last.dist) / s : 0; S.mixing = S.closing > .03 || s > 0 && last.right.distanceTo(rig.right) / s > .05; last.dist = rig.dist; last.right.copy(rig.right); if (view.t !== last.t) { last.t = view.t; S.moving = true; } last.quiet = S.moving ? 0 : last.quiet + 1;          // time that passes moves names as the hand does
      if (S.moving || ctx.clock.playing) last.calm = 0; S.rest = last.calm > 3; S.settle = last.calm === 4; S.s = s; S.moving = last.quiet < 4;
      whole = false; whole = onGlobe(0, 0) && onGlobe(view.w, 0) && onGlobe(0, view.h) && onGlobe(view.w, view.h);
      list.wide = list.some(t => t.q.pop < 4); list.length = boxes.length = lines.length = 0; farOff = km > (farOff && !still ? 1400 : 1500); const sel = chosen?.kind === 'site' ? chosen.id : chosen?.kind === 'event' && data.eventById.has(chosen.id) ? townOf(chosen.id) : -1, least = km < (list.wide ? 560 : 500) ? .5 : 4; S.most = Math.round((wide ? 30 : 16) * (farOff ? .65 : 1)); S.leads = wide ? 12 : 7;
      if (show) for (const q of all) {
        const old = tags.get(q.uid), on = !still && old?.on; if (!q.seen || q.face < (on ? .07 : .1) || (q.pop < least * (on ? !S.rest && old.age < 2 ? .1 : .7 : 1) || !on && ctx.clock.playing && !still && q.b < least) && q.uid !== sel || near * q.px > (on ? 300 : 270)) continue; const may = still ? q.x < 4 || q.y < 4 || q.x > view.w - 4 || q.y > view.h - 4 ? 0 : 2 : standing(q, S), far = still ? 0 : 80 + (Math.abs(q.vx) + Math.abs(q.vy)) * AHEAD;
        // (a name of a place that is dying out is there for 2 s at least: a flash nobody can read)
        // spots that are about to come in count already: a name that lay where one is coming would have to go
        if ((may || !still && q.x > -far && q.y > -far && q.x < view.w + far && q.y < view.h + far) && (q.show > .3 || q.disc || specks.has(q.uid))) { const r = rimOf(q) + 1; boxes.push([q.x - r, q.y - r, q.x + r, q.y + r, q.uid, true, q.vx, q.vy]); } if (!may) continue;
        const t = tagOf(q), keep = on ? S.rest ? .9 : .5 : 1, held = on && !S.rest && now - t.sized < 6000, great = held ? t.great : q.pop > 260 * (t.great > 1 ? keep : 1) ? 2 : q.pop > 70 * (t.great > 0 ? keep : 1) ? 1 : 0;          // letters do not change their size to and fro while time is pulled: every 6 s at most
        if (!on) t.sized = now; if (t.great !== great) { t.sized = now; if (on) { t.o = ease(t, offOf(q)); part(t, drawTown, now); } t.great = great; t.el.dataset.great = great; t.w = 0; if (on) t.size(); }
        list.push(Object.assign(t, { q, may: may > 1, lead: near * q.px < 34, x: q.x, y: q.y, vx: q.vx, vy: q.vy, r: rimOf(q), off: offOf(q), was: still || !t.on ? -1 : t.at, heavy: q.uid === sel ? 1e9 : weight(q.pop, on, S, t.age) }));
      }
      for (const q of ctx.measure?.covered || []) boxes.push([q[0], q[1], q[2], q[3], -2]);
      list.sort((a, b) => b.heavy - a.heavy || a.id - b.id); for (const t of tags.values()) t.to = -1; const later = realms(now, show && over === 'folk', km, all);
      arrange(list, S); later();
      for (const [uid, t] of tags) { settleAt(t, t.to, drawTown, now); if (!t.on && now - t.gone > 20000) { drop(t); tags.delete(uid); } }
      wording(now, show, s); ring.label.hidden = !!tags.get(ring.uid)?.on;
    }
    for (const t of lands.values()) if (t.a && live(t, now)) drawLand(t);
    for (const t of words.values()) if (t.at >= 0 && live(t, now)) drawWord(t);
    for (const t of tags.values()) if (t.at >= 0 && live(t, now)) drawTown(t);
    for (let i = ghosts.length; i--;) { const t = ghosts[i]; if (now - t.gone > 400) { t.el.remove(); t.line?.remove(); ghosts.splice(i, 1); } else t.draw(t); }
  }
  // ---- the peoples' names across their lands (realms.js) -------------------------------------------------------------------------------------
  // Room is looked for when the picture has changed, a little in every picture; meanwhile a name goes along with the nearest of its towns.
  const lands = new Map(), room = createRealms(ctx), run = it => { let s; do s = it.next(); while (!s.done); return s.value; }; let roomAt = 0, roomKey = '', seek = null, G = [];
  const drawLand = t => { const x = t.a.x, y = t.a.y; move(t.el, x + t.dx - t.w / 2, y + t.dy - t.h / 2); lead(t, t.lead && [x + t.lead[0], y + t.lead[1], x + t.lead[2], y + t.lead[3]]); };
  /** Finds the place of one people's name and hangs it on its nearest town. spots: where the towns were on the screen when the land was read. */
  function* settle(g, beside, spots, boxes, lines) {
    const t = lands.get(g.id), at = q => spots.get(q.uid) || q, A0 = t && t.on && !still && t.a && at(t.a), now = performance.now(); if (!t?.name) return true;
    const more = A0 || still ? 1 : 1 + Math.max(0, S.closing) * AHEAD, p = yield* room.find(g.id, ...[...t.sizes[0], ...t.sizes[1]].map(v => v * more), [g.x / g.pop, g.y / g.pop], A0 ? { x: A0.x + t.dx, y: A0.y + t.dy, small: t.small, lead: t.lead && t.lead.map((v, i) => v + (i % 2 ? A0.y : A0.x)) } : null, hard, boxes, lines, beside, !still); if (!p) { if (beside) t.gone0 = true; return false; }
    const close = (x, y) => g.at.reduce((a, b) => Math.hypot(at(b).x - x, at(b).y - y) < Math.hypot(at(a).x - x, at(a).y - y) ? b : a); t.gone0 = false;
    if (p.stays) { if (!g.at.includes(t.a)) { const a = close(A0.x + t.dx, A0.y + t.dy), x = t.a.x - a.x, y = t.a.y - a.y; t.dx += x; t.dy += y; if (t.lead) t.lead = t.lead.map((v, i) => v + (i % 2 ? y : x)); t.a = a; } return true; }          // hung on another town, it stays where it is
    if (A0) { part(t, drawLand, now); t.on = true; }          // it does not leap: it comes up anew where it goes
    const a = close(p.x, p.y), A = at(a); t.a = a; t.dx = p.x - A.x; t.dy = p.y - A.y; t.lead = p.lead && p.lead.map((v, i) => v - (i % 2 ? A.y : A.x)); t.small = p.small; t.el.classList.toggle('less', p.small); [t.w, t.h] = t.sizes[+p.small]; return true;
  }
  /** May a people's name that is not there come up? Not while it still fades; once it has lost its place in a moving map, not for a while, for its land is then hardly wide enough; and only where it will still be in the picture in a moment. */
  const comes = (t, now) => { if (now - t.gone < (S.moving ? 3000 : 400)) return false; const b = boxOf(t), x = b[6] * AHEAD, y = b[7] * AHEAD; return fits([b[0] + x, b[1] + y, b[2] + x, b[3] + y], STAY); };
  /** May a people's name beside its land stand where it is before the towns are asked? The smaller of these go round it then; the greatest and the spots do not. */
  const holds = t => { const b = boxOf(t), l = lineOf(t), q = [0, 0, 0, 0]; return fits(b, STAY) && !boxes.some(o => hits(b, o, 0) || crosses(o, ...l, -1)) && !list.slice(0, 5).some(o => o.was >= 0 && (boxAt(o.was, o.x, o.y, o.off, o.w, o.h, q), hits(b, q, 0) || crosses(q, ...l, -1))); };
  /** And a new one must not have a name or a spot run into it at once. */
  const lasts = b => !boxes.some(o => o.length > 7 && crosses([o[0] - b[2] + b[0], o[1] - b[3] + b[1], o[2], o[3]], b[0], b[1], b[0] + (b[6] - o[6]) * AHEAD, b[1] + (b[7] - o[7]) * AHEAD));
  const boxOf = t => { const x = t.a.x + t.dx, y = t.a.y + t.dy; return [x - t.w / 2, y - t.h / 2, x + t.w / 2, y + t.h / 2, -3, false, t.a.vx || 0, t.a.vy || 0]; }, lineOf = t => t.lead.map((v, i) => v + (i % 2 ? t.a.y : t.a.x));
  function* search(G, folk, stamp, boxes, lines) { const spots = new Map(G.flatMap(g => g.at.map(q => [q.uid, { x: q.x, y: q.y }]))), taken = boxes.filter(b => b[4] !== -3), late = [], own = taken.filter(b => b[5] || b[4] === -2); yield* room.survey(folk, stamp); for (const g of G) { const t = lands.get(g.id); if (yield* settle(g, false, spots, own, [])) { if (t?.a) { const A = spots.get(t.a.uid) || t.a, x = A.x + t.dx, y = A.y + t.dy, b = [x - t.w / 2, y - t.h / 2, x + t.w / 2, y + t.h / 2, -3]; own.push(b); taken.push(b); } } else late.push(g); }
    for (const g of late) { const t = lands.get(g.id); if (yield* settle(g, true, spots, taken, lines)) { const A = spots.get(t.a.uid) || t.a, x = A.x + t.dx, y = A.y + t.dy; taken.push([x - t.w / 2, y - t.h / 2, x + t.w / 2, y + t.h / 2, -3]); lines.push(t.lead.map((v, i) => v + (i % 2 ? A.y : A.x))); } } }
  /** A little of the search in every picture: a twelfth of its time. */
  let seekAt = 0; const seekOn = () => { const t0 = performance.now(), most = Math.max(1.5, Math.min(1500, t0 - seekAt) / 12); seekAt = t0; if (!seek) return; while (performance.now() - t0 < most) if (seek.next().done) { seek = null; laidAt = 0; break; } };
  function realms(now, on, km, all) {
    const f = on && km > 25 && km < 2600 ? w.frame() : null, by = new Map(), folk = [];
    if (f) for (const q of all) { if (q.pop < .5) continue; const r = f.sites.find(q.uid); if (r < 0) continue; const root = f.sites.at(r, data.S.root_uid), id = data.dyes.people(root, f.step) ?? root, g = by.get(id) || by.set(id, { id, root, hue: f.sites.at(r, data.S.folk), pop: 0, x: 0, y: 0, at: [] }).get(id); folk.push({ dir: q.dir, pop: q.pop, who: id }); if (!q.seen || q.face < .2 || q.x < 0 || q.y < 0 || q.x > view.w || q.y > view.h) continue; g.pop += q.pop; g.x += q.x * q.pop; g.y += q.y * q.pop; g.at.push(q); }
    const much = g => g.pop * (!still && lands.get(g.id)?.on ? 1.3 : 1); G = [...by.values()].filter(g => g.at.length).sort((a, b) => much(b) - much(a) || a.id - b.id).slice(0, D.mode === 'wide' ? 12 : 7); const here = new Set(G.map(g => g.id));
    for (const g of G) {
      let t = lands.get(g.id); if (!t) { lands.set(g.id, t = sheet('.realm')); Object.assign(t, { gone: -1e9, name: '', a: null, dx: 0, dy: 0, lead: null, small: false }); }
      const name = upper(w.people(g.root, f.step).replace(/^the /i, '')); if (name !== t.name) { t.el.textContent = t.name = name; const c = rgb(folkCss(ctx, g.hue)); let k = .6, pale; do { k -= .05; pale = c.map((v, i) => Math.round(v * k + [255, 246, 226][i] * (1 - k))); } while (k > .1 && pale[0] * .3 + pale[1] * .59 + pale[2] * .11 < 192); t.el.style.color = `rgb(${pale.join(' ')})`; t.line.style.background = t.el.style.color; t.sizes = [false, true].map(s => { t.el.classList.toggle('less', s); return [t.el.offsetWidth, t.el.offsetHeight]; }); t.el.classList.toggle('less', t.small); if (!t.sizes[0][0]) t.name = ''; [t.w, t.h] = t.sizes[+t.small]; }
    }
    const late = []; if (f && still) { const spots = new Map(all.map(q => [q.uid, q])); run(room.survey(folk, f.i)); for (const g of G) if (!run(settle(g, false, spots, boxes, lines))) late.push(g); else if (lands.get(g.id).a) boxes.push(boxOf(lands.get(g.id))); }
    for (const [id, t] of lands) { t.want = here.has(id) && !!t.a && t.a.seen && !t.gone0; if (t.want && !t.on && !still && !comes(t, now)) t.want = false; if (t.want && !still) { if (t.lead) { late.push(t); t.held = t.on && holds(t); if (t.held) { boxes.push(boxOf(t)); lines.push(lineOf(t)); } } else if (!fits(boxOf(t), t.on ? STAY : COME)) t.want = false; else boxes.push(boxOf(t)); } }
    // those with a line come after the towns have their names
    return () => {
      if (still) for (const g of late) { const t = lands.get(g.id); if (t.want = run(settle(g, true, new Map(all.map(q => [q.uid, q])), boxes, lines)) && !!t.a) { boxes.push(boxOf(t)); lines.push(lineOf(t)); } }
      else for (const t of late) { if (t.held) continue; const b = boxOf(t), l = lineOf(t); if (boxes.some(q => hits(b, q, t.on ? 0 : 3) || q[4] !== -3 && crosses(q, ...l, -1)) || !fits(b, t.on ? STAY : COME) || !t.on && !lasts(b)) { t.want = false; roomKey = ''; } else { boxes.push(b); lines.push(l); } }
      const E = rig.eye, key = f ? [f.i, E.x.toFixed(4), E.y.toFixed(4), E.z.toFixed(4), rig.right.x.toFixed(3), rig.right.y.toFixed(3), rig.right.z.toFixed(3), hard.length].join() : ''; if (!f) { seek = null; roomKey = ''; } else if (!still && !seek && key !== roomKey && now - roomAt > 300) { roomKey = key; roomAt = now; seek = search(G, folk, f.i, boxes.slice(), lines.filter(l => !late.some(t => t.want && l.join() === lineOf(t).join()))); }
      for (const [id, t] of lands) { if (t.want !== t.on) put2(t, t.want, now); if (!t.on && !here.has(id) && now - t.gone > 3000) { drop(t); lands.delete(id); } }
    };
  }
  // ---- what the signs of events mean: a word at each of the strongest -------------------------------------------------------------------
  const WORD = { first_people: 'First people', site_founded: 'New town', site_abandoned: 'Abandoned', invention: 'Invention', first_of_kind: 'New machine', machine_built: 'Machine built', machine_burst: 'Machine burst', machine_worn_out: 'Machine worn out', knowhow_lost: 'Craft forgotten', famine: 'Famine', cold_deaths: 'Deadly cold', epidemic: 'Sickness', quake: 'Earthquake', eruption: 'Eruption', flood: 'Flood', drought: 'Drought', freeze: 'Great frost', fire: 'Wildfire', leader_rises: 'New leader', leader_dies: 'Leader dies', split: 'Followers split', merge: 'Followers join', raid: 'Raid', conquest: 'Conquest', mine_dry: 'Mine exhausted', trade_opened: 'Trade begins', new_material: 'New material', pop_record: 'Largest town yet', god_act: 'Act of god', meteor: 'Meteor', collapse: 'Rule collapses' };
  const words = new Map(), awayOf = x => Math.max(chosen?.kind === 'event' && chosen.id === x.e.id ? 25 : 11, Math.min(x.r * .8, 25)) + 3, UNDER = [3, 2, 0, 1];          // near enough that it cannot be taken for the word of something else; below, above, right, left
  const W0 = { hard: 4, box: 2, line: 1, near: 0, edge: 6, plain: true }, W1 = { ...COME, box: 4, near: 0 }, W2 = { ...STAY, near: 0 }, said = [];
  const drawWord = t => { const x = t.sign; let px = x.px, py = x.py; if (!ctx.flows.signs.includes(x)) { if (x.e.site_uid >= 0 && ctx.home(x.e.site_uid, d) || w.cell(x.e) >= 0 && grid.dir(w.cell(x.e), d)) [px, py] = lost(d); if (x.m.s > 2 && x.m.s < 6) py -= x.r + 9; } const b = boxAt(t.at, px, py, ease(t, awayOf(x)), t.w, t.h, spot); move(t.el, b[0], b[1]); };
  function wording(now, show, s) {
    for (const t of words.values()) t.to = -1; said.length = 0; const wide = D.mode === 'wide', two = t => { for (const o of said) if (o !== t && o.to >= 0 && o.text === t.text && Math.hypot(o.x - t.x, o.y - t.y) < (still ? 160 : t.on ? 135 : 175)) return true; return false; };          // once is enough for several of a kind side by side
    if (show) for (const x of ctx.flows.signs) {
      let t = words.get(x.e.id); const on = !still && !!t?.on; drift(x, x.px, x.py, s); if (!(x.word > (on ? .1 : ctx.clock.playing && !still ? .5 : .16)) || faceOf(x) <= (on ? .24 : .3)) continue; const text = WORD[w.kind(x.e)]; if (!text) continue;
      const may = still ? x.px > 4 && x.py > 4 && x.px < view.w - 4 && x.py < view.h - 4 ? 2 : 0 : standing({ x: x.px, y: x.py, vx: x.vx, vy: x.vy }, S); if (!may) continue;
      if (!t) { const el = h('div.name', text); el.dataset.event = x.e.id; el.style.fontStyle = 'italic'; el.style.fontSize = '14px'; el.style.fontWeight = '400'; root.append(el); words.set(x.e.id, t = { id: 'e' + x.e.id, el, text, w: 0, h: 0, at: -1, o: 0, on: false, gone: now, order: UNDER, bar: two, size() { t.w = t.el.offsetWidth; t.h = t.el.offsetHeight; } }); }
      t.sign = x; t.x = x.px; t.y = x.py; t.vx = x.vx; t.vy = x.vy; t.r = x.r; t.off = awayOf(x); t.was = on ? t.at : -1; t.may = may > 1; t.heavy = x.word * (on ? ctx.clock.playing ? 9 : 1.5 : 1); said.push(t);          // while time runs news come thick and fast: who has a word keeps it, or nobody could read any
    }
    said.sort((a, b) => b.heavy - a.heavy || a.sign.e.id - b.sign.e.id); arrange(said, { ...S, settle: false, most: wide ? 6 : 3, leads: 0, room: still ? W0 : W1, stay: W2 });
    for (const [id, t] of words) { settleAt(t, t.to, drawWord, now); if (!t.on && now - t.gone > 3000) { t.el.remove(); words.delete(id); } }
  }
  return {
    update() {
      const now = performance.now();
      if (ring.self && !ctx.crew?.where?.(chosen?.id, ring.dir)) at = 0;
      if (now - at > 400) { at = now; if (chosen?.kind === 'person' || chosen?.kind === 'people') refresh(); }
      // the person themselves, when they can be seen
      const self = chosen?.kind === 'person' && rig.dist < 1500 * M && ctx.crew?.where?.(chosen.id, ring.dir); ring.self = !!self; if (self) ring.label.textContent = '';                    // the crowd already shows the name
      ring.el.classList.toggle('small', !!self);
      put(ring); names(now);
      for (const b of beats) { if (b.on && now > b.until) b.on = false; put(b); }
    },
    dispose() { offs.forEach(f => f()); root.remove(); }
  };
}
