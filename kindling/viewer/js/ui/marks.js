// Words and small marks on the planet: the names of towns, a stitched ring round what is chosen, a pulse where something just happened.
// A sign that an event leaves on the map (layers/flows.js) has its word written beside it, or nobody could tell what a ring means.
// Nothing is written over the sky beside the planet, nor for a place at the rim, seen edge-on: there nobody could tell what it belongs to. On the map of the
// peoples each has its name across its own land, as in an atlas.
// The spots of ink beside the names are drawn by layers/flows.js, which also says where on the screen every town is (ctx.flows.towns). A place with
// fewer than some six people has none, or a faint one: it gets a small open ring here, or the road that leads there would end at nothing.
import * as THREE from 'three';
import { h, world, desk, folkCss, rgb, upper } from './kit.js';
import { M, groundRadius } from '../grid.js';
import { hits, place, boxAt, lineTo, led, crosses } from './place.js';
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
  const spot = [0, 0, 0, 0], tags = new Map(), boxes = [], hard = [], list = [], lines = [], SIDES = [[1, 0], [-1, 0], [0, -1], [0, 1]]; let laidAt = 0, panelsAt = -1e9, still = !!ctx.app.opts.shot; if (still) root.className = 'still';
  const sheet = cls => { const el = h('div.name' + cls), line = h('i.lead', { hidden: true }); root.append(line, el); return { el, line, w: 0, h: 0, on: false, want: false, gone: performance.now() }; };
  // Whole points of the screen: between two of them the letters are smeared, and pale ones go grey.
  const snap = x => (Math.round(x * dpr) / dpr).toFixed(2), style = (el, s) => { if (el.put !== s) el.style.transform = el.put = s; }, move = (el, x, y) => style(el, `translate(${snap(x)}px, ${snap(y)}px)`); let dpr = 1;
  const drop = t => { t.el.remove(); t.line.remove(); };
  const tagOf = q => { let t = tags.get(q.uid); if (!t) { tags.set(q.uid, t = sheet('')); t.el.textContent = w.site(q.uid); Object.assign(t, { q, at: -1, great: -1 }); } return t; };
  const put2 = (t, on, now) => { t.on = on; t.gone = now; t.el.classList.toggle('on', on); t.line.classList.toggle('on', on); };
  /** Draws the line [x, y, u, v] to a name that stands off, or none. */
  const lead = (t, l) => { if (t.line.hidden !== !l) t.line.hidden = !l; if (!l) return; const a = l[2] - l[0], b = l[3] - l[1]; const s = `translate(${l[0].toFixed(1)}px, ${l[1].toFixed(1)}px) rotate(${Math.atan2(b, a).toFixed(4)}rad)`; if (t.line.put !== s || t.long !== l[2] - l[0]) { t.long = l[2] - l[0]; t.line.style.width = Math.hypot(a, b).toFixed(1) + 'px'; style(t.line, s); } };
  let named = [null, -1]; const townOf = id => { if (named[0] !== id) named = [id, w.town(data.eventById.get(id))]; return named[1]; };
  /** From the spot to the middle of the near edge of its name, in pixels. */
  const rimOf = q => Math.max(q.r, q.disc || 0), offOf = q => Math.max(rimOf(q) + 5, 75 * q.px + 9, chosen && q.uid === ring.uid ? 28 : 0);
  /** Does this pixel show the planet, and not the sky beside it? */
  const onGlobe = (x, y) => { const t = Math.tan(rig.fov * Math.PI / 360) / (view.h / 2), a = (x - view.w / 2 - rig.shift.x) * t, b = (view.h / 2 + rig.shift.y - y) * t, E = rig.eye; v.copy(rig.back).multiplyScalar(-1).addScaledVector(rig.right, a).addScaledVector(rig.up, b); const m = v.dot(E); return m < 0 && m * m > (E.lengthSq() - 1) * v.lengthSq(); };
  const landed = b => onGlobe(b[0], b[1]) && onGlobe(b[2], b[1]) && onGlobe(b[0], b[3]) && onGlobe(b[2], b[3]);
  const fits = b => b[0] >= 6 && b[1] >= 6 && b[2] <= view.w - 6 && b[3] <= view.h - 6 && landed(b);
  /** How squarely one looks at the place of an event: 0 at the rim. */
  const faceOf = x => { const s = x.e.site_uid >= 0 && ctx.home(x.e.site_uid, d), c = s ? 0 : w.cell(x.e); if (!s) { if (c < 0) return 0; grid.dir(c, d); } e.copy(d).sub(rig.eye); return -d.dot(e) / e.length(); };
  function panels(now) {
    if (now - panelsAt < 900) return; panelsAt = now; hard.length = 0;
    const add = el => { if (el.getAttribute('aria-hidden') === 'true' || el.classList?.contains('toasts')) return; const r = el.getBoundingClientRect(); if (!r.width || !r.height) return; if (r.width > view.w * .9 && r.height > view.h * .6 || getComputedStyle(el).pointerEvents === 'none' && el.children.length > 0 && el.dataset.slot) { for (const k of el.children) add(k); return; } hard.push([r.left, r.top, r.right, r.bottom]); };
    for (const el of ctx.ui.root.children) add(el);
  }
  function names(now) {
    const F = ctx.flows, all = F?.towns; if (!all) return; dpr = devicePixelRatio || 1; small(all); seekOn(); const near = 300, show = ctx.opts.marks !== false && ctx.opts.names !== false;
    if (now - laidAt > (still ? 0 : 160)) {
      laidAt = now; panels(now); const over = Array.isArray(ctx.opts.overlay) ? ctx.opts.overlay[0] : ctx.opts.overlay; list.wide = list.some(q => q.pop < 4); list.length = boxes.length = lines.length = 0; const sel = chosen?.kind === 'site' ? chosen.id : chosen?.kind === 'event' && data.eventById.has(chosen.id) ? townOf(chosen.id) : -1, km = rig.dist * 300, least = km < (list.wide ? 560 : 500) ? .5 : 4, most = Math.round((D.mode === 'wide' ? 30 : 16) * (km > 1500 ? .65 : 1));
      if (show) for (const q of all) { if (!q.seen || q.face < (tags.get(q.uid)?.on ? .07 : .1) || q.pop < least && q.uid !== sel || q.x < 4 || q.y < 4 || q.x > view.w - 4 || q.y > view.h - 4 || near * q.px > (tags.get(q.uid)?.on ? 300 : 270)) continue; list.push(q); if (q.show > .3 || q.disc || specks.has(q.uid)) { const r = rimOf(q) + 1; boxes.push([q.x - r, q.y - r, q.x + r, q.y + r, q.uid, true]); } }
      for (const q of ctx.measure?.covered || []) boxes.push([q[0], q[1], q[2], q[3], -2]);
      const rank = q => (q.uid === sel ? 1e9 : 0) + q.pop * (!still && tags.get(q.uid)?.on ? 1.15 : 1); list.sort((a, b) => rank(b) - rank(a) || a.uid - b.uid); for (const t of tags.values()) t.want = false; let n = 0, off = 0; const later = realms(now, show && over === 'folk', km, all);
      for (const q of list) {
        if (n >= most) break; const t = tagOf(q); t.q = q; const great = q.pop > 260 ? 2 : q.pop > 70 ? 1 : 0; if (t.great !== great) { t.great = great; t.el.dataset.great = great; t.w = 0; } if (!t.w) { t.w = t.el.offsetWidth; t.h = t.el.offsetHeight; if (!t.w) continue; }
        const at = place({ id: q.uid, x: q.x, y: q.y, r: rimOf(q), off: offOf(q), w: t.w, h: t.h, was: still || !t.on ? -1 : t.at, lead: off < (D.mode === 'wide' ? 12 : 7) && near * q.px < 34 }, hard, boxes, lines, fits);
        if (at < 0) continue; n++; const box = boxAt(at, q.x, q.y, offOf(q), t.w, t.h, [0, 0, 0, 0, q.uid]); box[4] = -5; boxes.push(box); if (led(at)) { off++; lines.push(lineTo(box, q.x, q.y, rimOf(q))); } if (at !== t.at && !still && t.at >= 0 && (t.on || now - t.gone < 260)) continue; t.at = at; t.want = true;                       // to change sides it goes out first
      }
      later();
      for (const [uid, t] of tags) { if (t.want !== t.on) put2(t, t.want, now); if (!t.on && now - t.gone > 20000) { drop(t); tags.delete(uid); } }
      wording(now, show); ring.label.hidden = !!tags.get(ring.uid)?.on;
    }
    for (const t of lands.values()) if (t.a && (t.on || now - t.gone < 400)) { const x = t.a.x, y = t.a.y; move(t.el, x + t.dx - t.w / 2, y + t.dy - t.h / 2); lead(t, t.lead && [x + t.lead[0], y + t.lead[1], x + t.lead[2], y + t.lead[3]]); }
    for (const t of words.values()) if (t.on || now - t.gone < 400) { const b = wordAt(t, t.side, spot); move(t.el, b[0], b[1]); }
    for (const t of tags.values()) { if (t.at < 0 || !t.on && now - t.gone > 400) continue; const q = t.q, b = boxAt(t.at, q.x, q.y, offOf(q), t.w, t.h, spot); move(t.el, b[0], b[1]); lead(t, led(t.at) ? lineTo(b, q.x, q.y, rimOf(q)) : null); }
  }
  // ---- the peoples' names across their lands (realms.js) -------------------------------------------------------------------------------------
  // Room is looked for when the picture has changed, a little in every picture; meanwhile a name goes along with the nearest of its towns.
  const lands = new Map(), room = createRealms(ctx), whole = it => { let s; do s = it.next(); while (!s.done); return s.value; }; let roomAt = 0, roomKey = '', seek = null, G = [];
  /** Finds the place of one people's name and hangs it on its nearest town. spots: where the towns were on the screen when the land was read. */
  function* settle(g, beside, spots, boxes, lines) {
    const t = lands.get(g.id), at = q => spots.get(q.uid), a0 = t && t.on && !still && t.a && at(t.a); if (!t?.name) return true;
    const p = yield* room.find(g.id, ...t.sizes[0], ...t.sizes[1], [g.x / g.pop, g.y / g.pop], a0 ? { x: a0.x + t.dx, y: a0.y + t.dy } : null, hard, boxes, lines, beside); if (!p) { if (beside) t.a = null; return false; }
    const a = g.at.reduce((a, b) => Math.hypot(at(b).x - p.x, at(b).y - p.y) < Math.hypot(at(a).x - p.x, at(a).y - p.y) ? b : a), A = at(a); if (t.on && a0 && Math.hypot(p.x - a0.x - t.dx, p.y - a0.y - t.dy) > 24) { t.on = false; t.el.style.transition = t.line.style.transition = 'none'; t.el.classList.remove('on'); t.line.classList.remove('on'); void t.el.offsetWidth; t.el.style.transition = t.line.style.transition = ''; }          // it does not leap: it comes up anew where it goes
    t.a = a; t.dx = p.x - A.x; t.dy = p.y - A.y; t.lead = p.lead && p.lead.map((v, i) => v - (i % 2 ? A.y : A.x)); t.small = p.small; t.el.classList.toggle('less', p.small); [t.w, t.h] = t.sizes[+p.small]; return true;
  }
  const boxOf = t => { const x = t.a.x + t.dx, y = t.a.y + t.dy; return [x - t.w / 2, y - t.h / 2, x + t.w / 2, y + t.h / 2, -3]; }, lineOf = t => t.lead.map((v, i) => v + (i % 2 ? t.a.y : t.a.x));
  function* search(G, folk, stamp, boxes, lines) { const spots = new Map(G.flatMap(g => g.at.map(q => [q.uid, { x: q.x, y: q.y }]))), taken = boxes.filter(b => b[4] !== -3), late = [], own = taken.filter(b => b[5] || b[4] === -2); yield* room.survey(folk, stamp); for (const g of G) { const t = lands.get(g.id); if (yield* settle(g, false, spots, own, [])) { if (t?.a) { const A = spots.get(t.a.uid), x = A.x + t.dx, y = A.y + t.dy, b = [x - t.w / 2, y - t.h / 2, x + t.w / 2, y + t.h / 2, -3]; own.push(b); taken.push(b); } } else late.push(g); }
    for (const g of late) { const t = lands.get(g.id); if (yield* settle(g, true, spots, taken, lines)) { const A = spots.get(t.a.uid), x = A.x + t.dx, y = A.y + t.dy; taken.push([x - t.w / 2, y - t.h / 2, x + t.w / 2, y + t.h / 2, -3]); lines.push(t.lead.map((v, i) => v + (i % 2 ? A.y : A.x))); } } }
  /** A little of the search in every picture: a twelfth of its time. */
  let seekAt = 0; const seekOn = () => { const t0 = performance.now(), most = Math.max(1.5, Math.min(1500, t0 - seekAt) / 12); seekAt = t0; if (!seek) return; while (performance.now() - t0 < most) if (seek.next().done) { seek = null; laidAt = 0; break; } };
  function realms(now, on, km, all) {
    const f = on && km > 25 && km < 2600 ? w.frame() : null, by = new Map(), folk = [];
    if (f) for (const q of all) { if (q.pop < .5) continue; const r = f.sites.find(q.uid); if (r < 0) continue; const root = f.sites.at(r, data.S.root_uid), id = data.dyes.people(root, f.step) ?? root, g = by.get(id) || by.set(id, { id, root, hue: f.sites.at(r, data.S.folk), pop: 0, x: 0, y: 0, at: [] }).get(id); folk.push({ dir: q.dir, pop: q.pop, who: id }); if (!q.seen || q.face < .2 || q.x < 0 || q.y < 0 || q.x > view.w || q.y > view.h) continue; g.pop += q.pop; g.x += q.x * q.pop; g.y += q.y * q.pop; g.at.push(q); }
    G = [...by.values()].filter(g => g.at.length).sort((a, b) => b.pop - a.pop).slice(0, D.mode === 'wide' ? 12 : 7); const here = new Set(G.map(g => g.id));
    for (const g of G) {
      let t = lands.get(g.id); if (!t) { lands.set(g.id, t = sheet('.realm')); Object.assign(t, { name: '', a: null, dx: 0, dy: 0, lead: null, small: false }); }
      const name = upper(w.people(g.root, f.step).replace(/^the /i, '')); if (name !== t.name) { t.el.textContent = t.name = name; const c = rgb(folkCss(ctx, g.hue)); let k = .6, pale; do { k -= .05; pale = c.map((v, i) => Math.round(v * k + [255, 246, 226][i] * (1 - k))); } while (k > .1 && pale[0] * .3 + pale[1] * .59 + pale[2] * .11 < 192); t.el.style.color = `rgb(${pale.join(' ')})`; t.line.style.background = t.el.style.color; t.sizes = [false, true].map(s => { t.el.classList.toggle('less', s); return [t.el.offsetWidth, t.el.offsetHeight]; }); t.el.classList.toggle('less', t.small); if (!t.sizes[0][0]) t.name = ''; [t.w, t.h] = t.sizes[+t.small]; }
    }
    const late = []; if (f && still) { const spots = new Map(all.map(q => [q.uid, q])); whole(room.survey(folk, f.i)); for (const g of G) if (!whole(settle(g, false, spots, boxes, lines))) late.push(g); else if (lands.get(g.id).a) boxes.push(boxOf(lands.get(g.id))); }
    for (const [id, t] of lands) { t.want = here.has(id) && !!t.a && t.a.seen; if (t.want && !still) { if (t.lead) late.push(t); else if (hard.some(q => hits(boxOf(t), q, 2)) || !fits(boxOf(t))) t.want = false; else boxes.push(boxOf(t)); } }
    // those with a line come after the towns have their names
    return () => {
      if (still) for (const g of late) { const t = lands.get(g.id); if (t.want = whole(settle(g, true, new Map(all.map(q => [q.uid, q])), boxes, lines)) && !!t.a) { boxes.push(boxOf(t)); lines.push(lineOf(t)); } }
      else for (const t of late) { const b = boxOf(t), l = lineOf(t); if (boxes.some(q => hits(b, q, 0) || q[4] !== -3 && crosses(q, ...l, -1)) || hard.some(q => hits(b, q, 2)) || !fits(b)) { t.want = false; roomKey = ''; } else { boxes.push(b); lines.push(l); } }
      const E = rig.eye, key = f ? [f.i, E.x.toFixed(4), E.y.toFixed(4), E.z.toFixed(4), rig.right.x.toFixed(3), rig.right.y.toFixed(3), rig.right.z.toFixed(3), hard.length].join() : ''; if (!f) { seek = null; roomKey = ''; } else if (!still && !seek && key !== roomKey && now - roomAt > 300) { roomKey = key; roomAt = now; seek = search(G, folk, f.i, boxes.slice(), lines.filter(l => !late.some(t => t.want && l.join() === lineOf(t).join()))); }
      for (const [id, t] of lands) { if (t.want !== t.on) put2(t, t.want, now); if (!t.on && !here.has(id) && now - t.gone > 3000) { drop(t); lands.delete(id); } }
    };
  }
  // ---- what the signs of events mean: a word at each of the strongest -------------------------------------------------------------------
  const WORD = { first_people: 'First people', site_founded: 'New town', site_abandoned: 'Abandoned', invention: 'Invention', first_of_kind: 'New machine', machine_built: 'Machine built', machine_burst: 'Machine burst', machine_worn_out: 'Machine worn out', knowhow_lost: 'Craft forgotten', famine: 'Famine', cold_deaths: 'Deadly cold', epidemic: 'Sickness', quake: 'Earthquake', eruption: 'Eruption', flood: 'Flood', drought: 'Drought', freeze: 'Great frost', fire: 'Wildfire', leader_rises: 'New leader', leader_dies: 'Leader dies', split: 'Followers split', merge: 'Followers join', raid: 'Raid', conquest: 'Conquest', mine_dry: 'Mine exhausted', trade_opened: 'Trade begins', new_material: 'New material', pop_record: 'Largest town yet', god_act: 'Act of god', meteor: 'Meteor', collapse: 'Rule collapses' };
  const words = new Map(), wordAt = (t, side, out) => { const x = t.x, [sx, sy] = SIDES[side], o = Math.max(chosen?.kind === 'event' && chosen.id === x.e.id ? 25 : 11, Math.min(x.r * .8, 25)) + 3;          // near enough that it cannot be taken for the word of something else
    out[0] = x.px + sx * o - (sx < 0 ? t.w : sx ? 0 : t.w / 2); out[1] = x.py + sy * o - (sy < 0 ? t.h : sy ? 0 : t.h / 2); out[2] = out[0] + t.w; out[3] = out[1] + t.h; return out; };
  function wording(now, show) {
    for (const t of words.values()) t.want = false; const signs = show ? [...ctx.flows.signs].filter(x => x.word > .16 && x.px > 4 && x.py > 4 && x.px < view.w - 4 && x.py < view.h - 4 && faceOf(x) > (words.get(x.e.id)?.on ? .24 : .3)).sort((a, b) => b.word * (words.get(b.e.id)?.on ? 1.5 : 1) - a.word * (words.get(a.e.id)?.on ? 1.5 : 1) || a.e.id - b.e.id) : []; let n = 0;
    for (const x of signs) {
      if (n >= (D.mode === 'wide' ? 6 : 3)) break; const text = WORD[w.kind(x.e)]; if (!text) continue; let twice = false; for (const o of words.values()) if (o.want && o.text === text && Math.hypot(o.x.px - x.px, o.x.py - x.py) < 160) twice = true; if (twice) continue;          // once is enough for several of a kind side by side
      let t = words.get(x.e.id); if (!t) { const el = h('div.name', text); el.style.fontStyle = 'italic'; el.style.fontSize = '14px'; el.style.fontWeight = '400'; root.append(el); words.set(x.e.id, t = { x, el, text, w: 0, h: 0, side: 2, on: false, gone: 0 }); } t.x = x; if (!t.w) { t.w = t.el.offsetWidth; t.h = t.el.offsetHeight; if (!t.w) continue; }
      for (let k = 0; k < 4; k++) { const side = t.on ? (t.side + k) % 4 : [3, 2, 0, 1][k], b = wordAt(t, side, [0, 0, 0, 0, -1]); if (b[0] < 6 || b[1] < 6 || b[2] > view.w - 6 || b[3] > view.h - 6 || !landed(b) || hard.some(q => hits(b, q, 4)) || boxes.some(q => hits(b, q, 2)) || lines.some(l => crosses(b, ...l, 1))) continue; t.side = side; t.want = true; boxes.push(b); n++; break; }
    }
    for (const [id, t] of words) { if (t.want !== t.on) { t.on = t.want; t.el.classList.toggle('on', t.on); t.gone = now; } if (!t.on && now - t.gone > 3000) { t.el.remove(); words.delete(id); } }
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
