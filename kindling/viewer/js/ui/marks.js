// Words and small marks on the planet: the names of towns, a stitched ring round what is chosen, a pulse where something just happened.
// A sign that an event leaves on the map (layers/flows.js) has its word written beside it, or nobody could tell what a ring means.
// The spots of ink beside the names are drawn by layers/flows.js, which also says where on the screen every town is (ctx.flows.towns). A place with
// fewer than some six people has none, or a faint one: it gets a small open ring here, or the road that leads there would end at nothing.
import * as THREE from 'three';
import { h, world, desk } from './kit.js';
import { M, groundRadius } from '../grid.js';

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
        if (show) p.el.style.transform = `translate(${((v.x + 1) / 2 * view.w).toFixed(1)}px, ${((1 - v.y) / 2 * view.h).toFixed(1)}px)`;
      }
    }
    if (p.el.hidden === show) p.el.hidden = !show;
  };
  // ---- places with a handful of people ----------------------------------------------------------------------------------------------
  const specks = new Map(), few = q => q.seen && q.pop >= .5 && q.face > .1 && ctx.opts.marks !== false ? (1 - Math.min(1, q.show / .9)) * Math.min(1, Math.max(0, (62 - 300 * q.px) / 36)) * Math.min(1, Math.max(0, (2400 - rig.dist * 300) / 900)) * (q.disc ? 0 : 1) : 0;
  function small(all) {
    for (const s of specks.values()) s.on = false;
    for (const q of all) { const a = few(q); if (a < .02 || q.x < -9 || q.y < -9 || q.x > view.w + 9 || q.y > view.h + 9) continue; let s = specks.get(q.uid); if (!s) { const el = h('i.speck'); root.append(el); specks.set(q.uid, s = { el, on: true, a: -1 }); } s.on = true; s.el.style.transform = `translate(${q.x.toFixed(1)}px, ${q.y.toFixed(1)}px)`; if (Math.abs(a - s.a) > .01) s.el.style.opacity = (s.a = a).toFixed(2); }
    for (const [uid, s] of specks) if (!s.on) { s.el.remove(); specks.delete(uid); }
  }
  // ---- names ----------------------------------------------------------------------------------------------------------------------
  // The great towns first; a name goes beside its spot where there is room, stays on that side while it can, and never lies on another
  // name, on a spot, or under a panel. It keeps off the houses as they come to be seen, and goes when one is among them.
  const spot = [0, 0, 0, 0], tags = new Map(), boxes = [], hard = [], list = [], SIDES = [[1, 0], [-1, 0], [0, -1], [0, 1]]; let laidAt = 0, panelsAt = -1e9, still = !!ctx.app.opts.shot;
  const tagOf = q => { let t = tags.get(q.uid); if (!t) { const el = h('div.name', w.site(q.uid)); root.append(el); tags.set(q.uid, t = { q, el, w: 0, h: 0, side: 0, on: false, great: -1, gone: 0 }); } return t; };
  let named = [null, -1]; const townOf = id => { if (named[0] !== id) named = [id, w.town(data.eventById.get(id))]; return named[1]; };
  /** From the spot to the middle of the near edge of its name, in pixels. */
  const offOf = q => Math.max(Math.max(q.r, q.disc || 0) + 5, 75 * q.px + 9, chosen && q.uid === ring.uid ? 28 : 0);
  const boxOf = (t, side, out) => { const q = t.q, [sx, sy] = SIDES[side], o = offOf(q); out[0] = q.x + sx * o - (sx < 0 ? t.w : sx ? 0 : t.w / 2); out[1] = q.y + sy * o - (sy < 0 ? t.h : sy ? 0 : t.h / 2); out[2] = out[0] + t.w; out[3] = out[1] + t.h; return out; };
  const hits = (a, b, room) => a[0] < b[2] + room && a[2] > b[0] - room && a[1] < b[3] + room && a[3] > b[1] - room;
  function panels(now) {
    if (now - panelsAt < 900) return; panelsAt = now; hard.length = 0;
    const add = el => { if (el.getAttribute('aria-hidden') === 'true' || el.classList?.contains('toasts')) return; const r = el.getBoundingClientRect(); if (!r.width || !r.height) return; if (r.width > view.w * .9 && r.height > view.h * .6 || getComputedStyle(el).pointerEvents === 'none' && el.children.length > 0 && el.dataset.slot) { for (const k of el.children) add(k); return; } hard.push([r.left, r.top, r.right, r.bottom]); };
    for (const el of ctx.ui.root.children) add(el);
  }
  function names(now) {
    const F = ctx.flows, all = F?.towns; if (!all) return; small(all); const near = 300, show = ctx.opts.marks !== false && ctx.opts.names !== false;
    if (now - laidAt > (still ? 0 : 160)) {
      laidAt = now; panels(now); list.wide = list.some(q => q.pop < 4); list.length = 0; boxes.length = 0; const sel = chosen?.kind === 'site' ? chosen.id : chosen?.kind === 'event' && data.eventById.has(chosen.id) ? townOf(chosen.id) : -1, km = rig.dist * 300, least = km < (list.wide ? 560 : 500) ? .5 : 4, most = Math.round((D.mode === 'wide' ? 26 : 13) * (km > 900 ? .6 : 1));
      if (show) for (const q of all) { if (!q.seen || q.face < (tags.get(q.uid)?.on ? .07 : .1) || q.pop < least && q.uid !== sel || q.x < 4 || q.y < 4 || q.x > view.w - 4 || q.y > view.h - 4 || near * q.px > (tags.get(q.uid)?.on ? 300 : 270)) continue; list.push(q); if (q.show > .3 || specks.has(q.uid)) boxes.push([q.x - q.r - 1, q.y - q.r - 1, q.x + q.r + 1, q.y + q.r + 1, q.uid]); }
      for (const q of ctx.measure?.covered || []) boxes.push([q[0], q[1], q[2], q[3], -2]);
      const rank = q => (q.uid === sel ? 1e9 : 0) + q.pop * (!still && tags.get(q.uid)?.on ? 1.4 : 1); list.sort((a, b) => rank(b) - rank(a) || a.uid - b.uid); for (const t of tags.values()) t.want = false; let n = 0;
      for (const q of list) {
        if (n >= most) break; const t = tagOf(q); t.q = q; const great = q.pop > 260 ? 2 : q.pop > 70 ? 1 : 0; if (t.great !== great) { t.great = great; t.el.dataset.great = great; t.w = 0; } if (!t.w) { t.w = t.el.offsetWidth; t.h = t.el.offsetHeight; if (!t.w) continue; }
        let ok = -1; const box = [0, 0, 0, 0, -1]; for (let k = 0; k < 4 && ok < 0; k++) { const side = still ? k : (t.side + k) % 4; boxOf(t, side, box); if (box[0] < 6 || box[1] < 6 || box[2] > view.w - 6 || box[3] > view.h - 6) continue; let free = true; for (const b of hard) if (hits(box, b, 4)) { free = false; break; } if (free) for (const b of boxes) if (b[4] !== q.uid && hits(box, b, 3)) { free = false; break; } if (free) ok = side; }
        if (ok < 0) continue; if (ok !== t.side && t.on && !still) { t.want = false; t.turn = ok; continue; } t.side = ok; t.want = true; n++; boxes.push(box);                       // to change sides it goes out first
      }
      for (const [uid, t] of tags) { if (t.want !== t.on) { t.on = t.want; t.el.classList.toggle('on', t.on); if (t.on && t.turn !== undefined) t.turn = undefined; t.gone = now; } else if (!t.on && t.turn !== undefined && now - t.gone > 260) { t.side = t.turn; t.turn = undefined; } if (!t.on && now - t.gone > 20000) { t.el.remove(); tags.delete(uid); } }
      wording(now, show); ring.label.hidden = !!tags.get(ring.uid)?.on;
    }
    for (const t of words.values()) if (t.on || now - t.gone < 400) { const b = wordAt(t, t.side, spot); t.el.style.transform = `translate(${b[0].toFixed(1)}px, ${b[1].toFixed(1)}px)`; }
    for (const t of tags.values()) { if (!t.on && now - t.gone > 400) continue; const b = boxOf(t, t.side, spot); t.el.style.transform = `translate(${b[0].toFixed(1)}px, ${b[1].toFixed(1)}px)`; }
  }
  // ---- what the signs of events mean: a word at each of the strongest -------------------------------------------------------------------
  const WORD = { first_people: 'First people', site_founded: 'New town', site_abandoned: 'Abandoned', invention: 'Invention', first_of_kind: 'New machine', machine_built: 'Machine built', machine_burst: 'Machine burst', machine_worn_out: 'Machine worn out', knowhow_lost: 'Craft forgotten', famine: 'Famine', cold_deaths: 'Deadly cold', epidemic: 'Sickness', quake: 'Earthquake', eruption: 'Eruption', flood: 'Flood', drought: 'Drought', freeze: 'Great frost', fire: 'Wildfire', leader_rises: 'New leader', leader_dies: 'Leader dies', split: 'Followers split', merge: 'Followers join', raid: 'Raid', conquest: 'Conquest', mine_dry: 'Mine exhausted', trade_opened: 'Trade begins', new_material: 'New material', pop_record: 'Largest town yet', god_act: 'Act of god', meteor: 'Meteor', collapse: 'Rule collapses' };
  const words = new Map(), wordAt = (t, side, out) => { const x = t.x, [sx, sy] = SIDES[side], o = Math.max(chosen?.kind === 'event' && chosen.id === x.e.id ? 25 : 11, Math.min(x.r * .8, 25)) + 3;          // near enough that it cannot be taken for the word of something else
    out[0] = x.px + sx * o - (sx < 0 ? t.w : sx ? 0 : t.w / 2); out[1] = x.py + sy * o - (sy < 0 ? t.h : sy ? 0 : t.h / 2); out[2] = out[0] + t.w; out[3] = out[1] + t.h; return out; };
  function wording(now, show) {
    for (const t of words.values()) t.want = false; const signs = show ? [...ctx.flows.signs].filter(x => x.word > .16 && x.px > 4 && x.py > 4 && x.px < view.w - 4 && x.py < view.h - 4).sort((a, b) => b.word * (words.get(b.e.id)?.on ? 1.5 : 1) - a.word * (words.get(a.e.id)?.on ? 1.5 : 1) || a.e.id - b.e.id) : []; let n = 0;
    for (const x of signs) {
      if (n >= (D.mode === 'wide' ? 6 : 3)) break; const text = WORD[w.kind(x.e)]; if (!text) continue; let t = words.get(x.e.id); if (!t) { const el = h('div.name', text); el.style.fontStyle = 'italic'; el.style.fontSize = '14px'; el.style.fontWeight = '400'; root.append(el); words.set(x.e.id, t = { x, el, w: 0, h: 0, side: 2, on: false, gone: 0 }); } t.x = x; if (!t.w) { t.w = t.el.offsetWidth; t.h = t.el.offsetHeight; if (!t.w) continue; }
      for (let k = 0; k < 4; k++) { const side = t.on ? (t.side + k) % 4 : [3, 2, 0, 1][k], b = wordAt(t, side, [0, 0, 0, 0, -1]); if (b[0] < 6 || b[1] < 6 || b[2] > view.w - 6 || b[3] > view.h - 6 || hard.some(q => hits(b, q, 4)) || boxes.some(q => hits(b, q, 2))) continue; t.side = side; t.want = true; boxes.push(b); n++; break; }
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
