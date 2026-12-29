// Following one person or one people through time: the camera stays with them, and a small label says who, where, and
// what became of them. It goes on when the card is closed; a long drag lets go, and the label offers the way back.
//
//   ctx.follow.start({ kind: 'person' | 'people', id })     id: the person, or for a people whoever leads it
//   ctx.follow.stop()      ctx.follow.is(kind, id)          bus event 'follow' when any of it changes
import * as THREE from 'three';
import { h, icon, world, desk, folkCss, plural, upper, JOB_WORDS } from './kit.js';
import { RADIUS_KM } from '../grid.js';

const smooth = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };

export function create(ctx) {
  const { bus, clock, rig, data, grid } = ctx, w = world(ctx), D = desk(ctx);
  const goal = new THREE.Vector3(), v = new THREE.Vector3(), sum = new THREE.Vector3();
  let who = null, free = false, at = 0, spread = 0, seat = -1, held = false, said = '', next = -1, exact = false;

  const dot = h('i.swatch'), name = h('b'), line = h('span'), open = h('button.who', { onclick: () => { if (!who) return; if (free) { free = false; go(); say(); } else bus.emit('select', { kind: who.kind, id: lead() }); } }, dot, h('span.grow', name, line));
  const heir = h('button.btn.line.heir', { hidden: true, onclick: () => { if (next >= 0) start({ kind: 'person', id: next }); } });
  const chip = h('div.followchip', { hidden: true, role: 'group', 'aria-label': 'Following' }, h('div.row1', open, h('button.ib', { 'aria-label': 'Stop following', onclick: () => stop() }, icon('close'))), heir);
  ctx.topright?.append(chip);

  /** A people keeps its name when its leader changes: the entry of peoples.json that this leader belongs to. */
  const entry = (root, step = clock.step) => { let best = null, on = -Infinity, any = null; for (const k in w.peoples) for (const [s, u] of w.peoples[k].roots || []) if (u === root) { any ||= w.peoples[k]; if (s <= step + 13 && s > on) { best = w.peoples[k]; on = s; } } return best || any; };
  const leaderOf = (p, step) => { let u = p.roots[0][1]; for (const [s, x] of p.roots) if (s <= step) u = x; return u; };
  const lead = () => who.kind === 'person' ? who.id : who.p ? leaderOf(who.p, clock.step) : who.id;

  /** Where they are now, into `goal`. False when nobody can say. */
  function find() {
    const f = w.frame();
    exact = false;
    if (!f) return false;
    const S = data.S, home = (uid, cell, out) => ctx.home(uid, out) || (cell >= 0 ? grid.dir(cell, out) : null);
    if (who.kind === 'person') {
      const r = w.personRow(who.id, f);
      if (ctx.crew?.where?.(who.id, goal)) { exact = true; seat = r ? r.get('site_uid') : seat; return true; }
      if (r) seat = r.get('site_uid'); else if (seat < 0) seat = data.cast[who.id]?.site_uid ?? -1;
      return seat >= 0 && !!home(seat, r ? r.get('cell') : data.sites[seat]?.cell ?? -1, goal);
    }
    const root = lead(); let n = 0, big = 0, first = -1;
    sum.set(0, 0, 0);
    for (let r = 0; r < f.sites.n; r++) if (f.sites.at(r, S.root_uid) === root) { const p = f.sites.at(r, S.pop) + 1; grid.dir(f.sites.at(r, S.cell), v); sum.addScaledVector(v, p); n++; if (p > big) { big = p; first = r; } }
    who.n = n; if (!n) return false;
    if (n === 1) { seat = f.sites.at(first, S.uid); spread = 0; return !!home(seat, f.sites.at(first, S.cell), goal); }
    goal.copy(sum).normalize(); spread = 0; seat = -1;
    for (let r = 0; r < f.sites.n; r++) if (f.sites.at(r, S.root_uid) === root) { grid.dir(f.sites.at(r, S.cell), v); spread = Math.max(spread, Math.acos(Math.min(1, v.dot(goal))) * RADIUS_KM); }
    return true;
  }
  const height = () => who.kind === 'person' ? Math.min(rig.height_km, exact ? .045 : .16) : Math.max(1.6, Math.min(900, spread * 2.6));
  const go = () => { if (find()) rig.flyTo({ dir: goal.clone(), height_km: height() }); };

  function start({ kind, id }) {
    who = { kind, id, p: kind === 'people' ? entry(id) : null, n: 0 }; free = false; seat = -1; held = false; said = '';
    go(); say(); bus.emit('follow', who);
  }
  function stop() { if (!who) return; who = null; chip.hidden = true; bus.emit('follow', null); }

  /** Who leads the place they lived in, now that they are gone. */
  function after() {
    const c = data.cast[who.id], r = w.siteRow(seat >= 0 ? seat : c?.site_uid ?? -1), u = r ? r.get('head_uid') : -1;
    return u >= 0 && u !== who.id ? u : -1;
  }
  function say() {
    let title, text, hue = 0, to = -1;
    const step = clock.step;
    if (who.kind === 'person') {
      const c = data.cast[who.id], r = w.personRow(who.id); title = w.person(who.id); at = r && w.siteRow(r.get('site_uid')); hue = at ? at.get('folk') : c?.folk ?? 0;
      if (c?.died_step != null && step >= c.died_step) { text = `Died in ${w.short(c.died_step).toLowerCase()}`; to = after(); }
      else if (c?.born_step != null && step < c.born_step) text = `Not yet born`;
      else if (r) { const job = JOB_WORDS[data.manifest.names.jobs[r.get('job')]]; text = `${job ? upper(job) : 'Lives'} at ${w.site(r.get('site_uid'))}`; }
      else text = seat >= 0 ? `Somewhere in ${w.site(seat)}` : 'Out of sight for now';
    } else {
      const root = lead(); title = upper(who.p?.name || w.people(root, step)); hue = data.dyes.of(root, step) ?? who.p?.folk ?? 0;
      text = who.p?.ended_step != null && step >= who.p.ended_step ? `Gone since ${w.short(who.p.ended_step).toLowerCase()}` : who.p && step < who.p.founded_step ? 'Not yet a people' : who.n ? `${plural(who.n, 'place')}, led by ${w.person(root)}` : 'Out of sight for now';
    }
    if (free) text = 'Tap to go back to them';
    next = to; const key = `${title}|${text}|${to}`; if (key === said) return; said = key;
    chip.hidden = false; name.textContent = title; line.textContent = text; dot.style.background = folkCss(ctx, hue);
    heir.hidden = to < 0; if (to >= 0) heir.textContent = `Follow ${w.person(to)} instead`;
  }

  ctx.follow = { start, stop, is: (kind, id) => !!who && who.kind === kind && (who.id === id || kind === 'people' && lead() === id), get now() { return who; } };
  return {
    update(view, dt) {
      if (!who) return;
      const now = performance.now();
      if (now - at > 300) { at = now; if (!find() && who.kind === 'person') exact = false; say(); }
      if (free || rig.flight || !goal.lengthSq()) return;
      if (rig.dragging) { held = true; return; }
      if (exact) ctx.crew?.where?.(who.id, goal);
      const off = rig.focus.distanceTo(goal);
      if (held) { held = false; const px = off / rig.dist / (2 * Math.tan(rig.fov * Math.PI / 360)) * view.h; if (px > Math.min(view.w, view.h) * .3) { free = true; say(); return; } }          // they pulled away on purpose
      if (off > Math.max(rig.dist * 6, 2e-4)) { rig.flyTo({ dir: goal.clone(), height_km: height() }); return; }   // moved to another place
      if (off > rig.dist * 1e-4) rig.focus.lerp(goal, 1 - Math.exp(-dt * (1.2 + 2 * smooth(.1, .8, off / rig.dist)))).normalize();
    },
    dispose() { chip.remove(); ctx.follow = null; }
  };
}
