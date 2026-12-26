// Small marks on the planet: a stitched ring round what is chosen, a pulse with a title where something just happened.
import * as THREE from 'three';
import { h, world, desk } from './kit.js';
import { M } from '../grid.js';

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
    grid.dir(c, b.dir); b.uid = e.site_uid; b.on = true; b.until = performance.now() + 5200; b.el.classList.toggle('dark', w.dark(e));
    b.label.textContent = D.mode === 'wide' && e.site_uid >= 0 ? w.site(e.site_uid) : '';
  })];
  const put = p => {
    let show = p.on;
    if (show) {
      // a town by a river has its hearth a little off the middle of its cell
      const t = p.uid >= 0 && !p.self ? ctx.region?.town(p.uid) : null; e.copy(p.dir);
      if (t?.plan && t.K > 0) e.copy(t.dir).addScaledVector(t.X, t.plan.hearth.x * t.K * M).addScaledVector(t.Z, t.plan.hearth.z * t.K * M).normalize();
      d.copy(e).multiplyScalar(ctx.surface.radius(e));
      show = e.dot(rig.eye) > 1.0005;                                         // this side of the horizon
      if (show) {
        v.copy(d).project(camera);
        show = v.z < 1 && Math.abs(v.x) < 1.1 && Math.abs(v.y) < 1.1;
        if (show) p.el.style.transform = `translate(${((v.x + 1) / 2 * view.w).toFixed(1)}px, ${((1 - v.y) / 2 * view.h).toFixed(1)}px)`;
      }
    }
    if (p.el.hidden === show) p.el.hidden = !show;
  };
  return {
    update() {
      const now = performance.now();
      if (ring.self && !ctx.crew?.where?.(chosen?.id, ring.dir)) at = 0;
      if (now - at > 400) { at = now; if (chosen?.kind === 'person' || chosen?.kind === 'people') refresh(); }
      // the person themselves, when they can be seen
      const self = chosen?.kind === 'person' && rig.dist < 1500 * M && ctx.crew?.where?.(chosen.id, ring.dir); ring.self = !!self; if (self) ring.label.textContent = '';                    // the crowd already shows the name ring.el.classList.toggle('small', !!self);
      put(ring);
      for (const b of beats) { if (b.on && now > b.until) b.on = false; put(b); }
    },
    dispose() { offs.forEach(f => f()); root.remove(); }
  };
}
