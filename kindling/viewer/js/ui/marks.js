// Small marks on the planet: a stitched ring round what is chosen, a pulse with a title where something just happened.
import * as THREE from 'three';
import { h, world, desk } from './kit.js';

export function create(ctx) {
  const { bus, rig, grid, data, camera, view } = ctx, w = world(ctx), D = desk(ctx), v = new THREE.Vector3(), d = new THREE.Vector3();
  const root = h('div', { 'aria-hidden': 'true' }); ctx.ui.root.prepend(root);
  const make = cls => { const label = h('span'), el = h(`div.pin.${cls}`, { hidden: true }, label); root.append(el); return { el, label, dir: new THREE.Vector3(), on: false, until: 0 }; };
  const ring = make('ring'), beats = [make('beat'), make('beat'), make('beat')];
  let chosen = null, next = 0, at = 0;
  const cellOf = s => !s ? -1 : s.kind === 'cell' ? s.id : s.kind === 'site' ? data.sites[s.id]?.cell ?? -1 : s.kind === 'event' ? (data.eventById.has(s.id) ? w.cell(data.eventById.get(s.id)) : -1) : s.kind === 'person' ? w.personRow(s.id)?.get('cell') ?? -1 : -1;
  const refresh = () => {
    const c = cellOf(chosen);
    ring.on = c >= 0;
    if (c < 0) return;
    grid.dir(c, ring.dir);
    ring.label.textContent = chosen.kind === 'site' ? w.site(chosen.id) : chosen.kind === 'person' ? w.person(chosen.id) : '';
  };
  const offs = [bus.on('marked', s => { chosen = s; refresh(); }), bus.on('moment', e => {
    const c = w.cell(e);
    if (c < 0) return;
    const b = beats[next++ % beats.length];
    grid.dir(c, b.dir); b.on = true; b.until = performance.now() + 5200; b.el.classList.toggle('dark', w.dark(e));
    b.label.textContent = D.mode === 'wide' && e.site_uid >= 0 ? w.site(e.site_uid) : '';
  })];
  const put = p => {
    let show = p.on;
    if (show) {
      d.copy(p.dir).multiplyScalar(ctx.surface.radius(p.dir));
      show = p.dir.dot(rig.eye) > 1.0005;                                         // this side of the horizon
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
      if (now - at > 400) { at = now; if (chosen?.kind === 'person') refresh(); }
      put(ring);
      for (const b of beats) { if (b.on && now > b.until) b.on = false; put(b); }
    },
    dispose() { offs.forEach(f => f()); root.remove(); }
  };
}
