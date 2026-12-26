// A needle that points north, there only while north is not up. A tap turns the view north up. It is the one place that
// asks where north is: the camera steers without it (see camera.js).
import { h } from './kit.js';

export function create(ctx) {
  const { rig } = ctx;
  const el = h('button.btn.quiet', { hidden: true, 'aria-label': 'Turn north up', title: 'Turn north up', onclick: () => rig.north(),
    style: 'width:44px;height:44px;min-height:44px;padding:0;border-radius:50%;background:var(--paper);box-shadow:var(--shadow);display:grid;place-items:center' });
  el.innerHTML = `<svg viewBox="0 0 44 44" style="width:44px;height:44px" aria-hidden="true"><path d="M22 4.500v3.500M22 36v3.500M4.500 22H8M36 22h3.500" stroke="var(--line)" stroke-width="1.6" stroke-linecap="round"/>
    <g><path d="M22 9l5 13H17z" fill="var(--madder)"/><path d="M22 35l5-13H17z" fill="var(--linen)"/></g></svg>`;
  const needle = el.querySelector('g'); needle.style.transformOrigin = '22px 22px';
  let was = 9;
  return {
    update() {
      if (!el.isConnected) { if (!ctx.topright) return; ctx.topright.append(el); }        // the bar of time makes the corner
      const a = rig.heading, off = Math.abs(a);
      if (el.hidden ? off > .09 : off < .012 && !rig.flight) el.hidden = !el.hidden;
      if (!el.hidden && Math.abs(a - was) > .004) { was = a; needle.style.transform = `rotate(${(-a * 180 / Math.PI).toFixed(1)}deg)`; }
    },
    dispose() { el.remove(); }
  };
}
