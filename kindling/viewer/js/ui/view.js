// How the planet is shown: measuring overlays with their legend, the hour of the day, clouds, detail.
import { h, icon, desk, fill, folkCss, world, count } from './kit.js';

const OVER = [[null, 'Cloth only', 'The land in its own colours, the peoples as dye, gold where machines run.'], ['heat', 'Temperature'], ['water', 'Water'], ['goods', 'Goods moving'], ['folk', 'Peoples'], ['power', 'Machines at work']];
const DETAIL = ['Plain', 'Fair', 'Fine', 'Finest'];

export function create(ctx) {
  const { opts, app, bus, data, clock } = ctx, D = desk(ctx), w = world(ctx);
  const inner = h('div.pad'), body = h('div.scroll', { tabIndex: -1 }, inner), legend = h('div.legend', { hidden: true });
  ctx.topright.append(legend);
  let clouds = true, sun = null;
  D.add({ id: 'view', title: 'View', icon: 'view', side: 'right', body, key: 'KeyV', onopen: show });

  const choice = (label, list, now, set) => {
    const box = h('div.chips', { role: 'radiogroup', 'aria-label': label }, list.map(([v, t]) => h('button.chip', { role: 'radio', 'aria-checked': String(v === now()), onclick: () => { set(v); [...box.children].forEach((b, i) => b.setAttribute('aria-checked', String(list[i][0] === now()))); } }, t)));
    return box;
  };
  const toggle = (label, on, set) => h('button.switch', { role: 'switch', 'aria-checked': String(on), onclick: e => { const b = e.currentTarget, v = b.getAttribute('aria-checked') !== 'true'; b.setAttribute('aria-checked', v); set(v); } }, label, h('i'));
  function show() {
    const range = h('input', { type: 'range', min: 0, max: 24, step: .25, value: ctx.view.hour, 'aria-label': 'Hour of the day where you look', oninput: () => { sun = +range.value; opts.sun = 'fixed'; opts.hour = sun; } });
    fill(inner, h('h3', { style: 'margin-top:4px' }, 'Lay over the land'), choice('Overlay', OVER, () => opts.overlay ?? null, v => { opts.overlay = v; drawLegend(); }),
      h('h3', 'Time of day'), h('div.knob', range, h('div.ends', h('span', 'midnight'), h('span', 'noon'), h('span', 'midnight'))),
      toggle('Let the sun move by itself', opts.sun !== 'fixed', v => { if (v) { opts.sun = 'auto'; app.sunTo = undefined; } else { opts.sun = 'fixed'; opts.hour = ctx.view.hour; } }),
      toggle('Clouds', opts.clouds !== false, v => { opts.clouds = clouds = v; }),
      h('h3', 'Detail'), choice('Detail', [[-1, 'Automatic'], ...DETAIL.map((t, i) => [i, t])], () => opts.adaptive ? -1 : opts.quality, v => { if (v < 0) opts.adaptive = true; else app.setQuality(v); }),
      h('p.dim', 'Automatic keeps the picture smooth on this device.'),
      h('h3', 'More'), item('view', 'Hide the panels', 'Tap the planet to bring them back', () => { document.body.classList.add('bare'); bus.emit('hud', false); }),
      item('help', 'How this works', 'Gestures, keys and what the colours mean', () => D.toggle('help', true)),
      item('go', 'Show me around again', null, () => { D.close('view'); bus.emit('tour'); }),
      item('machines', 'Inner workings', 'Speed, memory, errors, and a report to copy', () => D.open('debug', { focus: true, size: 'full' })));
  }
  const item = (ic, t, sub, onclick) => h('button.item', { onclick }, icon(ic), h('span.grow', t, sub ? h('small', sub) : null));
  let peoplesAt = -1;
  function drawLegend() {
    const o = Array.isArray(opts.overlay) ? opts.overlay[0] : opts.overlay, L = o && ctx.globe?.legend?.(o);
    legend.hidden = !o;
    if (!o) return;
    const head = h('b', L?.title || OVER.find(x => x[0] === o)[1], L?.unit ? `, ${L.unit}` : '');
    if (o === 'folk') {
      // the peoples of this moment, by how many follow the same leader
      const f = w.frame(), by = new Map(), S = data.S;
      if (f) for (let r = 0; r < f.sites.n; r++) { const k = f.sites.at(r, S.root_uid), a = by.get(k) || by.set(k, { p: 0, hue: f.sites.at(r, S.folk), top: 0 }).get(k), p = f.sites.at(r, S.pop); a.p += p; if (p > a.top) { a.top = p; a.hue = f.sites.at(r, S.folk); } }
      peoplesAt = f ? f.i : -1;
      fill(legend, head, [...by].sort((a, b) => b[1].p - a[1].p).slice(0, D.mode === 'wide' ? 6 : 3).map(([root, a]) => h('div', h('i.swatch', { style: `background:${folkCss(ctx, a.hue)}` }), h('button.lnk', { onclick: () => bus.emit('select', { kind: 'people', id: root }) }, w.people(root, clock.step)), h('span.dim', ` ${count(a.p)}`))));
    } else fill(legend, head, L ? h('div.scale', L.stops.map(([t, c]) => h('span', { style: `--c:${c}` }, t))) : null);
  }
  // panels hidden: a touch on the planet brings them back
  const offs = [bus.on('tap', () => { if (document.body.classList.contains('bare') && !new URLSearchParams(location.search).has('bare')) { document.body.classList.remove('bare'); bus.emit('hud', true); } })];
  let at = 0;
  return {
    update() { const now = performance.now(); if (now - at < 700) return; at = now; if (opts.overlay === 'folk' && w.frame()?.i !== peoplesAt && !legend.contains(document.activeElement)) drawLegend(); },
    dispose() { offs.forEach(f => f()); legend.remove(); }
  };
}
