// How the planet is shown: measuring overlays with their legend, the hour of the day, clouds, detail.
import { h, icon, desk, fill, folkCss, world, count } from './kit.js';
import * as measures from './measures.js';
import { HEAT, heatCss } from '../shaders/heat.js';

const OVER = [[null, 'Cloth only', 'The land in its own colours, the peoples as dye, gold where machines run.'], ['heat', 'Temperature'], ['water', 'Water'], ['goods', 'Goods moving'], ['folk', 'Peoples'], ['power', 'Machines at work']];
const DETAIL = ['Plain', 'Fair', 'Fine', 'Finest'];

export function create(ctx) {
  const { opts, app, bus, data, clock } = ctx, D = desk(ctx), w = world(ctx);
  const inner = h('div.pad'), body = h('div.scroll', { tabIndex: -1 }, inner), legend = h('div.legend', { hidden: true });
  ctx.topright.append(legend); const marks = measures.create(ctx);
  let clouds = true, sun = null;
  D.add({ id: 'view', title: 'View', icon: 'view', side: 'right', body, key: 'KeyV', onopen: show });

  const choice = (label, list, now, set) => {
    const box = h('div.chips', { role: 'radiogroup', 'aria-label': label }, list.map(([v, t]) => h('button.chip', { role: 'radio', 'aria-checked': String(v === now()), onclick: () => { set(v); [...box.children].forEach((b, i) => b.setAttribute('aria-checked', String(list[i][0] === now()))); } }, t)));
    return box;
  };
  const toggle = (label, on, set) => h('button.switch', { role: 'switch', 'aria-checked': String(on), onclick: e => { const b = e.currentTarget, v = b.getAttribute('aria-checked') !== 'true'; b.setAttribute('aria-checked', v); set(v); } }, label, h('i'));
  function show() {
    const range = h('input', { type: 'range', min: 0, max: 24, step: .25, value: ctx.view.hour, 'aria-label': 'Hour of the day where you look', oninput: () => { sun = +range.value; opts.sun = 'fixed'; opts.hour = sun; } });
    fill(inner, h('h3', { style: 'margin-top:4px' }, 'Lay over the land'), choice('Overlay', OVER, () => opts.overlay ?? null, v => bus.emit('measure', opts.overlay = v)),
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
    const o = drawn = Array.isArray(opts.overlay) ? opts.overlay[0] : opts.overlay; legend.hidden = !o; said = ''; if (!o) return;
    const L = ctx.measure.legend(o) || (o === 'heat' ? { title: 'Temperature', unit: '\u00b0C' } : ctx.globe?.legend?.(o));
    const head = h('b', L?.title || OVER.find(x => x[0] === o)[1], L?.unit ? `, ${L.unit}` : '');
    if (o === 'folk') {
      // the peoples of this moment, by how many follow the same leader
      const f = w.frame(), by = new Map(), S = data.S;
      if (f) for (let r = 0; r < f.sites.n; r++) { const k = f.sites.at(r, S.root_uid), a = by.get(k) || by.set(k, { p: 0, hue: f.sites.at(r, S.folk), top: 0 }).get(k), p = f.sites.at(r, S.pop); a.p += p; if (p > a.top) { a.top = p; a.hue = f.sites.at(r, S.folk); } }
      peoplesAt = f ? f.i : -1;
      fill(legend, head, [...by].sort((a, b) => b[1].p - a[1].p).slice(0, D.mode === 'wide' ? 6 : 3).map(([root, a]) => h('div', h('i.swatch', { style: `background:${folkCss(ctx, a.hue)}` }), h('button.lnk', { onclick: () => bus.emit('select', { kind: 'people', id: root }) }, w.people(root, clock.step)), h('span.dim', ` ${count(a.p)}`))));
    } else if (o === 'heat') {
      const lo = HEAT[0][0], hi = HEAT[HEAT.length - 1][0], at = t => (t - lo) / (hi - lo) * 100;
      fill(legend, head, h('div.even', h('i', { style: `background:linear-gradient(90deg,${HEAT.map(([t, c]) => `${heatCss(c)} ${at(t).toFixed(1)}%`).join(',')})` }), HEAT.map(([, c]) => h('u', { 'data-c': '', style: `--c:${heatCss(c)}`, hidden: true })),
        [-30, -15, 0, 15, 30].map(t => h('span', { 'data-at': t, style: `left:${at(t)}%` }, String(t).replace('-', '\u2212')))), line); count1();
    } else if (measures.MEASURES[o]) {
      top = ctx.measure.tops[o]; const disc = o === 'power', most = Math.max(...L.marks.map(m => m.px)) * (disc ? 2 : 1);
      fill(legend, head, h('div.sizes' + (disc ? '' : '.lines'), L.marks.map(m => h('span', h('i', { style: `height:${most + (disc ? 3 : 9)}px` }, h('b', { 'data-c': '', style: `--c:${m.css};${disc ? `width:${2 * m.px}px;` : ''}height:${m.px * (disc ? 2 : 1)}px` })), m.label))), line); count1();
    } else if (L?.even) {
      const at = v => v / L.even[L.even.length - 1][0] * 100;                                       // L.even: [[value, colour] ...], the colours between them mixed evenly
      fill(legend, head, h('div.even', h('i', { style: `background:linear-gradient(90deg,${L.even.map(([v, c]) => `${c} ${at(v)}%`).join(',')})` }), L.even.map(([, c]) => h('u', { 'data-c': '', style: `--c:${c}`, hidden: true })), L.marks.map(v => h('span', { 'data-at': v, style: `left:${at(v)}%` }, String(v)))), line); count1();
    } else fill(legend, head, L ? h('div.scale', L.stops.map(([t, c]) => h('span', { style: `--c:${c}` }, t))) : null, o === 'water' ? line : null), count1();
  }
  /** What the measure is at the place looked at, in figures. */
  const line = h('div.now'); let said = '', size = '', top = 0, drawn = null;
  function count1() {
    if (drawn === 'heat' || drawn === 'water') {
      const q = ctx.measure.field(drawn); if (!q) return; const s = drawn === 'heat' ? `Here: ${String(Math.round(q.value)).replace('-', '\u2212')} \u00b0C` : q.sea ? 'Here: open water' : `Here: ${Math.round(q.value * 100)} %`; if (s !== said) line.textContent = said = s; return;
    }
    if (!measures.MEASURES[drawn]) return; const k = ctx.measure.size.toFixed(2); if (drawn === 'power' && k !== size) legend.style.setProperty('--k', size = k);
    const q = ctx.measure.here(drawn); if (!q) return; const [n, unit] = measures.said(drawn, q.value), s = `${q.uid < 0 ? 'Whole planet' : w.site(q.uid)}: ${q.value > 0 ? `${n} ${unit}` : 'nothing'}`; if (s !== said) line.textContent = said = s;
  }
  // panels hidden: a touch on the planet brings them back
  const offs = [bus.on('measure', () => drawLegend()), bus.on('tap', () => { if (document.body.classList.contains('bare') && !new URLSearchParams(location.search).has('bare')) { document.body.classList.remove('bare'); bus.emit('hud', true); } })];
  let at = 0;
  return {
    update(v, dt) { marks.update(v, dt); const now = performance.now(); if (now - at < 250) return; at = now; if (opts.overlay === 'folk' && w.frame()?.i !== peoplesAt && !legend.contains(document.activeElement)) drawLegend(); else if (measures.MEASURES[drawn]) { if (ctx.measure.tops[drawn] !== top) drawLegend(); else count1(); } else count1(); },
    dispose() { offs.forEach(f => f()); marks.dispose(); legend.remove(); }
  };
}
