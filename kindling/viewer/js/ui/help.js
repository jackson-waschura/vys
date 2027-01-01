// Help, the first welcome and a short tour. Shown once; it can be asked for again under View.
import { h, icon, world, desk, fill, memory, folkCss, calm } from './kit.js';

export function create(ctx) {
  const { bus, data, clock } = ctx, w = world(ctx), D = desk(ctx), touch = matchMedia('(pointer: coarse)').matches, modal = ctx.ui.slot('modal');
  const key = (k, t) => [h('kbd', k), h('span', t)], col = (c, t) => h('p', h('i.swatch', { style: `background:${c}` }), t);
  const body = h('div.scroll', { tabIndex: -1 }, h('div.pad',
    h('p.lead', 'Nobody wrote what happens here. The planet grows from a dozen causes, and people try to live on it.'),
    h('h3', 'Moving about'), h('div.keys', touch ? [key('One finger', 'turn the planet'), key('Two fingers', 'pinch to go closer, move together to tilt or turn'), key('Tap', 'ask about whatever is there'), key('Tap twice', 'go closer. Keep the second tap down and slide to go closer or farther with one thumb'), key('Compass', 'there when the view is turned: a tap puts north up')]
      : [key('Drag', 'turn the planet'), key('Scroll', 'go closer, all the way to a workshop'), key('Right drag', 'tilt and turn the view'), key('Click', 'ask about whatever is there')]),
    h('h3', 'Time'), h('p', 'The woven band is the whole history. It is as tall as the population, squeezed so that small beginnings show, and dyed in the colours of the peoples. The gold thread is the number of machines. Stitches below it are events: longer ones mattered more, red ones hurt.'),
    h('p', { style: 'margin-top:8px' }, 'Drag along the band to travel. Move your finger up while dragging to go in smaller steps. The narrow tape under it moves season by season. Time slows down as you go closer to the ground.'),
    h('h3', 'What the colours mean'), [.02, .3, .62].map((x, i) => col(folkCss(ctx, x), ['Dye in the cloth is people. Every people has a dye of its own,', 'unlike that of its neighbours, and keeps it whoever leads.', 'Where a town changes sides, its dye changes with it.'][i])), col('#e3b45c', 'Gold round a town from high up is machine power. Low down, gold is ripe grain or thatch.'),
    h('h3', 'Why?'), h('p', 'Open any event to see what led to it and what came of it. For some, history was run again many times without the person who set it off, to see whether it would have happened anyway.'),
    touch ? null : [h('h3', 'Keys'), h('div.keys', [['Space', 'play or pause'], ['J and L', 'back or on to the next thing that mattered'], ['Comma and full stop', 'one season back or on'], ['Square brackets', 'slower or faster'], ['W A S D, arrows', 'move over the ground'], ['Z X, Q E, R F', 'closer or farther, turn, tilt'], ['0', 'the whole planet'], ['T, I, G, P, V', 'story, look, act, planet, view'], ['N', 'day or night'], ['H', 'hide the panels'], ['Escape', 'close']].map(([a, b]) => key(a, b)))]));
  D.add({ id: 'help', title: 'How this works', icon: 'help', side: 'right', body, key: null, size: 'full' });

  // ---- welcome ----
  function welcome() {
    const best = data.events.filter(e => ['invention', 'first_of_kind', 'collapse', 'conquest', 'famine', 'eruption', 'epidemic', 'split'].includes(w.kind(e))).sort((a, b) => b.score - a.score), picks = [], had = new Set();
    for (const e of best) { const k = w.theme(e); if (had.has(k) && picks.length + 3 > best.length === false && had.size < 3 && best.some(x => !had.has(w.theme(x)))) continue; had.add(k); picks.push(e); if (picks.length === 3) break; }
    const m = data.manifest, close = () => { D.layout(); modal.replaceChildren(); memory.set('met', '1'); removeEventListener('keydown', esc, true); };
    const first = h('button.btn', { style: 'width:100%;min-height:50px', onclick: () => { close(); clock.seek(0); clock.play(); setTimeout(tour, 900); } }, icon('play'), 'Watch from the beginning');
    const card = h('section.panel.dialog.welcome', { role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'hello' }, h('div.scroll', h('div.pad',
      h('h1', { id: 'hello', style: 'font-size:var(--t2)' }, m.title), h('p.lead', { style: 'margin:6px 0 14px' }, m.planet_text || 'A new planet.'), first,
      picks.length ? [h('h3', 'Or start with'), picks.map(e => h('button.item' + (w.dark(e) ? '.dark' : ''), { onclick: () => { close(); w.goEvent(e); } }, icon(w.theme(e)), h('span.grow', e.title, h('small', w.short(e.step)))))] : null)));
    const esc = e => {
      if (e.code === 'Escape') { close(); e.stopPropagation(); }
      if (e.code === 'Tab') { const L = [...card.querySelectorAll('button')], i = L.indexOf(document.activeElement); L[(i + (e.shiftKey ? -1 : 1) + L.length) % L.length].focus(); e.preventDefault(); }
    };
    modal.replaceChildren(card); addEventListener('keydown', esc, true);
    modal.onclick = e => { if (e.target === modal) close(); };
    first.focus({ preventScroll: true });
    if (D.mode === 'sheet') ctx.ui.inset('bottom', card.offsetHeight + D.dock + 14);
  }

  // ---- tour ----
  let tip = null, stopTour = () => {};
  function tour() {
    stopTour();
    const steps = [
      [null, 'This is the whole planet', touch ? 'Turn it with one finger. Pinch to go closer, all the way down to a single workshop.' : 'Drag to turn it. Scroll to go closer, all the way down to a single workshop.'],
      ['.weave', 'All of history', 'Drag along the woven band to travel through time. It is dyed in the colours of the peoples and as tall as their numbers.'],
      ['.dock nav button:nth-child(1)', 'The story', 'Everything that happened, in order. Press an event and you are taken there just before it happens.'],
      ['.dock nav button:nth-child(2)', 'Ask why', touch ? 'Tap anything on the planet: a settlement, a person, a machine, bare ground. You will see how it came to be.' : 'Click anything on the planet: a settlement, a person, a machine, bare ground. You will see how it came to be.']];
    let i = 0;
    const end = () => { tip?.remove(); tip = null; memory.set('toured', '1'); removeEventListener('resize', place); off(); stopTour = () => {}; };
    const place = () => {
      if (!tip) return; tip.hidden = false;
      const t = steps[i][0] && ctx.ui.root.querySelector(steps[i][0]), r = t?.getBoundingClientRect(), b = tip.getBoundingClientRect();
      const x = r ? Math.min(innerWidth - b.width - 12, Math.max(12, r.left + r.width / 2 - b.width / 2)) : (innerWidth - b.width) / 2, y = r ? r.top - b.height - 18 : innerHeight * .56;
      tip.style.left = x + 'px'; tip.style.top = Math.max(12, y) + 'px'; tip.classList.toggle('free', !r);
      if (r) tip.style.setProperty('--ax', Math.min(b.width - 18, Math.max(18, r.left + r.width / 2 - x)) + 'px');
      // never over what somebody is reading: on a phone it waits until the sheet is closed, on a wide screen while a panel lies where it would stand
      const c = tip.getBoundingClientRect(), under = id => { const q = D.panels.get(id).el.getBoundingClientRect(); return q.left < c.right + 20 && q.right > c.left - 20 && q.top < c.bottom + 20 && q.bottom > c.top - 20; };
      tip.hidden = D.mode === 'wide' ? D.shown.some(under) : D.shown.length > 0;
    };
    const show = () => {
      const [, t, s] = steps[i], last = i === steps.length - 1;
      tip?.remove();
      const next = h('button.btn', { onclick: () => { if (last) end(); else { i++; show(); } } }, last ? 'Done' : 'Next');
      tip = h('div.tip', { role: 'dialog', 'aria-label': t }, h('h2', { style: 'font-size:var(--t1)' }, t), h('p', { style: 'margin-top:4px' }, s), h('div.row', last ? h('span') : h('button.btn.quiet', { onclick: end }, 'Skip'), next));
      ctx.ui.root.append(tip); place(); if (!tip.hidden) next.focus({ preventScroll: true });
    };
    const off = bus.on('desk', place); stopTour = end; addEventListener('resize', place); show();
  }
  const q = new URLSearchParams(location.search);
  const offs = [bus.on('tour', tour)];
  const begin = () => { if (!memory.get('met') && !q.has('shot') && !q.has('bare') && !data.inBrowser && location.hash !== '#debug' && !q.has('frame')) welcome(); };
  if (data.events.length) setTimeout(begin, 900); else { const off = bus.on('data', ({ name }) => { if (name === 'events') { off(); setTimeout(begin, 900); } }); }
  ctx.welcome = welcome;
  return { dispose() { offs.forEach(f => f()); stopTour(); modal.replaceChildren(); } };
}
