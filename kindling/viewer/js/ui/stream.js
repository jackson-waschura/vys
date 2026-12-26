// The story: every recorded event in order, as a list that only ever holds the rows you can see.
import { h, icon, world, desk, THEMES, count } from './kit.js';

const ROW = 66;
// What sort of story an entry tells, for those found by looking over many years (event.story, watcher/stories.py).
const SORTS = { spread: 'an idea that caught on', overtaken: 'a better way', other_use: 'an odd use', extinct: 'a lost craft', inventor: 'an inventor', cradle: 'where ideas come from', obituary: 'a life looked back on',
  one_good: 'living by one trade', traders: 'a trading place', kept: 'a place that is fed', ware: 'something everybody sells', hub: 'a crossroads', deep: 'many ranks', flat: 'one leader for all', house: 'a ruling family', comeback: 'a comeback',
  downfall: 'a downfall', people_rise: 'a people rises', people_fall: 'a people shrinks', people_end: 'the end of a people', eclipse: 'a new largest place', restless: 'someone who changes sides', machine_town: 'a town of machines',
  craft_town: 'a town of one craft', hungry: 'years of hunger', alone: 'keeping apart', moving: 'years of settling', raiders: 'living by raids' };

export function create(ctx) {
  const { data, clock, bus } = ctx, w = world(ctx), D = desk(ctx);
  let proven = false, themes = new Set(), big = null, words = '', list = [], follow = true, pool = [], top = -1, cur = -1;
  const field = h('input.field', { type: 'search', placeholder: 'Search the story', 'aria-label': 'Search the story', oninput: () => { words = field.value.trim().toLowerCase(); filter(); } });
  const chip = (id, label, ic) => h('button.chip', { 'aria-pressed': 'false', onclick: e => { themes.has(id) ? themes.delete(id) : themes.add(id); e.currentTarget.setAttribute('aria-pressed', themes.has(id)); filter(); } }, ic && icon(ic), label);
  const followb = h('button.chip', { onclick: () => { follow = !follow; if (follow) reveal(); foot(); } });
  const bigb = h('button.chip', { onclick: () => { big = !big; filter(); } }, 'What mattered');
  // causes that were tested by running history again without them
  const known = e => !!data.why?.[e.id]?.headline, provenb = h('button.chip', { hidden: true, 'aria-pressed': 'false', onclick: () => { proven = !proven; filter(); } }, h('i.why', { 'aria-hidden': 'true' }), 'Cause known');
  const chips = h('div.chips', { role: 'group', 'aria-label': 'Kinds of event' }, followb, bigb, provenb, THEMES.map(([id, l]) => chip(id, l, id)));
  const log = h('div.log', { role: 'list' }), needle = h('i.needle'), box = h('div.scroll', { tabIndex: -1 }, log);
  const none = h('p.dim', { style: 'padding:14px 18px' }, 'Nothing like that was recorded.');
  log.append(needle, none);
  const total = h('span.dim.small'), find = h('div.find', { hidden: true }, field, total);
  const body = h('div', { style: 'display:contents' }, find, chips, box);
  const pane = D.add({ id: 'story', title: 'Story', icon: 'story', side: 'left', body, key: 'KeyT', onopen: () => { filter(); if (follow) reveal(); } });

  pane.extra.append(h('button.ib', { 'aria-label': 'Search the story', onclick: () => { find.hidden = !find.hidden; if (find.hidden) { field.value = words = ''; filter(); } else field.focus(); } }, icon('search')));

  const foot = () => {
    total.textContent = list.length === data.events.length ? `${count(list.length)} events` : `${count(list.length)} of ${count(data.events.length)} events`;
    followb.textContent = 'Follow along';
    followb.setAttribute('aria-pressed', follow);
  };
  function filter() {
    if (big === null) big = data.events.length > 500;
    provenb.hidden = !data.events.some(known); if (provenb.hidden) proven = false;
    bigb.setAttribute('aria-pressed', big); provenb.setAttribute('aria-pressed', proven);
    let least = 0;
    if (big && !proven && data.events.length) { const s = data.events.map(e => e.score).sort((a, b) => b - a); least = Math.max(.3, s[Math.min(s.length - 1, Math.max(60, Math.floor(s.length * .15)))]); }
    list = data.events.filter(e => e.score >= least && (!proven || known(e)) && (!themes.size || themes.has(w.theme(e))) && (!words || words.split(/\s+/).every(q => `${e.title} ${e.text}`.toLowerCase().includes(q))));
    log.style.height = list.length * ROW + 24 + 'px';
    top = -1; cur = -1;
    foot(); draw();
  }
  const row = () => {
    const t = h('span.t'), s = h('small'), g = h('span.grow', t, s), el = h('button.item', { role: 'listitem', onclick: () => open(el.ev) }, h('span'), g, h('i.why', { role: 'img', 'aria-label': 'Cause known' }));
    el.t = t; el.s = s; el.why = el.lastChild; log.append(el); return el;
  };
  function open(e) {
    follow = true; foot();
    w.goEvent(e);
    if (D.mode === 'sheet') D.open('look', { size: 'peek' });
  }
  function draw() {
    if (!D.isOpen('story')) return;
    const a = Math.max(0, Math.floor(box.scrollTop / ROW) - 3), b = Math.min(list.length, a + Math.ceil(box.clientHeight / ROW) + 7);
    const want = b - a;
    while (pool.length < want) pool.push(row());
    for (let k = 0; k < pool.length; k++) {
      const el = pool[k], i = a + k;
      el.hidden = i >= b;
      if (i >= b) continue;
      const e = list[i];
      if (el.ev !== e) {
        el.ev = e; el.t.textContent = e.title; el.s.textContent = `${w.short(e.step)}${SORTS[e.story] ? ': ' + SORTS[e.story] : e.site_uid >= 0 && !e.title.includes(w.site(e.site_uid)) ? ', ' + w.site(e.site_uid) : ''}`; el.why.hidden = !known(e);
        el.firstChild.replaceWith(icon(w.theme(e)));
        el.classList.toggle('big', e.score >= .6); el.classList.toggle('dark', w.dark(e));
      }
      el.style.transform = `translateY(${i * ROW + 6}px)`;
      el.classList.toggle('later', i > cur); el.setAttribute('aria-current', i === cur);
    }
    none.hidden = list.length > 0;
    needle.style.top = (cur + 1) * ROW + 4 + 'px'; needle.hidden = !list.length;
    top = a;
  }
  const place = () => { let a = 0, b = list.length; const s = clock.step + .5; while (a < b) { const m = a + b >> 1; list[m].step <= s ? a = m + 1 : b = m; } return a - 1; };
  const reveal = () => { const y = Math.max(0, (cur + 1) * ROW - box.clientHeight * .62); if (Math.abs(box.scrollTop - y) > 4) { box.scrollTop = y; } };
  box.addEventListener('scroll', () => { draw(); }, { passive: true });
  for (const k of ['wheel', 'touchmove', 'pointerdown']) box.addEventListener(k, () => { if (follow) { follow = false; foot(); } }, { passive: true });
  const offs = [bus.on('data', ({ name }) => { if (name === 'events' || name === 'sites' || name === 'why') { pool.forEach(p => { p.ev = null; }); filter(); } }), bus.on('desk', e => { if (e.open === 'story') draw(); })];
  let at = 0;
  return {
    update() {
      const now = performance.now();
      if (now - at < 200 || !D.isOpen('story')) return;
      at = now;
      const c = place();
      if (c !== cur) { cur = c; draw(); if (follow) reveal(); }
    },
    resize: () => draw(),
    dispose() { offs.forEach(f => f()); }
  };
}
