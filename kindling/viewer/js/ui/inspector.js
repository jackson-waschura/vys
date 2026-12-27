// Whatever you point at, explained: a moment, a settlement, a person, a machine, a patch of ground, a people.
// Each view is built once; the parts that change with time are redrawn when the frame does.
import { h, icon, world, desk, put, fill, spark, meter, count, amount, plural, share, upper, clamp, folkCss, ask, isLive, calm,
  JOB_WORDS, TEMPER_WORDS, EFFECT_WORDS, PROBE_WORDS, partWord } from './kit.js';
import { MachineDrawing, thumb } from './drawing.js';
import { drawTree } from './tree.js';

export function create(ctx) {
  const { data, clock, bus, rig, grid } = ctx, w = world(ctx), D = desk(ctx);
  const inner = h('div.pad'), scroll = h('div.scroll', { tabIndex: -1 }, inner);
  let here = null, past = [], parts = [], frameId = -1, drawing = null;
  const pane = D.add({ id: 'look', title: 'Look', icon: 'look', side: 'right', body: scroll, key: 'KeyI', size: 'half', fit: () => inner.querySelector('.firm'),
    onopen: () => show(here), onclose: () => { parts = []; drawing = null; bus.emit('marked', null); }, onback: () => { const p = past.pop(); if (p) { here = p; show(p); tell(); } } });

  const tell = () => bus.emit('marked', here);
  const pick = (kind, id, more) => bus.emit('select', { kind, id, ...more, inside: true });
  const link = (text, kind, id) => id === undefined || id < 0 || id === null ? text : h('button.lnk', { onclick: () => pick(kind, id) }, text);
  const person = uid => link(w.person(uid), 'person', uid), site = uid => link(w.site(uid), 'site', uid);
  const button = (label, ic, onclick, cls = 'line') => h(`button.btn.${cls}`, { onclick }, icon(ic), label);
  /** A piece that is redrawn when the frame changes, unless the keyboard is inside it. */
  const live = make => { const box = h('div'), run = () => { if (!box.contains(document.activeElement) || document.activeElement === document.body) { const v = make(); fill(box, v); } }; run(); parts.push(run); return box; };
  const keep = el => { if (el) parts.push(() => el.tick()); return el; };

  bus.on('select', s => {
    if (!s || (D.placing && !s.inside)) return;
    let { kind, id } = s;
    if (kind === 'cell') {                                        // a settlement on that ground says more than the ground
      const f = w.frame(), S = data.S;
      if (f) for (let r = 0; r < f.sites.n; r++) if (f.sites.at(r, S.cell) === id) { kind = 'site'; id = f.sites.at(r, S.uid); break; }
    }
    if (here && !(here.kind === kind && here.id === id)) { past.push(here); if (past.length > 30) past.shift(); }
    here = { kind, id, dir: s.dir };
    tell();
    if (D.isOpen('look')) show(here); else D.open('look', { size: s.quiet || kind === 'cell' ? 'peek' : 'half' });
  });

  const VIEWS = { event: eventView, site: siteView, person: personView, design: designView, cell: cellView, people: peopleView };
  function show(s) {
    parts = []; drawing = null; frameId = -1;
    pane.back.hidden = !past.length;
    scroll.scrollTop = 0;
    inner.replaceChildren();
    if (!s || !VIEWS[s.kind]) { D.title('look', 'Look'); put(inner, [homeView()]); return; }
    try { put(inner, [VIEWS[s.kind](s.id)]); } catch (e) { console.error(`cannot show ${s.kind} ${s.id}`, e); fill(inner, h('p', 'This could not be shown. The details are in the inner workings, under View.')); }
    D.fit();
    if (!calm()) inner.animate?.([{ opacity: .2 }, { opacity: 1 }], 180);
  }
  const title = t => D.title('look', upper(t));
  const when = step => h('button.lnk', { onclick: () => { clock.pause(); clock.seek(clock.frameOfStep(step)); } }, w.date(step));

  // ---- nothing chosen ----
  const homeView = () => live(() => {
    const f = w.frame();
    if (!f) return h('p.dim', 'Loading this moment.');
    const S = data.S, P = data.P, sites = [], ppl = [];
    for (let r = 0; r < f.sites.n; r++) sites.push([f.sites.at(r, S.pop), f.sites.at(r, S.uid)]);
    for (let r = 0; r < f.people.n; r++) ppl.push([f.people.at(r, P.rank), f.people.at(r, P.uid)]);
    const top = (a, n) => a.sort((x, y) => y[0] - x[0]).slice(0, n), newest = data.designs.filter(d => d.step <= clock.step).slice(-4).reverse();
    return [h('p.dim', 'Tap a settlement, a person or the ground. Or start with one of these.'),
      h('h3', 'Largest places'), top(sites, 4).map(([p, u]) => item('people', w.site(u), `${count(p)} people`, () => pick('site', u))),
      h('h3', 'Most followed'), top(ppl, 4).map(([n, u]) => item('leaders', w.person(u), plural(n, 'follower'), () => pick('person', u))),
      newest.length ? [h('h3', 'Newest machines'), newest.map(machineItem)] : null];
  });
  const item = (ic, t, sub, onclick, right, cls = '') => h('button.item' + (cls && '.' + cls), { onclick }, typeof ic === 'string' ? icon(ic) : ic, h('span.grow', t, sub ? h('small', sub) : null), right ? h('span.v', right) : null);
  const machineItem = d => item(thumb(ctx, d), upper(d.name), `${w.short(d.step)}, ${w.person(d.maker_uid)}`, () => pick('design', d.id));
  const eventItem = e => item(w.theme(e), e.title, w.short(e.step), () => { w.goEvent(e, { open: false }); pick('event', e.id); }, null, w.dark(e) ? 'dark' : '');
  const history = (list, label = 'What happened here') => {
    if (!list?.length) return null;
    const all = list.slice().sort((a, b) => a.step - b.step), best = all.length > 7 ? new Set(all.slice().sort((a, b) => b.score - a.score).slice(0, 6)) : null, box = h('div');
    const draw = full => fill(box, (full ? all : all.filter(e => !best || best.has(e))).slice(0, 200).map(eventItem), !full && best ? h('button.btn.quiet', { onclick: () => draw(true) }, `Show all ${all.length}`) : null);
    draw(false);
    return [h('h3', label), box];
  };

  // ---- a moment ----
  function eventView(id) {
    const e = data.eventById.get(id);
    title(e ? e.title : 'A lost moment');
    if (!e) return h('p.dim', 'This event is not in the recording.');
    const d = data.designById.get(e.design), out = [];
    out.push(h('p.dim', when(e.step), e.site_uid >= 0 ? [', at ', site(e.site_uid)] : null));
    if (e.text) out.push(h('p.lead', { style: 'margin-top:8px' }, e.text.replace(/^Year \d+\. /, '')));
    out.push(h('div.row.firm', button('Watch it happen', 'play', () => w.goEvent(e, { open: false }), 'primary'), w.cell(e) >= 0 ? button('Go there', 'go', () => { clock.pause(); clock.seek(clock.frameOfStep(e.step)); w.goPlace(e); }) : null));
    out.push(d ? h('div', { style: 'margin-top:12px' }, machineItem(d)) : null, e.uid >= 0 ? item('leaders', w.person(e.uid), personLine(e.uid, e.step), () => pick('person', e.uid)) : null);
    // what led to it: back along the recorded causes, the weightiest first
    const seen = new Set([e.id]), chain = [], queue = [...(data.why?.[id]?.chain || []), ...(e.causes || [])];
    while (queue.length && chain.length < 9) { const c = data.eventById.get(queue.shift()); if (!c || seen.has(c.id) || c.step > e.step) continue; seen.add(c.id); chain.push(c); queue.push(...(c.causes || [])); }
    chain.sort((a, b) => a.step - b.step);
    const after = (w.index().after.get(e.id) || []).slice().sort((a, b) => b.score - a.score).slice(0, 6).sort((a, b) => a.step - b.step);
    out.push(h('h3', 'Why it happened'));
    if (chain.length) out.push(h('ol.thread', chain.map(c => h('li', eventItem(c))), h('li.here', { style: 'padding-top:9px' }, h('b', 'And then this'))));
    else if (!data.why?.[id]?.headline) out.push(h('p.dim', 'No earlier event is recorded as its cause.'));
    out.push(verdict(e));
    if (after.length) out.push(h('h3', 'What came of it'), after.map(eventItem));
    return out;
  }
  function verdict(e) {
    const box = h('div.verdict'), who = u => u >= 0 ? person(u) : 'its cause';
    const marks = (n, of, what) => h('div.trials', { role: 'img', 'aria-label': `${what} it happened in ${n} of ${of} reruns` }, Array.from({ length: Math.min(48, of) }, (_, i) => h('i' + (i < Math.round(n * Math.min(48, of) / of) ? '.on' : ''))));
    const draw = y => {
      if (y?.headline) {
        const more = (y.text || '').startsWith(y.headline) ? y.text.slice(y.headline.length).trim() : y.text;
        fill(box, h('p', h('b', y.headline)),
          y.trials > 0 ? [h('p.dim', 'How often it happened without ', who(y.without_uid ?? -1), ':'), marks(y.same, y.trials, 'Without them')] : null,
          y.trials > 0 && y.with_trials > 0 ? [h('p.dim', 'And without somebody else from the same place:'), marks(y.with_same, y.with_trials, 'Without somebody else')] : null,
          more ? h('p.dim', more) : null);
      } else if (y && y.trials > 0) {
        const p = y.same / y.trials, u = y.without_uid ?? -1, him = u >= 0 ? w.person(u) : 'that';
        fill(box, h('p', h('b', p <= .25 ? `Without ${him}, this would probably not have happened.` : p >= .7 ? `It would most likely have happened without ${him} too.` : `${upper(him)} made a difference, but not all of it.`)),
          h('div.trials', { role: 'img', 'aria-label': `It happened in ${y.same} of ${y.trials} reruns` }, Array.from({ length: Math.min(48, y.trials) }, (_, i) => h('i' + (i < Math.round(y.same * Math.min(48, y.trials) / y.trials) ? '.on' : '')))),
          h('p.dim', `The same years were run again ${y.trials} times without `, who(u), `. It still happened in ${y.same}.`), y.text ? h('p.dim', y.text) : null);
      } else if (y?.text) fill(box, h('p', y.text));
      else if (isLive(ctx) && data.canWhy !== false) fill(box, h('p', 'Was it bound to happen? Run the same years again without whoever set it off, and count.'), h('button.btn.line', { style: 'margin-top:10px', onclick: async ev => {
        ev.target.disabled = true; ev.target.textContent = 'Running it again. This takes a while.';
        try { const a = await ask(ctx, { why: e.id }, 6e5); data.why = { ...data.why, [e.id]: a.why }; draw(a.why); } catch (err) { fill(box, h('p', err.message)); }
      } }, 'Run it again without them'));
      else fill(box, h('p.dim', 'Nobody has run these years again to see whether it would have happened anyway.'));
    };
    draw(data.why?.[e.id]);
    return box;
  }

  // ---- a settlement ----
  function siteView(uid) {
    const s = data.sites[uid] || {}, S = data.S;
    title(w.site(uid));
    const series = get => w.samples(120).map(f => { const r = f.sites.find(uid); return r < 0 ? null : [f.i, f.sites.at(r, S[get])]; }).filter(Boolean);
    return [live(() => {
      const r = w.siteRow(uid);
      if (!r) return h('p.lead', s.ended_step != null && clock.step >= s.ended_step ? ['Empty since ', w.short(s.ended_step).toLowerCase(), '.'] : ['Not yet settled. People come in ', w.short(s.founded_step ?? 0).toLowerCase(), '.']);
      const g = r.get, fed = g('fed'), warm = g('warm'), head = g('head_uid'), root = g('root_uid');
      return [h('p', h('i.swatch', { style: `background:${folkCss(ctx, g('folk'))}` }), link(w.people(root, clock.step), 'people', root)),
        h('div.facts', h('div', h('b', count(g('pop'))), h('span', 'people')), h('div', h('b', amount(g('power'))), h('span', 'kW of machines')), h('div', h('b', s.founded_step == null ? '?' : count(w.age(s.founded_step, clock.step))), h('span', 'years old'))),
        meter('Food', fed, share(fed, ['starving', 'hungry', 'short of food', 'just enough', 'well fed']), 'food' + (fed < .55 ? '.low' : '')),
        meter('Warmth', warm, share(warm, ['freezing', 'cold', 'chilly', 'mostly warm', 'warm']), 'warm' + (warm < .55 ? '.low' : '')),
        head >= 0 ? item('leaders', w.person(head), head === root ? 'Leads this place and answers to nobody' : ['Leads this place, under ', w.person(root)].join(''), () => pick('person', head)) : h('p.dim', 'Nobody leads here.')];
    }),
    h('div.row.firm', button('Go there', 'go', () => w.goSite(uid, .3)), button('Who follows whom', 'tree', () => { const r = w.siteRow(uid); if (r) pick('people', r.get('root_uid')); })),
    keep(spark(ctx, series('pop'), { label: 'People over time', format: v => count(v) })),
    live(() => {
      const r = w.siteRow(uid), out = [];
      if (!r) return null;
      for (let k = 0; k < 6; k++) { const d = r.get('d' + k), n = r.get('n' + k); if (d >= 0 && n > 0) { const x = data.designById.get(d); out.push(x ? item(thumb(ctx, x), upper(x.name), x.text, () => pick('design', d), `${count(n)}\u00d7`) : h('p.dim', `${count(n)} forgotten machines`)); } }
      const links = [];
      for (let k = 0; k < 6; k++) { const l = r.get('l' + k), t = r.get('t' + k); if (l >= 0 && data.sites[l]) links.push([t, l]); }
      links.sort((a, b) => b[0] - a[0]);
      return [h('h3', 'Machines at work'), out.length ? out : h('p.dim', 'None. Everything here is done by hand.'),
        links.length ? [h('h3', 'Trades with'), links.map(([t, l]) => item('go', w.site(l), null, () => pick('site', l), t >= 1 ? `${amount(t)} t a week` : t > .001 ? `${amount(t * 1000)} kg a week` : 'a path, no goods'))] : null];
    }),
    stores(s.cell, uid),
    history(w.index().site.get(uid))];
  }
  /** What is in store and what is missing: only a live planet knows. */
  function stores(cell, uid) {
    if (!isLive(ctx) || data.canDetail === false || cell === undefined) return null;
    const box = h('div', h('p.dim', 'Looking into the stores.'));
    ask(ctx, { detail: { step: Math.max(0, Math.round(clock.step)), cell, radius_km: 1 } }).then(({ detail }) => {
      const s = detail.sites.find(x => x.uid === uid);
      if (!s) return fill(box);
      const st = Object.entries(s.stock).sort((a, b) => b[1] - a[1]).slice(0, 10), work = Object.entries(s.labour).sort((a, b) => b[1] - a[1]).slice(0, 5), all = work.reduce((a, x) => a + x[1], 0) || 1;
      const need = s.want.map((v, i) => [v, data.manifest.names.effects[i]]).filter(x => x[0] > .3).sort((a, b) => b[0] - a[0]).slice(0, 3);
      fill(box, h('h3', 'In store'), h('dl.kv', st.map(([m, t]) => [h('dt', upper(w.material(+m, clock.t).name)), h('dd', `${amount(t)} t`)])), h('h3', 'What people do'), work.map(([j, v]) => meter(upper(JOB_WORDS[j] || j), v / all, `${Math.round(100 * v / all)}%`)),
        need.length ? h('p.dim', `Would gain most from machines that do this: ${need.map(x => EFFECT_WORDS[x[1]][0].toLowerCase()).join(', ')}.`) : null);
    }, () => fill(box));
    return box;
  }

  /** The main thing to do with a person or a people: go along with them. */
  function followButton(kind, id, label) {
    const b = h('button.btn.primary.follow', { onclick: () => { const F = ctx.follow; if (!F) return; F.is(kind, id) ? F.stop() : F.start({ kind, id }); if (F.now && D.mode === 'sheet') D.open('look', { size: 'peek' }); tick(); } }, icon('look'), h('span'));
    const tick = () => { const on = !!ctx.follow?.is(kind, id); if (b.on === on) return; b.on = on; b.lastChild.textContent = on ? 'Stop following' : label; b.setAttribute('aria-pressed', on); };
    tick(); parts.push(tick);
    return b;
  }
  /** From the one who answers to nobody down to this person: a thread with a knot for each. */
  function chainOf(uid, f) {
    const P = data.P, up = [uid]; let q = f.people.find(uid);
    while (q >= 0 && up.length < 12) { const l = f.people.at(q, P.leader_uid); if (l < 0 || up.includes(l)) break; up.push(l); q = f.people.find(l); }
    if (up.length < 2) return null;
    return [h('h3', 'Who they answer to'), h('ol.thread.chain', up.reverse().map(u => { const r = f.people.find(u), n = r >= 0 ? f.people.at(r, P.rank) : 0, S = r >= 0 ? w.site(f.people.at(r, P.site_uid)) : null;
      return u === uid ? h('li.here', h('b', w.person(u)), n ? h('small', plural(n, 'follower')) : null) : h('li', item('leaders', w.person(u), [n ? plural(n, 'follower') : null, S && 'at ' + S].filter(Boolean).join(', '), () => pick('person', u))); }))];
  }
  // ---- a person ----
  function personLine(uid, step) {
    const c = data.cast[uid];
    if (!c) return 'Nothing more is known';
    const dead = c.died_step != null && step >= c.died_step;
    return c.born_step == null ? '' : dead ? `Died in ${w.short(c.died_step).toLowerCase()}, aged ${w.age(c.born_step, c.died_step)}` : step < c.born_step ? 'Not yet born' : `Aged ${w.age(c.born_step, step)}`;
  }
  function personView(uid) {
    const c = data.cast[uid], P = data.P;
    title(w.person(uid));
    if (!c) return h('p.dim', 'Only the name was recorded.');
    const ix = w.index(), made = ix.made.get(uid) || [], kids = (ix.kids.get(uid) || []).slice(0, 12), out = [];
    out.push(live(() => {
      const r = w.personRow(uid), dead = c.died_step != null && clock.step >= c.died_step, a = [];
      a.push(h('p', personLine(uid, clock.step), r ? [', ', JOB_WORDS[data.manifest.names.jobs[r.get('job')]] || '', ' at ', site(r.get('site_uid'))] : c.site_uid >= 0 ? [', ', dead ? 'of ' : 'lives at ', site(c.site_uid)] : null, '.'));
      if (!r) { a.push(dead || clock.step < (c.born_step ?? 0) ? null : h('p.dim', 'Not among the people followed closely at this moment.')); return a; }
      const f = r.f, hp = r.get('health');
      a.push(h('div.facts', h('div', h('b', count(r.get('rank'))), h('span', 'followers')), h('div', h('b', share(hp, ['failing', 'weak', 'fair', 'good', 'strong'])), h('span', 'health'))));
return a;
    }), followButton('person', uid, 'Follow this person'), live(() => {
      const r = w.personRow(uid), a = [];
      if (!r) return null;
      const f = r.f;
      a.push(chainOf(uid, f) || (r.get('rank') > 0 ? h('p', 'Answers to nobody.') : null));
      const mine = [];
      for (let q = 0; q < f.people.n; q++) if (f.people.at(q, P.leader_uid) === uid) mine.push([f.people.at(q, P.rank), f.people.at(q, P.uid)]);
      mine.sort((x, y) => y[0] - x[0]);
      if (mine.length) a.push(h('h3', 'Followed by'), mine.slice(0, 5).map(([k, u]) => item('leaders', w.person(u), k ? plural(k, 'follower') : null, () => pick('person', u))), mine.length > 5 ? h('p.dim.small', `and ${mine.length - 5} others who are known`) : null);
      return a;
    }));
    out.push(h('div.row.acts', button('Go there', 'go', () => w.goSite(w.personRow(uid)?.get('site_uid') ?? c.site_uid ?? -1, .16)), button('Who follows whom', 'tree', () => { const r = w.personRow(uid), s = r && w.siteRow(r.get('site_uid'), r.f); pick('people', s ? s.get('root_uid') : uid); })));
    if (c.text) out.push(h('p.lead', { style: 'margin-top:14px' }, c.text));
    out.push(h('h3', 'Temper'), data.manifest.names.temper.map((k, i) => { const v = clamp(c.temper?.[i] || 0, -1, 1), [a, b] = TEMPER_WORDS[k] || ['less ' + k, k]; return h('div.lean', { role: 'img', 'aria-label': `${v < 0 ? a : b}: ${Math.abs(v) < .2 ? 'hardly' : Math.abs(v) < .55 ? 'somewhat' : 'very'}` }, h('span' + (v < -.2 ? '.on' : ''), a), h('i', { style: `--x:${v}` }), h('span' + (v > .2 ? '.on' : ''), b)); }));
    if (made.length) out.push(h('h3', 'Made'), made.map(machineItem));
    out.push(history(ix.person.get(uid), 'Life'));
    if (c.mum >= 0 || kids.length) out.push(h('h3', 'Family'), c.mum >= 0 ? h('p', 'Child of ', person(c.mum), '.') : null, kids.length ? h('p', 'Parent of ', kids.map((k, i) => [i ? ', ' : '', person(k)]), '.') : null);
    return out;
  }

  // ---- a machine ----
  function designView(id) {
    const d = data.designById.get(id);
    title(d ? upper(d.name) : 'A forgotten machine');
    if (!d) return h('p.dim', 'Nobody wrote down how it was made.');
    const E = data.manifest.names.effects, cv = h('canvas'), sheet = h('div.sheetdraw', { tabIndex: 0, role: 'img', 'aria-label': `Workshop drawing of ${d.name}. ${d.text}` }, cv, h('span.corner', 'drag to turn'));
    const m = new MachineDrawing(cv, d, { mats: data.mats, names: data.manifest.names.parts, paper: [24, 36, 49], W: 340, H: 250 });
    drawing = { m, sheet, t: 0, drawn: false };
    let hold = null;
    sheet.addEventListener('pointerdown', e => { hold = [e.clientX, e.clientY]; sheet.setPointerCapture(e.pointerId); });
    sheet.addEventListener('pointermove', e => { if (hold) { m.yaw += (e.clientX - hold[0]) * .011; if (e.pointerType === 'mouse') m.pitch = clamp(m.pitch + (e.clientY - hold[1]) * .006, .1, 1.3); hold = [e.clientX, e.clientY]; drawing.drawn = false; } });
    for (const k of ['pointerup', 'pointercancel']) sheet.addEventListener(k, () => { hold = null; });
    sheet.addEventListener('keydown', e => { const k = { ArrowLeft: -.2, ArrowRight: .2 }[e.key]; if (k) { m.yaw += k; drawing.drawn = false; e.preventDefault(); e.stopPropagation(); } });
    const chips = h('div.chips', { role: 'group', 'aria-label': 'Parts' }, m.parts().map(([p, n]) => h('button.chip', { 'aria-pressed': 'false', onclick: e => { const on = m.focus !== p; m.focus = on ? p : null; for (const c of chips.children) c.setAttribute('aria-pressed', false); e.currentTarget.setAttribute('aria-pressed', on); drawing.drawn = false; } }, `${n} ${partWord(p)}${n > 1 && !p.endsWith('s') ? 's' : ''}`)));
    // measured effects: its best probe, then how it fares in each kind of place
    const best = E.map((e, i) => { let v = 0, k = 0; d.effect.forEach((row, p) => { if (row[i] > v) { v = row[i]; k = p; } }); return { e, i, v, k }; }).filter(x => x.v > 1e-3).sort((a, b) => b.v / EFFECT_WORDS[b.e][2] - a.v / EFFECT_WORDS[a.e][2]);
    const does = best.map(({ e, v, k }) => { const [verb, unit, full] = EFFECT_WORDS[e]; return meter(verb, v / full, `${amount(v)} ${unit}`); });
    const main = best[0], top = main ? Math.max(...d.effect.map(r => r[main.i])) : 0, same = main && d.effect.every(r => Math.abs(r[main.i] - top) < top * .05);
    const uses = f => { const S = data.S, a = []; let n = 0; if (f) for (let r = 0; r < f.sites.n; r++) for (let k = 0; k < 6; k++) if (f.sites.at(r, S['d' + k]) === id) { const c = f.sites.at(r, S['n' + k]); if (c > 0) { n += c; a.push([c, f.sites.at(r, S.uid)]); } } return { n, a }; };
    const temp = Math.max(...(d.temp || [0])), fuel = Math.max(...(d.fuel || [0])), kin = [];
    for (const p of d.parent || []) if (data.designById.has(p)) kin.push(data.designById.get(p));
    const kids = data.designs.filter(x => (x.parent || []).includes(id));
    const mats = new Map(); d.part.forEach((p, i) => { if (p) mats.set(d.mat[i], (mats.get(d.mat[i]) || 0) + 1); });
    return [h('p.lead', d.text), h('p.dim', 'Made in ', w.short(d.step).toLowerCase(), ' at ', site(d.site_uid), ' by ', person(d.maker_uid), '.'),
      h('div', { style: 'height:10px' }), sheet, chips,
      h('h3', 'What the workshop measured'), does.length ? does : h('p.dim', 'It moves, but does nothing useful.'),
      h('div.facts', h('div', h('b', d.crew < .5 ? 'none' : amount(d.crew)), h('span', d.crew > 1.4 || d.crew < .5 ? 'people to run it' : 'person to run it')), h('div', h('b', d.life >= 104 ? amount(Math.round(d.life / 52)) : amount(d.life)), h('span', d.life >= 104 ? 'years until worn out' : 'weeks until worn out')), temp > 60 ? h('div', h('b', `${count(temp)}\u00b0C`), h('span', 'at its hottest')) : null, fuel > .5 ? h('div', h('b', amount(fuel)), h('span', 'kg of fuel a week')) : null, d.burst > 1e-4 ? h('div', h('b', `1 in ${count(1 / d.burst)}`), h('span', 'chance to burst, each week')) : null),
      main ? [h('h3', 'Where it works'), same ? h('p', 'It does the same in every kind of weather and water.') : h('table.grid8', { 'aria-label': `${EFFECT_WORDS[main.e][0]}, by place` }, h('tbody', d.effect.map((r, p) => h('tr', h('th', { scope: 'row' }, PROBE_WORDS[p]), h('td', { style: 'width:46%' }, h('i', { style: `--x:${top ? r[main.i] / top : 0}` })), h('td', { style: 'width:24%' }, r[main.i] > top * .005 ? amount(r[main.i]) : 'stands still')))))] : null,
      h('p.dim', { style: 'margin-top:12px' }, `Built from ${[...mats].sort((a, b) => b[1] - a[1]).map(([s]) => w.material(s, clock.frameOfStep(d.step)).name).map((x, i) => i ? x.toLowerCase() : x[0].toLowerCase() + x.slice(1)).join(', ')}.`),
      h('h3', 'Where it comes from'), h('div.lineage', kin.length ? kin.map(p => item(thumb(ctx, p), upper(p.name), `${w.short(p.step)}. ${changed(p, d)}`, () => pick('design', p.id))) : h('p.dim', 'Nothing came before it. Someone put the parts together for the first time.')),
      kids.length ? [h('h3', 'What it led to'), kids.slice(0, 12).map(machineItem), kids.length > 12 ? h('p.dim', `and ${kids.length - 12} more`) : null] : null,
      keep(spark(ctx, w.samples(90).map(f => [f.i, uses(f).n]), { label: 'In use over time', format: v => count(v) })),
      live(() => { const u = uses(w.frame()), a = u.a.sort((x, y) => y[0] - x[0]); return [h('h3', 'Where it stands'), a.length ? [a.slice(0, 5).map(([c, s]) => item('people', w.site(s), null, () => { pick('site', s); }, `${count(c)}\u00d7`)), a.length > 5 ? h('p.dim', `and ${plural(a.length - 5, 'other place')}`) : null, h('div.row.acts', button('See one turning', 'go', () => w.goSite(a[0][1], .09)))] : h('p.dim', clock.step < d.step ? 'Not yet invented.' : 'Nowhere, at this moment.')]; }),
      history(w.index().design.get(id), 'Its story')];
  }
  const changed = (a, b) => { let n = 0; for (let i = 0; i < a.part.length; i++) if (a.part[i] !== b.part[i] || (a.part[i] && a.mat[i] !== b.mat[i])) n++; return n ? `${plural(n, 'block')} changed since` : 'The same blocks'; };

  // ---- a patch of ground ----
  function cellView(cell) {
    title('Ground');
    const v = name => { const f = w.frame(), a = f?.field(name); return a ? data.value(name, a[cell]) : 0; };
    const line = (name, label, o, from, to) => keep(spark(ctx, w.samples(200, from, to).map(f => [f.i, data.value(name, f.field(name)[cell])]), { label, ...o }));
    const L = data.land(clock.t), z = L ? L.height[cell] : 0, dir = grid.dir(cell, rig.focus.clone()), lat = Math.asin(dir.z) * 180 / Math.PI;
    const t = clock.t, per = v => `${Math.round(v * 100)}%`, river = L ? L.river[cell] : 0;
    return [live(() => {
      const land = z >= 0, T = v('temp'), snow = v('snow'), ice = v('ice'), wet = v('moist'), wood = v('forest'), farm = v('farm'), ppl = v('people'), dirt = v('dirt');
      const words = land ? [wood > .55 ? 'Forest' : farm > .3 ? 'Farmland' : wood > .2 ? 'Open woodland' : wet < .2 ? 'Dry, bare ground' : 'Grassland', z > 1500 ? 'high in the mountains' : z > 500 ? 'in the hills' : 'on low ground', river > 150 ? 'by a great river' : river > 90 ? 'by a stream' : null, snow > 5 ? 'under snow' : null, dirt > .3 ? 'and fouled' : null].filter(Boolean).join(', ') : ice > .5 ? 'Frozen sea' : z < -1500 ? 'Deep sea' : 'Shallow sea';
      return [h('p.lead', words + '.'), h('div.facts', h('div', h('b', `${count(Math.abs(z))} m`), h('span', land ? 'above the sea' : 'deep')), h('div', h('b', `${Math.round(T)}\u00b0C`), h('span', 'this season')), h('div', h('b', `${Math.round(Math.abs(lat))}\u00b0`), h('span', lat >= 0 ? 'north' : 'south')), land && ppl > .05 ? h('div', h('b', amount(ppl)), h('span', 'people on each km\u00b2')) : null),
        land ? [meter('Water in the soil', wet, share(wet, ['parched', 'dry', 'fair', 'moist', 'soaked'])), meter('Trees', wood, per(wood), 'food'), meter('Under crops', farm, per(farm)), dirt > .02 ? meter('Fouled by smoke and waste', dirt, per(dirt), 'low') : null] : null, nearest(dir)];
    }), h('div.row.acts', button('Go there', 'go', () => w.goCell(cell, 8))),
    h('h3', 'The years around now'), line('temp', 'Temperature', { format: v => `${Math.round(v)}\u00b0C`, color: '#d99a6c', zero: false, fillTo: false }, t - 30, t + 30), z >= 0 ? line('snow', 'Snow lying', { format: v => `${amount(v)} mm of water`, color: '#b9cfdd' }, t - 30, t + 30) : line('ice', 'Sea ice', { format: per, color: '#b9cfdd' }, t - 30, t + 30),
    z >= 0 ? [h('h3', 'All of history'), line('forest', 'Trees', { format: per, color: 'var(--moss)' }), line('farm', 'Under crops', { format: per, color: '#d8c07c' }), line('people', 'People on each km\u00b2', {}), line('dirt', 'Fouled', { format: per, color: 'var(--madder)' })] : null];
  }
  function nearest(dir) {
    const f = w.frame(), S = data.S, v = dir.clone(); let best = -1, d2 = 9;
    if (f) for (let r = 0; r < f.sites.n; r++) { if (!ctx.home(f.sites.at(r, S.uid), v)) continue; const q = v.distanceToSquared(dir); if (q < d2) { d2 = q; best = f.sites.at(r, S.uid); } }
    return best < 0 ? h('p.dim', 'Nobody lives on this planet yet.') : h('p', 'Nearest settlement: ', site(best), `, ${count(2 * Math.asin(Math.min(1, Math.sqrt(d2) / 2)) * 300)} km away.`);
  }

  // ---- a people ----
  const entryOf = root => { let best = null, on = -Infinity, any = null; for (const k in w.peoples) for (const [s, u] of w.peoples[k].roots || []) if (u === root) { any ||= w.peoples[k]; if (s <= clock.step && s > on) { best = w.peoples[k]; on = s; } } return best || any; };
  /** The story of a people as recorded: whom they came from, who led them and for how long. */
  function storyOf(p) {
    if (!p || clock.step < p.founded_step) return null;
    const now = clock.step, mum = p.from != null ? w.peoples[p.from] : null, over = p.ended_step != null && now >= p.ended_step, years = Math.round(((over ? p.ended_step : now) - p.founded_step) / 52), span = years < 1 ? 'less than a year' : plural(years, 'year');
    return h('p.lead', p.founded_step <= 0 ? 'One of the first peoples' : mum ? ['Broke away from ', link(mum.name, 'people', p.from), ` in ${w.short(p.founded_step).toLowerCase()}`] : `A people since ${w.short(p.founded_step).toLowerCase()}`, over ? `, and gone by ${w.short(p.ended_step).toLowerCase()}. They lasted ${span}.` : `. They have lasted ${span} so far.`);
  }
  /** Who led them, one after another, up to now. */
  function reigns(p) {
    const R = (p?.roots || []).filter(([s]) => s <= clock.step);
    if (R.length < 2) return null;
    const stop = Math.min(clock.step, p.ended_step ?? Infinity), long = R.map(([s, u], i) => [(R[i + 1]?.[0] ?? stop) - s, u]).sort((a, b) => b[0] - a[0])[0];
    return [h('h3', 'Led by, in turn'), h('p.dim', person(long[1]), ` led them longest at one stretch, for ${plural(Math.max(1, Math.round(long[0] / 52)), 'year')}.`), R.length > 6 ? h('p.dim', `The last six of ${R.length}:`) : null,
      h('ol.thread.chain', R.slice(-6).map(([s, u], i, a) => h('li' + (i === a.length - 1 ? '.here' : ''), item('leaders', w.person(u), `from ${w.short(s).toLowerCase()}`, () => pick('person', u)))))];
  }
  /** Events of everyone who led them, while they led. */
  function deeds(root) {
    const p = entryOf(root), I = w.index().person, seen = new Set(), out = [];
    for (const [i, [s, u]] of (p?.roots || [[-Infinity, root]]).entries()) { const to = p?.roots[i + 1]?.[0] ?? p?.ended_step ?? Infinity; for (const e of I.get(u) || []) if (e.step >= s - 13 && e.step <= to + 13 && !seen.has(e.id)) { seen.add(e.id); out.push(e); } }
    return out;
  }
  function peopleView(root) {
    title(w.people(root, clock.step));
    // a people outlives its leaders: the card stays with the people, whoever leads it at the moment on show
    const P0 = entryOf(root), lead = (step = clock.step) => { let u = root; if (P0) { u = P0.roots[0][1]; for (const [s, x] of P0.roots) if (s <= step) u = x; } return u; };
    const S = data.S, own = (f, u = lead(clock.step0 + f.i * clock.stepsPerFrame)) => { let n = 0, p = 0, hue = 0; for (let r = 0; r < f.sites.n; r++) if (f.sites.at(r, S.root_uid) === u) { n++; p += f.sites.at(r, S.pop); hue = f.sites.at(r, S.folk); } return { n, p, hue }; };
    return [live(() => storyOf(P0)), followButton('people', root, 'Follow this people'), live(() => {
      const f = w.frame(), u = lead(), o = f ? own(f, u) : { n: 0 };
      if (!o.n) return h('p.lead', P0?.ended_step != null && clock.step >= P0.ended_step ? `No longer a people of their own since ${w.short(P0.ended_step).toLowerCase()}.` : P0 && clock.step < P0.founded_step ? 'Not yet a people of their own.' : `${w.person(u)} leads nobody at this moment.`);
      const t = drawTree(ctx, u, f, { width: Math.max(280, inner.clientWidth || 340), onpick: u => pick('person', u) }), box = h('div.treebox');
      if (t) { box.append(t.svg); requestAnimationFrame(() => { box.scrollLeft = (box.scrollWidth - box.clientWidth) / 2; }); }
      const wide = t && t.n > 1 ? t.n / (t.depth + 1) : 0;
      return [h('p', h('i.swatch', { style: `background:${folkCss(ctx, o.hue)}` }), 'Led by ', person(u), '.'), h('div.facts', h('div', h('b', count(o.p)), h('span', 'people')), h('div', h('b', count(o.n)), h('span', o.n === 1 ? 'settlement' : 'settlements')), t ? h('div', h('b', t.depth), h('span', t.depth === 1 ? 'layer of leaders below' : 'layers of leaders below')) : null),
        t && t.n > 1 ? [box, h('p.dim', { style: 'margin-top:8px' }, `${t.depth >= 4 && wide < 12 ? 'A tall order: word passes through many hands.' : t.depth <= 2 ? 'A flat order: most answer to the top directly.' : 'Leaders of leaders, a few layers deep.'} Only well-known people are drawn; thicker threads carry more followers.`)] : h('p.dim', 'None of the followers are known by name.')];
    }), keep(spark(ctx, w.samples(120).map(f => [f.i, own(f).p]), { label: P0 ? 'How many they were' : `People led by ${w.person(root)}`, format: v => count(v) })),
    live(() => reigns(P0)), history(deeds(root), 'What they lived through')];
  }

  let at = 0, drawnT = -9;
  return {
    update(view, dt) {
      if (!D.isOpen('look')) return;
      const now = performance.now();
      if (drawing) {
        const W = Math.min(scroll.clientWidth, 460), H = Math.round(W * .7), m = drawing.m;
        if (W > 50 && (m.W !== W || m.H !== H)) { m.W = W; m.H = H; drawing.drawn = false; }
        const box = drawing.sheet.offsetTop - scroll.scrollTop, seen = box < scroll.clientHeight + 100 && box + H > -40;
        if (seen && (!drawing.drawn || (m.moving && !calm() && now - (drawing.at || 0) > 30))) { drawing.t += Math.min(.1, (now - (drawing.at || now)) / 1000); drawing.at = now; drawing.drawn = true; m.draw(drawing.t); }
      }
      if (now - at < (clock.playing ? 700 : 350)) return;
      at = now;
      const f = w.frame(), key = f ? f.i : -1;
      if (key !== frameId || Math.abs(clock.t - drawnT) > .4) { frameId = key; drawnT = clock.t; for (const p of parts) p(); }
    },
    dispose() {}
  };
}
