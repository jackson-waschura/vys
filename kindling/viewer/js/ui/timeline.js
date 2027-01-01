// The bar of time at the bottom, the date on the sky, and the buttons that open the other panels.
//
// The band is the history as woven cloth: its height is the population (square root, so that small beginnings show),
// its colours are the peoples in their own dye, measured from every frame in memory. Stitches under it are events, as
// long as they mattered. The tape below shows the few years around now, season by season, for exact steps.
import { h, icon, world, desk, clamp, count, folkCss, pencil, isLive, calm, townHere } from './kit.js';
import { DYES } from '../dyes.js';
import { create as globelet } from './globelet.js';

const BINS = DYES, PX = 12, TAPE = 28;                                  // hues told apart in the band; pixels per season on the tape
const TINT = ['#6f8a5c', '#c2a35a', '#a8643f', '#8fb0c6'];

export function create(ctx) {
  const { clock, bus, data, view } = ctx, w = world(ctx), D = desk(ctx);
  const playb = h('button.btn.playb', { 'aria-label': 'Play', onclick: () => press() });
  const pace = h('button.btn.quiet.pace', { onclick: () => clock.setSpeed(clock.speed >= 64 ? .25 : clock.speed * 2), title: 'How fast time passes' });
  const cloth = h('canvas'), tapeC = h('canvas'), ghost = h('i.ghost', { hidden: true }), head = h('i.head');
  const weave = h('div.weave', { role: 'slider', tabIndex: 0, 'aria-label': 'Time', 'aria-valuemin': 0 }, cloth, ghost, head);
  const tape = h('div.tape', { 'aria-hidden': 'true' }, tapeC);
  const ball = globelet(ctx, 92), pday = h('b'), pline = h('p'), pbig = h('p.big'), preview = h('div.preview', { hidden: true }, ball.el, h('div', pday, pline, pbig));
  const moment = h('button.moment.gone', { tabIndex: -1, onclick: () => { if (shown) { clock.pause(); bus.emit('select', { kind: 'event', id: shown.id }); } } });
  const nav = h('nav', { 'aria-label': 'Panels' });
  const dock = h('section.dock', { 'aria-label': 'Time' }, moment, playb, h('div.band', weave, tape, preview), pace, nav);
  ctx.ui.slot('bottom').append(dock);
  const y = h('div.y.num'), s1 = h('div.s'), s2 = h('div.s.num'), when = h('div.when', { role: 'status', 'aria-live': 'off' }, y, s1, s2);
  const right = h('div.topright'), live = h('button.btn.quiet.livechip', { hidden: true, onclick: () => liveToggle() }, h('i'), h('span'));
  right.append(live);
  ctx.ui.slot('top').append(when, right);
  ctx.topright = right;
  // what stands on the right (a legend, a label) takes room from the date: then it says less, instead of breaking its lines
  let tight = false; const rightIs = new ResizeObserver(() => { tight = right.offsetWidth > 0 && ctx.ui.root.clientWidth - right.offsetWidth < 330; }); rightIs.observe(right);

  // ---- panel buttons ----
  const ORDER = ['story', 'look', 'act', 'planet', 'view'], LABEL = { story: 'Story', look: 'Look', act: 'Act', planet: 'Planet', view: 'View' };
  const tabs = {};
  const sync = () => {
    for (const id of ORDER) if (D.panels.has(id) && !tabs[id]) {
      tabs[id] = h('button', { 'aria-pressed': 'false', onclick: () => D.toggle(id, true) }, icon(id), h('span', LABEL[id]));
      nav.replaceChildren(...ORDER.map(i => tabs[i]).filter(Boolean));
      measure();
    }
    for (const id in tabs) tabs[id].setAttribute('aria-pressed', D.isOpen(id));
  };

  // ---- playing ----
  const press = () => {
    if (clock.live && !clock.playing && clock.t >= clock.n - 1.01) { clock.play(); clock.follow = true; return; }
    clock.toggle();
  };
  let running = true, busy = null;
  const liveToggle = () => { running = !running; data.send({ pause: !running }); chip(); };
  const chip = () => {
    live.hidden = !isLive(ctx);
    live.classList.toggle('rest', !running);
    live.lastChild.textContent = busy ? busy.replace(' %', '%') : running ? 'This planet is growing' : 'Growth is paused';
    live.setAttribute('aria-label', running ? 'This planet is growing. Press to pause it.' : 'Growth is paused. Press to go on.');
  };
  const state = () => {
    playb.replaceChildren(icon(clock.playing ? 'pause' : 'play'));
    playb.setAttribute('aria-label', clock.playing ? 'Pause' : 'Play');
    pace.textContent = `${{ .25: '\u00bc', .5: '\u00bd' }[clock.speed] || +clock.speed.toFixed(2)}\u00d7`;
    pace.setAttribute('aria-label', `Speed ${clock.speed} times. Press for the next speed.`);
  };

  // ---- the band ----
  let W = 0, HH = 46, bandDirty = true, bandAt = 0;
  const shareOf = f => {
    let s = w.shares.get(f.i);
    if (s && s.n === f.sites.n) return s;
    s = new Float32Array(BINS); s.n = f.sites.n;
    let sum = 0;
    const T = f.sites, S = data.S;
    for (let r = 0; r < T.n; r++) { const p = T.at(r, S.pop); s[Math.round((T.at(r, S.folk) % 1 + 1) % 1 * BINS) % BINS] += p; sum += p; }
    if (sum) for (let k = 0; k < BINS; k++) s[k] /= sum;
    w.shares.set(f.i, s);
    return s;
  };
  /** In small steps, the drawing itself in one, so that the band never blinks. */
  function* drawBand() {
    const n = Math.max(2, clock.n), sum = data.manifest.summary || {}, pop = sum.pop || [], base = HH - 11;
    const X = f => f / (n - 1) * W;
    let top = 1; for (const p of pop) if (p > top) top = p;
    const Y = p => Math.sqrt(p / top) * (base - 2);
    const sm = w.samples(260).filter(f => f.sites.n), shares = [];
    yield; for (const f of sm) { shares.push([f.i, shareOf(f)]); if (shares.length % 12 === 0) yield; }
    sm.length = 0; sm.push(...shares); yield;
    const cols = Math.ceil(W / 2), at = new Float32Array(BINS), low = new Float32Array(cols + 1).fill(base), edge = Array.from({ length: BINS }, () => new Float32Array(cols + 1));
    let k = 0;
    for (let i = 0; i <= cols; i++) {
      const f = i / cols * (n - 1), p = pop.length ? pop[Math.min(pop.length - 1, Math.floor(f))] + ((pop[Math.min(pop.length - 1, Math.ceil(f))] || 0) - pop[Math.min(pop.length - 1, Math.floor(f))]) * (f % 1) : 0, H = Y(p);
      while (k + 1 < sm.length && sm[k + 1][0] <= f) k++;
      const a = sm[k], b = sm[Math.min(k + 1, sm.length - 1)], m = a && b && b[0] > a[0] ? clamp((f - a[0]) / (b[0] - a[0]), 0, 1) : 0;
      let u = base;
      for (let q = 0; q < BINS; q++) { at[q] = a ? a[1][q] + (b[1][q] - a[1][q]) * m : q ? 0 : 1; u -= at[q] * H; edge[q][i] = u; }
    }
    const dyes = []; for (let q = 0; q < BINS; q++) { dyes.push(folkCss(ctx, q / BINS)); if (q % 4 === 3) yield; }
    const c = pencil(cloth, W, HH); let under = low;
    for (let q = 0; q < BINS; q++) {
      const e = edge[q];
      let any = false; for (let i = 0; i <= cols; i++) if (under[i] - e[i] > .05) { any = true; break; }
      if (any) {
        c.fillStyle = sm.length ? dyes[q] : '#8c8672'; c.beginPath();
        for (let i = 0; i <= cols; i++) c.lineTo(i / cols * W, e[i]);
        for (let i = cols; i >= 0; i--) c.lineTo(i / cols * W, under[i] + .4);
        c.fill();
      }
      under = e;
    }
    // the weave: warp threads let the cloth show through
    c.globalCompositeOperation = 'source-atop'; c.strokeStyle = 'rgba(24,36,49,.34)'; c.lineWidth = 1; c.beginPath();
    for (let x = 2.5; x < W; x += 4) { c.moveTo(x, 0); c.lineTo(x, base); }
    c.stroke(); c.globalCompositeOperation = 'source-over';
    c.strokeStyle = 'rgba(239,231,214,.85)'; c.lineWidth = 1.2; c.beginPath();
    for (let i = 0; i <= cols; i++) c.lineTo(i / cols * W, under[i]);
    c.stroke();
    // machines as a gold thread
    const mac = sum.machines || []; let mt = 1; for (const m of mac) if (m > mt) mt = m;
    if (mac.length > 1) { c.strokeStyle = '#e3b45c'; c.lineWidth = 1.5; c.beginPath(); for (let i = 0; i <= cols; i++) c.lineTo(i / cols * W, base - Math.sqrt((mac[Math.min(mac.length - 1, Math.round(i / cols * (n - 1)))] || 0) / mt) * (base - 8)); c.stroke(); }
    // events: one stitch for the weightiest in every 4 px
    const slot = new Map();
    for (const e of data.events) { const s = Math.round(X(Math.min(n - 1, clock.frameOfStep(e.step))) / 4), o = slot.get(s); if (!o || o.score < e.score) slot.set(s, e); }
    c.lineCap = 'round'; c.lineWidth = 1.8;
    for (const [s, e] of slot) { const l = 1 + 8 * clamp(e.score, 0, 1); c.strokeStyle = w.kind(e) === 'god_act' ? '#e3b45c' : w.dark(e) ? '#d8694a' : '#efe7d6'; c.globalAlpha = .35 + .65 * clamp(e.score, 0, 1); c.beginPath(); c.moveTo(s * 4, base + 2.5); c.lineTo(s * 4, base + 1.5 + l); c.stroke(); }
    c.globalAlpha = 1;
    const br = data.manifest.branch;
    if (br?.step !== undefined) { const x = X(clock.frameOfStep(br.step)); c.strokeStyle = '#efe7d6'; c.lineWidth = 1.5; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(x, 0); c.lineTo(x, HH); c.stroke(); c.setLineDash([]); c.beginPath(); c.moveTo(x, 1); c.lineTo(x + 9, 5); c.lineTo(x, 9); c.fillStyle = '#efe7d6'; c.fill(); }
  }

  // ---- the tape ----
  let tapeT = -1, byFrame = new Map();
  const sortEvents = () => { byFrame = new Map(); for (const e of data.events) { const f = Math.floor(clock.frameOfStep(e.step)), o = byFrame.get(f); if (!o || o.score < e.score) byFrame.set(f, e); } };
  function drawTape(t) {
    tapeT = t;
    const c = pencil(tapeC, W, TAPE), n = clock.n, f0 = Math.max(0, Math.floor(t - W / 2 / PX)), f1 = Math.min(n - 1, Math.ceil(t + W / 2 / PX));
    const long = data.manifest.causes?.year_scale || 1, plain = !w.season(0).text;
    c.font = '500 13px "Alegreya Sans", sans-serif'; c.textBaseline = 'alphabetic';
    // three rows, so that nothing lies on anything: years, stitches, seasons
    for (let f = f0; f <= f1; f++) {
      const x = W / 2 + (f - t) * PX, step = clock.step0 + f * clock.stepsPerFrame, k = Math.floor((((step + clock.stepsPerFrame / 2) / (52 * long)) % 1 + 1) % 1 * 4);
      c.globalAlpha = plain ? .16 : .5; c.fillStyle = plain ? '#b3bfc6' : TINT[k]; c.fillRect(x, TAPE - 7, PX - .6, 7);
      const e = byFrame.get(f);
      if (e) { c.globalAlpha = .5 + .5 * e.score; c.strokeStyle = w.dark(e) ? '#d8694a' : '#efe7d6'; c.lineWidth = 2; c.lineCap = 'round'; c.beginPath(); c.moveTo(x + PX / 2, 19.5); c.lineTo(x + PX / 2, 18.5 - 3.5 * clamp(e.score, 0, 1)); c.stroke(); }
      const yr = step / 52;
      if (Math.abs(yr - Math.round(yr)) < clock.stepsPerFrame / 104 && Math.round(yr) % (W < 500 ? 2 : 1) === 0) { const s = String(Math.round(yr) + 1), a = x + 1, side = Math.min(a, W - a - c.measureText(s).width); if (side > 0) { c.globalAlpha = .8 * Math.min(1, side / 10); c.fillStyle = '#b3bfc6'; c.fillText(s, a, 11); } }          // it fades before the edge would cut it
    }
    c.globalAlpha = 1;
  }

  // ---- dragging. Moving up from the band while dragging makes it finer. ----
  const frameAt = (e, r = weave.getBoundingClientRect()) => clamp((e.clientX - r.left) / r.width, 0, 1) * (clock.n - 1);
  let drag = null, wasPlaying = false;
  const showPreview = f => {
    f = clamp(f, 0, clock.n - 1);
    const fr = data.nearest(f), i = Math.round(f), sum = data.manifest.summary || {}, step = clock.step0 + f * clock.stepsPerFrame;
    preview.hidden = false; ghost.hidden = false;
    const x = f / Math.max(1, clock.n - 1) * W, bw = weave.parentNode.getBoundingClientRect();
    ghost.style.transform = `translateX(${x}px)`;
    const wide = preview.offsetWidth, near = ctx.rig.height_km < 1100, key = near && fr ? `${fr.i} ${ctx.rig.focus.toArray().map(v => v.toFixed(2))}` : '';           // from far off the planet itself is the picture
    preview.style.transform = `translateX(${clamp(x - wide / 2, 8 - bw.left, innerWidth - bw.left - 8 - wide)}px)`;
    if (ball.el.hidden === near) ball.el.hidden = !near; if (key !== preview.key) { preview.key = key; if (key) ball.paint(fr); }
    pday.textContent = w.short(step);
    pline.textContent = `${count(sum.pop?.[i] || 0)} people, ${count(sum.machines?.[i] || 0)} machines`;
    let best = null; const reach = Math.max(1, clock.n / W * 5);
    for (let q = Math.floor(f - reach); q <= f + reach; q++) { const e = byFrame.get(q); if (e && (!best || e.score > best.score)) best = e; }
    pbig.textContent = best ? best.title : '';
  };
  const hidePreview = () => { preview.hidden = true; ghost.hidden = true; };
  weave.addEventListener('pointerdown', e => {
    if (e.button) return;
    weave.setPointerCapture(e.pointerId); wasPlaying = clock.playing; clock.pause();
    drag = { x: e.clientX, y: e.clientY, t: frameAt(e) }; clock.seek(drag.t); showPreview(drag.t);
  });
  weave.addEventListener('pointermove', e => {
    if (!drag) { if (e.pointerType === 'mouse') showPreview(frameAt(e)); return; }
    const up = Math.max(0, drag.y - e.clientY), fine = up > 150 ? .04 : up > 60 ? .2 : 1;
    drag.t = fine === 1 && !drag.fine ? frameAt(e) : clamp(drag.t + (e.clientX - drag.x) / W * (clock.n - 1) * fine, 0, clock.n - 1);
    drag.fine = fine < 1 || drag.fine; drag.x = e.clientX;
    clock.seek(drag.t); showPreview(drag.t);
  });
  const drop = () => { if (!drag) return; drag = null; hidePreview(); if (wasPlaying) clock.play(); };
  weave.addEventListener('pointerup', drop); weave.addEventListener('pointercancel', drop);
  weave.addEventListener('pointerleave', () => { if (!drag) hidePreview(); });
  weave.addEventListener('keydown', e => {
    const k = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 40, PageDown: -40 }[e.key];
    if (k) clock.seek(clock.t + k * (e.shiftKey ? 4 : 1)); else if (e.key === 'Home') clock.seek(0); else if (e.key === 'End') clock.seek(clock.n - 1); else return;
    e.preventDefault(); e.stopPropagation();
  });
  let pull = null, glide = 0;
  tape.addEventListener('pointerdown', e => { tape.setPointerCapture(e.pointerId); wasPlaying = clock.playing; clock.pause(); pull = { x: e.clientX, at: performance.now(), v: 0 }; glide = 0; });
  tape.addEventListener('pointermove', e => { if (!pull) return; const dx = e.clientX - pull.x, now = performance.now(); pull.v = pull.v * .6 + dx / Math.max(1, now - pull.at) * .4; pull.x = e.clientX; pull.at = now; clock.seek(clock.t - dx / PX); });
  const let_ = () => { if (!pull) return; if (!calm() && performance.now() - pull.at < 80) glide = -pull.v * 1000 / PX; pull = null; if (wasPlaying) clock.play(); };
  tape.addEventListener('pointerup', let_); tape.addEventListener('pointercancel', let_);

  // ---- captions while it plays ----
  let shown = null, shownAt = 0, waiting = null, lastT = 0, order = [], oi = 0;
  const say = e => {
    shown = e; shownAt = performance.now();
    moment.replaceChildren(icon(w.theme(e)), h('span', e.title));
    moment.classList.toggle('dark', w.dark(e)); moment.classList.remove('gone'); moment.tabIndex = 0;
    moment.style.animation = 'none'; void moment.offsetWidth; moment.style.animation = '';
    bus.emit('moment', e);
  };
  const captions = (now, t) => {
    if (t < lastT || t - lastT > 6) { oi = lower(t); waiting = null; }
    lastT = t;
    const need = clock.rate > 2 ? .5 : clock.rate > .8 ? .3 : .12;
    while (oi < order.length && clock.frameOfStep(order[oi].step) <= t) { const e = order[oi++]; if (clock.playing && e.score >= need && (!waiting || e.score >= waiting.score)) waiting = e; }
    if (waiting && now - shownAt > 2300) { say(waiting); waiting = null; }
    const hide = !shown || now - shownAt > 6500 || drag || (D.mode === 'sheet' && D.shown.length);
    if (hide !== moment.classList.contains('gone')) { moment.classList.toggle('gone', hide); moment.tabIndex = hide ? -1 : 0; }
  };
  const lower = t => { let a = 0, b = order.length; while (a < b) { const m = a + b >> 1; clock.frameOfStep(order[m].step) <= t ? a = m + 1 : b = m; } return a; };

  /** From low down, the settlement in the picture and how many live there. The label of whoever is followed says it already. */
  const here = () => { const km = ctx.rig.height_km, q = km < 24 && !ctx.follow?.now ? townHere(ctx, 3 + km * .4) : null; return q && [w.site(q.uid), q.pop]; };

  /** Next or previous event that mattered. */
  const jump = d => {
    const now = clock.step, L = data.events.filter(e => e.score >= .5), e = d > 0 ? L.find(e => e.step > now + 20) : L.findLast(e => e.step < now - 45);
    if (e) w.goEvent(e, { open: false }), say(e);
  };
  const keys = e => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.target?.closest?.('input, textarea, select')) return;
    if (e.code === 'KeyJ') jump(-1); else if (e.code === 'KeyL') jump(1);
  };
  addEventListener('keydown', keys);

  // ---- wiring ----
  const measure = () => {
    const nw = Math.floor(weave.clientWidth);
    if (nw > 0 && (nw !== W || weave.clientHeight !== HH)) { W = nw; HH = weave.clientHeight; bandDirty = true; tapeT = -1; }
    D.setDock(dock.offsetHeight);
  };
  const redo = () => { order = data.events.slice().sort((a, b) => a.step - b.step); oi = lower(clock.t); sortEvents(); bandDirty = true; tapeT = -1; };
  const offs = [bus.on('clock', state), bus.on('desk', sync), bus.on('grow', () => { bandDirty = true; }), bus.on('loaded', () => { if (performance.now() - bandAt > 400) bandDirty = true; else late = true; }),
    bus.on('data', ({ name }) => { if (name === 'events') redo(); if (name === 'peoples') bandDirty = true; }), bus.on('live', chip), bus.on('quality', () => { bandDirty = true; }),
    bus.on('server', m => { if (m.status) { running = !m.status.paused; busy = m.status.busy; chip(); } })];
  let late = false, tick = 0, a = '', b = '', c0 = '', headX = -1;
  const ro = new ResizeObserver(measure); ro.observe(dock); ro.observe(weave);
  document.fonts?.load('500 13px "Alegreya Sans"', '0').catch(() => 0).then(() => { tapeT = -1; measure(); });          // asked for by name: `ready` may say so before anybody has asked, and the years stayed in another letter
  state(); sync(); redo(); measure(); chip();
  for (const extra of ['view', 'help', 'marks', 'follow', 'debug']) import(`./${extra}.js`).then(m => { const p = m.create(ctx); if (p?.update) extras.push(p); sync(); }).catch(e => console.error(`ui/${extra}.js`, e));
  const extras = [];

  return {
    update(v, dt) {
      w.arrive(); const now = performance.now(), t = clock.t;
      if (glide) { clock.seek(t + glide * dt); glide *= Math.exp(-dt * 4.5); if (Math.abs(glide) < .3) glide = 0; }
      const x = clock.n > 1 ? t / (clock.n - 1) * W : 0;
      if (Math.abs(x - headX) > .05) { headX = x; head.style.transform = `translateX(${x.toFixed(2)}px)`; }
      if (Math.abs(t - tapeT) > .02) drawTape(t);
      if (now - tick > 120) {
        tick = now;
        captions(now, t); ball.warm();
        if ((bandDirty || (late && now - bandAt > 900)) && !drag) { late = bandDirty = false; bandAt = now; ctx.chore('band', drawBand); }
        const step = clock.step, i = Math.round(t), pop = data.manifest.summary?.pop?.[i], sn = w.season(step), q = sn.text && (tight ? `northern ${sn.name}` : sn.text);
        const A = `Year ${count(w.year(step))}`, B = q ? q[0].toUpperCase() + q.slice(1) : '', near = here(), C = near ? `${count(near[1])} at ${near[0]}${tight ? '' : `, ${count(pop || 0)} in all`}` : pop === undefined ? '' : `${count(pop)} people`;
        if (A !== a) y.textContent = a = A;
        if (B !== b) s1.textContent = b = B;
        if (C !== c0) s2.textContent = c0 = C;
        if (document.activeElement === weave || tick % 5 === 0) { weave.setAttribute('aria-valuemax', clock.n - 1); weave.setAttribute('aria-valuenow', i); weave.setAttribute('aria-valuetext', `${A}, ${C}`); }
      }
      for (const p of extras) try { p.update(v, dt); } catch (e) { extras.splice(extras.indexOf(p), 1); console.error('a small panel stopped', e); }
    },
    resize: measure,
    dispose() { offs.forEach(f => f()); ro.disconnect(); rightIs.disconnect(); removeEventListener('keydown', keys); dock.remove(); when.remove(); right.remove(); extras.forEach(p => p.dispose?.()); D.dispose(); }
  };
}
