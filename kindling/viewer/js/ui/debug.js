// Before editing: this file belongs to the phone agent, see the end of docs/CONTRACTS.md.
// The inner workings, for whoever is finding out why something is slow or wrong. Opened from View or by #debug.
//
//   create(ctx)   the desk panel 'debug' -> {update, dispose}
//   open(ctx)     shows it; with the desk itself broken, the bare report box of index.html is shown instead
//   report(ctx)   all of it as text, which is what "Copy report" puts on the clipboard
//
// Errors, warnings and shader logs are collected by index.html from its first line on (window.__klog); this only shows them.
// Frame times come from app.pace, which app.js fills.
import { h, desk, fill, pencil, count } from './kit.js';

const log = window.__klog || { rows: [], copy: (t, b) => navigator.clipboard.writeText(t).then(() => { b.textContent = 'Copied'; return true; }, () => false) };
const MB = n => `${(n / 1048576).toFixed(n < 1e7 ? 1 : 0)} MB`, KB = n => n > 999e3 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.round(n / 1e3)} KB`, ms = x => `${x.toFixed(1)} ms`;

const CSS = `
.dbg .top { position: sticky; top: 0; z-index: 1; background: var(--paper); padding: 8px 0; }
.dbg dl { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); gap: 4px 12px; margin: 8px 0 0; font-variant-numeric: tabular-nums; }
.dbg dt { color: var(--ink-2); } .dbg dd { margin: 0; text-align: right; } .dbg dt, .dbg dd { min-width: 0; overflow-wrap: anywhere; }
.dbg .graph { display: block; }
.dbg .pick { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; } .dbg .pick > * { flex: 1 1 64px; min-width: 0; min-height: 44px; }
.dbg .pick [aria-pressed="true"] { background: var(--ink); color: var(--paper); }
.dbg .pick.wide > * { flex-basis: 40%; }
.dbg .field { font-size: 16px; }
.dbg .one { display: block; width: 100%; text-align: left; background: var(--paper-2); color: var(--ink); border: 0; border-left: 4px solid var(--line); border-radius: var(--r); padding: 10px; margin-top: 6px; min-height: 44px; max-height: 9.5em; overflow: hidden;
  font: 13px/1.4 ui-monospace, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
.dbg .one.error { border-color: var(--madder); } .dbg .one.open { max-height: none; }
.dbg textarea { width: 100%; height: 180px; font: 13px/1.4 ui-monospace, monospace; background: var(--paper-2); color: var(--ink); border: 1px solid var(--line); border-radius: var(--r); margin-top: 8px; }`;

// ---- facts ------------------------------------------------------------------------------------------------------------

function chip(renderer) {
  const gl = renderer.getContext(), x = gl.getExtension('WEBGL_debug_renderer_info'), p = k => gl.getParameter(gl[k]);
  const bits = t => gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl[t])?.precision ?? '?';
  return [['Graphics by', gl.getParameter(x ? x.UNMASKED_RENDERER_WEBGL : gl.RENDERER)], ['Maker', gl.getParameter(x ? x.UNMASKED_VENDOR_WEBGL : gl.VENDOR)], ['WebGL', p('VERSION')],
    ['Largest texture', `${p('MAX_TEXTURE_SIZE')}, ${p('MAX_ARRAY_TEXTURE_LAYERS')} layers`], ['Largest target', p('MAX_RENDERBUFFER_SIZE')],
    ['Textures at once', `${p('MAX_TEXTURE_IMAGE_UNITS')} fragment, ${p('MAX_VERTEX_TEXTURE_IMAGE_UNITS')} vertex`],
    ['Uniforms', `${p('MAX_VERTEX_UNIFORM_VECTORS')} vertex, ${p('MAX_FRAGMENT_UNIFORM_VECTORS')} fragment, ${p('MAX_VARYING_VECTORS')} varying`],
    ['Precision', `highp ${bits('HIGH_FLOAT')} bits, mediump ${bits('MEDIUM_FLOAT')}`], ['Smoothing', `${p('SAMPLES')} samples`],
    ...['EXT_color_buffer_float', 'EXT_color_buffer_half_float', 'OES_texture_float_linear', 'EXT_texture_filter_anisotropic'].map(n => [n, gl.getExtension(n) ? 'yes' : 'no'])];
}
const BYTES = { 1009: 1, 1011: 2, 1012: 2, 1013: 4, 1014: 4, 1015: 4, 1016: 2 }, CHANNELS = { 1028: 1, 1029: 1, 1030: 2, 1031: 2 };      // three.js constants
/** Roughly what the textures and shapes reachable from the scene take on the graphics chip. */
function weigh(scene) {
  const seen = new Set();
  let tex = 0, geo = 0;
  const texture = t => {
    if (!t?.isTexture || seen.has(t)) return;
    seen.add(t);
    const i = t.image || {}, n = (i.width || 0) * (i.height || 0) * (i.depth || 1) * (BYTES[t.type] || 1) * (CHANNELS[t.format] || 4);
    tex += t.generateMipmaps ? n * 4 / 3 : n;
  };
  scene.traverse(o => {
    const g = o.geometry;
    if (g && !seen.has(g)) { seen.add(g); for (const a of [...Object.values(g.attributes), g.index]) { const b = a?.data || a; if (b?.array && !seen.has(b)) { seen.add(b); geo += b.array.byteLength; } } }
    for (const m of [o.material].flat()) if (m) { for (const u of Object.values(m.uniforms || {})) [u.value].flat().forEach(texture); texture(m.map); }
  });
  return { tex, geo };
}
function spread(ring, n) {
  const s = [...ring.subarray(0, n)].sort((a, b) => a - b), at = q => s[Math.min(s.length - 1, Math.floor(s.length * q))] ?? 0;
  return { mid: at(.5), slow: at(.95), max: s.at(-1) ?? 0 };
}

function facts(ctx) {
  const { app, data, clock, rig, renderer, opts, view } = ctx, P = app.pace, n = Math.min(app.frames, P.gap.length), a = spread(P.gap, n), b = spread(P.work, n);
  const i = renderer.info, w = weigh(ctx.scene), s = data.stats, S = data.simState, f = view.focus, d = 180 / Math.PI, m = data.manifest, q = app.simStats;
  return {
    speed: [['Pictures a second', a.mid ? (1000 / a.mid).toFixed(0) : 'none yet'], ['Between pictures', `${ms(a.mid)}, slow ${ms(a.slow)}, worst ${ms(a.max)}`], ['Our own work', `${ms(b.mid)}, slow ${ms(b.slow)}, worst ${ms(b.max)}`],
      ['Draw calls', i.render.calls], ['Triangles', count(i.render.triangles)]],
    quality: [['Now', `${opts.tier.name}, ${opts.adaptive ? 'automatic' : 'by hand'}`], ['Picture', `${Math.round(view.w * view.dpr)} x ${Math.round(view.h * view.dpr)} for ${view.w} x ${view.h}, scale ${view.dpr.toFixed(2)} of ${devicePixelRatio.toFixed(2)}`]],
    memory: [['Textures', `${i.memory.textures}, about ${MB(w.tex)} seen in the scene`], ['Shapes', `${i.memory.geometries}, about ${MB(w.geo)}`], ['Shader programs', i.programs?.length ?? 0],
      ['Memory of the page', performance.memory ? `${MB(performance.memory.usedJSHeapSize)} of ${MB(performance.memory.jsHeapSizeLimit)}` : 'not told by this browser'], ['Memory of the device', navigator.deviceMemory ? `${navigator.deviceMemory} GB or more` : 'not told']],
    loading: [['Pieces in memory', `${data.chunks.size} of ${Math.ceil(data.frames / data.perChunk)}, ${MB(s.bytes + data.keyBytes)} of ${MB(data.budget)}`], ['Key moments', data.keys.size], ['Loads', `${s.loaded} done, ${s.failed} failed, ${s.evicted} let go`],
      ['Under way', [...data.jobs.keys()].join(', ') || 'nothing'], ['Received', KB(data.net.got)], ['Decoders', data.workers.length ? `${data.workers.length} in workers, ${data.calls.size} busy` : 'on the main thread'],
      ...data.times.slice(-6).reverse().map(t => [t.path, `${ms(t.ms)}${t.bytes ? ', ' + KB(t.bytes) : ''}`])],
    sim: S ? [['State', S.error || S.busy || (S.paused ? 'paused' : 'running')], ['One simulated week', S.ms ? ms(S.ms) : 'not measured yet'], ['Seasons a second', `${S.pace}, asked for ${S.speed ?? 'all it can'}`], ['Newest', `season ${S.frame}, week ${S.step}`],
      ...(q ? [['Its memory', `${q.wasm_MB.toFixed(0)} MB program, ${q.history_MB.toFixed(1)} MB history, ${q.checkpoints_MB.toFixed(1)} MB checkpoints`]] : [])] : [],
    place: [['Planet', `${m.title}, seed ${m.seed}, ${m.n_face} cells a side`], ['Source', data.sim ? 'simulated in this browser' : data.live ? 'live server' : 'recording'],
      ['Time', `season ${clock.t.toFixed(2)} of ${clock.n - 1}, week ${Math.round(clock.step)}, ${clock.playing ? `playing at ${clock.speed}` : 'paused'}${clock.waiting ? ', waiting for data' : ''}`],
      ['Place', `lat ${(Math.asin(f.z) * d).toFixed(4)}, lon ${(Math.atan2(f.y, f.x) * d).toFixed(4)}, cell ${ctx.grid.locate(f.x, f.y, f.z)}`],
      ['Camera', `${rig.height_km.toPrecision(4)} km up, zoom ${view.zoom.toFixed(3)}, turned ${(rig.heading * d).toFixed(0)}, tilted ${(rig.tilt() * d).toFixed(0)}, sun hour ${view.hour.toFixed(1)}`], ['Globe', ctx.globe?.stats ? JSON.stringify(ctx.globe.stats) : 'no figures']],
    device: [['Browser', navigator.userAgent], ['Screen', `${innerWidth} x ${innerHeight}, ${devicePixelRatio} pixels a point`], ['Processor threads', navigator.hardwareConcurrency || 'not told'],
      ['Frame', window.top === window ? 'a page of its own' : `inside another page, origin ${self.origin}`], ['Build', window.KINDLING?.build || 'development']]
  };
}

export function report(ctx) {
  const x = facts(ctx), list = rows => rows.map(([k, v]) => `  ${k}: ${v}`).join('\n'), { app } = ctx, P = app.pace, N = P.gap.length, tail = [];
  for (let i = Math.min(60, app.frames); i > 0; i--) tail.push(P.gap[(P.at - i + N) % N].toFixed(0));
  return [`Kindling report, ${new Date().toISOString()}`, 'Where', list(x.place), 'Speed', list(x.speed), `  last gaps in ms: ${tail.join(' ')}`, 'Quality', list(x.quality),
    'Layers', '  ' + app.layers.map(l => l.name + (l.off ? ' (off)' : l.fails ? ` (failing, ${l.fails})` : '')).join(', '), 'Memory', list(x.memory), 'Loading', list(x.loading), ...(x.sim.length ? ['Simulation', list(x.sim)] : []),
    'Graphics', list(chip(ctx.renderer)), 'Device', list(x.device), `Errors and warnings (${log.rows.length})`,
    log.rows.map(r => `  [${(r.t / 1000).toFixed(1)} s] ${r.level}${r.n > 1 ? ` (${r.n} times)` : ''}: ${r.text}`).join('\n') || '  none'].join('\n');
}

// ---- the panel -----------------------------------------------------------------------------------------------------------

export function create(ctx) {
  const { app, data, bus, opts } = ctx, D = desk(ctx);
  if (!document.getElementById('dbg-css')) document.head.append(Object.assign(h('style', CSS), { id: 'dbg-css' }));
  const dl = Object.fromEntries(['speed', 'quality', 'memory', 'loading', 'sim', 'place', 'chip', 'device'].map(k => [k, h('dl')]));
  const hand = h('div'), copy = h('button.btn', { type: 'button', style: 'width:100%;min-height:48px', onclick: async () => {
    hand.replaceChildren();
    if (await log.copy(report(ctx), copy, hand)) hand.replaceChildren(); else hand.scrollIntoView({ block: 'nearest' });
  } }, 'Copy report');
  const graph = h('canvas.graph', { role: 'img', 'aria-label': 'Time between pictures, the last 240' });
  const picks = h('div.pick', ['Auto', 'Low', 'Medium', 'High', 'Ultra'].map((t, i) => h('button.btn.line', { type: 'button', onclick: () => {
    if (i) app.setQuality(i - 1); else { opts.adaptive = true; app.since = 0; app.avg = undefined; app.failedAt = null; }
    draw(true);
  } }, t)));
  const errHead = h('h3'), errs = h('div'), more = h('button.btn.quiet', { type: 'button', onclick: () => { all = !all; draw(true); } });
  let all = false, stamp = '';
  function errors() {
    const R = log.rows, key = `${R.length}:${R.at(-1)?.t}:${R.at(-1)?.n}:${all}`;
    if (key === stamp) return;
    stamp = key;
    errHead.textContent = R.length ? `Errors and warnings: ${R.length}` : 'No errors or warnings';
    fill(errs, R.slice(all ? 0 : -4).reverse().map(r => h(`button.one.${r.level}`, { type: 'button', onclick: e => e.currentTarget.classList.toggle('open') }, `${(r.t / 1000).toFixed(1)} s${r.n > 1 ? `, ${r.n} times` : ''}  ${r.text}`)));
    more.hidden = R.length <= 4; more.textContent = all ? 'Show the last four' : 'Show all';
  }
  const layers = h('div'), known = new Set();
  function switches(force) {
    for (const l of app.layers) if (l.kind === 'layers') known.add(l.name);
    const on = n => app.layers.some(l => l.name === n && !l.off), key = [...known].map(n => n + on(n)).join();
    if (key === layers.key && !force) return;
    layers.key = key;
    fill(layers, [...known].map(n => h('button.switch', { type: 'button', role: 'switch', 'aria-checked': String(on(n)), onclick: async e => { e.currentTarget.disabled = true; await app.switchLayer(n, !on(n)); switches(true); } }, n, h('i'))));
  }
  // the simulation, for trying it without the planet panel in between
  const seed = h('input.field', { type: 'number', inputMode: 'numeric', min: 0, value: data.sim ? data.manifest.seed : 4, 'aria-label': 'Seed of the planet' });
  const said = h('p.dim.small', data.sim ? '' : 'What you see is a recording. This grows a planet in the browser, right here.');
  const b = (t, fn) => h('button.btn.line', { type: 'button', onclick: fn }, t);
  const run = b('Run', () => data.send({ pause: !data.simState.paused })), hit = b('Meteor here', () => {
    const f = ctx.view.focus; data.send({ god: { type: 'meteor', cell: ctx.grid.locate(f.x, f.y, f.z), amount: 800 }, at_step: ctx.clock.follow ? null : Math.round(ctx.clock.step) });
  }), home = b('Back to the recording', () => bus.emit('open', { url: null }));
  const simRow = h('div.pick.wide', seed, b('New planet', () => data.send({ new: { seed: Math.max(0, Math.floor(+seed.value || 0)), causes: {} } })), run, hit, home);

  const body = h('div.scroll', { tabIndex: -1 }, h('div.pad.dbg', h('div.top', copy), hand, graph, h('p.dim.small', 'Time between pictures, newest at the right; red took over 34 ms. Bright bars in front: our own work. Lines at 16.7 and 33.3 ms.'), dl.speed,
    h('h3', 'Quality'), picks, dl.quality, errHead, errs, more, h('h3', 'Layers'), h('p.dim.small', 'Off takes a layer down and frees its memory. On builds it anew.'), layers,
    h('h3', 'Simulation in this browser'), simRow, said, dl.sim, h('h3', 'Loading'), dl.loading, h('h3', 'Memory'), dl.memory, h('h3', 'Where'), dl.place, h('h3', 'Graphics chip'), dl.chip, h('h3', 'Device'), dl.device));
  D.add({ id: 'debug', title: 'Inner workings', icon: 'machines', side: 'right', body, size: 'half', onopen: () => { switches(true); draw(true); } });

  const rows = (el, list) => {
    while (el.children.length > list.length * 2) el.lastChild.remove();
    list.forEach(([k, v], i) => {
      const x = el.children[i * 2] || el.appendChild(h('dt')), y = el.children[i * 2 + 1] || el.appendChild(h('dd'));
      if (x.textContent !== k) x.textContent = k;
      if (y.textContent !== String(v)) y.textContent = v;
    });
  };
  function bars() {
    const box = graph.parentNode, css = getComputedStyle(box), W = box.clientWidth - parseFloat(css.paddingLeft) - parseFloat(css.paddingRight), P = app.pace, N = P.gap.length, top = 50, y = v => 72 - Math.min(v, top) / top * 72;
    if (W < 50) return;
    const c = pencil(graph, W, 72);
    c.fillStyle = '#0003'; c.fillRect(0, 0, W, 72);
    for (let i = 0; i < N; i++) {
      const k = (P.at + i) % N, x = i / N * W, w = Math.max(1, W / N - .4);
      if (!P.gap[k]) continue;
      c.fillStyle = P.gap[k] > 34 ? '#a34a35' : '#7d8f9e'; c.fillRect(x, y(P.gap[k]), w, 72);
      c.fillStyle = '#efe7d6'; c.fillRect(x, y(P.work[k]), w, 72);
    }
    c.fillStyle = '#efe7d688'; for (const v of [16.7, 33.3]) c.fillRect(0, y(v), W, 1);
  }
  let at = 0, slow = 0;
  function draw(now) {
    if (!body.isConnected) return;
    bars();
    const t = performance.now();
    if (!now && t - slow < 700) return;
    slow = t;
    const x = facts(ctx);
    for (const k in x) rows(dl[k], x[k]);
    if (!dl.chip.children.length) rows(dl.chip, chip(ctx.renderer));
    [...picks.children].forEach((e, i) => e.setAttribute('aria-pressed', String(i ? !opts.adaptive && opts.quality === i - 1 : !!opts.adaptive)));
    run.hidden = hit.hidden = home.hidden = !data.sim;
    if (data.sim) { run.textContent = data.simState.paused ? 'Run' : 'Pause'; data.sim.ask('stats').then(s => { app.simStats = s; }, () => {}); }
    errors(); switches();
  }
  const off = bus.on('server', m => { if (m.error || m.notice) said.textContent = m.error || m.notice; else if (m.god) said.textContent = `Done: ${m.god.type}, week ${m.at_step}.`; });
  log.full = () => report(ctx);
  ctx.debug = { open: () => D.open('debug', { size: 'half' }) };
  return {
    update() { const t = performance.now(); if (t - at > 120 && D.isOpen('debug')) { at = t; draw(); } },
    dispose() { off(); log.full = null; ctx.debug = null; }
  };
}

/** For #debug: waits for the panel the timeline makes, and falls back to the plain box when it never comes. */
export async function open(ctx) {
  for (let i = 0; i < 150 && !ctx.debug; i++) await new Promise(r => setTimeout(r, 100));
  if (ctx.debug) ctx.debug.open();
  else { log.full = () => report(ctx); log.fatal?.('The panels did not start, so this is the plain report.', true); }
}
