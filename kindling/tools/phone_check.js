// Opens a folder made by tools/build_artifact.py the way a phone would inside claude.ai, and drives it with real touches.
//
//   node tools/phone_check.js <built folder> [--out dir] [--only same,opaque,broken,sim,loss] [--timeout S] [--slow KBPS]
//
//   same     iframe sandbox="allow-scripts allow-same-origin": loading, drag, pinch, tilt, tap, scrub, every panel, report
//   opaque   the same page without allow-same-origin: no storage, workers only by a detour
//   broken   a module that never arrives, and a host that sends no CORS header to an opaque frame: is the failure readable?
//   sim      a new planet simulated in the page, a god act, going back, then the recording again
//   loss     the graphics context is taken away
// Pictures and result.json go to --out. Exit code 1 when a check failed. Chromium draws in software here, so nothing this
// prints about time says anything about a phone. The policy below follows the rules claude.ai publishes for pages; it is an
// imitation, not the real thing.
const http = require('http'), fs = require('fs'), path = require('path');
const { chromium } = require('playwright');
const args = { _: [] };
for (let i = 2; i < process.argv.length; i++) { const a = process.argv[i]; if (a.startsWith('--')) args[a.slice(2)] = process.argv[++i]; else args._.push(a); }
const dir = path.resolve(args._[0] || '.'), out = path.resolve(args.out || 'phone_check'), LIMIT = (args.timeout || 90) * 1000;
if (!fs.existsSync(path.join(dir, 'index.html'))) { console.error('usage: node tools/phone_check.js <built folder> [--out dir]'); process.exit(2); }
fs.mkdirSync(out, { recursive: true });
const W = 410, H = 850;
const CDN = 'https://cdnjs.cloudflare.com https://cdn.jsdelivr.net https://unpkg.com';
const CSP = `default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob: ${CDN}; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com ${CDN}; `
  + `font-src 'self' data: https://fonts.gstatic.com ${CDN}; img-src 'self' data: blob:; media-src data: blob:; connect-src 'self'; worker-src 'self' blob:; base-uri 'none'; form-action 'none'; object-src 'none'`;
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css', '.json': 'application/json', '.bin': 'application/octet-stream', '.woff2': 'font/woff2', '.txt': 'text/plain' };
const wait = ms => new Promise(r => setTimeout(r, ms));

function serve(opt) {
  return new Promise(ok => {
    const s = http.createServer((q, r) => {
      const p = decodeURIComponent(new URL(q.url, 'http://x').pathname), file = path.join(dir, p === '/' ? 'index.html' : p);
      const head = { 'content-security-policy': CSP, 'cache-control': 'no-store', ...(opt.cors ? { 'access-control-allow-origin': '*' } : {}) };
      if (q.method !== 'GET' || !file.startsWith(dir) || !fs.existsSync(file) || opt.lose?.test(p)) { opt.missing.push(`${q.method} ${p}`); r.writeHead(404, head); return r.end('not here'); }
      const body = fs.readFileSync(file);
      r.writeHead(200, { ...head, 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' });       // no content-length, as claude.ai warns
      if (!args.slow) return r.end(body);
      let o = 0; const step = args.slow * 1024 / 20;
      const t = setInterval(() => { r.write(body.subarray(o, o += step)); if (o >= body.length) { clearInterval(t); r.end(); } }, 50);
    }).listen(0, '127.0.0.1', () => ok(s));
  });
}
const outer = (sandbox, port) => new Promise(ok => {
  const s = http.createServer((q, r) => { r.writeHead(200, { 'content-type': 'text/html' }); r.end(`<!DOCTYPE html><meta name="viewport" content="width=device-width"><style>html,body{margin:0;height:100%;overflow:auto;background:#fff}iframe{border:0;display:block;width:100%;height:100dvh}</style><iframe sandbox="${sandbox}" src="http://127.0.0.1:${port}/index.html"></iframe>`); })
    .listen(0, '127.0.0.1', () => ok(s));
});

const results = {};
let browser;
async function run(name, opt, work) {
  const R = results[name] = { ok: [], failed: [], notes: [], console: [] };
  const check = (what, good, more = '') => { (good ? R.ok : R.failed).push(what + (more !== '' ? `: ${more}` : '')); console.log(`${name.padEnd(7)}${good ? 'ok    ' : 'FAILED'} ${what}${more !== '' ? `: ${more}` : ''}`); return good; };
  const o = { cors: false, missing: [], ...opt }, inner = await serve(o), top = await outer(o.sandbox || 'allow-scripts allow-same-origin', inner.address().port);
  const context = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2.625, isMobile: true, hasTouch: true,
    userAgent: 'Mozilla/5.0 (Linux; Android 16; Pixel 10) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36' });
  const page = await context.newPage(), cdp = await context.newCDPSession(page);
  page.on('console', m => { if (['error', 'warning'].includes(m.type()) && !/GPU stall|GL Driver Message|Clipboard API has been blocked/.test(m.text())) R.console.push(`[${m.type()}] ${m.text().slice(0, 700)}`); });
  page.on('pageerror', e => R.console.push('[page error] ' + (e.stack || e.message).slice(0, 700)));
  page.on('requestfailed', q => { const why = q.failure()?.errorText; if (!/ERR_ABORTED/.test(why)) R.console.push(`[blocked] ${q.url()} ${why}`); });
  const T = {
    R, check, page, o,
    shot: n => page.screenshot({ path: path.join(out, `${name}-${n}.png`), timeout: 60000 }).catch(e => R.notes.push(`no picture ${n}: ${e.message.split('\n')[0]}`)),
    async until(f, arg, ms = LIMIT) { const t = Date.now(); for (;;) { const v = await T.f.evaluate(f, arg).catch(() => null); if (v) return v; if (Date.now() - t > ms) return null; await wait(120); } },
    touch: (type, pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map(([x, y], id) => ({ x, y, id, radiusX: 8, radiusY: 8, force: 1 })) }),
    /** Fingers from one set of places to another in n steps. */
    async slide(from, to, n = 10, pace = 40) {
      await T.touch('touchStart', from);
      for (let i = 1; i <= n; i++) { await T.touch('touchMove', from.map((p, k) => [p[0] + (to[k][0] - p[0]) * i / n, p[1] + (to[k][1] - p[1]) * i / n])); await wait(pace); }
      await T.touch('touchEnd', []);
    },
    async tap(x, y) { await T.touch('touchStart', [[x, y]]); await wait(50); await T.touch('touchEnd', []); await wait(150); },
    async tapOn(sel, text) {
      const b = await T.f.evaluate(([sel, text]) => { const e = [...document.querySelectorAll(sel)].find(e => e.getClientRects().length && (!text || new RegExp(text, 'i').test(e.textContent + ' ' + (e.getAttribute('aria-label') || '')))); if (!e) return null; e.scrollIntoView({ block: 'nearest' }); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }, [sel, text]);
      if (!b) return false;
      await wait(100); await T.tap(...b); return true;
    },
    pose: () => T.f.evaluate(() => { const { rig, clock } = window.__kindling.ctx; return { f: rig.focus.toArray(), h: rig.height_km, tilt: rig.tilt() * 180 / Math.PI, t: clock.t, heading: rig.heading }; }),
    settle: () => T.until(() => { const r = window.__kindling.ctx.rig; return !r.flight && r.spin.length() < 1e-4 && Math.abs(r.goal / r.dist - 1) < 1e-3; }, null, 15000)
  };
  try {
    await page.goto(`http://127.0.0.1:${top.address().port}/`, { waitUntil: 'commit' });
    for (let i = 0; i < 100 && !(T.f = page.frames().find(f => f !== page.mainFrame() && /index\.html/.test(f.url()))); i++) await wait(50);
    if (!T.f) throw new Error('the frame never appeared');
    await work(T);
  } catch (e) { check('ran to the end', false, e.message.split('\n')[0]); await T.shot('stopped'); }
  const wrong = R.console.filter(s => !/^\[warning\]/.test(s));
  if (!o.expectErrors) { check('no console errors', !wrong.length, wrong.slice(0, 5).join(' | ')); check('nothing asked for in vain', !o.missing.length, o.missing.slice(0, 8).join(', ')); }
  await context.close(); inner.close(); inner.closeAllConnections(); top.close(); top.closeAllConnections();
}

/** Sizes and spills of what is on screen now. */
const survey = () => {
  const vis = e => { const s = getComputedStyle(e), r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > .05; };
  const name = e => `${e.tagName.toLowerCase()}${e.className && typeof e.className === 'string' ? '.' + e.className.trim().split(/\s+/).join('.') : ''} "${(e.getAttribute('aria-label') || e.textContent || '').trim().slice(0, 24)}"`;
  const small = [], spill = [], tiny = [];
  for (const e of document.querySelectorAll('button, a[href], input, select, textarea, [role="button"], [role="slider"], [role="tab"]')) {
    if (!vis(e)) continue;
    const box = e.closest('label') || e, r = box.getBoundingClientRect();
    if (r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) continue;
    if (Math.min(r.width, r.height) < 43.5 && !(e.type === 'range')) small.push(`${name(e)} ${Math.round(r.width)}x${Math.round(r.height)}`);
  }
  const scrolls = e => { for (let p = e.parentElement; p; p = p.parentElement) { const o = getComputedStyle(p); if (/auto|scroll|hidden|clip/.test(o.overflowX)) return p !== document.body && p !== document.documentElement; } return false; };
  for (const e of document.querySelectorAll('#ui *, .dbg-sheet *')) {
    if (!vis(e)) continue;
    const r = e.getBoundingClientRect();
    if ((r.right > innerWidth + 1 || r.left < -1) && !scrolls(e)) spill.push(name(e));
    if ([...e.childNodes].some(n => n.nodeType === 3 && n.data.trim()) && parseFloat(getComputedStyle(e).fontSize) < 12.9) tiny.push(`${name(e)} ${getComputedStyle(e).fontSize}`);
  }
  let free = 0, n = 0;
  for (let y = 20; y < innerHeight; y += 30) for (let x = 15; x < innerWidth; x += 30) { n++; if (document.elementFromPoint(x, y)?.id === 'view') free++; }
  return { small: [...new Set(small)], spill: [...new Set(spill)].slice(0, 6), tiny: [...new Set(tiny)].slice(0, 6), free: free / n, wide: document.documentElement.scrollWidth - innerWidth };
};
async function look(T, where, freeAtLeast) {
  const s = await T.f.evaluate(survey);
  T.check(`${where}: controls are 44 px or more`, !s.small.length, s.small.slice(0, 8).join(', '));
  T.check(`${where}: nothing spills sideways`, !s.spill.length && s.wide <= 0, s.spill.join(', '));
  T.check(`${where}: no text under 13 px`, !s.tiny.length, s.tiny.join(', '));
  T.check(`${where}: planet still in reach`, s.free >= freeAtLeast, `${Math.round(s.free * 100)} % of the screen is planet`);
}
async function begin(T) {
  const t = Date.now(), said = new Set();
  let up = false;
  while (Date.now() - t < LIMIT && !up) {
    const s = await T.f.evaluate(() => ({ p: document.querySelector('#cover p')?.textContent, up: window.__klog?.started, bad: document.querySelector('#trouble b')?.textContent })).catch(() => ({}));
    if (s.p) said.add(s.p); if (s.bad) { T.check('starts', false, `${s.bad} ${await T.f.evaluate(() => window.__klog.short())}`); await T.shot('broken'); throw new Error('did not start'); }
    up = s.up; await wait(60);
  }
  T.check('a picture comes', up); T.R.notes.push(`cover said: ${[...said].join(' / ')}`);
  const net = await T.f.evaluate(() => { const d = window.__kindling.ctx?.data || window.__kindling.app?.data; return [d.net.got, d.manifest.chunks.reduce((a, c) => a + (d.sizes[c] || 0), 0)]; });
  T.check('first picture before the whole recording', net[0] < net[1] * .5 || net[1] < 3e6, `${(net[0] / 1e6).toFixed(2)} of ${(net[1] / 1e6).toFixed(1)} MB of frames had arrived`);
  if (!T.check('everything is ready', await T.until(() => window.__kindling.ready()))) T.R.notes.push('waiting for: ' + await T.f.evaluate(() => { const a = window.__kindling.app; return JSON.stringify({ loaded: a.loaded, exact: a.view?.exact, tex: a.tex?.settled, frames: a.frames, wait: a.layers.filter(l => l.ready && !l.ready()).map(l => l.name) }); }));
  T.R.notes.push(await T.f.evaluate(() => { const a = window.__kindling.app; return `tier ${a.opts.tier.name}, layers ${a.layers.map(l => l.name + (l.off ? ' (off)' : '')).join(' ')}, origin ${self.origin}`; }));
}
/** The first visit shows a welcome, and after it a tour. Look at it, then send it away the way a thumb would. */
async function greet(T) {
  if (await T.until(() => document.querySelector('.welcome'), null, 5000)) {
    await wait(400); await T.shot('welcome'); await look(T, 'welcome', 0);
    await T.slide([[180, 480], [230, 480]], [[80, 480], [330, 480]], 8);
    T.check('pinching on a panel does not magnify the page', await T.page.evaluate(() => visualViewport.scale) === 1);
    await T.tapOn('.welcome button', 'beginning');
    T.check('the welcome goes away', await T.until(() => !document.querySelector('.welcome'), null, 4000));
    if (await T.until(() => document.querySelector('.tip'), null, 4000)) { await wait(400); await T.shot('tour'); await T.tapOn('.tip button', 'skip'); }
    await T.f.evaluate(() => { const { clock } = window.__kindling.ctx; clock.pause(); clock.seek(0); });
    await T.settle(); await wait(500);
  }
}
async function gestures(T) {
  const { check } = T, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let a = await T.pose();
  await T.slide([[260, 330]], [[130, 350]]); await T.settle();
  let b = await T.pose();
  check('one finger turns the planet', dot(a.f, b.f) < .9995, `${(Math.acos(Math.min(1, dot(a.f, b.f))) * 57.3).toFixed(1)} degrees`);
  await T.slide([[180, 330], [230, 330]], [[80, 330], [330, 330]]); await T.settle();
  a = await T.pose(); check('pinching apart goes closer', a.h < b.h * .6, `${b.h.toFixed(0)} to ${a.h.toFixed(0)} km`);
  await T.slide([[180, 330], [230, 330]], [[80, 330], [330, 330]]); await T.settle(); a = await T.pose();
  await T.slide([[150, 420], [260, 420]], [[150, 270], [260, 270]]); await T.settle();
  b = await T.pose(); check('two fingers together tilt', b.tilt > a.tilt + 15 && Math.abs(b.h / a.h - 1) < .75, `${a.tilt.toFixed(0)} to ${b.tilt.toFixed(0)} degrees`);
  await T.shot('tilted');
  await T.f.evaluate(() => { window.__sel = null; window.__kindling.ctx.bus.on('select', e => { window.__sel ||= e.kind; }); });
  await wait(400); await T.tap(200, 300);
  check('a tap selects', await T.until(() => window.__sel, null, 4000));
  a = await T.pose();
  const move = await T.page.evaluate(() => [scrollX, scrollY, visualViewport.scale]), im = await T.f.evaluate(() => [scrollX, scrollY, document.scrollingElement.scrollTop]);
  check('the page itself never scrolled or zoomed', move.every((v, i) => v === (i === 2 ? 1 : 0)) && im.every(v => v === 0), [...move, ...im].join(' '));
  await T.slide([[80, 330], [330, 330]], [[185, 330], [225, 330]]); await T.settle();
  b = await T.pose(); check('pinching together goes away', b.h > a.h * 1.5, `${a.h.toFixed(0)} to ${b.h.toFixed(0)} km`);
}
async function scrub(T) {
  const at = await T.f.evaluate(() => { const e = document.querySelector('.weave, .transport input[type=range]'); if (!e) return null; const r = e.getBoundingClientRect(); return [r.x, r.y + r.height / 2, r.width]; });
  if (!T.check('there is a timeline', !!at)) return;
  await T.slide([[at[0] + at[2] * .15, at[1]]], [[at[0] + at[2] * .7, at[1]]], 12);
  const p = await T.pose(), n = await T.f.evaluate(() => window.__kindling.ctx.clock.n);
  T.check('scrubbing moves time', Math.abs(p.t / (n - 1) - .7) < .08, `frame ${p.t.toFixed(0)} of ${n - 1}`);
  T.check('the frame scrubbed to arrives', await T.until(() => window.__kindling.app.view.exact, null, 30000));
  await T.until(() => window.__kindling.ready(), null, 30000); await T.shot('scrubbed');
}
async function panels(T) {
  const list = await T.f.evaluate(() => [...document.querySelectorAll('.dock nav button')].map(b => b.textContent.trim() || b.getAttribute('aria-label')));
  T.R.notes.push(`menu: ${list.join(', ') || 'none'}`);
  for (const [i, name] of list.entries()) {
    const tapNth = async () => { const p = await T.f.evaluate(i => { const r = document.querySelectorAll('.dock nav button')[i].getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }, i); await T.tap(...p); await wait(700); };
    await tapNth();
    const open = await T.f.evaluate(() => [...document.querySelectorAll('.sheet:not([hidden]) .pane, .pane')].map(p => p.getAttribute('aria-label')).join());
    T.check(`"${name}" opens`, !!open, open); await T.shot(`panel-${name.toLowerCase().replace(/\W+/g, '-')}`);
    await look(T, `"${name}"`, .2);
    await T.f.evaluate(() => document.querySelector('.sheet .pane header .ib[aria-label^="Close"]')?.setAttribute('data-x', ''));
    await T.tapOn('.sheet .pane header .ib[aria-label^="Close"]'); await wait(500);
    T.check(`"${name}" closes`, !(await T.f.evaluate(() => !!document.querySelector('.sheet:not([hidden]) .pane'))));
  }
}
async function debugPanel(T) {
  await T.f.evaluate(() => { location.hash = '#debug'; });
  T.check('#debug opens the panel', await T.until(() => document.querySelector('.dbg dl dd'), null, 10000));
  await wait(1200); await T.shot('debug'); await look(T, 'debug', .2);
  await T.tapOn('.dbg .top button', 'copy'); await wait(700);
  const said = await T.f.evaluate(() => ({ btn: document.querySelector('.dbg .top button').textContent, text: document.querySelector('.dbg textarea')?.value, sel: document.querySelector('.dbg textarea') && document.activeElement === document.querySelector('.dbg textarea') && document.activeElement.selectionEnd > 100 }));
  T.check('the report is copied or shown selected', /Copied/.test(said.btn) || (said.sel && said.text.length > 500), said.btn);
  await T.shot('debug-report');
  const text = await T.f.evaluate(() => window.__klog.full());
  fs.writeFileSync(path.join(out, 'report.txt'), text);
  T.check('the report has everything', ['Where', 'Speed', 'Quality', 'Layers', 'Memory', 'Loading', 'Graphics', 'Device', 'Errors and warnings', 'lat', 'Draw calls'].every(w => text.includes(w)), `${text.length} letters`);
  const q0 = await T.f.evaluate(() => window.__kindling.app.opts.quality);
  await T.tapOn('.dbg .pick button', '^medium'); await wait(1500);
  T.check('quality can be set by hand', await T.f.evaluate(() => window.__kindling.app.opts.quality === 1 && !window.__kindling.app.opts.adaptive), `was ${q0}`);
  await T.tapOn('.dbg .pick button', '^auto');
  if (await T.tapOn('.dbg .switch', 'sky')) { await wait(800); T.check('a layer can be taken down', await T.f.evaluate(() => !window.__kindling.app.layers.some(l => l.name === 'sky'))); await T.tapOn('.dbg .switch', 'sky'); T.check('and built again', await T.until(() => window.__kindling.app.layers.some(l => l.name === 'sky'), null, 15000)); }
  // a finger inside the panel must scroll it and leave the planet alone
  await T.f.evaluate(() => { window.__box = document.querySelector('.dbg').closest('.scroll'); });
  const a = await T.pose(); await T.f.evaluate(() => { window.__box.scrollTop = 0; });
  const at = await T.f.evaluate(() => { const r = window.__box.getBoundingClientRect(); return [r.x + r.width / 2, r.bottom - 40, r.y + 60]; });
  await T.slide([[at[0], at[1]]], [[at[0], at[2]]], 12); await wait(500);
  const b = await T.pose(), top = await T.f.evaluate(() => window.__box.scrollTop);
  T.check('a finger in the panel scrolls it, not the planet', top > 40 && Math.abs(a.f[0] - b.f[0]) < 1e-9, `${Math.round(top)} px`);
  await T.shot('debug-lower');
}

const RUNS = {
  same: [{}, async T => {
    await begin(T); await T.shot('first'); await greet(T); await T.shot('rest'); await look(T, 'at rest', .5);
    await gestures(T); await T.shot('after-gestures'); await scrub(T); await panels(T); await debugPanel(T);
  }],
  opaque: [{ sandbox: 'allow-scripts', cors: true }, async T => {
    await begin(T); await T.shot('first'); await greet(T); await gestures(T); await scrub(T);
    T.check('decoding still happens in workers', await T.f.evaluate(() => window.__kindling.ctx.data.workers.length > 0));
    await T.f.evaluate(() => { location.hash = '#debug'; }); T.check('#debug opens the panel', await T.until(() => document.querySelector('.dbg dl dd'), null, 10000));
    await wait(900); await T.shot('debug');
    await T.f.evaluate(() => { window.__kindling.ctx.data.send({ new: { seed: 4, causes: {} } }); });
    T.check('a planet can be simulated here too', await T.until(() => { const d = window.__kindling.ctx.data; return d.sim && d.simState.frame > 2; }));
    await T.f.evaluate(() => { window.__kindling.app.bus.emit('open', { url: null }); });
    T.check('and back to the recording, at the place it was left', await T.until(() => { const { ctx, app } = window.__kindling; return !ctx.data.sim && app === ctx.app && Math.abs(ctx.clock.t - 279) < 60; }), await T.f.evaluate(() => window.__kindling.ctx.clock.t.toFixed(1)));
  }],
  broken: [{ lose: /three\.module\.js$/, expectErrors: true }, async T => {
    T.check('a lost module is told in words', await T.until(() => document.querySelector('#trouble textarea')?.value.length > 50, null, 40000), await T.f.evaluate(() => document.querySelector('#trouble b')?.textContent || 'nothing'));
    await wait(300); await T.shot('module'); const s = await T.f.evaluate(survey); T.check('its buttons fit a thumb', !s.small.length && s.wide <= 0, s.small.join());
    await T.tapOn('#trouble button', 'copy'); await wait(500); T.R.notes.push('copy button said: ' + await T.f.evaluate(() => document.querySelector('#trouble button').textContent)); await T.shot('module-copied');
  }],
  nocors: [{ sandbox: 'allow-scripts', expectErrors: true }, async T => {
    T.check('a frame that may load nothing says so', await T.until(() => document.querySelector('#trouble textarea')?.value.length > 50, null, 40000)); await wait(300); await T.shot('told');
  }],
  sim: [{}, async T => {
    await begin(T);
    await greet(T); await T.f.evaluate(() => { window.__said = []; });
    if (await T.tapOn('.dock nav button', 'planet')) {
      await wait(900); await T.shot('planet'); await T.tapOn('.pane button', 'another planet'); await wait(1200); await T.shot('causes'); await look(T, 'a new planet', 0);
      T.check('there is a button that grows it', await T.tapOn('.pane .commit button', 'grow this'));
      if (!T.check('it leads to a simulated planet', await T.until(() => window.__kindling.ctx.data.sim, null, 30000))) await T.f.evaluate(() => { window.__kindling.ctx.data.send({ new: { seed: 4, causes: {} } }); });
    } else await T.f.evaluate(() => { window.__kindling.ctx.data.send({ new: { seed: 4, causes: {} } }); });
    await T.shot('growing');
    T.check('a new planet is simulated here', await T.until(() => window.__kindling.ctx.data.sim && window.__kindling.ctx.data.manifest?.live && !window.__kindling.app.closed), await T.f.evaluate(() => window.__kindling.ctx.data.manifest?.title));
    await T.f.evaluate(() => { window.__kindling.ctx.bus.on('server', m => { if (!m.frame && !m.status) window.__said.push(m); }); });
    T.check('seasons go by', await T.until(() => window.__kindling.ctx.data.simState?.frame >= 3 && window.__kindling.ctx.clock.n >= 4), await T.f.evaluate(() => JSON.stringify(window.__kindling.ctx.data.simState)));
    T.check('it is drawn', await T.until(() => window.__kindling.app.view.exact)); await T.shot('running');
    await T.f.evaluate(() => window.__kindling.ctx.data.send({ pause: true })); T.check('it pauses', await T.until(() => window.__kindling.ctx.data.simState.paused, null, 20000));
    await T.f.evaluate(() => window.__kindling.ctx.clock.seek(1)); T.check('scrubbing back shows the past', await T.until(() => window.__kindling.app.view.exact && window.__kindling.app.view.a.i === 1, null, 20000));
    const n = await T.f.evaluate(() => window.__kindling.ctx.data.simState.frame);
    await T.f.evaluate(() => { const { data, clock } = window.__kindling.ctx; data.send({ god: { type: 'meteor', cell: 1000, amount: 2000 }, at_step: Math.round(clock.step), re: 'x' }); });
    T.check('a god act in the past rewrites history', await T.until(() => window.__said.find(m => m.re === 'x' && m.god) && window.__kindling.ctx.data.simState.frame === 2), await T.f.evaluate(n => `${JSON.stringify(window.__said.at(-1))}, newest was ${n}, is ${window.__kindling.ctx.data.simState.frame}`, n));
    await T.f.evaluate(() => { window.__kindling.ctx.data.send({ god: { type: 'raise', cell: -5 }, at_step: null, re: 'y' }); });
    T.check('nonsense is refused in words', await T.until(() => window.__said.find(m => m.re === 'y')?.error, null, 20000));
    T.check('its events arrive', await T.until(() => window.__kindling.ctx.data.events.some(e => /meteor|god_act/.test(e.kind) || /meteor/i.test(e.title)), null, 20000), await T.f.evaluate(() => window.__kindling.ctx.data.events.at(-1)?.title));
    await T.f.evaluate(() => { location.hash = '#debug'; }); await T.until(() => document.querySelector('.dbg dl dd'), null, 10000); await wait(1500); await T.f.evaluate(() => { const h = [...document.querySelectorAll('.dbg h3')].find(h => /Simulation/.test(h.textContent)); h.scrollIntoView(); }); await wait(300); await T.shot('debug');
    T.R.notes.push('week, here: ' + await T.f.evaluate(async () => JSON.stringify(await window.__kindling.ctx.data.sim.ask('stats').then(s => ({ ms_step: s.ms_step, wasm_MB: s.wasm_MB, history_MB: s.history_MB, checkpoints_MB: s.checkpoints_MB })))));
    await T.f.evaluate(() => window.__kindling.ctx.bus.emit('open', { url: null }));
    T.check('and back to the recording', await T.until(() => !window.__kindling.ctx.data.sim && window.__kindling.ready())); await T.shot('back');
  }],
  loss: [{ expectErrors: true }, async T => {
    await begin(T); await T.f.evaluate(() => window.__kindling.ctx.clock.seek(100)); await wait(500);
    await T.f.evaluate(() => { window.__was = window.__kindling.app; window.__kindling.app.renderer.getContext().getExtension('WEBGL_lose_context').loseContext(); });
    T.check('the picture comes back after the context is lost', await T.until(() => window.__kindling.app !== window.__was && window.__kindling.ready()));
    const p = await T.pose(); T.check('at the same time', Math.abs(p.t - 100) < 1, p.t); await T.shot('back');
    T.R.notes.push(await T.f.evaluate(() => window.__klog.rows.map(r => r.text.slice(0, 160)).join(' | ')));
  }]
};
(async () => {
  browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const only = (args.only || Object.keys(RUNS).join()).split(',');
  for (const n of only) await run(n, ...RUNS[n]);
  await browser.close();
  fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify(results, null, 1));
  let bad = 0;
  for (const [n, r] of Object.entries(results)) { bad += r.failed.length; console.log(`\n${n}: ${r.ok.length} ok, ${r.failed.length} failed`); for (const s of r.notes) console.log('  note', s); for (const s of [...new Set(r.console)].slice(0, 12)) console.log('  ' + s); }
  process.exit(bad ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });
