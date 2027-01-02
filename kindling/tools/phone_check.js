// Opens a folder made by tools/build_artifact.py the way a phone would inside claude.ai, and drives it with real touches.
//
//   node tools/phone_check.js <built folder> [--out dir] [--only same,opaque,broken,sim,loss,calls,smooth,memory] [--timeout S] [--slow KBPS]
//        [--size 410x850] [--brake 4] [--draw 1] [--profile 1] [--tier 0..3]    for `smooth`: how many times slower the page's processor is made, whether to
//                                               really draw, and whether to list which functions the late pictures spent their time in
//
//   same     iframe sandbox="allow-scripts allow-same-origin": loading, drag, pinch, tilt, tap, scrub, every panel, report
//   opaque   the same page without allow-same-origin: no storage, workers only by a detour
//   broken   a module that never arrives, and a host that sends no CORS header to an opaque frame: is the failure readable?
//   sim      a new planet simulated in the page, a god act, going back, then the recording again
//   loss     the graphics context is taken away
//   compare  start, memory, a ladder of heights over one town and scrubs, always the same, to lay two builds beside each other
//   calls    the busiest single picture over woods and towns at many heights, by a way that is the same each time: never more than 150 drawing calls
//   memory   fills every cache on purpose and looks at their sizes to see that they are full; then the same round over and over, [--laps 12] of some
//            minute and a half: to towns, down to the street, through all of time. What is still held after a clean-up must never, from the first
//            round on, be more than all limits of the caches together, and once they are full it must not go on growing, nor creep. It holds one step
//            of quality, [--tier 2]. --plant 1 adds a great leak, --plant small one of 1 MB a round in the page, a worker and the graphics: both have to fail
//   wide     the cards of the first tour on two wide screens, with each panel open and with two: never over a panel, and there when none is near
//   smooth   journeys with a slowed processor, counting per picture: our own time, triangles, bytes sent to the graphics chip,
//            shaders built, garbage collected. Unless --draw 1, drawing calls are counted but not carried out, so that the
//            time is that of the scripts and not of drawing in software. What a real graphics chip needs is not measured.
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
const [W, H] = (args.size || '410x850').split('x').map(Number);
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
/** Runs in the page before anything else: counts what each picture costs. */
function meter(draw, thin) {
  const G = WebGL2RenderingContext.prototype, now = () => performance.now(), M = window.__meter = { rows: [], tag: '', long: [], links: [] };
  let c = { up: 0, big: 0, tris: 0, calls: 0, links: 0, gl: 0, read: 0 };
  const size = { 5121: 1, 5123: 2, 5125: 4, 5126: 4, 5131: 2, 5120: 1, 5122: 2, 5124: 4 }, chan = { 6408: 4, 6407: 3, 33319: 2, 6403: 1, 36249: 4 };
  const wrap = (name, before, skip) => { const f = G[name]; G[name] = function (...a) { before(a); if (skip) return; return f.apply(this, a); }; };
  const sent = n => { c.up += n; if (n > c.big) c.big = n; };
  wrap('bufferData', a => { if (typeof a[1] !== 'number') sent(a[4] ? a[4] * a[1].BYTES_PER_ELEMENT : a[1]?.byteLength || 0); });
  wrap('bufferSubData', a => sent(a[4] ? a[4] * a[2].BYTES_PER_ELEMENT : a[2].byteLength));
  const px = (w, h, d, f, t) => w * h * d * (chan[f] || 4) * (size[t] || 1);
  wrap('texSubImage2D', a => { if (a.length >= 9 && a[8]) sent(px(a[4], a[5], 1, a[6], a[7])); });
  wrap('texSubImage3D', a => { if (a[10]) sent(px(a[5], a[6], a[7], a[8], a[9])); });
  wrap('texImage2D', a => { if (a.length >= 9 && a[8]) sent(px(a[3], a[4], 1, a[6], a[7])); });
  wrap('texImage3D', a => { if (a[9]) sent(px(a[3], a[4], a[5], a[7], a[8])); });
  const tri = (mode, n, k = 1) => { c.calls++; if (mode === 4) c.tris += n / 3 * k; else if (mode === 5 || mode === 6) c.tris += (n - 2) * k; };
  wrap('drawElements', a => tri(a[0], a[1]), !draw); wrap('drawArrays', a => tri(a[0], a[2]), !draw);
  wrap('drawElementsInstanced', a => tri(a[0], a[1], a[4]), !draw); wrap('drawArraysInstanced', a => tri(a[0], a[2], a[3]), !draw);
  wrap('readPixels', () => c.read++); wrap('getBufferSubData', () => c.read++);
  wrap('linkProgram', a => { c.links++; });
  // bytes the graphics chip has to keep, as far as the calls tell; `kept` is by what they are for
  const kept = M.kept = { buffers: 0, textures: 0, targets: 0 }, held = new WeakMap(), hold = (kind, o, n, add) => { if (!o) return; const h = held.get(o) || { kind, n: 0, m: new Map() }; held.set(o, h); const was = h.n; if (add !== undefined) { h.m.set(add, n); h.n = [...h.m.values()].reduce((a, b) => a + b, 0); } else h.n = n; kept[kind] += h.n - was; };
  const after = (name, f) => { const g = G[name]; G[name] = function (...a) { const r = g.apply(this, a); f(this, a); return r; }; }, forget = name => { const g = G[name]; G[name] = function (o) { const h = o && held.get(o); if (h) { kept[h.kind] -= h.n; held.delete(o); } return g.call(this, o); }; };
  after('bufferData', (gl, a) => hold('buffers', gl.getParameter({ 34962: 34964, 34963: 34965, 35051: 35053, 35052: 35055, 35345: 35368, 36662: 36662, 36663: 36663 }[a[0]] || 34964), typeof a[1] === 'number' ? a[1] : a[4] ? a[4] * a[1].BYTES_PER_ELEMENT : a[1]?.byteLength || 0));
  const texel = f => ({ 33321: 1, 33323: 2, 32856: 4, 35907: 4, 33325: 2, 33326: 4, 33327: 4, 33328: 8, 34842: 8, 34836: 16, 35898: 4, 33189: 2, 33190: 4, 36012: 4, 35056: 4, 36013: 8, 33330: 1, 32857: 4, 6403: 1, 6407: 3 }[f] || 4), on = (gl, t) => gl.getParameter({ 3553: 32873, 32879: 32874, 35866: 35869 }[t] || 34068), chain = (l, w, h, d, flat) => { let n = 0; for (let i = 0; i < l; i++) n += Math.max(1, w >> i) * Math.max(1, h >> i) * (flat ? d : Math.max(1, d >> i)); return n; };
  after('texStorage2D', (gl, a) => hold('textures', on(gl, a[0]), chain(a[1], a[3], a[4], 1, true) * texel(a[2]) * (a[0] === 34067 ? 6 : 1)));
  after('texStorage3D', (gl, a) => hold('textures', on(gl, a[0]), chain(a[1], a[3], a[4], a[5], a[0] === 35866) * texel(a[2])));
  after('texImage2D', (gl, a) => { if (a.length >= 9) hold('textures', on(gl, a[0]), a[3] * a[4] * texel(a[2]), a[0] + ',' + a[1]); });
  after('texImage3D', (gl, a) => hold('textures', on(gl, a[0]), a[3] * a[4] * a[5] * texel(a[2]), a[1]));
  after('renderbufferStorage', (gl, a) => hold('targets', gl.getParameter(36007), a[2] * a[3] * texel(a[1])));
  after('renderbufferStorageMultisample', (gl, a) => hold('targets', gl.getParameter(36007), a[3] * a[4] * texel(a[2]) * Math.max(1, a[1])));
  for (const n of ['deleteBuffer', 'deleteTexture', 'deleteRenderbuffer']) forget(n);
  const show = G.shaderSource; G.shaderSource = function (sh, src) { if (/gl_FragColor|pc_fragColor|out vec4/.test(src) && !/gl_Position/.test(src)) thin || M.links.push([Math.round(now()), M.tag, src.length, (src.match(/uniform \w+ (u[A-Z]\w+)/g) || []).slice(0, 9).map(x => x.split(' ').pop()).join()]); return show.call(this, sh, src); };
  // time the page waits for the graphics process
  for (const n of ['getProgramParameter', 'getShaderParameter', 'getProgramInfoLog', 'getShaderInfoLog', 'getError', 'checkFramebufferStatus', 'readPixels', 'compileShader', 'linkProgram', 'getActiveUniform', 'getActiveAttrib', 'getUniformLocation', 'clientWaitSync']) {
    const f = G[n]; G[n] = function (...a) { const t = now(), r = f.apply(this, a); c.gl += now() - t; return r; };
  }
  const raf = window.requestAnimationFrame.bind(window); let last = 0, stamp = 0, cur = null;
  window.requestAnimationFrame = fn => raf(t => {
    if (t !== stamp) { stamp = t; const n = now(); cur = { tag: M.tag, at: n, gap: last ? t - last : 0, work: 0, ...c }; last = t; if (!thin) M.rows.push(cur); c = { up: 0, big: 0, tris: 0, calls: 0, links: 0, gl: 0, read: 0 }; }
    const a = now(); try { fn(t); } finally { cur.work += now() - a; Object.assign(cur, { up: c.up, big: c.big, tris: c.tris, calls: c.calls, links: c.links, gl: c.gl, read: c.read }); }
  });
  try { new PerformanceObserver(l => { if (!thin) for (const e of l.getEntries()) M.long.push([M.tag, Math.round(e.startTime), Math.round(e.duration)]); }).observe({ type: 'longtask' }); } catch { /* not here */ }
}
/** Memory of the page's process as the system counts it, MB. */
const rss = () => { let s = 0; for (const d of fs.readdirSync('/proc')) { if (!/^\d+$/.test(d)) continue; try { const c = fs.readFileSync(`/proc/${d}/cmdline`, 'utf8'); if (!c.includes('--type=renderer')) continue; let p = d, mine = false; for (let i = 0; i < 9 && p > 1; i++) { p = +/\nPPid:\t(\d+)/.exec(fs.readFileSync(`/proc/${p}/status`, 'utf8'))[1]; if (p === process.pid) mine = true; } if (mine) s = Math.max(s, +/\nPss: +(\d+)/.exec(fs.readFileSync(`/proc/${d}/smaps_rollup`, 'utf8'))[1] * 1024); } catch { /* gone */ } } return Math.round(s / 1048576); };
/** What the browser's own trace says about garbage and long tasks on the page's main thread. */
function traced(events) {
  const main = events.find(e => e.name === 'thread_name' && e.args?.name === 'CrRendererMain' && events.some(x => x.pid === e.pid && x.tid === e.tid && x.name === 'FunctionCall'));
  if (!main) return null;
  const mine = events.filter(e => e.pid === main.pid && e.tid === main.tid && e.dur !== undefined).sort((a, b) => a.ts - b.ts);
  const gc = mine.filter(e => /^(MinorGC|MajorGC)$/.test(e.name)), marks = events.filter(e => e.name === 'TimeStamp' && /^smooth /.test(e.args?.data?.message)).map(e => ({ ts: e.ts, tag: e.args.data.message.slice(7) })).sort((a, b) => a.ts - b.ts);
  const out = {};
  marks.forEach((m, i) => {
    const to = marks[i + 1]?.ts ?? Infinity, g = gc.filter(e => e.ts >= m.ts && e.ts < to), t = mine.filter(e => /^RunTask|ThreadControllerImpl::RunTask$/.test(e.name) && e.ts >= m.ts && e.ts < to), cpu = e => (e.tdur ?? e.dur) / 1000;
    // processor time, not time gone by, so that other programs on this machine do not count; several callbacks of one picture are one
    const pics = []; let end = -1; for (const e of mine) if (e.name === 'FireAnimationFrame' && e.ts >= m.ts && e.ts < to) { if (e.ts - end < 400 && pics.length) pics[pics.length - 1] += cpu(e); else pics.push(cpu(e)); end = e.ts + e.dur; }
    const at = p => +(pics.toSorted((x, y) => x - y)[Math.min(pics.length - 1, Math.floor(p * pics.length))] ?? 0).toFixed(1);
    out[m.tag] = { mid: at(.5), '95%': at(.95), '99%': at(.99), worst: at(1), 'over 16': pics.filter(x => x > 16.7).length, 'over 33': pics.filter(x => x > 33).length, gcs: g.length, major: g.filter(e => e.name === 'MajorGC').length, gcMs: +(g.reduce((s, e) => s + e.dur, 0) / 1000).toFixed(1), gcWorst: +(Math.max(0, ...g.map(e => e.dur)) / 1000).toFixed(1),
      tasks50: t.filter(e => cpu(e) > 50).length, worstTask: Math.round(Math.max(0, ...t.map(cpu))) };
  });
  return out;
}
/** Functions that late pictures spent their time in: [ms in it and below, name] per journey. */
function blame(profile, shift, rows, over) {
  const node = new Map(profile.nodes.map(n => [n.id, n])), up = new Map(); for (const n of profile.nodes) for (const c of n.children || []) up.set(c, n.id);
  const say = n => `${n.callFrame.functionName || '(nameless)'} ${n.callFrame.url.split('/').pop()}:${n.callFrame.lineNumber + 1}`, late = rows.filter(r => r.work > over), out = {};
  let t = profile.startTime, i = 0;
  profile.samples.forEach((id, k) => {
    t += profile.timeDeltas[k]; const at = (t - profile.startTime) / 1000 + shift, d = (profile.timeDeltas[k + 1] || 0) / 1000;
    while (i < late.length && late[i].at + late[i].work < at) i++;
    const r = late[i]; if (!r || at < r.at || !r.tag) return;
    const o = out[r.tag] ||= {}, seen = new Set(); let leaf = true;
    for (let x = id; x; x = up.get(x)) { const n = say(node.get(x)); if (seen.has(n)) continue; seen.add(n); const e = o[n] ||= [0, 0]; e[0] += d; if (leaf) e[1] += d; leaf = false; }
  });
  for (const t in out) { const n = late.filter(r => r.tag === t).length; console.log(`\n${t}: ${n} pictures over ${over} ms`); for (const [k, v] of Object.entries(out[t]).filter(([k]) => !/root|requestAnimation|phone_check|^loop|^fn/.test(k)).sort((a, b) => b[1][0] - a[1][0]).slice(0, 26)) console.log(`${(v[0] / n).toFixed(1).padStart(8)} ${(v[1] / n).toFixed(1).padStart(7)} own  ${k}`); }
}
async function run(name, opt, work) {
  const R = results[name] = { ok: [], failed: [], notes: [], console: [] };
  const check = (what, good, more = '') => { (good ? R.ok : R.failed).push(what + (more !== '' ? `: ${more}` : '')); console.log(`${name.padEnd(7)}${good ? 'ok    ' : 'FAILED'} ${what}${more !== '' ? `: ${more}` : ''}`); return good; };
  const o = { cors: false, missing: [], ...opt }, inner = await serve(o), top = await outer(o.sandbox || 'allow-scripts allow-same-origin', inner.address().port);
  const context = await browser.newContext({ viewport: { width: (o.size || [W])[0], height: o.size?.[1] || H }, deviceScaleFactor: o.size ? 1 : 2.625, isMobile: !o.size, hasTouch: true,
    userAgent: 'Mozilla/5.0 (Linux; Android 16; Pixel 10) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36' });
  if (o.meter) await context.addInitScript(`(${meter})(${!!+args.draw}, ${o.meter === 'thin'})`);
  const page = await context.newPage(), cdp = await context.newCDPSession(page);
  page.on('console', m => { if (['error', 'warning'].includes(m.type()) && !/GPU stall|GL Driver Message|Clipboard API has been blocked/.test(m.text())) R.console.push(`[${m.type()}] ${m.text().slice(0, 700)}`); });
  page.on('pageerror', e => R.console.push('[page error] ' + (e.stack || e.message).slice(0, 700)));
  page.on('requestfailed', q => { const why = q.failure()?.errorText; if (!/ERR_ABORTED/.test(why)) R.console.push(`[blocked] ${q.url()} ${why}`); });
  const T = {
    R, check, page, o, cdp,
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
// `freeAtLeast`: how much of the screen must be planet. Left out for the two cards that fill a phone by design (welcome, a new planet): no claim is better than one that cannot fail.
async function look(T, where, freeAtLeast) {
  const s = await T.f.evaluate(survey);
  T.check(`${where}: controls are 44 px or more`, !s.small.length, s.small.slice(0, 8).join(', '));
  T.check(`${where}: nothing spills sideways`, !s.spill.length && s.wide <= 0, s.spill.join(', '));
  T.check(`${where}: no text under 13 px`, !s.tiny.length, s.tiny.join(', '));
  if (freeAtLeast) T.check(`${where}: planet still in reach`, s.free >= freeAtLeast, `${Math.round(s.free * 100)} % of the screen is planet`);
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
    await wait(400); await T.shot('welcome'); await look(T, 'welcome');
    const w = await T.f.evaluate(() => { const c = document.querySelector('.welcome'), box = s => c.querySelector(s).getBoundingClientRect(), [t, p, b] = ['h1', 'p.lead', 'button'].map(box), s = c.querySelector('.scroll'), m = window.__kindling.ctx.data.manifest;
      return { gap: Math.round(Math.min(p.top - t.bottom, b.top - p.bottom)), top: s.scrollTop, seen: +getComputedStyle(c.querySelector('p.lead')).opacity, text: c.querySelector('p.lead').textContent, want: m.planet_text || 'A new planet.' }; });
    T.check('welcome: title, words and button stand clear of each other, from the top', w.gap >= 4 && w.top === 0 && w.seen === 1 && w.text === w.want, `${w.gap} px between them, scrolled ${w.top} px, "${w.text.slice(0, 40)}"`);
    await T.slide([[180, 480], [230, 480]], [[80, 480], [330, 480]], 8);
    T.check('pinching on a panel does not magnify the page', await T.page.evaluate(() => visualViewport.scale) === 1);
    await T.tapOn('.welcome button', 'beginning');
    T.check('the welcome goes away', await T.until(() => !document.querySelector('.welcome'), null, 4000));
    if (await T.until(() => document.querySelector('.tip'), null, 4000)) { await wait(400); await T.shot('tour'); await hints(T); await T.tapOn('.tip button', 'skip'); }
    await T.f.evaluate(() => { const { clock } = window.__kindling.ctx; clock.pause(); clock.seek(0); });
    await T.settle(); await wait(500);
  }
}
/** The tour goes on while somebody opens a sheet: its card has to wait, and come back afterwards. Ends with the card in the picture. */
async function hints(T) {
  const now = () => T.f.evaluate(() => { const see = s => { const e = document.querySelector(s), r = e?.getBoundingClientRect(); return r && r.width && r.height && getComputedStyle(e).visibility !== 'hidden' ? r : null; }, a = see('.tip'), b = see('.sheet'), n = (p, q, r, s) => Math.max(0, Math.min(q, s) - Math.max(p, r));
    return { card: !!a, sheet: !!b, text: document.querySelector('.tip h2')?.textContent, over: a && b ? Math.round(n(a.left, a.right, b.left, b.right) * n(a.top, a.bottom, b.top, b.bottom)) : 0 }; });
  const nav = async i => { const p = await T.f.evaluate(i => { const r = document.querySelectorAll('.dock nav button')[i].getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }, i); await T.tap(...p); await wait(700); };
  const bad = [], count = await T.f.evaluate(() => document.querySelectorAll('.dock nav button').length); let text = '';
  for (const step of [0, 1]) {
    if (step) { await T.tapOn('.tip button', 'next'); await wait(400); } text = (await now()).text;
    for (let i = 0; i < count; i++) { await nav(i); const a = await now(); if (i === 0) await T.shot(`hint-${step}-sheet`); if (!a.sheet) bad.push(`"${text}": sheet ${i + 1} did not open`); if (a.over) bad.push(`"${text}" lies over ${a.over} square px of sheet ${i + 1}`); await nav(i); const b = await now(); if (b.sheet || !b.card || b.text !== text) bad.push(`"${text}" did not come back after sheet ${i + 1}`); }
  }
  await T.shot('hint-after'); T.check('a hint never lies over an open sheet, and comes back when it is closed', !bad.length, bad.slice(0, 4).join('; '));
}
/** The same on a wide screen, where panels stand at the sides and two may be open: the card waits only while one lies where it stands. */
async function wideHints(T) {
  const now = () => T.f.evaluate(() => { const see = e => { const r = e?.getBoundingClientRect(); return r && r.width && r.height && getComputedStyle(e).visibility !== 'hidden' ? r : null; }, a = see(document.querySelector('.tip')), P = [...document.querySelectorAll('.pane')].map(see).filter(Boolean), n = (p, q, r, s) => Math.max(0, Math.min(q, s) - Math.max(p, r));
    return { mode: document.body.dataset.desk, card: a && [a.left, a.top, a.right, a.bottom], panes: P.length, text: document.querySelector('.tip h2')?.textContent, over: a ? Math.round(P.reduce((t, b) => t + n(a.left, a.right, b.left, b.right) * n(a.top, a.bottom, b.top, b.bottom), 0)) : 0, at: P.map(b => [b.left, b.top, b.right, b.bottom]) }; });
  const bad = [], all = await T.f.evaluate(() => document.querySelectorAll('.dock nav button').length); let shown = 0, hid = 0; const pairs = [];          // pairs: panels that can be open together, one on each side
  const nav = async i => { const p = await T.f.evaluate(i => { const r = document.querySelectorAll('.dock nav button')[i].getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }, i); await T.tap(...p); await wait(700); };
  for (let step = 0; step < 4; step++) {
    if (step) { await T.tapOn('.tip button', 'next'); await wait(400); } const home = await now(), text = home.text; if (!home.card) { bad.push(`card ${step + 1} is not there`); break; } if (home.mode !== 'wide') bad.push(`this screen is not wide but ${home.mode}`);
    const judge = (a, what) => { if (!a.panes) bad.push(`${what} did not open`); if (a.over) bad.push(`"${text}" lies over ${a.over} square px of ${what}`); const near = a.at.some(b => b[0] < home.card[2] + 20 && b[2] > home.card[0] - 20 && b[1] < home.card[3] + 20 && b[3] > home.card[1] - 20); if (near ? a.card : !a.card) bad.push(`"${text}" ${near ? 'stays although' : 'is gone although no part of'} ${what} is near`); if (a.card) shown++; else hid++; };
    for (let i = 0; i < all; i++) { await nav(i); judge(await now(), `panel ${i + 1}`); if (i === 0) await T.shot(`card-${step + 1}`);
      for (let j = i + 1; j < all; j++) { if (step && !pairs.includes(`${i} ${j}`)) continue; await nav(j); const a = await now(); if (a.panes === 2) { if (!step) pairs.push(`${i} ${j}`); judge(a, `panels ${i + 1} and ${j + 1}`); } await nav(j); if (!(await now()).panes) await nav(i); } await nav(i); const b = await now(); if (b.panes || !b.card || b.text !== text) bad.push(`"${text}" did not come back after panel ${i + 1}`); }
  }
  T.check('a hint never lies over an open panel, and is there when none is near', !bad.length, bad.slice(0, 5).join('; ') || `${shown} times beside a panel, ${hid} times waiting`); return { shown, hid, pairs: pairs.length };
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
      await wait(900); await T.shot('planet'); await T.tapOn('.pane button', 'another planet'); await wait(1200); await T.shot('causes'); await look(T, 'a new planet');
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
    await begin(T); await greet(T); await T.f.evaluate(() => { const { clock, bus } = window.__kindling.ctx; clock.seek(100); bus.emit('speed', .5); bus.emit('play'); }); await wait(500);
    await T.f.evaluate(() => { window.__was = window.__kindling.app; window.__kindling.app.renderer.getContext().getExtension('WEBGL_lose_context').loseContext(); });
    T.check('the picture comes back after the context is lost', await T.until(() => { const a = window.__kindling.app; return a !== window.__was && a.loaded && a.frames > 5 && a.view.exact && a.tex.ready; }));
    const p = await T.pose(); T.check('at the same time', p.t > 99 && p.t < 200, p.t); T.check('time goes on as before', await T.f.evaluate(() => { const { clock } = window.__kindling.ctx; return clock.playing && clock.speed === .5; })); await T.shot('back');
    T.R.notes.push(await T.f.evaluate(() => window.__klog.rows.map(r => r.text.slice(0, 160)).join(' | ')));
  }]
};

/** Journeys on a slowed processor. Limits hold for the scripts alone and are loose; the table is what to read. */
/** Every picture of a journey by itself, not their mean: what comes now and then, as the painting of the ground, comes on top of all the rest. */
const CALLS = 150, calls = (T, rows) => { const R = rows.filter(r => r.tag && r.tag !== 'end'), top = R.reduce((a, r) => r.calls > a.calls ? r : a, { calls: 0 }); T.check(`no picture takes more than ${CALLS} drawing calls`, R.length > 100 && top.calls <= CALLS, `most ${top.calls}, "${top.tag}"; ${R.filter(r => r.calls > CALLS).length} of ${R.length} pictures over`); };
async function smooth(T) {
  const { cdp, page, f: _ } = T, brake = +(args.brake || 4), tag = async t => { await T.f.evaluate(t => { __meter.tag = t; console.timeStamp('smooth ' + t); }, t); };
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: brake });
  await begin(T);
  const first = await T.f.evaluate(() => ({ up: Math.round(window.__klog.upAt || 0), rows: __meter.rows.length, now: performance.now() }));
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });
  await greet(T); await T.until(() => { const d = window.__kindling.ctx.data; return d.keys.size >= d.manifest.chunks.length || d.keyBytes > d.budget / 4; }, null, 30000); await wait(1500);
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: brake });
  await browser.startTracing(page, { path: path.join(out, 'trace.json'), categories: ['devtools.timeline', 'toplevel', 'disabled-by-default-v8.gc'] });
  if (args.tier) await T.f.evaluate(q => window.__kindling.app.setQuality(q), +args.tier);
  let shift = 0; if (args.profile) { await cdp.send('Profiler.enable'); await cdp.send('Profiler.setSamplingInterval', { interval: 500 }); await cdp.send('Profiler.start'); shift = await T.f.evaluate(() => performance.now()); }
  const go = o => T.f.evaluate(o => { const { bus } = window.__kindling.ctx; bus.emit('goto', o); }, o), home = async () => { await T.f.evaluate(() => { const c = window.__kindling.ctx; c.clock.pause(); c.rig.jump({ height_km: 900 }); }); await wait(600); };
  // the busiest place there ever was, and when
  const at = await T.f.evaluate(async () => {
    const { data } = window.__kindling.ctx, S = data.S; let best = [0, 0, 0];
    for (const f of [...data.keys.values()].sort((a, b) => a.i - b.i)) for (let r = 0; r < f.sites.n; r++) { let n = 0; for (let i = 0; i < 6; i++) n += f.sites.at(r, S['n' + i]) > 0 ? 1 : 0; const w = n * 1e6 + f.sites.at(r, S.pop); if (w >= best[0]) best = [w, f.i, f.sites.at(r, 0), f.sites.at(r, S.cell)]; }
    return { frame: best[1], site: best[2], cell: best[3], w: best[0] };
  });
  T.R.notes.push(`busiest place: ${JSON.stringify(at)}`);
  const still = async (name, ms) => { await tag(name); await wait(ms); };
  await T.f.evaluate(f => window.__kindling.ctx.clock.seek(f), at.frame); await wait(1500);
  await still('planet at rest', 2500);
  await tag('turning'); for (let i = 0; i < 3; i++) await T.slide([[300, 330]], [[90, 350]], 14, 16); await wait(300);
  await tag('flight to a town'); await go({ cell: at.cell, height_km: 1.2 }); await wait(5500);
  await still('above the town', 2500);
  await tag('down to the gears'); await go({ cell: at.cell, height_km: .03 }); await wait(5000);
  await still('beside the gears', 3000);
  await tag('playing beside the gears'); await T.f.evaluate(() => { const { bus } = window.__kindling.ctx; bus.emit('speed', 8); bus.emit('play'); }); await wait(4000); await T.f.evaluate(() => window.__kindling.ctx.bus.emit('pause'));
  await tag('back to the planet'); await go({ height_km: 900 }); await wait(4500);
  const box = await T.f.evaluate(() => { const r = document.querySelector('.weave').getBoundingClientRect(); return [r.x, r.y + r.height / 2, r.width]; }), X = s => [[box[0] + box[2] * s, box[1]]];
  await tag('scrubbing');
  await T.f.evaluate(() => { window.__off = []; const { clock, app } = window.__kindling.ctx; const go = () => { if (__meter.tag !== 'scrubbing') return; const a = app.view.a; __off.push([performance.now(), clock.t, a ? a.i : -1, window.__kindling.ctx.globe?.debugDye() ?? -1]); requestAnimationFrame(go); }; go(); });
  await T.slide(X(.05), X(.95), 60, 16); await T.slide(X(.95), X(.1), 60, 16); await wait(400);
  await tag('slow scrubbing'); await T.slide(X(.4), X(.6), 200, 16); await wait(400);
  await tag('playing at 8'); await T.f.evaluate(() => { const { bus, clock } = window.__kindling.ctx; clock.seek(0); bus.emit('speed', 8); bus.emit('play'); }); await wait(6000);
  await tag('playing at 64'); await T.f.evaluate(() => { const { bus, clock } = window.__kindling.ctx; clock.seek(0); bus.emit('speed', 64); bus.emit('play'); }); await wait(5000);
  T.R.play = await T.f.evaluate(() => ({ t: window.__kindling.ctx.clock.t, speed: window.__kindling.ctx.clock.speed }));
  await T.f.evaluate(() => { const { bus } = window.__kindling.ctx; bus.emit('pause'); bus.emit('speed', 1); }); await home();
  await tag('panels'); const n = await T.f.evaluate(() => document.querySelectorAll('.dock nav button').length);
  for (let i = 0; i < n; i++) { for (let k = 0; k < 2; k++) { const p = await T.f.evaluate(i => { const r = document.querySelectorAll('.dock nav button')[i].getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }, i); await T.tap(...p); await wait(700); } }
  await tag('end'); await wait(200);
  const { rows, long, links } = await T.f.evaluate(() => { const m = __meter; return { rows: m.rows, long: m.long, links: m.links }; }), scr = await T.f.evaluate(() => window.__off);
  if (args.profile) blame((await cdp.send('Profiler.stop')).profile, shift, rows, +(args.over || 16));
  await browser.stopTracing(); await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });
  const trace = traced(JSON.parse(fs.readFileSync(path.join(out, 'trace.json'), 'utf8')).traceEvents) || {};
  const q = (a, p) => { a = [...a].sort((x, y) => x - y); return a.length ? a[Math.min(a.length - 1, Math.floor(p * a.length))] : 0; }, table = {};
  for (const t of [...new Set(rows.map(r => r.tag))]) {
    if (!t || t === 'end') continue; const R = rows.filter(r => r.tag === t).slice(1), k = 1024;
    const tr = trace[t] || {}, { gcs, major, gcMs, gcWorst, tasks50, worstTask, ...cpu } = tr;
    table[t] = { pictures: R.length, ...cpu, 'worst gap': Math.round(Math.max(...R.map(r => r.gap))), 'KB worst': Math.round(Math.max(...R.map(r => r.up)) / k), 'KB mean': Math.round(R.reduce((s, r) => s + r.up, 0) / R.length / k),
      ktris: Math.round(Math.max(...R.map(r => r.tris)) / 1000), calls: Math.max(...R.map(r => r.calls)), shaders: R.reduce((s, r) => s + r.links, 0), 'gl wait': Math.round(Math.max(...R.map(r => r.gl))), gcs, major, gcMs, gcWorst, tasks50, worstTask };
  }
  console.table(table);
  const lag = scr.map(r => Math.abs(r[1] - r[3])); const seen = new Set(scr.map(r => r[3]));
  T.R.scrub = { pictures: scr.length, different: seen.size, 'mid seasons off': +q(lag, .5).toFixed(1), '95%': +q(lag, .95).toFixed(1) };
  T.R.first = first; T.R.table = table; T.R.long = long; T.R.links = links; T.R.rows = rows.map(r => [r.tag, Math.round(r.at), +r.gap.toFixed(1), +r.work.toFixed(1), r.up, r.links, Math.round(r.gl), Math.round(r.tris)]);
  console.log('first picture', JSON.stringify(first), 'scrub', JSON.stringify(T.R.scrub), 'at 64', JSON.stringify(T.R.play), 'shaders built after the start', links.filter(l => l[1]).length);
  const limit = 2.3 * 1024; T.check('no picture sends more than 2 MB', Object.values(table).every(r => r['KB worst'] <= limit), Object.entries(table).filter(([, r]) => r['KB worst'] > limit).map(([t, r]) => `${t} ${r['KB worst']} KB`).join(', '));
  calls(T, rows); T.check('no shader is built on the way', !links.some(l => l[1]), [...new Set(links.filter(l => l[1]).map(l => l[1]))].join(', '));
}
RUNS.smooth = [{ meter: true }, smooth];
/** The most that one picture can take, by a way that is the same each time: over woods and towns, height by height, every square of trees there, and every level of the painted ground painted anew while the view turns. */
RUNS.calls = [{ meter: true }, async T => {
  await begin(T); await T.tapOn('.welcome button', 'beginning'); if (await T.until(() => document.querySelector('.tip'), null, 4000)) await T.tapOn('.tip button', 'skip');
  await T.f.evaluate(f => { const { app, ctx } = window.__kindling; app.setQuality(1); app.opts.adaptive = false; ctx.clock.pause(); ctx.clock.seek(f); }, +(args.at || 370)); await wait(2500); const table = [];
  const towns = await T.f.evaluate(() => { const { a } = window.__kindling.app.view, { S } = window.__kindling.ctx.data, l = []; for (let r = 0; r < a.sites.n; r++) l.push([a.sites.at(r, S.cell), a.sites.at(r, S.pop)]); return l.sort((x, y) => y[1] - x[1]).map(x => x[0]); }), first = +(args.cell || 4360);
  for (const cell of [first, ...towns.filter(c => c !== first).slice(0, 2)]) for (const tilt of [.2, .7]) for (const h of [6, 4, 3, 2.2, 1.2]) {
    const tag = `cell ${cell}, ${h} km, tilt ${tilt}`; await T.f.evaluate(o => window.__kindling.ctx.bus.emit('goto', o), { cell, height_km: h, tilt }); await wait(600); await T.settle(); await T.until(() => window.__kindling.ctx.region.ready(), null, 20000);
    await T.f.evaluate(t => { __meter.tag = t; const { paint } = window.__kindling.ctx; let n = 0; window.__again = setInterval(() => { paint.touch(); if (++n > 24) clearInterval(window.__again); }, 100); }, tag);
    await T.slide([[300, 330]], [[230, 335]], 10, 30); await wait(2300); await T.f.evaluate(() => { clearInterval(window.__again); __meter.tag = ''; }); const R = (await T.f.evaluate(() => __meter.rows)).filter(r => r.tag === tag); table.push({ place: tag, pictures: R.length, 'calls most': Math.max(...R.map(r => r.calls)) });
  }
  console.table(table); T.R.table = table; calls(T, await T.f.evaluate(() => __meter.rows));
}];
/** The same start and the same journeys for two builds, to lay beside each other: --only compare --tier N [--cell C --at FRAME] [--brake 4]. result.json has it all. */
RUNS.compare = [{ meter: true }, async T => {
  const { cdp } = T, brake = +(args.brake || 4), row = {}, MB = n => +(n / 1048576).toFixed(1);
  const memory = async () => { await cdp.send('HeapProfiler.collectGarbage'); await wait(300); const h = await cdp.send('Runtime.getHeapUsage'), k = await T.f.evaluate(() => __meter.kept); return { process: rss(), heap: MB(h.usedSize), arrays: MB(h.backingStorageSize || 0), buffers: MB(k.buffers), textures: MB(k.textures), targets: MB(k.targets) }; };
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: brake });
  await T.f.evaluate(() => { const S = window.__starts = {}, go = () => { const n = performance.now(); if (window.__klog?.started) S.picture ??= n; if (window.__kindling?.app?.loaded) S.loaded ??= n; if (window.__kindling?.ready?.()) S.ready ??= n; if (!S.ready) setTimeout(go, 20); }; go(); });
  T.check('it starts', await T.until(() => window.__starts.ready)); const starts = await T.f.evaluate(() => window.__starts), asked = await T.f.evaluate(() => { const l = performance.getEntriesByType('resource'); return { files: l.length, KB: Math.round(l.reduce((s, e) => s + (e.decodedBodySize || 0), 0) / 1024) }; });
  const slow = await T.f.evaluate(() => __meter.long.map(l => l[2])); T.R.start = { ...Object.fromEntries(Object.entries(starts).map(([k, v]) => [k, Math.round(v)])), ...asked, longest: Math.max(0, ...slow), blocked: slow.reduce((s, d) => s + d - 50, 0) }; console.log('start', JSON.stringify(T.R.start));
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 }); await T.tapOn('.welcome button', 'beginning'); await wait(500); await T.tapOn('.tip button', 'skip');
  await T.f.evaluate(q => window.__kindling.app.setQuality(q), +(args.tier || 1)); await wait(2500); T.R.memory = { start: await memory() };
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: brake });
  const tag = t => T.f.evaluate(t => { __meter.tag = t; console.timeStamp('smooth ' + t); }, t), go = o => T.f.evaluate(o => window.__kindling.ctx.bus.emit('goto', o), o), cell = +(args.cell || 4360), at = +(args.at || 370);
  await browser.startTracing(T.page, { path: path.join(out, 'trace.json'), categories: ['devtools.timeline', 'toplevel', 'disabled-by-default-v8.gc'] });
  let shift = 0; if (args.profile) { await cdp.send('Profiler.enable'); await cdp.send('Profiler.setSamplingInterval', { interval: 500 }); await cdp.send('Profiler.start'); shift = await T.f.evaluate(() => performance.now()); }
  await tag('seek'); await T.f.evaluate(f => { const { clock } = window.__kindling.ctx; clock.pause(); clock.seek(f); }, at); await wait(3000);
  for (const h of [900, 300, 100, 30, 10, 4, 1.2, .4, .12, .03]) { await tag(`to ${h} km`); await go({ cell, height_km: h, tilt: h < 5 ? .7 : 0 }); await wait(3500); await tag(`at ${h} km`); await wait(2000); }
  T.R.memory.near = await memory();
  await tag('up again'); await go({ cell, height_km: 900, tilt: 0 }); await wait(5000);
  const box = await T.f.evaluate(() => { const r = document.querySelector('.weave').getBoundingClientRect(); return [r.x, r.y + r.height / 2, r.width]; }), X = s => [[box[0] + box[2] * s, box[1]]];
  await tag('scrub from afar'); await T.slide(X(.05), X(.95), 60, 16); await T.slide(X(.95), X(.1), 60, 16); await tag('after it'); await wait(3000);
  await go({ cell, height_km: 1.2, tilt: .7 }); await wait(5000); await tag('scrub near'); await T.slide(X(.5), X(.95), 100, 16); await tag('after that'); await wait(4000);
  await tag('play near'); await T.f.evaluate(() => { const { bus } = window.__kindling.ctx; bus.emit('speed', 4); bus.emit('play'); }); await wait(6000); await T.f.evaluate(() => window.__kindling.ctx.bus.emit('pause'));
  await tag('drag near'); for (let i = 0; i < 4; i++) await T.slide([[300, 330]], [[90, 350]], 14, 16); await wait(1500);
  for (const c of [100, 3000, 7000, 9000, 12000]) { await tag('other places'); await go({ cell: c, height_km: 3, tilt: .5 }); await wait(4000); }
  await tag('end'); await wait(200); T.R.memory.end = await memory();
  const rows = await T.f.evaluate(() => __meter.rows); if (args.profile) blame((await cdp.send('Profiler.stop')).profile, shift, rows, +(args.over || 16));
  await browser.stopTracing(); await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 }); const trace = traced(JSON.parse(fs.readFileSync(path.join(out, 'trace.json'), 'utf8')).traceEvents) || {}; fs.unlinkSync(path.join(out, 'trace.json'));
  for (const t of [...new Set(rows.map(r => r.tag))]) { if (!t || t === 'end') continue; const R = rows.filter(r => r.tag === t).slice(1), { mid, worst, worstTask, tasks50, gcMs, gcWorst } = trace[t] || {}, m = a => a.toSorted((x, y) => x - y)[a.length >> 1]; row[t] = { pictures: R.length, mid, '95%': trace[t]?.['95%'], worst, 'over 16': trace[t]?.['over 16'], worstTask, tasks50, gcMs, gcWorst, calls: m(R.map(r => r.calls)), 'calls most': Math.max(...R.map(r => r.calls)), ktris: Math.round(m(R.map(r => r.tris)) / 1000), 'ktris most': Math.round(Math.max(...R.map(r => r.tris)) / 1000), 'KB most': Math.round(Math.max(...R.map(r => r.up)) / 1024), shaders: R.reduce((s, r) => s + r.links, 0) }; }
  T.R.table = row; console.table(row); console.table(T.R.memory); calls(T, rows); await T.shot('end');
}];
// Does what is kept go on growing, and is it ever more than it may be? Counted after a clean-up, so what lies about until the browser takes it away is not in it.
/** Bytes that one entry of each kind of road memory takes (land/roads.js, ROOM; land/book.js, OPEN). Measured in node by taking them out of full ones, one kind after another: the last land of tot, 110 towns and 63 long roads. What is made of small objects
 *  takes .4 of that in the browser, whose pointers are half as long (fitted to 20 rounds, 1.2 MB off); what is mostly arrays takes the same. */
const ENTRY = { trails: 1810, stems: 1910, fans: 720, pieces: 3604, legs: 230, detours: 200, ways: 207278, spots: 120, ups: 41, harbours: 140, edges: 58, nextTo: 125, places: 160, kins: 40, book: 3310 };
/** MB a round that may go unexplained once every cache is full. */
const CREEP = .4;
/** What comes only with the first journey, MB. A land remembers the fine run of 3000 reaches of rivers (land.js, KEEP), some 6 kB each; the page has one land, and two of the workers. The plan of a town is some 1.05 (region.js, SPARE).
 *  The rest has no limit that is a number: it is one thing of a fixed kind, as it was measured. */
const FIRST = {
  page: { 'rivers from near (land.js, KEEP)': 17, 'plans of 16 towns (region.js, SPARE)': 16.8, 'the one town that is seen from near': 8, 'code that the browser builds on the way': 4 },
  workers: { 'rivers from near, two lands (land.js, KEEP)': 34, 'code that the browser builds on the way': 3 },
  graphics: { 'the one town that is seen from near': 8 }
};
/** The middle one of the slopes between any two rounds, MB a round: one odd round does not turn it. */
const slope = a => { const s = []; for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) s.push((a[j] - a[i]) / (j - i)); s.sort((x, y) => x - y); return s.length ? +((s[s.length - 1 >> 1] + s[s.length >> 1]) / 2).toFixed(2) : 0; };
RUNS.memory = [{ meter: 'thin' }, async T => {
  const { cdp } = T, crew = new Map(), calls = new Map(); let id = 0; cdp.on('Target.attachedToTarget', e => crew.set(e.sessionId, e.targetInfo.url)); cdp.on('Target.detachedFromTarget', e => crew.delete(e.sessionId)); cdp.on('Target.receivedMessageFromTarget', e => { const m = JSON.parse(e.message); calls.get(m.id)?.(m.result); });
  const ask = (sessionId, method, params) => new Promise(ok => { const n = ++id; calls.set(n, ok); setTimeout(ok, 20000); cdp.send('Target.sendMessageToTarget', { sessionId, message: JSON.stringify({ id: n, method, params }) }).catch(() => ok()); });
  await cdp.send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: false }); await begin(T); await greet(T); const big = args.plant === '1', small = args.plant === 'small';
  await T.f.evaluate(big => { const { land } = window.__kindling.ctx; window.__lands = []; window.__mine = []; land.on(l => { __lands.push(new WeakRef(l)); if (big) __mine.push(l); }); }, big);
  await T.f.evaluate(q => { const { app } = window.__kindling; app.opts.adaptive = false; app.setQuality(q); }, +(args.tier || 2));
  const laps = +(args.laps || 12), rows = [], MB = n => +(n / 1048576).toFixed(1), sum = o => Object.values(o).reduce((a, b) => a + b, 0), go = (cell, h) => T.f.evaluate(o => window.__kindling.ctx.bus.emit('goto', o), { cell, height_km: h, tilt: h < 5 ? .7 : 0 });
  const seek = f => T.f.evaluate(f => { const { clock } = window.__kindling.ctx; clock.pause(); clock.seek(f); }, f), last = await T.f.evaluate(() => window.__kindling.ctx.data.frames - 2), lands = await T.f.evaluate(() => window.__kindling.ctx.data.manifest.land.map(l => l.frame).slice(-4));
  const still = (ms = 60000) => T.until(() => { const { land } = window.__kindling.ctx; return land.settled && !land.reading && !land.waiting; }, null, ms);
  /** All that is held now. `known` is what the viewer's own caches say they hold, each with a limit of its own; what is left must stand still. */
  const count = async name => {
    // at one place and time, with nothing under way. The land before is given back some seconds after the next has come (land/worker.js): counted in between there are two
    await go(4360, 900); await seek(last); await wait(1500); const calm = await still(240000); await wait(9000);
    // arrays that nobody holds any more are given back by a thread of its own, which comes late on a busy machine: clean up until two counts agree, the last one counts
    const weigh = async () => { await cdp.send('HeapProfiler.collectGarbage'); for (const s of crew.keys()) await ask(s, 'HeapProfiler.collectGarbage'); await wait(1000); const h = await cdp.send('Runtime.getHeapUsage'); let work = 0; for (const s of crew.keys()) { const r = await ask(s, 'Runtime.getHeapUsage'); if (r) work += r.usedSize + (r.backingStorageSize || 0); } return [h.usedSize + (h.backingStorageSize || 0), work].map(MB); };
    const tries = [await weigh()]; for (let k = 0; k < 11; k++) { tries.push(await weigh()); const [a, b] = tries.slice(-2); if (Math.abs(a[0] - b[0]) < .5 && Math.abs(a[1] - b[1]) < .5) break; } const [inPage, work] = tries.at(-1);
    const g = await T.f.evaluate(async () => { const { ctx } = window.__kindling, { data, land, region, roads, paint } = ctx; let points = 0; for (const p of roads.byNumber) points += p.way?.n || 0;
      return { kept: __meter.kept, lands: new Set(__lands.map(r => r.deref()).filter(Boolean)).size, moments: data.stats.bytes + data.keyBytes, map: land.held, woods: region.woods, plans: region.plans, points, roads: await land.sizes(), spare: paint.spare.size }; });
    const known = { page: { moments: MB(g.moments), map: MB(g.map), woods: MB(g.woods.bytes), roads: MB(g.points * 90) }, workers: { roads: MB(Object.entries(g.roads).reduce((s, [k, [n]]) => s + n * (ENTRY[k] || 0), 0)) }, graphics: { woods: MB(g.woods.bytes) } };
    const all = { page: inPage, workers: work, graphics: MB(sum(g.kept)) }, row = { name, ...all, rest: Object.fromEntries(Object.keys(all).map(k => [k, +(all[k] - sum(known[k])).toFixed(1)])), known, lands: g.lands, plans: g.plans, calm: !!calm || await T.f.evaluate(() => { const { land } = window.__kindling.ctx; return [land.settled, !!land.reading, [...land.asked.values()].filter(t => !t.done).map(t => t.key + ' ' + t.urgency).slice(0, 6)]; }), process: rss(), tries, road: Object.fromEntries(Object.entries(g.roads).map(([k, [n]]) => [k, n])) };
    rows.push(row); console.log(name, JSON.stringify(row)); return { ...row, g };
  };
  const plant = async () => {
    if (big) await T.f.evaluate(() => { __mine.push(new Uint8Array(15e6).fill(1)); });
    if (big || small) await T.f.evaluate(n => { const gl = window.__kindling.app.renderer.getContext(), b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, n, gl.STATIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null); window.__kindling.app.renderer.resetState(); }, big ? 4e6 : 2 ** 20);
    if (small) { await T.f.evaluate(() => { __mine.push(new Uint8Array(2 ** 20).fill(1)); }); await ask([...crew.keys()][0], 'Runtime.evaluate', { expression: '(self.__mine ||= []).push(new Uint8Array(2 ** 20).fill(1)), 0' }); }
  };
  const round = async name => {
    for (const cell of [4360, 3000, 9000, 6632]) for (const h of [60, 3, .3]) { await go(cell, h); await wait(h > 10 ? 1200 : 2200); } await go(4360, 900); await wait(1500);
    // every land there ever was has to come, or none could be left behind
    for (const f of lands) { await seek(f + 1); await wait(300); await T.until(() => window.__kindling.ctx.land.settled, null, 60000); await still(30000); }
    await T.f.evaluate(() => { const { clock, data } = window.__kindling.ctx; clock.pause(); let k = 0; window.__run = setInterval(() => { clock.seek((k++ * 3) % data.frames); if (k * 3 > data.frames) clearInterval(window.__run); }, 30); }); await T.until(f => window.__kindling.ctx.clock.t > f - 6, last, 20000); await T.f.evaluate(() => clearInterval(window.__run)); await plant(); return count(name);
  };
  await still(); const first = await count('start');

  // ---- what may be held: what stands there before the first journey, and every cache as full as it may get. MB
  const own = await T.f.evaluate(() => { const { data, land, region } = window.__kindling.ctx; return { budget: data.budget, chunks: data.manifest.chunks.length, keep: land.keep, squares: region.woods.most }; });

  // ---- fill the caches on purpose, and see by their sizes that they are full
  const t0 = Date.now(), full = [], filled = (what, now, most, least = .7) => { full.push({ what, now, most, full: now >= most * least }); };
  for (let k = 0; k < own.chunks; k++) { await T.f.evaluate(k => { const { clock, data } = window.__kindling.ctx; clock.pause(); clock.seek(Math.min(data.frames - 1, k * data.perChunk + 1)); }, k); await T.until(k => window.__kindling.ctx.data.chunks.has(k), k, 8000); }
  const M = await T.f.evaluate(() => { const { data } = window.__kindling.ctx, c = [...data.chunks.values()]; return { n: c.length, all: data.stats.bytes + data.keyBytes }; }), whole = M.n === own.chunks ? M.all : own.budget;          // all of the history is here, or as much as may be
  filled('moments: parts of the history here', M.n, M.all > own.budget * .9 ? M.n : own.chunks, 1);
  // a canvas more for each size, which a level takes that needs many drawing calls (paint.js): over woods, as if every level did
  await seek(last); await go(4360, 3); await wait(3000); await still(); await T.until(() => window.__kindling.ctx.paint.levels.every(l => l.rt), null, 30000);
  for (let i = 0; i < 3; i++) { await T.until(() => !window.__kindling.ctx.paint.work, null, 10000); await T.f.evaluate(i => { const { paint } = window.__kindling.ctx, l = paint.levels[i]; paint.drop(); paint.lay(l, l.want, 0); }, i);          /* whatever was begun goes back first, or its canvas would be lost */ await wait(600); }
  await T.until(() => !window.__kindling.ctx.paint.work, null, 10000); const P = await T.f.evaluate(() => { const { paint } = window.__kindling.ctx, w = paint.levels.map(l => l.rt.width); return { spare: paint.spare.size, kinds: new Set(w.map((w, i) => w + '/' + (i ? 1 : 0))).size, bytes: w.reduce((s, w) => s + w * w * 4, 0) }; }); filled('graphics: spare canvases of the painted ground', P.spare, P.kinds, 1);
  // the plans of as many towns as there is room for, and one town so near that its workshop is set up
  const towns = await T.f.evaluate(() => { const { a } = window.__kindling.app.view, { S } = window.__kindling.ctx.data, l = []; for (let r = 0; r < a.sites.n; r++) l.push([a.sites.at(r, S.cell), a.sites.at(r, S.pop), a.sites.at(r, S.uid)]); return l.sort((x, y) => y[1] - x[1]); }); let most = 0;
  for (const [cell, , uid] of towns) { await go(cell, 3); await wait(900); await T.until(u => { const { region } = window.__kindling.ctx; return region.settled(u) && region.town(u); }, uid, 40000); const [n, room] = await T.f.evaluate(() => window.__kindling.ctx.region.plans); most = Math.max(most, n); if (n >= room) break; }
  filled('page: plans of towns', Math.min(most, first.plans[1]), first.plans[1], 1); await go(towns[0][0], .3); await wait(2500); const shop = await T.until(() => window.__kindling.ctx.workshop?.uid >= 0, null, 60000); await wait(6000); filled('page and graphics: a town from near', shop ? 1 : 0, 1, 1);
  // roads between towns that no book knows, until what is carried from land to land is as full as `trim` leaves it. Of the kinds that are carried two weigh next to nothing, legs and detours: not a megabyte together
  const CARRIED = ['trails', 'pieces']; let sizes = null, asked = 0; for (; asked < 240 && Date.now() - t0 < 15 * 60000; asked++) {
    sizes = await T.f.evaluate(() => window.__kindling.ctx.land.sizes()); if (CARRIED.every(k => sizes[k][0] >= sizes[k][1] * .7)) break;
    await T.f.evaluate(async i => { const { ctx } = window.__kindling, { seats } = await import(new URL('js/land/seats.js', document.baseURI)); const all = window.__seats ||= [...seats(ctx.data.sites).values()].filter(s => !ctx.land.now.seat(s)?.drowned), n = all.length, a = i % n, b = (a + 1 + 7 * Math.floor(i / n)) % n; if (a !== b) await Promise.race([ctx.land.way(all[a], all[b], 1), new Promise(ok => setTimeout(ok, 60000))]); }, asked);
  }
  for (const k of CARRIED) filled('workers: ' + k, sizes[k][0], sizes[k][1]);
  await round("warm 1"); const b = await round('warm 2'); filled('page: squares and trees of the map', b.known.page.map, MB(own.keep)); console.table(full); T.R.full = full; T.R.notes.push(`the caches were filled in ${Math.round((Date.now() - t0) / 60000)} minutes, with ${asked} roads`);
  const strange = Object.keys(first.g.roads).filter(k => !ENTRY[k]); T.check('every kind of road memory has its weight here (ENTRY)', !strange.length, strange.join());
  for (const f of full) T.check(`full before growth is judged, ${f.what}`, f.full, `${f.now} of ${f.most}`);

  for (let n = 1; n <= laps; n++) await round(`lap ${n}`);

  // ---- never more than all limits together, warm-up and all
  const f = first, may = {
    page: { 'before the first journey': +(f.page - f.known.page.moments - f.known.page.map - f.known.page.woods - f.known.page.roads).toFixed(1), 'moments of the history (data.js, budget)': MB(whole), 'squares and trees of the map (app.js, keep)': MB(own.keep), 'squares of the wood (region.js, MANY, a quarter each)': own.squares / 4, 'lines of roads (ways.js, MOST, 90 bytes each)': MB(350000 * 90), ...FIRST.page },
    workers: { 'before the first journey': +(f.workers - f.known.workers.roads).toFixed(1), 'all that is known of roads (roads.js, ROOM; book.js, OPEN)': MB(Object.entries(f.g.roads).reduce((s, [k, [, most]]) => s + most * (ENTRY[k] || 0), 0)), ...FIRST.workers },
    graphics: { 'before the first journey': +(f.graphics - f.known.graphics.woods).toFixed(1), 'painted ground (paint.js, each level and a spare)': MB(P.bytes * 2), 'squares of the wood': own.squares / 4, ...FIRST.graphics }
  };
  const done = rows.filter(r => /^lap/.test(r.name)), least = (k, a) => Math.min(...a.map(r => r[k])), flat = k => done.map(r => r.rest[k]); T.R.table = rows; T.R.may = may; console.log('may', JSON.stringify(may, null, 1)); T.check('the workers are counted too', crew.size >= 3, `${crew.size}`);
  for (const k of ['page', 'workers', 'graphics']) {
    const top = rows.reduce((a, b) => b[k] > a[k] ? b : a), limit = +sum(may[k]).toFixed(1); T.check(`the ${k} never hold${k === 'page' ? 's' : ''} more than every cache may`, top[k] <= limit, `at most ${top[k]} MB, ${top.name}, of ${limit}`);
    const a = least(k, done.slice(0, 3)), b = least(k, done.slice(-3)); T.check(`what the ${k} hold${k === 'page' ? 's' : ''} does not go on growing`, b <= a * (k === 'graphics' ? 1.05 : 1.1) + 1, `${a} MB after the first rounds, ${b} after round ${laps}`);
    const s = slope(flat(k)); T.check(`nor does it creep up (${k}, without the caches that know their size)`, s <= CREEP, `${s} MB a round, limit ${CREEP}`);
  }
  T.check('from afar no more plans of towns are kept than there is room for', rows.every(r => r.plans[0] <= r.plans[1]), `at most ${Math.max(...rows.map(r => r.plans[0]))} of ${rows[0].plans[1]}`);
  T.check('woods keep to a quarter of a megabyte a square', rows.every(r => r.known.page.woods <= own.squares / 4), `${Math.max(...rows.map(r => r.known.page.woods))} MB`);
  for (const [k, [n, most]] of Object.entries((await T.f.evaluate(() => window.__kindling.ctx.land.sizes())))) if (n > most) T.check(`roads: no more ${k} than there is room for`, false, `${n} of ${most}`);
  const came = await T.f.evaluate(() => __lands.length); T.check('no land is kept that is not shown', rows.at(-1).lands <= 1, `${rows.at(-1).lands} of ${came} alive, 32 MB each`);
}];
// Two wide screens: on the first there is room beside the cards, on the second hardly any
const tourOn = async T => { await begin(T); await T.until(() => document.querySelector('.welcome'), null, 8000); await T.tapOn('.welcome button', 'beginning'); T.check('the tour begins', await T.until(() => document.querySelector('.tip'), null, 6000)); await T.shot('tour'); await T.f.evaluate(() => { window.__kindling.ctx.renderer.render = () => {}; }); await wait(500); return wideHints(T); };          // from here on only the page over the planet counts, and drawing that in software on so wide a screen takes seconds a picture
RUNS.wide = [{ size: [1280, 800] }, async T => { const n = await tourOn(T); T.check('on a wide screen a card can stand beside a panel', n.shown > 0, `${n.shown} times`); T.check('two panels can be open at once there', n.pairs > 0, `${n.pairs} pairs`); }];
RUNS.narrow = [{ size: [1010, 700] }, async T => { const n = await tourOn(T); T.check('where there is no room it waits', n.hid > 0, `${n.hid} times`); }];
// A planet grown in the page. The brake holds back only the page; the simulation has a thread of its own, which runs at this machine's speed.
RUNS.grow = [{ meter: true }, async T => {
  await begin(T); await greet(T); await T.f.evaluate(() => { window.__kindling.ctx.data.send({ new: { seed: 4, causes: {} } }); });
  T.check('a new planet is simulated here', await T.until(() => window.__kindling.ctx.data.sim && window.__kindling.ctx.data.manifest?.live && window.__kindling.ctx.data.simState?.frame >= 3));
  await T.cdp.send('Emulation.setCPUThrottlingRate', { rate: +(args.brake || 4) }); const from = await T.f.evaluate(() => { __meter.tag = 'growing'; return window.__kindling.ctx.data.simState.frame; });
  await wait(30000);
  const r = await T.f.evaluate(() => { const R = __meter.rows.filter(r => r.tag === 'growing').slice(1); __meter.tag = 'end'; return { work: R.map(r => r.work), gap: R.map(r => r.gap), up: Math.max(...R.map(r => r.up)), to: window.__kindling.ctx.data.simState.frame }; });
  await T.cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });
  const w = r.work.toSorted((a, b) => a - b), at = p => +w[Math.min(w.length - 1, Math.floor(p * w.length))].toFixed(1);
  T.R.notes.push(`growing: ${r.to - from} seasons, ${w.length} pictures, script ms (wall) mid ${at(.5)}, 95% ${at(.95)}, 99% ${at(.99)}, worst ${at(1)}, over 33: ${w.filter(x => x > 33).length}, worst gap ${Math.round(Math.max(...r.gap))}, most sent ${Math.round(r.up / 1024)} KB`);
}];

(async () => {
  browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const only = (args.only || 'same,opaque,broken,nocors,sim,loss,calls').split(',');
  for (const n of only.flatMap(n => n === 'wide' ? ['wide', 'narrow'] : n)) await run(n, ...RUNS[n]);
  await browser.close();
  fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify(results, null, 1));
  let bad = 0;
  for (const [n, r] of Object.entries(results)) { bad += r.failed.length; console.log(`\n${n}: ${r.ok.length} ok, ${r.failed.length} failed`); for (const s of r.notes) console.log('  note', s); for (const s of [...new Set(r.console)].slice(0, 12)) console.log('  ' + s); }
  process.exit(bad ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });
