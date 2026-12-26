// Screenshot of the viewer in headless Chromium (software rendering: slow, and says nothing about real frame rates).
//
//   node tools/shot.js <recording folder> <out.png> [--frame N] [--cell C | --site UID | --lat --lon] [--height KM]
//        [--heading DEG] [--tilt DEG] [--hour 0..24] [--size 900x600] [--mobile] [--dpr 1] [--quality 0..3]
//        [--bare] [--without a,b] [--wait MS] [--eval "js, with ctx in scope"] [--select kind:id] [--timeout S]
//   Several shots from one browser (much faster): --shots shots.json, an array of {out, frame, cell, height, eval, ...}.
//
// The recording is a folder on disk (runs/fake) or an http(s) address. Console errors are printed; exit code 1 if
// the viewer never became ready.
const http = require('http'), fs = require('fs'), path = require('path');
const { chromium } = require('playwright');
const root = path.resolve(__dirname, '..');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png' };

const args = { _: [] };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  if (!a.startsWith('--')) { args._.push(a); continue; }
  const next = process.argv[i + 1];
  args[a.slice(2)] = next === undefined || next.startsWith('--') ? true : process.argv[++i];
}

function serve(dirs) {
  return new Promise(ok => {
    const s = http.createServer((q, r) => {
      const p = decodeURIComponent(new URL(q.url, 'http://x').pathname), [, top] = p.split('/');
      const base = dirs[top], file = base && path.join(base, p.slice(top.length + 2));
      if (!file || !file.startsWith(base) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { r.writeHead(404); r.end(); return; }
      r.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream', 'cache-control': 'no-store' });
      fs.createReadStream(file).pipe(r);
    }).listen(0, '127.0.0.1', () => ok(s));
  });
}

async function main() {
  let [rec, out] = args._;
  const shots = args.shots ? JSON.parse(fs.readFileSync(args.shots, 'utf8')) : [{ ...args, out }];
  if (!rec || !shots[0].out) { console.error('usage: node tools/shot.js <recording folder> <out.png> [options], see the top of the file'); process.exit(2); }
  const remote = /^https?:/.test(rec);
  const server = await serve({ viewer: path.join(root, 'viewer'), rec: remote ? '' : path.resolve(rec) });
  const [w, h] = (args.size || (args.mobile ? '390x844' : '900x600')).split('x').map(Number);
  const q = new URLSearchParams({ shot: 1, rec: remote ? rec : '/rec/', dpr: args.dpr || 1 });
  const first = shots[0];
  for (const k of ['frame', 'hour', 'quality', 'without', 'live']) if (args[k] ?? first[k]) q.set(k, args[k] ?? first[k]);
  if (args.bare) q.set('bare', 1);
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  let code = 0;
  try {
    const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: +(args.dpr || 1), hasTouch: !!args.mobile, isMobile: !!args.mobile });
    page.on('console', m => { if (['error', 'warning'].includes(m.type()) && !/GPU stall|status of 404/.test(m.text())) console.log(`[${m.type()}] ${m.text().slice(0, 1500)}`); });
    page.on('pageerror', e => console.log('[page error]', e.stack || e.message));
    await page.goto(`http://127.0.0.1:${server.address().port}/viewer/index.html?${q}`);
    const limit = (args.timeout || 90) * 1000;
    const wait = async () => {
      try { await page.waitForFunction(() => window.__kindling.ready() || window.__kindling.error, null, { timeout: limit, polling: 100 }); }
      catch { console.log('not ready:', await page.evaluate(() => { const a = window.__kindling.app; return a ? JSON.stringify({ loaded: a.loaded, exact: a.view?.exact, tex: a.tex?.settled, frames: a.frames, waiting: a.layers.filter(l => l.ready && !l.ready()).map(l => l.name) }) : 'app never started'; })); code = 1; }
      const err = await page.evaluate(() => window.__kindling.error);
      if (err) { console.log('viewer says:', err); code = 1; }
    };
    await wait();
    for (const s of shots) {
      const go = {};
      for (const k of ['frame', 'cell', 'site', 'lat', 'lon', 'height', 'heading', 'tilt']) if (s[k] !== undefined) go[k] = +s[k];
      await page.evaluate(([go, sel, hour]) => {
        const k = window.__kindling;
        if (!k.go) return;
        if (hour !== undefined) { k.app.opts.sun = 'fixed'; k.app.opts.hour = +hour; }
        k.go(go);
        if (sel) { const [kind, id] = sel.split(':'); k.ctx.bus.emit('select', { kind, id: isNaN(id) ? id : +id }); }
      }, [go, s.select, s.hour]);
      if (s.eval) await page.evaluate(`(async (ctx) => { ${s.eval} })(window.__kindling.ctx)`);
      await wait();
      if (s.wait) await page.waitForTimeout(+s.wait);
      fs.mkdirSync(path.dirname(path.resolve(s.out)), { recursive: true });
      await page.screenshot({ path: s.out });
      const info = await page.evaluate(() => { const k = window.__kindling, r = k.app?.renderer.info.render; return k.app ? `${r.calls} draw calls, ${r.triangles} triangles, height ${k.app.view.height_km.toPrecision(3)} km, layers: ${k.app.layers.filter(l => !l.off).map(l => l.name).join(' ')}` : ''; });
      console.log(`${s.out}: ${info}`);
    }
  } finally { await browser.close(); server.close(); }
  process.exit(code);
}
main().catch(e => { console.error(e); process.exit(1); });
