// Draws the globe in headless Chromium and checks what a screenshot cannot show. Run by test_viewer_globe.py:
//   node viewer_globe.mjs <recording folder>   prints one JSON object
import http from 'http'; import fs from 'fs'; import path from 'path'; import { createRequire } from 'module';
const { chromium } = createRequire(import.meta.url)('playwright');
const root = path.resolve(import.meta.dirname, '..'), rec = path.resolve(process.argv[2]);
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const server = http.createServer((q, r) => {
  const p = decodeURIComponent(new URL(q.url, 'http://x').pathname), f = p.startsWith('/rec/') ? path.join(rec, p.slice(5)) : path.join(root, p);
  if (!fs.existsSync(f) || fs.statSync(f).isDirectory()) { r.writeHead(404); r.end(); return; }
  r.writeHead(200, { 'content-type': TYPES[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r);
});
await new Promise(ok => server.listen(0, '127.0.0.1', ok));
const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const out = { errors: [] };
try {
  const page = await browser.newPage({ viewport: { width: 220, height: 200 } });
  page.on('console', m => { if (m.type() === 'error' && !/404/.test(m.text())) out.errors.push(m.text().slice(0, 600)); });
  page.on('pageerror', e => out.errors.push(e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/viewer/index.html?shot=1&bare=1&dpr=1&quality=0&rec=/rec/&without=flows,region,machines,people,timeline,stream,inspector,god,setup`);
  await page.waitForFunction(() => window.__kindling.ready(), null, { timeout: 85000 });
  out.began = Math.round(performance.now()) / 1000; Object.assign(out, await page.evaluate(async () => {
    const { ctx, app } = window.__kindling, r = ctx.renderer, gl = r.getContext(), L = app.layers.find(l => l.name === 'globe'), { grid, view } = ctx, o = {}, S = ctx.globe.squares;
    const settle = async (height, x = null) => { window.__kindling.go({ height, ...(x || {}) }); for (let i = 0; i < 600; i++) { ctx.rig.update(.016); L.update(view, .016); if (i > 2 && L.ready()) return true; await new Promise(k => setTimeout(k, 20)); } return false; };
    // 1. every recorded cell is on its side of the shore
    let wrong = 0; const X = grid.xyz, h = view.land.height; for (let c = 0; c < grid.C; c++) { const u = ctx.land.now.height(X[c * 3], X[c * 3 + 1], X[c * 3 + 2]); if ((h[c] > 0) !== (u > 0) && Math.abs(h[c]) > 1) wrong++; } o.cells = grid.C; o.wrongSide = wrong;
    // 1b. the drawn shore is where the land has it, in steps between points, and two squares side by side agree on it
    { const { shoreline, N } = await import('./js/layers/squares.js'), { dirs, faceCoords } = await import('./js/grid.js'), now = ctx.land.now, m = N + 3, d = [0, 0, 0], e = {}, far = []; o.shoreSeam = 0;
      for (const level of [3, 5, 7]) { const L = 2 ** level, step = 2 / L / N, inland = 2 * grid.n / L / N; let some = 0;
        for (let tr = 0; tr < 600 && some < 6; tr++) { const c = (tr * 7919) % grid.C; if (h[c] > 0 === h[grid.nbr[c * 4]] > 0) continue; const { f, a, b } = faceCoords(X[c * 3], X[c * 3 + 1], X[c * 3 + 2]), i = Math.floor((a + 1) / 2 * L), j = Math.floor((b + 1) / 2 * L), q = now.tile(f, level, i, j, N), w = (v, u, t = q) => shoreline(t.h, t.coast, v * m + u, inland); some++;
          if (i + 1 < L) { const t = now.tile(f, level, i + 1, j, N); for (let v = 1; v <= N + 1; v++) o.shoreSeam = Math.max(o.shoreSeam, Math.abs(w(v, N + 1) - w(v, 1, t))); }
          for (let v = 1; v <= N; v++) for (let u = 1; u <= N; u++) { const g = v * m + u; if (q.h[g] < 0 === q.h[g + 1] < 0) continue; let lo = 0, hi = 1; for (let k = 0; k < 12; k++) { const t = (lo + hi) / 2; dirs(f, -1 + i * 2 / L + (u - 1 + t) * step, -1 + j * 2 / L + (v - 1) * step, d); if (now.look(d[0], d[1], d[2], q.scale, null, e) < 0 === q.h[g] < 0) lo = t; else hi = t; } const A = w(v, u), B = w(v, u + 1); far.push(Math.abs(A / (A - B) - lo)); } } }
      o.shores = far.length; o.shoreOff = far.reduce((x, y) => x + y, 0) / far.length; }
    // 2. no holes: over a glaring background, looking straight down, no pixel of it may shine through; and squares stay few
    const hidden = ctx.scene.children.filter(c => c.visible && c.name !== 'ground' && c.name !== 'rivers'), W = gl.drawingBufferWidth, H = gl.drawingBufferHeight, px = new Uint8Array(W * H * 4); o.patches = {}; o.holes = {}; o.calm = {}; o.rivers = {}; o.off = 0; let land = 0; for (let c = 0; c < grid.C; c++) if (h[c] > h[land]) land = c;
    const at = { cell: land }; let segs = 0;
    for (const height of [900, 100, 20, 4, .5]) {
      o.calm[height] = await settle(height, at); hidden.forEach(c => c.visible = false); r.setClearColor(0xff00ff, 1); r.setRenderTarget(null); r.clear(); r.render(ctx.scene, ctx.camera); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
      let n = 0; for (let y = H * .3 | 0; y < H * .7; y++) for (let x = W * .3 | 0; x < W * .7; x++) { const p = (y * W + x) * 4; if (px[p] > 200 && px[p + 1] < 60 && px[p + 2] > 200) n++; } o.holes[height] = n; hidden.forEach(c => c.visible = true); o.patches[height] = ctx.globe.stats.patches; o.rivers[height] = S.segs;
      // 3. the ground as told is the ground of the land, to what can be made out from there; rivers lie on it
      const e = ctx.rig.focus, l = Math.hypot(e.x, e.y, e.z), told = ctx.globe.up(e.x / l, e.y / l, e.z / l), true_ = Math.max(0, ctx.surface.metres({ x: e.x / l, y: e.y / l, z: e.z / l })); (o.told ||= []).push([height, Math.round(told), Math.round(true_)]); o.off = Math.max(o.off, Math.abs(told - true_) / (30 + height * 6));
    }
    // 4. overlays and quality changes at run time
    for (const v of ['heat', 'water', 'goods', 'folk', 'power', ['heat', 'goods'], null]) { ctx.opts.overlay = v; L.update(view, .016); r.render(ctx.scene, ctx.camera); }
    app.setQuality(1); app.setQuality(0);
    r.render(ctx.scene, ctx.camera);
    o.glError = gl.getError();
    // 5. nothing is left behind
    const before = r.info.memory.textures;
    for (const name of ['globe', 'sky']) app.layers.find(l => l.name === name).dispose();
    o.textures = [before, r.info.memory.textures]; o.meshes = ctx.scene.children.filter(c => c.isMesh && c.visible).length;
    app.layers.length = 0;
    return o;
  }));
} catch (e) { out.errors.push(e.message); } finally { await browser.close(); server.close(); }
console.log(JSON.stringify(out));
