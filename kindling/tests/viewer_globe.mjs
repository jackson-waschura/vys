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
  await page.waitForFunction(() => window.__kindling.ready(), null, { timeout: 50000 });
  Object.assign(out, await page.evaluate(async () => {
    const { ctx, app } = window.__kindling, r = ctx.renderer, gl = r.getContext(), L = app.layers.find(l => l.name === 'globe'), { grid, view } = ctx, o = {};
    // 1. every recorded cell must be on the right side of the sea level in the finer, invented coast
    const mesh = ctx.scene.children.find(c => c.material?.uniforms?.uGeo), t = mesh.material.uniforms.uGeo.value, res = t.image.width, n = grid.n;
    const fb = gl.createFramebuffer(), px = new Float32Array(res * res * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    let wrong = 0, err = 0, land = 0;
    const face = [];
    for (let f = 0; f < 6; f++) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, r.properties.get(t).__webglTexture, 0, f);
      gl.readPixels(0, 0, res, res, gl.RGBA, gl.FLOAT, px);
      face.push(px.slice());
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const h = view.land.height[(f * n + j) * n + i], x = Math.floor((i + .5) / n * (res - 12) + 6), y = Math.floor((j + .5) / n * (res - 12) + 6), g = px[(y * res + x) * 4] * 1000;
        if ((h > 0) !== (g > 0)) wrong++;
        if (h > 0) { land++; err += Math.abs(g - h); }
      }
    }
    o.cells = grid.C; o.wrongSide = wrong; o.meanHeightError = err / land;
    // 2. both sides of the edge between faces 0 and 2 hold the same heights
    let seam = 0;
    const at = (f, u, v) => { const x = u * (res - 12) + 6 - .5, y = v * (res - 12) + 6 - .5, i = Math.floor(x), j = Math.floor(y), s = x - i, w = y - j, p = (a, b) => face[f][(b * res + a) * 4];
      return (p(i, j) * (1 - s) + p(i + 1, j) * s) * (1 - w) + (p(i, j + 1) * (1 - s) + p(i + 1, j + 1) * s) * w; };
    for (let k = 1; k < 200; k++) seam = Math.max(seam, Math.abs(at(0, 1, k / 200) - at(2, 0, k / 200)) * 1000);
    o.seamMetres = seam;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(fb); r.resetState();
    // 3. patches stay few at every height
    o.patches = {};
    for (const km of [900, 100, 10, 1, .3]) { window.__kindling.go({ height: km }); ctx.rig.update(.016); L.update(view, .016); o.patches[km] = ctx.globe.stats.patches; }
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
