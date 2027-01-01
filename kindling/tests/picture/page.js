// The part of the picture exam (tools/picture_exam.js) that runs inside the viewer's page. It stops the viewer's own clock
// and drives App.frame by hand, so every picture is made at a time and a place that the exam chose; it then reads back what was
// drawn: colours, a flat mask per kind of thing (ctx.probe), depth, and the list of things. Judging happens in Node.
(() => {
  const K = window.__kindling, { ctx, app } = K, R = ctx.renderer, gl = R.getContext(), T = ctx.THREE, M = 1 / 300000, D = Math.PI / 180;
  const X = window.__exam = { last: null, poses: new Map() };
  app.stop(); let now = Math.max(performance.now(), app.lastNow || 0) + 20, quiet = false;
  const render = R.render; R.render = function (s, c) { if (!(quiet && s === ctx.scene)) return render.call(R, s, c); };
  const tick = () => new Promise(ok => setTimeout(ok, 0)), v = new T.Vector3(), w = new T.Vector3();
  const frame = ms => { now += ms; app.lastNow = now - ms; app.frame(now); };
  /** Go on, without drawing, until everything asked for is there. Returns false when that never happens. */
  X.settle = async (limit = 60000, least = 14, ms = 100) => {
    const t0 = performance.now(); app.settled = 0; quiet = true; let ok = false;
    try { for (let i = 0; performance.now() - t0 < limit; i++) { frame(ms); await tick(); if (i >= least && app.settled > 5) { ok = true; break; } } } finally { quiet = false; }
    return ok;
  };
  /** What it is still waiting for, in words. */
  X.why = () => { const q = ctx.globe?.squares, s = ctx.land && ctx.landSource || q?.source; return JSON.stringify({ not: app.layers.filter(l => !l.off && l.ready && !l.ready()).map(l => l.name), waits: !!app.landWaits, colours: app.tex.settled, squares: q && { missing: q.missing, wanted: q.wanted.size, come: q.come.length, fading: q.fading, easing: q.easing.size, tight: +q.tight.toFixed(2), held: q.held, count: q.count }, land: s && { settled: s.settled, line: s.line.length, asked: s.waiting, busy: s.crew.map(c => c.busy), roads: s.roads } }); };
  X.beat = ms => { quiet = false; frame(ms); };
  /** A step of time without drawing the planet, for looking at the panels alone. */
  X.idle = ms => { quiet = true; try { frame(ms); } finally { quiet = false; } };
  X.go = async (p, limit) => {
    if (p.hour !== undefined) { ctx.opts.sun = 'fixed'; ctx.opts.hour = p.hour; }
    if (p.overlay !== undefined) ctx.opts.overlay = p.overlay;
    if (p.quality !== undefined && ctx.opts.quality !== p.quality) app.setQuality(p.quality);
    if (p.frame !== undefined || p.lat !== undefined || p.km !== undefined || p.site !== undefined) K.go({ frame: p.frame, site: p.site, lat: p.lat, lon: p.lon, height: p.km, heading: p.heading ?? (p.lat !== undefined ? 0 : undefined), tilt: p.tilt });
    const ok = await X.settle(limit); ctx.view.time = 100; frame(0); return ok;                          // the last one draws
  };
  /** The camera as numbers, enough to work out where any point of the planet lies in the picture. */
  X.cam = () => {
    const c = ctx.camera, W = R.domElement.width, H = R.domElement.height; c.updateMatrixWorld(true);
    return { eye: ctx.view.eye.toArray(), view: c.matrixWorldInverse.toArray(), axes: c.matrixWorld.toArray(), proj: c.projectionMatrix.toArray(), inv: c.projectionMatrixInverse.toArray(), W, H, near: c.near, far: c.far,
      km: ctx.view.height_km, dist: ctx.rig.dist * 300, focus: ctx.view.focus.toArray(), mpp: 2 / c.projectionMatrix.elements[5] * ctx.rig.dist / M / H, t: ctx.view.t, land: ctx.view.land?.key };
  };
  const project = (C, x, y, z, out) => {                      // world -> pixels from the top left; out[2]: distance ahead
    x -= C.eye[0]; y -= C.eye[1]; z -= C.eye[2]; const a = C.axes, p = C.proj, X0 = a[0] * x + a[1] * y + a[2] * z, Y0 = a[4] * x + a[5] * y + a[6] * z, Z0 = a[8] * x + a[9] * y + a[10] * z;
    out[2] = -Z0; out[0] = ((p[0] * X0 + p[8] * Z0) / -Z0 * .5 + .5) * C.W; out[1] = (.5 - (p[5] * Y0 + p[9] * Z0) / -Z0 * .5) * C.H; return out;
  };
  const ray = (C, px, py, out) => {
    const x = px / C.W * 2 - 1, y = 1 - py / C.H * 2, p = C.proj, a = C.axes, X0 = (x + p[8]) / p[0], Y0 = (y + p[9]) / p[5];
    return out.set(a[0] * X0 + a[4] * Y0 - a[8], a[1] * X0 + a[5] * Y0 - a[9], a[2] * X0 + a[6] * Y0 - a[10]).normalize();
  };
  /** Where a pixel's ray meets the ground that things stand on; null in the sky. */
  const hit = (C, px, py, out) => {
    ray(C, px, py, v); const [ex, ey, ez] = C.eye, b = ex * v.x + ey * v.y + ez * v.z, ee = ex * ex + ey * ey + ez * ez; let r = ctx.surface.radius(ctx.view.focus);
    for (let i = 0; i < 8; i++) { const q = b * b - ee + r * r; if (q < 0) return null; const s = -b - Math.sqrt(q); if (s < 0) return null; out.set(ex + v.x * s, ey + v.y * s, ez + v.z * s); const n = ctx.surface.radius(w.copy(out).normalize()); if (Math.abs(n - r) < 1e-10) break; r = n; }
    return out;
  };
  const STEP = X.step = 4;
  /** For every fourth pixel, where the same spot of ground lies in the picture taken from pose A. NaN where it is out of it. */
  const grounds = new WeakMap(), leans = C => { const e = C.eye, a = C.axes, l = Math.hypot(...e); return (e[0] * a[8] + e[1] * a[9] + e[2] * a[10]) / l < .995; };
  /** Aslant, over the brow of a hill, that spot is not to be known: the hill hid it, or a metre up or down is many pixels there. So it is asked of the ground as it was drawn (depths, metres): NaN too where
   *  that puts the spot more than a pixel elsewhere, or where the older picture had something nearer in its place. */
  const unsure = (A, C, i, j, p, q) => {
    const now = grounds.get(C), old = grounds.get(A); if (!now || !old) return false; const d = now[Math.min(C.H - 1, j) * C.W + Math.min(C.W - 1, i)], a = C.axes, r = [0, 0, 0]; if (!d) return true;
    ray(C, i, j, v); const k = d * M / -(v.x * a[8] + v.y * a[9] + v.z * a[10]); project(A, C.eye[0] + v.x * k, C.eye[1] + v.y * k, C.eye[2] + v.z * k, r); if (Math.hypot(r[0] - q[0], r[1] - q[1]) > 1) return true;
    const x = Math.floor(q[0]), y = Math.floor(q[1]); let far = 0; for (let f = -1; f < 2; f++) for (let e = -1; e < 2; e++) if (x + e >= 0 && y + f >= 0 && x + e < A.W && y + f < A.H) far = Math.max(far, old[(y + f) * A.W + x + e]); return far > 0 && q[2] / M > far * 1.02 + 3;
  };
  X.warp = (A, C = X.cam()) => {
    const gw = Math.floor(C.W / STEP) + 1, gh = Math.floor(C.H / STEP) + 1, out = new Float32Array(gw * gh * 2).fill(NaN), p = new T.Vector3(), q = [0, 0, 0];
    for (let j = 0, o = 0; j < gh; j++) for (let i = 0; i < gw; i++, o += 2) { if (!hit(C, i * STEP, j * STEP, p)) continue; project(A, p.x, p.y, p.z, q); if (q[2] <= 0) continue; const e = A.eye; if (p.x * e[0] + p.y * e[1] + p.z * e[2] < p.lengthSq() || unsure(A, C, i * STEP, j * STEP, p, q)) continue; out[o] = q[0]; out[o + 1] = q[1]; }
    return out;
  };
  const read = () => { const W = R.domElement.width, H = R.domElement.height, a = new Uint8Array(W * H * 4); R.setRenderTarget(null); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, a); return a; };
  const draw = () => { R.setRenderTarget(null); render.call(R, ctx.scene, ctx.camera); };
  const pack = (a, n) => { const W = R.domElement.width, H = R.domElement.height, out = new Uint8Array(W * H * n); for (let j = 0, o = 0; j < H; j++) for (let i = 0, p = (H - 1 - j) * W * 4; i < W; i++, p += 4) for (let k = 0; k < n; k++) out[o++] = a[p + k]; return out; };
  X.colour = () => { draw(); return pack(read(), 3); };
  const P = () => ctx.probe, maskOn = k => P().mask(k);
  X.kinds = () => { const p = P(); if (!p) return null; const k = p.kinds; return typeof k === 'function' ? [...k.call(p)] : [...(k || [])]; };
  X.mask = kind => { const back = ctx.scene.background; ctx.scene.background = new T.Color(0); maskOn(kind); try { draw(); return pack(read(), 1); } finally { maskOn(null); ctx.scene.background = back; } };          // on black: the page's own grey behind the planet is no mask
  let dt = null, quad = null;
  /** Metres from the eye along the viewing axis to what was drawn, or 0 for nothing. kind: only that; null: the whole scene. */
  X.depth = kind => {
    const W = R.domElement.width, H = R.domElement.height; if (!dt || dt.width !== W || dt.height !== H) { dt?.dispose(); const t = new T.DepthTexture(W, H, T.FloatType); dt = new T.WebGLRenderTarget(W, H, { depthTexture: t, samples: 0 }); }
    if (!quad) { quad = { out: null, scene: new T.Scene(), cam: new T.Camera(), mat: new T.RawShaderMaterial({ glslVersion: T.GLSL3, uniforms: { t: { value: null } }, vertexShader: 'in vec3 position; void main() { gl_Position = vec4(position.xy * 2., 0., 1.); }', fragmentShader: 'precision highp float; uniform highp sampler2D t; out vec4 o; void main() { o = vec4(texelFetch(t, ivec2(gl_FragCoord.xy), 0).r, 0., 0., 1.); }', depthTest: false }) }; const m = new T.Mesh(new T.PlaneGeometry(1, 1), quad.mat); m.frustumCulled = false; quad.scene.add(m); }
    if (!quad.out || quad.out.width !== W || quad.out.height !== H) { quad.out?.dispose(); quad.out = new T.WebGLRenderTarget(W, H, { type: T.FloatType, format: T.RGBAFormat, depthBuffer: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter }); }
    const mats = [], a = new Float32Array(W * H * 4);
    if (kind) maskOn(kind); try {
      if (kind) ctx.scene.traverse(o => { if (o.visible && o.material && !Array.isArray(o.material) && !o.material.depthWrite) { mats.push(o.material); o.material.depthWrite = true; } });
      R.setRenderTarget(dt); R.clear(); render.call(R, ctx.scene, ctx.camera); quad.mat.uniforms.t.value = dt.depthTexture; R.setRenderTarget(quad.out); render.call(R, quad.scene, quad.cam); R.readRenderTargetPixels(quad.out, 0, 0, W, H, a);
    } finally { for (const m of mats) m.depthWrite = false; R.setRenderTarget(null); if (kind) maskOn(null); }
    const out = new Float32Array(W * H), n = ctx.camera.near, f = ctx.camera.far; for (let j = 0, o = 0; j < H; j++) for (let i = 0, p = (H - 1 - j) * W * 4; i < W; i++, p += 4) { const d = a[p]; out[o++] = d >= 1 ? 0 : n * f / (f - d * (f - n)) / M; }
    return out;
  };
  /** Of every sixth pixel: metres above sea level drawn there (NaN: nothing), as drawn, and as the ground that things stand on. */
  X.heights = (kind, every = 6) => {
    const C = X.cam(), z = X.depth(kind), gw = Math.floor(C.W / every), gh = Math.floor(C.H / every), out = new Float32Array(gw * gh * 2).fill(NaN), p = new T.Vector3();
    for (let j = 0, o = 0; j < gh; j++) for (let i = 0; i < gw; i++, o += 2) { const x = i * every, y = j * every, d = z[y * C.W + x]; if (!d) continue; ray(C, x + .5, y + .5, v); const a = C.axes, k = d * M / -(v.x * a[8] + v.y * a[9] + v.z * a[10]); p.set(C.eye[0] + v.x * k, C.eye[1] + v.y * k, C.eye[2] + v.z * k); const r = p.length(); out[o] = (r - 1) / M; out[o + 1] = (ctx.surface.radius(p.divideScalar(r)) - 1) / M; }
    return { every, gw, gh, a: out };
  };
  /** All things now drawn that lie in the picture, with where they are in it. */
  X.items = (kinds, C = X.cam()) => {
    const out = [], q = [0, 0, 0], p = P(); let left = 60000;
    for (const kind of kinds) p.items(kind, t => {
      if (left <= 0) return; const [x, y, z] = t.dir.toArray ? t.dir.toArray() : t.dir, r = ctx.surface.radius(v.set(x, y, z)) + (t.up || 0) * M, s = t.size || [0, 0, 0];
      if (x * C.eye[0] + y * C.eye[1] + z * C.eye[2] < 1) return; project(C, x * r, y * r, z * r, q); if (q[2] <= 0 || q[0] < -30 || q[1] < -30 || q[0] > C.W + 30 || q[1] > C.H + 30) return;
      const foot = [q[0], q[1]], m = C.H * C.proj[5] / 2 / (q[2] / M), h = s[1] * .45 * M; project(C, x * (r + h), y * (r + h), z * (r + h), q); left--;
      out.push({ kind, id: String(t.id), what: t.what || kind, dir: [x, y, z], up: t.up || 0, size: [s[0], s[1], s[2]], yaw: t.yaw || 0, alpha: t.alpha ?? 1, mark: !!t.mark, px: foot[0], py: foot[1], mx: q[0], my: q[1], ppm: m });
    });
    return out;
  };
  /** Pixels per metre is enough for footprints seen from above, but which way is east? Unit steps of a metre, east and south, in pixels. */
  X.compass = (C = X.cam()) => { const f = ctx.view.focus.toArray(), r = ctx.surface.radius(ctx.view.focus), l = Math.hypot(f[0], f[1]) || 1, e = l < 1e-9 ? [0, 1, 0] : [-f[1] / l, f[0] / l, 0], s = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]], at = d => { const q = [0, 0, 0], k = 10 * M; project(C, f[0] * r + d[0] * k, f[1] * r + d[1] * k, f[2] * r + d[2] * k, q); return q; }, o = at([0, 0, 0]), a = at(e), b = at(s); return { o: o.slice(0, 2), east: [(a[0] - o[0]) / 10, (a[1] - o[1]) / 10], south: [(b[0] - o[0]) / 10, (b[1] - o[1]) / 10] }; };
  /** Is there ground where there should be ground? The sky, the clouds and what falls are taken away, whatever is left empty is painted in a colour nobody uses. */
  X.holes = () => {
    const bg = ctx.scene.background, off = [], air = o => { const u = o.material?.uniforms; return u && (u.uVeil || u.uBox); };                 // layers/sky.js: the shell behind everything, clouds; rain and snow
    ctx.scene.traverse(o => { if (o.visible && air(o)) { off.push(o); o.visible = false; } }); ctx.scene.background = new T.Color(1, 0, 1);
    try { draw(); return pack(read(), 3); } finally { ctx.scene.background = bg; for (const o of off) o.visible = true; }
  };
  /** Move the camera by a fraction of a pixel and draw again. */
  X.nudge = part => { const c = ctx.camera, W = R.domElement.width, H = R.domElement.height, old = c.projectionMatrix.clone(), e = c.projectionMatrix.elements; e[8] += part * 2 / W; e[9] += part * 2 / H; draw(); const a = pack(read(), 3); c.projectionMatrix.copy(old); return a; };
  X.spot = (px, py) => { const p = new T.Vector3(); return hit(X.cam(), px, py, p) ? p.normalize().toArray() : null; };
  /** Everything one picture needs, sent to the exam's own server as raw bytes. */
  X.take = async o => {
    const C = X.cam(), parts = [], head = { cam: C, parts: [], compass: X.compass(C), K: P()?.K?.() }, add = (name, a, extra) => { head.parts.push({ name, type: a.constructor.name, length: a.length, ...extra }); parts.push(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)); };
    if (o.colour !== false) add('colour', X.colour());
    for (const k of o.masks || []) add(k, X.mask(k));
    if ((o.keep || o.warps) && leans(C)) grounds.set(C, X.depth('sea'));
    for (const [name, id] of Object.entries(o.warps || {})) { const A = X.poses.get(id); if (A) add('warp:' + name, X.warp(A, C)); }
    for (const k of o.heights || []) { const h = X.heights(k === 'all' ? null : k); add('heights:' + k, h.a, { gw: h.gw, gh: h.gh, every: h.every }); }
    if (o.nudge) add('nudge', X.nudge(o.nudge)); if (o.holes) add('holes', X.holes());
    if (o.items) head.items = X.items(o.items, C);
    if (o.keep) { X.poses.set(o.keep, C); if (X.poses.size > 60) X.poses.delete(X.poses.keys().next().value); }
    await fetch('/put', { method: 'POST', body: new Blob([JSON.stringify(head), '\n', ...padded(parts)]) });
  };
  const padded = parts => parts;
})();
// ---- asked for by single jobs ----
(() => {
  const { ctx, app } = window.__kindling, X = window.__exam, T = ctx.THREE, v = new T.Vector3();
  /** Pixels of directions on the ground, in the present picture; null when out of sight. */
  X.pixels = dirs => { const C = X.cam(), m = ctx.camera.matrixWorldInverse, p = ctx.camera.projectionMatrix; return dirs.map(d => { const r = ctx.surface.radius(v.set(...d).normalize()); v.multiplyScalar(r); if (v.dot(ctx.view.eye) < r * r) return null; const E = C.eye, x = v.x - E[0], y = v.y - E[1], z = v.z - E[2], a = C.axes, q = C.proj, A = a[0] * x + a[1] * y + a[2] * z, B = a[4] * x + a[5] * y + a[6] * z, Z = a[8] * x + a[9] * y + a[10] * z; if (Z >= 0) return null; return [((q[0] * A + q[8] * Z) / -Z * .5 + .5) * C.W, (.5 - (q[5] * B + q[9] * Z) / -Z * .5) * C.H]; }); };
  /** World points (with ground height) under pixels. */
  X.points = list => list.map(([x, y]) => { const d = X.spot(x + .5, y + .5); if (!d) return null; const r = ctx.surface.radius(v.set(...d)); return { x: d[0] * r, y: d[1] * r, z: d[2] * r }; });
  X.focus = () => { const f = ctx.view.focus; return { lat: Math.asin(f.z / f.length()) * 180 / Math.PI, lon: Math.atan2(f.y, f.x) * 180 / Math.PI }; };
  X.home = (uid, frame) => { const d = new T.Vector3(); return ctx.home(uid, d) ? { lat: Math.asin(d.z) * 180 / Math.PI, lon: Math.atan2(d.y, d.x) * 180 / Math.PI } : null; };
  /** One step of the viewer's own clock with drawing, for real touches. */
  X.step1 = (ms = 33) => X.beat(ms);
  /** Pixels of pairs of points either side of a cube edge near direction d, and of lines beside it. */
  X.edge = (d, half = 1.6) => {
    const a = d.map(Math.abs), o = [0, 1, 2].sort((p, q) => a[q] - a[p]), i = o[0], j = o[1], k = o[2], n = [0, 0, 0], e = [0, 0, 0], t = [0, 0, 0]; n[i] = Math.sign(d[i]) / Math.SQRT2; n[j] = -Math.sign(d[j]) / Math.SQRT2; e[i] = Math.sign(d[i]) / Math.SQRT2; e[j] = Math.sign(d[j]) / Math.SQRT2; t[k] = 1;
    const u = X.cam().mpp / 3e5, at = Math.atan2(d[k], Math.hypot(d[i], d[j])), line = off => { const l = []; for (let s = -260; s <= 260; s += 2) { const w = at + s * u, c = Math.cos(w), z = Math.sin(w), p = q => [0, 1, 2].map(m => e[m] * c + t[m] * z + n[m] * q * u), P = X.pixels([p(off - half), p(off + half)]); if (P[0] && P[1]) l.push(P); } return l; };
    return { on: line(0), beside: [-60, -40, -25, -14, 14, 25, 40, 60].map(line) };
  };
  /** Rain, snowfall and clouds wander about, so pictures that are laid over each other are taken without them. */
  X.weather = on => { ctx.opts.clouds = on; };
  X.send = a => ctx.data.send(a);
})();
