// More flaws found by eye in the ground, the sky and the peoples' colours. For the form see flaws-ui.js; the first ones: flaws-globe.js.
const lum = (a, o) => .3 * a[o] + .59 * a[o + 1] + .11 * a[o + 2];
const field = p => { const { W, H, a } = p, v = new Float32Array(W * H); for (let i = 0; i < v.length; i++) v[i] = lum(a, i * 3); return { W, H, a: v }; };
/** Mean over (2r + 1)^2 points. */
function box({ W, H, a }, r) {
  const t = new Float32Array(W * H), o = new Float32Array(W * H), n = 2 * r + 1;
  for (let y = 0; y < H; y++) { let s = 0; for (let x = -r; x < W + r; x++) { s += a[y * W + Math.min(W - 1, Math.max(0, x + 0))] - 0; if (x >= n - r) s -= a[y * W + Math.max(0, x - n)]; if (x >= r) t[y * W + x - r] = s / n; } }
  for (let x = 0; x < W; x++) { let s = 0; for (let y = -r; y < H + r; y++) { s += t[Math.min(H - 1, Math.max(0, y)) * W + x]; if (y >= n - r) s -= t[Math.max(0, y - n) * W + x]; if (y >= r) o[(y - r) * W + x] = s / n; } }
  return { W, H, a: o };
}
/** How strong the grain between r1 and r2 px is where `inside`: the root of the mean square. */
function grain(v, r1, r2, inside) { const p = r1 ? box(v, r1) : v, q = box(v, r2), { W, H } = v; let s = 0, n = 0; for (let y = 30; y < H - 30; y++) for (let x = 30; x < W - 30; x++) { const i = y * W + x; if (inside && !inside(i, x, y)) continue; s += (p.a[i] - q.a[i]) ** 2; n++; } return n > 400 ? Math.sqrt(s / n) : NaN; }
const plain = async (B, o, take = {}) => { await B.go({ overlay: null, tilt: 0, heading: 0, hour: 15, ...o }); await B.call('weather', false); await B.go({ km: o.km }); const s = await B.take({ masks: [], ...take }); await B.call('weather', true); return s; };

/** A wood from above is a cloth until its trees can be told apart: nothing in it as large as a hundred metres is lit like a crown. */
async function lumps(B, R, { C }) {
  for (const quality of [0, 2]) for (const km of [28, 20, 16]) { const s = await plain(B, { frame: 370, site: 2, km, quality }, { masks: ['wood'] }), v = field(s.colour), w = box(field({ W: s.cam.W, H: s.cam.H, a: Uint8Array.from({ length: s.masks.wood.a.length * 3 }, (_, i) => s.masks.wood.a[i / 3 | 0]) }), 9), g = grain(v, 0, 1, i => w.a[i] > 240);
    R.add(C.F('no lumps in the woods', 3, g, 4.5, 'of 255', `inside the woods round Brashiog what is some 3 px wide, 60 m and more, stands out by ${g.toFixed(1)}; the crowns of real trees are too small to be seen from there`), `${km} km, quality ${quality}`, () => [s.colour]); }
  await B.go({ quality: 0 });
}
/** Single pixels that have nothing to do with their neighbours, at the edges of woods. */
async function squares(B, R, { C }) {
  for (const [site, km] of [[15, 12], [9, 12], [2, 12]]) { const s = await plain(B, { frame: 370, site, km, hour: 14 }), { a } = s.colour, { W, H } = s.colour; let n = 0;
    for (let y = 40; y < H - 40; y++) for (let x = 6; x < W - 6; x++) { const o = (y * W + x) * 3, l = lum(a, o), near = [-3, 3, -W * 3, W * 3, -W * 3 - 3, W * 3 + 3, W * 3 - 3, 3 - W * 3].map(e => lum(a, o + e)); if (l < Math.min(...near) - 9 || l > Math.max(...near) + 9) n++; }
    R.add(C.F('no loose pixels at the edge of a wood', 3, n / (W * H) * 1000, 1.2, 'in a thousand', `${n} pixels stand alone, 9 and more of 255 from all eight neighbours`), `site ${site}, ${km} km`, () => [s.colour]); }
}
/** The ends of the axis: something that says where one is and how high. */
async function axis(B, R, { C }) {
  for (const [lat, km, tilt] of [[90, 60, 0], [90, .6, 0], [90, .6, 55], [-90, .6, 0]]) { const s = await plain(B, { frame: 370, lat, lon: 10, km, tilt, hour: 13 }), v = field(s.colour), b = box(v, 6), d = await B.page.evaluate(up => { const o = []; const r = .07 * window.__kindling.ctx.view.height_km / 300, k = 10 ** (Math.round(Math.log10(r * 300000) * 2) / 2) / 300000; for (let i = 0; i < 240; i++) { const t = i / 240 * 6.2832; o.push([Math.sin(k) * Math.cos(t), Math.sin(k) * Math.sin(t), up * Math.cos(k)]); } return window.__exam.pixels(o); }, Math.sign(lat));
    let t = 0, n = 0; for (const p of d) { if (!p || p[0] < 9 || p[1] < 9 || p[0] > v.W - 9 || p[1] > v.H - 9) continue; let m = 0; for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) { const i = (Math.round(p[1]) + y) * v.W + Math.round(p[0]) + x; m = Math.max(m, (v.a[i] - b.a[i]) * (b.a[i] > 107 ? -1 : 1)); } t += m; n++; } t /= Math.max(1, n);
    R.add(C.F('a mark at the end of the axis', 6, n > 60 ? 9 / t : 9, 1, 'x too faint', `a ring round the pole stands out by ${t.toFixed(1)} of 255 along ${n} points`), `${lat}, ${km} km, tilt ${tilt}`, () => [s.colour]); }
}
/** Across an edge of the cube the grain of the ground goes on: as strong on the edge as beside it. */
async function seam(B, R, { C }) {
  const D = Math.PI / 180; for (const [lat, lon] of [[35.264, 45], [0, 45], [-20, -45]]) for (const km of [.33, .12]) { const s = await plain(B, { frame: 370, lat, lon, km, hour: 11 }), v = field(s.colour), P = await B.page.evaluate(([lat, lon, km]) => { const o = [], D = Math.PI / 180; for (let i = -40; i <= 40; i++) { const f = (lat + i / 40 * km / 300 * 57.3 * .33) * D; o.push([Math.cos(f) * Math.cos(lon * D), Math.cos(f) * Math.sin(lon * D), Math.sin(f)]); } return window.__exam.pixels(o).filter(Boolean); }, [lat, lon, km]);
    const land = await B.take({ masks: ['sea'] }); if (land.masks.sea.a.reduce((p, q) => p + q, 0) / land.masks.sea.a.length > 60) continue; const q = box(v, 3), e = (p, dx) => { let t = 0, n = 0; for (let x = -2; x <= 2; x++) { const X = Math.round(p[0] + dx + x), Y = Math.round(p[1]); if (X < 4 || Y < 4 || X > v.W - 4 || Y > v.H - 4) continue; t += (v.a[Y * v.W + X] - q.a[Y * v.W + X]) ** 2; n++; } return n ? t / n : 0; }, sum = dx => P.reduce((t, p) => t + e(p, dx), 0), on = Math.sqrt(sum(0)), off = Math.sqrt((sum(-22) + sum(22) + sum(-40) + sum(40)) / 4);
    R.add(C.F('no seam where two sides of the cube meet', 6, Math.max(off / on, on / off), 1.7, 'x', `grain on the edge ${on.toFixed(0)}, beside it ${off.toFixed(0)}`), `${lat}, ${lon}, ${km} km`, () => [s.colour]); }
}
/** The same ground keeps its colour on the way down, and not only from one step to the next. */
async function drift(B, R, { C }) {
  const marks = v => B.page.evaluate(v => { window.__kindling.ctx.opts.marks = v; }, v); await marks(false);          // and a little beside the town: its mark is no ground
  for (const [name, o] of [['Brashiog', { frame: 370, site: 2 }], ['the south', { frame: 370, lat: -19.685, lon: 179.0625 }]]) { let first = null; for (const km of [700, 420, 268, 172, 110, 70]) { const s = await plain(B, { ...o, km, hour: 11 }), { W, H, a } = s.colour, k = Math.round(100 * 70 / km), m = [0, 0, 0], f = await B.call('focus').then(f => ({ lat: f.lat - 2, lon: f.lon })), D = Math.PI / 180, [q] = await B.call('pixels', [[Math.cos(f.lat * D) * Math.cos(f.lon * D), Math.cos(f.lat * D) * Math.sin(f.lon * D), Math.sin(f.lat * D)]]); let n = 0; for (let y = -k; y <= k; y++) for (let x = -k; x <= k; x++) { const i = (Math.round(q[1]) + y) * W + Math.round(q[0]) + x; for (let c = 0; c < 3; c++) m[c] += a[i * 3 + c]; n++; }
    const c = m.map(v => v / n); if (!first) { first = c; continue; } const d = Math.hypot(...c.map((v, i) => v - first[i])) / 1.732; R.add(C.F('land keeps its colour from orbit down', 3, d, 14, 'of 255', `the mean colour of the country round ${name} is ${c.map(v => v.toFixed(0))}, from 700 km ${first.map(v => v.toFixed(0))}`), `${name}, ${km} km`, () => [s.colour]); } }
  await marks(true);
}
/** One river is one water: along a stretch within one picture its colour is about the same, near the rim of the picture as in the middle. */
async function water(B, R, { C }) {
  for (const site of [87]) for (const km of [6, 2.4, .8]) { const s = await plain(B, { frame: 399, site, km, hour: 11 }, { masks: ['river'] }), { W, H, a } = s.colour, m = box({ W, H, a: Float32Array.from(s.masks.river.a) }, 1).a, v = []; for (let y = 12; y < H - 12; y++) for (let x = 12; x < W - 12; x++) { const i = y * W + x; if (m[i] > 252) v.push([x, y, lum(a, i * 3)]); } if (v.length < 60) continue;
    const wide = k => Math.max(...v.map(p => p[k])) - Math.min(...v.map(p => p[k])), ways = wide(0) > 2 * wide(1) ? [0] : wide(1) > 2 * wide(0) ? [1] : [0, 1];          // along it: across it the shallows are lighter than the deep
    let worst = 0; for (const k of ways) { const l = v.slice().sort((p, q) => p[k] - q[k]), n = Math.max(20, l.length / 8 | 0), t = []; for (let i = 0; i + n <= l.length; i += n) t.push(l.slice(i, i + n).map(p => p[2]).sort((p, q) => p - q)[n >> 1]); worst = Math.max(worst, Math.max(...t) - Math.min(...t)); }
    R.add(C.F('one river, one water', 3, worst, 22, 'of 255', `from one end of the picture to the other the river changes by ${worst.toFixed(0)}`), `site ${site}, ${km} km`, () => [s.colour]); }
}
/** What the peoples' ink alone does to the picture: with it and without. */
/** The greatest of each point's neighbours within r along one way (step 1: a row, step W: a column). */
const most = (d, W, H, r, step) => { const o = new Float32Array(W * H), n = step === 1 ? W : H; for (let i = 0; i < o.length; i++) { const x = step === 1 ? i % W : i / W | 0; let m = 0; for (let k = -Math.min(r, x); k <= Math.min(r, n - 1 - x); k++) m = Math.max(m, d[i + k * step]); o[i] = m; } return o; };
const inked = async (B, o) => { const on = await plain(B, { hour: 11, ...o }, { masks: ['sea'] }), hide = v => B.page.evaluate(v => { const m = window.__kindling.ctx.scene.getObjectByName('ground'); m.onBeforeRender = v ? () => { m.material.uniforms.uHaveDye.value = 0; m.material.uniformsNeedUpdate = true; } : () => {}; }, v); await hide(true); const off = await plain(B, { hour: 11, ...o }); await hide(false); const d = new Float32Array(on.colour.W * on.colour.H); for (let i = 0; i < d.length; i++) d[i] = Math.max(...[0, 1, 2].map(k => Math.abs(on.colour.a[i * 3 + k] - off.colour.a[i * 3 + k]))); return { on, d, sea: on.masks.sea.a, W: on.colour.W, H: on.colour.H }; };
async function borders(B, R, { C }) {
  for (const o of [{ frame: 370, site: 2, km: 215 }, { frame: 370, site: 2, km: 110 }]) { const { on, d, sea } = await inked(B, o); let n = 0; for (let i = 0; i < d.length; i++) if (sea[i] > 250 && d[i] > 5) n++; R.add(C.F('no border out at sea', 3, n, 20, 'px', `${n} px of open water carry a people's ink`), `Brashiog, ${o.km} km`, () => [on.colour]); }
  for (const o of [{ frame: 370, lat: 30.7, lon: -149.1, km: 110 }, { frame: 370, lat: 30.7, lon: -149.1, km: 215 }, { frame: 370, site: 2, km: 215 }]) { const { on, d, W, H } = await inked(B, o), l = new Uint8Array(W * H), soft = box({ W, H, a: d }, 4).a; { const pen = new Uint8Array(W * H), top = most(most(d, W, H, 8, 1), W, H, 8, W); for (let i = 0; i < l.length; i++) pen[i] = d[i] - soft[i] > 5 && d[i] > .72 * top[i] ? 1 : 0; const fat = most(most(pen, W, H, 1, 1), W, H, 1, W); for (let i = 0; i < l.length; i++) l[i] = fat[i]; }          // the pen line alone, its dashes joined, and not the inner edge of the band of colour along it; closed rings of it smaller than a town's own land say nothing
    const seen = new Uint8Array(W * H); let rings = 0; const where = []; for (let i = 0; i < l.length; i++) { if (seen[i] || l[i]) continue; const st = [i]; seen[i] = 1; const first = i; let n = 0, rim = false; while (st.length) { const k = st.pop(), x = k % W, y = k / W | 0; n++; if (!x || !y || x === W - 1 || y === H - 1) { rim = true; continue; } for (const e of [1, -1, W, -W]) if (!seen[k + e] && !l[k + e]) { seen[k + e] = 1; st.push(k + e); } } const km = n * (on.cam.mpp / 1000) ** 2; if (!rim && n > 25 && km < 40) { rings++; if (where.length < 6) where.push(`${first % W},${first / W | 0}: ${n} px`); } }
    R.add(C.F('no specks and holes in the borders', 3, rings, 0, 'rings', `${rings} rings round less than 40 km2 ${where.join("; ")}`), `${o.lat ?? 'Brashiog'}, ${o.km} km`, () => [on.colour]);
    // its corners: along the line the direction over 16 px and over the next 16 px
    const whole = box({ W, H, a: Float32Array.from(l) }, 3).a; let sharp = 0, all = 0; const on_ = (x, y) => x > 0 && y > 0 && x < W && y < H && whole[y * W + x] > .25;          // the line has dashes and dots: they count as one line
    for (let y = 18; y < H - 18; y += 3) for (let x = 18; x < W - 18; x += 3) { if (!on_(x, y)) continue; const hit = []; for (let t = 0; t < 48; t++) { const u = t / 48 * 6.2832; if (on_(Math.round(x + Math.cos(u) * 16), Math.round(y + Math.sin(u) * 16))) hit.push(u); } const g = []; for (const u of hit) { const q = g[g.length - 1]; if (q && u - q[1] < .2) q[1] = u; else g.push([u, u]); } if (g.length > 1 && g[0][0] + 6.2832 - g[g.length - 1][1] < .2) { g[0][0] = g.pop()[0] - 6.2832; } if (g.length !== 2) continue; const m = g.map(q => (q[0] + q[1]) / 2); let v = Math.abs(m[0] - m[1]); v = Math.min(v, 6.2832 - v); all++; if (v < 2.2) sharp++; }
    if (all > 20) R.add(C.F('no corners in the borders', 3, sharp / all * 100, 12, '% of the line', `${sharp} of ${all} points of it lie at a bend of more than 54 degrees within 32 px`), `${o.lat ?? 'Brashiog'}, ${o.km} km`, () => [on.colour]); }
}
/** The page takes a step up in quality by itself: nothing may go out meanwhile. */
async function step(B, R, { C }) {
  await B.go({ frame: 370, site: 7, km: 600, tilt: 0, heading: 0, hour: 12, overlay: null, quality: 0 });
  const least = await B.page.evaluate(async () => { const { app, ctx } = window.__kindling, u = ctx.scene.getObjectByName('ground').material.uniforms, shot = app.opts.shot; app.opts.shot = false; let least = 1; const see = () => { least = Math.min(least, u.uDyeA.value ? u.uHaveDye.value : 0); }, m = ctx.scene.getObjectByName('ground'), was = m.onBeforeRender; let n = 0; m.onBeforeRender = () => { see(); n++; }; for (const q of [1, 2]) { app.setQuality(q, false); for (let i = 0; i < 260 && (i < 12 || ctx.globe.stats.dyeSize < [0, 512, 768][q]); i++) { window.__exam.beat(33); await new Promise(ok => setTimeout(ok, 5)); } } m.onBeforeRender = was; app.opts.shot = shot; return { least, size: ctx.globe.stats.dyeSize }; });
  R.add(C.F('colours stay while the picture gets better', 0, 1 - least.least, .01, 'of the ink gone', `the least of the peoples' ink while the quality rose was ${least.least.toFixed(2)}, points along a side at the end ${least.size}`), '600 km'); R.add(C.F('a better picture has a finer dye', 0, least.size >= 768 ? 0 : 1, 0, 'missing', `${least.size} points`), '600 km'); await B.go({ quality: 0 });
}
/** Ranges first, valleys on them second: how much of the shading is as wide as a range. */
// 1.25, not 1.15: that was measured when woods were blurred into blobs as wide as these forms, which counted as forms
async function ranges(B, R, { C }) {
  for (const [km, tilt] of [[524, 0], [300, 0], [100, 50]]) { const s = await plain(B, { frame: 440, lat: -14, lon: 2.8, km, tilt, hour: 11 }), v = field(s.colour), y0 = tilt ? 300 : 30, big = grain(v, 9, 28, (i, x, y) => y > y0), small = grain(v, 0, 5, (i, x, y) => y > y0); R.add(C.F('a range before its valleys', 3, small / big, 1.25, 'x', `forms of 20 to 60 px stand out by ${big.toFixed(1)}, hairs below 10 px by ${small.toFixed(1)}`), `${km} km, tilt ${tilt}`, () => [s.colour]); }
}
const job = (name, rec, run, more) => ({ name, rec, run, ...more });
module.exports = { jobs: [job('lumps', 'tot', lumps), job('loose pixels', 'tot', squares), job('axis', 'tot', axis), job('seam', 'khumavel', seam), job('drift', 'tot', drift), job('one water', 'fake', water), job('borders', 'tot', borders), job('step', 'tot', step), job('ranges', 'khumavel', ranges)] };
