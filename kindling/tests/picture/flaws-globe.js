// Flaws found by eye in the ground, the rivers, the sky and the measures. Picked up by tools/picture_exam.js; see flaws-ui.js for the form.
// What can be judged without a browser is in globe.mjs.
const lum = (a, o) => .3 * a[o] + .59 * a[o + 1] + .11 * a[o + 2];
/** What a picture is like: mean, spread, share of burnt-out pixels. Leaves out a frame of 6 px. */
function tone({ W, H, a }, [x0, y0, x1, y1] = [6, 6, W - 6, H - 6]) { let s = 0, q = 0, n = 0, white = 0; const rgb = [0, 0, 0]; for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const o = (y * W + x) * 3, l = lum(a, o); s += l; q += l * l; n++; for (let k = 0; k < 3; k++) rgb[k] += a[o + k]; if (Math.min(a[o], a[o + 1], a[o + 2]) >= 250) white++; } return { mean: s / n, sd: Math.sqrt(q / n - (s / n) ** 2), white: white / n, rgb: rgb.map(v => v / n) }; }
/** How much a line stands out: along the points [x, y] of it, the difference of colour between what lies within 1.5 px of it and the land 5 px off on both sides, averaged over stretches
 *  of 16 points so that the grain of the land cancels out and only what runs along the line is left. The weakest quarter of the stretches decides. */
function standsOut({ W, H, a }, pts) {
  const v = [], get = (x, y) => { const o = (Math.round(y) * W + Math.round(x)) * 3; return [a[o], a[o + 1], a[o + 2]]; }, E = [-1.5, -.75, 0, .75, 1.5];
  for (let s = 1; s + 16 < pts.length; s += 16) {
    const on = E.map(() => [0, 0, 0]), off = [0, 0, 0]; let n = 0;
    for (let i = s; i < s + 16; i++) { const [x, y] = pts[i], dx = pts[i + 1][0] - pts[i - 1][0], dy = pts[i + 1][1] - pts[i - 1][1], l = Math.hypot(dx, dy) || 1, nx = -dy / l, ny = dx / l; if (x < 9 || y < 9 || x > W - 9 || y > H - 9) continue; n++; const p = get(x + nx * 5, y + ny * 5), q = get(x - nx * 5, y - ny * 5); for (let k = 0; k < 3; k++) { off[k] += (p[k] + q[k]) / 2; E.forEach((e, m) => { on[m][k] += get(x + nx * e, y + ny * e)[k]; }); } }
    if (n > 5) v.push(Math.max(...on.map(c => Math.hypot(...c.map((t, k) => (t - off[k]) / n)))));
  }
  v.sort((x, y) => x - y); return v.length ? v[v.length >> 2] : NaN;
}
/** The river that a town stands on, down to the sea, in pixels. Where the town stands by the spring, without the upper part: it is meant to begin as a trickle. */
const river = (B, uid) => B.page.evaluate(async uid => { const { ctx } = window.__kindling, { seats } = await import('./js/land/seats.js'), L = ctx.land.now, R = L.rivers, s = L.seat(seats(ctx.data.sites).get(uid)), q = new Float64Array(8), out = []; let r = s.reach, u = s.u; for (let n = 0; r >= 0 && n < 8; n++) { for (; u <= (R.end[r] >= 2 ? R.mouth[r] - 1 : 24); u += .1) { L.along(r, u, q); out.push([q[0], q[1], q[2]]); } if (R.end[r] >= 2) break; u = R.join[r]; r = R.next[r]; } const P = window.__exam.pixels(out).filter(Boolean), l = [P[0]]; for (const p of P) { const z = l[l.length - 1]; if (Math.hypot(p[0] - z[0], p[1] - z[1]) >= 2) l.push(p); } return R.main[s.reach] < 0 && l.length > 30 ? l.slice(l.length * .4 | 0) : l; }, uid);

async function brashiog(B, R, { C }) {
  for (const overlay of [null, 'power']) for (const km of [200, 100, 50, 20, 8]) {
    await B.go({ frame: 372, site: 2, km, heading: 0, tilt: 0, hour: 14, overlay }); const s = await B.take({ masks: ['river'] }), got = standsOut(s.colour, await river(B, 2));
    R.add(C.F(`river on the map${overlay ? ' under a measure' : ''}`, 3, 24 / got, 1, 'x too faint', `Brashiog's river differs from the land beside it by ${got.toFixed(0)} of 255 from ${km} km; 24 is plain`), `${km} km`, () => [s.colour]);
  }
  await B.go({ overlay: null });
}
async function great(B, R, { C }) {
  // of the greatest rivers of the side of the planet one looks at, the ink from orbit
  await B.go({ frame: 370, lat: -19.685, lon: 179.0625, km: 1500, tilt: 0, heading: 0, hour: 11, overlay: null }); await B.call('weather', false); await B.go({ km: 900 });
  const lines = await B.page.evaluate(() => { const { ctx } = window.__kindling, L = ctx.land.now, R = L.rivers, f = ctx.view.focus, q = new Float64Array(8), l = []; for (let r = 0; r < R.n; r++) { const h = R.half[r * 25 + 12]; if (h < 18) continue; const p = []; for (let u = 0; u <= 24; u += 1) { L.along(r, u, q); p.push([q[0], q[1], q[2]]); } if (p[12][0] * f.x + p[12][1] * f.y + p[12][2] * f.z > .6) l.push(p); } return l.map(p => window.__exam.pixels(p).filter(Boolean)); });
  const s = await B.take({ masks: [] }), v = lines.map(p => standsOut(s.colour, p)).filter(x => x === x).sort((a, b) => a - b), got = v[v.length >> 1]; await B.call('weather', true);
  R.add(C.F('great rivers from orbit', 3, 20 / got, 1, 'x too faint', `${v.length} stretches more than 36 m wide differ from the land by ${got?.toFixed(0)} of 255 from 900 km`), '900 km', () => [s.colour]);
}
async function poles(B, R, { C }) {
  for (const [km, hour] of [[60, 13], [5, 13], [1, 13], [60, 1]]) { await B.go({ frame: 372, lat: 89, lon: 30, km, tilt: 0, hour, overlay: null }); const s = await B.take({ masks: [] }), t = tone(s.colour); R.add(C.F('something to see at the pole', 6, 4 / t.sd, 1, 'x too flat', `brightness spreads by ${t.sd.toFixed(1)} of 255`), `${km} km, hour ${hour}`, () => [s.colour]); R.add(C.F('light at the pole', 6, 42 / t.mean, 1, 'x too dark', `mean brightness ${t.mean.toFixed(0)}`), `${km} km, hour ${hour}`, () => [s.colour]); }
}
async function night(B, R, { C }) {
  for (const km of [700, 60]) { await B.go({ frame: 370, site: 2, km, tilt: 0, heading: 0, hour: 22, overlay: null }); await B.call('weather', false); await B.go({ km }); const s = await B.take({ masks: ['sea'] }), { a, W, H } = s.colour, sea = s.masks.sea.a, m = [[], []]; for (let y = 200; y < H - 200; y++) for (let x = 60; x < W - 60; x++) { const i = y * W + x; if (sea[i] > 250) m[0].push(lum(a, i * 3)); else if (sea[i] < 5) m[1].push(lum(a, i * 3)); } const mean = l => l.reduce((p, q) => p + q, 0) / Math.max(1, l.length), land = mean(m[1]), water = mean(m[0]); await B.call('weather', true);
    R.add(C.F('land by night', 3, 46 / land, 1, 'x too dark', `land has a mean brightness of ${land.toFixed(0)}, the sea ${water.toFixed(0)}`), `${km} km`, () => [s.colour]); R.add(C.F('coast by night', 3, 10 / Math.abs(land - water), 1, 'x too faint', `land and sea differ by ${Math.abs(land - water).toFixed(0)}`), `${km} km`, () => [s.colour]); }
}
async function snow(B, R, { C }) { await B.go({ frame: 370, site: 27, km: .42, tilt: 45, heading: 0, hour: 11, overlay: null }); const s = await B.take({ masks: [] }), t = tone(s.colour), g = tone(s.colour, [20, 520, 392, 880]); R.add(C.F('snow is not burnt out', 0, t.white, .01, 'share pure white', `${(t.white * 100).toFixed(1)} % is pure white; brightness of the ground in front spreads by ${g.sd.toFixed(1)}`), 'Conpolis', () => [s.colour]); }
async function valleys(B, R, { C, I }) {
  await B.go({ frame: 370, hour: 11, overlay: null, lat: -19.685, lon: 179.0625, km: 415, tilt: 0 }); await B.call('weather', false); let was = null;
  for (const [i, km] of [415, 312, 235, 177, 133, 99.8].entries()) { await B.go({ lat: -19.685, lon: 179.0625, km, tilt: 0 }); const s = await B.take({ masks: [], warps: was ? { was: 'v' + (i - 1) } : {}, keep: 'v' + i }); if (was) { const { W, H } = s.colour, old = I.rewarp(was.colour, s.warps.was, W, H, C.STEP, 3); let n = 0, all = 0; const A = [0, 1, 2].map(k => [I.blur(old, 3, 3, k), I.blur(s.colour, 3, 3, k)]); for (let y = 8; y < H - 8; y++) for (let x = 8; x < W - 8; x++) { const o = y * W + x; if (A[0][0].a[o] < 0) continue; all++; if (Math.max(...A.map(([p, q]) => Math.abs(p.a[o] - q.a[o]))) > 14) n++; } R.add(C.F('country keeps its colour coming closer', 3, n / all, .05, 'share of the picture', `${(100 * n / all).toFixed(1)} % changes by more than 14 of 255`), `to ${km} km`, () => [old, s.colour]); } was = s; }
  await B.call('weather', true);
}
async function arrive(B, R, { C }) { let first = null; for (const km of [13.6, 7.67, 4.3, 2.45]) { await B.go({ uid: 87, site: 87, frame: 399, km, tilt: 0, heading: 0, hour: 11, overlay: null }); const s = await B.take({ masks: [] }), t = tone(s.colour, [100, 250, 312, 665]); first ||= t; const d = Math.max(...[0, 1].map(k => Math.abs((t.rgb[k] - t.rgb[2]) - (first.rgb[k] - first.rgb[2])))); R.add(C.F('you arrive at the colour you aimed at', 3, d, 14, 'of 255', `the hue of the country round Topioth has moved by ${d.toFixed(0)} since 13.6 km`), `${km} km`, () => [s.colour]); } }
/** Edges of clouds that run dead straight down or across the picture: a step within two pixels where three pixels off there is none; a soft streak is no such thing. */
async function clouds(B, R, { C }) {
  for (const [lat, lon, km] of [[-7.5, -152.8, 300], [-56.413, 67.889, 735], [-56.413, 67.889, 415], [20, 20, 735]]) { await B.go({ frame: 370, lat, lon, km, tilt: 0, heading: 0, hour: 11, overlay: null }); await B.call('weather', true); await B.go({ km }); const on = await B.take({ masks: ['sea'] }); await B.call('weather', false); await B.go({ km }); const off = await B.take({ masks: [] }), { W, H } = on.colour, D = new Float32Array(W * H); for (let i = 0; i < W * H; i++) { const l = lum(off.colour.a, i * 3); D[i] = 150 * (lum(on.colour.a, i * 3) - l) / Math.max(60, 245 - l); }          // how thick, not how bright: the same veil lightens dark woods more than the sea
    let long = 0; for (const [p, q, e] of [[W, H, 1], [H, W, W]]) for (let x = 8; x < p - 8; x++) { let run = 0; for (let y = 8; y < q - 6; y++) { const i = e === 1 ? y * W + x : x * W + y; const st = k => Math.abs(D[i + e + k * e] - D[i - e + k * e]); const wet = on.masks.sea.a, shore = [-5, -3, 0, 3, 5].some(k => wet[i + k * e] > 128 !== wet[i] > 128);          // beside a shore the step may be that of the land: a veil whitens the sea and not the snow
      const rim = [-9, -5, 5, 9].some(k => lum(off.colour.a, (i + k * e) * 3) < 48);          // the edge of the planet itself is no cloud
      if (!shore && !rim && st(0) > 9 && st(0) > 3 * Math.max(st(-3), st(3))) long = Math.max(long, ++run); else run = 0; } }
    R.add(C.F('no ruler in the clouds', 0, long, 26, 'px', `the longest dead straight edge is ${long} px`), `${lat} ${lon} ${km} km`, () => [on.colour, off.colour]); } await B.call('weather', true);
}
async function mouth(B, R, { C }) {
  await B.go({ frame: 372, lat: -56.413, lon: 67.889, km: .18, tilt: 0, heading: 0, hour: 14, overlay: null });
  const P = await B.page.evaluate(() => { const { ctx } = window.__kindling, L = ctx.land.now, R = L.rivers, f = ctx.view.focus, q = new Float64Array(8); let best = 9, at = 0; for (let r = 0; r < R.n; r++) if (R.end[r] === 2) { L.along(r, R.mouth[r], q); const d = Math.hypot(q[0] - f.x, q[1] - f.y, q[2] - f.z); if (d < best) { best = d; at = r; } } const len = R.len[at] / 24, l = []; for (let m = -160; m <= 40; m += 2) { L.along(at, Math.min(24, R.mouth[at] + m / len), q); l.push([q[0], q[1], q[2]]); } L.along(at, R.mouth[at], q); return { lat: Math.asin(q[2]) * 57.29578, lon: Math.atan2(q[1], q[0]) * 57.29578, l }; });
  await B.go({ lat: P.lat, lon: P.lon, km: .25, tilt: 0, heading: 0 }); const s = await B.take({ masks: ['river', 'sea'] }), px = await B.call('pixels', P.l), { W, H, a } = s.colour, c = px.filter(p => p && p[0] > 5 && p[1] > 5 && p[0] < W - 5 && p[1] < H - 5).map(p => { const v = [0, 0, 0]; for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) for (let k = 0; k < 3; k++) v[k] += a[((Math.round(p[1]) + y) * W + Math.round(p[0]) + x) * 3 + k] / 25; return v; }); let worst = 0; for (let i = 5; i < c.length; i++) worst = Math.max(worst, Math.hypot(...c[i].map((v, k) => v - c[i - 5][k])));
  R.add(C.F('river and sea are one water', 0, c.length > 30 ? worst : 999, 34, 'of 255 in 10 m', `down the middle of the river out to sea the colour changes by at most ${worst.toFixed(0)} in 10 m, ${c.length} points`), 'mouth by the ferry', () => [s.colour]);
}
const job = (name, rec, run, more) => ({ name, rec, run, ...more });
module.exports = { jobs: [job('rivers', 'tot', brashiog), job('great rivers', 'tot', great), job('poles', 'tot', poles), job('night', 'tot', night), job('snow', 'tot', snow), job('valleys', 'tot', valleys), job('clouds', 'tot', clouds), job('mouth', 'tot', mouth), job('arrival', 'fake', arrive)] };
