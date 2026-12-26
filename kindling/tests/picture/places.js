// Chooses where the picture exam looks, from a recording's own files: always the same places for the same recording.
const fs = require('fs'), path = require('path'), zlib = require('zlib'), { pathToFileURL } = require('url');

const deg = 180 / Math.PI, spot = d => ({ lat: +(Math.asin(Math.max(-1, Math.min(1, d[2]))) * deg).toFixed(6), lon: +(Math.atan2(d[1], d[0]) * deg).toFixed(6) });
const json = (dir, f) => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));

async function open(dir, root) {
  const { Grid } = await import(pathToFileURL(path.join(root, 'viewer/js/grid.js')).href), m = json(dir, 'manifest.json'), g = new Grid(m.n_face), sites = json(dir, 'sites.json');
  const land = frame => {
    const e = m.land.filter(l => l.frame <= frame).pop() || m.land[0]; let b = fs.readFileSync(path.join(dir, e.path)); if (b[0] === 0x1f && b[1] === 0x8b) b = zlib.gunzipSync(b);
    const C = g.C; return { height: new Int16Array(b.buffer.slice(b.byteOffset, b.byteOffset + C * 2)), river: new Uint8Array(b.subarray(C * 3, C * 4)) };
  };
  return { m, g, land, sites: Object.entries(sites).map(([uid, s]) => ({ uid: +uid, ...s })), yearFrames: Math.max(1, Math.round(52 / m.steps_per_frame)) };
}

/** [{name, lat, lon, frame, uid?}] */
async function choose(dir, root, frame) {
  const R = await open(dir, root), { g, m } = R; frame = Math.min(frame ?? m.n_frames - 1, m.n_frames - 1); const { height: h, river: r } = R.land(frame), step = (m.step0 || 0) + frame * m.steps_per_frame, out = [];
  const d = c => [g.xyz[c * 3], g.xyz[c * 3 + 1], g.xyz[c * 3 + 2]], n4 = c => [0, 1, 2, 3].map(k => g.nbr[c * 4 + k]);
  const add = (name, dir, more) => { const s = spot(dir); if (!out.some(o => Math.hypot(o.lat - s.lat, (o.lon - s.lon) * Math.cos(s.lat / deg)) < .05)) out.push({ name, ...s, frame, ...more }); };
  const best = score => { let b = -1e9, c = -1; for (let i = 0; i < g.C; i++) { const s = score(i); if (s > b) { b = s; c = i; } } return b > 0 ? c : -1; };
  const alive = R.sites.filter(s => s.founded_step <= step && (s.ended_step === null || s.ended_step === undefined || s.ended_step > step));
  const town = (name, s) => s && add(name, d(s.cell), { uid: s.uid, town: s.name });
  const by = f => alive.slice().sort((a, b) => f(b) - f(a) || a.uid - b.uid);
  town('river town', by(s => r[s.cell] - (s.founded_step / 1e5))[0]);
  town('coast town', by(s => (n4(s.cell).some(k => h[k] <= 0) ? 1000 : 0) - s.founded_step / 1e3)[0]);
  town('old town', by(s => -s.founded_step - s.uid / 100)[0]); town('young town', by(s => s.founded_step)[0]);
  town('hill town', by(s => h[s.cell])[0]);
  const at = (name, c, more) => c >= 0 && add(name, d(c), more), wet = c => h[c] > 0 ? r[c] : 0;
  at('confluence', best(c => h[c] > 0 ? n4(c).map(wet).sort((a, b) => b - a)[2] * 2 + r[c] - 200 : 0));
  at('mouth', best(c => h[c] > 0 && n4(c).some(k => h[k] <= 0) ? r[c] : 0));
  at('thin river', best(c => h[c] > 0 && r[c] > 90 && r[c] < 130 ? 300 - Math.abs(r[c] - 110) : 0));
  at('coast', best(c => h[c] > 0 && n4(c).some(k => h[k] <= 0) && r[c] < 40 ? 100 - Math.abs(d(c)[2]) * 50 : 0));
  at('mountain', best(c => h[c])); at('lake', best(c => h[c] > 0 && n4(c).every(k => h[k] >= h[c]) ? r[c] + 1 : 0));
  add('north pole', [1e-5, 0, 1]); add('south pole', [1e-5, 0, -1]);
  const corner = [[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, -1]].map(p => p.map(v => v / Math.sqrt(3))).sort((a, b) => h[g.locate(...b)] - h[g.locate(...a)])[0]; add('cube corner', corner);
  let e = null, eb = -1e9; for (let c = 0; c < g.C; c++) for (const k of n4(c)) if (Math.floor(c / g.n / g.n) !== Math.floor(k / g.n / g.n) && Math.min(h[c], h[k]) > 0) { const s = wet(c) + wet(k); if (s > eb) { eb = s; const a = d(c), b = d(k), q = a.map((v, i) => v + b[i]), l = Math.hypot(...q); e = q.map(v => v / l); } } if (e) add('cube edge', e);
  at('empty land', best(c => h[c] > 0 && r[c] < 20 && !alive.some(s => { const a = d(c), b = d(s.cell); return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > .95; }) ? 200 - Math.abs(h[c] - 200) / 10 : 0));
  return out;
}
module.exports = { open, choose, spot };
