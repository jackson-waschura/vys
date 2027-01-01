// The picture exam: is what is drawn right? It looks at the viewer as docs/CONTRACTS.md ("The laws of the picture") says it must
// look, by measuring flat masks, things, depths and colours of the real pictures. See also tests/picture/.
//
//   tools/look.sh node tools/picture_exam.js [--set fast|full] [--out dir] [--shard 1/2] [--minutes 8] [--only text] [--shim file]
//        --only a,b: the jobs with a or b in their names, in that order; with a $ at its end only those that end so ('flaws/land$', not land-lines too)
//        makes the pictures and judges them; run it again to go on where it stopped (what is done is kept in --out; --again forgets it)
//        --books dir: roads found beforehand (dir/<recording>.bin, made NOW by tools/bake_roads.mjs --out): a crowded planet takes minutes to find its own, longer than a job waits
//   node tools/picture_exam.js --table [--set ...] [--out dir] [--save file.json]    one table of everything done so far, worst cases with pictures
//   node tools/picture_exam.js --sheet [--out dir]                          contact sheets: each zoom ladder in one picture, for eyes
//   node tools/picture_exam.js --list [--set ...]                           the jobs
//
// Every command that opens a browser belongs behind tools/look.sh. A shard stops beginning new jobs after --minutes.
// Exit code: 0 all passed and done, 1 something failed, 3 nothing failed yet but jobs are left.
//
// What it needs of the viewer: ctx.probe with
//   probe.items(kind, visit)   each thing now drawn: {kind, id, dir, up, size [length, height, width], yaw, alpha, mark} and please `what`, the
//                              name of the shape (mill, weir, jetty, bush ...), as some of them may stand in water
//   probe.mask(kind | null)    from then on the scene draws only that kind, white on black and at its own opacity; null: as usual
//   probe.kinds                optional: list of the kinds there are, or a function giving it
// ids must belong to the thing, not to its place in a list, and must not depend on the camera or on what was visited before.
// Where there is no ctx.probe, --shim names a script for the page that makes one.
const http = require('http'), fs = require('fs'), path = require('path'), zlib = require('zlib');
const root = path.resolve(__dirname, '..'), HERE = path.join(root, 'tests/picture');
const C = require('../tests/picture/checks'), I = require('../tests/picture/image'), P = require('../tests/picture/places');
const args = {}; for (let i = 2; i < process.argv.length; i++) { const a = process.argv[i]; if (a.startsWith('--')) { const n = process.argv[i + 1]; args[a.slice(2)] = n === undefined || n.startsWith('--') ? true : process.argv[++i]; } }
const SET = args.set || 'fast', OUT = path.resolve(args.out || path.join(require('os').tmpdir(), 'kindling-exam')), RUNS = path.resolve(args.runs || path.join(root, 'runs')), BOOKS = args.books && path.resolve(args.books);
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm' };
const slug = s => s.replace(/[^a-z0-9.]+/gi, '-'), file = (d, id, e) => path.join(OUT, d, slug(id) + e), say = (...a) => console.log(...a);
const NEED = ['sea', 'river', 'road', 'bridge', 'cart', 'person', 'house', 'works', 'tree', 'wood', 'field', 'machine'];      // kinds that some layer must answer for
const PHONE = { W: 412, H: 915, dpr: 1 };
/** A flaw found by eye gets a check of its own in a file tests/picture/flaws-<whose>.js, and that is all: every such file is picked up here. It exports
 *  {jobs: [{name, rec: 'tot', run: async (B, R, T) => {}, full: true (not in the fast set), bare: true (no browser, B is null), view, query (of the page; bare: null keeps the panels)}]}.
 *  B.go, B.take and B.page look, R.add(T.C.F(check, law, value, limit, unit, note), where, () => [pictures]) judges: more than the limit fails. See flaws-ui.js. */
const FLAWS = fs.readdirSync(HERE).filter(f => /^flaws-.+\.js$/.test(f)).sort().flatMap(f => require(path.join(HERE, f)).jobs.map(j => ({ ...j, id: `flaws/${f.slice(6, -3)}/${j.name}` }))).concat(
  // or a plain Node script tests/picture/<whose>.mjs, for what can be judged without a browser: it says what is wrong and ends with a code other than 0
  fs.readdirSync(HERE).filter(f => f.endsWith('.mjs')).sort().map(f => ({ id: `flaws/${f.slice(0, -4)}`, bare: true, run: async (_, R) => { const r = require('child_process').spawnSync(process.execPath, [path.join(HERE, f)], { encoding: 'utf8', timeout: 5400000, cwd: root, env: { ...process.env, ...(args.books ? { BOOKS: path.resolve(args.books) } : {}) } }), l = ((r.stdout || '') + (r.stderr || '')).trim().split('\n'), plain = l.filter(x => /^FAIL/.test(x)), bad = plain.length ? plain : l.filter(x => /FAIL|wrong|Error/i.test(x)); R.add(C.F(`tests/picture/${f}`, 0, r.status === 0 ? 0 : 1, 0, 'scripts', (r.status === 0 ? l[l.length - 1] : bad.slice(0, 3).join(' | ') || l.slice(-2).join(' ')).slice(0, 500)), f); } })));

// ---- the browser ----
async function browse(rec, view = PHONE, query = {}) {
  const { chromium } = require('playwright'), wait = []; let got = [];
  const dirs = { viewer: path.join(root, 'viewer'), rec: rec === 'sim:' ? '' : rec };
  const server = await new Promise(ok => { const s = http.createServer((q, r) => {
    if (q.method === 'POST') { const b = []; q.on('data', x => b.push(x)); q.on('end', () => { r.end('ok'); const d = Buffer.concat(b); wait.length ? wait.shift()(d) : got.push(d); }); return; }
    const p = decodeURIComponent(new URL(q.url, 'http://x').pathname), top = p.split('/')[1], base = dirs[top], f = base && path.join(base, p.slice(top.length + 2)); const book = top === 'rec' && BOOKS && path.join(BOOKS, path.basename(rec) + '.bin'), has = book && fs.existsSync(book);
    if (has && /\/roads\.bin$/.test(p)) { r.writeHead(200, { 'content-type': 'application/octet-stream' }); return fs.createReadStream(book).pipe(r); } if (has && /\/manifest\.json$/.test(p)) { r.writeHead(200, { 'content-type': 'application/json' }); return r.end(JSON.stringify({ ...JSON.parse(fs.readFileSync(f)), roads: 'roads.bin' })); }
    if (!f || !f.startsWith(base) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { r.writeHead(404); return r.end(); }
    r.writeHead(200, { 'content-type': TYPES[path.extname(f)] || 'application/octet-stream', 'cache-control': 'no-store' }); fs.createReadStream(f).pipe(r); }).listen(0, '127.0.0.1', () => ok(s)); });
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), errors = [];
  try {
    const mobile = view.W < 700, page = await browser.newPage({ viewport: { width: view.W, height: view.H }, deviceScaleFactor: view.dpr, hasTouch: mobile, isMobile: mobile }); page.setDefaultTimeout(300000);
    page.on('console', m => { if (m.type() === 'error' && !/status of 404/.test(m.text())) errors.push(m.text().slice(0, 300)); }); page.on('pageerror', e => errors.push(String(e.message).slice(0, 300)));
    await page.goto(`http://127.0.0.1:${server.address().port}/viewer/index.html?${new URLSearchParams({ shot: 1, bare: 1, rec: rec === 'sim:' ? 'sim:' : '/rec/', dpr: view.dpr, hour: 11, ...query }).toString().replace(/(^|&)[^&]*=null(?=&|$)/g, '')}`);
    if (rec === 'sim:') {                                         // let it grow a little, then hold it still
      await page.waitForFunction(() => window.__kindling.ctx?.data?.frames > 4 || window.__kindling.error, null, { timeout: 280000, polling: 500 });
      await page.evaluate(() => { const { ctx } = window.__kindling; ctx?.data.send({ pause: true }); ctx?.clock.pause(); });
    }
    await page.waitForFunction(() => window.__kindling.ready() || window.__kindling.error, null, { timeout: 240000, polling: 200 });
    const bad = await page.evaluate(() => window.__kindling.error); if (bad) throw new Error('the viewer says: ' + bad);
    if (!await page.evaluate(() => !!window.__kindling.ctx.probe)) { if (!args.shim) throw new Error('This viewer has no ctx.probe, so nothing can be examined (docs/CONTRACTS.md, "Being examined"). --shim file.js supplies one.'); await page.addScriptTag({ path: path.resolve(args.shim) }); }
    const answered = await page.evaluate(() => { const p = window.__kindling.ctx.probe, k = p.kinds; return typeof k === 'function' ? k.call(p) : k || null; });
    await page.addScriptTag({ path: path.join(HERE, 'page.js') });
    const next = () => got.length ? Promise.resolve(got.shift()) : new Promise((ok, no) => { const t = setTimeout(() => no(new Error('no picture came back')), 240000); wait.push(d => { clearTimeout(t); ok(d); }); });
    const B = { page, errors, silent: answered ? NEED.filter(k => !answered.includes(k)) : [], call: (name, ...a) => page.evaluate(([n, a]) => window.__exam[n](...a), [name, a]),
      go: async p => { if (!await B.call('go', p)) errors.push(`never settled: ${JSON.stringify(p)}, waiting for ${await B.call('why')}`); },
      take: async o => { const w = next(); await B.call('take', o); const b = await w, n = b.indexOf(10), h = JSON.parse(b.subarray(0, n)), S = { cam: h.cam, compass: h.compass, items: h.items, masks: {}, warps: {}, heights: {} }; let at = n + 1;
        for (const p of h.parts) { const size = p.type === 'Float32Array' ? 4 : 1, raw = b.subarray(at, at + p.length * size); at += p.length * size; const a = size === 4 ? new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)) : new Uint8Array(raw); const { W, H } = h.cam;
          if (p.name.startsWith('warp:')) S.warps[p.name.slice(5)] = a; else if (p.name.startsWith('heights:')) S.heights[p.name.slice(8)] = { ...p, a }; else if (['colour', 'nudge', 'holes'].includes(p.name)) S[p.name] = { W, H, a }; else S.masks[p.name] = { W, H, a }; }
        return S; },
      close: async () => { await browser.close(); server.close(); } };
    return B;
  } catch (e) { await browser.close(); server.close(); throw e; }
}

// ---- jobs ----
const KINDS = C.LAND, MOVE = ['cart', 'person', 'boat'], UP = 2000, DOWN = .03, RATIO = 1.15, ALL = ['house', 'works', 'tree', 'machine', 'bridge', 'cart', 'person', 'boat', 'road', 'river', 'field'];
const HEIGHTS = []; for (let h = UP; h > DOWN; h /= RATIO) HEIGHTS.push(+h.toPrecision(5));
const run = r => r.startsWith('/') ? r : path.join(RUNS, r), have = r => fs.existsSync(path.join(run(r), 'manifest.json'));

async function jobs() {
  const L = [], fast = SET === 'fast', recs = (args.recs ? args.recs.split(',') : fast ? ['tot'] : ['tot', 'inv7', 'fake']).filter(have), job = (id, kind, rec, o, view) => L.push({ id, kind, rec, view: view || PHONE, ...o });
  for (const rec of recs) {
    const at = rec === 'tot' ? 370 : undefined, all = await P.choose(run(rec), root, at), shown = all.slice();
    if (rec === 'tot') shown.unshift({ name: 'Brashiog', uid: 2, town: 'Brashiog', frame: 370 });                  // where the owner looked
    const towns = shown.filter(p => p.uid !== undefined), first = shown[0], tag = p => `${path.basename(run(rec))}/${p.name}`;
    const main = rec === 'tot', part = 14, ladder = fast ? [first] : main ? shown : shown.filter(p => /river town|coast town|mouth|north pole/.test(p.name)), leaning = /Brashiog|coast town|confluence|mountain|north pole/;
    for (const p of ladder) for (const tilt of !fast && main && leaning.test(p.name) ? [0, 50] : [0]) { const hs = HEIGHTS.filter(h => fast ? h < 260 && h > .09 : main && !tilt || h < 300), n = Math.ceil((hs.length - 1) / part), name = `${tag(p)}/${fast ? 'quick' : tilt ? 'tilted' : 'straight'}`; for (let i = 0; i < n; i++) job(`ladder/${name}/${i + 1}`, 'ladder', rec, { p, tilt, ladder: name, heights: hs.slice(i * part, (i + 1) * part + 1) }); job(`zoom/${name}`, 'cross', rec, { p, tilt, ladder: name, parts: n }); }
    for (const p of fast ? [first] : shown) job(`close/${tag(p)}`, 'close', rec, { p });
    if (fast) job(`close/${tag(shown.find(p => p.name === 'mouth') || first)}`, 'close', rec, { p: shown.find(p => p.name === 'mouth') || first });
    for (const p of fast ? towns.slice(0, 1) : towns) { job(`time/${tag(p)}`, 'time', rec, { p }); job(`route/${tag(p)}`, 'route', rec, { p, away: shown[shown.length - 1] }); }
    job(`pole/${path.basename(run(rec))}`, 'pole', rec, {}); const e = shown.find(p => p.name === 'cube edge'), k = shown.find(p => p.name === 'cube corner'); if (e) job(`seam/${tag(e)}`, 'seam', rec, { p: e });
    if (k && !fast) job(`seam/${tag(k)}`, 'seam', rec, { p: k });
    if (!fast) { job(`conditions/${tag(first)}`, 'conditions', rec, { p: first }); for (const [n, v] of [['desktop', { W: 1280, H: 800, dpr: 1 }], ['sharp phone', { W: 412, H: 915, dpr: 2 }]]) job(`close/${tag(first)}/${n}`, 'close', rec, { p: first }, v); }
  }
  if (!fast) job('grown/seed 7', 'grown', 'sim:', {}); if (fs.existsSync(path.join(root, 'tests/viewer_camera.mjs'))) job('camera', 'camera', '', {});
  for (const f of FLAWS) if (!f.full || !fast) if (f.bare || !f.rec || f.rec === 'sim:' || have(f.rec)) job(f.id, f.bare ? 'plain' : 'flaw', f.bare ? '' : f.rec || 'tot', { run: f.run, query: f.query }, f.view);
  if (!args.only) return L; const want = args.only.split(','), rank = j => want.findIndex(o => o.endsWith('$') ? j.id.endsWith(o.slice(0, -1)) : j.id.includes(o)); return L.filter(j => rank(j) >= 0).sort((a, b) => rank(a) - rank(b));          // in the order in which they were asked for
}
const where = p => p.uid !== undefined ? { site: p.uid } : { lat: p.lat, lon: p.lon };
/** Places at the water are chosen from the recorded cells; the river as drawn may lie kilometres from there. The nearest real one, or the mouth stands in a meadow and nothing about mouths is judged. */
const WATERS = name => { const { ctx } = window.__kindling, L = ctx.land.now, R = L.rivers, f = ctx.view.focus, q = new Float64Array(8); let near = .3, at = null; for (let r = 0; r < R.next.length; r++) { if (name === 'mouth' ? R.end[r] < 2 : R.end[r] >= 2 || R.next[r] < 0) continue; if (name === 'confluence') L.along(R.next[r], R.join[r], q); else L.along(r, name === 'mouth' ? R.mouth[r] - .6 : 12, q); const d = Math.hypot(q[0] - f.x, q[1] - f.y, q[2] - f.z) + (q[7] < 5 && name !== 'thin river' ? .1 : 0); if (d < near) { near = d; at = [q[0], q[1], q[2]]; } } return at && { lat: Math.asin(at[2]) * 180 / Math.PI, lon: Math.atan2(at[1], at[0]) * 180 / Math.PI }; };
/** Stand over the place once, so that a town is where the viewer says it is; from then on use that spot. */
async function find(B, p) { await B.go({ ...where(p), frame: p.frame, km: 3, tilt: 0 }); if (/^(mouth|confluence|thin river)$/.test(p.name)) { const q = await B.page.evaluate(WATERS, p.name); if (q) return { ...q, frame: p.frame }; } if (p.uid === undefined) return { lat: p.lat, lon: p.lon, frame: p.frame }; const f = await B.call('home', p.uid); return { ...(f || await B.call('focus')), frame: p.frame }; }

class Report {
  constructor(id) { this.id = id; this.worst = new Map(); this.pics = new Map(); this.n = {}; }
  /** Keep the worst of each check; make its picture only if it fails and is the worst so far. */
  add(f, note, pics) { for (const x of [].concat(f)) { if (!x) continue; const o = this.n[x.check] ||= [0, 0]; o[0]++; if (x.fail) o[1]++; const w = this.worst.get(x.check); if (w && !(x.value > w.value)) continue; this.worst.set(x.check, { ...x, at: note }); if (x.fail && pics) this.pics.set(x.check, [pics, x.box]); } }
  save(more = {}) { const list = [...this.worst.values()].map(w => { const pic = this.pics.get(w.check); let f; if (pic && w.fail) { f = file('pictures', `${this.id}-${w.check}`, '.png'); I.png(f, I.strip(pic[0]().filter(Boolean), pic[1])); } return { ...w, n: this.n[w.check][0], failed: this.n[w.check][1], ...(f ? { picture: path.relative(OUT, f) } : {}) }; }); fs.mkdirSync(path.join(OUT, 'done'), { recursive: true }); fs.writeFileSync(file('done', this.id, '.json'), JSON.stringify({ id: this.id, findings: list, ...more })); return list; }
}
const keep = (id, x) => { fs.mkdirSync(path.join(OUT, 'keep'), { recursive: true }); fs.writeFileSync(file('keep', id, '.gz'), zlib.gzipSync(x, { level: 3 })); }, kept = id => zlib.gunzipSync(fs.readFileSync(file('keep', id, '.gz')));
const pack = m => ({ W: m.W, H: m.H, z: zlib.deflateSync(Buffer.from(m.a), { level: 3 }).toString('base64') }), unpack = m => ({ W: m.W, H: m.H, a: new Uint8Array(zlib.inflateSync(Buffer.from(m.z, 'base64'))) });
const km = s => `${s.cam.km.toPrecision(3)} km`;
/** The check's own mask, if it names a kind. */
const maskOf = (s, check) => s.masks[check.split(' ').pop()] || s.masks[check.split(' ')[0]];
/** An older picture laid over a newer one, ground on ground, so that the two can be compared by eye. */
const moved = (s, w, to) => ({ ...s, colour: I.rewarp(s.colour, w, to.cam.W, to.cam.H, C.STEP, 3), masks: new Proxy(s.masks, { get: (m, k) => m[k] && I.rewarp(m[k], w, to.cam.W, to.cam.H, C.STEP) }) });
const judge = (R, f, note, ...shots) => { for (const x of [].concat(f)) if (x) R.add(x, note, () => shots.flatMap(s => [s.colour, maskOf(s, x.check)])); };

const DO = {
  /** A check from a file of its own: tests/picture/flaws-*.js. */
  async flaw(B, j, R) { await j.run(B, R, { C, I, P, root, run, marks: (s, note) => marks(B, R, s, note), judge: (f, note, ...shots) => judge(R, f, note, ...shots), save: (name, ...pics) => I.png(file('views', `${j.id}-${name}`, '.png'), I.strip(pics)) }); },
  async plain(_, j, R) { await j.run(null, R, { C, I, P, root, run }); },
  /** The camera's own test, under thousands of gestures. No browser. */
  async camera(_, j, R) { const r = require('child_process').spawnSync(process.execPath, [path.join(root, 'tests/viewer_camera.mjs')], { encoding: 'utf8', timeout: 400000 }); R.add(C.F('camera under gestures', 6, r.status === 0 ? 0 : 1, 0, 'failures', ((r.stdout || '').trim().split('\n').pop() + ' ' + (r.stderr || '').split('\n').filter(l => /Error|assert/.test(l))[0]).slice(0, 300)), 'tests/viewer_camera.mjs'); },
  /** Down through the heights: whatever changes at once between neighbours is a flaw. */
  async ladder(B, j, R) {
    const at = await find(B, j.p); let was = null; const store = [];
    for (const [i, h] of j.heights.entries()) {
      await B.go({ ...at, km: h, tilt: j.tilt }); const s = await B.take({ masks: [...KINDS, 'trade', ...MOVE], warps: was ? { was: 'l' + (i - 1) } : {}, items: h < 60 ? ALL : [], keep: 'l' + i }), id = `${j.ladder}/${h}`;
      if (was) { const w = s.warps.was, note = `${km(was)} to ${km(s)}, ${j.tilt ? 'tilted' : 'straight down'}`; const old = moved(was, w, s); const open = (p, k) => k === 'sea' || k === 'wood' ? C.uncovered(p.masks[k], p.masks.river) : p.masks[k]; for (const k of KINDS) judge(R, C.steady(k, open(was, k), open(s, k), w, s.cam.mpp, { tol: C.lean(k, s.cam, j.tilt), edge: j.tilt ? 20 : 6 }), note, old, s); const A = { W: s.cam.W, H: s.cam.H, a: I.rewarp(was.masks.trade, w, s.cam.W, s.cam.H, C.STEP).a }; judge(R, C.pops(was.colour, s.colour, w, s.cam.W, s.cam.H, [A, s.masks.trade, ...MOVE.flatMap(k => [old.masks[k], s.masks[k]]), ...['house', 'works', 'tree', 'machine'].filter(k => C.lean(k, s.cam, j.tilt) > 2.2).flatMap(k => [old.masks[k], s.masks[k]])]), note, old, s); }
      if (s.items.length) judge(R, C.lifelike(s.items, s.cam), km(s), s);
      const slim = { cam: s.cam, items: s.items.map(t => ({ ...t, dir: t.dir.map(v => +v.toFixed(10)), size: t.size.map(v => +v.toFixed(3)) })), masks: j.tilt ? {} : Object.fromEntries(['sea', 'river', 'road'].map(k => [k, pack(s.masks[k])])) }; if (i || !store.length) store.push(slim);
      if (HEIGHTS.indexOf(h) % 4 === 0) keep(id, Buffer.from(s.colour.a)); if (!j.tilt && h < 4) { const pts = {}; for (const k of ['river', 'road']) { const m = s.masks[k], sk = I.skeleton(m, v => v >= 128), l = []; for (let o = 0; o < sk.a.length; o++) if (sk.a[o]) l.push([o % m.W, Math.floor(o / m.W)]); if (l.length > 60) pts[k] = await B.call('points', l.filter((_, q) => q % Math.ceil(l.length / 80) === 0)); } slim.points = pts; }
      was = s;
    }
    keep(`${j.ladder}/part ${j.id.split('/').pop()}`, JSON.stringify(store));
  },
  /** Near and far pictures of one ladder against each other. No browser. */
  async cross(_, j, R) {
    const S = []; for (let i = 1; i <= j.parts; i++) for (const s of JSON.parse(kept(`${j.ladder}/part ${i}`))) { s.masks = Object.fromEntries(Object.entries(s.masks).map(([k, m]) => [k, unpack(m)])); if (!S.length || S[S.length - 1].cam.km !== s.cam.km) S.push(s); }
    R.add(C.constant(S.filter(s => s.items.length)), 'over the whole ladder');
    if (!j.tilt) for (const k of ['river', 'road']) { const near = S.filter(s => s.points?.[k]?.length && s.cam.km < 4 && C.thickness(s.masks[k]) > 3).sort((a, b) => Math.abs(a.cam.km - 1.2) - Math.abs(b.cam.km - 1.2))[0]; if (!near) continue; const w = C.thickness(near.masks[k]) * near.cam.mpp, pts = near.points[k].filter(Boolean).map(p => ({ ...p, width: w }));
      for (const s of S) if (s.cam.km > near.cam.km) { for (const f of C.seen(k, [s], pts, C.project)) R.add(f, `${km(s)} against ${km(near)}`, () => [near.masks[k], s.masks[k]]); R.add(C.width(k, s, w), km(s), () => [near.masks[k], s.masks[k]]); } }
  },
  /** Low over a place: water, decks, roads, ground, and things in each other. */
  async close(B, j, R) {
    const at = await find(B, j.p); let i = 0;
    for (const h of [.12, .35, 1, 2.5]) for (const [e, n] of h < .5 ? [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]] : [[0, 0]]) {
      const d = h * 1.1 / 300 * 180 / Math.PI, lat = Math.max(-90, Math.min(90, at.lat + n * d)); await B.go({ frame: at.frame, lat, lon: at.lon + e * d * .5 / Math.max(.02, Math.cos(at.lat * Math.PI / 180)), km: h, tilt: 0 });
      const s = await B.take({ masks: ['sea', 'river', 'road', 'bridge', 'field', 'house', 'tree', 'works', 'machine', 'cart', 'person'], items: ALL, heights: ['all', 'river'], ...(e || n ? {} : { nudge: .02, holes: true }) }), note = `${km(s)}, straight down${e || n ? `, ${Math.abs(e || n)} step ${e ? e > 0 ? 'east' : 'west' : n > 0 ? 'north' : 'south'}` : ''}`;
      judge(R, [C.told(s), h === 1 && j.p.uid !== undefined ? C.F('a town is there', 3, s.items.some(t => t.kind === 'house' && t.alpha > .5) && s.items.some(t => t.kind === 'road') ? 0 : 1, 0, 'towns missing', 'houses and streets') : null, C.dry(s), C.standing(s), C.lifelike(s.items, s.cam), C.apart(s.items), C.roadClear(s), C.fieldClear(s), C.riverEnds(s)].flat(), note, s); if (h < .5) judge(R, [C.decks(s), C.ends(s), C.onRoad(s), C.groundTrue(s), C.banks(s)].flat(), note, s);
      if (s.masks.river && h >= 1) judge(R, runs(s), note, s); if (s.nudge) await marks(B, R, s, note); i++;
    }
    // then down onto every bridge and every place where a road meets water, aiming again on the way, in case it moves
    const SEE = { masks: ['sea', 'river', 'road', 'bridge', 'field', 'house', 'tree', 'works', 'machine', 'cart', 'person'], items: ALL, heights: ['all', 'river', 'bridge'] }, deg = d => ({ lat: Math.asin(d[2]) * 180 / Math.PI, lon: Math.atan2(d[1], d[0]) * 180 / Math.PI });
    await B.go({ ...at, km: 1.5, tilt: 0 }); const list = [], first = await B.take(SEE); for (const m of meetings(first)) list.push({ ...m, dir: await B.call('spot', m.x, m.y) });
    for (const t of list) { let dir = t.dir, s, seen = true; for (const h of [.4, .13]) { await B.go({ frame: at.frame, ...deg(dir), km: h, tilt: 0 }); s = await B.take(SEE); const { W, H } = s.cam, m = meetings(s).filter(q => q.what === t.what).sort((a, b) => Math.hypot(a.x - W / 2, a.y - H / 2) - Math.hypot(b.x - W / 2, b.y - H / 2))[0]; if (!m) { seen = false; break; } dir = await B.call('spot', m.x, m.y); }
      const note = `${km(s)}, over a ${t.what}`; judge(R, [C.dry(s), C.decks(s), C.deckHigh(s), C.ends(s), C.onRoad(s), C.standing(s), C.roadClear(s), C.apart(s.items), C.banks(s), C.groundTrue(s)].flat(), note, s); if (seen) { await B.go({ frame: at.frame, ...deg(dir), km: .09, tilt: 60, heading: 40 }); I.png(file('views', `${j.id}-${t.what}-${list.indexOf(t)}`, '.png'), (await B.take({})).colour); } }
    for (const h of [.06, .3, 2, 30]) { await B.go({ ...at, km: h, tilt: 65 }); const s = await B.take({ nudge: .02, holes: true }); await marks(B, R, s, `${km(s)}, tilted`); I.png(file('views', `${j.id}-${h}`, '.png'), s.colour); }
  },
  /** Forth, back and by jumps in time; and the ground must hold still. */
  async time(B, j, R) {
    const at = await find(B, j.p), f = at.frame, M = ['sea', 'river', 'road', 'house', 'field', 'tree'], K = ['house', 'tree', 'field'], shot = async (frame, h) => { await B.go({ ...at, frame, km: h, tilt: 0 }); return B.take({ masks: [...M, ...MOVE], items: K }); };
    for (const h of [.5, 8]) { const a = await shot(f, h); await shot(f - 1, h); await shot(f - 40, h); const b = await shot(f, h); for (const k of M) judge(R, C.same(k, a.masks[k], b.masks[k], 7, `same after a jump in time: ${k}`), km(a), a, b); judge(R, colourSame('same colours after a jump in time', a, b), km(a), a, b); }
    let was = null; for (const df of [40, 28, 16, 8, 4, 3, 2, 1, 0]) { const s = await shot(Math.max(0, f - df), .7); if (was) { const note = `frame ${was.frame} to ${f - df}, ${km(s)}`; for (const k of ['sea', 'river']) judge(R, C.same(k, was.masks[k], s.masks[k], 7, `still in time: ${k}`), note, was, s); if (df < 8) judge(R, ['road', 'field'].map(k => C.jumps(k, was.masks[k], s.masks[k])), note, was, s); judge(R, C.grows(was, s), note, was, s); } was = s; was.frame = f - df; }
  },
  /** One place reached by two ways, and at other qualities, must be the same place. */
  async route(B, j, R) {
    const at = await find(B, j.p); for (const df of [40, 16, 2]) await B.go({ ...at, frame: at.frame - df, km: .5 });          // first arrive through the years, later from elsewhere
    for (const h of [.4, 4]) { const shot = () => B.take({ masks: ['sea', 'river', 'road', 'bridge', 'house', 'field', 'tree', ...MOVE], items: ['house', 'tree'] }); await B.go({ ...at, km: h, tilt: 0 }); const a = await shot(); await B.go({ lat: j.away.lat, lon: j.away.lon, km: 1, frame: at.frame }); await B.go({ ...at, km: 900 }); await B.go({ lat: at.lat + .3, lon: at.lon, km: h * 4, frame: at.frame }); await B.go({ ...at, km: h, tilt: 0 }); const b = await shot();
      for (const k of Object.keys(a.masks)) if (!MOVE.includes(k)) judge(R, C.same(k, a.masks[k], b.masks[k], 1, `same by another way: ${k}`), km(a), a, b); judge(R, colourSame('same colours by another way', a, b), km(a), a, b); }
    const tiers = []; for (const q of [0, 1, 2, 3]) { await B.go({ ...at, km: .4, tilt: 0, quality: q }); tiers.push(await B.take({ masks: ['sea', 'river', 'road', 'house', 'field'], items: ['house', 'tree'] })); if (q) for (const k of ['sea', 'river', 'road', 'house', 'field']) judge(R, C.same(k, tiers[0].masks[k], tiers[q].masks[k], 1, `same at every quality: ${k}`), `quality 0 against ${q}`, tiers[0], tiers[q]); }
  },
  /** A thumb pulls the planet across each pole: the ground must stay under it. The full camera test is tests/viewer_camera.mjs. */
  async pole(B, j, R) {
    const cdp = await B.page.context().newCDPSession(B.page), touch = (type, x, y) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
    const slips = [];
    for (const [where, lat0, south] of [['equator', 0, 0], ['north pole', 90, 0], ['south pole', -90, 1]]) for (const h of [600, 150, 20, 2]) {
      const off = Math.min(20, h * .25 / 300 * 57.3); await B.go({ lat: south ? lat0 + off : lat0 - off, lon: 30, km: h, tilt: 0, heading: 0 }); const x = 206, y0 = south ? 640 : 280, y1 = south ? 280 : 640; let a = null;
      await touch('touchStart', x, y0); await B.call('beat', 33); let worst = 0; for (let i = 1; i <= 9; i++) { const y = y0 + (y1 - y0) * i / 9; await touch('touchMove', x, y); await B.page.evaluate(() => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)))); await B.call('beat', 33); await B.call('beat', 33); if (!a) { a = (await B.call('points', [[x, y]]))[0]; continue; }          // the first bit of a drag may be held back, to tell it from a tap
        const q = a && C.project(await B.call('cam'), a); worst = Math.max(worst, q ? Math.hypot(q[0] - x, q[1] - y) : 400); }
      await touch('touchEnd'); await B.call('beat', 33); slips.push(worst);
      R.add(C.F(lat0 ? 'pull across a pole' : 'pull across the equator', 6, worst, 12, 'px', `the ground slips up to ${worst.toFixed(0)} px from under the finger, ${where}, from ${h} km`), `${h} km, ${where}`);
    } say('   px of slip from 600, 150, 20 and 2 km; equator, north pole, south pole:', slips.map(v => v.toFixed(0)).join(' '));
  },
  /** Edges of the cube the planet is made of. */
  async seam(B, j, R) { const r = Math.PI / 180, d = [Math.cos(j.p.lat * r) * Math.cos(j.p.lon * r), Math.cos(j.p.lat * r) * Math.sin(j.p.lon * r), Math.sin(j.p.lat * r)]; for (const h of [900, 300, 100, 30, 10, 3, 1]) { await B.go({ ...j.p, name: undefined, km: h, tilt: 0 }); const s = await B.take({ holes: true, nudge: .02 }), f = C.seam(s.colour, await B.call('edge', d)); judge(R, f, km(s), s); await marks(B, R, s, `${km(s)}, at a ${j.p.name}`); } },
  /** Hours, seasons, overlays: colours may change, places may not. */
  async conditions(B, j, R) {
    const at = await find(B, j.p), M = ['sea', 'river', 'road', 'house', 'field'], shot = async o => { await B.go({ ...at, km: .8, tilt: 0, hour: 11, overlay: null, ...o }); return B.take({ masks: M, items: [] }); }, base = await shot({}), views = [base.colour];
    for (const hour of [0, 6, 18]) { const s = await shot({ hour }); views.push(s.colour); for (const k of M) judge(R, C.same(k, base.masks[k], s.masks[k], 1, `same at every hour: ${k}`), `${hour} o'clock`, base, s); R.add(C.sparks(s.colour.a, s.cam.W, s.cam.H), `${hour} o'clock`, () => [s.colour]); }
    for (const overlay of ['heat', 'water', 'goods', 'folk', 'power']) { const s = await shot({ overlay }); views.push(s.colour); for (const k of M) judge(R, C.same(k, base.masks[k], s.masks[k], 1, `same under every overlay: ${k}`), `overlay ${overlay}`, base, s); }
    for (const df of [1, 2, 3]) { const s = await shot({ frame: at.frame - df }); views.push(s.colour); for (const k of ['sea', 'river']) judge(R, C.same(k, base.masks[k], s.masks[k], 7, `same in every season: ${k}`), `${df} seasons before`, base, s); }
    // snow that the recording has must be white, where it is deepest
    const snow = await B.page.evaluate(() => { const { ctx } = window.__kindling, a = ctx.view.a.field('snow'), f = ctx.view.a.field('forest'); let c = -1, b = 120; for (let i = 0; i < a.length; i++) if (a[i] > b && f[i] < 60 && ctx.view.land.height[i] > 5) { b = a[i]; c = i; } if (c < 0) return null; const p = ctx.grid.xyz; return { lat: Math.asin(p[c * 3 + 2]) * 57.29578, lon: Math.atan2(p[c * 3 + 1], p[c * 3]) * 57.29578, v: b }; });
    if (snow) for (const h of [200, 20, 1]) { await B.go({ lat: snow.lat, lon: snow.lon, km: h, tilt: 0, hour: 11, overlay: null, frame: at.frame - 3 }); const s = await B.take({}), m = [0, 1, 2].map(k => { let t = 0, n = 0; for (let y = 440; y < 480; y++) for (let x = 190; x < 222; x++) { t += s.colour.a[(y * s.cam.W + x) * 3 + k]; n++; } return t / n; }); R.add(C.F('snow is white', 1, 150 - Math.min(...m), 0, 'of 255 too dark', `ground under deep snow is rgb ${m.map(Math.round)}`), km(s), () => [s.colour]); }
    I.png(file('views', j.id, '.png'), I.strip(views));
  },
  /** A planet grown here and now, and a god who raises land: only that land may change. */
  async grown(B, j, R) {
    await B.page.evaluate(async () => { const { ctx } = window.__kindling; ctx.data.send({ pause: false }); const t = performance.now(); while (ctx.data.frames < 14 && performance.now() - t < 200000) await new Promise(r => setTimeout(r, 200)); ctx.data.send({ pause: true }); ctx.clock.pause(); await new Promise(r => setTimeout(r, 1500)); });
    const n = await B.page.evaluate(() => window.__kindling.ctx.data.frames - 1), town = await B.page.evaluate(() => +Object.keys(window.__kindling.ctx.data.sites)[0]), look = async (o, m = ['sea', 'river', 'road', 'house', 'field']) => { await B.go(o); return B.take({ masks: m, items: ['house', 'tree'] }); };
    await B.go({ site: town, frame: n, km: 3 }); const p = await B.call('home', town), a = await look({ ...p, frame: n, km: 1, tilt: 0 }), far = await look({ ...p, frame: n, km: 300, tilt: 0 }); await marks(B, R, await B.take({ holes: true, nudge: .02 }), 'grown planet, 300 km');
    const acts = await B.page.evaluate(async ([lat, lon, n]) => { const { ctx } = window.__kindling, r = Math.PI / 180, c = ctx.grid.locate(Math.cos(lat * r) * Math.cos(lon * r), Math.cos(lat * r) * Math.sin(lon * r), Math.sin(lat * r)), before = Array.from(ctx.view.land.height); ctx.data.send({ god: { type: 'raise', cell: c, radius_km: 25, amount: 300 }, at_step: null }); ctx.data.send({ pause: false }); const t = performance.now(); while (ctx.data.frames < n + 6 && performance.now() - t < 90000) await new Promise(r => setTimeout(r, 200)); ctx.data.send({ pause: true }); ctx.clock.pause(); await new Promise(r => setTimeout(r, 1500)); return { c, frames: ctx.data.frames, before }; }, [p.lat + 12, p.lon, n]);
    const b = await look({ ...p, frame: acts.frames - 1, km: 1, tilt: 0 }), change = await B.page.evaluate(q => { const h = window.__kindling.ctx.view.land.height; let m = 0, k = 0; for (let i = 0; i < h.length; i++) { const d = Math.abs(h[i] - q[i]); if (d > 5) k++; m = Math.max(m, d); } return { m, k }; }, acts.before); say('   god:', JSON.stringify(change));
    R.add(C.F('a god can raise land', 7, change.m > 50 ? 0 : 1, 0, 'missing', `largest change of height ${change.m} m in ${change.k} cells`), 'grown planet'); for (const k of ['sea', 'river']) judge(R, C.same(k, a.masks[k], b.masks[k], 7, `land far from a god's hand holds still: ${k}`), 'grown planet, 1 km', a, b); judge(R, [...['road', 'field'].map(k => C.jumps(k, a.masks[k], b.masks[k])), ...C.fieldClear(b), C.dry(b)].flat(), 'grown planet, 1 km', a, b); I.png(file('views', j.id, '.png'), I.strip([far.colour, a.colour, b.colour]));
  }
};
/** Colours of two pictures of one place, but for people, carts and boats, which go about their business. */
const colourSame = (name, a, b) => { const hide = [a, b].flatMap(s => MOVE.map(k => s.masks[k])).filter(Boolean).map(m => I.dilate(m, 6)); let n = 0; for (let i = 0; i < a.colour.a.length; i += 3) if (!hide.some(m => m.a[i / 3] > 20) && Math.abs(a.colour.a[i] - b.colour.a[i]) + Math.abs(a.colour.a[i + 1] - b.colour.a[i + 1]) + Math.abs(a.colour.a[i + 2] - b.colour.a[i + 2]) > 60) n++; return C.F(name, 1, 300 * n / a.colour.a.length, .3, '% of pixels', `${n} px differ`); };
/** Artefacts: flicker, holes, broken pixels. */
async function marks(B, R, s, note) { const { W, H } = s.cam, pic = () => [s.colour, s.holes]; if (s.nudge) R.add(C.flicker(s.colour.a, s.nudge.a, W, H), note, () => [s.colour, s.nudge]); R.add(C.sparks(s.colour.a, W, H), note, () => [s.colour]); if (s.holes) { const near = [], g = new Set(), q = []; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const o = (y * W + x) * 3; if (s.holes.a[o] > 225 && s.holes.a[o + 1] < 40 && s.holes.a[o + 2] > 225 && q.length < 3000) q.push([x, y]); } if (q.length) (await B.call('points', q.flatMap(([x, y]) => [[x, y], [x, y + 3], [x, y - 3]]))).forEach((p, i) => { if (!p) near[Math.floor(i / 3)] = 1; }); q.forEach(([x, y], i) => { if (!near[i]) g.add(y * W + x); }); R.add(C.holes(s.holes.a, W, H, (x, y) => g.has(y * W + x)), note, pic); } }
/** Heights of the drawn river along its longest stretch in sight. */
function runs(s) { const m = s.masks.river, h = s.heights.river; if (!m || !h) return null; const list = I.regions(m, v => v >= 128).list[0]; if (!list || list.n < 200) return null; const long = list.x1 - list.x0 > list.y1 - list.y0, by = new Map(); for (let j = 0; j < h.gh; j++) for (let i = 0; i < h.gw; i++) { const x = i * h.every, y = j * h.every, v = h.a[(j * h.gw + i) * 2]; if (v !== v || m.a[y * m.W + x] < 200) continue; const k = Math.floor((long ? x : y) / 30); (by.get(k) || by.set(k, []).get(k)).push(v); } return C.descends([...by].sort((a, b) => a[0] - b[0]).map(([, l]) => C.median(l)), .3 + .001 * s.cam.dist * 1000); }
/** Where roads meet water in this picture: decks, and road under or over water. Pixels, the largest few. */
function meetings(s) { const { W, H } = s.cam, { road, river, sea, bridge } = s.masks, d = new Float32Array(W * H), out = []; for (let i = 0; i < W * H; i++) d[i] = road.a[i] > 90 && Math.max(river.a[i], sea.a[i]) > 128 ? 1 : 0; for (const [what, l] of [['deck', I.regions(bridge, v => v > 100).list.slice(0, 3)], ['road in water', I.regions({ W, H, a: d }, v => v > 0).list.slice(0, 2)]]) for (const b of l) if (b.n > 2) out.push({ what, x: b.x, y: b.y }); return out; }

const BARE = { cross: 1, camera: 1, plain: 1 };                          // jobs without a browser, done last
const done = j => fs.existsSync(file('done', j.id, '.json'));
async function main() {
  if (args.sheet) return sheet(); let list = await jobs(); if (args.list) return list.forEach(j => say(done(j) ? 'done' : '    ', j.id)); if (args.table) return table(list);
  if (args.again) for (const j of list) fs.rmSync(file('done', j.id, '.json'), { force: true });
  const [a, b] = String(args.shard || '1/1').split('/').map(Number), t0 = Date.now(), limit = (+args.minutes || 8) * 60000, group = j => `${j.rec} ${j.view.W} ${j.view.H} ${j.view.dpr} ${JSON.stringify(j.query || {})}`; let B = null, on = '', failed = 0, over = false; process.once('SIGTERM', () => { over = true; });          // told to stop: the browser is closed by its own rule, and no other is opened
  const mine = list.filter((j, i) => i % b === a - 1 && !done(j));
  try { for (const j of args.only ? mine : mine.sort((p, q) => !!BARE[p.kind] - !!BARE[q.kind])) {
    if (over) break; if (Date.now() - t0 > limit) { say('time is up; run it again to go on'); break; }
    const t = Date.now(), R = new Report(j.id); if (j.kind === 'cross') { let ready = true; for (let i = 1; i <= j.parts; i++) if (!fs.existsSync(file('done', `ladder/${j.ladder}/${i}`, '.json'))) ready = false; if (!ready) continue; }
    else if (!BARE[j.kind] && (!B || on !== group(j))) { if (B) await B.close(); B = null; B = await browse(j.rec === 'sim:' ? 'sim:' : run(j.rec), j.view, { ...(j.rec === 'sim:' ? { seed: 7 } : {}), ...j.query }); on = group(j); }
    try { if (B && !BARE[j.kind]) { B.errors.length = 0; await B.call('weather', !['ladder', 'route', 'time'].includes(j.kind)); } await DO[j.kind](B, j, R); } catch (e) { failed++; say(`FAIL  ${j.id} broke off and is still to be done: ${String(e.stack || e).slice(0, 400)}`); if (B && !BARE[j.kind]) { await B.close().catch(() => {}); B = null; } continue; }
    if (B && !BARE[j.kind]) R.add(C.F('every kind can be examined', 0, B.silent.length, 0, 'kinds', B.silent.length ? `no layer answers ctx.probe for ${B.silent.join(', ')}, so nothing is known about them` : 'all answer'), j.id);
    if (B && !BARE[j.kind]) R.add(C.F('no errors in the console', 0, B.errors.length, 0, 'errors', B.errors[0] || 'none'), j.id);
    const l = R.save({ seconds: Math.round((Date.now() - t) / 1000) }), bad = l.filter(f => f.fail); failed += bad.length; say(`${bad.length ? 'FAIL' : 'pass'}  ${j.id}  (${l.length - bad.length} of ${l.length} checks passed, ${Math.round((Date.now() - t) / 1000)} s)`); for (const f of bad) say(`        ${f.check}: ${f.note} [${f.value} ${f.unit}, limit ${f.limit}] at ${f.at}`);
  } } finally { if (B) await B.close(); }
  const left = list.filter(j => !done(j)).length; say(`${left} jobs left`); process.exitCode = failed || list.some(j => done(j) && JSON.parse(fs.readFileSync(file('done', j.id, '.json'))).findings.some(f => f.fail)) ? 1 : left ? 3 : 0;
}
/** Everything done so far in one table, by check. */
function table(list) {
  const by = new Map(); let n = 0; for (const j of list) { if (!done(j)) continue; n++; for (const f of JSON.parse(fs.readFileSync(file('done', j.id, '.json'))).findings) { const e = by.get(f.check) || by.set(f.check, { check: f.check, law: f.law, looked: 0, failed: 0, worst: null }).get(f.check); e.looked += f.n; e.failed += f.failed; if (!e.worst || f.value > e.worst.value) e.worst = { ...f, job: j.id }; } }
  // a check that looked at nothing proves nothing: whatever could be judged before must be judged again
  const ref = path.join(HERE, 'before.json'); if (n === list.length && !args.only && !args.save && fs.existsSync(ref)) for (const r of JSON.parse(fs.readFileSync(ref))[SET]?.checks || []) if (!by.has(r.check)) by.set(r.check, { check: r.check, law: r.law, looked: 0, failed: 1, worst: { value: 0, unit: '', limit: r.limit, note: 'never judged, although it was in tests/picture/before.json: is the thing drawn at all, and reported by ctx.probe?', job: 'none', at: '' } });
  const rows = [...by.values()].sort((a, b) => (b.failed > 0) - (a.failed > 0) || a.law - b.law || a.check.localeCompare(b.check)); say(`${n} of ${list.length} jobs done. ${rows.filter(r => r.failed).length} of ${rows.length} checks fail.\n`); for (const r of rows) { const w = r.worst; say(`${r.failed ? 'FAIL' : 'pass'}  law ${r.law}  ${r.check.padEnd(42)} ${String(r.failed).padStart(5)} of ${String(r.looked).padEnd(5)} worst ${w.value} ${w.unit} (limit ${w.limit})`); if (r.failed) say(`                ${w.note}\n                ${w.job}, ${w.at}${w.picture ? `, ${path.join(OUT, w.picture)}` : ''}`); }
  if (args.save) { const f = path.resolve(args.save), all = fs.existsSync(f) ? JSON.parse(fs.readFileSync(f)) : {}; all[SET] = { jobs_done: n, jobs: list.length, not_done: list.filter(j => !done(j)).length > 40 ? 'see jobs' : list.filter(j => !done(j)).map(j => j.id), checks: rows.map(r => ({ check: r.check, law: r.law, looked: r.looked, failed: r.failed, worst: r.worst.value, limit: r.worst.limit, unit: r.worst.unit, note: r.worst.note, where: `${r.worst.job}, ${r.worst.at}` })) }; fs.writeFileSync(f, JSON.stringify(all, null, 1) + '\n'); } process.exitCode = rows.some(r => r.failed) ? 1 : n < list.length ? 3 : 0;
}
/** A zoom in one picture, every fourth step at full phone size, eight in a row. */
async function sheet() { const L = new Map(); for (const j of await jobs()) if (j.kind === 'ladder') for (const h of j.heights) if (HEIGHTS.indexOf(h) % 4 === 0) (L.get(j.ladder) || L.set(j.ladder, new Set()).get(j.ladder)).add(h);
  for (const [name, set] of L) { const pics = [...set].sort((a, b) => b - a).filter(h => fs.existsSync(file('keep', `${name}/${h}`, '.gz'))).map(h => ({ W: PHONE.W, H: PHONE.H, a: new Uint8Array(kept(`${name}/${h}`)) })); for (let i = 0; i < pics.length; i += 5) { const f = file('sheets', `${name}-${1 + i / 5}`, '.png'); I.png(f, I.strip(pics.slice(i, i + 5))); say(f); } } }
if (require.main === module) main().catch(e => { console.error(e); process.exit(2); }); else module.exports = { jobs, HEIGHTS };
