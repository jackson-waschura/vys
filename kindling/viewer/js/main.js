// Entry point. URL parameters:
//   rec=path   recording folder, relative to this page (default: the first of PLACES that exists)
//   live=1     expect a live server at <rec>/live
//   frame, cell | site | lat+lon, height (km), heading, tilt (degrees), hour (0..24, holds the sun)
//   seed=N with rec=sim: grows planet N in this browser
//   quality=0..3, dpr, without=globe,people (skip layers), shot=1 (screenshots: no adaptive scaling), bare=1 (no panels)
// A page packed by tools/build_artifact.py sets window.KINDLING = {recording, modules, sizes, code}: there the address
// carries nothing but a plain #name (#debug), and the last view is remembered in localStorage instead.
import * as THREE from 'three';
import { App } from './app.js';

const PLACES = ['./recording/', '../recording/', '../runs/latest/', '../runs/fake/'];
const q = new URLSearchParams(location.search), num = k => q.has(k) && q.get(k) !== '' ? +q.get(k) : undefined;
const cover = document.getElementById('cover'), page = window.KINDLING, log = window.__klog;
const MB = n => n > 999e3 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`;

async function find() {
  if (page?.recording) return page.recording;
  if (q.get('rec')) return q.get('rec');
  for (const p of PLACES) {
    const ok = await fetch(p + 'manifest.json', { method: 'HEAD' }).then(r => r.ok, () => false);
    if (ok) return p;
  }
  throw new Error('No recording was found. Make one, or add ?rec=folder to the address.');
}

function fail(e) {
  console.error(e);
  window.__kindling.error = e.message;
  log?.fatal(e.message);
}

// ---- the last view, for a page whose address may not carry it ----
const KEY = 'kindling.view'; let last = '';
const kept = { get() { try { const v = JSON.parse(localStorage.getItem(KEY)); localStorage.removeItem(KEY); return v || {}; } catch { return {}; } },
  set(v) { const s = JSON.stringify(v); if (s === last) return; last = s; try { localStorage.setItem(KEY, s); } catch { /* not allowed here; the page works without */ } } };

if (log) log.begun = true;
let app = null, timer = 0, lost = [], home = null, left = {};          // left: where the recording was when a planet of one's own took over
/** Cover text while bytes arrive. */
function progress({ got, need, what }) {
  if (!cover.isConnected || cover.classList.contains('gone')) return;
  const share = need ? Math.min(1, got / need) : 0;
  const text = what === 'simulation' ? (need ? `Loading the simulation, ${Math.round(share * 100)} %` : 'Loading the simulation and growing a planet')
    : need ? `Unrolling the planet, ${MB(got)} of ${MB(need)}` : 'Unrolling the planet';
  log?.progress(text, share);
}
function lift() {
  cover.classList.add('gone');
  setTimeout(() => { if (cover.classList.contains('gone')) cover.remove(); }, 900);
  log?.up();
}
function drop() { cover.classList.remove('gone', 'failed'); document.body.append(cover); }

/** Take down what is there and begin again on a fresh canvas. */
async function again(place, opts, tries = 0) {
  clearInterval(timer);
  window.__kindling.ready = () => false;
  drop(); progress({ need: 0, what: place === 'sim:' ? 'simulation' : 'planet' });
  await new Promise(r => setTimeout(r, 60));                  // let the cover be seen before the work starts
  const old = document.getElementById('view'), canvas = old.cloneNode(false), ui = document.getElementById('ui');
  app?.close();
  old.replaceWith(canvas);
  for (const s of [...ui.children]) if (s.dataset.slot) s.replaceChildren(); else s.remove();
  try { await start(place, opts); } catch (e) {
    // a chip that has just dropped the page may need a moment before it takes it back
    if (opts.quality !== 0 || tries >= 4 || !/WebGL context/.test(e.message)) return fail(e);
    await new Promise(r => setTimeout(r, 500 * 2 ** tries));
    return again(place, opts, tries + 1);
  }
}

window.__kindling = { ready: () => false };

async function start(place, more = {}) {
  const shot = q.has('shot'), sim = place === 'sim:';
  const canvas = document.getElementById('view');
  const view = more.view || (page && !sim ? kept.get() : {});
  app = new App(canvas, document.getElementById('ui'), {
    shot, adaptive: !shot, quality: more.quality ?? num('quality') ?? null, dpr: num('dpr'), frame: num('frame') ?? view.frame, sizes: sim ? {} : page?.sizes,
    without: q.get('without')?.split(',') || [], ...(q.has('hour') ? { sun: 'fixed', hour: num('hour') } : {})
  });
  window.__kindling.app = app;
  if (q.has('bare')) document.body.classList.add('bare');
  const { bus } = app;
  bus.on('progress', progress);
  let shown = false;
  const first = () => { if (!shown) { shown = true; lift(); } };
  bus.on('loaded', first);
  bus.on('open', ({ url, seed, causes }) => {
    if (!sim) left = where(app);
    again(url === 'sim:' ? url : home, url === 'sim:' ? { seed: seed ?? Math.floor(Math.random() * 1e6), causes } : { view: left });
  });
  bus.on('contextlost', () => {
    // a phone does this to pages left in the background, so only losses close together mean that something is wrong
    const now = performance.now();
    lost = [...lost.filter(t => now - t < 180000), now];
    console.error(`The graphics chip dropped the page (${lost.length} in three minutes). Starting the picture again at the lowest quality.`);
    if (lost.length > 3) return fail(new Error('The graphics chip has dropped the page four times. Close other tabs, then open it again.'));
    // a simulated planet lives in a worker of its own: it goes on there, and only the picture is made anew. If it had not begun yet, it begins again
    const m = app.data?.manifest, kept = sim ? app.data?.keepSim() : null, ran = kept ? !kept.state.paused : true;
    again(place, { view: where(app), quality: 0, time: { playing: app.clock?.playing, speed: app.clock?.speed || 1 }, seed: more.seed, causes: sim ? m?.causes : undefined, kept, ran });
  });
  const mine = app, ctx = await app.open(place, { live: q.has('live'), seed: more.seed ?? num('seed'), causes: more.causes, kept: more.kept });
  if (!ctx || mine !== app) return;
  const { rig, clock, grid, data } = ctx;
  document.title = page ? document.title : data.manifest.title || 'Kindling';

  /** Put time and camera somewhere, without flying. */
  const go = o => {
    if (o.frame !== undefined) clock.seek(o.frame);
    const dir = new THREE.Vector3(), d = Math.PI / 180;
    let has = true;
    if (o.site !== undefined) has = !!ctx.home(o.site, dir);
    else if (o.cell !== undefined) grid.dir(o.cell, dir);
    else if (o.lat !== undefined) dir.set(Math.cos(o.lat * d) * Math.cos((o.lon || 0) * d), Math.cos(o.lat * d) * Math.sin((o.lon || 0) * d), Math.sin(o.lat * d));
    else has = false;
    if (has || o.height !== undefined) {
      mine.placed = true;
      const face = has ? dir : undefined;
      rig.jump({ dir: face, height_km: o.height, heading: o.heading === undefined ? undefined : o.heading * d, tilt: o.tilt === undefined ? undefined : o.tilt * d });
      if (has) mine.sunLon = Math.atan2(rig.focus.y, rig.focus.x) - (mine.opts.hour - 12) * Math.PI / 12;
    }
    mine.settled = 0;
  };
  // the address bar keeps the view, so a reload or a shared link comes back to it
  const hash = page || sim ? view : Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  const begin = {};
  for (const k of ['frame', 'cell', 'site', 'lat', 'lon', 'height', 'heading', 'tilt']) { const v = num(k) ?? (hash[k] === undefined || hash[k] === '' ? undefined : +hash[k]); if (Number.isFinite(v)) begin[k] = v; }
  if (begin.site !== undefined && !Object.keys(data.sites).length) await new Promise(ok => bus.on('data', e => e.name === 'sites' && ok()));
  go(begin);
  // a river keeps a town off the middle of its cell: aim again once the land is here to tell, unless somebody has moved since
  if (begin.site !== undefined) {
    const aim = () => { if (mine !== app || mine.touched || rig.flight) return; if (ctx.land.now) go({ site: begin.site }); else setTimeout(aim, 100); };
    setTimeout(aim, 100);
  }

  Object.assign(window.__kindling, {
    app, ctx, go, error: undefined,
    /** True once exact data is on screen, every layer is in, and a few frames have been drawn since. */
    ready: () => (mine.settled || 0) > 4,
    errors: app.errors
  });
  app.run();
  if (data.nearest(clock.t)) first();
  if (more.time) { clock.setSpeed(more.time.speed); if (more.time.playing) clock.play(); }
  if (sim && !more.kept) { data.send({ pause: false }); clock.play(); } else if (sim && more.ran) { if (document.hidden) data.napping = true; else data.send({ pause: false }); }
  if (location.hash === '#debug') debug(ctx);
  if (!shot && !sim) timer = setInterval(() => {
    if (clock.playing || rig.flight || rig.dragging) return;
    const v = where(mine);
    if (page) return kept.set(v);
    const s = '#' + Object.entries(v).map(([k, x]) => `${k}=${x}`).join('&');
    if (s !== location.hash && location.hash !== '#debug') history.replaceState(null, '', s);
  }, 1500);
}

function where(a) {
  const { rig, clock } = a;
  if (!rig || !clock) return {};
  const f = rig.focus, d = 180 / Math.PI, r = (x, k) => +x.toFixed(k);
  return { frame: r(clock.t, 2), lat: r(Math.asin(f.z) * d, 6), lon: r(Math.atan2(f.y, f.x) * d, 6), height: +rig.height_km.toPrecision(5), heading: r(rig.heading * d, 1), tilt: r(rig.tilt() * d, 1) };
}
const debug = ctx => import('./ui/debug.js').then(m => m.open(ctx), e => console.error('the debug panel did not load', e));
addEventListener('hashchange', () => { if (location.hash === '#debug' && window.__kindling.ctx) debug(window.__kindling.ctx); });

try {
  if (!document.createElement('canvas').getContext('webgl2')) throw new Error('This browser has no WebGL 2, which the planet needs.');
  home = await find();
  const from = home;
  if (home === 'sim:') home = PLACES[0];
  await start(from);
} catch (e) { fail(e); }
