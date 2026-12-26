// Entry point. URL parameters:
//   rec=path   recording folder, relative to this page (default: the first of PLACES that exists)
//   live=1     expect a live server at <rec>/live
//   frame, cell | site | lat+lon, height (km), heading, tilt (degrees), hour (0..24, holds the sun)
//   quality=0..3, dpr, without=globe,people (skip layers), shot=1 (screenshots: no adaptive scaling), bare=1 (no panels)
import * as THREE from 'three';
import { App } from './app.js';

const PLACES = ['./recording/', '../recording/', '../runs/latest/', '../runs/fake/'];
const q = new URLSearchParams(location.search), num = k => q.has(k) && q.get(k) !== '' ? +q.get(k) : undefined;
const cover = document.getElementById('cover');

async function find() {
  if (q.get('rec')) return q.get('rec');
  for (const p of PLACES) {
    const ok = await fetch(p + 'manifest.json', { method: 'HEAD' }).then(r => r.ok, () => false);
    if (ok) return p;
  }
  throw new Error('No recording was found. Make one, or add ?rec=folder to the address.');
}

function fail(e) {
  console.error(e);
  cover.classList.add('failed');
  cover.querySelector('p').textContent = e.message;
  window.__kindling.error = e.message;
}

window.__kindling = { ready: () => false };
try {
  if (!document.createElement('canvas').getContext('webgl2')) throw new Error('This browser has no WebGL 2, which the planet needs.');
  const shot = q.has('shot');
  const app = new App(document.getElementById('view'), document.getElementById('ui'), {
    shot, adaptive: !shot, quality: num('quality') ?? null, dpr: num('dpr'), frame: num('frame'),
    without: q.get('without')?.split(',') || [], ...(q.has('hour') ? { sun: 'fixed', hour: num('hour') } : {})
  });
  if (q.has('bare')) document.body.classList.add('bare');
  const place = await find();
  const ctx = await app.open(place, { live: q.has('live') });
  const { rig, clock, grid, bus, data } = ctx;
  document.title = data.manifest.title || 'Kindling';

  /** Put time and camera somewhere, without flying. */
  const go = o => {
    if (o.frame !== undefined) clock.seek(o.frame);
    const dir = new THREE.Vector3(), d = Math.PI / 180;
    let has = true;
    if (o.site !== undefined) grid.dir(data.sites[o.site].cell, dir);
    else if (o.cell !== undefined) grid.dir(o.cell, dir);
    else if (o.lat !== undefined) dir.set(Math.cos(o.lat * d) * Math.cos((o.lon || 0) * d), Math.cos(o.lat * d) * Math.sin((o.lon || 0) * d), Math.sin(o.lat * d));
    else has = false;
    if (has || o.height !== undefined) {
      app.placed = true;
      const face = has ? dir : undefined;
      rig.jump({ dir: face, height_km: o.height, heading: o.heading === undefined ? undefined : o.heading * d, tilt: o.tilt === undefined ? undefined : o.tilt * d });
      if (app.opts.sun !== 'fixed' && has) app.sunLon = Math.atan2(rig.focus.y, rig.focus.x) - (app.opts.hour - 12) * Math.PI / 12;
    }
    app.settled = 0;
  };
  // the address bar keeps the view, so a reload or a shared link comes back to it
  const hash = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  for (const k in hash) hash[k] = +hash[k];
  const start = {};
  for (const k of ['frame', 'cell', 'site', 'lat', 'lon', 'height', 'heading', 'tilt']) { const v = num(k) ?? hash[k]; if (Number.isFinite(v)) start[k] = v; }
  if (start.site !== undefined && !Object.keys(data.sites).length) await new Promise(ok => bus.on('data', e => e.name === 'sites' && ok()));
  go(start);

  Object.assign(window.__kindling, {
    app, ctx, go,
    /** True once exact data is on screen, every layer is in, and a few frames have been drawn since. */
    ready: () => (app.settled || 0) > 4,
    errors: app.errors
  });
  app.run();
  const lift = bus.on('loaded', () => { lift(); cover.classList.add('gone'); setTimeout(() => cover.remove(), 900); });
  if (data.nearest(0)) bus.emit('loaded', {});
  if (!shot) setInterval(() => {
    if (clock.playing || rig.flight || rig.dragging) return;
    const f = rig.focus, d = 180 / Math.PI, r = (x, k) => +x.toFixed(k);
    const s = `#frame=${r(clock.t, 2)}&lat=${r(Math.asin(f.z) * d, 6)}&lon=${r(Math.atan2(f.y, f.x) * d, 6)}&height=${+rig.height_km.toPrecision(5)}&heading=${r(rig.heading * d, 1)}`;
    if (s !== location.hash) history.replaceState(null, '', s);
  }, 1500);
} catch (e) { fail(e); }
