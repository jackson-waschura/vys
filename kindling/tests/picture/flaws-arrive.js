// What one sees in the first seconds after a fast flight, before all is there. Picked up by tools/picture_exam.js. All other pictures of the exam are made when everything has come; the owner looks sooner:
// at Rhyniog the houses and mills stood in dry meadows and the river lay far off, and seconds later it jumped to the mills.
// The page is set as the owner has it, the camera flies as his does, and the answers of the land's workers are let in by hand, some in each picture: so it is as slow as a phone, and the same on every machine,
// and a mask can be taken without the workers getting on meanwhile.
const D = 180 / Math.PI, AT = [0, .1, .2, .35, .5, .75, 1, 1.4, 2, 2.8, 4, 5.5, 7.5, 10], tell = (...a) => { if (process.env.TELL) console.log('tell', ...a); };
const quantile = (l, q) => l.length ? l.sort((a, b) => a - b)[Math.min(l.length - 1, Math.floor(l.length * q))] : 0;
/** Things that stand at water or in it. */
const WET = /^(mill|weir|jetty|boat|bridge|ferry)$/;
/** Hold back what the workers of the land say; `X.run(ms, most)` goes on so long by the page's clock and lets in at most so many answers in each picture. */
const gate = B => B.page.evaluate(() => {
  const X = window.__exam, { ctx } = window.__kindling, S = ctx.land, held = []; if (!S.crew.length) return false; X.open = [];
  for (const c of S.crew) { const w = c.w, on = w.onmessage; w.onmessage = e => { held.push(() => on(e)); }; X.open.push(() => { w.onmessage = on; }); }
  X.ungate = () => { for (const f of X.open.splice(0)) f(); for (const f of held.splice(0)) f(); X.run = null; };
  let turn = 0; X.run = async (ms, most = 1) => { for (let t = 0; t < ms - 1; t += 33) { for (let i = 0; i < 6 && !held.length && S.waiting; i++) await new Promise(f => setTimeout(f, 5)); if (++turn % 2) for (let i = 0; i < most && held.length; i++) held.shift()(); await null; X.idle(33); await new Promise(f => setTimeout(f, 0)); } return [held.length, S.waiting]; }; return true;
});
/** Fly to a town, look again and again while it all comes, then once when it is there. towns: [[name, site, frame, km, tilt]..] */
const arriving = towns => async (B, R, { C, I, save }) => {
  await B.page.evaluate(() => { window.__kindling.app.opts.adaptive = false; }); const K = ['river', 'sea', 'house', 'works', 'bridge'], ITEMS = ['house', 'works', 'bridge'];
  for (const [name, site, frame, km, tilt] of towns) {
    // never near it before: whoever has been there finds its plan and its ground laid out, and nothing comes late. So where it lies is asked from the other side, and each town is come to only once in a browser
    await B.call('go', { lat: 0, lon: 0, frame, km: 9000, tilt: 0, hour: 13 }, 280000); const p = await B.call('home', site); await B.call('go', { lat: p.lat > 0 ? p.lat - 25 : p.lat + 25, lon: p.lon + 30, frame, km: 500, tilt: 0, hour: 13 }, 280000);
    const known = await B.page.evaluate(site => { const { ctx, app } = window.__kindling; app.opts.shot = false; return ctx.region.town?.(site) ? 1 : 0; }, site); if (!await gate(B)) throw new Error('the land has no workers here');
    const seen = []; try {
      await B.page.evaluate(([p, km, tilt]) => { const { ctx } = window.__kindling, d = Math.PI / 180, c = Math.cos(p.lat * d); ctx.rig.flyTo({ dir: new ctx.THREE.Vector3(c * Math.cos(p.lon * d), c * Math.sin(p.lon * d), Math.sin(p.lat * d)), height_km: km, tilt: tilt * d, heading: 0 }); }, [p, km, tilt]);
      for (let i = 0; i < 400 && await B.page.evaluate(async () => { await window.__exam.run(33); return !!window.__kindling.ctx.rig.flight; }); i++);
      let t = 0; for (const at of AT) { const left = await B.page.evaluate(ms => window.__exam.run(ms), (at - t) * 1000); t = at; await B.call('beat', 0); const s = await B.take({ masks: K, items: ITEMS }); seen.push({ at, s, left }); }
    } finally { await B.page.evaluate(() => { window.__exam.ungate?.(); window.__kindling.app.opts.shot = true; }); }
    await B.go({ hour: 13 }); const end = await B.take({ masks: K, items: ITEMS }), { W, H } = end.cam, water = s => { const w = { W, H, a: new Uint8Array(W * H) }; for (let i = 0; i < W * H; i++) w.a[i] = Math.max(s.masks.river.a[i], s.masks.sea.a[i]); return w; }, on = v => v >= 128, off = v => v < 128;
    const here = s => s.items.filter(t => t.kind === 'house' || t.kind === 'works').filter(t => t.alpha > .3 && !t.mark && t.px > 4 && t.py > 4 && t.px < W - 4 && t.py < H - 4), far = s => I.inside(water(s), off), Ew = water(end), Ef = far(end), by = s => { const f = s === end ? Ef : far(s); return new Map(s.items.filter(t => WET.test(t.what) && t.alpha > .3 && t.px > 4 && t.py > 4 && t.px < W - 4 && t.py < H - 4).map(t => [t.kind + t.id, [t, f.a[Math.floor(t.py) * W + Math.floor(t.px)]]])); }, E = by(end);
    let rivers = 0, towns_ = 0, early = 0, worst = [0, null], dock = [0, null]; for (const v of Ew.a) if (v >= 128) rivers++; towns_ = here(end).length;
    for (const { at, s, left } of seen) {
      const n = here(s).length; let a = 0, b = 0, m = 0; if (n) { early++; const w = water(s), f = far(s), p = [], q = []; for (let y = 8; y < H - 8; y++) for (let x = 8; x < W - 8; x++) { const i = y * W + x; if (w.a[i] >= 200) p.push(Math.min(Ef.a[i], 400)); if (Ew.a[i] >= 200) q.push(Math.min(f.a[i], 400)); } a = quantile(p, .95); b = quantile(q, .95); if (Math.max(a, b) > worst[0]) worst = [Math.max(a, b), s, at];
        for (const [id, [t, d]] of by(s)) { const e = E.get(id)?.[1] ?? 0, v = (Math.min(d, 400) - e) * s.cam.mpp; if (v > m) m = v; if (v > dock[0]) dock = [v, s, at, t]; } }
      tell('arrive', name, at, 'known', known, 'things', n, 'water', water(s).a.reduce((p, q) => p + (q > 128), 0), 'of', rivers, 'river off', a.toFixed(1), b.toFixed(1), 'px, things at water off', m.toFixed(1), 'm; held, waiting', left.join(' '));
    }
    const note = `${name}, ${km} km, tilt ${tilt}`; save(name.replace(/\W/g, '-'), ...[seen[0], seen[3], seen[6], seen[9]].map(e => e.s.colour), end.colour);
    R.add(C.F('a town and its river were there to arrive at', 0, towns_ > 5 && rivers > 400 && E.size > 0 ? 0 : 1, 0, 'missing', `${towns_} houses and works, ${rivers} px of water, ${E.size} things at the water; houses in ${early} of ${seen.length} pictures`), note, () => [end.colour]);
    const late = seen.some(e => e.left[1] > 5); R.add(C.F('one came before all was there', 0, known || !late ? 1 : 0, 0, 'missing', known ? 'the town was laid out before' : late ? `${seen[0].left[1]} pieces of land still to come on arrival` : 'nothing was still to come: nothing was tried'), note);
    R.add(C.F('the river does not jump when a town is there already', 3, worst[0], 3, 'px', worst[1] ? `${worst[2]} s after the flight the water lies ${worst[0].toFixed(0)} px (${C.dist(worst[0] * end.cam.mpp)}) from where it stays` : 'in its place'), note, () => [worst[1].colour, water(worst[1]), end.colour, Ew]);
    R.add(C.F('what stands at the water stands there from the first', 5, dock[0], 6, 'm', dock[3] ? `${dock[2]} s after the flight a ${dock[3].what} stands ${dock[0].toFixed(0)} m further from the water than in the end` : `${E.size} things`), note, () => [dock[1].colour, water(dock[1]), end.colour]);
  }
};
module.exports = { jobs: [
  { name: 'arriving at Rhyniog', rec: 'tot', run: arriving([['Rhyniog', 59, 370, .9, 0], ['Aestlan', 15, 370, .35, 50]]) },
  { name: 'arriving at a harbour denokene', rec: 'denokene', run: arriving([['Thardokor', 28, 480, .9, 0], ['Gathuk', 46, 480, .9, 0]]) },
  { name: 'arriving at a harbour citlixco2', rec: 'citlixco2', run: arriving([['Yimukno', 112, 480, .9, 0]]) },
] };
