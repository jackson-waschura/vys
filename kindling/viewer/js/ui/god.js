// Acting on the planet: pick what, put the stitched ring where, set how much, do it. What cannot be undone has to be
// held down. In a recording there is nobody to act on, and the panel says so.
import * as THREE from 'three';
import { M } from '../grid.js';
import { h, icon, world, desk, fill, amount, count, plural, upper, clamp, ask, isLive } from './kit.js';
import { thumb } from './drawing.js';

const km = v => `${amount(v)} km`, pct = v => `${Math.round(v * 100)}%`;
const R = (lo, hi, at, label = 'How wide') => ({ k: 'radius_km', label, lo, hi, at, log: true, f: km });
const A = (label, lo, hi, at, f, o = {}) => ({ k: 'amount', label, lo, hi, at, f, ...o });
/** type: [name, what it does, grave?, sliders] */
const ACTS = {
  raise: ['Raise land', 'Pushes the ground up. The sea keeps its water, so other coasts may flood.', 0, [R(5, 200, 30), A('How high', 20, 4000, 400, v => `${amount(v)} m`, { log: true })]],
  lower: ['Sink land', 'Presses the ground down. Below the sea it becomes sea.', 0, [R(5, 200, 30), A('How deep', 20, 4000, 400, v => `${amount(v)} m`, { log: true })]],
  river: ['Cut a river', 'Opens a channel from here down to the sea. It carries the water of the land around it.', 0, [R(3, 60, 8, 'Water drawn from'), A('How deep the spring', 5, 800, 40, v => `${amount(v)} m`, { log: true })]],
  ore: ['Bury ore', 'Puts ore in the ground for someone to find.', 0, [R(3, 80, 15), A('How much', 100, 50000, 3000, v => `${amount(v)} thousand t`, { log: true })]],
  climate: ['Change the sky', 'Changes the sun and the sea for the whole planet. The weather follows over months and years.', 1, [{ k: 'd_temp', label: 'Warmer or colder', lo: -15, hi: 15, at: 0, f: v => `${v > 0 ? '+' : ''}${v.toFixed(1)}\u00b0C` }, { k: 'sea_m', label: 'Sea level', lo: -500, hi: 500, at: 0, f: v => `${v > 0 ? '+' : ''}${Math.round(v)} m` }]],
  drought: ['Drought', 'Takes the water out of the ground. It needs months of rain to come back.', 1, [R(10, 300, 80), A('How dry', .1, 1, .9, pct)]],
  flood: ['Flood', 'Fills the low ground with water. It drains away over the following weeks.', 1, [R(5, 120, 25), A('How deep', .5, 30, 4, v => `${amount(v)} m`, { log: true })]],
  fault: ['Break the crust', 'Cuts a piece of crust loose. Its edge will slip and shake for ever after.', 1, [R(15, 250, 60), A('How fast it grinds', .1, 1, .7, pct)]],
  quake: ['Quake', 'Strains the crust until it gives way next week.', 1, [R(5, 120, 35), A('How strong', .3, 1, 1, pct)]],
  eruption: ['Volcano', 'Opens a volcano. It buries what is near and dims the sky, and leaves good soil behind.', 1, [A('How big', .05, 1, .4, v => v > .8 ? 'dims the whole planet' : v > .4 ? 'huge' : v > .15 ? 'large' : 'small')]],
  meteor: ['Falling star', 'A rock from space: a crater, fires, and a long winter of dust if it is large.', 1, [A('How wide the rock', 20, 5000, 500, v => v >= 1000 ? `${(v / 1000).toFixed(1)} km` : `${Math.round(v)} m`, { log: true })]],
  plague: ['Sickness', 'Everyone in reach may fall ill. It spreads and fades by itself from there.', 1, [R(5, 200, 40), A('How severe', .1, 1, .7, pct)]],
  strike: ['Lightning', 'Strikes a place and may set it on fire. Or strikes one person.', 1, [R(1, 40, 6), A('Danger at the centre', 0, 1, .3, pct)], 'person'],
  protect: ['Mend', 'Heals people, clears air and water, calms the crust. Once; it does not last by itself.', 0, [R(5, 300, 40), A('How complete', .1, 1, 1, pct)]],
  inspire: ['Inspire', 'Bends characters for good. Children inherit it.', 0, [R(2, 100, 15), A('How strongly', -1.5, 1.5, .6, v => `${v < 0 ? 'less' : 'more'}, ${Math.abs(v) < .4 ? 'a little' : Math.abs(v) < 1 ? 'clearly' : 'very much'}`)], 'person'],
  move: ['Carry someone', 'Carries a person, and all they know, to another place.', 0, [{ k: 'party', label: 'Taking along', lo: 0, hi: 100, at: 0, whole: true, f: v => v ? plural(v, 'other') : 'nobody' }], 'person!'],
  gift: ['Leave a machine', 'Leaves a working machine in a field. Nobody understands it yet.', 0, []]
};
const GROUPS = [['The land', ['raise', 'lower', 'river', 'ore']], ['The sky', ['climate', 'drought', 'flood', 'meteor']], ['The deep', ['fault', 'quake', 'eruption']], ['The living', ['protect', 'inspire', 'move', 'gift', 'plague', 'strike']]];
const TRAITS = { curious: 'Curious', bold: 'Bold', greedy: 'Greedy', loyal: 'Loyal', patient: 'Patient', harsh: 'Harsh', wander: 'Restless', teach: 'Eager to teach' };

export function create(ctx) {
  const { data, clock, bus, rig, grid } = ctx, w = world(ctx), D = desk(ctx);
  const inner = h('div.pad'), body = h('div.scroll', { tabIndex: -1 }, inner);
  let act = null, vals = {}, spot = null, target = null, only = false, trait = 'curious', slot = 4, design = null, whereEl = null, lastPerson = -1, wasOpen = false;
  const ring = makeRing(ctx);
  const pane = D.add({ id: 'act', title: 'Act', icon: 'act', side: 'left', body, key: 'KeyG', onopen: () => show(), onclose: () => { ring.show(false); D.placing = false; }, onback: () => { act = null; show(); } });

  const needsPlace = () => act && act !== 'climate' && !(only && ['strike', 'inspire'].includes(act));
  const past = () => isLive(ctx) && !clock.follow && clock.t < clock.n - 2.5;
  const reach = () => act === 'meteor' ? vals.amount * .01 : act === 'eruption' ? 10 + 50 * vals.amount : vals.radius_km || 2;     // the crater, the ash
  const place = () => spot || { dir: rig.focus, cell: grid.locate(rig.focus.x, rig.focus.y, rig.focus.z) };

  function show() {
    const live = isLive(ctx);
    wasOpen = live;
    if (!live) act = null;
    pane.back.hidden = !act;
    D.title('act', act ? ACTS[act][0] : 'Act');
    D.placing = needsPlace() || false;
    ring.show(D.placing); whereEl = null;
    fill(inner, act ? form() : [live ? h('p.dim', 'Everything you do goes into the story, and history carries on from it.') : recorded(), GROUPS.map(([t, ks]) => [h('h3', t), h('div.palette', ks.map(k => h('button' + (ACTS[k][2] ? '.grave' : ''), { disabled: !live, onclick: () => choose(k) }, icon(k), ACTS[k][0])))])]);
    body.scrollTop = 0;
  }
  const recorded = () => h('div.notice', h('p', h('b', 'This is a recording.')), h('p', 'It already happened, so nothing here can change it. Grow a planet of your own and all of these work.'), h('button.btn', { onclick: () => D.open('planet', { focus: true, size: 'full' }) }, 'Grow a planet'));
  function choose(k) {
    act = k; spot = null; vals = Object.fromEntries(ACTS[k][3].map(p => [p.k, p.at]));
    target = lastPerson; only = ACTS[k][4] === 'person!' ; design = null;
    show();
    if (D.mode === 'sheet') D.open('act', { size: 'half' });
  }
  function form() {
    const [, text, grave, knobs, who] = ACTS[act], out = [h('p', text)];
    if (who) {
      const named = target >= 0 && data.cast[target];
      if (who === 'person!') out.push(named ? h('p', { style: 'margin-top:10px' }, h('b', w.person(target)), ' will be carried to the ring.') : h('div.notice', h('p', 'First choose who. Tap a person or a settlement, open one of its people, then come back here.'), h('button.btn.line', { onclick: () => D.open('look', { focus: true }) }, 'Find someone')));
      else if (named) out.push(h('div.chips', { role: 'radiogroup', 'aria-label': 'Who' }, [[false, 'Everyone in the ring'], [true, `Only ${w.person(target)}`]].map(([v, t]) => h('button.chip', { role: 'radio', 'aria-checked': String(only === v), onclick: () => { only = v; show(); } }, t))));
    }
    if (act === 'inspire') out.push(h('h3', 'To be more'), h('div.chips', { role: 'radiogroup', 'aria-label': 'Trait' }, Object.keys(TRAITS).map(k => h('button.chip', { role: 'radio', 'aria-checked': String(trait === k), onclick: () => { trait = k; show(); } }, TRAITS[k]))));
    if (act === 'ore') out.push(h('div.knob', h('label', { htmlFor: 'whichore' }, 'Which ore'), h('select', { id: 'whichore', onchange: e => { slot = +e.target.value; } }, Array.from({ length: 12 }, (_, i) => { const m = w.material(i + 4); return h('option', { value: i + 4, selected: slot === i + 4 }, upper(m.name)); }))));
    if (act === 'gift') { const ds = data.designs.slice(-40).reverse(); out.push(h('h3', 'Which machine'), ds.length ? h('div.drafts', ds.map(d => h('button.draft', { 'aria-pressed': String(design === d), onclick: () => { design = d; show(); } }, thumb(ctx, d, 140, 96), upper(d.name)))) : h('p.dim', 'No machine is known yet. Wait until someone invents one.')); }
    for (const p of knobs) if (!(only && p.k === 'radius_km')) out.push(knob(p, vals, () => ring.dirty = true));
    if (needsPlace()) out.push(whereEl = h('p.dim'));
    if (past()) out.push(h('div.notice', h('p', data.inBrowser ? `You are looking at ${w.short(clock.step).toLowerCase()}. Acting now takes the planet back to that moment, and what came after is forgotten.` : `You are looking at ${w.short(clock.step).toLowerCase()}. Acting now starts a new branch of history there. The old one is kept.`), h('button.btn.line', { onclick: () => { clock.seek(clock.n - 1); clock.play(); clock.follow = true; show(); } }, 'Go to the newest moment')));
    const danger = grave || (past() && data.inBrowser), ready = !(act === 'move' && !(target >= 0)) && !(act === 'gift' && !design);
    const go = h('button.btn' + (danger ? '.grave.hold' : ''), { disabled: !ready }, h('span', danger ? `Hold to ${VERB[act] || 'rewrite history from here'}` : 'Do it here'));
    if (danger) holdToDo(go, () => doIt(go)); else go.addEventListener('click', () => doIt(go));
    out.push(h('div.commit', go));
    return out;
  }
  async function doIt(btn) {
    const a = { type: act };
    for (const k in vals) a[k] = vals[k];
    const p = place();
    if (act === 'climate') { if (!a.d_temp) delete a.d_temp; if (!a.sea_m) delete a.sea_m; if (!a.d_temp && !a.sea_m) return ctx.ui.toast('Move one of the sliders first.'); }
    else if (act === 'move') { a.uid = target; a.to_cell = p.cell; }
    else if (only) a.uid = target;
    else a.cell = p.cell;
    if (act === 'ore') a.mineral = slot - 4;
    if (act === 'inspire') a.temper = trait;
    if (act === 'gift') a.design = { part: design.part, orient: design.orient, mat: design.mat };
    btn.disabled = true;
    const back = past() ? Math.round(clock.step) : null;
    try {
      await ask(ctx, { god: a, at_step: back });
      ctx.ui.toast(`${ACTS[act][0]}: done. Watch what follows.`);
      ring.flash();
      clock.live = true; clock.play(); clock.follow = true;
    } catch (e) { ctx.ui.toast(upper(e.message)); }
    btn.disabled = false;
  }

  const offs = [
    bus.on('tap', ({ x, y }) => { if (D.placing) { const g = ctx.groundAt(x, y); if (g) { spot = g; ring.dirty = true; } } }),
    bus.on('select', s => { if (s.kind === 'person') lastPerson = s.id; }),
    bus.on('live', () => { if (D.isOpen('act') && isLive(ctx) !== wasOpen) show(); })
  ];
  let at = 0, seenPast = false;
  return {
    update(view) {
      if (!D.placing) return;
      const m = rig.mouse;
      if (!spot && m && !m.touch && !rig.dragging && matchMedia('(hover: hover)').matches) { const g = ctx.groundAt(m.x, m.y); if (g) { ring.set(g.dir, reach(), view); hint(g.cell); return; } }
      const p = place();
      ring.set(p.dir, reach(), view);
      hint(p.cell);
    },
    dispose() { offs.forEach(f => f()); ring.dispose(); }
  };
  function hint(cell) {
    const now = performance.now();
    if (now - at < 250 || !whereEl) return;
    at = now;
    const L = data.land(clock.t), z = L ? L.height[cell] : 0;
    whereEl.textContent = `${spot ? 'The ring is set' : 'The ring is in the middle of the view. Turn the planet under it, or tap a place'}: ${z >= 0 ? `land, ${count(z)} m up` : `sea, ${count(-z)} m deep`}.`;
    if (seenPast !== past()) { seenPast = past(); show(); }
  }
}
const VERB = { climate: 'change the sky', drought: 'dry it out', flood: 'flood it', fault: 'break it', quake: 'shake it', eruption: 'open it', meteor: 'let it fall', plague: 'let it spread', strike: 'strike' };

/** A labelled slider. p: {k, label, lo, hi, at, f, log?, whole?, ends?, say?}; writes vals[p.k]. */
export function knob(p, vals, onchange) {
  const id = 'k' + Math.random().toString(36).slice(2, 8), to = v => p.log ? Math.log(v / p.lo) / Math.log(p.hi / p.lo) : (v - p.lo) / (p.hi - p.lo);
  const from = x => { const v = p.log ? p.lo * Math.pow(p.hi / p.lo, x) : p.lo + (p.hi - p.lo) * x; return p.whole ? Math.round(v) : +v.toPrecision(3); };
  const out = h('output', { htmlFor: id }), note = p.say ? h('p') : null, range = h('input', { type: 'range', id, min: 0, max: 1, step: .005 });
  const show = () => { const v = vals[p.k], t = p.f(v); out.textContent = t; range.setAttribute('aria-valuetext', t); if (note) note.textContent = p.say(v); };
  range.value = to(vals[p.k]);
  range.addEventListener('input', () => { let v = from(+range.value); if (p.lo < 0 && Math.abs(+range.value - to(0)) < .02) v = 0; vals[p.k] = v; show(); onchange?.(p.k); });
  show();
  const el = h('div.knob', h('label', { htmlFor: id }, p.label, out), range, note);
  el.sync = () => { range.value = to(vals[p.k]); show(); };
  el.say = show;
  return el;
}

export function holdToDo(btn, done, ms = 1100) {
  let raf = 0, t0 = 0;
  const stop = () => { cancelAnimationFrame(raf); t0 = 0; btn.style.setProperty('--p', 0); };
  const run = now => { const p = clamp((now - t0) / ms, 0, 1); btn.style.setProperty('--p', p); if (p >= 1) { stop(); done(); } else raf = requestAnimationFrame(run); };
  const start = e => { if (btn.disabled || t0) return; e.preventDefault(); t0 = performance.now(); raf = requestAnimationFrame(run); };
  btn.addEventListener('pointerdown', e => { btn.setPointerCapture?.(e.pointerId); start(e); });
  for (const k of ['pointerup', 'pointercancel', 'blur']) btn.addEventListener(k, stop);
  btn.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.stopPropagation(); if (!e.repeat) start(e); else e.preventDefault(); } });
  btn.addEventListener('keyup', stop); btn.addEventListener('contextmenu', e => e.preventDefault());
}

/** A ring of stitches laid on the ground, a constant few pixels wide. */
function makeRing(ctx) {
  const N = 72, geo = new THREE.BufferGeometry(), pos = new Float32Array(N * 4 * 3), idx = [];
  for (let i = 0; i < N; i++) { const o = i * 4; idx.push(o, o + 1, o + 2, o + 2, o + 1, o + 3); }
  const attr = new THREE.BufferAttribute(pos, 3); attr.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position', attr); geo.setIndex(idx);
  const mat = new THREE.MeshBasicMaterial({ color: '#efe7d6', side: THREE.DoubleSide, transparent: true, depthWrite: false, depthTest: false }), mesh = new THREE.Mesh(geo, mat);
  mesh.visible = false; mesh.frustumCulled = false; mesh.renderOrder = 20;
  ctx.scene.add(mesh);
  const u = new THREE.Vector3(), v = new THREE.Vector3(), p = new THREE.Vector3(), c = new THREE.Vector3(), last = new THREE.Vector3(), eye = new THREE.Vector3();
  let lastR = 0, lastPx = 0, land = null, bright = 1;
  return {
    dirty: true,
    show(on) { mesh.visible = on; this.dirty = true; },
    flash() { bright = 0; },
    set(dir, km, view) {
      if (bright < 1) { bright = Math.min(1, bright + .03); mat.opacity = .25 + .75 * Math.abs(Math.cos(bright * Math.PI * 3)); }
      if (!this.dirty && last.distanceToSquared(dir) < 1e-16 && lastR === km && Math.abs(view.px / lastPx - 1) < .04 && land === view.land && eye.distanceToSquared(ctx.rig.eye) < (view.px * 4) ** 2) return;
      this.dirty = false; eye.copy(ctx.rig.eye); last.copy(dir); lastR = km; lastPx = view.px; land = view.land;
      const a = Math.min(Math.max(km / 300, view.px * 16), 2.6), S = ctx.surface, wide = Math.max(view.px * 1.7, 1e-9), lift = view.px * 3 + 2 * M;
      c.copy(dir).multiplyScalar(S.radius(dir)); mesh.position.copy(c);
      u.set(-dir.y, dir.x, 0); if (u.lengthSq() < 1e-9) u.set(1, 0, 0); u.normalize(); v.crossVectors(dir, u);
      let o = 0;
      let seen = true;
      for (let i = 0; i < N; i++) for (const e of [0, .62]) for (const s of [-1, 1]) {
        const t = (i + e) / N * Math.PI * 2, r = a + s * wide;
        p.copy(dir).multiplyScalar(Math.cos(r)).addScaledVector(u, Math.sin(r) * Math.cos(t)).addScaledVector(v, Math.sin(r) * Math.sin(t)).normalize();
        if (e === 0 && s < 0) seen = p.dot(eye) > 1.002;
        if (!seen) p.set(0, 0, 0); else p.multiplyScalar(S.radius(p) + lift).sub(c);       // nothing beyond the horizon
        pos[o++] = p.x; pos[o++] = p.y; pos[o++] = p.z;
      }
      attr.needsUpdate = true;
    },
    dispose() { ctx.scene.remove(mesh); geo.dispose(); mat.dispose(); }
  };
}
