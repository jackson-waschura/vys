// Before editing: how a planet in the browser is started has changed, see the end of docs/CONTRACTS.md.
// The planet: what this one was made from, and growing another. A dozen causes as sliders, each with what it means for
// the people who will live there. Drafts are rough planets to start from.
import { h, icon, world, desk, fill, clamp, amount, upper, pencil, ask, isLive, calm } from './kit.js';
import { knob } from './god.js';
import { locate } from '../grid.js';
import { available, growHere, goBack } from './home.js';

const pick = (v, ...steps) => { for (let i = 0; i < steps.length; i += 2) if (i + 1 >= steps.length || v < steps[i]) return i + 1 >= steps.length ? steps[i] : steps[i + 1]; };
const span = y => y < .1 ? `${Math.max(1, Math.round(y * 52))} weeks` : y < 1.6 ? `${Math.round(y * 12)} months` : `${amount(Math.round(y * 2) / 2)} years`;
/** Each cause: slider, how to say its value, and what follows from it. Limits as in planet/causes.py. */
export const CAUSES = [
  { k: 'sun', label: 'Sunlight', lo: .6, hi: 1.6, at: 1, f: v => `${Math.round(v * 100)}% of ours`, say: v => pick(v, .85, 'Dim and cold. Fuel decides who lives.', .95, 'Cool. Ice reaches far from the poles.', 1.06, 'Mild, much like home.', 1.2, 'Hot. Farms need water more than wood.', 'Scorching. Only high ground and high latitudes stay livable.') },
  { k: 'tilt', label: 'Lean of the axis', lo: 0, hi: 60, at: 23, f: v => `${Math.round(v)}\u00b0`, say: v => pick(v, 4, 'No seasons. Every place has one weather for ever.', 15, 'Gentle seasons.', 30, 'Proper summers and winters.', 45, 'Hard winters and hot summers, even near the equator.', 'The poles bake all summer and vanish into darkness all winter.') },
  { k: 'year_scale', label: 'Length of the year', lo: .5, hi: 30, at: 1, log: true, f: v => v < 1.5 ? `${Math.round(v * 12)} months` : `${amount(Math.round(v * 2) / 2)} of our years`, say: v => v < 1.5 ? `A winter lasts ${span(v / 4)}. One good harvest can bridge it.` : `A winter lasts ${span(v / 4)}. People need stores, or somewhere else to go.` },
  { k: 'ecc', label: 'Stretch of the orbit', lo: 0, hi: .5, at: .02, f: v => v < .03 ? 'a circle' : `${Math.round((1 + v) / (1 - v) * 100 - 100)}% farther out at its far end`, say: v => pick(v, .06, 'The sun is always about as far away.', .2, 'The whole planet is warmer for part of each year.', 'The whole planet swings between near and far. Nowhere escapes it.') },
  { k: 'water', label: 'Sea', lo: .1, hi: .85, at: .6, f: v => `${Math.round(v * 100)}% of the surface`, say: v => pick(v, .3, 'One dry land with inland seas. Rivers are precious.', .55, 'Large lands with dry hearts.', .72, 'Several lands, wet coasts.', 'Islands. Peoples stay apart for a long time.') },
  { k: 'air', label: 'Thickness of the air', lo: .3, hi: 4, at: 1.2, log: true, f: v => `${(v / 1.2).toFixed(v < 1.2 ? 2 : 1)}\u00d7 ours`, say: v => pick(v, .7, 'Thin. Fires burn poorly, wind has little push, nights are bitter.', 1.7, 'Fires and sails work as you know them.', 'Thick and warm. Wind pushes hard and fire burns fierce.') },
  { k: 'gravity', label: 'Weight of things', lo: 3, hi: 20, at: 9.8, log: true, f: v => `${(v / 9.8).toFixed(2)}\u00d7 ours`, say: v => pick(v, 6, 'Light. Mountains stand tall and loads are easy, but falling hammers are weak.', 13, 'Ordinary weights.', 'Heavy. Low hills, hard hauling, and water that falls with force.') },
  { k: 'day_hours', label: 'Length of a day', lo: 6, hi: 200, at: 24, log: true, f: v => v < 60 ? `${Math.round(v)} hours` : `${amount(Math.round(v / 24 * 2) / 2)} of our days`, say: v => pick(v, 14, 'Quick days, steady warmth, strong bands of wind.', 40, 'Ordinary days and nights.', 'Long nights that freeze and long days that burn.') },
  { k: 'uv', label: 'Harm in the light', lo: 0, hi: 1, at: .1, f: v => pick(v, .15, 'none to speak of', .4, 'some', .7, 'much', 'severe'), say: v => pick(v, .2, 'People can work outside all day.', .5, 'Outdoor work wears people down a little.', 'Working outside by day sickens people. Shade and indoor work pay off.') },
  { k: 'tectonics', label: 'Unrest in the crust', lo: 0, hi: 1, at: .4, f: v => pick(v, .15, 'still', .4, 'quiet', .7, 'restless', 'violent'), say: v => pick(v, .15, 'No quakes and no young mountains. Good ore stays deep.', .5, 'A quake now and then along the edges.', 'Frequent quakes and volcanoes, tall ranges, and ore brought up from below.') },
  { k: 'metal', label: 'Ore in the rock', lo: 0, hi: 1, at: .5, f: v => pick(v, .2, 'hardly any', .45, 'little', .7, 'plenty', 'rich'), say: v => pick(v, .25, 'Machines will be wood, stone and clay.', .6, 'Ore in some places. Whoever has it can trade.', 'Ore in many places.') }
];
/** Yearly mean over the planet from the energy balance `planet` uses for its drafts. Rough. */
export const warmth = c => (340 * c.sun / Math.sqrt(1 - c.ecc ** 2) * .68 - 204 + 14 * Math.log(c.air / 1.2)) / 2;

// ---- pictures ------------------------------------------------------------------------------------------------------------

/** Smooth noise on the sphere, for the sketches only. */
const hash = (a, b, c, s) => { let q = Math.imul(a, 374761393) + Math.imul(b, 668265263) + Math.imul(c, 1274126177) + Math.imul(s, 982451653) | 0; q = Math.imul(q ^ q >>> 13, 1274126177); return ((q ^ q >>> 16) >>> 0) / 4294967296; };
function noise(x, y, z, s) {
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), f = t => t * t * (3 - 2 * t), u = f(x - i), v = f(y - j), w = f(z - k), m = (a, b, t) => a + (b - a) * t, q = (a, b, c) => hash(i + a, j + b, k + c, s);
  return m(m(m(q(0, 0, 0), q(1, 0, 0), u), m(q(0, 1, 0), q(1, 1, 0), u), v), m(m(q(0, 0, 1), q(1, 0, 1), u), m(q(0, 1, 1), q(1, 1, 1), u), v), w);
}
function sketchHeight(seed, water) {
  const s = seed % 100000, f = (x, y, z) => { let v = 0, a = 1, k = 1.7; for (let o = 0; o < 4; o++) { v += a * (noise(x * k + 9, y * k + 9, z * k + 9, s + o) - .5); a *= .52; k *= 2.1; } return v; };
  const v = []; for (let i = 0; i < 600; i++) { const z = 1 - (i + .5) / 300, r = Math.sqrt(1 - z * z), a = i * 2.39996; v.push(f(r * Math.cos(a), r * Math.sin(a), z)); }
  v.sort((a, b) => a - b);
  const sea = v[Math.floor(water * 599)];
  return (x, y, z) => (f(x, y, z) - sea) * 6000;
}
/** A planet as a disc: a draft's own relief if the simulation sent it, else a sketch with the right share of sea. */
function* disc(canvas, c, S, seed, height, n) {
  pencil(canvas, S, S, 2); yield;
  const px = S * 2, im = new ImageData(px, px), r = px / 2 - 2, T = warmth(c), a = c.tilt * Math.PI / 180 * .8, ca = Math.cos(a), sa = Math.sin(a);
  const at = height ? (X, Y, Z) => height[locate(X, Y, Z, n)] : sketchHeight(seed, c.water);
  for (let y = 0; y < px; y++) { if (y % 4 === 3) yield; for (let x = 0; x < px; x++) {
    const u = (x - px / 2 + .5) / r, v = -(y - px / 2 + .5) / r, q = u * u + v * v, o = (y * px + x) * 4;
    if (q > 1) continue;
    const d = Math.sqrt(1 - q), Z = v * ca + u * sa, X = u * ca - v * sa, z = at(d, X, Z), t = T + 14 - 42 * Z * Z - Math.max(0, z) * .006;
    let sh = .5 + .62 * clamp(-u * .55 + v * .45 + d * .7, 0, 1), col = z < 0 ? [64 + z / 200, 104 + z / 130, 118 + z / 150] : t > 27 ? [212, 184, 136] : t > 5 ? [146, 154, 104] : [176, 164, 136];
    if (z >= 0) sh *= 1 + clamp((z - at(d, X + .05, Z - .04)) / 1300, -.28, .3);
    if (t < -2) col = z < 0 ? [186, 204, 210] : [230, 230, 224];
    const e = clamp((1 - Math.sqrt(q)) * r, 0, 1);
    for (let i = 0; i < 3; i++) im.data[o + i] = col[i] * sh;
    im.data[o + 3] = 255 * e;
  } }
  canvas.getContext('2d').putImageData(im, 0, 0);
}
/** The orbit as a workshop drawing: the sun at its focus, the planet with its lean, the four seasons marked. */
function orbit(canvas, c, W, H, phase) {
  const g = pencil(canvas, W, H), T = warmth(c), A = Math.min(W * .41, 210), e = c.ecc, B = Math.min(H * .29, A * .42) * Math.sqrt(1 - e * e), cx = W / 2 + A * e * .5, cy = H * .52, sx = cx - A * e;
  const at = p => [cx + Math.cos(p) * A, cy + Math.sin(p) * B];
  g.strokeStyle = '#6f879b'; g.lineWidth = 1.5; g.setLineDash([7, 5]); g.beginPath(); g.ellipse(cx, cy, A, B, 0, 0, 7); g.stroke(); g.setLineDash([]);
  const s = 9 + 10 * (c.sun - .6), glow = g.createRadialGradient(sx, cy, s * .6, sx, cy, s * 3.4); glow.addColorStop(0, 'rgba(236,196,120,.55)'); glow.addColorStop(1, 'rgba(236,196,120,0)');
  g.fillStyle = glow; g.fillRect(sx - 90, cy - 90, 180, 180); g.fillStyle = '#ecc478'; g.beginPath(); g.arc(sx, cy, s, 0, 7); g.fill();
  g.font = '400 15px "Alegreya Sans", sans-serif'; g.textAlign = 'center'; g.fillStyle = '#b3bfc6';
  if (c.tilt >= 4 && W > 300) { g.fillText('northern winter', clamp(cx + A, 60, W - 60), H - 12); g.fillText('northern summer', clamp(cx - A, 62, W - 60), H - 12); }
  g.fillText(`about ${Math.round(T)}\u00b0C over the year`, W / 2, 20);
  // Kepler: quicker when near
  const mean = phase - Math.PI; let E = mean; for (let i = 0; i < 6; i++) E -= (E - e * Math.sin(E) - mean) / (1 - e * Math.cos(E));
  E += Math.PI;
  const ball = (x, y, r, main) => {
    const a = c.tilt * Math.PI / 180, dx = sx - x, dy = cy - y, l = Math.hypot(dx, dy) || 1;
    g.save(); g.globalAlpha = main ? 1 : .42; g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = T < 2 ? '#c9d2d2' : T > 30 ? '#c79a62' : '#6f98a6'; g.fill(); g.clip();
    g.fillStyle = 'rgba(12,19,28,.72)'; g.beginPath(); g.arc(x - dx / l * r * .75, y - dy / l * r * .75, r * 1.12, 0, 7); g.fill(); g.restore();
    g.globalAlpha = main ? 1 : .5; g.strokeStyle = '#efe7d6'; g.lineWidth = main ? 1.7 : 1.2; g.beginPath(); g.moveTo(x - Math.sin(a) * r * 1.6, y + Math.cos(a) * r * 1.6); g.lineTo(x + Math.sin(a) * r * 1.6, y - Math.cos(a) * r * 1.6); g.stroke();
    g.beginPath(); g.arc(x, y, r, 0, 7); g.stroke(); g.globalAlpha = 1;
  };
  for (let i = 0; i < 4; i++) ball(...at(i * Math.PI / 2), 8, false);
  ball(...at(E), 15, true);
}

/** Causes for a rough draft, tied together the way planet/causes.py ties them. Not the same numbers as there. */
function roll() {
  const n = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()), sig = x => 1 / (1 + Math.exp(-x)), mass = n(), star = n(), age = n();
  const c = { gravity: 9.8 * Math.exp(.34 * mass), tectonics: sig(.55 * mass - .75 * age + .75 * n()), day_hours: 25 * Math.exp(.42 * n()) * (Math.random() < .2 ? 2 + 4 * Math.random() : 1), year_scale: Math.random() < .5 ? Math.exp(.25 * n()) : 2 * Math.pow(15, Math.random()),
    tilt: 60 * sig(-.45 + n()), ecc: .4 * Math.random() ** 3, metal: sig(.1 + .75 * n() + .45 * star), water: .1 + .75 * sig(.45 + .85 * n() - .35 * star), uv: clamp(.1 + .7 * Math.random() ** 1.5, 0, 1) };
  if (c.year_scale > 4) c.tilt = Math.min(c.tilt, 26);
  c.air = Math.max(c.year_scale > 4 ? 1 : .3, 1.15 * Math.exp(.35 * mass + .4 * n()));
  c.sun = 1 + (clamp(18 + 5 * star, 11, 28) - 14 - 7 * Math.log(clamp(c.air, .3, 4) / 1.2)) / 116;
  for (const d of CAUSES) c[d.k] = +clamp(c[d.k], d.lo, d.hi).toPrecision(3);
  return c;
}
/** The two or three causes that stand out, in words. */
function sketch(c) {
  const far = CAUSES.filter(d => d.k !== 'sun').map(d => { const x = d.k === 'uv' ? Math.max(0, c.uv - .35) : d.log ? Math.abs(Math.log(c[d.k] / d.at)) / Math.log(d.hi / d.lo) : Math.abs(c[d.k] - d.at) / (d.hi - d.lo); return [x, d]; }).sort((a, b) => b[0] - a[0]).slice(0, 2);
  return far.map(([, d]) => d.say(c[d.k]).split('. ')[0].replace(/\.$/, '')).join('. ') + '.';
}

export function create(ctx) {
  const { data, bus } = ctx, w = world(ctx), D = desk(ctx);
  const inner = h('div.pad'), body = h('div.scroll', { tabIndex: -1 }, inner);
  let making = false, c = {}, seed = 1, drafts = null, chosen = null, cv = null, phase = .9, knobs = [], busy = false, dirty = true;
  const mine = () => { const m = data.manifest.causes || {}; return Object.fromEntries(CAUSES.map(d => [d.k, clamp(m[d.k] ?? d.at, d.lo, d.hi)])); };
  const pane = D.add({ id: 'planet', title: 'This planet', icon: 'planet', side: 'right', body, key: 'KeyP', onopen: () => show(), onclose: () => { cv = null; }, onback: () => { making = false; show(); } });

  function show() {
    pane.back.hidden = !making; D.title('planet', making ? 'A new planet' : 'This planet');
    cv = h('canvas', { role: 'img', 'aria-label': 'The orbit, the sun and the lean of the planet' }); dirty = true;
    const pic = h('div.orbit', cv);
    if (!making) {
      c = mine();
      const m = data.manifest, facts = [['pop', 'people at its height', Math.max(0, ...(m.summary?.pop || []))], ['designs', 'machines invented', data.designs.length], ['events', 'moments recorded', data.events.length]];
      fill(inner, h('p.lead', m.planet_text || upper(sketch(c))), h('p.dim', m.title), h('div', { style: 'height:12px' }), pic,
        h('div.commit', { style: 'position:static;margin-bottom:0;box-shadow:none' }, h('button.btn', { onclick: () => { making = true; if (!drafts) more(); show(); D.open('planet', { size: 'full' }); } }, icon('planet'), 'Grow another planet')),
        data.inBrowser ? h('button.btn.line', { style: 'width:100%', onclick: () => goBack(ctx) }, 'Back to the recorded planet') : null,
        h('div.facts', facts.map(([, t, n]) => h('div', h('b', amount(n)), h('span', t)))),
        h('h3', 'What it was made from'), CAUSES.map(d => h('div.knob', h('label', d.label, h('output', d.f(c[d.k]))), h('p', d.say(c[d.k])))));
    } else {
      const can = isLive(ctx) && !data.inBrowser ? 'server' : available() ? 'here' : null;
      knobs = CAUSES.map(d => knob(d, c, () => { dirty = true; chosen = null; mark(); }));
      const strip = h('div.drafts', { role: 'group', 'aria-label': 'Drafts' });
      const mark = () => { for (const b of strip.children) b.setAttribute?.('aria-pressed', String(b.draft === chosen && !!chosen)); };
      const cards = () => fill(strip, (drafts || []).map(d => { const k = h('canvas'); const b = h('button.draft', { 'aria-pressed': 'false', onclick: () => { chosen = d; seed = d.seed; Object.assign(c, d.causes); knobs.forEach(x => x.sync()); dirty = true; mark(); } }, k, d.text); b.draft = d; ctx.chore(`draft ${drafts.indexOf(d)}`, () => disc(k, d.causes, 104, d.seed, d.height, d.n_face)); return b; }), drafts ? null : h('p.dim', 'Sketching a few.'));
      cards(); mark(); show.cards = cards;
      const guess = drafts?.[0]?.height ? null : h('p.dim.small', 'These are sketches. The real coasts appear once a planet grows.');
      const go = h('button.btn', { disabled: !can || busy, onclick: () => start(can) }, 'Grow this planet');
      fill(inner, h('div.row', { style: 'justify-content:space-between' }, h('h3', { style: 'margin:0' }, 'Start from a draft'), h('button.btn.quiet', { onclick: () => { drafts = null; cards(); more(); } }, 'Others')), strip, guess,
        pic, h('h3', 'Or set the causes yourself'), knobs, h('p.dim', 'Nothing else is chosen by hand. Coasts, rivers, peoples and machines grow from these and from chance.'),
        can === 'here' ? h('p.dim', { style: 'margin-top:8px' }, 'It will be simulated on this device, on a coarser map than the recordings. Keep this page in front while it grows.') : can ? null : h('div.notice', 'This browser cannot run the simulation. Open the desktop version to grow planets.'),
        h('div.commit', go));
    }
    body.scrollTop = 0;
  }
  async function more() {
    try {
      if (!isLive(ctx) || data.inBrowser) throw 0;
      const a = await ask(ctx, { drafts: { key: Math.floor(Math.random() * 1e9), n: 8 } }, 60000);
      drafts = a.drafts.map(d => ({ ...d, causes: Object.fromEntries(CAUSES.map(x => [x.k, d.causes[x.k]])) }));
    } catch { drafts = Array.from({ length: 6 }, () => { const x = roll(); return { seed: 1 + Math.floor(Math.random() * 2e9), causes: x, text: sketch(x) }; }); }
    if (making) show.cards?.();
  }
  async function start(how) {
    if (!chosen) seed = 1 + Math.floor(Math.random() * 2e9);
    const causes = { ...c };
    if (how === 'here') { busy = true; growHere(ctx, { seed, causes }).catch(() => {}); return; }
    ctx.ui.toast('Growing it. The first moment takes a while.');
    try { await ask(ctx, { new: { seed, causes } }, 6e5); setTimeout(() => location.reload(), 300); } catch (e) { ctx.ui.toast(e.message); }
  }
  const off = bus.on('data', ({ name }) => { if (!making && D.isOpen('planet') && name === 'designs' && !data.live) show(); });
  let at = 0;
  return {
    update(view, dt) {
      if (!cv || !D.isOpen('planet')) return;
      const now = performance.now(), W = body.clientWidth;
      if (W < 50 || body.scrollTop > (making ? 700 : 420) || (!dirty && (calm() || now - at < 33))) return;
      if (!calm() && !dirty) phase += Math.min(.1, (now - at) / 1000) * .55 / Math.pow(Math.max(.5, c.year_scale), .45);
      at = now; dirty = false;
      orbit(cv, c, W, 188, phase % (2 * Math.PI));
    },
    dispose() { off(); }
  };
}
