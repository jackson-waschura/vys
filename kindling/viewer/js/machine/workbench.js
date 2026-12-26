// workbench.html: every design of a recording on a turntable, what each part is, and what the workshop measured.
// Page parameters: rec=<folder> (default: the first that exists), #<design id>.
import { Show } from './show.js';
import { PROBES, conditions } from './compile.js';

const PLACES = ['./recording/', '../recording/', '../runs/latest/', '../runs/fake/'];
const PLACE = ['Still air', 'Slow river', 'Fast river', 'Breeze', 'Gale', 'River and breeze', 'Hard frost', 'Frost and wind'];
const EFFECT = { crush: ['grinds', 't a week'], cut: ['cuts', 't a week'], lift: ['raises', 'thousand t of water by 1 m a week'], warm: ['gives', 'kW of warmth'], smelt: ['melts or fires', 't a week'], haul: ['pulls with', 'kW'], press: ['presses', 't a week'], spin: ['spins', 't of thread a week'] };
const PART = {
  beam: ['beam', 'beams', 'Holds the rest in place.'], plate: ['wall', 'walls', 'Keeps heat, water or wind where it is wanted.'], shaft: ['shaft', 'shafts', 'Carries turning from one part to the next.'],
  wheel: ['wheel', 'wheels', 'Its weight keeps the motion steady; its rim gives a long lever.'], gear: ['gear', 'gears', 'Large and toothed. Against a small gear it trades speed for force.'], pinion: ['small gear', 'small gears', 'Turns faster than the large gear it meshes with.'],
  crank: ['crank', 'cranks', 'Makes turning into to and fro, or the other way round.'], paddle: ['paddle or sail', 'paddles or sails', 'Catches the river or the wind.'], handle: ['handle', 'handles', 'Where people push.'],
  hammer: ['hammer', 'hammers', 'Rises slowly, falls fast.'], blade: ['saw blade', 'saw blades', 'Cuts wood when it moves.'], stone: ['grindstone', 'grindstones', 'Grinds what is poured between its faces.'], screw: ['screw', 'screws', 'Lifts water or presses as it turns.'],
  drum: ['drum', 'drums', 'Winds rope or thread.'], vessel: ['pot', 'pots', 'Holds water; over a fire, steam under pressure.'], pipe: ['pipe', 'pipes', 'Leads water, air or steam.'], valve: ['one-way flap', 'one-way flaps', 'Lets steam or water through one way only.'],
  piston: ['piston', 'pistons', 'Pushed by steam, or pushes air and water.'], grate: ['fire grate', 'fire grates', 'Burns fuel. Air from below or from bellows makes it hotter.'], weight: ['weight', 'weights', 'Heavy, so it presses down or keeps things swinging.'], spring: ['spring', 'springs', 'Gives back the push it gets.'] };
const $ = s => document.querySelector(s), css = c => `rgb(${c.slice(0, 3).map(x => Math.round((x <= 1 ? x * 255 : x))).join(' ')})`;
function h(tag, a = {}, ...kids) {
  const e = document.createElement(tag); for (const k in a) if (k.startsWith('on')) e.addEventListener(k.slice(2), a[k]); else if (k === 'style' || k.includes('-') || k === 'role' || k === 'colspan' || k === 'scope') e.setAttribute(k, a[k]); else e[k] = a[k];
  e.append(...kids.flat().filter(x => x != null)); return e;
}
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s, num = x => { const a = Math.abs(x); return a >= 1000 ? Math.round(x / 10 ** (Math.floor(Math.log10(a)) - 2)) * 10 ** (Math.floor(Math.log10(a)) - 2) : a >= 100 ? Math.round(x) : a >= 10 ? +x.toFixed(1) : +x.toPrecision(2); };
const say = x => num(x).toLocaleString('en'), watts = p => p >= 1000 ? `${say(p / 1000)} kW` : `${say(p)} W`;
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

let D = [], man, byId, show, small, now = null, picked = null, probe = -1, base = './';
const thumbs = new Map(), waiting = [], env = { speed: 2.5, wind: 7, temp: 15 };

async function start() {
  const q = new URLSearchParams(location.search), asked = q.get('rec');
  for (const p of asked ? [asked.endsWith('/') ? asked : asked + '/'] : PLACES) { try { const r = await fetch(p + 'manifest.json'); if (r.ok) { man = await r.json(); base = p; break; } } catch { /* next */ } }
  if (!man) return oops('No recording was found here. Add ?rec= and the folder of one to the address.');
  try { D = await (await fetch(base + (man.designs || 'designs.json'))).json(); } catch { /* told below */ }
  if (!D?.length) return oops('Nothing has been invented in this recording yet.');
  byId = new Map(D.map(d => [d.id, d]));
  const phone = matchMedia('(pointer: coarse)').matches;
  try { show = new Show($('#stage canvas'), man.mats, { transparent: true, shadow: phone ? 1024 : 1536, detail: phone ? .85 : 1.2 }); } catch (e) { console.error(e); return oops('This browser could not start WebGL 2, which the machines are drawn with.'); }
  show.auto = !calm; window.bench = { show, D, pick: open };
  listing(); stage(); addEventListener('hashchange', () => { const d = byId.get(+location.hash.slice(1)); if (d && d !== now) open(d); });
  await open(byId.get(+location.hash.slice(1)) || D[D.length - 1]);
  requestAnimationFrame(loop);
}
const oops = text => { $('#bench').replaceChildren(h('p', { id: 'oops' }, text)); window.bench = { failed: text }; };

// ---- list, small pictures ----------------------------------------------------------------------------------------------
const year = d => Math.floor(d.step / 52) + 1;
function picture(d, w, k) {                                                        // painted when it scrolls into view
  const c = h('canvas', { width: w * 2, height: k * 2 }); c.design = d; c.setAttribute('aria-hidden', 'true'); eyes.observe(c); return c;
}
const eyes = new IntersectionObserver(es => { for (const e of es) { const c = e.target; if (e.isIntersecting) { eyes.unobserve(c); const t = thumbs.get(c.design.id); if (t) blit(c, t); else waiting.push(c); } } }, { rootMargin: '120px' });
const blit = (c, t) => { const s = Math.max(c.width / t.width, c.height / t.height); c.getContext('2d').drawImage(t, (c.width - t.width * s) / 2, (c.height - t.height * s) / 2, t.width * s, t.height * s); };
let painting = false;
async function paint() {
  if (painting) return; const c = waiting.shift(); if (!c) return; if (thumbs.has(c.design.id)) return blit(c, thumbs.get(c.design.id)); if (!c.isConnected) return;
  painting = true;
  try {
    if (!small) { small = new Show(document.createElement('canvas'), man.mats, { dpr: 1, shadow: 512, detail: .5, transparent: true }); small.resize(224, 168); small.auto = false; small.people = false; }
    await small.load(c.design); small.condition(best(c.design)); small.fast = small.goal; small.fire = small.goalFire; small.T = 1.3; small.time = 4; small.pitch = .30; small.yaw = .75; small.zoom = .86; small.dist = small.wantDist = 0; small.frame(1e-4);
    const t = document.createElement('canvas'); t.width = 224; t.height = 168; t.getContext('2d').drawImage(small.canvas, 0, 0, 224, 168); thumbs.set(c.design.id, t); if (thumbs.size > 400) thumbs.delete(thumbs.keys().next().value); blit(c, t);
  } catch (e) { console.warn('picture', c.design.id, e); }
  painting = false;
}
function listing() {
  const rows = [...D].reverse().map(d => { const b = h('button', { className: 'pick', onclick: () => { $('#bench').classList.remove('open'); $('#menu').setAttribute('aria-expanded', 'false'); open(d); } }, picture(d, 76, 60), h('div', {}, h('b', {}, cap(d.name)), h('span', {}, `Year ${year(d).toLocaleString('en')}`))); b.design = d; return b; });
  $('#list').replaceChildren(h('h1', {}, `${D.length} ${D.length === 1 ? 'machine' : 'machines'}`), h('p', {}, 'Newest first. All of them were invented by the people of this planet.'), ...rows);
  $('#menu').onclick = () => { const o = $('#bench').classList.toggle('open'); $('#menu').setAttribute('aria-expanded', o); };
}

// ---- stage -----------------------------------------------------------------------------------------------------------------
function stage() {
  const c = $('#stage canvas'), P = new Map(); let moved = 0, pinch = 0;
  const fit = () => { const r = $('#stage').getBoundingClientRect(); if (r.width && r.height) show.resize(Math.round(r.width), Math.round(r.height)); }; new ResizeObserver(fit).observe($('#stage')); fit();
  c.addEventListener('pointerdown', e => { P.set(e.pointerId, [e.clientX, e.clientY]); c.setPointerCapture(e.pointerId); moved = 0; pinch = 0; $('#bench').classList.remove('open'); });
  c.addEventListener('pointermove', e => {
    const p = P.get(e.pointerId); if (!p) return; const dx = e.clientX - p[0], dy = e.clientY - p[1]; p[0] = e.clientX; p[1] = e.clientY; moved += Math.abs(dx) + Math.abs(dy);
    if (P.size > 1) { const [a, b] = [...P.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) zoom(pinch / d); pinch = d; return; }
    if (moved > 5) { show.auto = false; show.yaw -= dx * .008; show.pitch = Math.min(1.35, Math.max(.04, show.pitch + dy * .006)); }
  });
  const up = e => { if (P.delete(e.pointerId) && e.type === 'pointerup' && moved < 6 && !P.size) { const r = c.getBoundingClientRect(), i = show.pick((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height); const b = show.m?.blocks[i]; choose(b && picked !== keyOf(b) ? keyOf(b) : null); } };
  c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
  c.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(e.deltaY * .0012)); }, { passive: false });
  c.addEventListener('dblclick', () => { show.zoom = 1; show.auto = !calm; });
  c.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') { show.auto = false; show.yaw -= .2; } else if (e.key === 'ArrowRight') { show.auto = false; show.yaw += .2; } else if (e.key === '+' || e.key === '=') zoom(.85); else if (e.key === '-') zoom(1.18); else return; e.preventDefault(); });
  const zoom = k => { show.zoom = Math.min(1.8, Math.max(.28, show.zoom * k)); };
}

// ---- what is known about it -----------------------------------------------------------------------------------------------------
const keyOf = b => `${b.part}/${b.mat}`, partWord = (p, n) => (PART[p] || [p, p + 's'])[n === 1 ? 0 : 1];
const material = (d, slot) => { const m = man.mats.filter(m => m.slot === slot && (m.alive_from_frame || 0) * man.steps_per_frame + man.step0 <= d.step + man.steps_per_frame).pop() || man.mats.find(m => m.slot === slot); return m?.text ? m.text.toLowerCase() : 'something forgotten'; };
/** The test condition in which it works best, as slider positions. */
function best(d) { let k = 0; (d.power || []).forEach((p, i) => { if (p > d.power[k] * 1.001) k = i; }); if (!(d.power?.[k] > 0)) d.effect?.forEach((r, i) => { if (Math.max(...r) > Math.max(...d.effect[k]) * 1.001) k = i; }); const [speed, wind, temp] = PROBES[k]; return { speed, wind, temp, k }; }
const does = (row, all) => { const N = man.names.effects, out = []; row.forEach((v, i) => { if (v > Math.max(1e-3, (all?.[i] || 0) * .004)) { const [verb, unit] = EFFECT[N[i]] || [N[i], '']; out.push(`${verb} ${say(v)} ${unit}`); } }); return out; };
const list = a => a.length < 2 ? a.join('') : `${a.slice(0, -1).join(', ')} and ${a[a.length - 1]}`;

let run = 0;
async function open(d) {
  const mine = ++run; now = d; picked = null; if (location.hash !== `#${d.id}`) history.replaceState(null, '', `#${d.id}`);
  Object.assign(env, best(d)); probe = env.k; facts(d); for (const b of document.querySelectorAll('.pick')) { const on = b.design === d; b.setAttribute('aria-current', on); if (on) b.scrollIntoView({ block: 'nearest' }); }
  if (!(await show.load(d, (d.site_uid ?? d.id) * .37 % 1)) || mine !== run) return; show.zoom = 1; show.auto = !calm; $('#facts').scrollTop = 0; parts(d); weather(); window.bench.ready = d.id;
}
function facts(d) {
  const knob = (k, name, min, max, step, f) => { const o = h('output', {}), i = h('input', { type: 'range', min, max, step, value: env[k], id: `k-${k}`, oninput: () => { env[k] = +i.value; probe = PROBES.findIndex(p => p[0] === env.speed && p[1] === env.wind && p[2] === env.temp); weather(); } }); i.told = () => { i.value = env[k]; o.textContent = f(env[k]); i.setAttribute('aria-valuetext', o.textContent); }; return h('div', { className: 'knob' }, h('label', { htmlFor: i.id }, name), o, i); };
  const chain = []; for (let x = d, n = 0; x && n < 40; n++) { chain.unshift(x); x = byId.get(x.parent?.[0]); if (chain.includes(x)) break; }
  const kids = D.filter(x => x.parent?.includes(d.id)), others = (d.parent || []).slice(1).map(p => byId.get(p)).filter(Boolean), kin = (x, note) => h('button', { className: 'kin', 'aria-current': x === d, onclick: () => open(x) }, picture(x, 112, 84), h('b', {}, cap(x.name)), h('span', {}, note));
  const change = (a, b) => { const c = x => { const m = {}; x.part.forEach(p => { if (p) m[p] = (m[p] || 0) + 1; }); return m; }, A = c(a), B = c(b), up = [], down = []; for (const p in { ...A, ...B }) { const n = (B[p] || 0) - (A[p] || 0), w = partWord(man.names.parts[p], Math.abs(n)); if (n > 0) up.push(`${n} ${w}`); if (n < 0) down.push(`${-n} ${w}`); } const m = !up.length && !down.length; return m ? (a.mat.some((x, i) => a.part[i] && x !== b.mat[i]) ? 'Same shape, other materials' : 'Parts turned or moved') : [up.length ? `Added ${up.slice(0, 2).join(', ')}` : '', down.length ? `${up.length ? 'left out' : 'Left out'} ${down.slice(0, 2).join(', ')}` : ''].filter(Boolean).join('; '); };
  const strip = h('div', { className: 'strip' }, chain.flatMap((x, i) => [i ? h('div', { className: 'gap' }) : null, kin(x, i ? change(chain[i - 1], x) : `First of its line, year ${year(x)}`)]));
  $('#facts').replaceChildren(...[
    h('h2', {}, cap(d.name)), h('p', { className: 'lead' }, d.text || ''), h('p', {}, [`Invented in year ${year(d).toLocaleString('en')}`, d.crew >= .5 ? `${say(d.crew)} ${d.crew > 1.4 ? 'people run it' : 'person runs it'}` : 'runs without anyone', d.life >= 104 ? `lasts about ${say(d.life / 52)} years` : `lasts about ${say(d.life)} weeks`].join('; ') + '.'),
    h('div', { id: 'now' }), knob('speed', 'River', 0, 3, .1, v => v ? `${v.toFixed(1)} m/s` : 'none'), knob('wind', 'Wind', 0, 16, 1, v => `${v} m/s`), knob('temp', 'Air', -30, 40, 1, v => v <= -4 && env.speed > 0 ? `${v} \u00b0C, river frozen` : `${v} \u00b0C`),
    h('h3', {}, 'What was measured'), h('div', { id: 'tests' }), h('h3', {}, 'Part by part'), h('p', { style: 'margin-bottom:6px' }, 'Tap one to find it on the machine.'), h('div', { id: 'parts' }),
    h('h3', {}, 'Where it comes from'), strip, others.length ? h('p', {}, `It also took parts from ${list(others.map(o => `the ${o.name}`))}.`) : null,
    kids.length ? h('h3', {}, 'What it led to') : null, kids.length ? h('div', { className: 'strip' }, kids.slice(0, 24).map(x => kin(x, change(d, x)))) : null].filter(Boolean));
  strip.scrollLeft = 1e6; tests(d);
}
function tests(d) {
  const top = Math.max(1e-9, ...d.power), peak = (d.effect[0] || []).map((_, i) => Math.max(...d.effect.map(r => r[i]))), powered = top > 1;
  const main = peak.reduce((b, v, i) => v > 0 && (b < 0 || v > peak[b]) ? i : b, -1), unit = main >= 0 ? EFFECT[man.names.effects[main]]?.[1] : '';
  const T = h('table', {}, h('caption', {}, powered ? 'Power at the moving parts in each of the eight test conditions.' : main >= 0 ? `What it ${EFFECT[man.names.effects[main]][0]} in each of the eight test conditions, in ${unit}.` : 'It did nothing useful in any of the eight test conditions.'), h('tbody', {}, PLACE.flatMap((name, i) => {
    const v = powered ? d.power[i] : d.effect[i][main] || 0, share = v / (powered ? top : peak[main] || 1), [s, w, t] = PROBES[i];
    const row = h('tr', { className: 'row', onclick: () => { Object.assign(env, { speed: s, wind: w, temp: t }); probe = i; weather(); } }, h('th', { scope: 'row' }, h('button', {}, name)), h('td', {}, share > .004 ? h('i', { className: 'bar', style: `width:${(share * 100).toFixed(1)}%` }) : null), h('td', {}, share > .004 ? powered ? watts(v) : say(v) : 'nothing')); row.probe = i;
    const did = does(d.effect[i], peak), more = h('tr', { className: 'more', hidden: true }, h('td', { colspan: 3 }, `${s ? `Water at ${s} m/s` : 'No water'}, wind ${w} m/s, ${t} \u00b0C. ${did.length ? `It ${list(did)}` : 'It does nothing useful'}${d.temp?.[i] > 60 ? `; its hottest part reaches ${say(d.temp[i])} \u00b0C` : ''}${d.fuel?.[i] > .5 ? `; it burns ${say(d.fuel[i])} kg of fuel a week` : ''}.`)); more.probe = i;
    return [row, more];
  }))); $('#tests').replaceChildren(T);
}
function parts(d) {
  const G = new Map(); for (const b of show.m.blocks) { const k = keyOf(b); if (!G.has(k)) G.set(k, []); G.get(k).push(b); }
  $('#parts').replaceChildren(...[...G].map(([k, bs]) => {
    const p = bs[0].part, m = bs[0].mat, w = Math.max(...bs.map(b => Math.abs(b.w || 0))), turns = w > .02 && !['hammer', 'blade', 'piston', 'grate', 'plate', 'beam', 'vessel', 'pipe', 'valve', 'handle'].includes(p) ? `${say(w * 60 / 6.2832)} turns a minute` : '';
    const b = h('button', { className: 'part', 'aria-pressed': 'false', onclick: () => choose(picked === k ? null : k) }, h('i', { style: `background:${css(show.looks.list[m]?.colour || [.5, .5, .5])}` }), h('b', {}, `${bs.length} ${partWord(p, bs.length)}`), h('span', {}, turns), h('em', {}, `Made of ${material(d, m)}. ${PART[p]?.[2] || ''}`)); b.key = k; return b;
  }));
}
function choose(k) {
  picked = k; show.only(k ? show.m.blocks.flatMap((b, i) => keyOf(b) === k ? [i] : []) : null); let hit = null;
  for (const b of document.querySelectorAll('.part')) { const on = b.key === k; b.setAttribute('aria-pressed', on); if (on) hit = b; }
  if (hit) hit.scrollIntoView({ block: 'nearest', behavior: calm ? 'auto' : 'smooth' }); caption();
}
function caption() {
  if (!show.m) return; const say_ = $('#say');
  if (picked) { const b = show.m.blocks.find(b => keyOf(b) === picked); say_.replaceChildren(h('b', {}, cap(partWord(b.part, 1))), ` of ${material(now, b.mat)}. ${PART[b.part]?.[2] || ''}`); } else say_.textContent = '';
}
function weather() {
  const d = now, c = conditions(d, env.speed, env.wind, env.temp), top = Math.max(0, ...d.power), peak = d.effect[0].map((_, i) => Math.max(...d.effect.map(r => r[i]))), did = does(c.effect, peak); if (show.design === d) show.condition(env);
  for (const i of document.querySelectorAll('.knob input')) i.told();
  const still = top > 1 && c.share < .02;
  $('#now').replaceChildren(...[h('b', {}, top > 1 ? (still ? 'Stands still' : watts(c.power)) : did.length ? 'Burning' : 'Idle'), h('span', {}, top > 1 && !still ? `${Math.round(Math.min(1, c.share) * 100)}% of its best` : ''), top > 1 ? h('div', { className: 'bar' }, h('i', { style: `width:${Math.min(100, c.share * 100)}%` })) : null, h('p', { style: 'grid-column:1/-1;font-size:var(--t-1)' }, `${did.length ? `It ${list(did)}.` : 'It does nothing useful in this weather.'} ${probe >= 0 ? 'Measured.' : 'Blended from the nearest measurements.'}`)].filter(Boolean));
  for (const r of document.querySelectorAll('#tests tr')) { const on = r.probe === probe; if (r.className === 'more') r.hidden = !on; else r.setAttribute('aria-selected', on); }
}

let last = 0;
function loop(t) {
  requestAnimationFrame(loop); const dt = Math.min(.05, (t - last) / 1000 || .016); last = t; show.frame(dt); if (waiting.length && !painting) paint();
}
start();
