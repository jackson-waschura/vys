// The far form of a tree, and what a living planet's page does every second, asked without a browser (viewer/js/cards.js, props.js, data.js).
//   node tests/picture/region-4.mjs            VIEWER=<folder of another viewer>: the same questions to other code
import { registerHooks } from 'node:module';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: at('vendor/three.module.js'), shortCircuit: true, format: 'module' } : next(name, ctx) });
let bad = 0; const say = (what, ok, note) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}: ${note}`); if (!ok) bad++; };
const P = await import(at('js/props.js')), G = await import(at('js/shaders/region.js')), C = await import(at('js/cards.js')).catch(() => null);

say('a far tree is a picture of the near one', !!C && /cardAt\(/.test(G.CARD_FRAG) && !/twigs\(/.test(G.CARD_FRAG + G.TREE_FRAG), 'no second drawing of a tree in the shader');
if (C) for (const [who, shapes] of [['broad', [P.shape('broad', true), P.boughs()]], ['fir', [P.shape('conifer', true)]]]) {
  const pts = shapes.flatMap(g => { const p = g.attributes.position.array, o = []; for (let i = 0; i < p.length; i += 3) o.push([p[i], Math.max(0, p[i + 1]), p[i + 2]]); return o; }), { rows, wide } = C.outlines(pts); let out = 0, n = 0, area = 0;
  // between the heights it was drawn from, and from between the directions, the whole tree must be on its triangle
  for (let r = 0; r < C.RISES - 1; r++) for (const k of [0, .5, .99]) { const e = (r + k) / (C.RISES - 1) * Math.PI / 2, c = Math.cos(e), s = Math.sin(e), [a, b] = [rows[r], rows[r + 1]], lo = a[0] + (b[0] - a[0]) * k, hi = a[1] + (b[1] - a[1]) * k, tip = Math.abs(a[3]); area = Math.max(area, a[2] * tip / 2);
    for (let t = 0; t < C.TURNS; t++) { const w = t / C.TURNS * 6.28319, hx = Math.sin(w), hz = Math.cos(w); for (const [x, y, z] of pts) { const X = Math.abs(x * hz - z * hx) / wide; let Y = (y * c - (x * hx + z * hz) * s - lo) / (hi - lo); if (a[3] < 0) Y = 1 - Y; n++; if (Y < -.05 || Y > tip + .02 || X > a[2] * (tip + .02 - Y) / (tip + .02) + .03) out++; } } }
  say(`a ${who} tree is whole on its card`, out / n < .002, `${out} of ${n} corners off it; the triangle is at most ${area.toFixed(2)} of its box`);
}
// Where a tree is exchanged for a plainer one, and where trees fade in, nothing may change at once (found by eye: a crown lost its tips on the way down, a whole wood came within three steps).
for (const who of ['broad', 'conifer']) {
  const plain = P.growFrom(P.shape(who, true), null), fine = P.growFrom(P.shape(who), plain), far = (g, name, n, leaf) => { const q = g.attributes[name].array, o = []; for (let k = 0; k < 16; k++) { const a = k / 16 * 2 * Math.PI; let m = -9; for (let i = 0; i < q.length / n; i++) if (leaf(i)) m = Math.max(m, q[i * n] * Math.cos(a) + q[i * n + 2] * Math.sin(a)); o.push(m); } return o; };
  const part = plain.attributes.aPart.array, to = fine.attributes.aTo.array, A = far(plain, 'position', 3, i => part[i * 4] > 8.5 && part[i * 4] < 9.5), B = far(fine, 'aTo', 4, i => to[i * 4 + 3] > 1.5), off = Math.max(...A.map((v, i) => Math.abs(v - B[i]))) * 2.2;
  say(`the finer ${who} begins as wide as the plainer one`, off < .15, `${off.toFixed(2)} m apart at most on a tall tree (the broad one was 2.1)`);
}
{ let most = 0, at = 0; for (let r = 0; r <= 1.99; r += .05) for (let d = 1000; d < 9000; d *= 1.01) { const step = Math.abs(G.seenTo(r, d) - G.seenTo(r, d * 1.15)); if (step > most) { most = step; at = d; } } const many = new Set(); for (let r = 1; r < 2; r += .1) many.add(Math.round(G.seenTo(r, 2400) * 100)); say('a tree fades in slowly', most < .34, `${most.toFixed(2)} at most in one step of a seventh, at ${at.toFixed(0)} m`); say('young trees fade in one after the other', many.size > 5, `${many.size} of ten differ at 2.4 km`); }
// a living planet: files that say the same as a second ago are not taken apart, and nobody is told
{ const { Data } = await import(at('js/data.js')), parse = JSON.parse, get = globalThis.fetch, files = { events: [{ id: 1 }], designs: Array.from({ length: 2000 }, (_, id) => ({ id, name: 'wheel ' + id, parts: [id, id + 1] })), cast: {}, sites: {}, why: {} }; let read = 0, told = 0, value = 0;
  JSON.parse = (t, f) => { const v = parse(t, f); read++; return v; }; globalThis.fetch = async u => { const n = String(u).match(/(\w+)\.json/)[1], t = JSON.stringify(files[n]); return { ok: true, status: 200, text: async () => t, json: async () => JSON.parse(t) }; };
  try { const d = new Data({ emit: (what, e) => { if (what === 'data') told++; }, on: () => () => {} }); d.live = true; d.base = 'http://x/'; d.manifest = {}; d.sizes ||= {}; await d.side(); const first = [read, told]; read = told = 0; await d.side(); const again = [read, told]; read = told = 0; files.cast = { 7: 'Ada' }; await d.side(); value = d.cast?.[7];
    say('unchanged files are not read again', again[0] === 0 && again[1] === 0, `first ${first[0]} taken apart and ${first[1]} told, a second later ${again[0]} and ${again[1]}`); say('a changed file is', read === 1 && told === 1 && value === 'Ada', `${read} taken apart, ${told} told`);
  } catch (e) { say('the side files of a living planet', false, e.message); } JSON.parse = parse; globalThis.fetch = get; }
process.exit(bad ? 1 : 0);
