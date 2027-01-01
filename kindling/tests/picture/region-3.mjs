// Ruins, bare trees and the farmer's year, asked without a browser what eyes found wrong with them (viewer/js/props.js, shaders/region.js, shaders/season.js).
//   node tests/picture/region-3.mjs            VIEWER=<folder of another viewer>: the same questions to other code
import { registerHooks } from 'node:module';
const HOME = process.env.VIEWER ? new URL('file://' + process.env.VIEWER + '/') : new URL('../../viewer/', import.meta.url), at = f => new URL(f, HOME).href;
registerHooks({ resolve: (name, ctx, next) => name === 'three' ? { url: at('vendor/three.module.js'), shortCircuit: true, format: 'module' } : next(name, ctx) });
const P = await import(at('js/props.js')), Season = await import(at('js/shaders/season.js')), G = await import(at('js/shaders/region.js'));
let bad = 0; const say = (what, ok, note) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}: ${note}`); if (!ok) bad++; };
const tris = g => { const p = g.attributes.position.array, a = g.attributes.aPart.array, out = []; for (let i = 0; i < p.length; i += 9) out.push({ p: p.subarray(i, i + 9), part: a[i / 3 * 4], v: a[i / 3 * 4 + 1] }); return out; };
/** The highest surface over the spot x, z: its height, or -9. */
const over = (T, x, z) => { let top = -9; for (const { p } of T) { const d = (p[5] - p[8]) * (p[0] - p[6]) + (p[6] - p[3]) * (p[2] - p[8]); if (Math.abs(d) < 1e-9) continue; const u = ((p[5] - p[8]) * (x - p[6]) + (p[6] - p[3]) * (z - p[8])) / d, w = ((p[8] - p[2]) * (x - p[6]) + (p[0] - p[6]) * (z - p[8])) / d; if (u >= 0 && w >= 0 && u + w <= 1) top = Math.max(top, u * p[1] + w * p[4] + (1 - u - w) * p[7]); } return top; };

// a ruin has no lid: its walls are broken off at odd heights, one sees into it, and nothing of it hangs beside its place
for (const [k, w, d] of [['hut', 5.2, 5.2], ['gable', 6, 8.4], ['hip', 7.6, 9.6], ['store', 5.4, 6.8], ['hall', 9.6, 16], ['furnace', 4.4, 4.4], ['well', 2.1, 2.1]]) {
  if (!P.fallen) { say(`a fallen ${k} is a ruin`, false, 'it is the whole house, cut off flat'); continue; } const T = tris(P.fallen(k)), high = []; let open = 0, n = 0;
  for (let i = -4; i <= 4; i++) for (let j = -4; j <= 4; j++) { const x = i / 4 * w * .36, z = j / 4 * d * .36; if (w === d && Math.hypot(x, z) > w * .36) continue; n++; if (over(T, x, z) < 1.7) open++; }
  for (let i = 0; i < 60; i++) { const a = i / 60 * 6.2832, c = Math.cos(a), s = Math.sin(a), r = w === d ? 1 : 1 / Math.max(Math.abs(c), Math.abs(s)); high.push(over(T, c * r * w / 2 * .985, s * r * d / 2 * .985)); }
  const wall = high.filter(h => h > .1).sort((a, b) => a - b), low = wall[Math.floor(wall.length * .1)], top = wall[Math.floor(wall.length * .95)], box = T.reduce((m, { p }) => { for (let q = 0; q < 9; q += 3) { m[0] = Math.max(m[0], Math.abs(p[q])); m[1] = Math.max(m[1], Math.abs(p[q + 2])); } return m; }, [0, 0]);
  say(`one sees into a fallen ${k}`, open / n > .8, `${Math.round(open / n * 100)}% of its inside is open to the sky`); say(`walls of a fallen ${k} are broken`, wall.length > 12 && top - low > (k === 'well' ? .25 : .8), `from ${low?.toFixed(1)} to ${top?.toFixed(1)} m`); say(`a fallen ${k} is light to draw`, T.length < 700, `${T.length} triangles`); if (k !== 'well') say(`a fallen ${k} stays where its house was`, box[0] < w / 2 + 1.6 && box[1] < d / 2 + 1.6, `${(box[0] * 2).toFixed(1)} x ${(box[1] * 2).toFixed(1)} m`);
}
// without its leaves a tree has boughs
{ const T = P.boughs ? tris(P.boughs()) : []; let x = 0, y = 0; for (const t of T) for (let q = 0; q < 9; q += 3) { x = Math.max(x, Math.hypot(t.p[q], t.p[q + 2])); y = Math.max(y, t.p[q + 1]); } say('a bare tree has boughs', T.length > 40 && T.length < 130, `${T.length} branches`); say('its boughs fill the crown it had', x > 2 && x < 3.4 && y > 6 && y < 7.9, `${x.toFixed(1)} m out, ${y.toFixed(1)} m up; the crown 2.7 and 7.4`); }
say('bare crowns are seen through', /bool bough = /.test(G.TREE_VERT) && /cardAt\(vQ, vK.x, vK.y, 2., vK.z\)/.test(G.CARD_FRAG || ''), 'near by its boughs, farther off a picture of them');
say('a half-bare crown is the same near and far', /vFade \*= leafy\(gone\)/.test(G.TREE_VERT) && /vLeaf = leafy\(bare\)/.test(G.CARD_VERT || '') && /\(vQ - m\) \/ \(1. - bare\)/.test(G.CARD_FRAG || ''), 'both dwindle about the same middle and fade by the same rule');
// the farmer's year goes by the calendar that the panel shows
if (Season.phaseOf) { const q = [.02, .27, .52, .77].map(y => { const p = Season.phaseOf(y * 52, {}); return (p + Math.PI) % (2 * Math.PI) - Math.PI; }); say('sown in spring, ripe towards autumn, bare in winter', q[0] < -.9 && Math.abs(q[1]) < .8 && q[2] > .7 && q[2] < 1.6 && Math.abs(q[3]) > 2.3, q.map(v => v.toFixed(2)).join(', ')); } else say('sown in spring, ripe towards autumn, bare in winter', false, 'crops ripen by how warm it is');
// roofs and trees end their snow where the ground ends its own: the same words in both shaders
const ground = (await import(at('js/shaders/globe-surface.js'))).FRAG, words = ground.match(/vec3 wob = [^]*?(?=vec3 fd =)/)?.[0].trim(), cold = ground.match(/vec4 cold = winter\((.+?)\); float temp/)?.[1];
say('one snow line for all', !!words && !!cold && [G.BUILD_VERT, G.TREE_VERT, G.ROOF_VERT, G.PAINT_VERT].every(v => v.includes(words) && v.includes(cold)), words && cold ? 'read at the same spot as the ground reads it' : 'the ground reads it in a way not known here');
process.exit(bad ? 1 : 0);
