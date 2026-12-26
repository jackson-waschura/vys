// What each material looks like, read from what it is: its words and its measured properties, never its slot number
// except for the four living goods, which mean the same on every planet.

export const KIND = { wood: 0, metal: 1, stone: 2, ceramic: 3, glass: 4, cloth: 5, leather: 6, rope: 7, coal: 8, grain: 9, water: 10, earth: 11, ember: 12, brick: 13, bark: 14, skin: 15 };
const P = { density: 0, strength: 1, toughness: 2, hardness: 3, melt: 4, ignite: 5, energy: 6, conduct: 7, fibrous: 8, toxic: 9, food: 10, tight: 11 };

/** Slots past the 48 materials: things the drawing needs that are not part of the design. */
export const X = { water: 48, rope: 49, coal: 50, ember: 51, flour: 52, canvas: 53, leather: 54, earth: 55, iron: 56, peg: 57, charge: 58, log: 59, ash: 60, plank: 61, skin: 62, cloth: 63 };
export const N_LOOKS = 64;

const hex = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16) / 255);
const mix = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
const sg = (x, c, w) => 1 / (1 + Math.exp(-Math.min(60, Math.max(-60, (x - c) / w))));
const wave = x => .5 + .5 * Math.sin(x);
const lin2s = c => c.map(x => Math.pow(Math.min(1, Math.max(0, x)), 1 / 2.2));

const WORDS = [[/\bbrick|fired ceramic\b/, 'brick'], [/\bclay|plaster/, 'ceramic'], [/\bglass|clear/, 'glass'], [/\bore\b/, 'stone'], [/\bmetal|iron|wire|bronze|copper|steel/, 'metal'],
  [/\btimber|wood|pulp/, 'wood'], [/\brope|cord/, 'rope'], [/\bcloth|fibre/, 'cloth'], [/\bcoal|black rock|burnable rock/, 'coal'], [/\bmeat|hide|leather/, 'leather'],
  [/\bgrain|meal|dust|powder|ash|salt|sand/, 'grain'], [/\bstone|composite|rock/, 'stone'], [/\bliquid|oil|drink|spirit|acid|tar/, 'water']];
const HUES = [[/\bred\b/, '#b8653f'], [/golden|yellow/, '#c69a4a'], [/\bpale|white|clear/, '#c9c4b4'], [/\bblack|coal/, '#33302e'], [/\bdark/, '#5a5450'], [/\bgrey/, '#9a8f80'], [/\bbright/, '#b9bcbc'], [/iron/, '#6b6c6e'], [/brick/, '#96553c']];
const PLAIN = { wood: '#a87a4a', metal: '#8d8f92', stone: '#958f84', ceramic: '#b3825a', brick: '#a5583a', glass: '#8fb5a6', cloth: '#d9c8a2', leather: '#80502f', rope: '#bd9d64', coal: '#2c2a2a', grain: '#d3b065', water: '#4d7480' };

function kindOf(slot, text, p) {
  if (slot < 4) return ['wood', 'cloth', 'grain', 'leather'][slot];
  const t = (text || '').toLowerCase().split(/ that | until | when /)[0];
  for (const [re, k] of WORDS) if (re.test(t)) return k;
  if (!p) return 'stone';
  if (p[P.energy] > 5) return p[P.fibrous] > .5 ? 'cloth' : p[P.fibrous] > .15 ? 'wood' : 'coal';
  if (p[P.conduct] > .4 && p[P.toughness] > .25) return 'metal';
  if (p[P.tight] > .7 && p[P.toughness] < .08) return 'glass';
  if (p[P.strength] < 12) return 'ceramic';
  return p[P.tight] > .55 ? 'brick' : 'stone';
}
/** Close to materials.words.material_color on the Python side, so a stuff has one colour everywhere. */
function colourOf(slot, kind, text, p) {
  if (slot < 4) return hex(['#ab7c49', '#dccba6', '#d3b065', '#8a5834'][slot]);
  const t = (text || '').toLowerCase();
  for (const [re, c] of HUES) if (re.test(t)) return hex(c);
  if (!p) return hex(PLAIN[kind]);
  const dens = Math.log(Math.max(1, p[P.density])), melt = p[P.melt] / 1000, hard = p[P.hardness];
  if (kind === 'metal') {
    const warm = sg(p[P.conduct], .84, .03) * (1 - sg(hard, 4.5, .6));
    let c = mix([.50, .51, .52], mix([.68, .31, .17], [.74, .53, .19], wave(4 * dens)), warm);
    c = mix(c, [.23, .25, .29], sg(hard, 5.5, .8) * .7);
    return lin2s(mix(c, [.30, .26, .22], .18));
  }
  if (['stone', 'ceramic', 'brick', 'glass'].includes(kind)) {
    const cool = wave(9 * dens + 1.3 * hard);
    let c = mix([.42, .36, .27], [.27, .31, .36], cool).map(x => x * (.75 + .5 * wave(5 * melt + 2 * hard)));
    if (/\bore\b/.test(t)) { const h = 2 * Math.PI * wave(2.6 * melt + 2.2 * dens); c = [0, -1.9, -3.4].map(o => .22 + .2 * Math.sin(h + o)); }
    c = mix(c, [.33, .30, .25], .45);
    if (kind === 'ceramic') c = mix(c, [.40, .24, .12], .75);
    if (kind === 'brick') c = mix(c, [.33, .125, .07], .8);
    if (kind === 'glass') c = mix([.16, .36, .30], [.20, .32, .44], cool);
    return lin2s(c);
  }
  return mix(hex(PLAIN[kind]), hex(PLAIN[kind]).map(x => x * .75), wave(dens * 7));
}
const ROUGH = { wood: .72, metal: .34, stone: .85, ceramic: .8, brick: .8, glass: .08, cloth: .95, leather: .6, rope: .95, coal: .5, grain: .95, water: .1, bark: .95, ember: .9, earth: 1, skin: .8 };

/** -> { data: Uint8Array RGBA [64 x 2], list: [{kind, colour, text}] } row 0 colour + kind, row 1 second colour + roughness. */
export function makeLooks(mats) {
  const data = new Uint8Array(N_LOOKS * 2 * 4), list = [];
  const by = new Map((mats || []).map(m => [m.slot, m]));
  const put = (i, kind, c, c2, rough, text) => {
    list[i] = { kind, colour: c, text };
    for (let k = 0; k < 3; k++) { data[i * 4 + k] = c[k] * 255; data[(N_LOOKS + i) * 4 + k] = Math.min(1, c2[k]) * 255; }
    data[i * 4 + 3] = KIND[kind]; data[(N_LOOKS + i) * 4 + 3] = rough * 255;
  };
  const second = (kind, c) => kind === 'metal' ? mix(c, [.24, .20, .17], .55) : kind === 'brick' ? mix(c, [.80, .72, .60], .55) : kind === 'glass' ? mix(c, [1, 1, 1], .5) : c.map(x => x * .62);
  for (let i = 0; i < 48; i++) {
    const m = by.get(i), kind = kindOf(i, m?.text, m?.props), c = colourOf(i, kind, m?.text, m?.props);
    let rough = ROUGH[kind];
    if (kind === 'metal' && m?.props) rough = .28 + .2 * wave(m.props[P.density] * .01);
    put(i, kind, c, second(kind, c), rough, m?.text || 'an unknown stuff');
  }
  const ex = (n, kind, c, c2, r) => put(X[n], kind, hex(c), hex(c2), r ?? ROUGH[kind], n);
  ex('water', 'water', '#4f8089', '#dfe9e2'); ex('rope', 'rope', '#c2a06a', '#836237'); ex('coal', 'coal', '#2f2b29', '#131212'); ex('ember', 'ember', '#3a211a', '#ff8a2a');
  ex('flour', 'grain', '#ece0c2', '#cbb98f'); ex('canvas', 'cloth', '#e4d8bd', '#b8a57f'); ex('leather', 'leather', '#7d4c2d', '#43281a'); ex('earth', 'earth', '#a98f66', '#7d6847');
  ex('iron', 'metal', '#57534f', '#352c26', .5); ex('peg', 'wood', '#cda269', '#8f6a3c'); ex('charge', 'ember', '#6b4a33', '#ffb45a'); ex('log', 'bark', '#6d5238', '#d0a56c');
  ex('ash', 'grain', '#8b857b', '#6d675e'); ex('plank', 'wood', '#94714a', '#5f452b'); ex('skin', 'skin', '#c68f68', '#93603f'); ex('cloth', 'cloth', '#b98a5a', '#77552f');
  return { data, list };
}
// the same ring of plant and earth dyes as the globe (shaders/globe-common.js)
const RING = ['#b8452f', '#d98a3d', '#dcb14c', '#7f9a5a', '#3f8f86', '#3d6d9c', '#5b4f8f', '#a34a78'].map(hex);
/** Colour of a people from its hue 0..1, as sRGB 0..1. */
export function dye(h, out = [0, 0, 0]) {
  h = ((h % 1) + 1) % 1 * 8;
  const i = Math.floor(h), f = h - i, a = RING[i % 8], b = RING[(i + 1) % 8];
  for (let k = 0; k < 3; k++) out[k] = a[k] + (b[k] - a[k]) * f;
  return out;
}
export const cssColour = c => `rgb(${c.map(x => Math.round(Math.min(1, Math.max(0, x)) * 255)).join(' ')})`;
