// The people of the yard: one small figure with a rack of clothes and tools, and the ways it can move.
//
// A figure is thirteen rigid pieces. A pose is 28 numbers (hips, lean, hands, feet, tool), everything else follows by
// two-bone reach: hands go where the crank handle is, elbows find their own place. Poses are blended as numbers, so
// changing from walking to stoking needs no special case. Hats, tools and burdens are all in the one mesh and shown
// by a bit mask, so a whole village is a single draw.
import { Kit, hash } from './kit.js';
import { X } from './looks.js';

export const FOLK_BODIES = 13;
const GOLD = 58, HAIR = 60;                      // slots the figures' material colours by itself (shade.js, PEOPLE)
const TORSO = 0, HEAD = 1, UAL = 2, FAL = 3, UAR = 4, FAR = 5, THL = 6, SHL = 7, THR = 8, SHR = 9, TOOL = 10, CLOAK = 11, PROP = 12;
const HIP = .80, THIGH = .40, SHIN = .40, UPPER = .26, FORE = .25, SHY = .43, SHX = .185, HPX = .09;

/** What a figure can wear or carry. Number = bit in the mask. */
export const WEAR = { hoe: 1, basket: 2, axe: 3, pick: 4, sack: 5, mallet: 6, shovel: 7, board: 8, spear: 9, shield: 10, cloak: 11, tall: 12, banner: 13, straw: 14, bun: 15, beard: 16, cap: 17, apron: 18, cane: 19, hood: 20, stool: 21, crown: 22 };
export const wear = (...names) => names.reduce((m, n) => m | 1 << WEAR[n], 0);

/** fine < 1: the same figure with fewer corners, for people a few pixels tall. */
export function figure(fine = 1) {
  const k = new Kit(fine), on = (body, acc = 0) => { k.body = body; k.block = acc; };
  // ---- torso: tunic with a flared skirt, belt
  on(TORSO); k.mat = X.cloth; k.seed = 1;
  k.lathe([[.215, -.27], [.205, -.25], [.150, -.02], [.142, .06], [.168, .26], [.172, .36], [.135, .45], [.062, .50], [0, .50]], 14);
  k.mat = X.leather; k.lathe([[.150, .00], [.160, .015], [.158, .055], [.146, .07]], 14);
  k.mat = X.skin; k.push().move(0, .52, .005).cyl(.052, .10, 9).pop();
  k.mat = X.cloth; for (const s of [-1, 1]) k.push().move(s * .165, .41, 0).lump(.075, .07, .075, 0, 8, 5).pop();
  // ---- head
  on(HEAD); k.mat = X.skin;
  k.push().move(0, .150, .008).lump(.118, .140, .122, 0, 14, 9).pop();
  k.push().move(0, .135, .128).lump(.017, .024, .024, 0, 6, 4).pop();
  for (const s of [-1, 1]) k.push().move(s * .118, .145, 0).lump(.018, .032, .024, 0, 6, 4).pop();
  k.mat = X.iron; for (const s of [-1, 1]) k.push().move(s * .044, .165, .114).lump(.0125, .017, .010, 0, 6, 4).pop();
  k.mat = HAIR;                                                                   // hair: a cap of it, open at the face
  k.push().move(0, .172, -.018).lathe([[0, .128], [.055, .124], [.100, .092], [.130, .03], [.132, -.03], [.120, -.075], [.09, -.085]], 14, { a0: Math.PI * .18, arc: Math.PI * 1.64 }).pop();
  on(HEAD, WEAR.crown); k.push().move(0, .245, .035).lump(.102, .056, .084, .05, 10, 5).pop();                      // left off under a hat
  k.push().move(0, .215, -.02).lump(.131, .098, .122, .03, 12, 6).pop();
  on(HEAD, WEAR.bun); k.push().move(0, .255, -.105).lump(.058, .055, .058, .1, 8, 5).pop();
  on(HEAD, WEAR.beard); k.push().move(0, .055, .072).lump(.078, .078, .058, .1, 9, 5).pop();
  on(HEAD, WEAR.straw); k.mat = X.rope; k.push().move(0, .215, 0).lathe([[0, .135], [.06, .122], [.120, .05], [.125, .012], [.27, -.03], [.272, -.040], [.12, -.004], [.10, -.02]], 16).pop();
  on(HEAD, WEAR.cap); k.mat = X.leather; k.push().move(0, .200, -.008).lathe([[0, .135], [.07, .122], [.126, .065], [.143, .0], [.149, -.014], [.132, -.022]], 14).pop();
  on(HEAD, WEAR.hood); k.mat = X.cloth; k.push().move(0, .15, -.018).lathe([[0, .205], [.035, .188], [.095, .145], [.140, .085], [.150, .058], [.136, .050]], 14).pop(); k.push().move(0, .15, -.018).lathe([[.146, .062], [.156, -.03], [.150, -.10], [.185, -.175], [.172, -.175], [.136, -.10], [.140, -.03], [.136, .062]], 14, { a0: Math.PI * .24, arc: Math.PI * 1.52 }).pop();
  on(HEAD, WEAR.tall); k.mat = X.cloth; k.push().move(0, .215, -.01).lathe([[0, .235], [.075, .225], [.088, .20], [.105, .06], [.128, .0], [.118, -.02]], 14).pop();
  k.mat = GOLD; k.push().move(0, .232, -.01).lathe([[.126, -.02], [.133, -.012], [.127, .022], [.118, .028]], 14).pop();
  // ---- limbs hang along -y from their joint
  for (const [u, f] of [[UAL, FAL], [UAR, FAR]]) {
    on(u); k.mat = X.cloth; k.push().move(0, -UPPER / 2, 0).cyl(.058, UPPER + .05, 9, { r1: .050 }).pop(); k.push().move(0, -UPPER, 0).lump(.049, .049, .049, 0, 8, 5).pop();
    on(f); k.push().move(0, -.05, 0).cyl(.050, .13, 9, { r1: .044 }).pop();
    k.mat = X.skin; k.push().move(0, -.16, 0).cyl(.032, .17, 8, { r1: .036 }).pop(); k.push().move(0, -FORE, 0).lump(.040, .052, .038, 0, 8, 5).pop();
  }
  for (const [t, s] of [[THL, SHL], [THR, SHR]]) {
    on(t); k.mat = X.earth; k.push().move(0, -THIGH / 2, 0).cyl(.068, THIGH + .06, 9, { r1: .080 }).pop(); k.push().move(0, -THIGH, 0).lump(.066, .066, .066, 0, 9, 5).pop();
    on(s); k.push().move(0, -.10, 0).cyl(.056, .22, 9, { r1: .066 }).pop();
    k.mat = X.leather; k.push().move(0, -.28, 0).cyl(.058, .18, 9, { r1: .064 }).pop(); k.push().move(0, -SHIN + .035, .045).box(.092, .07, .215, .022).pop();
  }
  // ---- tools: grip at 0, shaft along +y
  const shaft = (a, b, r = .017) => { k.mat = X.plank; k.hose([[0, a, 0], [0, b, 0]], r, 6); };
  on(TOOL, WEAR.hoe); shaft(-.35, 1.0); k.mat = X.iron; k.bar([0, .97, -.02], [0, .93, .20], .15, .016, .004);
  on(TOOL, WEAR.axe); shaft(-.30, .55); k.mat = X.iron; k.push().move(0, .49, .075).box(.022, .13, .17, .008).pop();
  on(TOOL, WEAR.pick); shaft(-.30, .68); k.mat = X.iron; k.hose([[0, .55, .34], [0, .64, .17], [0, .66, 0], [0, .64, -.17], [0, .55, -.34]], .019, 6);
  on(TOOL, WEAR.mallet); shaft(-.08, .30); k.mat = X.log; k.push().move(0, .30, 0).at([0, .30, 0], [0, 0, 1]).cyl(.062, .20, 10).pop();
  on(TOOL, WEAR.shovel); shaft(-.40, .80); k.mat = X.iron; k.push().move(0, .93, .015).box(.20, .27, .02, .008).pop();
  on(TOOL, WEAR.spear); shaft(-.95, 1.05, .015); k.mat = X.iron; k.push().move(0, 1.05, 0).lathe([[.004, .20], [.034, .06], [.016, 0]], 6).pop();
  on(TOOL, WEAR.cane); shaft(-.80, .05, .015); k.mat = X.peg; k.hose([[0, .04, 0], [0, .10, .02], [0, .12, .07], [0, .09, .11]], .016, 6);
  on(TOOL, WEAR.banner); shaft(-1.0, 1.55, .019); k.mat = GOLD; k.push().move(0, 1.60, 0).lump(.045, .055, .045, 0, 9, 6).pop();
  k.mat = X.plank; k.hose([[-.02, 1.46, 0], [.46, 1.46, 0]], .012, 6);
  k.mat = X.cloth; k.sheet((p, q) => [.04 + .40 * p, 1.45 - q * (.78 - .20 * Math.abs(p - .5) * 2), .05 * Math.sin(q * 5 + p * 3) * q], 4, 7, { thick: .008, pu: .4, pv: .8 });
  on(FAL, WEAR.shield); k.mat = X.plank; k.push().at([-.02, -.16, .06], [0, 0, 1]).lathe([[0, .045], [.05, .043], [.06, .028], [.27, .008], [.285, -.004], [.27, -.014], [0, -.012]], 18).pop();
  k.mat = X.cloth; k.push().at([-.02, -.16, .063], [0, 0, 1]).lathe([[.145, .027], [.205, .021], [.205, .017], [.145, .02]], 18).pop();
  k.mat = X.iron; k.push().at([-.02, -.16, .06], [0, 0, 1]).torus(.277, .012, 22, 5).pop();
  on(TORSO, WEAR.basket); k.mat = X.rope; k.push().move(0, .19, -.265).lathe([[.12, -.20], [.135, -.19], [.175, .20], [.185, .215], [.165, .215], [.15, .19], [0, .15]], 12).pop();
  k.mat = X.rope; k.push().move(0, .385, -.265).lump(.145, .06, .145, .35, 9, 5).pop();
  on(TORSO, WEAR.sack); k.mat = X.canvas; k.push().move(0, .52, -.20).turnZ(1.45).lathe([[0, -.30], [.13, -.29], [.185, -.16], [.19, .08], [.13, .24], [.05, .29], [.055, .33], [.09, .37], [0, .36]], 12, { wob: .05 }).pop();
  on(TORSO, WEAR.apron); k.mat = X.leather; k.sheet((p, q) => { const a = (p - .5) * 1.7, y = .34 - q * .56, r = .183 + Math.max(0, .02 - y) * .16; return [Math.sin(a) * r, y, Math.cos(a) * r]; }, 6, 6, { thick: .008, pu: .3, pv: .55 });
  on(CLOAK, WEAR.cloak); k.mat = X.cloth; k.sheet((p, q) => { const a = Math.PI + (p - .5) * 2.7, r = .17 + q * .17 + .012 * Math.sin(p * 25) * q; return [Math.sin(a) * r, -q * 1.02, Math.cos(a) * r * .95]; }, 14, 9, { thick: .010, pu: .9, pv: 1 });
  k.mat = GOLD; k.push().move(0, -.02, 0).torus(.155, .017, 18, 6).pop();
  on(PROP, WEAR.board); k.mat = X.plank; k.push().move(0, 0, 0).box(.42, .02, .30, .006).pop(); k.mat = X.flour; k.push().move(0, .013, 0).box(.35, .005, .24, .002).pop();
  k.mat = X.coal; for (let i = 0; i < 3; i++) k.hose([[-.12 + i * .10, .019, -.07], [-.09 + i * .10, .019, .02 + .03 * i], [-.02 + i * .07, .019, .07]], .004, 4);
  on(PROP, WEAR.stool); k.mat = X.log; k.push().move(0, -.20, 0).cyl(.17, .40, 12).pop();
  k.bakeShade((x, y, z) => 0);
  return k.done();
}

// ---- poses ---------------------------------------------------------------------------------------------------------
// 0 hips x y z | 3 lean 4 twist 5 roll | 6 nod 7 look | 8 left hand | 11 right hand | 14 left foot | 17 right foot |
// 20 tool direction | 23 prop x y z tilt | 27 cloak swing
export const POSE = 28;
const S = Math.sin, C = Math.cos, PI2 = Math.PI * 2, cl = (x, a, b) => x < a ? a : x > b ? b : x;
const ease = x => { x = cl(x, 0, 1); return x * x * (3 - 2 * x); };
/** Raise slowly, strike fast, rest: x in turns -> 0 down .. 1 up */
const swing = x => { x -= Math.floor(x); return x < .55 ? ease(x / .55) : x < .70 ? 1 - ((x - .55) / .15) ** 2 : 0; };

function stand(o, y = 0) {
  o[0] = 0; o[1] = HIP - .012 + y; o[2] = 0; o[3] = .02; o[4] = o[5] = o[6] = o[7] = 0;
  o[8] = -.27; o[9] = .79; o[10] = .07; o[11] = .27; o[12] = .79; o[13] = .07;
  o[14] = -.10; o[15] = 0; o[16] = .02; o[17] = .10; o[18] = 0; o[19] = -.01;
  o[20] = 0; o[21] = 1; o[22] = .05; o[23] = 0; o[24] = -9; o[25] = 0; o[26] = 0; o[27] = .06;
}
const two = (o, x, y, z, dx, dy, dz, gap) => { const l = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz); dx *= l; dy *= l; dz *= l; o[11] = x; o[12] = y; o[13] = z; o[20] = dx; o[21] = dy; o[22] = dz; o[8] = x + dx * gap; o[9] = y + dy * gap; o[10] = z + dz * gap; };

/** Every way of moving: (o, t seconds, seed 0..1, a = numbers of the activity). */
export const MOVES = {
  stand(o, t, s) { stand(o); o[4] = .10 * S(t * .5 + s * 9); o[7] = .5 * S(t * .37 + s * 20) * ease(S(t * .23 + s * 5) + .5); o[1] += .004 * S(t * 1.6 + s * 6); o[8] += .02 * S(t * .9 + s); },
  /** a[0] = stride phase in turns, a[1] = speed m/s, a[2] = 1 carries on the shoulder, 2 long tool on the shoulder */
  walk(o, t, s, a) {
    stand(o); const p = a[0] * PI2, v = cl(a[1], 0, 2.2), L = .16 + .17 * v, up = .05 + .05 * v;
    for (let f = 14; f < 18; f += 3) { const q = f === 14 ? p : p + Math.PI, c = C(q), sn = S(q); o[f + 2] = L * c * .95; o[f + 1] = sn < 0 ? up * -sn : 0; o[f] = (f === 14 ? -1 : 1) * .075; }
    o[1] = HIP - .022 - .022 * v * .7 + .020 * C(p * 2); o[3] = .05 + .05 * v; o[4] = .10 * S(p); o[5] = .025 * S(p); o[27] = .12 + .16 * v + .04 * S(p * 2);
    o[8] = -.25; o[10] = .05 - L * .85 * C(p); o[9] = .82 + .06 * Math.abs(C(p)); o[11] = .25; o[13] = .05 + L * .85 * C(p); o[12] = .82 + .06 * Math.abs(C(p));
    if (a[2] === 1) { o[3] += .20; o[8] = -.20; o[9] = 1.24; o[10] = .10; o[11] = .20; o[12] = 1.24; o[13] = .10; o[6] = -.15; }
    if (a[2] === 2) { o[11] = .20; o[12] = 1.12; o[13] = .24; o[20] = -.05; o[21] = .55; o[22] = -.85; }
    if (a[2] === 3) { o[11] = .33; o[12] = 1.08; o[13] = .20; o[20] = 0; o[21] = 1; o[22] = .02; }
    if (a[2] === 4) { o[11] = .26; o[12] = .80; o[13] = .22 + .20 * C(p); o[20] = 0; o[21] = 1; o[22] = .15 * C(p); o[3] += .14; }
  },
  hoe(o, t, s) { stand(o); const u = swing(t * .42 + s); o[3] = .52 - .28 * u; o[1] -= .05 * (1 - u); o[2] = -.08; o[16] = .20; o[19] = -.18; two(o, .10, .86 + .30 * u, .30, .02, -.72 + 1.15 * u, .85, .38); o[6] = -.1; },
  chop(o, t, s) { stand(o); const u = swing(t * .55 + s); o[3] = .40 - .50 * u; o[1] -= .07 * (1 - u); o[2] = -.05; o[14] = -.18; o[17] = .18; o[16] = .16; o[19] = -.12; two(o, .06, .80 + .72 * u, .42 - .28 * u, 0, -.25 + 1.15 * u, .95 - 1.25 * u, .26); },
  pick(o, t, s) { MOVES.chop(o, t * .9, s); },
  mallet(o, t, s) { stand(o); const u = swing(t * 1.1 + s); o[1] -= .17; o[3] = .38; o[16] = .22; o[19] = -.20; o[11] = .15; o[12] = .74 + .34 * u; o[13] = .40 - .10 * u; o[20] = 0; o[21] = .12 + .9 * u; o[22] = 1 - .9 * u; o[8] = -.14; o[9] = .70; o[10] = .44; o[6] = .1; },
  /** Hands follow a[3..5] (grip in the figure's own frame), a[6..8] the direction of the grip bar. */
  crank(o, t, s, a) {
    stand(o); o[14] = -.16; o[17] = .17; o[16] = .14; o[19] = -.16;
    o[11] = a[3] + a[6] * .10; o[12] = a[4] + a[7] * .10; o[13] = a[5] + a[8] * .10; o[8] = a[3] - a[6] * .10; o[9] = a[4] - a[7] * .10; o[10] = a[5] - a[8] * .10;
    if (o[8] > o[11]) for (let i = 0; i < 3; i++) { const q = o[8 + i]; o[8 + i] = o[11 + i]; o[11 + i] = q; }
    const low = 1.12 - a[4]; o[3] = .16 + .45 * cl(low, 0, .7) + .30 * cl(a[5] - .50, -.3, .45); o[1] -= .20 * cl(low, 0, .8) + .02; o[2] = cl(a[5] - .50, -.16, .42) * .75; o[4] = -.25 * cl(a[3], -.4, .4); o[6] = .12;
    for (let i = 0; i < 3; i++) {                                                           // step and stoop until the grip is within reach
      const y = o[1] + .43 * C(o[3]), z = o[2] + .43 * S(o[3]), dx = a[3] - o[0], dy = a[4] - y, dz = a[5] - z, d = Math.sqrt(dx * dx + dy * dy + dz * dz), q = Math.max(0, d - .43) / d;
      o[0] += dx * q; o[2] += dz * q; o[1] = Math.max(.42, o[1] + dy * q); if (o[1] < .5) o[3] = Math.min(1.15, o[3] + .1);
    }
    o[14] += o[0]; o[17] += o[0]; o[16] += o[2] * .8; o[19] += o[2] * .8;
  },
  /** Walking a bar round: a[0] phase, a[4] height of the bar, a[5] how far ahead. */
  capstan(o, t, s, a) { MOVES.walk(o, t, s, a); o[3] = .30; o[8] = -.17; o[9] = a[4]; o[10] = a[5]; o[11] = .17; o[12] = a[4]; o[13] = a[5]; o[6] = -.12; },
  stoke(o, t, s) {
    stand(o); let x = t * .26 + s; x -= Math.floor(x); const go = ease((x - .30) / .14) - ease((x - .52) / .16), dip = ease(x / .12) - ease((x - .16) / .12);
    o[3] = .24 + .34 * dip + .28 * go; o[1] -= .08 + .06 * dip; o[14] = -.15; o[16] = .26; o[17] = .17; o[19] = -.22; o[2] = .08 * go; o[4] = -.9 * dip;
    const dx = -.9 * dip, dz = 1 - .6 * dip; two(o, .16 + .05 * dip, .86 - .10 * dip, .12 + .30 * go, dx, -.18 - .4 * dip + .12 * go, dz, .40);
    if (x > .8) { o[8] = -.10; o[9] = 1.28; o[10] = .16; o[6] = -.1; }                     // wipes the brow
  },
  tend(o, t, s, a) { stand(o); const y = cl(a[4] || 1, .55, 1.45), q = t * .9 + s * 9; o[3] = .12 + .35 * cl(1.05 - y, 0, .5); o[1] -= .12 * cl(1 - y, 0, .5); o[8] = -.13; o[9] = y + .05 * S(q * 2.1); o[10] = .36 + .06 * S(q); o[11] = .13; o[12] = y + .05 * S(q * 2.1 + 2.2); o[13] = .36 + .06 * S(q + 2); o[6] = .16; o[7] = .25 * S(q * .4); },
  pour(o, t, s, a) { stand(o); let x = t * .16 + s; x -= Math.floor(x); const u = ease(x / .25) - ease((x - .65) / .25), y = .75 + ((a[4] || 1.1) + .1 - .75) * u; o[3] = .30 - .22 * u; o[1] -= .10 * (1 - u); o[8] = -.16; o[9] = Math.min(1.55, y); o[10] = .34; o[11] = .16; o[12] = Math.min(1.55, y); o[13] = .34; },
  think(o, t, s) { stand(o); o[1] = .47; o[2] = -.05; o[3] = .20; o[14] = -.13; o[16] = .33; o[17] = .13; o[19] = .36; o[23] = 0; o[24] = .60; o[25] = .26; o[26] = .22; o[8] = -.20; o[9] = .60; o[10] = .26; const w = ease(S(t * .4 + s * 9) * 3); o[11] = .05 + .06 * S(t * 5) * w; o[12] = 1.10 + (.63 - 1.10) * w; o[13] = .14 + .14 * w; o[6] = .30 * w + .05; o[7] = .3 * (1 - w); },
  rest(o, t, s) { stand(o); o[1] = .43; o[2] = -.06; o[3] = .14 + .02 * S(t * 1.3 + s * 6); o[14] = -.13; o[16] = .34; o[17] = .14; o[19] = .40; o[8] = -.15; o[9] = .52; o[10] = .26; o[11] = .15; o[12] = .52; o[13] = .28; o[6] = .10 + .08 * S(t * .3 + s * 8); o[7] = .5 * S(t * .21 + s * 12); },
  gather(o, t, s) { stand(o); let x = t * .33 + s; x -= Math.floor(x); const u = ease(x / .3) - ease((x - .6) / .3); o[3] = .15 + .75 * u; o[1] -= .22 * u; o[16] = .15; o[19] = -.14; o[11] = .14; o[12] = .85 - .58 * u; o[13] = .22 + .22 * u; o[8] = -.18; o[9] = .72; o[10] = .28; o[6] = -.1; },
  guard(o, t, s) { stand(o); o[14] = -.17; o[17] = .17; o[16] = .16; o[19] = -.14; o[1] -= .05; o[11] = .32; o[12] = 1.02; o[13] = .20; o[20] = .02; o[21] = 1; o[22] = .10; o[8] = -.16; o[9] = 1.02; o[10] = .34; o[7] = .7 * S(t * .5 + s * 9); },
  lead(o, t, s) { stand(o); o[4] = .16 * S(t * .5 + s); o[11] = .34; o[12] = 1.08; o[13] = .18; o[20] = 0; o[21] = 1; o[22] = .02; const w = ease(S(t * .55 + s * 7) * 2.5); o[8] = -.30 - .10 * w; o[9] = .82 + .42 * w + .04 * S(t * 3) * w; o[10] = .10 + .30 * w; o[7] = .4 * S(t * .3 + s * 4); o[27] = .10 + .03 * S(t * 1.1); }
};

// ---- pose -> matrices ----------------------------------------------------------------------------------------------
// Vectors travel in these fixed arrays: numbers handed to a function one by one are boxed, 200 KB a picture for a full yard.
const E = new Float64Array(3), H = new Float64Array(3), SH = new Float64Array(3), TIP = new Float64Array(3), FRONT = new Float64Array(3), AX = new Float64Array(12), rt = Math.sqrt;
/** Limb piece from P to Q hanging along -y, its front (+z) towards FRONT. */
function piece(o, k, P, Q) {
  let yx = P[0] - Q[0], yy = P[1] - Q[1], yz = P[2] - Q[2], l = 1 / (rt(yx * yx + yy * yy + yz * yz) || 1); yx *= l; yy *= l; yz *= l;
  let fx = FRONT[0], fy = FRONT[1], fz = FRONT[2]; const d = fx * yx + fy * yy + fz * yz; fx -= d * yx; fy -= d * yy; fz -= d * yz; l = rt(fx * fx + fy * fy + fz * fz); if (l < 1e-4) { fx = yz; fy = 0; fz = -yx; l = rt(fx * fx + fz * fz) || 1; } fx /= l; fy /= l; fz /= l;
  o[k] = yy * fz - yz * fy; o[k + 1] = yx; o[k + 2] = fx; o[k + 3] = P[0]; o[k + 4] = yz * fx - yx * fz; o[k + 5] = yy; o[k + 6] = fy; o[k + 7] = P[1]; o[k + 8] = yx * fy - yy * fx; o[k + 9] = yz; o[k + 10] = fz; o[k + 11] = P[2];
}
/** Two bones a, b from SH towards p[i..i + 2], bending towards FRONT. Joint in E, reached end in H. */
function reach(p, i, a, b) {
  const ax = SH[0], ay = SH[1], az = SH[2]; let dx = p[i] - ax, dy = p[i + 1] - ay, dz = p[i + 2] - az, px = FRONT[0], py = FRONT[1], pz = FRONT[2], d = rt(dx * dx + dy * dy + dz * dz) || 1e-4; dx /= d; dy /= d; dz /= d;
  const D = cl(d, Math.abs(a - b) + .02, (a + b) * .999), x = (a * a - b * b + D * D) / (2 * D), h = rt(Math.max(0, a * a - x * x)), q = px * dx + py * dy + pz * dz;
  px -= q * dx; py -= q * dy; pz -= q * dz; const l = h / (rt(px * px + py * py + pz * pz) || 1);
  E[0] = ax + dx * x + px * l; E[1] = ay + dy * x + py * l; E[2] = az + dz * x + pz * l; H[0] = ax + dx * D; H[1] = ay + dy * D; H[2] = az + dz * D;
}
/** A point fixed to the torso. */
function at(x, y, z, q) { for (let d = 0; d < 3; d++) q[d] = AX[9 + d] + AX[d] * x + AX[3 + d] * y + AX[6 + d] * z; }
/** Write the thirteen matrices of pose p into o from offset k. */
export function bend(p, o, k) {
  const a = p[3], b = p[4], r = p[5], ca = C(a), sa = S(a), cb = C(b), sb = S(b), cr = C(r), sr = S(r);
  // torso axes: turn, then lean forward, then a little roll
  AX[6] = sb * ca; AX[7] = -sa; AX[8] = cb * ca; const y0x = sb * sa, y0y = ca, y0z = cb * sa, x0x = cb, x0z = -sb;
  AX[0] = x0x * cr + y0x * sr; AX[1] = y0y * sr; AX[2] = x0z * cr + y0z * sr; AX[3] = y0x * cr - x0x * sr; AX[4] = y0y * cr; AX[5] = y0z * cr - x0z * sr;
  AX[9] = p[0]; AX[10] = p[1]; AX[11] = p[2];
  for (let d = 0; d < 3; d++) for (let c = 0; c < 4; c++) o[k + d * 4 + c] = AX[c * 3 + d];
  // head: keeps mostly level whatever the back does
  at(0, .535, .01, E); const nod = a * .45 + p[6], look = b * .4 + p[7], cn = C(nod), sn = S(nod), cl_ = C(look), sl = S(look), h0 = k + HEAD * 12;
  o[h0] = cl_; o[h0 + 1] = sl * sn; o[h0 + 2] = sl * cn; o[h0 + 3] = E[0]; o[h0 + 4] = 0; o[h0 + 5] = cn; o[h0 + 6] = -sn; o[h0 + 7] = E[1]; o[h0 + 8] = -sl; o[h0 + 9] = cl_ * sn; o[h0 + 10] = cl_ * cn; o[h0 + 11] = E[2];
  for (let s = -1; s <= 1; s += 2) {
    const h = s < 0 ? 8 : 11, U = (s < 0 ? UAL : UAR) * 12 + k, F = (s < 0 ? FAL : FAR) * 12 + k;
    at(s * SHX, SHY, 0, SH); FRONT[0] = s * .55; FRONT[1] = -.55; FRONT[2] = -.75; reach(p, h, UPPER, FORE);
    FRONT[0] = 0; FRONT[1] = .2; FRONT[2] = 1; piece(o, U, SH, E); FRONT[0] = s * -.2; FRONT[1] = .5; piece(o, F, E, H);
    if (s > 0) {
      const dx = p[20], dy = p[21], dz = p[22], l = 1 / (rt(dx * dx + dy * dy + dz * dz) || 1);
      TIP[0] = H[0] - dx * l; TIP[1] = H[1] - dy * l; TIP[2] = H[2] - dz * l; FRONT[0] = 0; FRONT[1] = dz * l > .3 ? -1 : -.02; FRONT[2] = dy * l > -.2 ? .9 : .2; piece(o, k + TOOL * 12, H, TIP);
    }
    const f = s < 0 ? 14 : 17, T = (s < 0 ? THL : THR) * 12 + k, L = (s < 0 ? SHL : SHR) * 12 + k;
    SH[0] = AX[9] + AX[0] * s * HPX; SH[1] = AX[10] - .01; SH[2] = AX[11] + AX[2] * s * HPX;
    FRONT[0] = s * .12; FRONT[1] = .1; FRONT[2] = 1; reach(p, f, THIGH, SHIN);
    FRONT[0] = 0; FRONT[1] = 0; piece(o, T, SH, E); FRONT[0] = s * .12; FRONT[1] = .25; piece(o, L, E, H);
  }
  at(0, .475, -.01, E); const w = p[27] - a * .75, cw = C(w), sw = S(w), c0 = k + CLOAK * 12, q0 = k + PROP * 12;
  o[c0] = cb; o[c0 + 1] = sb * sw; o[c0 + 2] = sb * cw; o[c0 + 3] = E[0]; o[c0 + 4] = 0; o[c0 + 5] = cw; o[c0 + 6] = -sw; o[c0 + 7] = E[1]; o[c0 + 8] = -sb; o[c0 + 9] = cb * sw; o[c0 + 10] = cb * cw; o[c0 + 11] = E[2];
  const ct = C(p[26]), st = S(p[26]); o[q0] = 1; o[q0 + 1] = o[q0 + 2] = o[q0 + 4] = o[q0 + 8] = 0; o[q0 + 3] = p[23]; o[q0 + 5] = ct; o[q0 + 6] = -st; o[q0 + 7] = p[24]; o[q0 + 9] = st; o[q0 + 10] = ct; o[q0 + 11] = p[25];
}

const SKINS = [[.96, .80, .66], [.90, .70, .54], [.80, .58, .42], [.66, .45, .31], [.50, .33, .23], [.38, .25, .18]], HAIRS = [[.12, .09, .08], [.24, .15, .10], [.40, .25, .14], [.62, .42, .22], [.55, .22, .12], [.16, .13, .13]];
/** Skin and hair run in families: each people keeps to a narrow band chosen from its hue. */
export function complexion(hue, seed, age, skin, hair) {
  const q = cl(hash(Math.round(hue * 40), 3) * 4.4 + (hash(seed, 11) - .5) * 1.1, 0, 4.99), i = Math.floor(q), f = q - i, h = HAIRS[Math.floor(cl(hash(Math.round(hue * 40), 5) * 4 + hash(seed, 12) * 2, 0, 5.9))], g = cl((age - 42) / 24, 0, 1) * (.6 + .4 * hash(seed, 13));
  for (let j = 0; j < 3; j++) { skin[j] = SKINS[i][j] + (SKINS[Math.min(5, i + 1)][j] - SKINS[i][j]) * f; hair[j] = h[j] + ([.80, .79, .76][j] - h[j]) * g; }
}
