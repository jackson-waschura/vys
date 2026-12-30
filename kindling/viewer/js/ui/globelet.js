// The whole planet as a little ball, for the card that shows itself while time is being pulled: the same land (ctx.land), turned as the camera looks at it,
// in the colours of the cloth, with a dot of its people's dye on every place of that year. One point of it is one point of the screen, so its shores are
// curves. Made in small steps for ctx.chore, and what does not change with the year is kept.
import { coarse } from './coarse.js';
import { clamp, folkCss } from './kit.js';

const soft = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const SEA = [[38, 80, 104], [58, 112, 130], [112, 158, 160]], GROUND = { bare: [206, 188, 146], green: [156, 160, 106], wood: [92, 116, 78], field: [201, 178, 104], high: [160, 144, 122], snow: [238, 236, 228], ice: [214, 226, 230] };
/** Which places are written with a dot, least first, and how large it is in points of the page. */
export const dots = (frame, S) => { const t = frame.sites, out = []; for (let r = 0; r < t.n; r++) { const pop = t.at(r, S.pop); if (pop >= .5) out.push({ uid: t.at(r, S.uid), cell: t.at(r, S.cell), hue: t.at(r, S.folk), pop, r: clamp(1.1 + .42 * Math.log2(1 + pop / 14), 1.4, 3.1) }); } return out.sort((a, b) => a.pop - b.pop); };

export function create(ctx, css) {
  const { grid, data, rig } = ctx, el = document.createElement('canvas'); el.style.width = el.style.height = css + 'px';
  const C = coarse(ctx); let ball = null, waits = null;
  /** What stays while the years go by: for every point its direction, how high it lies, how far from the shore, and its light. */
  function* turn(px) {
    const f = rig.focus, w = rig.fwd, r = rig.right, key = [px, ...[f, w].flatMap(v => [v.x, v.y, v.z].map(x => x.toFixed(2)))].join(); if (ball && ball.key === key && ball.land === C.of) return ball;
    const n = px * px, b = { key, land: C.of, px, f: f.clone(), w: w.clone(), r: r.clone(), dir: new Float32Array(n * 3), h: new Float32Array(n), coast: new Float32Array(n), lit: new Float32Array(n), a: new Float32Array(n) }, R = px / 2 - 1;
    for (let y = 0; y < px; y++) {
      if (y % 6 === 5) yield;
      for (let x = 0; x < px; x++) {
        const X = (x + .5 - px / 2) / R, Y = (px / 2 - y - .5) / R, q = Math.hypot(X, Y), p = y * px + x; b.a[p] = clamp((1 - q) * R + .5, 0, 1); if (!b.a[p]) continue;
        const k = q > .9995 ? .9995 / q : 1, Z = Math.sqrt(1 - Math.min(.999, (X * X + Y * Y) * k * k)), dx = r.x * X * k + w.x * Y * k + f.x * Z, dy = r.y * X * k + w.y * Y * k + f.y * Z, dz = r.z * X * k + w.z * Y * k + f.z * Z; b.dir[p * 3] = dx; b.dir[p * 3 + 1] = dy; b.dir[p * 3 + 2] = dz;
        C.read(dx, dy, dz); b.h[p] = C.h; b.coast[p] = C.coast;
      }
    }
    // light from the upper left: folds of the ground, and the ball itself
    for (let y = 0; y < px; y++) for (let x = 0; x < px; x++) { const p = y * px + x; if (!b.a[p]) continue; const l = x && b.a[p - 1] ? p - 1 : p, u = y && b.a[p - px] ? p - px : p, X = (x + .5 - px / 2) / R, Y = (px / 2 - y - .5) / R, Z = Math.sqrt(Math.max(0, 1 - X * X - Y * Y)), rise = Math.max(0, b.h[p]) * 2 - Math.max(0, b.h[l]) - Math.max(0, b.h[u]), ball = clamp(-.36 * X + .44 * Y + .82 * Z, 0, 1); b.lit[p] = (.5 + .56 * ball) * (1 + clamp(rise / 900 * px / 190, -.22, .2)); }
    return ball = b;
  }
  function* draw(frame) {
    const px = Math.round(css * Math.min(3, devicePixelRatio || 1)), b = yield* turn(px), img = new ImageData(px, px), o = img.data, [low, high] = ctx.land?.high || [600, 2500], F = n => frame.field(n), snow = F('snow'), ice = F('ice'), wood = F('forest'), moist = F('moist'), farm = F('farm'), c = [0, 0, 0], to = (k, t) => { for (let i = 0; i < 3; i++) c[i] += (k[i] - c[i]) * t; };
    for (let p = 0; p < px * px; p++) {
      if (p % 2500 === 2499) yield; if (!b.a[p]) continue; const x = b.dir[p * 3], y = b.dir[p * 3 + 1], z = b.dir[p * 3 + 2], h = b.h[p], S = k => k ? grid.sample(k, x, y, z) : 0, shore = soft(-.035, .035, b.coast[p]);
      if (shore < 1) { const d = Math.max(0, -h); c[0] = SEA[2][0]; c[1] = SEA[2][1]; c[2] = SEA[2][2]; to(SEA[1], soft(0, 260, d)); to(SEA[0], soft(200, 2600, d)); to(GROUND.ice, soft(.25, .7, S(ice)) * .92); } if (shore > 0) { const s = [c[0], c[1], c[2]];
        c[0] = GROUND.bare[0]; c[1] = GROUND.bare[1]; c[2] = GROUND.bare[2]; to(GROUND.green, soft(.2, .7, S(moist))); to(GROUND.wood, soft(.1, .8, S(wood)) * .8); to(GROUND.field, soft(.05, .6, S(farm)) * .6); to(GROUND.high, soft(low, high, h) * .75); to(GROUND.snow, soft(3, 12, S(snow)) * .95);
        const inked = 1 - .34 * (1 - soft(.0, .16, b.coast[p])); for (let i = 0; i < 3; i++) c[i] = s[i] + (c[i] * inked - s[i]) * shore; }
      const q = p * 4, l = b.lit[p]; o[q] = c[0] * l; o[q + 1] = c[1] * l; o[q + 2] = c[2] * l; o[q + 3] = 255 * b.a[p];
    }
    if (el.width !== px) el.width = el.height = px; const g = el.getContext('2d'), k = px / css, R = px / 2 - 1; g.putImageData(img, 0, 0);
    const v = b.f.clone(); for (const t of dots(frame, data.S)) { if (!ctx.home(t.uid, v)) grid.dir(t.cell, v); if (v.dot(b.f) < .12) continue; g.beginPath(); g.arc(px / 2 + v.dot(b.r) * R, px / 2 - v.dot(b.w) * R, t.r * k, 0, 7); g.fillStyle = '#241a1d'; g.lineWidth = 1.5 * k; g.strokeStyle = '#241a1d'; g.stroke(); g.fillStyle = folkCss(ctx, t.hue); g.fill(); }
  }
  const paint = frame => { waits = null; if (C.ready()) ctx.chore('globelet', () => draw(frame)); else waits = frame; };
  return { el, paint, /** Ask for the land before anybody pulls, and draw what was asked for too early. */ warm() { if (C.ready() && waits) paint(waits); } };
}
