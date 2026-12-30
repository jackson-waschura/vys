// Names beside their spots, without a browser: in the very crowd in which the two greatest towns of a planet had no name, and in crowds made up, every name
// that finds a place clashes with nothing, the great ones all find one, and a name stays where it is while the map moves under it.
import { place, boxAt, lineTo, led, hits, crosses } from '../../viewer/js/ui/place.js';
let bad = 0; const say = (ok, t) => { if (!ok) { bad++; console.log('WRONG ' + t); } }, fits = b => b[0] >= 6 && b[1] >= 6 && b[2] <= 406 && b[3] <= 760;
/** Lays them all, the greatest first. spots: [name, people, x, y, r]; was: Map name -> place */
export function lay(spots, was = new Map()) {
  const boxes = spots.map(([n, , x, y, r]) => [x - r - 1, y - r - 1, x + r + 1, y + r + 1, n, true]), lines = [], out = new Map();
  for (const [n, pop, x, y, r] of spots.slice().sort((a, b) => b[1] - a[1])) { const w = 4 + n.length * (pop > 70 ? 8.6 : 7.6), h = pop > 70 ? 21 : 19, k = place({ id: n, x, y, r, off: r + 5, w, h, was: was.get(n) ?? -1, lead: true }, [], boxes, lines, fits); if (k < 0) continue; const b = boxAt(k, x, y, r + 5, w, h, [0, 0, 0, 0, n]); b[4] = n + '!'; b.k = k; boxes.push(b); if (led(k)) lines.push(b.line = lineTo(b, x, y, r)); out.set(n, b); }
  return out;
}
const check = (S, out, what) => { const L = [...out]; for (const [n, b] of L) { say(fits(b), `${what}: ${n} hangs out of the picture`); for (const [m, c] of L) { if (m < n) say(!hits(b, c, 0), `${what}: ${n} and ${m} lie on each other`); if (m !== n && c.line) say(!crosses(b, ...c.line), `${what}: the line of ${m} runs through ${n}`); } for (const [m, , x, y, r] of S) say(!hits(b, [x - r, y - r, x + r, y + r], 0) , `${what}: ${n} lies on the spot of ${m}`); } };
const strait = r => [['Cethossa', 153, 176, 414, 7.5], ['Phithephea', 147, 148, 424, 8], ['Desene', 87, 105, 434, 6.1], ['Cethea', 71, 102, 380, 4.8], ['Latton', 46, 208, 396, 5.8], ['Dorithea', 44, 181, 482, 5.5], ['Aesossa', 37, 160, 464, 5.6], ['Dolephea', 28, 171, 521, 3.6], ['Ealossa', 13, 207, 503, 4.3], ['Aorpolis', 10, 224, 522, 3.3]].map(q => [...q.slice(0, 4), q[4] * r]);
for (const r of [1, .65]) { const S = strait(r), out = lay(S); check(S, out, 'over the strait'); say(out.size === S.length, `over the strait ${S.filter(q => !out.has(q[0])).map(q => q[0])} have no name`); console.log([...out].map(([n, b]) => `${n} ${b.k}`).join(', ')); }
let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, mean = [];
for (let c = 0; c < 200; c++) {
  const S = []; for (let i = 0; S.length < 16 && i < 400; i++) { const x = 206 + (rnd() + rnd() - 1) * 170, y = 380 + (rnd() + rnd() - 1) * 200, r = 2.5 + rnd() * 4; if (S.every(q => Math.hypot(q[2] - x, q[3] - y) > 14)) S.push([String.fromCharCode(65 + S.length) + 'x'.repeat(4 + Math.floor(rnd() * 7)), Math.round(4 + 200 * rnd() ** 2), x, y, r]); }
  const out = lay(S); check(S, out, `crowd ${c}`); mean.push(out.size / S.length); const top = S.slice().sort((a, b) => b[1] - a[1]).slice(0, 3); say(top.every(q => out.has(q[0])), `crowd ${c}: one of the three greatest has no name`);
  // the map slides by a pixel: who has a place keeps it, or nearly all do
  const was = new Map([...out].map(([n, b]) => [n, b.k])), T = S.map(q => [q[0], q[1], q[2] + 1, q[3] + .5, q[4]]), next = lay(T, was); check(T, next, `crowd ${c} moved`); let same = 0; for (const [n, b] of next) if (was.get(n) === b.k) same++; say(same >= out.size - 3, `crowd ${c}: ${out.size - same} names jump when the map slides by a pixel`);
}
console.log(`named in made-up crowds: ${(100 * mean.reduce((a, b) => a + b) / mean.length).toFixed(1)} % (least ${(100 * Math.min(...mean)).toFixed(0)} %)`); process.exit(bad ? 1 : 0);
