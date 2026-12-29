// Which dye each people has. The recording gives a people the hue of its culture, and all peoples of one family have nearly the same: on a map nobody
// could tell them apart. So each people takes a dye of its own when it is founded, one of sixteen round the ring of colours (shaders/globe-common.js):
// the one that differs most from those of the peoples there are at that moment, most of all from its kin, who live beside it. It keeps that dye for good,
// whoever leads it, and later peoples change nothing about earlier ones, so a history that is still growing keeps its colours too.
//
// A finished history is known from end to end: tools/bake_dyes.mjs measures who lived beside whom and for how long, and writes the best choice (`settle`)
// into the manifest of a packed recording as `dyes`.
//
//   dyes.learn(peoples.json, manifest.dyes)   dyes.of(leader, step) -> hue 0..1 or null       dyes.dress(frame): writes the dye of its people over `folk` of every town
//   frame.sites.kin[row]       the hue of the culture, as recorded
const RING = ['#b8452f', '#d98a3d', '#dcb14c', '#7f9a5a', '#3f8f86', '#3d6d9c', '#5b4f8f', '#a34a78'].map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255));
export const DYES = 16;
/** Colour as an eye sees it: lightness and two axes of hue, about 0..100. */
export const lab = rgb => {
  const [r, g, b] = rgb.map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4), f = t => t > .008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
  const x = f((.4124 * r + .3576 * g + .1805 * b) / .95047), y = f(.2126 * r + .7152 * g + .0722 * b), z = f((.0193 * r + .1192 * g + .9505 * b) / 1.08883); return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
};
const SEEN = Array.from({ length: DYES }, (_, k) => { const h = k * 8 / DYES, i = Math.floor(h); return lab(RING[i].map((v, c) => v + (RING[(i + 1) % 8][c] - v) * (h - i))); });
/** How far apart two dyes are to the eye; under some 20 they are taken for one another on a map. */
export const apart = (a, b) => Math.hypot(...SEEN[a].map((v, i) => v - SEEN[b][i]));
const WIDE = 25, clash = d => 9 * Math.exp(-((d / WIDE) ** 2)), taste = (k, p) => ring(k / DYES, p.folk) * .25 + (k % 2) * .06;          // rather something like the hue of its culture, and one of the eight pure dyes
// Peoples of one time do not share a dye while there are enough, however far apart they live: a legend may list both.
const TWIN = .7, ring = (a, b) => Math.abs(((a - b + 1.5) % 1) - .5);

/** The best dyes for a history that is over. near: [[people, people, how much they are seen side by side] ...] -> {people: dye}. */
export function settle(peoples, near) {
  const P = Object.entries(peoples).map(([k, p]) => ({ id: +k, ...p })), at = new Map(P.map(p => [p.id, []])), dye = new Map(); for (const [a, b, w] of near) { at.get(a).push([b, w]); at.get(b).push([a, w]); }
  const end = Math.max(...P.map(p => p.ended_step ?? p.founded_step)) + 1, cost = (p, k) => { let c = taste(k, p), all = 0; for (const [q, w] of at.get(p.id)) all += w; for (const [q, w] of at.get(p.id)) if (dye.has(q)) c += clash(apart(k, dye.get(q))) * (.3 + 3 * w / all); for (const q of P) if (q !== p && dye.get(q.id) === k) { const t = Math.min(p.ended_step ?? end, q.ended_step ?? end) - Math.max(p.founded_step, q.founded_step); if (t > 0) c += TWIN * .5 * (.3 + .7 * t / ((p.ended_step ?? end) - p.founded_step)); } return c; };
  P.sort((a, b) => at.get(b.id).length - at.get(a.id).length || a.id - b.id);
  for (let turn = 0; turn < 40; turn++) { let moved = false; for (const p of P) { let best = 0, low = Infinity; for (let k = 0; k < DYES; k++) { const c = cost(p, k); if (c < low - 1e-9) { low = c; best = k; } } if (dye.get(p.id) !== best) { dye.set(p.id, best); moved = true; } } if (!moved) break; }
  return Object.fromEntries([...dye].sort((a, b) => a[0] - b[0]));
}

export class Dyes {
  constructor() { this.dye = new Map(); this.led = new Map(); this.size = 0; }
  /** Learn of peoples; those known already keep their dye, `given` ones have theirs. True when something is new. */
  learn(peoples, given = null) {
    const all = Object.entries(peoples || {}).map(([k, p]) => ({ id: +k, ...p })).sort((a, b) => a.founded_step - b.founded_step || a.id - b.id), by = new Map(all.map(p => [p.id, p])), was = JSON.stringify([...this.dye]) + this.size;
    for (const id of [...this.dye.keys()]) if (!by.has(id)) this.dye.delete(id);                      // a past that was undone
    const kin = (a, b) => { const up = p => { const l = []; for (let q = p; q && l.length < 6; q = by.get(q.from)) l.push(q.id); return l; }, A = up(a), B = up(b); for (let i = 0; i < A.length; i++) { const j = B.indexOf(A[i]); if (j >= 0) return i + j; } return 9; };
    for (const p of all) {
      if (this.dye.has(p.id)) continue; if (given?.[p.id] !== undefined) { this.dye.set(p.id, given[p.id]); continue; } const near = []; for (const q of all) if (q !== p && this.dye.has(q.id) && q.founded_step <= p.founded_step && !(q.ended_step !== null && q.ended_step <= p.founded_step)) near.push([this.dye.get(q.id), 1 / (1 + kin(p, q) ** 1.5 * .5)]);
      let best = 0, low = Infinity; for (let k = 0; k < DYES; k++) { let c = taste(k, p); for (const [d, w] of near) c += w * clash(apart(k, d)) + (d === k ? TWIN : 0); if (c < low - 1e-9) { low = c; best = k; } }
      this.dye.set(p.id, best);
    }
    this.led.clear(); this.size = 0; for (const p of all) for (const [s, u] of p.roots || []) { this.size++; const l = this.led.get(u) || this.led.set(u, []).get(u); l.push([s, p.id]); } for (const l of this.led.values()) l.sort((a, b) => a[0] - b[0]);
    return was !== JSON.stringify([...this.dye]) + this.size;
  }
  /** The people that somebody leads at a moment, or null. */
  people(root, step = Infinity) { const l = this.led.get(root); if (!l) return null; let id = null; for (const [s, p] of l) if (s <= step) id = p; return id; }
  of(root, step) { const id = this.people(root, step); return id === null ? null : this.dye.get(id) / DYES; }
  dress(frame) {
    const t = frame.sites, S = frame.data.S, rows = t.rows; if (S.folk === undefined || S.root_uid === undefined) return frame;
    if (!t.kin) { t.kin = new Float32Array(t.n); for (let r = 0; r < t.n; r++) t.kin[r] = t.at(r, S.folk); }
    for (let r = 0; r < t.n; r++) { const h = this.of(t.at(r, S.root_uid), frame.step); rows[r * t.stride + S.folk] = h ?? t.kin[r]; }
    return frame;
  }
}
