// A book of roads. Finding the roads of a planet takes a phone many minutes, and until then they come up one by one, and a town
// waits for its roads before it can be laid out. A recorded history has the same roads every time, so tools/bake_roads.mjs finds them
// once and writes them down beside the recording (`roads` in the manifest). Roads (roads.js) looks here before it seeks by itself:
// the four things it remembers, legs, detours, trails and pieces, each with the lands of the history in which it holds.
// What is asked for and is not here is sought as ever; so it is with a planet grown in the page, which has no book.
//
// The file: length of the JSON (uint32), the JSON, then three lists: x y z of all points in steps of 9 mm, as differences from where the last two
// lead; the heights of the points of pieces in steps of 2 cm, as differences from the last (both in numbers of one to five bytes); their kinds.
import { METRE } from './rivers.js';
export const BOOK = 8;                                 // raised whenever roads.js finds other lines than before: an old book is then refused, and says so
const METRES = 1 / METRE, STEP = 2 ** 25, HIGH = 50, KINDS = ['legs', 'detours', 'trails', 'pieces'];

/** A name for a land by what it is made of, the same here and where the book was written. */
export function landName(z, down) {
  let a = 0x811c9dc5, b = 0x9e3779b1; const f = new Float32Array(1), i = new Int32Array(f.buffer);
  for (let c = 0; c < z.length; c++) { f[0] = z[c]; a = Math.imul(a ^ i[0], 0x01000193); b = Math.imul(b ^ (down ? down[c] : -7) + (a >>> 7), 0x85ebca6b); } return (a >>> 0).toString(36) + (b >>> 0).toString(36);
}

/** lands: names. entries: {legs: [{key, l, in: [first, last, first, last..]}]..}, l as roads.js keeps it. -> Uint8Array */
export function writeBook(lands, entries, check) {
  const head = { v: BOOK, lands, check }, places = [], ups = [], kinds = []; const put = (out, n) => { let u = n < 0 ? -n * 2 - 1 : n * 2; while (u >= 128) { out.push(u % 128 + 128); u = Math.floor(u / 128); } out.push(u); };
  for (const k of KINDS) head[k] = entries[k].map(({ key, l, in: at }) => {
    if (k === 'legs' || k === 'detours') return [key, l.path, l.cost === Infinity ? null : +l.cost.toFixed(1), at]; const trail = k === 'trails', n = trail ? l.p ? l.p.length : 0 : l.n; const at0 = [0, 0, 0], go = [0, 0, 0]; let h = 0;
    for (let i = 0; i < n; i++) { const p = trail ? l.p[i] : { x: l.dir[i * 3], y: l.dir[i * 3 + 1], z: l.dir[i * 3 + 2] }, q = [p.x, p.y, p.z]; for (let d = 0; d < 3; d++) { const X = Math.round(q[d] * STEP), e = X - at0[d]; put(places, e - go[d]); at0[d] = X; go[d] = i ? e : 0; } if (!trail) { const H = Math.round(l.up[i] * HIGH); put(ups, H - h); h = H; kinds.push(l.kind[i]); } }
    return trail ? [key, n, l.cost === Infinity ? null : +l.cost.toFixed(1), l.straight ? 1 : 0, at] : [key, n, l.key.slice(l.key.lastIndexOf('#') + 1), at];
  });
  head.sizes = [places.length, ups.length]; const text = new TextEncoder().encode(JSON.stringify(head)), all = new Uint8Array(4 + text.length + places.length + ups.length + kinds.length); new DataView(all.buffer).setUint32(0, text.length, true); let o = 4; for (const l of [text, places, ups, kinds]) { all.set(l, o); o += l.length; } return all;
}

/** How many trails and pieces stay unpacked, some 3 kB each. All of a long history would be 30 to 100 MB. */
export const OPEN = 2000;
export class Book {
  constructor(bytes) {
    this.bytes = bytes; this.open = new Set(); const n = new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + n))); if (head.v !== BOOK) throw new Error('a book of roads of another kind'); this.lands = head.lands; this.check = head.check; let at = 4 + n, up = at + head.sizes[0], kind = up + head.sizes[1];
    const skip = (at, n) => { while (n) if (bytes[at++] < 128) n--; return at; };
    for (const k of KINDS) { const M = this[k] = new Map(); for (const e of head[k]) { const r = { e, at, up, kind, l: null }, was = M.get(e[0]); if (was) was.push(r); else M.set(e[0], [r]); if (k === 'trails' || k === 'pieces') at = skip(at, e[1] * 3); if (k === 'pieces') { up = skip(up, e[1]); kind += e[1]; } } }
  }
  /** Which land of the book this is, or -1: also when the book was written for other land than the program now makes of the same record. */
  number(name, land) {
    const k = this.lands.indexOf(name); if (k < 0) return -1; const c = this.check[k] || []; let off = 0;
    for (let i = 0; i < c.length; i += 4) if (Math.abs(land.height(c[i], c[i + 1], c[i + 2]) - c[i + 3]) > .3) off++; if (off > c.length / 4 * .05) { console.warn(`the book of roads does not fit this land (${off} of ${c.length / 4} heights differ): roads are sought anew`); return -1; } return k;
  }
  /** Only between two jobs, as roads.js `trim`: what was unpacked first is packed up again, and unpacked anew when it is asked for. */
  trim() { if (this.open.size > OPEN) { let n = this.open.size - OPEN * .7; for (const r of this.open) { if (n-- <= 0) break; r.l = null; this.open.delete(r); } } }
  /** What roads.js would have found in land k, or undefined. The same thing every time it is asked. */
  find(kind, key, k) {
    const list = this[kind].get(key); if (!list) return undefined; const r = list.find(({ e }) => { const l = e[e.length - 1]; for (let i = 0; i < l.length; i += 2) if (k >= l[i] && k <= l[i + 1]) return true; return false; }); if (!r) return undefined; if (r.l) return r.l; const { e } = r;
    if (kind === 'legs' || kind === 'detours') return r.l = { path: e[1], cost: e[2] ?? Infinity, seen: null };
    this.open.add(r); const { bytes } = this; let at = r.at; const read = () => { let u = 0, m = 1, b; do { b = bytes[at++]; u += (b & 127) * m; m *= 128; } while (b > 127); return u % 2 ? -(u + 1) / 2 : u / 2; }; const n = e[1], D = new Float64Array(n * 3), q = [0, 0, 0], go = [0, 0, 0];
    for (let i = 0; i < n; i++) { for (let d = 0; d < 3; d++) { const s = go[d] + read(); q[d] += s; go[d] = i ? s : 0; } const l = 1 / Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]); for (let d = 0; d < 3; d++) D[i * 3 + d] = q[d] * l; }
    if (kind === 'trails') return r.l = { p: n ? Array.from({ length: n }, (_, i) => ({ x: D[i * 3], y: D[i * 3 + 1], z: D[i * 3 + 2] })) : null, cost: e[2] ?? Infinity, straight: !!e[3], seen: null };
    const P = { key: key + '#' + e[2], n, len: 0, dir: D, up: new Float32Array(n), s: new Float64Array(n), kind: new Uint8Array(n), gate: null, seen: null }; let h = 0; at = r.up;
    for (let i = 0; i < n; i++) { const o = i * 3; h += read(); P.up[i] = h / HIGH; P.kind[i] = bytes[r.kind + i]; if (i) P.len += Math.sqrt((D[o] - D[o - 3]) ** 2 + (D[o + 1] - D[o - 2]) ** 2 + (D[o + 2] - D[o - 1]) ** 2) * METRES; P.s[i] = P.len; } return r.l = P;
  }
}
