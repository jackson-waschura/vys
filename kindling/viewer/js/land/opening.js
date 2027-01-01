// The first view of a recording, finished beforehand. The phone needs many seconds to build the land, and nobody can see the whole planet right before that:
// the coarse squares cut from the outlines alone (`Land.bare`) have no valleys, no lakes and no rivers. So tools/bake_opening.mjs builds the land of the first
// moment once and writes down (`opening` in the manifest) what a picture of the whole planet is made of: the 96 coarsest squares as Land.tile gives them, their
// rivers as layers/squares.js lays them out, the lakes, and where the towns stand. Every number is kept to its last bit, so nothing changes in the picture when
// the land itself is there. A file written for another land or by another program (BOOK in book.js, FORM here) is not used; then all goes as without one.
//
// The file: length of the JSON (uint32), the JSON, then the lists it names, each byte of a number in a run of its own (first all lowest bytes, ..), which gzip likes.
import { BOOK } from './book.js';
export const FORM = 2, EACH = ['h', 'coast', 'deep', 'bank'];          // EACH: what Land.tile gives for every point of a square, as float32
const KIND = { f: Float32Array, i: Int32Array, d: Float64Array, b: Uint8Array };

/** What a point is expected to be from the three before it, as float32: its difference from the truth, counted in steps of that number's last bit, is small.
 *  Seen from so far away the water is as deep as its bed lies low, and no shore is a river's: of `deep` and `bank` only what is otherwise takes any room. */
const g1 = new Float32Array(1), g1i = new Int32Array(g1.buffer);
const guess = (k, V, h, m, p) => { const u = p % m, v = p - u; if (k === 'bank') return 0; if (k === 'deep') { g1[0] = h[p] < 0 ? -h[p] : 0; return g1i[0]; } g1[0] = u && v ? V[p - 1] + V[p - m] - V[p - m - 1] : u ? V[p - 1] : v ? V[p - m] : 0; return g1i[0]; };

/** head: anything for the JSON. lists: {name: typed array}; tiles: [{h, coast, deep, bank}], squares of m x m numbers. -> Uint8Array */
export function writeOpening(head, lists, tiles, m) {
  const M = m * m, T = {}; for (const k of EACH) { const D = T[k] = new Int32Array(tiles.length * M); tiles.forEach((t, n) => { const I = new Int32Array(t[k].buffer, t[k].byteOffset, M); for (let p = 0; p < M; p++) { const e = I[p] - guess(k, t[k], t.h, m, p) | 0; D[n * M + p] = e << 1 ^ e >> 31; } }); }
  const all = { ...lists, ...T }, parts = [], names = []; for (const k in all) { const a = all[k], w = a.BYTES_PER_ELEMENT, n = a.length, b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength), o = new Uint8Array(b.length); for (let i = 0; i < n; i++) for (let y = 0; y < w; y++) o[y * n + i] = b[i * w + y]; parts.push(o); names.push([k, Object.keys(KIND).find(c => a instanceof KIND[c]), n]); }
  const text = new TextEncoder().encode(JSON.stringify({ book: BOOK, form: FORM, m, tiles: tiles.length, ...head, names })), out = new Uint8Array(4 + text.length + parts.reduce((s, p) => s + p.length, 0)); new DataView(out.buffer).setUint32(0, text.length, true); let o = 4; for (const p of [text, ...parts]) { out.set(p, o); o += p.length; } return out;
}

export class Opening {
  /** Throws where the file is of another kind or for another land. name: `landName` of the land it should be for. */
  constructor(bytes, name) {
    const n = new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true), head = this.head = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + n)));
    if (head.form !== FORM || head.book !== BOOK) throw new Error('an opening of another kind'); if (head.land !== name) throw new Error('an opening for another land');
    this.bytes = bytes; this.at = {}; let o = 4 + n; for (const [k, c, len] of head.names) { this.at[k] = [o, c, len]; o += len * KIND[c].BYTES_PER_ELEMENT; } if (o !== bytes.length) throw new Error('an opening cut short');
    this.lakes = this.list('lakes'); this.places = new Map(); const id = this.list('seat'), D = this.list('dir'); id.forEach((s, i) => this.places.set(s, { dir: D.subarray(i * 3, i * 3 + 3) }));
    this.growth = this.list('growth'); this.starts = this.list('starts'); this.segAt = this.list('segAt'); this.R = this.list('rivers'); this.segs = this.list('segs'); this.facts = this.list('facts');
  }
  list(k, from = 0, n = this.at[k][2]) { const [o, c, len] = this.at[k], out = new KIND[c](n), w = out.BYTES_PER_ELEMENT, b = new Uint8Array(out.buffer), B = this.bytes; for (let y = 0; y < w; y++) for (let i = 0, p = o + y * len + from; i < n; i++, p++) b[i * w + y] = B[p]; return out; }
  /** Where a town stands, by the number that `seats` gives it: {dir}, or null. */
  seat(n) { return this.places.get(n) || null; }
  get count() { return this.head.tiles; }
  /** Square number k, as Land.tile gives it but for its rivers, which are laid out already (`laid`). Read when asked for: all at once would hold up the picture. */
  tile(k) {
    const { m, squares } = this.head, M = m * m, [face, level, i, j, scale] = squares[k], q = { face, level, i, j, n: m - 3, m, scale, lo: this.facts[k * 5], hi: this.facts[k * 5 + 1], rivers: null, rgba: new Uint8Array(M * 4) };
    for (const c of EACH) { const D = this.list(c, k * M, M), V = q[c] = new Float32Array(M), I = new Int32Array(V.buffer); for (let p = 0; p < M; p++) { const e = D[p]; I[p] = guess(c, V, q.h, m, p) + (e >>> 1 ^ -(e & 1)) | 0; } }
    for (let p = 0; p < M; p++) { q.rgba[p * 4 + 2] = this.growth[k * M + p]; q.rgba[p * 4 + 3] = this.growth[(this.count + k) * M + p]; }
    q.laid = { R: this.R.subarray(this.starts[k], this.starts[k + 1]), segs: this.segs.slice(this.segAt[k], this.segAt[k + 1]), joins: this.facts[k * 5 + 2], wide: this.facts[k * 5 + 3], shore: !!this.facts[k * 5 + 4] }; return q;
  }
}
