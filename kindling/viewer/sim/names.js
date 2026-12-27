// Port of src/kindling/history/names.py: the same uid, folk and seed give the same name as in Python.
// The syllables themselves come from the layout file, so they are written down only once.
const M = (1n << 64n) - 1n;

function mix(z) {
  z = (z + 0x9E3779B97F4A7C15n) & M;
  z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & M;
  z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & M;
  return z ^ (z >> 31n);
}
class Dice {
  constructor(...seed) {
    this.s = 0x9E3779B97F4A7C15n;
    for (const x of seed) this.s = mix(this.s ^ BigInt.asUintN(64, BigInt(Math.trunc(x))));
  }
  unit() { this.s = mix(this.s); return Number(this.s >> 11n) / 9007199254740992; }
  pick(seq) { return seq[Math.trunc(this.unit() * seq.length)]; }
}

export class Names {
  constructor(words, seed) {
    this.styles = words.styles; this.avoid = words.avoid; this.vowel = new Set(words.vowels);
    this.seed = seed; this.cache = new Map();
    const d = new Dice(seed, 77), left = words.styles.map((_, i) => i);
    this.ring = [];
    while (left.length) this.ring.push(left.splice(Math.trunc(d.unit() * left.length), 1)[0]);
  }
  style(d, folk) {
    const N = this.styles.length, x = (((folk % 1) + 1) % 1) * N, lo = Math.trunc(x), f = x - lo;
    const w = f * f / (f * f + (1 - f) * (1 - f));
    return this.styles[this.ring[(lo + (d.unit() < w ? 1 : 0)) % N]];
  }
  join(a, b) {
    const V = this.vowel, n = a.length;
    if (n && b.length) {
      if (a[n - 1] === b[0]) b = b.slice(1);
      else if (V.has(a[n - 1]) && V.has(b[0]) && n > 1 && V.has(a[n - 2])) a = a.slice(0, -1);
      else if (n > 1 && !V.has(a[n - 1]) && !V.has(a[n - 2]) && !V.has(b[0])) a = a.slice(0, -1);
    }
    return a + b;
  }
  /** again: how many earlier names were already taken by others. */
  word(kind, uid, folk, ending, long, again = 0) {
    const key = `${kind},${uid},${folk},${again}`, hit = this.cache.get(key);
    if (hit) return hit;
    let w = '';
    for (let salt = 20 * again; salt < 20 * again + 20; salt++) {
      const d = new Dice(this.seed, kind, uid, salt);
      let s = this.style(d, folk);
      const first = d.pick(s[0]);
      w = this.join(first, d.pick(s[1]));
      const extra = 1 + (d.unit() < long ? 1 : 0);
      for (let k = 0; k < extra; k++) {
        s = this.style(d, folk);
        w = this.join(w, d.pick(s[2]));
        if (k < extra - 1) w = this.join(w, d.pick(s[1]));
      }
      w = this.join(w, this.lastPick(d, folk, ending));
      if (w.length >= 4 && w.length <= 10 && !this.avoid.some(x => w.includes(x))) break;
    }
    w = w[0].toUpperCase() + w.slice(1);
    if (this.cache.size > 60000) this.cache.clear();
    this.cache.set(key, w);
    return w;
  }
  lastPick(d, folk, ending) { return d.pick(this.style(d, folk)[ending]); }
  person(uid, folk = 0) { return this.word(1, uid, folk, 3, .55); }
  site(uid, folk = 0, again = 0) { return this.word(2, uid, folk, 4, .35, again); }
  people(uid, folk = 0, again = 0) { return 'the ' + this.word(3, uid, folk, 5, .2, again); }
  /** The first name of a 'site' or a 'people' that is not in the set `taken`. */
  unused(make, uid, folk, taken) {
    for (let again = 0; ; again++) { const n = this[make](uid, folk, again); if (!taken.has(n)) return n; }
  }
  planet() { return this.word(4, this.seed, new Dice(this.seed, 5).unit(), 4, .3); }
  mineral(slot) {
    const d = new Dice(this.seed, slot, 6);
    let w = this.word(5, slot, d.unit(), 4, 0);
    while (w.length > 3 && this.vowel.has(w[w.length - 1].toLowerCase())) w = w.slice(0, -1);
    return (w + d.pick(['ite', 'ine', 'ium', 'ar', 'ul'])).toLowerCase();
  }
}
