// numpy's default seeding and Philox generator, so that a god's dice fall the same way here as in src/kindling/god.
//   new Philox([seed words...]).random()  ==  np.random.Generator(np.random.Philox(np.random.SeedSequence([...]))).random()
const U32 = 0xffffffff;

function words(n) {
  const out = [];
  let x = BigInt(n);
  do { out.push(Number(x & 0xffffffffn)); x >>= 32n; } while (x > 0n);
  return out;
}

function seedState(entropy, count) {
  const src = entropy.flatMap(words), pool = [];
  let h = 0x43b0d7e5;
  const hash = v => { v = (v ^ h) >>> 0; h = Math.imul(h, 0x931e8875) >>> 0; v = Math.imul(v, h) >>> 0; return (v ^ v >>> 16) >>> 0; };
  const mix = (x, y) => { const r = (Math.imul(0xca01f9dd, x) - Math.imul(0x4973f715, y)) >>> 0; return (r ^ r >>> 16) >>> 0; };
  for (let i = 0; i < 4; i++) pool.push(hash(i < src.length ? src[i] : 0));
  for (let s = 0; s < 4; s++) for (let d = 0; d < 4; d++) if (s !== d) pool[d] = mix(pool[d], hash(pool[s]));
  for (let s = 4; s < src.length; s++) for (let d = 0; d < 4; d++) pool[d] = mix(pool[d], hash(src[s]));
  const out = [];
  let g = 0x8b51f9dd;
  for (let i = 0; i < count; i++) {
    let v = (pool[i % 4] ^ g) >>> 0;
    g = Math.imul(g, 0x58f38ded) >>> 0;
    v = Math.imul(v, g) >>> 0;
    out.push((v ^ v >>> 16) >>> 0);
  }
  return out;
}

const M64 = (1n << 64n) - 1n;

export class Philox {
  constructor(entropy) {
    const s = seedState(entropy, 4).map(BigInt);
    this.key = [s[0] | s[1] << 32n, s[2] | s[3] << 32n];
    this.count = 0n; this.buf = []; this.pos = 4;
  }
  next() {
    if (this.pos === 4) {
      this.count++;
      let [a, b, c, d] = [this.count & M64, 0n, 0n, 0n], [k0, k1] = this.key;
      for (let r = 0; r < 10; r++) {
        const p = 0xD2E7470EE14C6C93n * a, q = 0xCA5A826395121157n * c;
        [a, b, c, d] = [(q >> 64n) ^ b ^ k0, q & M64, (p >> 64n) ^ d ^ k1, p & M64];
        k0 = (k0 + 0x9E3779B97F4A7C15n) & M64; k1 = (k1 + 0xBB67AE8584CAA73Bn) & M64;
      }
      this.buf = [a, b, c, d]; this.pos = 0;
    }
    return this.buf[this.pos++];
  }
  random() { return Number(this.next() >> 11n) / 9007199254740992; }
  many(n) { const out = new Float64Array(n); for (let i = 0; i < n; i++) out[i] = this.random(); return out; }
}

export function crc32(text) {
  let c = U32;
  for (const x of new TextEncoder().encode(text)) { c ^= x; for (let k = 0; k < 8; k++) c = c & 1 ? c >>> 1 ^ 0xedb88320 : c >>> 1; }
  return (c ^ U32) >>> 0;
}
