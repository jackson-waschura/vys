// Small sums on masks and pictures, in plain arrays. A picture is {W, H, a} with a: bytes or floats, row by row from the top.
const zlib = require('zlib'), fs = require('fs'), path = require('path');
const clamp = (x, a, b) => x < a ? a : x > b ? b : x;

/** Value between pixels; -1 outside. Pixel (i, j) covers i..i+1, so its middle is at i + .5. */
function sample(I, x, y, ch = 1, k = 0) {
  x -= .5; y -= .5; const { W, H, a } = I; if (!(x >= -.5 && y >= -.5 && x <= W - .5 && y <= H - .5)) return -1;
  const i = clamp(Math.floor(x), 0, W - 1), j = clamp(Math.floor(y), 0, H - 1), i1 = Math.min(W - 1, i + 1), j1 = Math.min(H - 1, j + 1), s = clamp(x - i, 0, 1), t = clamp(y - j, 0, 1);
  return (a[(j * W + i) * ch + k] * (1 - s) + a[(j * W + i1) * ch + k] * s) * (1 - t) + (a[(j1 * W + i) * ch + k] * (1 - s) + a[(j1 * W + i1) * ch + k] * s) * t;
}
/** Largest (or smallest) value within a disc of radius r. */
function reach(I, r, most = true) {
  const { W, H, a } = I, out = new Float32Array(W * H), R = Math.ceil(r), off = [];
  if (r > 5) {                                                // a wide reach: a square, one direction after the other
    const mid = new Float32Array(W * H), pick = most ? Math.max : Math.min, go = (from, to, n, m, s, t) => { for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) { let v = from[j * t + i * s]; for (let k = Math.max(0, i - R); k <= Math.min(n - 1, i + R); k++) v = pick(v, from[j * t + k * s]); to[j * t + i * s] = v; } };
    go(a, mid, W, H, 1, W); go(mid, out, H, W, W, 1); return { W, H, a: out };
  }
  for (let y = -R; y <= R; y++) for (let x = -R; x <= R; x++) if (x * x + y * y <= r * r + 1e-9) off.push(x, y);
  for (let j = 0, o = 0; j < H; j++) for (let i = 0; i < W; i++, o++) {
    let v = a[o]; for (let k = 0; k < off.length; k += 2) { const x = i + off[k], y = j + off[k + 1]; if (x < 0 || y < 0 || x >= W || y >= H) continue; const q = a[y * W + x]; if (most ? q > v : q < v) v = q; }
    out[o] = v;
  }
  return { W, H, a: out };
}
const dilate = (I, r) => reach(I, r, true), erode = (I, r) => reach(I, r, false);

/** Picture A as seen from picture B, by a warp grid (every `step`th pixel of B -> pixel of A). -1 where A does not show it. */
function rewarp(A, warp, W, H, step, ch = 1) {
  const gw = Math.floor(W / step) + 1, out = new Float32Array(W * H * ch).fill(-1);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const u = (i + .5) / step, v = (j + .5) / step, a = Math.min(gw - 2, Math.floor(u)), b = Math.min(Math.floor(H / step) - 1, Math.floor(v)), s = u - a, t = v - b, o = (b * gw + a) * 2, p = o + gw * 2;
    const x = (warp[o] * (1 - s) + warp[o + 2] * s) * (1 - t) + (warp[p] * (1 - s) + warp[p + 2] * s) * t, y = (warp[o + 1] * (1 - s) + warp[o + 3] * s) * (1 - t) + (warp[p + 1] * (1 - s) + warp[p + 3] * s) * t;
    if (x !== x) continue; for (let k = 0; k < ch; k++) out[(j * W + i) * ch + k] = sample(A, x, y, ch, k);
  }
  return { W, H, a: out };
}
/** Joined-up regions where test(value) holds: [{n, x0, y0, x1, y1, x, y, peak}], largest first. labels[] gives each pixel's region + 1. */
function regions(I, test, eight = true) {
  const { W, H, a } = I, L = new Int32Array(W * H), list = [], stack = new Int32Array(W * H);
  for (let s = 0; s < W * H; s++) {
    if (L[s] || !test(a[s])) continue; const id = list.length + 1; let top = 0, n = 0, x0 = W, y0 = H, x1 = 0, y1 = 0, sx = 0, sy = 0, peak = -1e9; stack[top++] = s; L[s] = id;
    while (top) { const o = stack[--top], x = o % W, y = (o - x) / W; n++; sx += x; sy += y; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (a[o] > peak) peak = a[o];
      for (let d = 0; d < (eight ? 8 : 4); d++) { const X = x + DX[d], Y = y + DY[d]; if (X < 0 || Y < 0 || X >= W || Y >= H) continue; const q = Y * W + X; if (!L[q] && test(a[q])) { L[q] = id; stack[top++] = q; } } }
    list.push({ id, n, x0, y0, x1, y1, x: sx / n, y: sy / n, peak });
  }
  return { labels: L, list: list.sort((p, q) => q.n - p.n) };
}
const DX = [1, -1, 0, 0, 1, 1, -1, -1], DY = [0, 0, 1, -1, 1, -1, 1, -1];
/** Mean over squares of (2r+1) pixels; values below 0 count as missing, and a square with many missing gives -1. */
function blur(I, r, ch = 1, k = 0) {
  const { W, H, a } = I, S = new Float64Array((W + 1) * (H + 1)), N = new Int32Array((W + 1) * (H + 1)), out = new Float32Array(W * H);
  for (let j = 0; j < H; j++) { let s = 0, n = 0; for (let i = 0; i < W; i++) { const v = a[(j * W + i) * ch + k]; if (v >= 0) { s += v; n++; } const o = (j + 1) * (W + 1) + i + 1; S[o] = S[o - W - 1] + s; N[o] = N[o - W - 1] + n; } }
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const x0 = Math.max(0, i - r), x1 = Math.min(W, i + r + 1), y0 = Math.max(0, j - r), y1 = Math.min(H, j + r + 1), q = (A) => A[y1 * (W + 1) + x1] - A[y0 * (W + 1) + x1] - A[y1 * (W + 1) + x0] + A[y0 * (W + 1) + x0], n = q(N); out[j * W + i] = n < (x1 - x0) * (y1 - y0) * .8 ? -1 : q(S) / n; }
  return { W, H, a: out };
}
/** Distance in pixels to the nearest pixel where test() does not hold (two passes, good to a few hundredths of the value). */
function inside(I, test) {
  const { W, H, a } = I, d = new Float32Array(W * H), D = Math.SQRT2; for (let i = 0; i < W * H; i++) d[i] = test(a[i]) ? 1e6 : 0;
  const at = (x, y) => x < 0 || y < 0 || x >= W || y >= H ? 1e6 : d[y * W + x];
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const o = j * W + i; if (d[o]) d[o] = Math.min(d[o], at(i - 1, j) + 1, at(i, j - 1) + 1, at(i - 1, j - 1) + D, at(i + 1, j - 1) + D); }
  for (let j = H - 1; j >= 0; j--) for (let i = W - 1; i >= 0; i--) { const o = j * W + i; if (d[o]) d[o] = Math.min(d[o], at(i + 1, j) + 1, at(i, j + 1) + 1, at(i + 1, j + 1) + D, at(i - 1, j + 1) + D); }
  return { W, H, a: d };
}
/** The middle lines of a shape, one pixel wide (Zhang and Suen). */
function skeleton(I, test) {
  const { W, H, a } = I, b = new Uint8Array(W * H); for (let j = 1; j < H - 1; j++) for (let i = 1; i < W - 1; i++) b[j * W + i] = test(a[j * W + i]) ? 1 : 0;
  const N = [-W, -W + 1, 1, W + 1, W, W - 1, -1, -W - 1]; let on = []; for (let i = 0; i < W * H; i++) if (b[i]) on.push(i);
  for (let more = true; more;) { more = false; for (let pass = 0; pass < 2; pass++) { const gone = [];
    for (const o of on) { if (!b[o]) continue; const p = N.map(d => b[o + d]); let n = 0, t = 0; for (let k = 0; k < 8; k++) { n += p[k]; if (!p[k] && p[(k + 1) & 7]) t++; } if (n < 2 || n > 6 || t !== 1) continue;
      if (pass ? p[0] * p[2] * p[6] || p[0] * p[4] * p[6] : p[0] * p[2] * p[4] || p[2] * p[4] * p[6]) continue; gone.push(o); }
    for (const o of gone) b[o] = 0; if (gone.length) more = true; } on = on.filter(o => b[o]); }
  return { W, H, a: b };
}
const crcT = Int32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n; });
const crc = b => { let c = -1; for (let i = 0; i < b.length; i++) c = crcT[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; };
/** Write {W, H, a} (1 or 3 bytes a pixel) as a PNG file. */
function png(file, { W, H, a }) {
  const ch = a.length / W / H, raw = Buffer.alloc((W * ch + 1) * H); for (let j = 0; j < H; j++) for (let i = 0; i < W * ch; i++) raw[j * (W * ch + 1) + 1 + i] = clamp(a[j * W * ch + i], 0, 255);
  const part = (t, d) => { const b = Buffer.alloc(d.length + 12); b.writeUInt32BE(d.length, 0); b.write(t, 4); d.copy(b, 8); b.writeUInt32BE(crc(b.subarray(4, d.length + 8)), d.length + 8); return b; }, h = Buffer.alloc(13); h.writeUInt32BE(W, 0); h.writeUInt32BE(H, 4); h[8] = 8; h[9] = ch === 3 ? 2 : 0;
  fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), part('IHDR', h), part('IDAT', zlib.deflateSync(raw, { level: 6 })), part('IEND', Buffer.alloc(0))]));
}
/** Pictures side by side, with a gap. Grey ones become colour. mark: {x, y, w, h} draws a red frame in every one. */
function strip(list, mark) {
  const H = Math.max(...list.map(p => p.H)), W = list.reduce((s, p) => s + p.W + 6, -6), a = new Uint8Array(W * H * 3).fill(40); let X = 0;
  for (const p of list) { const ch = p.a.length / p.W / p.H; for (let j = 0; j < p.H; j++) for (let i = 0; i < p.W; i++) for (let k = 0; k < 3; k++) a[(j * W + X + i) * 3 + k] = clamp(p.a[(j * p.W + i) * ch + (ch === 3 ? k : 0)], 0, 255);
    if (mark) { const x0 = Math.round(mark.x - 5), y0 = Math.round(mark.y - 5), x1 = Math.round(mark.x + mark.w + 5), y1 = Math.round(mark.y + mark.h + 5), dot = (x, y) => { if (x >= 0 && y >= 0 && x < p.W && y < p.H) { const o = (y * W + X + x) * 3; a[o] = 255; a[o + 1] = 30; a[o + 2] = 30; } }; for (let x = x0; x <= x1; x++) for (const t of [0, 1]) { dot(x, y0 - t); dot(x, y1 + t); } for (let y = y0; y <= y1; y++) for (const t of [0, 1]) { dot(x0 - t, y); dot(x1 + t, y); } }
    X += p.W + 6; }
  return { W, H, a };
}
module.exports = { sample, dilate, erode, rewarp, regions, blur, inside, skeleton, png, strip, clamp };
