// Noise and chance for the land. P and GX, GY, GZ are its tables, for the shader that asks the same noise (shaders/globe-bake.js, groveTable). Only + - * / and square roots, so every engine gives the same digits.
export const P = new Uint8Array(1024), GX = new Float64Array(256), GY = new Float64Array(256), GZ = new Float64Array(256);
{
  let s = 0x2545f491; const rnd = () => { s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d); s = Math.imul(s ^ s >>> 12, 0x297a2d39); s ^= s >>> 15; const v = (s >>> 0) / 4294967296; s = s + 0x6d2b79f5 | 0; return v; };
  for (let i = 0; i < 256; i++) P[i] = i;
  for (let i = 255; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)), t = P[i]; P[i] = P[j]; P[j] = t; }
  for (let i = 256; i < 1024; i++) P[i] = P[i & 255];
  for (let i = 0; i < 256;) { const x = rnd() * 2 - 1, y = rnd() * 2 - 1, z = rnd() * 2 - 1, l = x * x + y * y + z * z; if (l > 1 || l < .05) continue; const k = 1.6 / Math.sqrt(l); GX[i] = x * k; GY[i] = y * k; GZ[i++] = z * k; }
}

/** A number 0..1 from whole numbers. */
export const hash = (a, b = 0, c = 0) => {
  let h = Math.imul(a | 0, 0x27d4eb2d) ^ Math.imul((b | 0) + 0x165667b1, 0x9e3779b1) ^ Math.imul((c | 0) + 0x3c6ef372, 0x85ebca6b);
  h = Math.imul(h ^ h >>> 15, 0x2c1b3c6d); h = Math.imul(h ^ h >>> 12, 0x297a2d39); h ^= h >>> 15; return (h >>> 0) / 4294967296;
};

/** Smooth noise, about -1..1, one hill per lattice step. */
export function noise(x, y, z) {
  const fx = Math.floor(x), fy = Math.floor(y), fz = Math.floor(z), i = fx & 255, j = fy & 255, k = fz & 255; x -= fx; y -= fy; z -= fz;
  const u = x * x * x * (x * (x * 6 - 15) + 10), v = y * y * y * (y * (y * 6 - 15) + 10), w = z * z * z * (z * (z * 6 - 15) + 10), x1 = x - 1, y1 = y - 1, z1 = z - 1;
  const A = P[i] + j, B = P[i + 1] + j, aa = P[A] + k, ab = P[A + 1] + k, ba = P[B] + k, bb = P[B + 1] + k;
  let g = P[aa]; const n0 = GX[g] * x + GY[g] * y + GZ[g] * z; g = P[ba]; const n1 = GX[g] * x1 + GY[g] * y + GZ[g] * z;
  g = P[ab]; const n2 = GX[g] * x + GY[g] * y1 + GZ[g] * z; g = P[bb]; const n3 = GX[g] * x1 + GY[g] * y1 + GZ[g] * z;
  g = P[aa + 1]; const n4 = GX[g] * x + GY[g] * y + GZ[g] * z1; g = P[ba + 1]; const n5 = GX[g] * x1 + GY[g] * y + GZ[g] * z1;
  g = P[ab + 1]; const n6 = GX[g] * x + GY[g] * y1 + GZ[g] * z1; g = P[bb + 1]; const n7 = GX[g] * x1 + GY[g] * y1 + GZ[g] * z1;
  const a = n0 + (n1 - n0) * u, b = n2 + (n3 - n2) * u, c = n4 + (n5 - n4) * u, d = n6 + (n7 - n6) * u, e = a + (b - a) * v;
  return e + (c + (d - c) * v - e) * w;
}

/** Three smooth noises at once, for pushing places about: out[0..2] += amp * noise. */
export function push3(x, y, z, amp, out) {
  const fx = Math.floor(x), fy = Math.floor(y), fz = Math.floor(z), i = fx & 255, j = fy & 255, k = fz & 255; x -= fx; y -= fy; z -= fz;
  const u = x * x * x * (x * (x * 6 - 15) + 10), v = y * y * y * (y * (y * 6 - 15) + 10), w = z * z * z * (z * (z * 6 - 15) + 10), u0 = 1 - u, v0 = 1 - v, w0 = (1 - w) * amp, w1 = w * amp;
  const A = P[i] + j, B = P[i + 1] + j, aa = P[A] + k, ab = P[A + 1] + k, ba = P[B] + k, bb = P[B + 1] + k; let a = 0, b = 0, c = 0, g, q;
  g = P[aa]; q = u0 * v0 * w0; a += GX[g] * q; b += GY[g] * q; c += GZ[g] * q; g = P[ba]; q = u * v0 * w0; a += GX[g] * q; b += GY[g] * q; c += GZ[g] * q;
  g = P[ab]; q = u0 * v * w0; a += GX[g] * q; b += GY[g] * q; c += GZ[g] * q; g = P[bb]; q = u * v * w0; a += GX[g] * q; b += GY[g] * q; c += GZ[g] * q;
  g = P[aa + 1]; q = u0 * v0 * w1; a += GX[g] * q; b += GY[g] * q; c += GZ[g] * q; g = P[ba + 1]; q = u * v0 * w1; a += GX[g] * q; b += GY[g] * q; c += GZ[g] * q;
  g = P[ab + 1]; q = u0 * v * w1; a += GX[g] * q; b += GY[g] * q; c += GZ[g] * q; g = P[bb + 1]; q = u * v * w1; a += GX[g] * q; b += GY[g] * q; c += GZ[g] * q;
  out[0] += a; out[1] += b; out[2] += c;
}
export const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
export const smooth = (a, b, x) => { x = (x - a) / (b - a); x = x < 0 ? 0 : x > 1 ? 1 : x; return x * x * (3 - 2 * x); };
