// Sines and logarithms that are the same to the last digit in every engine. Those of Math are not: each browser has its own library, and where water has to choose between two ways the last digit
// decides it. Then a book of roads written on one machine did not fit the land another made of the same record (7 of 80 heights were others, by up to 67 m), and was refused.
// Whatever shapes the land, its rivers, roads, woods and towns takes these. + - * / and Math.sqrt are exact by the standard, and so are x ** 2 and 2 ** n in the engines tried (tests/viewer_exact.mjs); other powers are not.
const T1 = 1.57079632673412561417, T2 = 6.07710050630396597660e-11, T3 = 2.02226624879595063154e-21, Q = .63661977236758134308, LN2 = .69314718055994530942;          // a quarter turn in three parts
const kSin = x => { const z = x * x; return x + x * z * (-1.66666666666666324348e-01 + z * (8.33333333332248946124e-03 + z * (-1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10))))); };
const kCos = x => { const z = x * x; return 1 - z * .5 + z * z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (2.08757232129817482790e-09 - z * 1.13596475577881948265e-11))))); };
export const sin = x => { const n = Math.round(x * Q), r = x - n * T1 - n * T2 - n * T3, k = n & 3; return k === 0 ? kSin(r) : k === 1 ? kCos(r) : k === 2 ? -kSin(r) : -kCos(r); };
export const cos = x => { const n = Math.round(x * Q), r = x - n * T1 - n * T2 - n * T3, k = n & 3; return k === 0 ? kCos(r) : k === 1 ? -kSin(r) : k === 2 ? -kCos(r) : kSin(r); };
export const tan = x => { const n = Math.round(x * Q), r = x - n * T1 - n * T2 - n * T3; return n & 1 ? -kCos(r) / kSin(r) : kSin(r) / kCos(r); };
const kAtan = x => { const z = x * x, w = z * z; return x - x * (z * (3.33333333333329318027e-01 + w * (1.42857142725034663711e-01 + w * (9.09088713343650656196e-02 + w * (6.66107313738753120669e-02 + w * (4.97687799461593236017e-02 + w * 1.62858201153657823623e-02))))) + w * (-1.99999999998764832476e-01 + w * (-1.11111104054623557880e-01 + w * (-7.69187620504482999495e-02 + w * (-5.83357013379057348645e-02 + w * -3.65315727442169155270e-02))))); };
export const atan = x => { const a = Math.abs(x), r = a < .4375 ? kAtan(a) : a < .6875 ? .46364760900080611621 + kAtan((2 * a - 1) / (2 + a)) : a < 1.1875 ? .78539816339744830962 + kAtan((a - 1) / (a + 1)) : a < 2.4375 ? .98279372324732906799 + kAtan((a - 1.5) / (1 + 1.5 * a)) : 1.57079632679489661923 + kAtan(-1 / a); return x < 0 ? -r : r; };
export const atan2 = (y, x) => x > 0 ? atan(y / x) : x < 0 ? y < 0 ? atan(y / x) - Math.PI : atan(y / x) + Math.PI : y > 0 ? Math.PI / 2 : y < 0 ? -Math.PI / 2 : 0;
export const asin = x => Math.abs(x) >= 1 ? x > 0 ? Math.PI / 2 : -Math.PI / 2 : atan(x / Math.sqrt((1 - x) * (1 + x)));
const F = new Float64Array(1), U = new Uint32Array(F.buffer);          // the low half first, as everywhere now
export const log = x => {
  if (!(x > 0)) return x === 0 ? -Infinity : NaN; if (x === Infinity) return x; let e = 0; if (x < 1e-300) { x *= 2 ** 60; e = -60; } F[0] = x; e += (U[1] >>> 20) - 1023; U[1] = U[1] & 0xfffff | 0x3ff00000; let m = F[0]; if (m > Math.SQRT2) { m /= 2; e++; }
  const f = m - 1, s = f / (2 + f), z = s * s, w = z * z, R = w * (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01)) + z * (6.666666666666735130e-01 + w * (2.857142874366239149e-01 + w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01))), h = f * f / 2; return e * LN2 + (f - (h - s * (h + R)));
};
export const log2 = x => { const n = Math.round(log(x) / LN2); return x === 2 ** n ? n : log(x) / LN2; };
export const exp = x => { if (x > 709) return Infinity; if (x < -745) return 0; const n = Math.round(x / LN2), r = (x - n * 6.93147180369123816490e-01 - n * 1.90821492927058770002e-10) / 8; let t = 1; for (let k = 12; k > 0; k--) t = 1 + t * r / k; t *= t; t *= t; t *= t; return t * 2 ** n; };
/** x to the power p, x not below 0. */
export const pow = (x, p) => x === 0 ? p === 0 ? 1 : 0 : exp(p * log(x));
