// Run-time support for compiled simulations: elementwise mathematics written without branches so that clang can turn
// loops over it into SIMD, random bits, sorting. Results are a few units in the last place from the libm ones.
#include <stdint.h>
#ifdef __wasm__
#define NAN __builtin_nanf("")
#define INFINITY __builtin_inff()
#define memcpy __builtin_memcpy
#define memset __builtin_memset
#else
#include <math.h>
#include <string.h>
#endif
#define FN static inline __attribute__((always_inline))
#define SLOW __attribute__((noinline))
#define COLD __attribute__((noinline, minsize))
#ifdef __wasm__
#define fmax_(a, b) __builtin_wasm_max_f32(a, b)
#define fmin_(a, b) __builtin_wasm_min_f32(a, b)
#define f2i_(x) __builtin_wasm_trunc_saturate_s_i32_f32(x)
#define f2u_(x) __builtin_wasm_trunc_saturate_u_i32_f32(x)
#else
FN float fmax_(float a, float b) { return a != a || b != b ? NAN : a > b ? a : b; }
FN float fmin_(float a, float b) { return a != a || b != b ? NAN : a < b ? a : b; }
FN int32_t f2i_(float x) { return x != x ? 0 : x >= 2147483648.f ? INT32_MAX : x < -2147483648.f ? INT32_MIN : (int32_t)x; }
FN uint32_t f2u_(float x) { return x != x || x <= 0 ? 0 : x >= 4294967296.f ? UINT32_MAX : (uint32_t)x; }
#endif
FN uint32_t f2b(float x) { uint32_t r; memcpy(&r, &x, 4); return r; }
FN float b2f(uint32_t x) { float r; memcpy(&r, &x, 4); return r; }
FN int32_t imax_(int32_t a, int32_t b) { return a > b ? a : b; }
FN int32_t imin_(int32_t a, int32_t b) { return a < b ? a : b; }
FN int32_t clampi(int32_t x, int32_t lo, int32_t hi) { x = x < lo ? lo : x; return x > hi ? hi : x; }
FN int32_t idiv_(int32_t a, int32_t b) { int32_t d = b == 0 || b == -1 ? 1 : b, q = a / d; return b == 0 ? -1 : b == -1 ? (int32_t)(0u - (uint32_t)a) : q; }
FN int32_t irem_(int32_t a, int32_t b) { int32_t d = b == 0 || b == -1 ? 1 : b, r = a % d; return b == 0 ? a : b == -1 ? 0 : r; }
FN uint32_t udiv_(uint32_t a, uint32_t b) { uint32_t q = a / (b ? b : 1); return b ? q : UINT32_MAX; }
FN uint32_t urem_(uint32_t a, uint32_t b) { uint32_t r = a % (b ? b : 1); return b ? r : a; }
FN uint32_t shl_(uint32_t a, uint32_t b) { return b > 31 ? 0 : a << (b & 31); }
FN uint32_t shr_(uint32_t a, uint32_t b) { return b > 31 ? 0 : a >> (b & 31); }
FN int32_t sar_(int32_t a, uint32_t b) { return a >> (b > 31 ? 31 : b); }
FN float signf_(float x) { return x > 0 ? 1.f : x < 0 ? -1.f : x; }
FN float round_even(float x) { return __builtin_nearbyintf(x); }
FN float round_away(float x) { float t = __builtin_truncf(x), d = __builtin_fabsf(x - t); return d >= .5f ? t + __builtin_copysignf(1.f, x) : t; }
FN float nextafter_(float x, float y) {
  uint32_t b = f2b(x), up = (y > x) == (x > 0);
  float r = x == 0 ? __builtin_copysignf(1e-45f, y) : b2f(up ? b + 1 : b - 1);
  return x != x || y != y ? NAN : x == y ? y : r;
}
FN int32_t total_(float x) { int32_t b = (int32_t)f2b(x); return b ^ (int32_t)((uint32_t)(b >> 31) >> 1); }

// x = m * 2^e with m in [sqrt(1/2), sqrt(2)); the usual Cephes polynomials
FN float log_core(float x, float *e_) {
  float tiny = x < 1.17549435e-38f ? 1.f : 0.f;
  float y = x * (tiny ? 8388608.f : 1.f);
  uint32_t b = f2b(y) - 0x3f3504f3u;
  float e = (float)((int32_t)b >> 23) - 23.f * tiny;
  *e_ = e;
  return b2f((b & 0x007fffffu) + 0x3f3504f3u);
}
FN float log_poly(float f) {       // log(1+f) - f
  float z = f * f;
  float p = 7.0376836292e-2f;
  p = p * f - 1.1514610310e-1f; p = p * f + 1.1676998740e-1f; p = p * f - 1.2420140846e-1f; p = p * f + 1.4249322787e-1f;
  p = p * f - 1.6668057665e-1f; p = p * f + 2.0000714765e-1f; p = p * f - 2.4999993993e-1f; p = p * f + 3.3333331174e-1f;
  return p * f * z - .5f * z;
}
FN float log_fix(float x, float r) {
  r = x == 0 ? -INFINITY : r;
  r = x < 0 ? NAN : r;
  return x == INFINITY || x != x ? x : r;
}
FN float log_(float x) {
  float e, m = log_core(x, &e), f = m - 1.f;
  float r = log_poly(f) + e * -2.12194440e-4f;
  return log_fix(x, r + f + e * 0.693359375f);
}
FN float log1p_(float x) {
  float u = 1.f + x, c = x - (u - 1.f);              // what rounding 1+x lost
  float e, m = log_core(u, &e), f = m - 1.f;
  float r = log_poly(f) + e * -2.12194440e-4f + c / u;
  r = r + f + e * 0.693359375f;
  r = __builtin_fabsf(x) < 1e-4f ? x - .5f * x * x : r;
  return x == -1.f ? -INFINITY : x < -1.f ? NAN : x == INFINITY || x != x ? x : r;
}
FN float log2_(float x) {
  float e, m = log_core(x, &e), f = m - 1.f, p = log_poly(f);
  // f/ln2 in two parts, so that powers of two come out exact
  return log_fix(x, p * 1.44269504088896340735992f + f * 0.44269504088896340735992f + f + e);
}
FN float pow2i(float n) { return b2f((uint32_t)((int32_t)n + 127) << 23); }
FN float exp_poly(float r) {
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f; p = p * r + 8.3334519073e-3f; p = p * r + 4.1665795894e-2f; p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  return p * r * r;                                   // e^r - 1 - r
}
FN float exp_(float x) {
  float c = x < -104.f ? -104.f : x; c = c > 89.f ? 89.f : c;
  float n = __builtin_nearbyintf(c * 1.44269504088896341f);
  float r = c - n * 0.693359375f; r = r - n * -2.12194440e-4f;
  float h = __builtin_floorf(n * .5f);
  float y = (exp_poly(r) + r + 1.f) * pow2i(h) * pow2i(n - h);
  return x != x ? x : y;
}
FN float expm1_(float x) {
  float c = x < -104.f ? -104.f : x; c = c > 89.f ? 89.f : c;
  float n = __builtin_nearbyintf(c * 1.44269504088896341f);
  float r = c - n * 0.693359375f; r = r - n * -2.12194440e-4f;
  float h = __builtin_floorf(n * .5f), a = pow2i(h), b = pow2i(n - h);
  float q = exp_poly(r) + r;
  float y = n == 0 ? q : (q * a) * b + (a * b - 1.f);
  return x != x ? x : y;
}
FN float exp2_(float x) {
  float c = x < -151.f ? -151.f : x; c = c > 129.f ? 129.f : c;
  float n = __builtin_nearbyintf(c), r = (c - n) * 0.69314718055994530942f, h = __builtin_floorf(n * .5f);
  float y = (exp_poly(r) + r + 1.f) * pow2i(h) * pow2i(n - h);
  return x != x ? x : y;
}
FN float sincos_(float x, int32_t shift) {
  double n = __builtin_nearbyint((double)x * 0.63661977236758134308);
  float r = (float)((double)x - n * 1.57079632679489661923), z = r * r;
  float s = ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f) * z * r + r;
  float c = ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f) * z * z - .5f * z + 1.f;
  int32_t q = f2i_((float)(n - 4. * __builtin_floor(n * .25))) + shift;
  float y = q & 1 ? c : s;
  y = q & 2 ? -y : y;
  return __builtin_fabsf(x) < INFINITY ? y : NAN;
}
FN float sin_(float x) { return sincos_(x, 0); }
FN float cos_(float x) { return sincos_(x, 1); }
FN float tan_(float x) { return sin_(x) / cos_(x); }
FN float tanh_(float x) {
  float c = x < -7.90531110763549805f ? -7.90531110763549805f : x; c = c > 7.90531110763549805f ? 7.90531110763549805f : c;
  float z = c * c;
  float p = -2.76076847742355e-16f;
  p = p * z + 2.00018790482477e-13f; p = p * z - 8.60467152213735e-11f; p = p * z + 5.12229709037114e-08f;
  p = p * z + 1.48572235717979e-05f; p = p * z + 6.37261928875436e-04f; p = p * z + 4.89352455891786e-03f;
  float q = 1.19825839466702e-06f;
  q = q * z + 1.18534705686654e-04f; q = q * z + 2.26843463243900e-03f; q = q * z + 4.89352518554385e-03f;
  float y = c * p / q;
  y = __builtin_fabsf(x) < .0004f ? x : y;
  y = x > 9.f ? 1.f : y; y = x < -9.f ? -1.f : y;
  return x != x ? x : y;
}
FN float logistic_(float x) { return 1.f / (1.f + exp_(-x)); }
FN float atan_pos(float a) {                          // a >= 0
  float inv = a > 1.f ? 1.f : 0.f;
  float t = inv ? -1.f / a : a;
  float mid = inv ? (t < -.4142135623730950f ? -1.f : 0.f) : (t > .4142135623730950f ? 1.f : 0.f);
  float u = mid != 0 ? (t - mid) / (t * mid + 1.f) : t;
  float z = u * u;
  float y = (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z - 3.33329491539e-1f) * z * u + u;
  // angle offsets carried with their rounding error
  float hi = inv * 1.57079637050628662109f + mid * .785398185253143310547f;
  float lo = inv * -4.37113900018624283e-8f + mid * -2.18556950009312142e-8f;
  return (y + lo) + hi;
}
FN float atan_(float x) { float y = atan_pos(__builtin_fabsf(x)); return x != x ? x : __builtin_copysignf(y, x); }
FN float atan2_(float y, float x) {
  float ax = __builtin_fabsf(x), ay = __builtin_fabsf(y);
  float big = ax > ay ? ax : ay, small = ax > ay ? ay : ax;
  float t = big == 0 ? 0.f : small == big ? 1.f : small / big;
  float r = atan_pos(t);
  r = ay > ax ? 1.57079637050628662109f - (r + 4.37113900018624283e-8f) : r;
  r = __builtin_copysignf(1.f, x) < 0 ? 3.14159274101257324219f - (r + 8.74227800037248566e-8f) : r;
  r = __builtin_copysignf(r, y);
  return x != x || y != y ? NAN : r;
}
FN float asin_core(float a, float z) {
  return ((((4.2163199048e-2f * z + 2.4181311049e-2f) * z + 4.5470025998e-2f) * z + 7.4953002686e-2f) * z + 1.6666752422e-1f) * z * a + a;
}
FN float asin_(float x) {
  float a = __builtin_fabsf(x);
  float z = a > .5f ? .5f * (1.f - a) : a * a, s = a > .5f ? __builtin_sqrtf(z) : a;
  float y = asin_core(s, z);
  y = a > .5f ? 1.57079637050628662109f - (2.f * y + 4.37113900018624283e-8f) : y;
  return a > 1.f ? NAN : __builtin_copysignf(y, x);
}
FN float acos_(float x) {
  float a = __builtin_fabsf(x);
  float z = a > .5f ? .5f * (1.f - a) : a * a, s = a > .5f ? __builtin_sqrtf(z) : a;
  float y = asin_core(s, z);
  float far = x > 0 ? 2.f * y : 3.14159274101257324219f - (2.f * y + 8.74227800037248566e-8f);
  float near = 1.57079637050628662109f - (__builtin_copysignf(y, x) + 4.37113900018624283e-8f);
  return a > 1.f ? NAN : x != x ? x : a > .5f ? far : near;
}
FN float sinh_(float x) { float e = expm1_(__builtin_fabsf(x)); float y = .5f * (e + e / (e + 1.f)); return e == INFINITY ? __builtin_copysignf(INFINITY, x) : __builtin_copysignf(y, x); }
FN float cosh_(float x) { float e = exp_(__builtin_fabsf(x)); return .5f * e + .5f / e; }
FN float asinh_(float x) { float a = __builtin_fabsf(x); return __builtin_copysignf(a > 1e18f ? log_(a) + .693147180559945309f : log1p_(a + a * a / (1.f + __builtin_sqrtf(a * a + 1.f))), x); }
FN float acosh_(float x) { float t = x - 1.f; return x < 1.f ? NAN : x > 1e18f ? log_(x) + .693147180559945309f : log1p_(t + __builtin_sqrtf(2.f * t + t * t)); }
FN float atanh_(float x) { return .5f * log1p_(2.f * x / (1.f - x)); }
FN double dlog2_pos(float a) {                        // a > 0 finite; about 1e-12 absolute
  float tiny = a < 1.17549435e-38f ? 1.f : 0.f;
  float y = a * (tiny ? 8388608.f : 1.f);
  uint32_t b = f2b(y) - 0x3f3504f3u;
  double e = (double)((float)((int32_t)b >> 23) - 23.f * tiny);
  double m = b2f((b & 0x007fffffu) + 0x3f3504f3u), s = (m - 1.) / (m + 1.), z = s * s;
  double p = 1. / 15.;
  p = p * z + 1. / 13.; p = p * z + 1. / 11.; p = p * z + 1. / 9.; p = p * z + 1. / 7.; p = p * z + 1. / 5.; p = p * z + 1. / 3.; p = p * z + 1.;
  return e + s * p * 2.8853900817779268;
}
// the odd cases of a power: v is |x|^y for ordinary numbers
FN float pow_fix(float x, float y, float a, float v) {
  float yi = __builtin_truncf(y), half = y * .5f;
  _Bool isint = yi == y, odd = isint & (__builtin_truncf(half) != half) & (__builtin_fabsf(y) < 16777216.f);
  v = a == 0 ? (y > 0 ? 0.f : INFINITY) : v;
  v = a == INFINITY ? (y > 0 ? INFINITY : 0.f) : v;
  _Bool yinf = __builtin_fabsf(y) == INFINITY;
  v = yinf ? (a == 1.f ? 1.f : (a > 1.f) == (y > 0) ? INFINITY : 0.f) : v;
  _Bool neg = f2b(x) >> 31;
  v = (neg & odd) ? -v : v;
  v = ((x < 0) & !isint & !yinf & (a != INFINITY)) ? NAN : v;
  v = x != x || y != y ? NAN : v;
  return y == 0 || x == 1.f ? 1.f : v;
}
FN float pow_(float x, float y) {
  float a = __builtin_fabsf(x);
  double t = dlog2_pos(a) * (double)y;
  t = t < -160. ? -160. : t; t = t > 160. ? 160. : t;
  double n = __builtin_nearbyint(t), r = (t - n) * 0.69314718055994530942;
  double p = 1.6059043836821613e-10;
  p = 2.505210838544172e-8 + r * (2.08767569878681e-9 + r * p);
  p = 2.755731922398589e-7 + r * p; p = 2.7557319223985893e-6 + r * p; p = 2.48015873015873e-5 + r * p; p = 1.984126984126984e-4 + r * p;
  p = 1.3888888888888889e-3 + r * p; p = 8.333333333333333e-3 + r * p; p = 4.1666666666666664e-2 + r * p; p = .16666666666666666 + r * p;
  p = .5 + r * p; p = 1. + r * p; p = 1. + r * p;
  float nf = (float)n, h = __builtin_floorf(nf * .5f);
  float v = (float)(p * (double)pow2i(h) * (double)pow2i(nf - h));
  return pow_fix(x, y, a, v);
}
// the same for a fixed exponent of 4 at most, in single precision: y * log2(a) as a whole number and an exact remainder
FN float pow_small(float x, float y) {
  float a = __builtin_fabsf(x), e, m = log_core(a, &e), f = m - 1.f, yh = b2f(f2b(y) & 0xfffff000u), yl = y - yh;
  float lo = log_poly(f) * 1.44269504088896340735992f + f * 0.44269504088896340735992f;
  float n = __builtin_nearbyintf(y * (e + (f + lo)));
  float r = ((yh * e - n) + y * f) + (yl * e + y * lo);
  n = n < -160.f ? -160.f : n; n = n > 160.f ? 160.f : n;
  r = r * 0.69314718055994530942f;
  float h = __builtin_floorf(n * .5f);
  return pow_fix(x, y, a, (exp_poly(r) + r + 1.f) * pow2i(h) * pow2i(n - h));
}
FN float cbrt_(float x) {
  float a = __builtin_fabsf(x), y = pow_(a, 1.f / 3.f);
  y = a > 0 && a < INFINITY ? y - (y - a / (y * y)) * (1.f / 3.f) : a;
  return __builtin_copysignf(y, x);
}
// exact for quotients up to 2^47, which is where a remainder stops meaning anything in single precision
FN float fmod_(float x, float y) {
  double a = __builtin_fabsf(x), b = __builtin_fabsf(y);
  double q = (double)__builtin_truncf((float)(a / b));
  a = a - q * b;
  q = (double)__builtin_truncf((float)(a / b));
  a = a - q * b;
  a = a < 0 ? a + b : a; a = a >= b ? a - b : a;
  float r = __builtin_copysignf((float)a, x);
  r = b == INFINITY ? x : r;
  return b == 0 || __builtin_fabsf(x) == INFINITY || x != x || y != y ? NAN : r;
}
FN float fmod1_(float x) { return __builtin_copysignf(x - __builtin_truncf(x), x); }
FN float erf_(float x) {
  float a = __builtin_fabsf(x), z = x * x;
  float s = ((((((7.853861353153693e-5f * z - 8.010193625184903e-4f) * z + 5.188327685732524e-3f) * z - 2.685381193529856e-2f) * z
            + 1.128358514861418e-1f) * z - 3.761262582423300e-1f) * z + 1.128379165726710f) * x;
  // the second form is only reached above 1, where 1 - erfc hides its error
  double k = (double)a, d = 1. / (1. + .5 * k);
  double p = -1.26551223 + d * (1.00002368 + d * (.37409196 + d * (.09678418 + d * (-.18628806 + d * (.27886807 + d * (-1.13520398
           + d * (1.48851587 + d * (-.82215223 + d * .17087277))))))));
  float c = (float)d * exp_((float)(-k * k + p));
  return x != x ? x : a < 1.f ? s : __builtin_copysignf(a > 4.f ? 1.f : 1.f - c, x);
}

typedef struct { uint32_t a, b; } pair_t;
FN uint32_t rotl_(uint32_t x, int r) { return x << r | x >> (32 - r); }
FN pair_t threefry(uint32_t k0, uint32_t k1, uint32_t x0, uint32_t x1) {
  uint32_t k2 = k0 ^ k1 ^ 0x1BD11BDAu;
#define RR(r) x0 += x1; x1 = rotl_(x1, r) ^ x0;
#define R4A RR(13) RR(15) RR(26) RR(6)
#define R4B RR(17) RR(29) RR(16) RR(24)
  x0 += k0; x1 += k1;
  R4A x0 += k1; x1 += k2 + 1; R4B x0 += k2; x1 += k0 + 2; R4A x0 += k0; x1 += k1 + 3; R4B x0 += k1; x1 += k2 + 4;
  R4A x0 += k2; x1 += k0 + 5;
  return (pair_t){x0, x1};
}

FN uint32_t key_f(float x) { uint32_t b = x == 0 ? 0 : x != x ? 0x7fc00000u : f2b(x); return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u); }
FN uint32_t key_i(int32_t x) { return (uint32_t)x ^ 0x80000000u; }

// perm[0..k) := the rows with the k smallest keys in order, the earlier row first among equals; val is k long
static SLOW void least_perm(const uint32_t *restrict key, int n, int k, uint32_t *restrict perm, uint32_t *restrict val) {
  int m = 0;
  for (int i = 0; i < n; i++) {
    uint32_t x = key[i];
    if (m == k && x >= val[k - 1]) continue;
    int j = m < k ? m++ : k - 1;
    for (; j > 0 && val[j - 1] > x; j--) { val[j] = val[j - 1]; perm[j] = perm[j - 1]; }
    val[j] = x; perm[j] = i;
  }
}
// perm := stable order of rows by keys[0], then keys[1] ... (each n long, one after another); tmp is n long
static SLOW void sort_perm(const uint32_t *restrict keys, int nk, int n, uint32_t *restrict perm, uint32_t *restrict tmp) {
  for (int i = 0; i < n; i++) perm[i] = i;
  if (n <= 24) {
    for (int i = 1; i < n; i++) {
      uint32_t p = i;
      int j = i;
      for (; j > 0; j--) {
        uint32_t q = perm[j - 1];
        int c = 0;
        for (int k = 0; k < nk && !c; k++) { uint32_t a = keys[k * n + q], b = keys[k * n + p]; c = a > b ? 1 : a < b ? -1 : 0; }
        if (c <= 0) break;
        perm[j] = q;
      }
      perm[j] = p;
    }
    return;
  }
  uint32_t *a = perm, *b = tmp;
  static uint32_t h[4][256];
  for (int k = nk - 1; k >= 0; k--) {
    const uint32_t *key = keys + k * n;
    memset(h, 0, sizeof h);
    int sorted = k == nk - 1;
    for (int i = 0; i < n; i++) {
      uint32_t x = key[i];
      h[0][x & 255]++; h[1][x >> 8 & 255]++; h[2][x >> 16 & 255]++; h[3][x >> 24]++;
      if (i && key[i - 1] > x) sorted = 0;
    }
    if (sorted) continue;
    for (int s = 0; s < 4; s++) {
      uint32_t *c = h[s], sum = 0;
      if (c[key[0] >> 8 * s & 255] == (uint32_t)n) continue;
      for (int i = 0; i < 256; i++) { uint32_t t = c[i]; c[i] = sum; sum += t; }
      for (int i = 0; i < n; i++) { uint32_t p = a[i]; b[c[key[p] >> 8 * s & 255]++] = p; }
      uint32_t *t = a; a = b; b = t;
    }
  }
  if (a != perm) memcpy(perm, a, 4 * n);
}

/* Numbers below the smallest normal float become 0, as XLA does everywhere on the CPU. WebAssembly keeps them, and sums with them
   are up to a hundred times slower on some processors, so fading averages in the state would make old planets slow. */
static __attribute__((noinline, unused)) void tidy(uint32_t *restrict p, int n) {
  for (int i = 0; i < n; i++) p[i] &= (p[i] & 0x7f800000u) ? 0xffffffffu : 0x80000000u;
}
