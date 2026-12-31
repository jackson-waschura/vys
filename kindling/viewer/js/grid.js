// Cube-sphere grid: a port of core/grid.py. Cell c = face*n*n + j*n + i. World z is the spin axis.
// No three.js here, so it also runs in workers and in Node.
//
// Padded face layout: every face stored as (n+2) x (n+2) texels whose border ring repeats the neighbouring
// faces, so plain bilinear filtering is seamless. `padIndex` maps padded texel -> cell.

import * as exact from './exact.js';
export const RADIUS_KM = 300;
/** Every layer must place ground at groundRadius(height_m), or things will float or sink. */
export const RELIEF = 2;
export const M = 1 / (RADIUS_KM * 1000);           // one metre in world units (planet radius = 1)
export const groundRadius = m => 1 + Math.max(m, 0) * RELIEF * M;

// centre, u axis, v axis per face (row-major 6 x 9)
export const FACES = new Float64Array([
  1, 0, 0, 0, 1, 0, 0, 0, 1,
  -1, 0, 0, 0, -1, 0, 0, 0, 1,
  0, 1, 0, -1, 0, 0, 0, 0, 1,
  0, -1, 0, 1, 0, 0, 0, 0, 1,
  0, 0, 1, 0, 1, 0, -1, 0, 0,
  0, 0, -1, 0, 1, 0, 1, 0, 0]);

/** Unit vector for equiangular face coordinates a, b in [-1, 1]. Writes out[o..o+2]. */
export function dirs(face, a, b, out = new Float64Array(3), o = 0) {
  const ta = exact.tan(a * Math.PI / 4), tb = exact.tan(b * Math.PI / 4), F = FACES, k = face * 9;
  const x = F[k] + F[k + 3] * ta + F[k + 6] * tb;
  const y = F[k + 1] + F[k + 4] * ta + F[k + 7] * tb;
  const z = F[k + 2] + F[k + 5] * ta + F[k + 8] * tb;
  const s = 1 / Math.sqrt(x * x + y * y + z * z);
  out[o] = x * s; out[o + 1] = y * s; out[o + 2] = z * s;
  return out;
}

const fc = { f: 0, a: 0, b: 0 };
/** Face and equiangular coordinates of a direction. Returns a shared object: read it at once. */
export function faceCoords(x, y, z) {
  let f = 0, best = -Infinity;
  const F = FACES;
  for (let k = 0; k < 6; k++) {
    const d = x * F[k * 9] + y * F[k * 9 + 1] + z * F[k * 9 + 2];
    if (d > best) { best = d; f = k; }
  }
  const k = f * 9;
  fc.f = f;
  fc.a = exact.atan((x * F[k + 3] + y * F[k + 4] + z * F[k + 5]) / best) * 4 / Math.PI;
  fc.b = exact.atan((x * F[k + 6] + y * F[k + 7] + z * F[k + 8]) / best) * 4 / Math.PI;
  return fc;
}

const clampi = (v, n) => v < 0 ? 0 : v >= n ? n - 1 : v;

/** Cell containing a direction (need not be normalised). */
export function locate(x, y, z, n) {
  const { f, a, b } = faceCoords(x, y, z);
  return f * n * n + clampi(Math.floor((b + 1) * n / 2), n) * n + clampi(Math.floor((a + 1) * n / 2), n);
}

export class Grid {
  constructor(n) {
    this.n = n;
    this.C = 6 * n * n;
    this.cell_km = RADIUS_KM * Math.PI / 2 / n;      // typical width of a cell
    const xyz = this.xyz = new Float64Array(this.C * 3);
    const s = 2 / n;
    for (let f = 0, c = 0; f < 6; f++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++, c++)
      dirs(f, -1 + (i + .5) * s, -1 + (j + .5) * s, xyz, c * 3);
    // neighbours +i -i +j -j, as in core/grid.py
    const nbr = this.nbr = new Int32Array(this.C * 4), v = new Float64Array(3);
    const p = n + 2, pad = this.padIndex = new Int32Array(6 * p * p);
    const at = (f, i, j) => {
      if (i >= 0 && i < n && j >= 0 && j < n) return f * n * n + j * n + i;
      dirs(f, -1 + (i + .5) * s, -1 + (j + .5) * s, v);
      return locate(v[0], v[1], v[2], n);
    };
    for (let f = 0; f < 6; f++) {
      for (let j = 0; j < p; j++) for (let i = 0; i < p; i++) pad[(f * p + j) * p + i] = at(f, i - 1, j - 1);
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const c = (f * n * n + j * n + i) * 4;
        nbr[c] = at(f, i + 1, j); nbr[c + 1] = at(f, i - 1, j); nbr[c + 2] = at(f, i, j + 1); nbr[c + 3] = at(f, i, j - 1);
      }
    }
  }

  /** Unit vector of a cell centre into a THREE.Vector3 (or anything with .set). */
  dir(c, out) { const o = c * 3, x = this.xyz; return out.set(x[o], x[o + 1], x[o + 2]); }

  locate(x, y, z) { return locate(x, y, z, this.n); }

  /** Seamless bilinear sample of a per-cell array at a direction. Same numbers as the padded GPU textures. */
  sample(arr, x, y, z) {
    const n = this.n, p = n + 2, { f, a, b } = faceCoords(x, y, z);
    const u = (a + 1) * n / 2 + .5, w = (b + 1) * n / 2 + .5;     // padded texel space, centres on integers
    const i = Math.min(n, Math.max(0, Math.floor(u))), j = Math.min(n, Math.max(0, Math.floor(w)));
    const s = u - i, t = w - j, o = (f * p + j) * p + i, P = this.padIndex;
    let v00 = arr[P[o]], v10 = arr[P[o + 1]], v01 = arr[P[o + p]], v11 = arr[P[o + p + 1]];
    // three faces meet at a cube corner; the missing fourth texel is the mean of the three real ones
    if ((i === 0 || i === n) && (j === 0 || j === n)) {
      if (i === 0 && j === 0) v00 = (v10 + v01 + v11) / 3;
      else if (i === n && j === 0) v10 = (v00 + v01 + v11) / 3;
      else if (i === 0) v01 = (v00 + v10 + v11) / 3;
      else v11 = (v00 + v10 + v01) / 3;
    }
    return (v00 * (1 - s) + v10 * s) * (1 - t) + (v01 * (1 - s) + v11 * s) * t;
  }

  /** The four corner texels of a padded face of RGBA bytes: the mean of the three around them. */
  corners(dst, base) {
    const p = this.n + 2, L = p - 1;
    for (const [i, j, di, dj] of CORNERS) for (let k = 0; k < 4; k++) {
      const x = i * L, y = j * L, q = (a, b) => dst[base + (b * p + a) * 4 + k];
      dst[base + (y * p + x) * 4 + k] = (q(x + di, y) + q(x, y + dj) + q(x + di, y + dj)) / 3;
    }
  }

  /** Copy per-cell values of one face into padded texels: dst[k*stride + offset]. */
  padFace(src, face, dst, base, stride, offset, map) {
    const n = this.n, p = n + 2, P = this.padIndex, start = face * p * p;
    for (let k = 0, e = p * p, o = base + offset; k < e; k++, o += stride) {
      const v = src[P[start + k]];
      dst[o] = map ? map[v] : v;
    }
    const q = (i, j) => base + (j * p + i) * stride + offset, L = p - 1;
    for (const [i, j, di, dj] of CORNERS) {
      const x = i * L, y = j * L;
      dst[q(x, y)] = (dst[q(x + di, y)] + dst[q(x, y + dj)] + dst[q(x + di, y + dj)]) / 3;
    }
  }
}
const CORNERS = [[0, 0, 1, 1], [1, 0, -1, 1], [0, 1, 1, -1], [1, 1, -1, -1]];

/** GLSL (needs `uniform float uN;` = cells per face edge).
 *  vec3 faceUV(vec3 d): xy = texture coordinate in a padded face, z = face index 0..5.
 *  vec3 faceDir(float f, vec2 ab): the inverse, ab in [-1,1]. */
export const GRID_GLSL = /* glsl */`
vec3 faceUV(vec3 d) {
  vec3 m = abs(d); float f; vec3 q;
  if (m.x >= m.y && m.x >= m.z) { f = d.x > 0. ? 0. : 1.; q = vec3(m.x, d.x > 0. ? d.y : -d.y, d.z); }
  else if (m.y >= m.z)          { f = d.y > 0. ? 2. : 3.; q = vec3(m.y, d.y > 0. ? -d.x : d.x, d.z); }
  else                          { f = d.z > 0. ? 4. : 5.; q = vec3(m.z, d.y, d.z > 0. ? -d.x : d.x); }
  vec2 ab = atan(q.yz / q.x) * 1.2732395447;
  return vec3(((ab + 1.) * .5 * uN + 1.) / (uN + 2.), f);
}
vec3 faceDir(float f, vec2 ab) {
  vec2 t = tan(ab * .7853981634);
  vec3 p = f < .5 ? vec3(1., t.x, t.y) : f < 1.5 ? vec3(-1., -t.x, t.y) : f < 2.5 ? vec3(-t.x, 1., t.y)
         : f < 3.5 ? vec3(t.x, -1., t.y) : f < 4.5 ? vec3(-t.y, t.x, 1.) : vec3(t.y, t.x, -1.);
  return normalize(p);
}`;
