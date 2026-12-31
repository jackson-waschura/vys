// The ground cloth. Whatever lies flat on the ground (fields, streets, yards, soft shadows, crowns and roofs seen from afar) is painted
// into three square pictures around the point looked at, each some times wider than the one before, and the globe's own shader lays
// them over its colour. So it lies exactly on whatever ground is drawn, never sinks or floats, and is filtered as a picture is:
// streets become thin lines, roofs a texture, then the town's tint. layers/region.js paints; docs/CONTRACTS.md, "Region", says how to lay it.
//
// A picture is flat: a spot on the planet is projected from the planet's middle on to the plane that touches it at the picture's own middle.
// Height plays no part in that, so hills do not shift the paint. All numbers are relative to the eye or that middle: exact to millimetres.
import * as THREE from 'three';
import { M, RADIUS_KM, groundRadius } from './grid.js';

const SIZE = [[1536, 1024, 1024], [2048, 1024, 1024], [2048, 1536, 1024], [3072, 2048, 1024]], N = 3;
const FAR = 190, NEAR = 80;                          // km from the point looked at where the first paint shows, and where it has its full strength
export const paintOf = ctx => ctx.paint ||= new Paint(ctx);

export class Paint {
  constructor(ctx) {
    this.ctx = ctx; this.scene = null; this.kinds = new Set(); this.kind = null; this.version = 0; this.levels = []; this.ready = false; this.drawn = 0; this.ms = 0;
    const V = () => new THREE.Vector3(), list = f => Array.from({ length: N }, f), blank = this.blank = new THREE.DataTexture(new Uint8Array(4), 1, 1); blank.needsUpdate = true;
    this.uniforms = { uPaint0: { value: blank }, uPaint1: { value: blank }, uPaint2: { value: blank }, uPaintC: { value: list(V) }, uPaintX: { value: list(V) }, uPaintY: { value: list(V) }, uPaintZ: { value: list(V) }, uPaintR: { value: list(() => new THREE.Vector2(1, 1)) }, uPaintOn: { value: 0 }, uPaintOnly: { value: 0 } };
    /** For whoever paints: where the middle is (two floats a number), its axes, half width as a tangent, metres to a texel, which kind alone (-1 all).
     *  uFine: metres to a texel of the finest picture at its coarsest. It changes smoothly with the height, so small detail fades by it and not by uTexel, which jumps. */
    this.brush = { uCHi: { value: V() }, uCLo: { value: V() }, uCX: { value: V() }, uCY: { value: V() }, uCZ: { value: V() }, uCH: { value: 1 }, uTexel: { value: 1 }, uFine: { value: 1 }, uOnly: { value: -1 } };
    this.cam = new THREE.Camera(); this.keep = new THREE.Color();
    for (let i = 0; i < N; i++) this.levels.push({ i, rt: null, half: 0, c: V(), x: V(), y: V(), z: V(), up: 0, version: -1, at: -1e9, seen: false });
    this.off = ctx.bus.on('quality', () => { for (const l of this.levels) l.version = -1; });
  }
  /** Fragment shader: vec4 painted(vec3 rel). See docs/CONTRACTS.md. */
  GLSL = /* glsl */`
uniform sampler2D uPaint0, uPaint1, uPaint2; uniform vec3 uPaintC[3], uPaintX[3], uPaintY[3], uPaintZ[3]; uniform vec2 uPaintR[3]; uniform float uPaintOn, uPaintOnly;
#define LAID(i, tex) { vec3 q = rel - uPaintC[i]; float w = uPaintR[i].x * (uPaintR[i].y + dot(q, uPaintY[i])); vec2 g = vec2(dot(q, uPaintX[i]), dot(q, uPaintZ[i])) / w, e = abs(g); float a = 1. - smoothstep(.90, .985, max(e.x, e.y)); \\
  if (a > 0. && w > 0. && left > .004) { c += left * a * textureGrad(tex, g * .5 + .5, vec2(dot(dx, uPaintX[i]), dot(dx, uPaintZ[i])) / w * .5, vec2(dot(dy, uPaintX[i]), dot(dy, uPaintZ[i])) / w * .5); left *= 1. - a; } }
vec4 painted(vec3 rel) {
  if (uPaintOn <= 0.) return vec4(0.); vec3 dx = dFdx(rel), dy = dFdy(rel); vec4 c = vec4(0.); float left = 1.;
  LAID(0, uPaint0) LAID(1, uPaint1) LAID(2, uPaint2) return c * uPaintOn;
}`;
  /** Is this kind painted, so that the ground must be drawn when the probe asks for it alone? */
  shows(kind) { return this.kinds.has(kind); }
  /** Something painted looks different now. */
  touch() { this.version++; }
  /** The probe wants one kind alone (its number in the painter's shaders), or everything again: null. */
  only(kind) { this.kind = kind; this.uniforms.uPaintOnly.value = kind === null ? 0 : 1; this.brush.uOnly.value = kind ?? -1; if (this.scene) for (const l of this.levels) if (l.seen) this.draw(l); }

  /** Before each picture. `prepare(level, metres to a texel)` is called before a level is painted. At most one level a picture, unless `all`. */
  update(view, all) {
    const { rig, opts } = this.ctx, U = this.uniforms, km = rig.dist * RADIUS_KM, E = rig.eye; U.uPaintOn.value = !this.scene || km > FAR ? 0 : 1 - THREE.MathUtils.smoothstep(km, NEAR, FAR);
    if (U.uPaintOn.value <= 0) return;
    const need = Math.tan(rig.fov * Math.PI / 360) * rig.dist * (1 + 2 * Math.abs(rig.shift.y) / view.h), h0 = 2 ** Math.ceil(Math.log2(1.4 * need / M / 100)) * 100 * M, now = performance.now(), moving = this.version; this.brush.uFine.value = 5.6 * need / M / SIZE[opts.quality][0]; let best = null, rank = 0;
    for (const l of this.levels) {
      const half = Math.min(1, l.i === 0 ? h0 : l.i === 1 ? h0 * 4.5 : Math.max(h0 * 24, 3500 * M)), f = rig.focus, w = f.dot(l.y), gx = f.dot(l.x) / w, gz = f.dot(l.z) / w, away = l.half ? Math.max(Math.abs(gx), Math.abs(gz)) / l.half : 9;
      const lost = l.half !== half || !(w > 0) || away > (l.i ? .3 : 1 - need * 1.12 / half * .9), old = l.version !== moving; l.want = half; if (!lost && !old) continue;
      const r = lost ? 1000 - l.i : (now - l.at) / ((l.i === 0 ? 45 : l.i === 1 ? 160 : 400) * (this.ctx.app?.phone ? 2 : 1)) /* what grows or fades with the seasons may be a tenth of a second late on a phone: a level is up to ninety draws */; if (all) this.lay(l, half); else if (r > 1 && r > rank) { best = l; rank = r; } }
    if (best) this.lay(best, best.want);
    for (const l of this.levels) { if (!l.seen) continue; const i = l.i, r = groundRadius(l.up); U.uPaintC.value[i].set(l.y.x * r - E.x, l.y.y * r - E.y, l.y.z * r - E.z); U.uPaintX.value[i].copy(l.x); U.uPaintY.value[i].copy(l.y); U.uPaintZ.value[i].copy(l.z); U.uPaintR.value[i].set(l.half, r); U['uPaint' + i].value = l.rt.texture; }
    this.ready = this.levels.every(l => l.seen && l.half === l.want && l.version === this.version);
  }
  /** Put a level around the point looked at, by whole texels of the plane it had, and paint it. */
  lay(l, half) {
    const { rig, renderer, opts } = this.ctx, size = Math.min(SIZE[opts.quality][l.i], renderer.capabilities.maxTextureSize);
    if (!l.rt || l.rt.width !== size) { l.rt?.dispose(); l.rt = new THREE.WebGLRenderTarget(size, size, { depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, anisotropy: Math.min(l.i ? 8 : 4, renderer.capabilities.getMaxAnisotropy()) }); l.half = 0; }
    const f = rig.focus, texel = 2 * half / size, w = f.dot(l.y);
    if (l.half === half && w > .9) { const gx = Math.round(f.dot(l.x) / w / texel) * texel, gz = Math.round(f.dot(l.z) / w / texel) * texel; l.y.addScaledVector(l.x, gx).addScaledVector(l.z, gz).normalize(); } else l.y.copy(f).normalize(), l.x.set(0, 0, 0);
    // the axes are carried along while the picture moves; a fresh one takes the same whichever way one came
    if (!(l.x.lengthSq() > .5)) l.x.set(Math.abs(l.y.z) < .9 ? 0 : 1, 0, Math.abs(l.y.z) < .9 ? 1 : 0); l.x.addScaledVector(l.y, -l.x.dot(l.y)).normalize(); l.z.crossVectors(l.x, l.y);
    l.half = half; l.up = Math.max(0, this.ctx.surface.metres(l.y)); this.draw(l);
  }
  draw(l) {
    const { renderer } = this.ctx, B = this.brush, t0 = performance.now(), old = renderer.getRenderTarget(), alpha = renderer.getClearAlpha(); renderer.getClearColor(this.keep);
    B.uCHi.value.set(Math.fround(l.y.x), Math.fround(l.y.y), Math.fround(l.y.z)); B.uCLo.value.set(l.y.x - B.uCHi.value.x, l.y.y - B.uCHi.value.y, l.y.z - B.uCHi.value.z); B.uCX.value.copy(l.x); B.uCY.value.copy(l.y); B.uCZ.value.copy(l.z); B.uCH.value = l.half; B.uTexel.value = 2 * l.half / l.rt.width / M;
    this.prepare?.(l, B.uTexel.value); renderer.setClearColor(0, 0); renderer.setRenderTarget(l.rt); renderer.clear(true, false, false); const auto = renderer.autoClear; renderer.autoClear = false; renderer.render(this.scene, this.cam); renderer.autoClear = auto;
    renderer.setRenderTarget(old); renderer.setClearColor(this.keep, alpha); l.version = this.version; l.at = performance.now(); l.seen = true; this.drawn++; this.ms = Math.max(this.ms * .9, l.at - t0);
  }
  dispose() { this.off(); for (const l of this.levels) l.rt?.dispose(); this.blank.dispose(); if (this.ctx.paint === this) this.ctx.paint = null; }
}
/** For painters' vertex shaders: vec4 onCloth(vec3 o): where the direction (middle + o) lies in the picture. o need not make it a unit vector. */
export const CLOTH_GLSL = /* glsl */`
uniform vec3 uCHi, uCLo, uCX, uCY, uCZ; uniform float uCH, uTexel, uFine, uOnly;
vec4 onCloth(vec3 o) { float w = 1. + dot(o, uCY); return w < .3 ? vec4(2., 2., 2., 1.) : vec4(vec2(dot(o, uCX), dot(o, uCZ)) / (w * uCH), 0., 1.); }`;
