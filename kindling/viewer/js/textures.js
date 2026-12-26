// The recording's fields as GPU textures, shared by every layer: one upload serves all.
//
// Each frame is one RGBA8 texture array of padded faces (see grid.js) with 4 groups x 6 faces = 24 layers.
// Group g, face f is layer g*6 + f. Bytes are the recording's bytes, so 0..1 here is b/255:
//   group 0: temp snow ice moist   1: forest farm dirt ash   2: road people power flowgoods
//   group 3: folkx folky - -   the majority hue as (cos, sin) weighted by `people`, so that filtering between
//            two peoples and across the 0/1 wrap is right. hue = atan(y - .5, x - .5) / 2pi.
// Terrain is a second array, 6 layers: r = height in metres, g = river 0..1, b = plate id.
//
// Uploads are sliced: at most `budget` bytes per rendered frame. While a new frame is on its way the last
// complete pair stays on screen, so nothing ever waits.
import * as THREE from 'three';
import { GRID_GLSL } from './grid.js';

const GROUPS = [['temp', 'snow', 'ice', 'moist'], ['forest', 'farm', 'dirt', 'ash'], ['road', 'people', 'power', 'flowgoods'], ['folkx', 'folky']];
const LAYERS = 24;

/** Paste into a fragment or vertex shader and pass `uniforms: {...ctx.tex.uniforms, yours}`.
 *  vec4 field(int group, vec3 dir)   value at the playhead, blended between the two frames
 *  vec4 landAt(vec3 dir)             height m, river, plate
 *  float folkHue(vec4 group3), float lin(float byte01, vec2 lohi), float expo(float byte01, vec2 lohi) */
export const FIELD_GLSL = /* glsl */`
precision highp sampler2DArray;
uniform sampler2DArray uFieldA, uFieldB, uLand;
uniform float uMix, uN;
${GRID_GLSL}
vec4 fieldUV(int g, vec3 uvf) {
  vec3 p = vec3(uvf.xy, uvf.z + float(g * 6));
  return mix(textureLod(uFieldA, p, 0.), textureLod(uFieldB, p, 0.), uMix);
}
vec4 field(int g, vec3 d) { return fieldUV(g, faceUV(d)); }
vec4 landUV(vec3 uvf) { return textureLod(uLand, uvf, 0.); }
vec4 landAt(vec3 d) { return textureLod(uLand, faceUV(d), 0.); }
float folkHue(vec4 q) { return fract(atan(q.y - .50196, q.x - .50196) / 6.2831853); }
float lin(float b, vec2 r) { return mix(r.x, r.y, b); }
float expo(float b, vec2 r) { return b < .002 ? 0. : r.x * pow(r.y / r.x, b); }`;

export class FieldTextures {
  constructor(renderer, grid, data) {
    this.grid = grid; this.data = data;
    this.p = grid.n + 2;
    this.layerBytes = this.p * this.p * 4;
    this.sets = [0, 1, 2].map(() => this.makeSet());
    const gl = renderer.getContext();
    this.floatLinear = !!gl.getExtension('OES_texture_float_linear');
    const land = new Float32Array(6 * this.p * this.p * 4);
    this.landTex = new THREE.DataArrayTexture(this.floatLinear ? land : new Uint16Array(land.length), this.p, this.p, 6);
    this.landTex.type = this.floatLinear ? THREE.FloatType : THREE.HalfFloatType;
    this.setup(this.landTex);
    this.landKey = null; this.landVersion = 0;
    this.show = [this.sets[0], this.sets[0]];
    this.mix = 0; this.shown = -1; this.ready = false;
    this.uniforms = {
      uFieldA: { value: this.sets[0].tex }, uFieldB: { value: this.sets[0].tex }, uMix: { value: 0 },
      uLand: { value: this.landTex }, uN: { value: grid.n }
    };
    this.cos = new Float32Array(256); this.sin = new Float32Array(256);
    for (let b = 0; b < 256; b++) { this.cos[b] = Math.cos(b / 255 * 2 * Math.PI); this.sin[b] = Math.sin(b / 255 * 2 * Math.PI); }
  }
  setup(t) {
    t.format = THREE.RGBAFormat; t.minFilter = t.magFilter = THREE.LinearFilter;
    t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; t.generateMipmaps = false; t.unpackAlignment = 4;
    t.colorSpace = THREE.NoColorSpace; t.needsUpdate = true;
  }
  makeSet() {
    const tex = new THREE.DataArrayTexture(new Uint8Array(LAYERS * this.layerBytes), this.p, this.p, LAYERS);
    this.setup(tex);
    return { tex, frame: null, next: null, layer: LAYERS, used: 0 };
  }

  /** Move `set` towards holding `frame`; returns bytes queued for upload. */
  fill(set, frame, budget) {
    if (set.next !== frame) { set.next = frame; set.frame = null; set.layer = 0; }
    let sent = 0;
    const px = this.p * this.p, out = set.tex.image.data, C = this.data.C;
    const P = this.grid.padIndex, words = set.words ||= new Uint32Array(out.buffer, out.byteOffset, out.length / 4), none = this.none ||= new Uint8Array(C);
    while (set.layer < LAYERS && sent < budget) {
      const L = set.layer++, g = (L / 6) | 0, f = L % 6, base = L * this.layerBytes, G = GROUPS[g];
      if (g < 3) {
        // four fields in one go, a word per texel; then the corners, where three faces meet
        const a = frame.field(G[0]) || none, b = frame.field(G[1]) || none, c = frame.field(G[2]) || none, d = frame.field(G[3]) || none;
        for (let i = f * px, e = i + px, o = base / 4; i < e; i++, o++) { const q = P[i]; words[o] = a[q] | b[q] << 8 | c[q] << 16 | d[q] << 24; }
        this.grid.corners(out, base);
      } else {
        const hue = frame.field('folk'), who = frame.field('people');
        if (hue && who) for (let k = 0, i = f * px, o = base; k < px; k++, i++, o += 4) {
          const c = P[i], w = who[c] / 255 * 127;
          out[o] = 128 + this.cos[hue[c]] * w; out[o + 1] = 128 + this.sin[hue[c]] * w; out[o + 2] = hue[c]; out[o + 3] = who[c];
        }
      }
      set.tex.addLayerUpdate(L);
      sent += this.layerBytes;
    }
    if (sent) set.tex.needsUpdate = true;
    if (set.layer >= LAYERS) set.frame = frame;
    return sent;
  }

  /** Returns the bytes queued for upload this frame. */
  update(view, budget) {
    this.tick = (this.tick || 0) + 1;
    const start = budget;
    const land = view.land;
    if (land && land.key !== this.landKey) this.setLand(land);
    if (!view.a) return 0;
    const has = f => { for (const s of this.sets) if (s.next === f) return s; return null; };
    // b first when playing forward: a is normally what b was a moment ago
    for (const f of [view.a, view.b]) {
      if (!f || budget <= 0) continue;
      let s = has(f);
      if (!s) {
        for (const x of this.sets) {
          if (x.next === view.a || x.next === view.b) continue;
          const onScreen = this.ready && (x === this.show[0] || x === this.show[1]);
          if (onScreen && this.sets.some(y => y !== x && y !== this.show[0] && y !== this.show[1] && y.next !== view.a && y.next !== view.b)) continue;
          if (!s || x.used < s.used) s = x;
        }
        if (!s) continue;
        if (this.ready && (s === this.show[0] || s === this.show[1])) {
          // about to overwrite something on screen: show only the other half meanwhile
          const keep = s === this.show[0] ? this.show[1] : this.show[0];
          if (keep === s) continue;
          this.show[0] = this.show[1] = keep;
        }
      }
      s.used = this.tick;
      if (s.frame !== f) budget -= this.fill(s, f, budget);
    }
    const a = has(view.a), b = has(view.b);
    const aOk = a && a.frame === view.a, bOk = b && b.frame === view.b;
    if (aOk && bOk) { this.show[0] = a; this.show[1] = b; this.mix = view.mix; this.ready = true; }
    else if (aOk) { this.show[0] = this.show[1] = a; this.mix = 0; this.ready = true; }
    this.settled = aOk && bOk;
    if (view.next && this.settled && budget > 0) {                    // what comes after b, a little at a time, so that it is there when it is needed
      const s = has(view.next) || this.sets.find(x => x !== a && x !== b);
      if (s && s.frame !== view.next) { s.used = this.tick; budget -= this.fill(s, view.next, Math.min(budget, 30000)); }
    }
    const u = this.uniforms;
    u.uFieldA.value = this.show[0].tex; u.uFieldB.value = this.show[1].tex; u.uMix.value = this.mix;
    return start - budget;
  }

  setLand(land) {
    this.landKey = land.key;
    const d = this.landTex.image.data, p = this.p, tmp = this.floatLinear ? d : new Float32Array(d.length);
    for (let f = 0; f < 6; f++) {
      this.grid.padFace(land.height, f, tmp, f * p * p * 4, 4, 0);
      this.grid.padFace(land.river, f, tmp, f * p * p * 4, 4, 1);
      this.grid.padFace(land.plate, f, tmp, f * p * p * 4, 4, 2);
    }
    for (let i = 1; i < tmp.length; i += 4) tmp[i] /= 255;
    if (!this.floatLinear) for (let i = 0; i < d.length; i++) d[i] = THREE.DataUtils.toHalfFloat(tmp[i]);
    this.landTex.needsUpdate = true;
    this.landVersion++;
  }
  dispose() { for (const s of this.sets) s.tex.dispose(); this.landTex.dispose(); }
}
