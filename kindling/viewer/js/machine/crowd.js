// A drawn crowd: rows of figures sharing one mesh. Whoever owns it fills in poses; see folk.js for what a pose is.
import * as THREE from 'three';
import { Bones } from './shade.js';
import { bend, FOLK_BODIES, POSE, complexion } from './folk.js';
import { dye } from './looks.js';

const FAR = [16, 36, 70, 70];            // metres, by quality: beyond it everybody has the simpler figure. At 70 a person is under 30 pixels tall on a phone
export class Crowd {
  /** figures: [near, far] from build.js */
  constructor(yard, parent, most, [mesh, small]) {
    this.most = most; this.bones = new Bones(FOLK_BODIES, most);
    this.mat = yard.material(this.bones, { PEOPLE: 1 }); this.depth = yard.depthMaterial(this.bones, { PEOPLE: 1 });
    this.part = yard.mesh(parent, mesh, most, this.mat, this.depth, true);
    // the same rows with a simpler figure, for a crowd seen from further off
    const g = this.full = this.part.geo, m = small, f = this.plain = new THREE.InstancedBufferGeometry();
    f.setAttribute('position', new THREE.BufferAttribute(m.pos, 3)); f.setAttribute('aPat', new THREE.BufferAttribute(m.pat, 3)); f.setAttribute('aNrm', new THREE.BufferAttribute(m.nrm, 4, true));
    f.setAttribute('aTag', new THREE.BufferAttribute(m.tagF, 4)); f.setIndex(new THREE.BufferAttribute(m.idx, 1));
    for (const k in g.attributes) if (!f.attributes[k]) f.setAttribute(k, g.attributes[k]);
    this.pose = Array.from({ length: most }, () => new Float32Array(POSE));
    for (let i = 0; i < most; i++) this.part.misc.array.set([i, 1, 1, 0], i * 4);
    this._s = [0, 0, 0]; this._h = [0, 0, 0]; this._c = [0, 0, 0];
  }
  /** Fixed looks of row i. hue = folk 0..1, seed any number, rank 0..1 deepens the cloth. */
  dress(i, hue, seed, age, bits, size = 1, rich = 0) {
    const { _s, _h, _c, part } = this; complexion(hue, seed, age, _s, _h); dye(hue, _c);
    const pale = (1 - rich) * (.08 + .62 * (seed * 7.31 % 1) ** 1.6), L = rich ? 1 : .80 + .26 * (seed * 3.77 % 1);
    for (let j = 0; j < 3; j++) _c[j] = Math.min(1, (_c[j] + ([.80, .74, .62][j] - _c[j]) * pale) * L); const grey = (_c[0] + _c[1] + _c[2]) / 3; for (let j = 0; j < 3; j++) _c[j] = _c[j] * .84 + grey * .14;
    part.skin.array.set(_s, i * 3); part.hair.array.set(_h, i * 3); part.cloth.array.set(_c, i * 3);
    part.misc.array[i * 4 + 1] = size; part.misc.array[i * 4 + 3] = bits; this.dirty = true;
  }
  place(i, x, y, z, yaw) { const a = this.part.place.array, o = i * 4; a[o] = x; a[o + 1] = y; a[o + 2] = z; a[o + 3] = yaw; }
  bits(i, b) { const a = this.part.misc.array, o = i * 4 + 3; if (a[o] !== b) { a[o] = b; this.dirty = true; } }
  /** How much of row i is there, 0..1. */
  there(i, t) { const a = this.part.misc.array, o = i * 4 + 2; if (Math.abs(a[o] - t) > .008 || t !== a[o] && (t === 0 || t === 1)) { a[o] = t; this.dirty = true; } }
  bend(i) { bend(this.pose[i], this.bones.data, this.bones.at(i)); }
  /** dist: metres from the eye to the middle of the crowd. */
  send(n, dist = 0, quality = 3) {
    const p = this.part, far = FAR[quality]; if (dist > far || dist < far * .85) { const g = dist > far ? this.plain : this.full; p.mesh.geometry = g; if (p.shade) p.shade.geometry = this.plain; }
    p.count(n); this.plain.instanceCount = n; if (!n) return; this.bones.send(); p.place.needsUpdate = true;
    if (this.dirty) { this.dirty = false; p.misc.needsUpdate = p.skin.needsUpdate = p.hair.needsUpdate = p.cloth.needsUpdate = true; }
  }
  dispose() { this.part.dispose(); this.plain.dispose(); this.bones.tex.dispose(); this.mat.dispose(); this.depth.dispose(); }
}
