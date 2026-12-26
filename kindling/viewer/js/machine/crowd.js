// A drawn crowd: rows of figures sharing one mesh. Whoever owns it fills in poses; see folk.js for what a pose is.
import { Bones } from './shade.js';
import { figure, bend, FOLK_BODIES, POSE, complexion } from './folk.js';
import { dye } from './looks.js';

let mesh = null;
export class Crowd {
  constructor(yard, parent, most) {
    this.most = most; this.bones = new Bones(FOLK_BODIES, most);
    this.mat = yard.material(this.bones, { PEOPLE: 1 }); this.depth = yard.depthMaterial(this.bones, { PEOPLE: 1 });
    this.part = yard.mesh(parent, mesh = mesh || figure(), most, this.mat, this.depth, true);
    this.pose = Array.from({ length: most }, () => new Float32Array(POSE));
    for (let i = 0; i < most; i++) this.part.misc.array.set([i, 1, i * .37 % 1, 0], i * 4);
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
  bend(i) { bend(this.pose[i], this.bones.data, this.bones.at(i)); }
  send(n) {
    const p = this.part; p.count(n); if (!n) return; this.bones.send(); p.place.needsUpdate = true;
    if (this.dirty) { this.dirty = false; p.misc.needsUpdate = p.skin.needsUpdate = p.hair.needsUpdate = p.cloth.needsUpdate = true; }
  }
  dispose() { this.part.dispose(); this.bones.tex.dispose(); this.mat.dispose(); this.depth.dispose(); }
}
