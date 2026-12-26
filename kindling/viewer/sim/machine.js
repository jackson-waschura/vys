// One running simulation: the WebAssembly instance made by tools/build_web_sim.py and named views into its memory.
//
//   const m = await Machine.load(bytes, layout)
//   m.f('w.land.height')      live typed array of that field of the World ('w'), the recorder's Eye ('eye') or a result
//                             ('notes', 'frame', 'lore', 'measured'); names are those of core/state.py
//   m.causes(seed, {tilt: 30}) -> plain object;  m.create(seed, causes);  m.step();  m.look();  m.frame()
//   m.save() -> Uint8Array;   m.restore(bytes)
//
// Nothing here knows about workers or the DOM, so Node runs it for the tests.
const ARRAYS = { float32: Float32Array, int32: Int32Array, uint32: Uint32Array, bool: Uint8Array, uint8: Uint8Array, int16: Int16Array };

export class Machine {
  static async load(bytes, layout) {
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new Machine(instance, layout);
  }
  constructor(instance, layout) {
    this.x = instance.exports;
    this.layout = layout;
    this.base = this.x.memory_base();
    this.buffer = this.x.memory.buffer;                       // never grows, so views stay valid
    this.views = new Map();
    for (const [region, r] of Object.entries(layout.regions)) {
      for (const l of r.leaves) {
        const n = l.shape.reduce((a, b) => a * b, 1), v = new ARRAYS[l.dtype](this.buffer, this.base + l.at, n);
        v.shape = l.shape;
        this.views.set(l.name ? `${region}.${l.name}` : region, v);
      }
    }
    const w = layout.regions.w, e = layout.regions.eye;
    this.w = new Uint8Array(this.buffer, this.base + w.start, w.end - w.start);
    this.eye = new Uint8Array(this.buffer, this.base + e.start, e.end - e.start);
    this.cfg = layout.cfg;
  }
  f(name) {
    const v = this.views.get(name);
    if (!v) throw new Error(`the simulation has no field ${name}`);
    return v;
  }
  has(entry) { return typeof this.x[entry] === 'function'; }

  /** The dozen numbers a planet grows from: those of the seed, with any given ones put in their place. */
  causes(seed, given = {}) {
    this.f('causes.in.seed')[0] = seed;
    this.x.causes();
    const out = { seed };
    for (const [k, [lo, hi]] of Object.entries(this.layout.limits)) {
      const v = Number(given[k]);
      out[k] = given[k] !== undefined && given[k] !== null && Number.isFinite(v) ? Math.min(Math.max(v, lo), hi) : this.f('causes.' + k)[0];
    }
    return out;
  }
  create(seed, causes) {
    this.f('create.in.seed')[0] = seed;
    for (const k of Object.keys(causes)) this.f('create.in.causes.' + k)[0] = causes[k];
    this.x.create();
  }
  get step() { return this.f('w.step')[0]; }
  save() {
    const b = new Uint8Array(this.w.length + this.eye.length);
    b.set(this.w); b.set(this.eye, this.w.length);
    return b;
  }
  restore(b) { this.w.set(b.subarray(0, this.w.length)); this.eye.set(b.subarray(this.w.length)); }
  get memoryMB() { return this.buffer.byteLength / 1048576; }
}
