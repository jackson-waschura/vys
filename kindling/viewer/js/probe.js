// What is being drawn, for tests to ask: `ctx.probe ||= new Probe()`, and every layer registers once. Nothing here runs
// in an ordinary picture. docs/CONTRACTS.md, "The laws of the picture" (Being examined), says what must be true of it.
//
//   const off = ctx.probe.register('roads', {
//     kinds: ['road', 'bridge'],
//     items(kind, visit) { for (...) visit(it); },      // one object may be used again and again: fill, visit, fill, visit
//     mask(kind) { ... },                               // draw only this kind, flat white and unlit; '' : draw nothing; null: as always
//   });
//
// An item: {kind, id, dir: unit vector in doubles, up: metres above the drawn ground, size: [length, height, width] in
// metres, yaw: radians from north, clockwise, alpha: 0..1, mark: true for ink on the map}. Take the numbers from the very
// arrays that went to the GPU, not from what they were made of.
export const KINDS = ['sea', 'river', 'road', 'bridge', 'cart', 'boat', 'person', 'house', 'works', 'tree', 'wood', 'field', 'machine', 'townmark', 'trade'];

export class Probe {
  constructor() { this.layers = new Map(); this.masked = null; }      // masked: the kind shown alone now. While it is not null: black sky, no light, fog, veils or post processing
  register(layer, { kinds, items, mask }) {
    for (const k of kinds) if (!KINDS.includes(k)) throw new Error('probe: no such kind: ' + k);
    const it = { kinds, items, mask }; this.layers.set(layer, it); if (this.masked !== null) mask?.(kinds.includes(this.masked) ? this.masked : ''); return () => { if (this.layers.get(layer) === it) this.layers.delete(layer); };
  }
  /** Which kinds somebody answers for. */
  kinds() { return KINDS.filter(k => [...this.layers.values()].some(l => l.kinds.includes(k))); }
  /** visit(item) for everything of a kind that is drawn now, or of all kinds for null. Items are only good inside visit. */
  items(kind, visit) { for (const l of this.layers.values()) for (const k of l.kinds) if (kind === null || k === kind) l.items(k, visit); }
  /** The same as plain copies, fit for JSON. */
  list(kind = null, most = Infinity) { const out = []; this.items(kind, i => { if (out.length < most) out.push({ kind: i.kind, id: i.id, dir: [i.dir[0] ?? i.dir.x, i.dir[1] ?? i.dir.y, i.dir[2] ?? i.dir.z], up: i.up, size: Array.from(i.size), yaw: i.yaw ?? 0, alpha: i.alpha ?? 1, mark: !!i.mark }); }); return out; }
  /** Show one kind alone, white on black; null ends it. Everything is told, so a layer without that kind hides. */
  mask(kind = null) { if (kind !== null && !KINDS.includes(kind)) throw new Error('probe: no such kind: ' + kind); this.masked = kind; for (const l of this.layers.values()) l.mask?.(kind === null ? null : l.kinds.includes(kind) ? kind : ''); }
}
