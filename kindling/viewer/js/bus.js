// Tiny event bus. A listener that throws is reported and does not stop the others.
export class Bus {
  constructor() { this.map = new Map(); }
  /** Returns a function that removes the listener. */
  on(type, fn) {
    if (!this.map.has(type)) this.map.set(type, new Set());
    this.map.get(type).add(fn);
    return () => this.off(type, fn);
  }
  off(type, fn) { this.map.get(type)?.delete(fn); }
  emit(type, msg) {
    const set = this.map.get(type);
    if (set) for (const fn of set) { try { fn(msg); } catch (e) { console.error(`bus listener for "${type}"`, e); } }
  }
}
