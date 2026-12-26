// The page's side of simworker.js: requests as promises, news through a callback.
//
//   const sim = new Sim(news => {...});              news: the messages with an `event`, see simworker.js
//   const manifest = await sim.ask('create', { seed: 7 });
//   await sim.ask('run', { speed: 52 });
//   const bytes = await sim.ask('file', { name: 'chunk_00000.bin' });
export class Sim {
  constructor(news = () => {}) {
    this.calls = new Map(); this.id = 0; this.news = news;
    this.worker = new Worker(new URL('../js/simworker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data: m }) => {
      if (m.event) return this.news(m);
      const c = this.calls.get(m.id);
      this.calls.delete(m.id);
      if (m.error !== undefined) c?.no(Object.assign(new Error(m.error), { refused: m.refused })); else c?.yes(m.ok);
    };
    this.worker.onerror = e => {
      const why = new Error(`The simulation worker failed: ${e.message || 'it could not start'}`);
      for (const c of this.calls.values()) c.no(why);
      this.calls.clear();
      this.news({ event: 'error', message: why.message });
    };
  }
  ask(type, fields = {}) {
    return new Promise((yes, no) => { const id = ++this.id; this.calls.set(id, { yes, no }); this.worker.postMessage({ ...fields, type, id }); });
  }
  /** Like fetch() of a file of the recording: `await (await sim.fetch('manifest.json')).json()`, or `.body` for a decoder. */
  async fetch(name) {
    const v = await this.ask('file', { name });
    return v === null ? new Response(null, { status: 404 }) : new Response(v instanceof Uint8Array ? v : JSON.stringify(v));
  }
  close() { this.worker.terminate(); for (const c of this.calls.values()) c.no(new Error('closed')); this.calls.clear(); }
}
