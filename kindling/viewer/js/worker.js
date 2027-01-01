// Recording decoder. Runs as a module worker; `inflate` and `decodeChunk` are pure so Node tests use them too.

/** Fetched bytes -> plain bytes. Handles gzip whether or not the server already undid it.
 *  `enough(size, byteAt)` may stop it early, which also cancels the download. */
export async function inflate(stream, enough = null) {
  const reader = stream.getReader();
  let first = await reader.read();
  if (first.done) return new Uint8Array(0);
  const zipped = first.value[0] === 0x1f && first.value[1] === 0x8b;
  let src = new ReadableStream({
    pull(c) {
      if (first) { c.enqueue(first.value); first = null; return; }
      return reader.read().then(r => r.done ? c.close() : c.enqueue(r.value));
    },
    cancel(why) { return reader.cancel(why); }
  });
  if (zipped) src = src.pipeThrough(new DecompressionStream('gzip'));
  const out = src.getReader(), parts = [];
  let size = 0;
  const byteAt = o => { for (const p of parts) { if (o < p.length) return p[o]; o -= p.length; } };
  for (;;) {
    const { done, value } = await out.read();
    if (done) break;
    parts.push(value); size += value.length;
    if (enough?.(size, byteAt)) { out.cancel().catch(() => {}); break; }
  }
  const buf = new Uint8Array(size);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; if (p.byteLength === p.buffer.byteLength) p.buffer.transfer?.(0); }          // cleared away at once: a worker at rest keeps such litter for ever
  return buf;
}

/** Layout is described in docs/CONTRACTS.md. Fields are un-differenced in place, so `fields` keeps the
 *  whole inflated buffer and each frame records its offset in it. A short last frame is ignored. */
export function decodeChunk(buf, F, C, nSite, nPerson, maxFrames = Infinity) {
  const block = F * C, at = [], tables = [];
  let o = 0, prev = -1;
  while (at.length < maxFrames && o + block + 2 <= buf.length) {
    const start = o;
    o += block;
    const ns = buf[o] | buf[o + 1] << 8, so = o + 2; o = so + ns * nSite * 4;
    if (o + 2 > buf.length) break;
    const np = buf[o] | buf[o + 1] << 8, po = o + 2; o = po + np * nPerson * 4;
    if (o > buf.length) break;
    if (prev >= 0) for (let k = 0; k < block; k++) buf[start + k] = buf[start + k] + buf[prev + k];
    prev = start;
    at.push(start);
    tables.push(ns, so, np, po);
  }
  let ns = 0, np = 0;
  for (let i = 0; i < tables.length; i += 4) { ns += tables[i]; np += tables[i + 2]; }
  // rows are not 4-byte aligned in the file, so copy them into aligned arrays
  const sites = new Float32Array(ns * nSite), people = new Float32Array(np * nPerson);
  const sb = new Uint8Array(sites.buffer), pb = new Uint8Array(people.buffer);
  const siteAt = [0], personAt = [0];
  for (let i = 0; i < tables.length; i += 4) {
    const [s, so, p, po] = tables.slice(i, i + 4);
    sb.set(buf.subarray(so, so + s * nSite * 4), siteAt.at(-1) * nSite * 4);
    pb.set(buf.subarray(po, po + p * nPerson * 4), personAt.at(-1) * nPerson * 4);
    siteAt.push(siteAt.at(-1) + s); personAt.push(personAt.at(-1) + p);
  }
  // the greatest byte of every field in these frames
  const most = new Uint8Array(F);
  for (const start of at) for (let f = 0, k = start; f < F; f++) { let m = most[f]; for (const end = k + C; k < end; k++) if (buf[k] > m) m = buf[k]; most[f] = m; }
  return { fields: buf, at, sites, siteAt, people, personAt, most };
}

/** `to` (which neighbour takes the water, 255 none) and `fine` (1/256 m on top of height) are null in old recordings. */
export function decodeLand(buf, C) {
  if (buf.length < C * 4) throw new Error('the terrain file is cut short');
  const height = new Int16Array(buf.slice(0, C * 2).buffer), more = buf.length >= C * 6;
  return { height, plate: buf.slice(C * 2, C * 3), river: buf.slice(C * 3, C * 4),
    to: more ? buf.slice(C * 4, C * 5) : null, fine: more ? new Int8Array(buf.slice(C * 5, C * 6).buffer) : null };
}

/** msg.url is fetched, unless msg.bytes brings the file along (a planet simulated in this browser).
 *  `got(n)` hears how many bytes have arrived. */
export async function load(msg, signal, got) {
  const r = msg.bytes ? new Response(msg.bytes) : await fetch(msg.url, { signal, cache: msg.fresh ? 'no-cache' : 'default' });
  if (!r.ok) throw new Error(`${r.status} for ${msg.url}`);
  const body = got && !msg.bytes ? counted(r.body, got) : r.body;
  if (msg.type === 'land') return decodeLand(await inflate(body), msg.C);
  const { F, C, nSite, nPerson, first } = msg;
  if (!first) return decodeChunk(await inflate(body), F, C, nSite, nPerson);
  const enough = (size, at) => {               // first frame only: its fields, then two counted tables
    let o = F * C;
    if (size < o + 2) return false;
    o += 2 + (at(o) | at(o + 1) << 8) * nSite * 4;
    if (size < o + 2) return false;
    return size >= o + 2 + (at(o) | at(o + 1) << 8) * nPerson * 4;
  };
  const d = decodeChunk(await inflate(body, enough), F, C, nSite, nPerson, 1);
  d.fields = d.fields.slice(0, F * C);          // drop the tail so the keyframe stays small
  return d;
}

function counted(stream, got) {
  const reader = stream.getReader();
  let n = 0;
  return new ReadableStream({
    pull: c => reader.read().then(r => { if (r.done) return c.close(); n += r.value.length; got(n); c.enqueue(r.value); }),
    cancel: why => reader.cancel(why)
  });
}

const inWorker = typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope;
if (inWorker) {
  const running = new Map();
  self.onmessage = async ({ data: msg }) => {
    if (msg.type === 'abort') { running.get(msg.id)?.abort(); return; }
    const ctl = new AbortController();
    running.set(msg.id, ctl);
    try {
      const d = await load(msg, ctl.signal, got => self.postMessage({ id: msg.id, got }));
      const move = msg.type === 'land' ? [d.height.buffer, d.plate.buffer, d.river.buffer]
        : [d.fields.buffer, d.sites.buffer, d.people.buffer];
      self.postMessage({ id: msg.id, ok: d }, move);
    } catch (e) {
      self.postMessage({ id: msg.id, error: String(e?.message || e), aborted: ctl.signal.aborted });
    }
    running.delete(msg.id);
  };
}
