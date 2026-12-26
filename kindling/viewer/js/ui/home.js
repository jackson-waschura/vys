// Before editing: see the end of docs/CONTRACTS.md. The simulated planet itself is read by js/data.js (`sim:`).
// A planet of your own, simulated in this browser (viewer/sim) and shown by the same viewer. main.js listens for 'open',
// takes the old viewer down and starts a fresh one in its place, without a page load, which a sandboxed frame may refuse.
export const available = () => typeof WebAssembly === 'object' && typeof Worker === 'function' && typeof DecompressionStream === 'function';

/** Replace the planet on screen by a new one that lives in this page. */
export async function growHere(ctx, { seed, causes }) { ctx.bus.emit('open', { url: 'sim:', seed, causes }); }
/** And back to the recording the page began with. */
export function goBack(ctx) { ctx.bus.emit('open', { url: null }); }
