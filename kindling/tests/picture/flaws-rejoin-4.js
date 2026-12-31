// What was left between the parts after the fourth round: woods from on high (shaders/globe-surface.js), the light round towns by night (layers/globe.js). For the form see flaws-ui.js.
const light = (a, i) => a[i * 3] * .3 + a[i * 3 + 1] * .59 + a[i * 3 + 2] * .11;
/** Share of the picture where the light steps by more than 28 of 255 within 4 pixels, seen without what is finer than 5 pixels: the grain of tree tops is no edge of a wood. */
const steps = s => {
  const { W, H } = s.cam, a = s.colour.a, L = new Float32Array(W * H), M = new Float32Array(W * H), soft = (from, to, e) => { for (let i = 2 * e; i < W * H - 2 * e; i++) to[i] = (from[i - 2 * e] + from[i - e] + from[i] + from[i + e] + from[i + 2 * e]) / 5; }; for (let i = 0; i < L.length; i++) L[i] = light(a, i);
  soft(L, M, 1); soft(M, L, W); let n = 0, all = 0; for (let y = 60; y < H - 64; y++) for (let x = 4; x < W - 8; x++) { const i = y * W + x; all++; if (Math.max(Math.abs(L[i + 4] - L[i]), Math.abs(L[i + 4 * W] - L[i])) > 28) n++; } return n / all;
};
module.exports = { jobs: [
  // dark woods with pale, hard-edged clearings looked like the cloth of soldiers, and hid the mountains: .31 of the picture at 60 km, .16 at 30 before it was mended, .02 and .01 after
  ...[['khumavel', { lat: -14.046, lon: 2.8125, frame: 440 }], ['rindiz2', { lat: -33.88, lon: -132.19, frame: 200 }]].map(([rec, at]) => ({ name: `woods are no camouflage, ${rec}`, rec, run: async (B, R, { C }) => {
    for (const km of [60, 30, 15]) { await B.go({ ...at, km, tilt: 0, hour: 11 }); const s = await B.take({ masks: [] }), v = steps(s); R.add(C.F('hard edges all over the land', 3, v, km > 20 ? .08 : .04, 'of the picture', `${(v * 100).toFixed(1)}% of it steps by more than 28 of 255 within 4 pixels`), `${km} km`, () => [s.colour]); }
  } })),
  // on the way down the light round a small town swelled to an orange blaze at 1.6 km and went out again below
  { name: 'by night a town does not flare up', rec: 'molorel', run: async (B, R, { C }) => {
    for (const km of [3.1, 1.6, .65]) { await B.go({ site: 2, frame: 480, km, tilt: 0, hour: 22 }); const s = await B.take({ masks: [] }), a = s.colour.a, n = a.length / 3; let o = 0; for (let i = 0; i < n; i++) if (a[i * 3] > 130 && a[i * 3] - a[i * 3 + 2] > 60) o++; R.add(C.F('orange blaze round a town', 3, o / n, .10, 'of the picture', `${(o / n * 100).toFixed(1)}% of it is bright and orange`), `${km} km, 22 h`, () => [s.colour]); }
  } },
  // a book of roads made here is of use on a phone only if the phone makes the same land of the same record: with the sines of Math it did not, and every book was refused without a word on the screen
  { name: 'the land is the same in every engine', rec: 'khumavel', run: async (B, R, { C }) => {
    await B.go({ site: 54, frame: 440, km: 30, tilt: 0, hour: 11 }); const at = Array.from({ length: 4000 }, (_, i) => { const z = 1 - (i + .5) / 2000, w = (i * 7919 % 2003) / 1001.5 - 1, r = Math.sqrt(1 - z * z), x = r * w; return [x, Math.sqrt(Math.max(0, r * r - x * x)) * (i & 1 ? 1 : -1), z]; });
    const there = await B.page.evaluate(at => { const { ctx } = window.__kindling, S = ctx.land && ctx.land.record ? ctx.land : ctx.landSource || ctx.globe.squares.source, q = S.record, z = q.z || q.height; return { n: S.grid.n, z: [...z], whole: z.constructor.name, down: q.down ? [...q.down] : null, sort: q.down?.constructor.name, h: at.map(p => S.now.height(...p)), book: q && S.pages ? S.booked : 0 }; }, at);
    const { Land } = await import('../../viewer/js/land/land.js'), { Grid } = await import('../../viewer/js/grid.js'), here = new Land(new Grid(there.n), { height: globalThis[there.whole].from(there.z), down: there.down && globalThis[there.sort].from(there.down) }); let off = 0; at.forEach((p, i) => { if (here.height(...p) !== there.h[i]) off++; });
    R.add(C.F('the land of a browser and that of Node are one', 0, off, 0, 'places', `of ${at.length} have another height`), 'the whole planet', () => []); R.add(C.F('a book of roads fits the land', 0, there.book < 0 ? 1 : 0, 0, 'refused', `land ${there.book} of the book`), 'khumavel', () => []);
  } }
] };
