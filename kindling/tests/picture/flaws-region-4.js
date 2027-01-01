// Flaws found by eye in trees and roofs, fourth round (viewer/js/cards.js, layers/region.js, shaders/region.js). Picked up by tools/picture_exam.js; what needs no browser is in region-4.mjs.
/** Colours blurred over 7 x 7 pixels, where all of those are inside `in_`. visit(index, [r, g, b]) */
function soft(s, in_, visit) { const { W, H } = s.cam, c = s.colour.a, S = Array.from({ length: 4 }, () => new Float64Array((W + 1) * (H + 1))); for (let y = 0; y < H; y++) { const row = [0, 0, 0, 0]; for (let x = 0; x < W; x++) { const i = y * W + x; row[3] += in_(i) ? 1 : 0; for (let k = 0; k < 3; k++) row[k] += c[i * 3 + k]; for (let k = 0; k < 4; k++) S[k][(y + 1) * (W + 1) + x + 1] = S[k][y * (W + 1) + x + 1] + row[k]; } }
  const at = (k, x, y) => S[k][(y + 4) * (W + 1) + x + 4] - S[k][(y - 3) * (W + 1) + x + 4] - S[k][(y + 4) * (W + 1) + x - 3] + S[k][(y - 3) * (W + 1) + x - 3]; for (let y = 60; y < H - 160; y++) for (let x = 4; x < W - 4; x++) if (at(3, x, y) === 49) visit(y * W + x, [0, 1, 2].map(k => at(k, x, y) / 49)); }
module.exports = { jobs: [
  // up to some 230 m trees are solid things, farther off cards; on the best phones solid up to 900 m. From one and the same spot both pictures show the same trees, one as cards and one as things: they must look alike
  ...[['citlixco2', [['firs and bare trees', { site: 90, frame: 470, km: .5, tilt: 45 }], ['the same from above', { site: 90, frame: 470, km: .5, tilt: 0 }]]], ['tot', [['firs in summer', { lat: -7.5166, lon: -152.8125, frame: 370, km: .45, tilt: 45 }], ['Brashiog', { site: 2, frame: 370, km: .5, tilt: 40 }]]]].map(([rec, places]) => ({ name: `a far tree is the near one, ${rec}`, rec, run: async (B, R, { C }) => {
    for (const [who, at] of places) { const got = []; for (const quality of [2, 3]) { await B.go({ hour: 11, heading: 0, ...at, quality }); got.push(await B.take({ masks: ['tree', 'house'] })); } const [a, b] = got, both = i => a.masks.tree.a[i] > 200 && b.masks.tree.a[i] > 200, A = new Map(); soft(a, both, (i, c) => A.set(i, c)); let n = 0, sum = 0; soft(b, both, (i, c) => { const q = A.get(i); n++; sum += Math.max(...c.map((v, k) => Math.abs(v - q[k]))); });
      let one = 0, two = 0, same = 0; for (let i = 0; i < a.masks.tree.a.length; i++) { const p = a.masks.tree.a[i] > 128, q = b.masks.tree.a[i] > 128; one += p; two += q; same += p && q; }
      if (n > 1500) R.add(C.F('trees have other colours from afar', 3, sum / n, 9, 'of 255, in the mean', `${n} pixels within crowns`), who, () => got.map(s => s.colour)); R.add(C.F('trees have another outline from afar', 3, 1 - same / (one + two - same), .30, 'of their pixels', `${one} pixels of trees as cards, ${two} as things, ${same} both`), who, () => got.map(s => s.masks.tree)); }
    await B.go({ quality: 0 });
  } })),
  // in the cold a crown thins out. A half-bare one was a full thin crown on its card and next to nothing as a solid thing, so it vanished at once on the way down. From one spot both must show the same: means over 9 x 9 pixels, for single twigs differ.
  // The old cards gave .0176 here, those that dwindle as the solid trees do .0046
  { name: 'a half-bare tree is the near one', rec: 'inv7', run: async (B, R, { C, I }) => {
    // trees make way for roads, and this planet's are long in the finding: seen before they are there, whole rows of trees are in one picture only
    const at = { lat: -58.250207, lon: -178.039865, frame: 480, km: .26084, tilt: 0, heading: 0, hour: 11 }; for (let k = 0; k < 8 && !await B.call('go', { ...at, quality: 0 }); k++);
    const got = []; for (const quality of [0, 3]) { await B.go({ ...at, quality }); got.push(await B.take({ masks: ['tree'] })); } await B.go({ quality: 0 });
    const [P, Q] = got.map(s => I.blur(s.masks.tree, 4).a), { W, H } = got[0].cam; let n = 0, off = 0; for (let y = 60; y < H - 60; y++) for (let x = 20; x < W - 20; x++) { const a = P[y * W + x], b = Q[y * W + x]; if (Math.max(a, b) < 40) continue; n++; if (Math.abs(a - b) > 80) off++; }
    R.add(C.F('a thinning crown is there only from afar, or only from near', 3, n > 1500 ? off / n : 1, .01, 'of where trees are', `${off} of ${n} pixels`), 'by the river town', () => got.flatMap(s => [s.colour, s.masks.tree]));
  } },
  { name: 'no crown over the eye', rec: 'khumavel', run: async (B, R, { C }) => {
    for (const [who, at] of [['Zoztlan', { site: 3, frame: 470, km: .02, tilt: 78, heading: 30 }], ['Zoztlan, the other way', { site: 3, frame: 470, km: .025, tilt: 70, heading: 210 }]]) { await B.go({ hour: 10, ...at }); const s = await B.take({ masks: ['tree'] }), { W, H } = s.cam, m = s.masks.tree.a; let n = 0, all = 0; for (let y = H >> 1; y < H; y++) for (let x = 0; x < W; x++) { all++; if (m[y * W + x] > 60) n++; }
      R.add(C.F('trees right before the eye', 0, n / all, .22, 'of the lower half of the picture', `${(n / all * 100).toFixed(0)}% of it`), who, () => [s.colour]); }
  } },
  // a dusting of snow, white on the ground and on the crowns, is to be seen on the roofs too
  { name: 'a little snow on roofs', rec: 'tot', run: async (B, R, { C }) => {
    await B.go({ site: 9, frame: 370, km: .25, tilt: 55, heading: 30, hour: 11, quality: 2 }); const s = await B.take({ masks: ['house', 'tree'] }), m = s.masks.house.a, c = s.colour.a; let n = 0, pale = 0; for (let i = 0; i < m.length; i++) if (m[i] > 200 && s.masks.tree.a[i] < 10) { const a = Math.max(c[i * 3], c[i * 3 + 1], c[i * 3 + 2]), b = Math.min(c[i * 3], c[i * 3 + 1], c[i * 3 + 2]); if (a < 120) continue; n++; if ((a - b) / a < .16) pale++; }
    if (n > 800) R.add(C.F('roofs in full colour amid snow', 3, 1 - pale / n, .50, 'of what is lit of them', `${pale} of ${n} pixels are pale`), 'Lenorel', () => [s.colour]); await B.go({ quality: 0 });
  } }
] };
