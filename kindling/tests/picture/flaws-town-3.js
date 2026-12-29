// Towns whose place lies far from the middle of its cell: their houses stand at every quality, right under the eye. Picked up by tools/picture_exam.js.
const houses = B => B.page.evaluate(() => { const { ctx } = window.__kindling, f = ctx.view.focus; let n = 0; ctx.probe.items('house', i => { if (i.alpha > .5 && f.distanceTo({ x: i.dir[0] ?? i.dir.x, y: i.dir[1] ?? i.dir.y, z: i.dir[2] ?? i.dir.z }) * 3e5 < 400) n++; }); return n; });
module.exports = { jobs: [['tot', 105, 398, 'Eanossa'], ['inv7', 133, 478, 'Vevorel']].map(([rec, site, frame, who]) => ({ name: `houses stand at ${who}`, rec, run: async (B, R, { C }) => {
  for (const quality of [0, 1]) { await B.go({ site, frame, km: .4, tilt: 40, heading: 0, quality }); const s = await B.take({ masks: [], items: [] }), n = await houses(B); R.add(C.F('a town without its houses', 3, n ? 0 : 1, 0, 'towns', `${n} houses within 400 m`), `${who}, quality ${quality}`, () => [s.colour]); }
  await B.go({ quality: 0 });
} })) };
