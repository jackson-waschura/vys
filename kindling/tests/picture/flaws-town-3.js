// Towns whose place lies far from the middle of its cell: their houses stand at every quality, right under the eye. Picked up by tools/picture_exam.js.
// Counted in the picture: the list of things (`probe.items`) named the houses even while none was sent to the graphics chip.
module.exports = { jobs: [['tot', 105, 398, 'Eanossa'], ['inv7', 133, 478, 'Vevorel']].map(([rec, site, frame, who]) => ({ name: `houses stand at ${who}`, rec, run: async (B, R, { C }) => {
  for (const quality of [0, 1]) { await B.go({ site, frame, km: .4, tilt: 40, heading: 0, quality }); const s = await B.take({ masks: ['house'], items: [] }), f = s.masks.house; let n = 0; if (f) for (const v of f.a || f) if (v > 60) n++; R.add(C.F('a town without its houses', 3, n > 30 ? 0 : 1, 0, 'towns', `${n} pixels of houses`), `${who}, quality ${quality}`, () => [s.colour]); }
  await B.go({ quality: 0 });
} })) };
