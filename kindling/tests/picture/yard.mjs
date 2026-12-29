// The yard of a town on a planet that is still growing, and the water in its docks. No browser. The picture exam runs it; by itself:
// node tests/picture/yard.mjs [recording:frame] [--towns 7,2]. One line for every check, "ok" or "FAIL"; exit code 1 if something fails.
//   the yard stays when its files are read again   a live planet reads designs.json again every second: no machine or person may go for that
//   one new drawing changes one machine            the others stay as they are; and the new one does come
//   a drawing that comes late                      its machine comes as soon as it is there
//   the water of a dock is the river's             one sheet from the race to the river, level with it, that does not end in a line; and the words of the river's shader are found
import { yards } from '../picture_yards.mjs';
const args = process.argv.slice(2), only = args.includes('--towns') ? args.splice(args.indexOf('--towns'), 2)[1].split(',').map(Number) : [2, 7]; if (!args.length) args.push('tot:370');
const { sheet, WORDS } = await import('../../viewer/js/machine/inlet.js').catch(() => ({})), bad = { went: [], other: [], late: [], water: [] }, n = { towns: 0, machines: 0, people: 0, docks: 0 };
const globe = await import('../../viewer/js/shaders/globe-surface.js'); for (const [w] of WORDS || [['machine/inlet.js']]) if (!globe.WATER_FRAG.includes(w)) bad.water.push(`the river's shader no longer says "${w}"`);
for await (const { place, show } of yards(args, { only })) {
  const L = await show(1, false), { ctx, step } = L, D = ctx.data, W = () => ctx.workshop; for (let i = 0; i < 150; i++) await step(.02); n.towns++;
  const count = () => [W()?.machines.filter(m => m.there > .9 && !m.leaving).length || 0, L.items('person').length], all = () => W().machines.map(m => m.name).sort().join(), read = list => { D.designs = list; D.designById = new Map(list.map(d => [d.id, d])); L.bus.emit('data', { name: 'designs' }); }, again = () => JSON.parse(JSON.stringify(D.designs));
  const was = count(), names = all(), first = D.designs, kept = new Map(W().machines.map(m => [m.name, m])); n.machines += was[0]; n.people += was[1]; let least = was;
  for (let k = 0; k < 3; k++) { read(again()); for (let i = 0; i < 40; i++) { await step(.025); least = least.map((v, j) => Math.min(v, count()[j])); } }
  if (least[0] < was[0] || least[1] < was[1] * .9 || !W() || W().machines.some(m => kept.get(m.name) !== m)) bad.went.push(`${place}: ${was} machines and people, then ${least}`);
  const until = async f => { for (let i = 0; i < 4000 && !f(); i++) await step(.025); return f(); };
  await until(() => W() && !W().busy && all() === names); const now = new Map(W().machines.map(m => [m.name, m])), one = W().machines[0], id = one.design.id, next = again(); next.find(d => d.id === id).crew += .5; read(next); let held = true;
  const came = await until(() => { held &&= W() && [...now].every(([k, m]) => m.design.id === id || W().machines.includes(m)); return !held || !W().busy && all() === names && W().machines.every(m => m.design.id !== id || now.get(m.name) !== m); });
  if (!held || !came) bad.other.push(`${place}, design ${id}: ${held ? 'the new machine never came' : 'others went with it'}`);
  read(again().filter(d => d.id !== id)); L.bus.emit('data', { name: 'sites' }); await until(() => W() && !W().busy && !W().machines.some(m => m.design.id === id)); read(first); if (!await until(() => W() && !W().busy && all() === names)) bad.late.push(`${place}: without design ${id}`);
  for (const m of W().machines) if (m.dock && sheet) {
    n.docks++; const d = m.dock, at = (x, z) => [m.x + m.c * x + m.s * z, m.z + m.c * z - m.s * x], s = sheet(d, (x, z) => W().site.water(...at(x, z)).bank), who = `${place}, ${m.name}`; let over = 0, race = 0;
    for (let i = 0; i < s.pos.length / 3; i++) { const x = s.pos[i * 3], y = s.pos[i * 3 + 1], q = s.pos[i * 3 + 2] * d.s, there = s.wet[i * 4 + 1]; if (!(there >= 0 && there <= 1) || y !== y) { bad.water.push(`${who}: no number`); break; } if (q < d.qb && q > d.qa && there > .99) race++; if (Math.abs(y - d.level) > .3) over = Math.max(over, Math.abs(y - d.level)); }
    let rim = 0; const last = Math.max(...Array.from(s.pos, (v, i) => i % 3 === 2 ? v * d.s : -99)); for (let i = 0; i < s.pos.length / 3; i++) if (s.pos[i * 3 + 2] * d.s > last - .01) rim = Math.max(rim, s.wet[i * 4 + 1]);
    if (!race) bad.water.push(`${who}: no water under its wheels`); if (over) bad.water.push(`${who}: ${over.toFixed(2)} m off its level`); if (rim > .05) bad.water.push(`${who}: ends in a line in the river, ${rim.toFixed(2)} of 1 there`);
  }
  L.close();
}
let fail = 0; for (const [name, l] of [['the yard stays when its files are read again', bad.went], ['one new drawing changes one machine', bad.other], ['a drawing that comes late', bad.late], ["the water of a dock is the river's", bad.water]]) { if (l.length) fail = 1; console.log(`${l.length ? 'FAIL' : 'ok  '} ${name}${l.length ? `: ${l.length} times; ${l.slice(0, 5).join('; ')}` : ''}`); }
console.log(`looked at ${JSON.stringify(n)}`); if (!n.machines) fail = 1; process.exit(fail);
