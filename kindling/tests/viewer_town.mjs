// A town laid out in small steps, as a picture allows, must be the very town laid out in one go, and its hearth must be
// known beforehand and stand on dry ground: it is where "Go there" lands.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const read = f => readFileSync(new URL('../viewer/js/' + f, import.meta.url), 'utf8');
// course.js draws on three.js, which is not for Node; only its chance is needed here
const course = read('course.js'), chance = course.slice(course.indexOf('export const hash ='), course.indexOf('\n', course.indexOf('export function seeded('))).replaceAll('export ', '');
const { layout, laying, hearthOf } = await import('data:text/javascript;base64,' + Buffer.from(chance + '\n' + read('town.js').replace(/^import .*course.js.*$/m, '')).toString('base64'));
let steps = 0;
for (let uid = 0; uid < 12; uid++) for (const river of [null, { angle: uid * .7, half: 4 + uid * 9 }]) {
  const arms = [uid, uid + 1.7, uid + 3.1], whole = layout(uid, arms, river), h = hearthOf(uid, river); let bits; steps = 0;
  for (const g = laying(uid, arms, river); ; steps++) { const r = g.next(); if (r.done) { bits = r.value; break; } }
  assert.deepEqual(bits.items, whole.items); assert.deepEqual(bits.paint, whole.paint); assert.deepEqual(h, whole.hearth);
  if (river) assert.ok(Math.abs(-h.x * Math.sin(river.angle) + h.z * Math.cos(river.angle)) > river.half + 30, 'the hearth is not in the river');
}
assert.ok(steps > 8, 'there is somewhere to stop');
console.log('ok');
