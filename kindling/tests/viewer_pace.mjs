// A made-up phone for viewer/js/pace.js: a chip that needs so many milliseconds per picture at each quality, a screen
// at 60 pictures a second. Node reads the page's module through a copy named .mjs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const src = readFileSync(new URL('../viewer/js/pace.js', import.meta.url), 'utf8');
const { Governor, SCALES, strideFor, sameGround } = await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));

const TICK = 1000 / 60;
/** chip(q) = ms for a picture at full sharpness; ours(q) = ms of script. Returns every change made. */
function run(g, seconds, { chip, ours = () => 4, quiet = true, now = 0, hitch = 0 }) {
  const log = [], end = now + seconds * 1000; let n = 0;
  while (now < end) {
    const s = SCALES[g.scale], gpu = 1.5 + chip(g.quality) * s * s, work = ours(g.quality) + (hitch && ++n % hitch === 0 ? 120 : 0);
    const gap = Math.max(1, Math.ceil(Math.max(gpu, work) / TICK - .02)) * TICK; now += gap;
    const did = g.tell(gap, work, quiet, now); if (did) log.push([now, did, g.quality, g.scale]);
  }
  return { log, now };
}
{ const g = new Governor({ quality: 1 }), r = run(g, 120, { chip: () => 6, hitch: 200, quiet: false }); assert.equal(r.log.length, 0, 'a lone hitch now and then lowers nothing'); }
{ const g = new Governor({ quality: 1 }), r = run(g, 10, { chip: () => 40 }); assert.equal(g.quality, 1); assert.ok(1.5 + 40 * SCALES[g.scale] ** 2 < TICK, 'a slow chip gets fewer pixels until it keeps up'); assert.ok(r.log.at(-1)[0] < 8000, 'within eight seconds'); console.log('slow chip settles after ms', r.log.at(-1)); }
{ const g = new Governor({ quality: 2 }), r = run(g, 10, { chip: () => 5, ours: q => q === 2 ? 30 : 8 }); assert.equal(g.quality, 1, 'slow scripts lower the quality'); assert.equal(g.scale, SCALES.length - 1, 'and not the sharpness'); assert.ok(r.log[0][0] < 3000); }
{ const g = new Governor({ quality: 1 }), r = run(g, 900, { chip: q => [5, 9, 34][q] }); console.log('changes in 15 minutes on a chip that cannot do quality 2 sharply:', r.log.length); assert.ok(r.log.length < 40, 'it does not swing to and fro'); }
{ const g = new Governor({ quality: 1 }); run(g, 120, { chip: () => 3, quiet: false }); assert.equal(g.quality, 1, 'no richer while something moves'); run(g, 10, { chip: () => 3 }); assert.equal(g.quality, 2, 'richer once it is quiet'); }
{ const g = new Governor({ quality: 0 }); for (let i = 0; i < 500; i++) assert.equal(g.tell(900, 5, true, i * 900), null, 'a hidden page teaches nothing'); }
{ for (const v of [1, 4, 8, 16, 64, 300]) { const s = strideFor(v); assert.ok(s === 1 || s % 4 === 0, 'whole years'); assert.ok(s >= v * .19); } }
{ const a = { height: Int16Array.of(0, 5, 100) }; assert.ok(sameGround(a, { height: Int16Array.of(3, 5, 92) })); assert.ok(!sameGround(a, { height: Int16Array.of(0, 5, 80) })); }
console.log('ok');
