// Can the peoples be told apart by their colour? Peoples who live within 130 km of one another, over whole histories: how often are their dyes so alike that
// an eye takes them for one (less than 20 apart in Lab)? Asked twice: of the dyes the viewer finds by itself, and of those a packed recording brings along.
import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
import { Dyes, apart, settle } from '../../viewer/js/dyes.js'; import { neighbours } from '../../tools/bake_dyes.mjs';
const runs = path.join(path.dirname(fileURLToPath(import.meta.url)), '../../runs'); let bad = 0;
for (const name of ['khumavel', 'tot', 'inv7']) {
  const dir = path.join(runs, name); if (!fs.existsSync(path.join(dir, 'peoples.json'))) continue;
  const { peoples, near } = neighbours(dir, 8), all = near.reduce((a, x) => a + x[2], 0), D = new Dyes(); D.learn(peoples); const baked = settle(peoples, near), alike = f => near.reduce((a, [p, q, w]) => a + (apart(f(p), f(q)) < 20 ? w : 0), 0) / all;
  for (const [what, f, most] of [['found by itself', p => D.dye.get(p), .08], ['brought along', p => baked[p], .01]]) { const s = alike(f), ok = s <= most; if (!ok) bad++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}, dyes ${what}: ${(100 * s).toFixed(1)} % of neighbours look alike (at most ${100 * most} %)`); }
  // a history that goes on: nobody's dye may change when later peoples come
  const G = new Dyes(), steps = Object.values(peoples).map(p => p.founded_step).sort((a, b) => a - b); let moved = 0; for (const now of steps) { const had = new Map(G.dye); G.learn(Object.fromEntries(Object.entries(peoples).filter(([, p]) => p.founded_step <= now).map(([k, p]) => [k, { ...p, ended_step: p.ended_step !== null && p.ended_step > now ? null : p.ended_step, roots: p.roots.filter(r => r[0] <= now) }]))); for (const [k, v] of had) if (G.dye.get(k) !== v) moved++; } for (const [k, v] of G.dye) if (D.dye.get(k) !== v) moved++;
  if (moved) bad++; console.log(`${moved ? 'FAIL' : 'ok  '} ${name}: ${moved} peoples changed their dye while the history grew`);
}
process.exit(bad ? 1 : 0);
