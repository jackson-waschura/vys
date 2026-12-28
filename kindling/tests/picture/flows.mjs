// Which roads there are, over the whole of a recording. No browser. The picture exam runs it; by itself: node tests/picture/flows.mjs [recording ...]
// One line for every check, "ok" or "FAIL"; exit code 1 if something fails.
//   a road is trodden and grows over by and by      from one recorded moment to the next none gains or loses more than .3 of its strength
//   the year alone says which roads there are      reached at once, or after looking at every year before it: the same
//   a past year keeps its roads                   whether the history ends there (a planet that is still growing) or goes on
//   what goes on a road does not blink            the share of loads on it changes as gently
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
import { Data } from '../../viewer/js/data.js'; import { Bus } from '../../viewer/js/bus.js'; import { Ways } from '../../viewer/js/ways.js';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), recs = process.argv.slice(2).length ? process.argv.slice(2) : ['tot', 'inv7'].map(r => path.join(root, 'runs', r)).filter(d => fs.existsSync(d + '/manifest.json'));
const until = async (f, ms = 300000) => { const t = Date.now(); let v; while (!(v = f())) { if (Date.now() - t > ms) throw new Error('timeout: ' + f); await new Promise(r => setTimeout(r, 3)); } return v; }, land = { on: () => () => {}, now: null }; let bad = 0;
const say = (ok, what) => { if (!ok) bad++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); };
async function open(dir, memoryMB) {
  const server = http.createServer((q, r) => { const f = path.join(dir, q.url); if (!fs.existsSync(f)) { r.writeHead(404).end(); return; } r.end(fs.readFileSync(f)); }); await new Promise(ok => server.listen(0, '127.0.0.1', ok));
  const data = new Data(new Bus(), { memoryMB }); await data.open(`http://127.0.0.1:${server.address().port}/`); return { data, get: i => until(() => { data.focus(i, 1, 0); return data.frame(i); }), keys: () => until(() => { data.focus(data.t || 0, 1, 0); return data.keys.size * data.perChunk >= data.frames; }) };
}
for (const dir of recs) {
  const name = path.basename(dir), all = await open(dir, 900), T = all.data.frames - 1, w = new Ways(all.data, land, { now: true }), at = Math.round(T * .92); await all.keys();
  let old = new Map(), most = 0, which = '', falls = 0, blink = 0, where = ''; const list = () => w.list.map(p => `${p.key} ${p.show.toFixed(5)} ${p.use.toFixed(5)}`).sort().join('\n'); let there = '';
  for (let i = 0; i <= T; i++) {
    const a = await all.get(i); w.tell({ t: i, a, b: a, mix: 0 }, .1); const now = new Map(w.list.map(p => [p.key, [p.show, p.busy ?? w.tread(p.there + p.here)]]));
    if (i) for (const k of new Set([...old.keys(), ...now.keys()])) { const [s0, f0] = old.get(k) || [0, 0], [s1, f1] = now.get(k) || [0, 0], d = Math.abs(s1 - s0), e = Math.abs(Math.min(f1, s1) - Math.min(f0, s0)); if (d > most) { most = d; which = `${k} at ${i}`; } if (e > blink) { blink = e; where = `${k} at ${i}`; } if (s0 > .5 && s1 < .05) falls++; }
    old = now; if (i === at) there = list();
  }
  say(most <= .3 && !falls, `${name}: no road gains or loses more than .3 of its strength from one moment to the next: ${most.toFixed(2)} (${which}); ${falls} vanish at one blow`);
  say(blink <= .5, `${name}: what goes on a road does not blink: ${blink.toFixed(2)} (${where})`);
  { // the history cut off at the moment shown, as a page that watches a planet grow has it
    const D = all.data, cut = async (at, frames) => { const d = { S: D.S, C: D.C, sites: D.sites, manifest: D.manifest, keys: new Map([...D.keys].filter(([, f]) => f.i < frames)), chunks: null, perChunk: D.perChunk, frames, epoch: 0, busiest: { trade: 0 }, stepsPerFrame: D.stepsPerFrame, jobs: null }, w = new Ways(d, land, { now: true }), from = Math.max(0, at - Math.ceil(13 * 52 * (D.manifest.causes?.year_scale || 1) / D.stepsPerFrame)); for (let i = from; i <= at; i++) w.past.add(i, (await all.get(i)).sites, w.numbered); const a = await all.get(at); w.tell({ t: at, a, b: a, mix: 0 }, .1); return new Map(w.list.map(p => [p.key, p.show])); };
    let most = 0, which = '', n = 0; for (const q of [.3, .45, .6, .75, .84, .9]) { const t = Math.round(T * q), a = await cut(t, t + 1), b = await cut(t, T + 1); n += a.size; for (const k of new Set([...a.keys(), ...b.keys()])) { const d = Math.abs((a.get(k) || 0) - (b.get(k) || 0)); if (d > most) { most = d; which = `${k} at ${t}`; } } }
    say(most < .02 && n > 0, `${name}: a past year keeps its roads as later history is added: they change by ${most.toFixed(2)} at most ${which}`);
  }
  const one = await open(dir, 200), x = new Ways(one.data, land, { now: true }), a = await one.get(at); await one.keys(); const t0 = Date.now(); do { one.data.focus(at, 1, 0); x.tell({ t: at, a, b: a, mix: 0 }, .1); await new Promise(r => setTimeout(r, 5)); } while ((x.lacking ?? false) && Date.now() - t0 < 120000);
  const here = x.list.map(p => `${p.key} ${p.show.toFixed(5)} ${p.use.toFixed(5)}`).sort().join('\n'); say(here === there && x.list.length > 0, `${name}: the same ${x.list.length} roads at moment ${at}, whether reached at once or after every year before it`);
}
process.exit(bad ? 1 : 0);
