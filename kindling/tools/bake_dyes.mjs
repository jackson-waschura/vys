// Chooses the dyes of the peoples of a finished recording: no two that ever lived side by side get dyes that an eye confuses, as far as sixteen go round.
//
//   node tools/bake_dyes.mjs <recording folder>          prints {people: dye}, for the manifest as `dyes`; tools/build_artifact.py puts it there
//
// Without it the viewer chooses by itself from peoples.json, which does not say who lives where (viewer/js/dyes.js).
import fs from 'node:fs'; import path from 'node:path'; import zlib from 'node:zlib';
import { decodeChunk } from '../viewer/js/worker.js'; import { Grid } from '../viewer/js/grid.js'; import { Dyes, settle } from '../viewer/js/dyes.js';
const NEAR = 130 / 300;                                            // seen in one picture
/** [[people, people, in how many of the moments looked at they had towns within 130 km] ...] */
export function neighbours(dir, every = 4) {
  const json = f => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')), m = json('manifest.json'), W = m.site_fields.length, S = Object.fromEntries(m.site_fields.map((n, i) => [n, i])), X = new Grid(m.n_face).xyz, peoples = json(m.peoples || 'peoples.json'), D = new Dyes(), pairs = new Map(); D.learn(peoples); let i = 0;
  for (const c of m.chunks) {
    let b = fs.readFileSync(path.join(dir, c)); if (b[0] === 0x1f && b[1] === 0x8b) b = zlib.gunzipSync(b); const d = decodeChunk(new Uint8Array(b), m.fields.length, 6 * m.n_face ** 2, W, m.person_fields.length);
    for (let k = 0; k < d.at.length; k++, i++) {
      if (i % every) continue; const all = new Map(), step = (m.step0 || 0) + i * m.steps_per_frame;
      for (let o = d.siteAt[k] * W; o < d.siteAt[k + 1] * W; o += W) { const id = D.people(d.sites[o + S.root_uid], step), at = d.sites[o + S.cell] * 3; if (id === null) continue; const l = all.get(id) || all.set(id, { pop: 0, at: [] }).get(id); l.pop += d.sites[o + S.pop]; l.at.push(at); }
      const l = [...all].filter(([, p]) => p.pop >= 4); for (let a = 0; a < l.length; a++) for (let b = 0; b < a; b++) if (l[a][1].at.some(p => l[b][1].at.some(q => Math.hypot(X[p] - X[q], X[p + 1] - X[q + 1], X[p + 2] - X[q + 2]) < NEAR))) { const key = Math.min(l[a][0], l[b][0]) + ',' + Math.max(l[a][0], l[b][0]); pairs.set(key, (pairs.get(key) || 0) + 1); }
    }
  }
  return { peoples, near: [...pairs].map(([k, w]) => [...k.split(',').map(Number), w]) };
}
if (process.argv[1] && import.meta.url.endsWith('/' + path.basename(process.argv[1]))) {
  const dir = process.argv[2]; if (!dir) { console.error('usage: node tools/bake_dyes.mjs <recording folder>'); process.exit(2); }
  const { peoples, near } = neighbours(dir); console.log(JSON.stringify(settle(peoples, near)));
}
