// Machines, their docks, their crews and the people of real towns, as the layers machines.js and people.js put them up for a still picture.
// No browser. The picture exam runs it; by itself: node tests/picture/near.mjs [recording:frame ...] [--towns 7,69]
// One line for every check, "ok" or "FAIL"; exit code 1 if something fails.
//   nothing grows in a dock or weir      no trunk and no grass inside the cutting of a dock or in a weir that is there
//   everybody has a spot of their own    no two people nearer than half a metre, whether at work, thinking or on their way
//   one town at every quality            the same machines and people stand at the same places on a slow device and on a fast one
//   nothing breaks                       no promise fails when a yard is taken down while it is being set up
//   a change of quality takes nothing    when the device turns down its quality by itself, no machine or person goes, not for a moment
import { yards, Town, within, faceCoords, hash } from '../picture_yards.mjs';

const args = process.argv.slice(2), only = args.includes('--towns') ? args.splice(args.indexOf('--towns'), 2)[1].split(',').map(Number) : null;
if (!args.length) args.push('tot:370', 'inv7');
const broke = []; process.on('unhandledRejection', e => { broke.push([1, String(e.stack || e).split('\n').slice(0, 2).join(' ')]); });
const got = { grows: [], grass: [], close: [], differ: [], went: [] }, n = { towns: 0, docks: 0, weirs: 0, people: 0, machines: 0 };
for await (const { place, plan, counts, source, forest, G, show } of yards(args, { only })) {
    const home = counts[0];
    const slow = await show(0, true), fast = await show(3, true), w = fast.ctx.workshop; if (!w) { slow.close(); fast.close(); continue; } n.towns++;
    // ---- one town at every quality
    for (const kind of ['machine', 'person']) { const p = new Map(slow.items(kind).map(t => [t.id, t])), q = new Map(fast.items(kind).map(t => [t.id, t])); n[kind === 'machine' ? 'machines' : 'people'] += q.size; const lost = [...q.keys()].filter(i => !p.has(i)).length + [...p.keys()].filter(i => !q.has(i)).length, off = [...q].filter(([i, t]) => p.has(i) && Math.hypot(t.x - p.get(i).x, t.z - p.get(i).z) > .05).length; if (lost + off) got.differ.push([lost + off, `${place}: ${p.size} ${kind}s on a slow device, ${q.size} on a fast one, ${off} at another place`]); }
    // ---- everybody has a spot of their own
    { const L = fast.items('person'); for (let i = 0; i < L.length; i++) for (let j = 0; j < i; j++) { const d = Math.hypot(L[i].x - L[j].x, L[i].z - L[j].z); if (d < .5) got.close.push([.5 - d, `${place}: ${L[i].id} (${L[i].what}) and ${L[j].id} (${L[j].what}) are ${d.toFixed(2)} m apart`]); } }
    // ---- nothing grows in a dock or a weir: what the region's rule leaves standing there
    const clear = new Town.Cleared(plan), inside = []; for (const m of w.machines) if (m.dock) { n.docks++; inside.push([m.name, m.cx, m.cz, 14, (x, y) => { const u = x - m.x, v = y - m.z; return within(m.dock, m.c * u - m.s * v, m.s * u + m.c * v); }]); }
    for (const [kind, x, y, yaw, size, , cat, index] of plan.items) if (kind === 'weir' && counts[cat] > index) { n.weirs++; const c = Math.cos(yaw), t = Math.sin(yaw); inside.push(['weir', x, y, size / 2 + 3, (X, Y) => Math.abs(c * (X - x) - t * (Y - y)) < size / 2 && Math.abs(t * (X - x) + c * (Y - y)) < 2]); }
    for (const [what, X, Z, R, is] of inside) {
      let bare = 0, all = 0; for (let i = -R; i <= R; i += .7) for (let j = -R; j <= R; j += .7) if (is(X + i, Z + j) && w.site.water(X + i, Z + j).bank >= 1.2) { all++; if (!clear.at(X + i, Z + j, counts, 0, counts[0])) bare++; } if (bare) got.grass.push([bare / all, `${place}: grass may grow in ${Math.round(100 * bare / all)} % of ${what === 'weir' ? 'a weir' : 'the dock of machine ' + what}`]);
      const seen = new Set(); for (const [i, j] of [[-R, -R], [R, -R], [-R, R], [R, R]]) { const d = Town.at(plan, X + i, Z + j), f = faceCoords(...d), q = [f.f, ...[f.a, f.b].map(v => Math.min(511, Math.max(0, Math.floor((v + 1) * 256))))], key = q.join(); if (seen.has(key)) continue; seen.add(key); const t = await source.trees(q[0], 9, q[1], q[2]);
        for (let o = 0; o < t.n; o++) { const d = t.dir.subarray(o * 3, o * 3 + 3), [x, y] = Town.foot(plan, d); if (Math.abs(x - X) > R || Math.abs(y - Z) > R || !is(x, y) || G.sample(forest, ...d) / 255 < t.least[o]) continue; const l = Math.hypot(x, y), rad = plan.far[Math.round(home)], e = Math.min(1, Math.max(0, (l - rad * .75) / (rad * .75))); if (l < rad * 1.5 && hash(t.id[o] | 0, 77, 0) > .1 + .9 * e * e * (3 - 2 * e) || clear.at(x, y, counts, 1 + .24 * 7, counts[0])) continue; got.grows.push([1, `${place}: a tree in ${what === 'weir' ? 'a weir' : 'the dock of machine ' + what}, ${x.toFixed(0)} m east and ${(-y).toFixed(0)} m north of the seat`]); } }
    }
    slow.close(); fast.close();
    // ---- a change of quality takes nothing, watched for two seconds, on the first towns only
    if (n.towns % 9 === 1 || only) { const L = await show(1, false); for (let i = 0; i < 150; i++) await L.step(.02); const was = new Map(L.items('machine').concat(L.items('person').filter(t => !/:n/.test(t.id))).filter(t => t.alpha > .9).map(t => [t.id, t])); for (const q of [0, 2]) { L.ctx.opts.quality = q; L.bus.emit('quality', q); let worst = 0; for (let i = 0; i < 40; i++) { await L.step(.02); const is = new Map(!L.ctx.workshop ? [] : L.items('machine').concat(L.items('person')).map(t => [t.id, t])); let gone = 0; for (const [id, t] of was) { const o = is.get(id); if (!o || o.alpha < .9 && !/home/.test(o.what) || Math.hypot(o.x - t.x, o.z - t.z) > 6) gone++; } worst = Math.max(worst, gone); } if (worst > was.size * .03) got.went.push([worst, `${place}: ${worst} of ${was.size} machines and people go when the quality becomes ${q}`]); } L.close(); }
}
const say = (check, law, L, limit, unit, value) => { L.sort((a, b) => b[0] - a[0]); const v = value(L); return { check, law, value: +v.toFixed(3), limit, unit, note: L.length ? `${L.length} times; ${L.slice(0, 6).map(e => e[1]).join('; ')}` : `never, in ${JSON.stringify(n)}`, fail: !(v <= limit) }; }, count = L => L.length;
const findings = [say('nothing breaks', 9, broke, 0, 'errors', count), say('no tree in a dock or weir', 5, got.grows, 0, 'trees', count), say('no grass in a dock or weir', 5, got.grass, 0, 'docks and weirs', count), say('everybody has a spot of their own', 5, got.close, 0, 'pairs', count), say('one town at every quality', 1, got.differ, 0, 'differences', L => L.reduce((s, e) => s + e[0], 0)), say('a change of quality takes nothing', 1, got.went, 0, 'machines and people', L => L.reduce((s, e) => Math.max(s, e[0]), 0))];
for (const f of findings) console.log(`${f.fail ? 'FAIL' : 'ok  '} ${f.check}: ${f.value} ${f.unit}${f.fail ? `, ${f.note}` : ''}`); console.log(`looked at ${JSON.stringify(n)}`); process.exit(findings.some(f => f.fail) ? 1 : 0);
