// Node side of tests/test_web.py and of tools/build_web_sim.py --bench. Prints one line of JSON.
import fs from 'node:fs';
import path from 'node:path';
import { Machine } from '../viewer/sim/machine.js';
import { Recording } from '../viewer/sim/recording.js';

const [, , what, dir, ...rest] = process.argv;
const layout = JSON.parse(fs.readFileSync(path.join(dir, 'kindling.json')));
const bytes = fs.readFileSync(path.join(dir, 'kindling.wasm'));
const machine = () => Machine.load(bytes, layout);

if (what === 'bench') {
  const [seed, years] = rest.map(Number), m = await machine(), r = new Recording(m).create(seed);
  const each = [], t0 = performance.now(), c0 = process.cpuUsage();
  for (let i = 0; i < years * 52; i++) { const t = performance.now(); r.tick(); each.push(performance.now() - t); }
  const total = performance.now() - t0, c1 = process.cpuUsage(c0);
  each.sort((a, b) => a - b);
  await Promise.all([...r.closed, ...r.checkpoints].map(c => c.job));
  const s = r.stats(), n = x => x.toFixed(1);
  console.log(`Node ${process.version} on this machine, one thread, seed ${seed}, ${years} years:`);
  console.log(`  week with notes: mean ${n(total / each.length)} ms, median ${n(each[each.length >> 1])}, best ${n(each[0])}, slowest ${n(each.at(-1))}; create ${n(s.ms_create)} ms; frame ${n(s.ms_frame)} ms`);
  console.log(`  processor time per week ${n((c1.user + c1.system) / 1000 / each.length)} ms (the fairer number when other programs are running)`);
  console.log(`  ${r.summary.pop.at(-1)} people, ${r.summary.sites.at(-1)} settlements, ${r.summary.designs.at(-1)} designs, ${r.book.events.length} events, bad numbers ${r.bad}`);
  console.log(`  memory: ${n(s.wasm_MB)} MB module, ${(s.history_MB * 1024 / r.frames).toFixed(1)} KB a frame, ${(s.checkpoints_MB * 1024 / s.checkpoints).toFixed(0)} KB a checkpoint`);
}

// region bytes of notes and frames of a run, then what the JavaScript book made of them
if (what === 'dump') {
  const [out, seed, frames, act] = rest, m = await machine(), r = new Recording(m), log = [];
  const region = k => { const R = layout.regions[k]; return Buffer.from(m.buffer.slice(m.base + R.start, m.base + R.end)); };
  const notes = r.takeFrame.bind(r), look = m.x.look, step = m.x.step;
  m.x = { ...m.x, look: () => { look(); log.push(['look', region('notes')]); }, step: () => { step(); log.push(['step', region('notes')]); } };
  r.takeFrame = () => { notes(); log.push(['frame', region('frame')]); };
  // nobody may invent anything in so short a run, so slip two made-up machines and their events into the notes
  const invent = () => {
    const f = k => m.f('notes.' + k), v = ['part', 'orient', 'mat'].map(k => f('new.design.' + k)), n = f('n')[0];
    for (let r = 0; r < 2; r++) {
      f('new.id')[r] = 5 + r; f('new.step')[r] = m.step; f('new.maker_uid')[r] = 1; f('new.site_uid')[r] = 0;
      f('new.parent').set([r ? 5 : -1, -1], r * 2);
      for (let i = 0; i < 120; i++) { v[0][r * 120 + i] = i * 7 % 5; v[1][r * 120 + i] = i % 3; v[2][r * 120 + i] = i % 6; f('new.prof.omega')[r * 120 + i] = Math.sin(i + r) * 9; }
      for (let i = 0; i < 64; i++) f('new.prof.effect')[r * 64 + i] = Math.abs(Math.sin(i * 3 + r)) * (i % 8 === (r ? 4 : 2) ? r ? 4000 : 40 : 1);      // the second would melt most, but is too cool
      for (let i = 0; i < 8; i++) { f('new.prof.power')[r * 8 + i] = i === 2 ? 900.123 : 3.21; f('new.prof.temp')[r * 8 + i] = 20 + i / 3; }
      for (let i = 0; i < 48; i += 5) f('new.prof.mass')[r * 48 + i] = i * 1.2345;
      f('new.prof.life')[r] = 123.456; f('new.prof.crew')[r] = r; f('new.prof.burst')[r] = .00123456;
      const e = Math.min(n + r, 15);
      f('kind')[e] = layout.ev[r ? 'first_of_kind' : 'invention']; f('cell')[e] = 100; f('a')[e] = 5 + r; f('b')[e] = 1; f('mag')[e] = .625;
      f('n')[0] = e + 1;
    }
  };
  const quiet = m.x.step;
  m.x.step = () => { quiet(); if (m.step === 30) { invent(); log.at(-1)[1] = region('notes'); } };
  r.create(Number(seed));
  while (r.frames < Number(frames)) {
    r.tick();
    if (r.k === 0 && act && r.frames === 3) r.act(JSON.parse(act));
  }
  fs.writeFileSync(path.join(out, 'log.json'), JSON.stringify(log.map(x => [x[0], x[1].length])));
  fs.writeFileSync(path.join(out, 'log.bin'), Buffer.concat(log.map(x => x[1])));
  const tables = Object.fromEntries(['events', 'cast', 'sites', 'peoples', 'designs'].map(k => [k, r.book.table(k)]));
  fs.writeFileSync(path.join(out, 'book.json'), JSON.stringify({ ...tables, mats: r.book.mats, title: r.book.names.planet() }));
  fs.writeFileSync(path.join(out, 'world.bin'), region('w'));
  for (const name of ['chunk_00000.bin', 'land_00000.bin']) fs.writeFileSync(path.join(out, name), await r.file(name));
  // the land as it is now, in a file like the others
  const now = r.peek();
  r.land.push({ ...now, frame: 99999 });
  fs.writeFileSync(path.join(out, 'land_last.bin'), await r.file('land_99999.bin'));
  r.land.pop();
  fs.writeFileSync(path.join(out, 'manifest.json'), JSON.stringify(r.manifest()));
}

// one action after another, each from the same world
if (what === 'god') {
  const { applyAction } = await import('../viewer/sim/god.js');
  const [out] = rest, m = await machine(), w = fs.readFileSync(path.join(out, 'world.bin')), answers = [];
  m.x.grid();
  JSON.parse(fs.readFileSync(path.join(out, 'actions.json'))).forEach((a, i) => {
    m.w.set(w);
    m.x.lore();
    try { answers.push({ ok: applyAction(m, a) }); } catch (e) { answers.push({ error: e.message, kind: e.constructor.name }); }
    fs.writeFileSync(path.join(out, `god${i}.bin`), m.w);
  });
  fs.writeFileSync(path.join(out, 'answers.json'), JSON.stringify(answers));
}

// the plain words of viewer/sim/words.js for rows of materials, machines and actions
if (what === 'words') {
  const { describeMaterial, describeDesign, describeAction } = await import('../viewer/sim/words.js'), [file] = rest, q = JSON.parse(fs.readFileSync(file));
  console.log(JSON.stringify({ mats: q.mats.map(p => describeMaterial(p, layout.names.props)), designs: q.designs.map(d => describeDesign(d.part, d, layout)), acts: q.acts.map(describeAction) }));
}

// a book fed by hand with places and peoples whose first names are the same
if (what === 'names') {
  const { Book } = await import('../viewer/sim/book.js'), q = JSON.parse(rest[0]), W = 6;
  const b = new Book({ layout, f: () => q.xyz }, q.seed);
  for (const [uid, cell, step] of q.sites) b.addSite(uid, cell, step, q.folk);
  const name = u => b.sites.get(u).name, out = { sites: q.sites.map(s => name(s[0])) };
  b.present = new Set(q.sites.map(s => s[0]));
  out.near = q.weeks.map(w => b.near(q.cell, w));
  b.sites.get(q.sites[0][0]).ended_step = 9;
  b.sites.delete(q.sites[1][0]);
  b.addSite(q.sites[1][0], 5, 10, q.folk);
  out.after = name(q.sites[1][0]);
  q.roots.forEach((r, i) => b.allegiance(Float32Array.from([i, 0, 50, q.folk, r, r]), 1, W, 13 * i));
  out.peoples = q.roots.map(r => b.peoples.get(r).name);
  console.log(JSON.stringify(out));
}

// the same history twice, back in time, and on again
if (what === 'again') {
  const assert = (await import('node:assert')).strict, [seed] = rest.map(Number);
  const run = (r, n) => { while (r.frames < n) r.tick(); };
  const a = new Recording(await machine(), { everyFrames: 2 }).create(seed), b = new Recording(await machine(), { everyFrames: 3 }).create(seed);
  run(a, 6); run(b, 6);
  assert.deepEqual(a.digests, b.digests);
  assert.deepEqual(a.m.save(), b.m.save());
  const full = a.digests.slice(), events = JSON.stringify(a.book.events), cast = JSON.stringify(a.book.table('cast')), sites = JSON.stringify(a.book.table('sites'));
  await a.rewind(2);
  assert.equal(a.frames, 3); assert.equal(a.m.step, 26);
  run(a, 6);
  assert.deepEqual(a.digests, full);
  assert.equal(JSON.stringify(a.book.events), events);
  assert.equal(JSON.stringify(a.book.table('sites')), sites);
  assert.equal(JSON.stringify(a.book.table('cast')), cast);
  // another past: an action, then the same action again through a rewind across it
  await a.rewind(3);
  a.act({ type: 'meteor', cell: 1000, amount: 800 });
  run(a, 6);
  assert.notDeepEqual(a.digests, full);
  const alt = a.digests.slice();
  await a.rewind(4);
  run(a, 6);
  assert.deepEqual(a.digests, alt);
  assert.equal(a.book.events.filter(e => e.kind === 'god_act').length, 1);
  assert.throws(() => a.act({ type: 'plague', cell: 1e9 }), /cells run from/);
  const chunk = await a.file('chunk_00000.bin');
  assert.ok(chunk[0] === 0x1f && a.peek().step === a.m.step);
  assert.equal(await a.file('nothing.bin'), null);
  console.log(JSON.stringify({ frames: a.frames, events: a.book.events.length }));
}
