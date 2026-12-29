// A planet that grows in the browser. For the form see flaws-ui.js.
/** The graphics chip drops the page: the grown planet goes on, only the picture is made anew. Android does this whenever another app wants the memory. */
async function lost(B, R, { C }) {
  const now = () => B.page.evaluate(() => { const { data } = window.__kindling.ctx, m = data.manifest; return { n: m.frames ?? m.n_frames ?? data.frames, sim: data.simState?.frame, step: data.simState?.step, seed: m.seed, people: data.sites?.length ?? Object.keys(data.sites || {}).length }; });
  await B.page.evaluate(() => { window.__was = window.__kindling.app; window.__kindling.ctx.data.send({ pause: true }); }); await B.page.waitForTimeout(4000); const a = await now();
  const told = await B.page.evaluate(async () => { const { ctx } = window.__kindling; let n = 0; const off = ctx.bus.on('data', () => n++); await new Promise(ok => setTimeout(ok, 6000)); off?.(); return n; });
  R.add(C.F('a planet at rest tells nothing new', 0, told, 0, 'times', `'data' ${told} times in 6 s with the simulation held`), 'a grown planet, held');
  await B.page.evaluate(() => { window.__kindling.ctx.renderer.forceContextLoss(); });
  await B.page.waitForFunction(() => window.__kindling?.app && window.__kindling.app !== window.__was && window.__kindling.ctx?.app === window.__kindling.app && window.__kindling.ctx.data?.manifest && window.__kindling.ctx.data.S, null, { timeout: 150000 }).catch(() => {}); await B.page.waitForTimeout(3000);
  const b = await now().catch(e => ({ step: -1, error: String(e).slice(0, 120) })), same = await B.page.evaluate(() => window.__kindling.app !== window.__was);
  R.add(C.F('a lost picture does not lose the planet', 0, same && b.step >= a.step && b.seed === a.seed && b.people >= a.people ? 0 : 1, 0, 'planets lost', `before ${JSON.stringify(a)}, after ${JSON.stringify(b)}`), 'a grown planet');
  const e = B.errors.splice(0).filter(x => !/graphics chip|CONTEXT_LOST|context lost/i.test(x)); B.errors.push(...e);          // it says so aloud, and should
}
module.exports = { jobs: [{ name: 'lost picture', rec: 'sim:', run: lost, full: true }] };
