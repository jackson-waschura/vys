// The camera under thousands of made-up gestures, in Node, with real pointer events on a stand-in for the canvas.
//   node tests/viewer_camera.mjs [gestures per check] [seed]
// What must hold: held ground stays under the finger; no place on the planet is special (a planet turned any way round
// gives the same picture); a gesture taken back ends where it began; nothing leaps, whirls or becomes undefined.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const listeners = {};
globalThis.window = { addEventListener: (k, f) => { (listeners[k] ||= []).push(f); }, removeEventListener() {} };
globalThis.document = { body: {} };
const file = f => new URL('../viewer/' + f, import.meta.url), three = file('vendor/three.module.js').href, THREE = await import(three);
// the page's import map says where three.js is; Node has none
const { CameraRig } = await import('data:text/javascript;base64,' + Buffer.from(readFileSync(file('js/camera.js'), 'utf8').replace("'three'", `'${three}'`).replace("'./grid.js'", `'${file('js/grid.js').href}'`)).toString('base64'));
const N = +process.argv[2] || 1500, DEG = Math.PI / 180, W = 412, H = 915, KM = 1 / 300, V = (x, y, z) => new THREE.Vector3(x, y, z);
let seed = +process.argv[3] || 7;
const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const between = (a, b) => a + (b - a) * rnd(), pick = a => a[Math.floor(rnd() * a.length)];
const anyDir = () => { const v = V(between(-1, 1), between(-1, 1), between(-1, 1)); return v.lengthSq() < .01 ? V(0, 0, 1) : v.normalize(); };
/** Half of all starts are at or within a few view widths of a pole. */
const start = km => { const k = rnd(); if (k > .5) return anyDir(); const p = V(0, 0, pick([1, -1])); return k < .1 ? p : p.addScaledVector(anyDir(), Math.min(1, km * KM) * between(0, 1.5)).normalize(); };
const height = () => Math.exp(between(Math.log(.02), Math.log(2500)));

/** A planet with hills up to 3 km (drawn), smooth at every scale; `turned` is the same planet the other way round. */
const planet = (hills = 1, turned = null) => { const u = V(), back = turned?.clone().invert(); return { radius(v) { u.copy(v); if (back) u.applyQuaternion(back);
  return 1 + hills * KM * Math.max(0, .7 * Math.sin(u.x * 9 + 1) * Math.cos(u.y * 11) + .5 * Math.sin(u.z * 40 + u.x * 31) + .12 * Math.sin(u.y * 300 + u.z * 210) + .02 * Math.sin(u.x * 2500 + u.z * 1900)); } }; };
const smoothBall = { radius: () => 1 };
function rigOn(surface) {
  const on = {}, dom = { style: {}, addEventListener: (k, f) => { on[k] = f; }, removeEventListener() {}, getBoundingClientRect: () => ({ left: 0, top: 0 }), setPointerCapture() {} };
  const rig = new CameraRig(new THREE.PerspectiveCamera(), surface, dom, { emit: (k, v) => { rig.said = [k, v]; } });
  let t = 1000; rig.now = () => t;
  rig.resize(W, H);
  const send = (k, id, x, y, more) => on['pointer' + k]({ pointerId: id, clientX: x, clientY: y, pointerType: 'touch', button: 0, ...more });
  rig.sim = { down: (x, y, id = 1, m) => send('down', id, x, y, m), move: (x, y, id = 1, m) => send('move', id, x, y, m), up: (x, y, id = 1, m) => send('up', id, x, y, m), wheel: (d, x, y) => on.wheel({ preventDefault() {}, deltaY: d, clientX: x, clientY: y, deltaMode: 0 }),
    frame(dt = 1 / 60, n = 1) { while (n--) { t += dt * 1000; rig.update(dt); } }, pass: ms => { t += ms; } };
  return rig;
}
const pixel = (rig, dir, r) => { const v = dir.clone().multiplyScalar(r).sub(rig.eye), z = -v.dot(rig.back), t = Math.tan(rig.fov / 2 * DEG) * z; return [(v.dot(rig.right) / (t * W / H) + 1) / 2 * W + rig.shift.x, (1 - v.dot(rig.up) / t) / 2 * H + rig.shift.y]; };
const frame = rig => [rig.right, rig.up, rig.back, rig.eye].map(v => v.clone());
/** Degrees between two views. */
const apart = (a, b) => Math.max(...[0, 1, 2].map(i => 2 * Math.asin(Math.min(1, a[i].distanceTo(b[i]) / 2)))) / DEG;
const sane = (rig, what) => {
  for (const v of [rig.eye, rig.right, rig.up, rig.back, rig.focus, rig.fwd]) assert.ok(Number.isFinite(v.x + v.y + v.z), `${what}: a number is missing`);
  for (const [a, b] of [[rig.right, rig.up], [rig.up, rig.back], [rig.back, rig.right], [rig.fwd, rig.focus]]) assert.ok(Math.abs(a.dot(b)) < 1e-9, `${what}: axes are not square`);
  for (const v of [rig.right, rig.up, rig.back, rig.fwd]) assert.ok(Math.abs(v.length() - 1) < 1e-9, `${what}: an axis has no length`);
  assert.ok(rig.eye.length() > rig.surface.radius(rig.eye.clone().normalize()), `${what}: the camera is in a hill`);
  assert.ok(Number.isFinite(rig.heading), `${what}: no heading`);
};
/** A wandering finger: n places, a few pixels to a few tens apart. */
const wander = (n = 12, x = between(60, W - 60), y = between(150, H - 200)) => { const p = [[x, y]], a = between(0, 6.3); let b = a; const l = between(2, 40); x += 10 * Math.cos(b); y += 10 * Math.sin(b); p.push([x, y]); for (let i = 0; i < n; i++) { b += between(-.6, .6); x = Math.min(W - 5, Math.max(5, x + l * Math.cos(b))); y = Math.min(H - 5, Math.max(5, y + l * Math.sin(b))); p.push([x, y]); } return p; };
const say = (what, x) => console.log(`${what.padEnd(62)}${x}`);

// ---- one finger ----
{
  let worst = 0, held = 0, events = 0, back = 0, leap = 0, slipped = 0, bend = 0; const hilly = [];
  for (let i = 0; i < N; i++) {
    const km = height(), flat = i % 3 === 0, rig = rigOn(flat ? smoothBall : planet()); rig.jump({ dir: start(km), height_km: km, heading: between(-3, 3), tilt: rnd() < .4 ? between(0, 80) * DEG : undefined }); rig.sim.frame(1 / 60, 3);
    const path = wander(), tilt = Math.cos(rig.tilt()), [p0] = path; rig.sim.down(...p0); let was = frame(rig), last = p0, H0 = null, lift = rig.lift, ground = rig.ground, bow = rig.bow || 0;
    const step = q => {
      rig.sim.move(...q); if (rnd() < .7) rig.sim.frame(); events++; sane(rig, 'drag');
      if (rig.hold) { if (rig.hold === H0) { const [x, y] = pixel(rig, H0.dir, H0.r); worst = Math.max(worst, Math.hypot(x - q[0], y - q[1])); held++; } } else slipped++;
      // no leap: the view turns by no more than the steepest ground that can be held asks for
      const now = frame(rig), px = Math.hypot(q[0] - last[0], q[1] - last[1]) + .01, most = px * rig.per() / DEG / tilt * 9 + .02 + 2 * Math.abs(rig.lift - lift) / rig.dist / DEG + 9 * Math.abs(rig.ground - ground) / DEG + 2 * Math.abs(rig.bow - bow) / DEG; bend = Math.max(bend, Math.abs(rig.bow - bow) / DEG / px); lift = rig.lift; ground = rig.ground; bow = rig.bow; leap = Math.max(leap, apart(was, now) / most); was = now; last = q;
    };
    rig.sim.move(...path[1]); H0 = rig.hold; lift = rig.lift; bow = rig.bow; was = frame(rig); last = path[1];
    for (const q of path.slice(2)) step(q);
    const first = rig.hold === H0 && H0;
    if (first) {                                                // and back the way it came, to where the ground was taken hold of
      const [a, b] = path, p = [a[0] + (b[0] - a[0]) * .9, a[1] + (b[1] - a[1]) * .9]; const f = first.f.clone(), w = first.w.clone();
      for (const q of path.slice(1, -1).reverse()) step(q); step(p); rig.sim.frame(1 / 60, 90); if (rig.hold === H0) { const e = Math.max(rig.focus.distanceTo(f) / rig.per(), rig.fwd.distanceTo(w) / DEG); if (flat) back = Math.max(back, e); else hilly.push(e); }
    }
    rig.sim.up(...last); rig.sim.frame(1 / 60, 5); sane(rig, 'roll on');
  }
  say(`one finger, ${events} moves, held in ${held}, on the rim or sky in ${slipped}`, '');
  say('  held ground is off the finger by at most', `${worst.toExponential(1)} px`);
  say('  there and back again misses by at most', `${back.toExponential(1)} px or degrees`); hilly.sort((a, b) => a - b);
  say('  the same over hills: half of them, 95 %, all', [.5, .95, .9999].map(q => hilly[Math.floor(q * hilly.length)].toPrecision(2)).join(', '));
  say('  largest turn in one step, of what the finger may ask', leap.toFixed(2)); say('  hills in the way change the tilt by at most', bend.toFixed(2) + ' degrees a pixel');
  assert.ok(worst < .5); assert.ok(back < .001); assert.ok(hilly[Math.floor(hilly.length * .95)] < 1); assert.ok(leap < 1); assert.ok(held > events * .5);
}

// ---- every gesture, on the same planet turned round, so that the start is at a pole, beside it, or anywhere ----
{
  const gestures = {
    drag(s, G) { s.down(...G.p[0]); for (const q of G.p) { s.move(...q); s.frame(); } s.up(...G.p.at(-1)); s.frame(1 / 60, 20); },
    pinch(s, G) { const [x, y] = G.p[0]; let [a, b] = G.two; s.down(x - 50, y, 1); s.down(x + 50, y + 10, 2); G.p.forEach(([X, Y], i) => { const k = i / G.p.length, r = 50 * Math.exp(a * k), t = b * k; s.move(X - r * Math.cos(t), Y - r * Math.sin(t), 1); s.move(X + r * Math.cos(t), Y + r * Math.sin(t), 2); s.frame(); }); s.up(0, 0, 1); s.move(G.p[1][0], G.p[1][1], 2); s.up(0, 0, 2); s.frame(1 / 60, 8); },
    tilt(s, G) { const d = G.two[0] * 60; s.down(150, 400, 1); s.down(250, 410, 2); for (let i = 1; i < 12; i++) { s.move(150, 400 + d * i / 3, 1); s.move(250, 410 + d * i / 3, 2); s.frame(); } s.up(0, 0, 2); s.up(0, 0, 1); s.frame(1 / 60, 4); },
    turn(s, G) { const m = { pointerType: 'mouse', button: 2 }; s.down(200, 400, 1, m); for (const q of G.p) { s.move(...q, 1, m); s.frame(); } s.up(...G.p.at(-1), 1, m); },
    wheel(s, G) { for (const q of G.p) { s.wheel(G.two[0] * 200, ...G.p[0]); s.frame(1 / 60, 2); } s.frame(1 / 60, 10); },
    tapzoom(s, G) { const q = G.p[0]; s.down(...q); s.up(...q); s.pass(100); s.down(...q); if (G.two[1] > 0) for (let i = 1; i < 9; i++) { s.move(q[0], q[1] + G.two[0] * 15 * i); s.frame(); } s.up(...q); s.frame(1 / 60, 20); },
    keys(s, G, rig) { for (const k of G.keys) { rig.keys.add(k); s.frame(1 / 60, 9); if (rnd() < 0) rig.keys.clear(); } rig.keys.clear(); s.frame(); } };
  const KEYS = ['ArrowRight', 'KeyW', 'KeyS', 'KeyA', 'KeyQ', 'KeyE', 'KeyR', 'KeyF', 'KeyZ', 'KeyX'];
  let worst = 0, name = ''; const seen = {};
  for (let i = 0; i < N; i++) {
    const km = height(), dir = anyDir(), G = { p: wander(), two: [between(-1.2, 1.2), between(-1.5, 1.5)], keys: [pick(KEYS), pick(KEYS), pick(KEYS)] }, list = [pick(Object.keys(gestures)), pick(Object.keys(gestures))];
    const R = new THREE.Quaternion().setFromUnitVectors(dir, start(km)).premultiply(new THREE.Quaternion().setFromAxisAngle(anyDir(), i % 3 ? 0 : 1e-5 * rnd())), A = rigOn(planet()), B = rigOn(planet(1, R));
    A.jump({ dir, height_km: km, heading: between(-3, 3) }); A.meant = true;
    B.jump({ dir: dir.clone().applyQuaternion(R), height_km: km }); B.fwd.copy(A.fwd).applyQuaternion(R); B.square(); B.meant = true;
    for (const r of [A, B]) r.calm = false;
    let big = 0; const before = frame(A);
    for (const g of list) { gestures[g](A.sim, G, A); gestures[g](B.sim, G, B); seen[g] = (seen[g] || 0) + 1; }
    sane(A, list.join()); sane(B, list.join());
    const a = frame(A), b = frame(B), off = Math.max(apart(a.map(v => v.applyQuaternion(R)), b) * DEG / A.per() * A.dist, a[3].distanceTo(b[3]) / A.per()); big = apart(before, a);
    if (off > worst) { worst = off; name = `${list} at ${km.toPrecision(3)} km`; }
  }
  say(`the same planet turned round, gestures ${JSON.stringify(seen)}`, '');
  say('  the pictures differ by at most', `${worst.toExponential(1)} px (${name})`);
  assert.ok(worst < .05);
}

// ---- the ground a finger moves, pole against equator ----
{
  const rate = (dir, km, heading) => { const rig = rigOn(smoothBall); rig.jump({ dir, height_km: km, heading }); rig.sim.frame(); const [x, y] = [W / 2, 450]; rig.sim.down(x, y); rig.sim.move(x + 9, y); rig.sim.frame(); const a = frame(rig); rig.sim.move(x + 49, y + 30); rig.sim.frame(); return apart(a, frame(rig)); };
  let most = 0;
  for (const km of [900, 60, 5, .5, .05]) { const at = [V(1, 0, 0), V(0, 0, 1), V(0, 0, -1), V(1e-7, 0, 1).normalize(), V(.02, .01, 1).normalize(), V(.5, .5, .7).normalize()].map(d => rate(d, km, 1)); most = Math.max(most, Math.max(...at) / Math.min(...at) - 1); }
  say('turn per finger pixel, pole against equator, differs by', most.toExponential(1)); assert.ok(most < 1e-6);
}

// ---- straight over the pole and on ----
for (const km of [900, 60, 5, .5]) {
  const rig = rigOn(smoothBall); rig.jump({ dir: V(Math.min(.9, km * KM), 0, 1), height_km: km }); rig.sim.frame(); let near = 9, most = 0, least = 9, n = 0;
  for (let k = 0; k < 12; k++) { rig.sim.down(210, 300); rig.sim.move(211, 309); rig.sim.frame(); for (let y = 320; y <= 600; y += 10) { const f = rig.focus.clone(); rig.sim.move(210, y); rig.sim.frame(); const d = f.distanceTo(rig.focus); most = Math.max(most, d); least = Math.min(least, d); near = Math.min(near, Math.hypot(rig.focus.x, rig.focus.y)); n++; } rig.sim.pass(200); rig.sim.up(210, 600); }
  sane(rig, 'over the pole'); say(`  over the pole at ${km} km, passing it by ${(near * 300).toPrecision(2)} km, quickest step / slowest `, (most / least).toFixed(2)); assert.ok(most / least < (km > 100 ? 3 : 2));
}

// ---- two fingers: the ground between them stays, zoom and twist follow, back again ends where it began ----
{
  let off = 0, back = 0, scale = 0, twist = 0, tried = 0;
  for (let i = 0; i < N / 3; i++) {
    const km = between(0, 1) < .5 ? between(100, 900) : between(.1, 60), rig = rigOn(planet(.3)); rig.jump({ dir: start(km), height_km: km, heading: 1 }); rig.sim.frame(1 / 60, 2); const s = rig.sim;
    const x = between(150, 260), y = between(350, 500), z = between(-.8, .8), t = between(-1.6, 1.6), dx = between(-60, 60), dy = between(-60, 60), at = k => { const r = 60 * Math.exp(z * k), a = .4 + t * k, X = x + dx * k, Y = y + dy * k; s.move(X - r * Math.cos(a), Y - r * Math.sin(a), 1); s.move(X + r * Math.cos(a), Y + r * Math.sin(a), 2); s.frame(); return [X, Y]; };
    if (Math.hypot(dx, dy) < 16) continue;                      // too little to tell a pinch from two resting fingers
    s.down(x - 60 * Math.cos(.4), y - 60 * Math.sin(.4), 1); s.down(x + 60 * Math.cos(.4), y + 60 * Math.sin(.4), 2);
    for (let k = 0; k <= 1; k += .05) at(k); const [X, Y] = at(1), Ho = rig.hold, d0 = rig.dist, f0 = rig.focus.clone(), w0 = rig.fwd.clone();
    if (!Ho || rig.hold !== Ho) continue; tried++; { const [u, v] = pixel(rig, Ho.dir, Ho.r); off = Math.max(off, Math.hypot(u - X, v - Y)); }
    for (let k = 1; k >= .5; k -= .05) at(k); for (let k = .5; k <= 1; k += .05) at(k); at(1); s.frame(1 / 60, 60); sane(rig, 'pinch');
    if (rig.hold === Ho && d0 < rig.maxDist() * .8) { back = Math.max(back, rig.focus.distanceTo(f0) / rig.per(), rig.fwd.distanceTo(w0) / DEG); scale = Math.max(scale, Math.abs(rig.dist / d0 - 1)); }
  }
  say(`two fingers, ${tried} times: ground between them is off by at most `, `${off.toExponential(1)} px`); say('  apart, together and apart again: misses by', `${back.toExponential(1)} px or degrees, ${scale.toExponential(1)} of the distance`);
  assert.ok(off < .5); assert.ok(back < .001); assert.ok(scale < 1e-6);
  // a twist turns the picture by the same angle, the same way
  const rig = rigOn(smoothBall); rig.jump({ dir: V(0, 0, 1), height_km: 200, tilt: 0 }); rig.sim.frame(); const s = rig.sim, w = rig.fwd.clone(); s.down(146, 457, 1); s.down(266, 457, 2);
  for (let a = 0; a <= 1.0001; a += .05) { s.move(206 - 60 * Math.cos(a), 457 - 60 * Math.sin(a), 1); s.move(206 + 60 * Math.cos(a), 457 + 60 * Math.sin(a), 2); s.frame(); }
  twist = Math.atan2(V().crossVectors(w, rig.fwd).dot(rig.focus), w.dot(rig.fwd)); say('  fingers twist 57 degrees less the first dozen, the view turns', `${(twist / DEG).toFixed(1)}`); assert.ok(twist > .7 && twist < 1.01);
}

// ---- pressing without moving, stray fingers, a third finger ----
{
  let leap = 0;
  for (let i = 0; i < N / 3; i++) {
    const rig = rigOn(planet()), km = height(), s = rig.sim, P = new Map(); rig.jump({ dir: start(km), height_km: km }); s.frame(1 / 60, 2);
    for (let k = 0; k < 40; k++) {
      const was = frame(rig), d0 = rig.dist, id = 1 + Math.floor(rnd() * 3); let px = 1;
      if (!P.has(id)) { P.set(id, [between(10, 400), between(10, 900)]); rig.spin.set(0, 0, 0); s.down(...P.get(id), id); }
      else if (rnd() < .3) { s.up(...P.get(id), id); P.delete(id); rig.spin.set(0, 0, 0); }
      else { const q = P.get(id), a = between(0, 6.3), l = between(0, 12); px += l; q[0] += l * Math.cos(a); q[1] += l * Math.sin(a); s.move(...q, id); }
      sane(rig, 'fumbling'); const now = frame(rig), turn = apart(was, now), z = Math.abs(Math.log(rig.dist / d0));
      leap = Math.max(leap, (turn * DEG) / ((px + 9) * rig.per() / Math.cos(rig.tilt()) * 9 + px * .06 + z * 9 + 1e-6)); s.frame();
    }
  }
  say('three fumbling fingers: largest turn, of what they may ask', leap.toFixed(2)); assert.ok(leap < 1);
}

// ---- flights, jumps ----
{
  let worst = 0, end = 0, up = 0, n = 0, twirl = 0;
  for (let i = 0; i < N / 3; i++) {
    const rig = rigOn(planet()), km = height(), k2 = height(); let to = start(k2); rig.jump({ dir: start(km), height_km: km, heading: between(-3, 3) }); rig.sim.frame(); const from = rig.focus.clone(); if (i % 9 === 0) to = from.clone().negate(); if (i % 9 === 1) to = from.clone();
    const heading = rnd() < .2 ? between(-3, 3) : undefined; let ok; const long = from.distanceTo(to) > 1; rig.flyTo({ dir: to.clone(), height_km: k2, heading }).then(v => { ok = v; }); let was = frame(rig), f = rig.focus.clone(), w = rig.fwd.clone(), t = 0;
    const dist = rig.dist;
    while (rig.flight && t++ < 900) {
      rig.sim.frame(); sane(rig, 'flight'); const now = frame(rig); worst = Math.max(worst, apart(was, now)); was = now;
      // how fast the view turns about its own middle, apart from the trip itself
      const c = w.clone(); rig.align(f, rig.focus, c); twirl = Math.max(twirl, Math.asin(Math.min(1, V().crossVectors(c, rig.fwd).length())) * 60 / DEG); f = rig.focus.clone(); w = rig.fwd.clone();
    }
    await null; assert.equal(ok, true); end = Math.max(end, rig.focus.distanceTo(to.normalize())); if (heading !== undefined) end = Math.max(end, Math.abs(Math.sin(rig.heading - heading)) * (Math.hypot(to.x, to.y) > 1e-5)); else if (long && Math.abs(to.z) < .97) { n++; up += Math.abs(rig.heading) < 1e-6; }
  }
  say('flights: arrive within', `${end.toExponential(1)}; quickest step ${worst.toFixed(1)} degrees, quickest swivel ${twirl.toFixed(0)} degrees a second; north up after ${up} of ${n} long ones`);
  assert.ok(end < 1e-6); assert.ok(worst < 8); assert.ok(twirl < 220);
  for (const h of [-3, -.5, 0, 2]) for (const d of [V(1, 0, 0), V(0, 0, 1), V(0, 0, -1), V(1e-4, 0, 1), V(.3, -.4, .5)]) { const rig = rigOn(smoothBall); rig.jump({ dir: d.clone(), height_km: 5, heading: h }); rig.sim.frame(); assert.ok(Math.abs(rig.heading - h) < 1e-6, 'a heading comes back as it was given'); }
}

// ---- the whole planet rights itself, gently, away from the poles, and never against a finger ----
{
  const lean = (z, how) => { const rig = rigOn(smoothBall); rig.jump({ dir: V(Math.sqrt(1 - z * z), 0, z), height_km: 1e4, heading: .9 }); rig.sim.frame(); how(rig); let fast = 0, h = rig.heading; const f = rig.focus.clone(); rig.sim.frame(1 / 60, 40); assert.ok(Math.abs(rig.heading - h) < 1e-6, 'it waits'); for (let i = 0; i < 600; i++) { h = rig.heading; rig.sim.frame(); fast = Math.max(fast, Math.abs(rig.heading - h) * 60 / DEG); } assert.ok(rig.focus.distanceTo(f) < 1e-9); return [rig.heading / DEG, fast]; };
  const touch = r => { r.sim.down(200, 400); r.sim.move(200, 420); r.sim.move(200, 410); r.sim.pass(300); r.sim.up(200, 410); };
  const [a, fast] = lean(.4, touch), [b] = lean(.96, touch), [c] = lean(.4, r => { r.keys.add('KeyE'); r.sim.frame(); r.keys.clear(); }), [d] = lean(.4, () => {}), [e] = lean(.4, r => { r.sim.down(200, 400); r.sim.move(200, 420); });
  say('left alone after a roll, 52 degrees of lean become', `${a.toFixed(1)} (at most ${fast.toFixed(0)} a second); near the pole ${b.toFixed(1)}; turned on purpose ${c.toFixed(1)}; shown by a link ${d.toFixed(1)}; finger down ${e.toFixed(1)}`);
  assert.ok(Math.abs(a) < 1 && fast < 25); for (const x of [b, c, d]) assert.ok(x > 50); assert.ok(Math.abs(e) > 40);
}

// ---- somebody else moves the focus (a followed person), over the pole too; small steps close up do not shake ----
{
  const rig = rigOn(smoothBall); rig.jump({ dir: V(.05, 0, 1), height_km: 3 }); rig.sim.frame(); let most = 0;
  for (let i = 0; i < 300; i++) { const w = rig.fwd.clone(), f = rig.focus.clone(); rig.focus.x -= .0003; rig.focus.y += 1e-6; rig.focus.normalize(); rig.sim.frame(); sane(rig, 'follow'); most = Math.max(most, rig.fwd.distanceTo(w) / f.distanceTo(rig.focus)); }
  assert.ok(most < 1.01, 'following over the pole does not whirl');
  let shake = 0; for (const d of [V(0, 0, 1), V(.6, .3, .2)]) { const r = rigOn(planet()); r.jump({ dir: d, height_km: .013 }); r.sim.frame(1 / 60, 60); r.sim.down(200, 400); r.sim.move(200, 409.01); for (let i = 0; i < 400; i++) { r.sim.move(200 + i * .25, 409.01); r.sim.frame(); if (r.hold) { const [x, y] = pixel(r, r.hold.dir, r.hold.r); shake = Math.max(shake, Math.abs(x - 200 - i * .25), Math.abs(y - 409.01)); } } }
  say('13 m up, ground under a slow finger shakes by at most', `${shake.toExponential(1)} px`); assert.ok(shake < .01);
}
console.log('ok');
