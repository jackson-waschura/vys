// One camera from the whole planet to a workshop bench.
//
// The camera looks at a point on the ground (`focus`) from `dist` world units away, tilted by an angle that grows on the
// way down. Which way is ahead on the screen is a direction along the ground (`fwd`) that travels with the focus, so no
// place on the planet is special and the poles are ground like any other. North is only worked out for those who ask
// (`heading`, for a compass).
//
// A gesture takes hold of the ground: its first moment is remembered (`hold`), and every later moment is worked out from
// that one, not from the step before. So the held point stays under the finger, a gesture taken back ends where it began,
// and nothing adds up. Rays that graze the ground (the last degrees below the horizon, the rim of the globe) and the sky
// cannot be held; there the finger rolls the planet at the pace of the middle of the picture.
//
// North comes back when asked (`north()`, the compass), at the end of a long flight if that takes no twirl, and by itself
// only on the whole planet with no finger on it: the globe rights itself slowly, unless somebody turned it on purpose,
// went over a pole, or is looking at one.
//
// All maths is in doubles; see "Precision" in app.js for what layers must do.
import * as THREE from 'three';
import { RADIUS_KM } from './grid.js';

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const KM = 1 / RADIUS_KM;
const FAR_KM = 900, NEAR_KM = .005;              // heights where zoom is 0 and 1
const DEG = Math.PI / 180, STEEP = 84 * DEG;
const GRAZE = 8;                                 // ground that moves this many times faster than the middle cannot be held
const LONG = 1.6;                                // flights longer than this many views may turn north up
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const lerp = (a, b, x) => a + (b - a) * x;
/** 0 to 1 with a soft start and stop and an even pace between, so that the middle of a long flight is no blur. */
const even = x => { const r = .36, f = t => r * t * t * t * (1 - t / 2); return x < r ? f(x / r) / (1 - r) : x > 1 - r ? 1 - f((1 - x) / r) / (1 - r) : (x - r / 2) / (1 - r); };
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
export const zoomOf = km => clamp(Math.log(FAR_KM / km) / Math.log(FAR_KM / NEAR_KM), 0, 1);

/** East along the ground at `dir`. On the very pole, where there is none, always the same choice. */
export function eastAt(dir, out) {
  out.set(-dir.y, dir.x, 0);
  return out.lengthSq() < 1e-12 ? out.set(0, 1, 0) : out.normalize();
}

/** Turn each vector in `list` by the angle whose sine and cosine are s and c, about the unit vector k. */
const kv = V();
function spinAll(k, s, c, ...list) {
  const vers = c > 0 ? s * s / (1 + c) : 1 - c;  // full precision for the tiny angles of a close-up
  for (const v of list) { const kd = k.dot(v); kv.crossVectors(k, v); v.multiplyScalar(1 - vers).addScaledVector(kv, s).addScaledVector(k, kd * vers); }
}

export class CameraRig {
  /** surface.radius(vec3) -> world radius of the ground in that direction */
  constructor(camera, surface, dom, bus) {
    Object.assign(this, { camera, surface, dom, bus });
    this.focus = V(1, 0, .35).normalize();       // others may move it: `fwd` follows by itself
    this.fwd = V(0, 0, 1);                       // up the screen, along the ground
    this.at = this.focus.clone();                // where `fwd` belongs to
    this.tiltOffset = 0;
    this.dist = 3; this.goal = 3;
    this.wide = true; this.wideAt = 0;          // showing the whole planet, whatever distance that takes
    this.ground = 1; this.lift = 0; this.need = 0;
    this.bow = 0;                                // how far hills between the eye and the focus make it look down more steeply
    this.height_km = 900; this.zoom = 0;
    this.eye = V(); this.eyeDir = V();
    this.right = V(); this.up = V(); this.back = V();
    this.spin = V();                             // inertia: rotation vector, radians per second
    this.keys = new Set();
    this.pointers = new Map();
    this.inset = { left: 0, right: 0, top: 0, bottom: 0 };       // px covered by panels; the planet centres in the rest
    this.shift = { x: 0, y: 0 };
    this.w = 1; this.h = 1;
    this.tool = null;                            // see app.js: a god tool may take over pointer input
    this.moved = true;
    this.enabled = true;
    this.hold = null; this.last = { x: 0, y: 0 }; this.trail = [];
    this.lean = 0; this.meant = false;           // seconds the globe has waited to right itself (-1 below, -2 put there: leave it); turned on purpose
    this.calm = typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;
    this._t = Array.from({ length: 16 }, V);
    this._m = new THREE.Matrix4();
    this.square();
    this.listen();
  }
  now() { return performance.now(); }

  resize(w, h) {
    this.w = w; this.h = h;
    const far = this.maxDist();
    if (this.goal > far || this.wide) this.goal = this.dist = far;
  }
  fovAt(zoom) { return 30 + 20 * smooth(.2, .9, zoom); }
  /** Distance at which the whole planet fits what the panels leave free. */
  maxDist() {
    const free = Math.min(this.h - this.inset.top - this.inset.bottom, this.w - this.inset.left - this.inset.right);
    const t = Math.tan(this.fovAt(0) / 2 * DEG) * clamp(free / this.h, .1, 1);
    return 1.13 / Math.sin(Math.atan(t)) - 1;
  }
  minDist() { return .013 * KM; }
  autoTilt(dist) { return 72 * DEG * smooth(.22, .92, zoomOf(dist * RADIUS_KM)); }
  tiltShare(dist) { return smooth(.02, .3, zoomOf(dist * RADIUS_KM)); }
  tilt(dist = this.dist) { return clamp(this.autoTilt(dist) + this.tiltOffset * this.tiltShare(dist), 0, STEEP); }
  /** Zoom as the distance alone tells it. The lens hangs on this and not on the height above whatever hill is below, or
   *  the picture would breathe while the ground is dragged. */
  lens(dist = this.dist) { return zoomOf(dist * Math.cos(this.autoTilt(dist)) * RADIUS_KM); }

  /** Offset that makes tilt(dist) come out as `tilt`. The whole planet is always seen straight on. */
  offsetFor(tilt, dist) { return (tilt - this.autoTilt(dist)) / Math.max(.05, this.tiltShare(dist)); }

  // ---- which way is ahead -------------------------------------------------------------------------------------

  /** Angle from north to `fwd`, clockwise. For a compass and for links only: nothing steers by it. */
  get heading() {
    const e = eastAt(this.focus, this._t[0]), n = this._t[1].crossVectors(this.focus, e);
    return Math.atan2(this.fwd.dot(e), this.fwd.dot(n));
  }
  set heading(a) { this.fwd.copy(this.ahead(this.focus, a, this._t[2])); this.at.copy(this.focus); this.square(); }
  ahead(dir, heading, out) {
    const e = eastAt(dir, this._t[0]), n = this._t[1].crossVectors(dir, e);
    return out.copy(n).multiplyScalar(Math.cos(heading)).addScaledVector(e, Math.sin(heading));
  }
  /** Turn the view about the middle of the picture, clockwise as `heading` grows. */
  swing(a) { spinAll(this.focus, -Math.sin(a), Math.cos(a), this.fwd); this.square(); }

  /** Focus, fwd and right at right angles again, whatever rounding did. */
  square() {
    const f = this.focus.normalize(), w = this.fwd;
    w.addScaledVector(f, -w.dot(f));
    if (!(w.lengthSq() > 1e-12)) w.crossVectors(f, eastAt(f, this._t[0]));          // cannot happen, but up must never be undefined
    w.normalize(); this.right.crossVectors(w, f); this.at.copy(f);
  }
  /** Somebody moved the focus (a followed person): bring `fwd` along the shortest way. */
  carry() {
    const f = this.focus, o = this.at;
    if (f.x === o.x && f.y === o.y && f.z === o.z) return;
    this.align(o, f, this.fwd); this.square(); this.moved = true;
  }
  /** Turn each vector in `list` as the shortest turn from unit vector a to unit vector b does. */
  align(a, b, ...list) {
    const k = this._t[3].crossVectors(a, b), s = k.length();
    if (s > 1e-17) spinAll(k.divideScalar(s), s, a.dot(b), ...list);
  }
  /** Roll by a rotation vector. */
  turn(rot) {
    const a = rot.length();
    if (a < 1e-17) return;
    spinAll(this._t[3].copy(rot).divideScalar(a), Math.sin(a), Math.cos(a), this.focus, this.fwd);
    this.square(); this.moved = true;
  }

  // ---- pose -----------------------------------------------------------------------------------------------

  /** By how much the tilt must give way so that the point looked at is seen over the hills on this side of it, and not from
   *  within or behind a slope. Rises and falls evenly as the ground passes below; nothing over level ground. */
  sight() {
    const T = this.tilt(), far = this.dist * Math.sin(T); if (T < .1 || this.dist > .25) return 0;
    const p = this._t[15], f = this.focus, w = this.fwd, low = this.surface.radius(f) + this.dist * .012; let most = T;
    for (let i = 1; i <= 20; i++) {
      const s = far * (i / 20) ** 1.6, share = smooth(1, .8, s / (this.dist * Math.sin(most) || 1)); if (!share) break;
      const up = Math.atan2(this.surface.radius(p.copy(f).addScaledVector(w, -s).normalize()) - low - s * s / 2, s);
      const room = Math.PI / 2 - up - (6 * DEG + clamp(up * .5, 0, 10 * DEG)); if (room < most) most += (Math.max(0, room) - most) * share;
    }
    return T - most;
  }
  /** The angle from straight down at which the ground is looked at now. */
  slant() { return Math.max(0, this.tilt() - this.bow); }

  /** Place the camera from focus, fwd, dist and tilt. */
  pose(settle = false) {
    this.carry();
    const tgt = this._t[4], f = this.focus, w = this.fwd, T = this.slant(), c = Math.cos(T), sn = Math.sin(T);
    this.back.copy(f).multiplyScalar(c).addScaledVector(w, -sn);
    this.up.copy(w).multiplyScalar(c).addScaledVector(f, sn);
    tgt.copy(f).multiplyScalar(this.ground);
    this.eye.copy(tgt).addScaledVector(this.back, this.dist);
    this.eyeDir.copy(this.eye).normalize();
    // never inside a hill: up at once, down again gently (update)
    const floor = this.surface.radius(this.eyeDir) + Math.min(.003 * KM, this.dist * .2);
    this.need = Math.max(0, floor - this.eye.length() - 1e-12);
    this.lift = settle ? this.need : Math.max(this.lift, this.need);
    this.eye.addScaledVector(this.eyeDir, this.lift);
    if (this.lift > 0) {                           // keep looking at the same point
      this.back.copy(this.eye).sub(tgt).normalize();
      this.up.crossVectors(this.back, this.right).normalize();
    }
    this.height_km = Math.max(1e-6, (this.eye.length() - this.surface.radius(this.eyeDir)) * RADIUS_KM);
    this.zoom = zoomOf(this.height_km);
    this.fov = this.fovAt(this.lens());
    const cam = this.camera;
    cam.position.copy(this.eye);
    this._m.makeBasis(this.right, this.up, this.back);
    cam.quaternion.setFromRotationMatrix(this._m);
  }

  project() {
    const cam = this.camera, h = this.height_km * KM, R = this.eye.length();
    // near/far hug what can be seen, so a 24-bit depth buffer is enough at every scale
    cam.near = Math.max(.15e-3 * KM, h * .12);
    const horizon = Math.sqrt(Math.max(0, R * R - 1)), hills = Math.sqrt(2 * .045);
    cam.far = Math.min(horizon + hills, R + 1.05) + h;
    cam.fov = this.fov; cam.aspect = this.w / this.h;
    if (this.shift.x || this.shift.y) cam.setViewOffset(this.w, this.h, -this.shift.x, -this.shift.y, this.w, this.h);
    else if (cam.view) cam.clearViewOffset();
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld(true);
  }

  /** Direction of a ray through a pixel, into `out`. */
  ray(px, py, out) {
    const t = Math.tan(this.fov / 2 * DEG);
    const x = ((px - this.shift.x) / this.w * 2 - 1) * t * this.w / this.h, y = (1 - (py - this.shift.y) / this.h * 2) * t;
    return out.copy(this.right).multiplyScalar(x).addScaledVector(this.up, y).sub(this.back).normalize();
  }
  /** Unit direction of the ground under a pixel; null in the sky. `r` fixes the radius instead of following hills. */
  hit(px, py, out, r = 0) {
    const d = this.ray(px, py, this._t[5]), e = this.eye, b = e.dot(d), ee = e.lengthSq();
    let rad = r || this.ground;
    for (let i = 0; i < (r ? 1 : 5); i++) {
      const disc = b * b - ee + rad * rad;
      if (disc < 0) return null;
      const s = -b - Math.sqrt(disc);
      if (s < 0) return null;
      out.copy(e).addScaledVector(d, s);
      if (r) break;
      const next = this.surface.radius(this._t[6].copy(out).normalize());
      if (Math.abs(next - rad) < 1e-9) break;
      rad = next;
    }
    this.hitDist = out.distanceTo(e);
    out.normalize();
    this.hitCos = -out.dot(d);
    return out;
  }
  /** World units of ground per pixel in the middle of the picture. */
  per() { return 2 * Math.tan(this.fov / 2 * DEG) * this.dist / this.h; }

  // ---- holding the ground ---------------------------------------------------------------------------------

  /** hit(), or null where the ground is seen so edge-on that a finger there would fling the planet about. */
  firm(x, y, out, r = 0) {
    return this.hit(x, y, out, r) && this.hitDist * Math.cos(this.slant()) <= GRAZE * this.dist * this.hitCos ? out : null;
  }
  /** Remember the ground under a pixel and how the view lies now; null when it cannot be held. */
  take(x, y) {
    const dir = V();
    if (!this.firm(x, y, dir)) return null;
    const r = this.surface.radius(dir);
    if (!this.firm(x, y, dir, r)) return null;                  // exactly under the pixel at the height that is held
    return { dir, r, f: this.focus.clone(), w: this.fwd.clone(), twist: 0, x, y, ground: this.ground, bow: this.bow, dist: this.dist };
  }
  /** Lay the view so that what `H` holds is under the pixel. Always from the moment it was taken hold of. False if the
   *  ground there cannot be held; a finger that is `still` keeps what it has. */
  solve(H, x, y, still = false) {
    const [, , , , , , , p, q, F, W, S] = this._t;
    for (let i = 0; i < 6; i++) {
      if (!(i || still ? this.hit(x, y, p, H.r) : this.firm(x, y, p, H.r))) return i > 0;
      const a = p.dot(this.right), b = p.dot(this.fwd), c = p.dot(this.focus), lift = this.lift;
      F.copy(H.f); W.copy(H.w);
      if (H.twist) spinAll(H.dir, Math.sin(H.twist), Math.cos(H.twist), F, W);
      S.crossVectors(W, F);
      q.copy(S).multiplyScalar(a).addScaledVector(W, b).addScaledVector(F, c).normalize();
      this.align(q, H.dir, F, W);
      this.focus.copy(F); this.fwd.copy(W); this.square(); this.moved = true;
      this.pose();
      if (Math.abs(this.lift - lift) < 1e-5 * this.dist) break;     // a hill under the eye changes the picture a little
    }
    return true;
  }
  /** The last pixel on the way from a (can be held) to b (cannot) that can be held. */
  edge(a, b, r) {
    let lo = 0, hi = 1; const p = this._t[7];
    for (let i = 0; i < 14; i++) { const m = (lo + hi) / 2; if (this.firm(a.x + (b.x - a.x) * m, a.y + (b.y - a.y) * m, p, r)) lo = m; else hi = m; }
    return { x: a.x + (b.x - a.x) * lo, y: a.y + (b.y - a.y) * lo };
  }
  /** Roll the planet under a finger that has nothing to hold. */
  roll(dx, dy) {
    const per = this.per(), c = Math.min(2.5, 1 / Math.max(.1, Math.cos(this.slant())));
    const go = this._t[8].copy(this.right).multiplyScalar(-dx * per).addScaledVector(this.fwd, dy * per * c);
    this.turn(this._t[9].crossVectors(this.focus, go));
    this.pose();
  }

  grab(x, y) {
    this.hold = this.take(x, y);
    this.spin.set(0, 0, 0); this.zoomAt = null; this.trail.length = 0; this.lean = 0;
    this.last.x = x; this.last.y = y;
  }
  drag(x, y) {
    const [f0, w0, r0] = [this._t[12], this._t[13], this._t[14]], L = this.last, to = { x, y };
    f0.copy(this.focus); w0.copy(this.fwd); r0.copy(this.right);
    // the hills below are followed only as far as the fingers went, so that the picture rests when they do and a drag
    // taken back finds everything as it was
    const H = this.hold, went = H ? Math.hypot(x - H.x, y - H.y) + 150 * Math.abs(Math.log(this.dist / H.dist)) : Math.hypot(x - L.x, y - L.y);
    this.ground = lerp(H ? H.ground : this.ground, this.surface.radius(this.focus), 1 - Math.exp(-went / 60));
    this.bow = lerp(H ? H.bow : this.bow, this.sight(), 1 - Math.exp(-went / 60));
    this.pose();
    if (this.hold) {
      if (!this.solve(this.hold, x, y)) {                       // over the edge: to the edge, and roll from there
        const c = this.edge(L, to, this.hold.r);
        this.solve(this.hold, c.x, c.y); this.hold = null; this.roll(x - c.x, y - c.y);
      }
    } else if (this.firm(x, y, this._t[7])) {                   // back from the sky: roll to the edge, take hold there
      const c = this.edge(to, L, 0);
      this.roll(c.x - L.x, c.y - L.y); this.hold = this.take(c.x, c.y);
      if (!this.hold || !this.solve(this.hold, x, y)) { this.hold = null; this.roll(x - c.x, y - c.y); }
    } else this.roll(x - L.x, y - L.y);
    L.x = x; L.y = y;
    // how far the whole view turned in this step, for the roll that goes on afterwards
    const step = V().crossVectors(f0, this.focus), t = this._t[8];
    step.add(t.crossVectors(w0, this.fwd)).add(t.crossVectors(r0, this.right)).multiplyScalar(.5);
    this.trail.push({ t: this.now(), step });
    if (this.trail.length > 8) this.trail.shift();
  }
  release() {
    const now = this.now(), tr = this.trail.filter(e => now - e.t < 90);
    this.hold = null; this.trail.length = 0; this.lean = 0;
    if (tr.length < 2 || this.calm) return;
    this.spin.set(0, 0, 0);
    for (let i = 1; i < tr.length; i++) this.spin.add(tr[i].step);
    this.spin.divideScalar(Math.max(.016, (now - tr[0].t) / 1000));
    const cap = Math.min(2.5, this.dist * 2.5);
    if (this.spin.length() > cap) this.spin.setLength(cap);
  }

  // ---- every frame ----------------------------------------------------------------------------------------

  update(dt) {
    const f = this.focus, w = this.fwd, was = this._stamp || (this._stamp = new Float64Array(11));
    const ease = 1 - Math.exp(-dt * 9), far = this.maxDist();
    this.carry();
    if (this.flight) this.fly(dt);
    else {
      this.keyboard(dt);
      if (this.wide && this.goal >= this.wideAt) this.goal = far;       // panels opened: still show the whole planet
      this.goal = clamp(this.goal, this.minDist(), far);
      this.wide = this.goal >= far * .999; this.wideAt = far;
      if (Math.abs(this.goal / this.dist - 1) > 1e-5) this.dist *= Math.pow(this.goal / this.dist, ease);
      if (!this.dragging && this.spin.lengthSq() > 0) {
        this.turn(this._t[8].copy(this.spin).multiplyScalar(dt));
        this.spin.multiplyScalar(Math.exp(-dt * (2.4 + 1.6 * smooth(0, .3, this.zoom))));      // a globe rolls on longer than a map
        if (this.spin.length() < 1e-3 * Math.min(1, this.dist)) this.spin.set(0, 0, 0);
      }
      this.righting(dt, far);
    }
    // height of the target follows the terrain softly, so flying over hills does not bump. Under a finger it does so in drag()
    const g = this.surface.radius(f);
    if (this.fresh || !this.dragging) this.ground += (g - this.ground) * (this.fresh ? 1 : 1 - Math.exp(-dt * 6));
    if (this.fresh || !this.dragging) this.bow += (this.sight() - this.bow) * (this.fresh ? 1 : 1 - Math.exp(-dt * 7));
    this.lift += (Math.min(this.lift, this.need) - this.lift) * (1 - Math.exp(-dt * 5));
    const i = this.inset, sx = (i.left - i.right) / 2, sy = (i.top - i.bottom) / 2;
    this.shift.x += (sx - this.shift.x) * ease; this.shift.y += (sy - this.shift.y) * ease;            // the middle of what the panels leave free, at every height
    this.pose(this.fresh); this.fresh = false;
    // whatever hills, panels and zoom did to the picture just now, the held ground stays where it is
    const z = this.zoomAt;
    if (this.dragging && this.hold) this.solve(this.hold, this.last.x, this.last.y, true);
    else if (z) {
      if (!this.solve(z.hold, z.x, z.y) || (Math.abs(this.goal / this.dist - 1) <= 1e-5 && Math.abs(g - this.ground) < 1e-5 * this.dist && Math.abs(this.sight() - this.bow) < 1e-4)) this.zoomAt = null;
    }
    this.project();
    this.moved = Math.abs(was[0] - f.x) + Math.abs(was[1] - f.y) + Math.abs(was[2] - f.z) > 1e-13 || was[3] !== this.dist || was[4] !== this.tiltOffset
      || was[5] !== this.ground || Math.abs(was[6] - w.x) + Math.abs(was[7] - w.y) + Math.abs(was[8] - w.z) > 1e-9 || was[9] !== this.lift || was[10] !== this.bow;
    was[0] = f.x; was[1] = f.y; was[2] = f.z; was[3] = this.dist; was[4] = this.tiltOffset; was[5] = this.ground; was[6] = w.x; was[7] = w.y; was[8] = w.z; was[9] = this.lift; was[10] = this.bow;
  }

  /** The whole planet, left alone after somebody rolled it, rights itself like a weighted globe: slowly, not at all
   *  with a pole in the middle, and not when it was turned on purpose. The point in the middle stays there. */
  righting(dt, far) {
    if (this.dist < far * .35) { this.meant = false; this.lean = -1; return; }
    if (this.lean === -1 && this.goal > far * .5) this.lean = 0;                 // came up from below
    if (this.dragging || this.calm || this.meant || this.lean < 0 || this.spin.lengthSq() > 0 || this.keys.size) { this.lean = Math.min(this.lean, 0); return; }
    this.lean += dt;
    const share = smooth(.8, 2.2, this.lean) * smooth(.4, .75, this.dist / far) * (1 - smooth(50, 72, Math.asin(Math.min(1, Math.abs(this.focus.z))) / DEG));
    if (!share) return;
    const h = this.heading, far_off = 1 - smooth(75, 110, Math.abs(h) / DEG);       // gone over a pole: that stays as it is
    if (Math.abs(h) > 1e-3) this.swing(-Math.sign(h) * Math.min(Math.abs(h) * 1.2, .4) * share * far_off * dt);
  }
  /** North up again, turning about the middle of the picture. */
  north() { this.meant = false; return this.flyTo({ heading: 0 }); }

  keyboard(dt) {
    const K = this.keys;
    if (!K.size) return;
    const on = (...c) => c.some(k => K.has(k)), quick = K.has('ShiftLeft') || K.has('ShiftRight') ? 2.5 : 1;
    const x = on('ArrowRight', 'KeyD') - on('ArrowLeft', 'KeyA'), y = on('ArrowUp', 'KeyW') - on('ArrowDown', 'KeyS');
    if (x || y) {
      const go = this._t[8].copy(this.right).multiplyScalar(x).addScaledVector(this.fwd, y);
      this.turn(this._t[9].crossVectors(this.focus, go).multiplyScalar(Math.min(this.dist, 1.2) * .9 * dt * quick / Math.hypot(x, y)));
      this.zoomAt = null; this.lean = 0;
    }
    const q = on('KeyE') - on('KeyQ');
    if (q) { this.swing(q * dt * 1.4); this.meant = true; this.zoomAt = null; }
    const z = on('Equal', 'NumpadAdd', 'KeyZ') - on('Minus', 'NumpadSubtract', 'KeyX');
    if (z) { this.goal *= Math.exp(-z * dt * 2.6 * quick); this.zoomAt = null; }
    const p = on('KeyR') - on('KeyF');
    if (p) this.tiltBy(p * dt * .9);
  }
  tiltBy(a) {
    const share = this.tiltShare(this.dist), auto = this.autoTilt(this.dist);
    if (share > .01) this.tiltOffset = clamp(this.tiltOffset + a / Math.max(.3, share), -auto / share, (STEEP - auto) / share);
  }

  // ---- flights --------------------------------------------------------------------------------------------

  distFor(height_km, tilt) {
    let d = height_km * KM / Math.max(.1, Math.cos(tilt ?? 0));
    if (tilt === undefined) for (let i = 0; i < 12; i++) d = height_km * KM / Math.max(.1, Math.cos(this.autoTilt(d)));
    return clamp(d, this.minDist(), this.maxDist());
  }
  /** Be there at once. A new place is shown north up unless `heading` says otherwise. */
  jump({ dir, height_km, heading, tilt }) {
    this.flight = null; this.spin.set(0, 0, 0); this.zoomAt = this.hold = null; this.lean = -2; this.meant = false;
    this.carry();
    if (dir) this.focus.copy(dir).normalize();
    if (dir || heading !== undefined) this.heading = heading ?? 0;
    if (dir || height_km) this.tiltOffset = 0;
    if (height_km) this.dist = this.goal = this.distFor(height_km, tilt);
    if (tilt !== undefined) this.tiltOffset = this.offsetFor(tilt, this.dist);
    this.wide = this.dist >= this.maxDist() * .999; this.wideAt = this.maxDist();
    this.ground = this.surface.radius(this.focus);
    this.fresh = true;
  }
  /** Smooth zoom-and-pan (van Wijk & Nuij): pulls back only as far as the trip needs. Resolves true on arrival,
   *  false when the user takes over. `heading` is where to face on arrival; left out, a long trip arrives north up
   *  if that takes no twirl, and any other keeps ahead what was ahead. */
  flyTo(to) {
    this.flight?.done(false); this.carry();
    const from = this.focus.clone(), w0v = this.fwd.clone(), dest = (to.dir ? to.dir.clone() : from.clone()).normalize();
    const angle = from.distanceTo(dest) < 1.4 ? 2 * Math.asin(from.distanceTo(dest) / 2) : Math.PI - 2 * Math.asin(Math.min(1, from.clone().add(dest).length() / 2));
    const d1 = to.height_km ? this.distFor(to.height_km, to.tilt) : this.dist;
    const rho = 1.35, w0 = this.dist * .8, w1 = d1 * .8, u = angle, r2 = rho * rho;
    // the great circle; to the far side of the planet any will do, so straight ahead
    const axis = V().crossVectors(from, dest);
    if (axis.lengthSq() < 1e-24) axis.copy(this.right).negate(); else axis.normalize();
    const w1v = w0v.clone(); spinAll(axis, Math.sin(angle), Math.cos(angle), w1v);
    const turnTo = h => { const want = this.ahead(dest, h, V()); return Math.atan2(V().crossVectors(want, w1v).dot(dest), want.dot(w1v)); };
    let swing = 0;
    if (to.heading !== undefined) swing = turnTo(to.heading);
    else if (u > Math.max(w0, w1) * LONG && Math.abs(dest.z) < .97) { swing = turnTo(0); if (Math.abs(swing) > 110 * DEG) swing = 0; }
    if (this.calm) {
      this.focus.copy(dest); this.fwd.copy(w1v); this.square(); this.swing(swing);
      this.jump({ dir: dest, height_km: to.height_km, heading: this.heading, tilt: to.tilt ?? (to.dir || to.height_km ? undefined : this.tilt()) }); return Promise.resolve(true);
    }
    let S, wAt, uAt;
    if (u < Math.min(w0, w1) * .02) {
      const k = Math.log(w1 / w0);
      S = Math.abs(k) / rho; wAt = s => w0 * Math.exp(Math.sign(k) * rho * s); uAt = s => S ? s / S : 1;
    } else {
      const b = (w, sgn) => (w1 * w1 - w0 * w0 + sgn * r2 * r2 * u * u) / (2 * w * r2 * u);
      const r = x => -Math.asinh(x), r0 = r(b(w0, 1)), r1 = r(b(w1, -1));
      S = (r1 - r0) / rho;
      wAt = s => w0 * Math.cosh(r0) / Math.cosh(rho * s + r0);
      uAt = s => w0 / r2 * (Math.cosh(r0) * Math.tanh(rho * s + r0) - Math.sinh(r0)) / u;
    }
    // no faster over the globe than the eye can follow
    let fast = 0; if (S) for (let i = 0; i < 48; i++) fast = Math.max(fast, (uAt(S * (i + 1) / 48) - uAt(S * i / 48)) * 48);
    const T = Math.max(clamp(S / 1.7, .5, to.max || 5), fast * angle * 1.57 / 5.5, Math.abs(swing) / 1.1);
    this.spin.set(0, 0, 0); this.zoomAt = this.hold = null; this.lean = -1; this.meant = false;
    return new Promise(res => {
      this.flight = { t: 0, T, S, wAt, uAt, from, w0v, dest, axis, angle, swing, t0: this.tiltOffset, d1,
        t1: to.tilt !== undefined ? this.offsetFor(to.tilt, d1) : to.dir || to.height_km ? 0 : this.tiltOffset,
        done: ok => { this.flight = null; res(ok); } };
    });
  }
  fly(dt) {
    const F = this.flight;
    F.t = Math.min(F.T, F.t + dt);
    const x = F.t / F.T, e = even(x), s = e * F.S, a = F.angle * (x >= 1 ? 1 : clamp(F.uAt(s), 0, 1));
    this.dist = this.goal = Math.min(F.wAt(s) / .8, this.maxDist());
    this.focus.copy(F.from); this.fwd.copy(F.w0v);
    spinAll(F.axis, Math.sin(a), Math.cos(a), this.focus, this.fwd);
    this.square(); this.swing(F.swing * e);
    this.tiltOffset = F.t0 + (F.t1 - F.t0) * e;
    if (x >= 1) { this.focus.copy(F.dest); this.carry(); this.dist = this.goal = F.d1; F.done(true); }
  }
  stop() { this.flight?.done(false); this.spin.set(0, 0, 0); this.goal = this.dist; }

  // ---- input ----------------------------------------------------------------------------------------------

  zoomBy(k, x = this.w / 2 + this.shift.x, y = this.h / 2 + this.shift.y) {
    if (this.flight) this.stop();
    this.spin.set(0, 0, 0); this.lean = 0;
    this.goal = clamp(this.goal * k, this.minDist(), this.maxDist());
    const z = this.zoomAt;
    if (z && Math.hypot(z.x - x, z.y - y) < 3) return;
    const hold = this.take(x, y);
    this.zoomAt = hold ? { hold, x, y } : null;
  }

  listen() {
    const el = this.dom, P = this.pointers, off = this.offs = [];
    const on = (t, k, fn, o) => { t.addEventListener(k, fn, o); off.push(() => t.removeEventListener(k, fn, o)); };
    const at = e => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const pair = () => { const [a, b] = P.values(); return { d: Math.max(20, Math.hypot(a.x - b.x, a.y - b.y)), a: Math.atan2(b.y - a.y, b.x - a.x), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; };
    el.style.touchAction = 'none';
    let press = null, pinch = null, tap = 0, tapAt = null;

    /** Two fingers begin (again) from where they are. `wait`: not yet known whether they pinch or tilt. */
    const two = mode => { const p = pair(); pinch = { ...p, mode, dist: this.dist, far: 0, twist: 0, base: 0, was: p.a, x0: p.x, y0: p.y }; this.grab(p.x, p.y); };
    /** One-finger zoom and pinch set the distance outright; past either end the count starts again from there. */
    const reach = (G, want) => { const d = clamp(want, this.minDist(), this.maxDist()); this.dist = this.goal = d; if (d !== want) G.dist *= d / want; };

    on(el, 'pointerdown', e => {
      if (!this.enabled) return;
      const [x, y] = at(e), rolling = !!this.flight || this.spin.length() > .02 * Math.min(1, this.dist), now = this.now();
      try { el.setPointerCapture(e.pointerId); } catch { /* synthetic events in tests */ }
      P.set(e.pointerId, { x, y });
      if (this.flight) this.stop();
      if (P.size === 1) {
        press = { x, y, button: e.button, turn: e.button === 2 || e.button === 1 || e.ctrlKey, id: e.pointerId, caught: rolling, dist: 0 };
        press.again = !press.turn && !rolling && now - tap < 320 && !!tapAt && Math.hypot(x - tapAt.x, y - tapAt.y) < 24;
        press.tool = !press.turn && this.tool?.down?.(x, y, e) === true;
        if (!press.tool) { this.goal = this.dist; this.grab(x, y); this.dragging = true; }
      } else if (P.size === 2) {
        if (press?.tool) { this.tool?.cancel?.(); press.tool = false; }
        if (press) press.many = true;
        this.dragging = true;
        two(this.lens() > .04 ? null : 'pinch');
      }
    });
    on(el, 'pointermove', e => {
      const [x, y] = at(e), p = P.get(e.pointerId);
      this.mouse = { x, y, touch: e.pointerType === 'touch' };
      if (!p) { this.tool?.hover?.(x, y, e); return; }
      const dx = x - p.x, dy = y - p.y;
      p.x = x; p.y = y;
      if (P.size >= 2) {
        if (!pinch) return;
        const n = pair(), tw = wrap(n.a - pinch.was); pinch.was = n.a; pinch.twist += tw * smooth(20, 48, n.d);      // fingers that all but touch whirl about each other
        if (!pinch.mode) {             // two fingers together tilt or turn; apart, closer or twisting they pinch. Wait to see which
          const spread = Math.max(Math.abs(n.d - pinch.d), Math.abs(pinch.twist) * n.d * .5), mx = n.x - pinch.x, my = n.y - pinch.y, went = Math.hypot(mx, my);
          if (spread < 12 && went < 14) return;
          two(spread >= went ? 'pinch' : Math.abs(my) >= Math.abs(mx) ? 'tilt' : 'turn');
          return;
        }
        if (pinch.mode === 'tilt') { this.tiltBy((pinch.y0 - n.y) * .006); this.hold = null; this.pose(); }
        else if (pinch.mode === 'turn') { this.swing((n.x - pinch.x0) * .006); this.meant = true; this.hold = null; this.pose(); }
        else {
          reach(pinch, pinch.dist * pinch.d / n.d);
          // a pinch is never quite straight: the first few degrees do not turn the picture, later ones catch up
          const t = pinch.twist * smooth(4 * DEG, 20 * DEG, Math.abs(pinch.twist));
          if (Math.abs(t) > 8 * DEG) this.meant = true;
          if (!this.hold) { this.swing(-(t - pinch.base)); }
          else this.hold.twist += t - pinch.base;
          pinch.base = t;
          this.drag(n.x, n.y);
        }
        pinch.x0 = n.x; pinch.y0 = n.y;
        return;
      }
      if (!press || e.pointerId !== press.id) return;
      if (!press.moved) {
        const far = Math.hypot(x - press.x, y - press.y), slop = e.pointerType === 'touch' ? 9 : 4;
        if (far < slop) { p.x -= dx; p.y -= dy; return; }
        press.moved = true;
        // take hold where the finger left its rest, so that the picture does not leap after it
        press.x += (x - press.x) * slop / far; press.y += (y - press.y) * slop / far;
        if (!press.tool && !press.turn) { this.grab(press.x, press.y); press.dist = this.dist; }
      }
      if (press.tool) this.tool?.move?.(x, y, e);
      else if (press.turn) { this.hold = null; this.swing(dx * .006); this.tiltBy(-dy * .005); this.pose(); this.meant = true; }
      else if (press.again) {                                    // tap, then press and slide: closer or farther with one thumb
        reach(press, press.dist * Math.exp((press.y - y) * .009));
        this.pose(); if (this.hold) this.solve(this.hold, press.x, press.y);
      } else this.drag(x, y);
    });
    const up = e => {
      if (!P.delete(e.pointerId)) return;
      const [x, y] = at(e);
      if (P.size >= 2) { two(pinch?.mode || 'pinch'); return; }
      if (P.size === 1) {                                         // the finger that stays goes on dragging from where it is
        const [[id, q]] = P; pinch = null; this.grab(q.x, q.y);
        if (press) Object.assign(press, { id, x: q.x, y: q.y, moved: true, again: false });
        return;
      }
      this.dragging = false; pinch = null; this.hold = null; this.lean = Math.min(this.lean, 0);
      const pr = press; press = null;
      if (!pr) return;
      if (pr.tool) { this.tool?.up?.(x, y, e); return; }
      if (e.type === 'pointercancel') { this.trail.length = 0; return; }
      if (!pr.moved && !pr.many) {
        const now = this.now();
        if (pr.turn) { this.bus.emit('menu', { x, y }); return; }
        if (pr.again) { tap = 0; this.zoomBy(.3, x, y); this.bus.emit('dbltap', { x, y }); return; }
        if (pr.caught) return;                                    // that touch was to stop the globe, not to ask about it
        tap = now; tapAt = { x, y };
        this.bus.emit('tap', { x, y, touch: e.pointerType === 'touch', shift: e.shiftKey });
      } else if (!pr.turn) this.release();
    };
    on(el, 'pointerup', up); on(el, 'pointercancel', up);
    on(el, 'pointerleave', () => { this.mouse = null; });
    on(el, 'contextmenu', e => e.preventDefault());
    on(el, 'wheel', e => {
      e.preventDefault();
      if (!this.enabled || P.size) return;
      const [x, y] = at(e), line = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 200 : 1;
      const d = clamp(e.deltaY * line, -240, 240) * (e.ctrlKey ? 5 : 1);        // ctrlKey: trackpad pinch
      this.zoomBy(Math.exp(d * .0021), x, y);
    }, { passive: false });
    const typing = e => e.target?.closest?.('input, textarea, select, [contenteditable]');
    on(window, 'keydown', e => {
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (MOVES.has(e.code)) {
        // arrows belong to a focused slider or list
        if (e.code.startsWith('Arrow') && e.target !== document.body && e.target !== el) return;
        if (this.flight) this.stop();
        this.keys.add(e.code); e.preventDefault();
      }
    });
    on(window, 'keyup', e => this.keys.delete(e.code));
    on(window, 'blur', () => this.keys.clear());
  }
  dispose() { for (const f of this.offs) f(); }
}
const MOVES = new Set(['ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown', 'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'KeyR', 'KeyF',
  'KeyZ', 'KeyX', 'Equal', 'Minus', 'NumpadAdd', 'NumpadSubtract', 'ShiftLeft', 'ShiftRight']);
