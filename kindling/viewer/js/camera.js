// One camera from the whole planet to a workshop bench.
//
// The camera looks at a point on the ground (`focus`), from `dist` world units away, tilted by an angle that grows
// on the way down. Zoom is a multiplication, so every step feels the same size. Whatever is under the cursor stays
// under it. All maths is in doubles; see "Precision" in app.js for what layers must do.
import * as THREE from 'three';
import { RADIUS_KM, groundRadius } from './grid.js';

const V = () => new THREE.Vector3();
const KM = 1 / RADIUS_KM;
const FAR_KM = 900, NEAR_KM = .005;              // heights where zoom is 0 and 1
const MAX_LAT = 1.553;                           // stop a degree short of the poles: north must mean something
const DEG = Math.PI / 180;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
export const zoomOf = km => clamp(Math.log(FAR_KM / km) / Math.log(FAR_KM / NEAR_KM), 0, 1);

export class CameraRig {
  /** surface.radius(vec3) -> world radius of the ground in that direction */
  constructor(camera, surface, dom, bus) {
    Object.assign(this, { camera, surface, dom, bus });
    this.focus = V().set(1, 0, .35).normalize();
    this.heading = 0; this.tiltOffset = 0;
    this.dist = 3; this.goal = 3;
    this.wide = true; this.wideAt = 0;          // showing the whole planet, whatever distance that takes
    this.ground = 1; this.lift = 0;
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
    this.calm = typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;
    this._t = Array.from({ length: 8 }, V);
    this._q = new THREE.Quaternion(); this._m = new THREE.Matrix4();
    this.listen();
  }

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
  tilt(dist = this.dist) {
    const z = zoomOf(dist * RADIUS_KM);
    return clamp(this.autoTilt(dist) + this.tiltOffset * smooth(.02, .3, z), 0, 84 * DEG);
  }

  /** Offset that makes tilt(dist) come out as `tilt`. The whole planet is always seen straight on. */
  offsetFor(tilt, dist) { return (tilt - this.autoTilt(dist)) / Math.max(.05, smooth(.02, .3, zoomOf(dist * RADIUS_KM))); }

  // ---- pose -----------------------------------------------------------------------------------------------

  /** Place the camera from focus, dist, heading and tilt. */
  pose(settle = false) {
    const [north, east, fwd, tgt] = this._t, f = this.focus;
    const s = Math.sqrt(1 - f.z * f.z);
    east.set(-f.y / s, f.x / s, 0);
    north.crossVectors(f, east);
    fwd.copy(north).multiplyScalar(Math.cos(this.heading)).addScaledVector(east, Math.sin(this.heading));
    this.right.crossVectors(fwd, f);
    const T = this.tilt(), c = Math.cos(T), sn = Math.sin(T);
    this.back.copy(f).multiplyScalar(c).addScaledVector(fwd, -sn);
    this.up.copy(fwd).multiplyScalar(c).addScaledVector(f, sn);
    tgt.copy(f).multiplyScalar(this.ground);
    this.eye.copy(tgt).addScaledVector(this.back, this.dist);
    this.eyeDir.copy(this.eye).normalize();
    // never inside a hill
    const floor = this.surface.radius(this.eyeDir) + Math.min(.003 * KM, this.dist * .2);
    const need = floor - this.eye.length() - 1e-12;
    const want = Math.max(0, need);
    this.lift = settle || want > this.lift ? want : this.lift + (want - this.lift) * .08;
    this.eye.addScaledVector(this.eyeDir, this.lift);
    if (this.lift > 0) {                           // keep looking at the same point
      this.back.copy(this.eye).sub(tgt).normalize();
      this.up.crossVectors(this.back, this.right).normalize();
    }
    this.height_km = Math.max(1e-6, (this.eye.length() - this.surface.radius(this.eyeDir)) * RADIUS_KM);
    this.zoom = zoomOf(this.height_km);
    this.fov = this.fovAt(this.zoom);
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
    const d = this.ray(px, py, this._t[4]), e = this.eye, b = e.dot(d), ee = e.lengthSq();
    let rad = r || this.ground;
    for (let i = 0; i < (r ? 1 : 5); i++) {
      const disc = b * b - ee + rad * rad;
      if (disc < 0) return null;
      const s = -b - Math.sqrt(disc);
      if (s < 0) return null;
      out.copy(e).addScaledVector(d, s);
      if (r) break;
      const next = this.surface.radius(this._t[5].copy(out).normalize());
      if (Math.abs(next - rad) < 1e-9) break;
      rad = next;
    }
    this.hitDist = out.distanceTo(e);
    return out.normalize();
  }

  /** Rotate the focus so that ground point `anchor` (radius r) lies under the pixel again. */
  keep(anchor, r, px, py, slack = Infinity) {
    const now = this._t[6], ax = this._t[7];
    for (let i = 0; i < 3; i++) {
      if (!this.hit(px, py, now, r)) return false;
      ax.crossVectors(now, anchor);
      const s = ax.length();
      if (s < 1e-15) return true;
      const a = Math.min(Math.asin(Math.min(1, s)), slack);
      this.turn(ax.multiplyScalar(a / s));
      this.pose();
    }
    return true;
  }
  /** Rotate focus by a rotation vector, staying off the poles. */
  turn(rot) {
    const a = rot.length();
    if (a < 1e-16) return;
    // Rodrigues with a versine keeps full precision for the tiny angles of a close-up
    const k = this._t[3].copy(rot).divideScalar(a), f = this.focus, c = this._t[2].crossVectors(k, f);
    const kd = k.dot(f), vers = 2 * Math.sin(a / 2) ** 2;
f.multiplyScalar(1 - vers).addScaledVector(c, Math.sin(a)).addScaledVector(k, kd * vers).normalize();
    this.clampLat();
    this.moved = true;
  }
  clampLat() {
    const f = this.focus, lat = Math.asin(clamp(f.z, -1, 1));
    if (Math.abs(lat) <= MAX_LAT) return;
    const l = clamp(lat, -MAX_LAT, MAX_LAT), lon = Math.atan2(f.y, f.x);
    f.set(Math.cos(l) * Math.cos(lon), Math.cos(l) * Math.sin(lon), Math.sin(l));
  }

  // ---- every frame ----------------------------------------------------------------------------------------

  update(dt) {
    const before = this._stamp || (this._stamp = new Float64Array(7)), f = this.focus;
    const ease = 1 - Math.exp(-dt * 9);
    if (this.flight) this.fly(dt);
    else {
      this.keyboard(dt);
      const far = this.maxDist();
      if (this.wide && this.goal >= this.wideAt) this.goal = far;       // panels opened: still show the whole planet
      this.goal = clamp(this.goal, this.minDist(), far);
      this.wide = this.goal >= far * .999; this.wideAt = far;
      if (Math.abs(this.goal / this.dist - 1) > 1e-5) {
        this.dist *= Math.pow(this.goal / this.dist, ease);
        this.pose();
        if (this.zoomAt) {
          // near the whole-planet view let go gradually, so the globe settles in the middle
          const z = this.zoomAt, hold = this.goal > far * .75 ? 0 : Infinity;
          if (hold) this.keep(z.dir, z.r, z.x, z.y);
        }
        if (this.goal > far * .75) this.heading *= Math.exp(-dt * 3);
      } else this.zoomAt = null;
      if (!this.dragging && this.spin.lengthSq() > 1e-18) {
        this.turn(this._t[0].copy(this.spin).multiplyScalar(dt));
        this.spin.multiplyScalar(Math.exp(-dt * 4));
        if (this.spin.length() < 1e-4 * this.dist) this.spin.set(0, 0, 0);
      }
    }
    // height of the target follows the terrain softly, so flying over hills does not bump
    const g = this.surface.radius(f);
    this.ground += (g - this.ground) * (this.fresh ? 1 : 1 - Math.exp(-dt * 6));
    if (this.fresh) { this.fresh = false; this.pose(true); }
    const i = this.inset, sx = (i.left - i.right) / 2, sy = (i.top - i.bottom) / 2, k = 1 - smooth(.15, .5, this.zoom) * .5;
    this.shift.x += (sx * k - this.shift.x) * ease; this.shift.y += (sy * k - this.shift.y) * ease;
    this.pose();
    this.project();
    this.moved = Math.abs(before[0] - f.x) + Math.abs(before[1] - f.y) + Math.abs(before[2] - f.z) > 1e-13
      || before[3] !== this.dist || before[4] !== this.heading || before[5] !== this.tiltOffset || before[6] !== this.ground;
    before[0] = f.x; before[1] = f.y; before[2] = f.z; before[3] = this.dist; before[4] = this.heading; before[5] = this.tiltOffset; before[6] = this.ground;
  }

  keyboard(dt) {
    const K = this.keys;
    if (!K.size) return;
    const on = (...c) => c.some(k => K.has(k)), quick = K.has('ShiftLeft') || K.has('ShiftRight') ? 2.5 : 1;
    const x = on('ArrowRight', 'KeyD') - on('ArrowLeft', 'KeyA'), y = on('ArrowUp', 'KeyW') - on('ArrowDown', 'KeyS');
    if (x || y) {
      const v = Math.min(this.dist, 1.2) * .9 * dt * quick;
      const rot = this._t[0].copy(this.right).multiplyScalar(x);
      rot.addScaledVector(this._t[1].crossVectors(this.focus, this.right), y);       // ground-forward
      this.turn(this._t[1].crossVectors(this.focus, rot).multiplyScalar(v));
      this.zoomAt = null;
    }
    const q = on('KeyE') - on('KeyQ');
    if (q) this.heading += q * dt * 1.4;
    const z = on('Equal', 'NumpadAdd', 'KeyZ') - on('Minus', 'NumpadSubtract', 'KeyX');
    if (z) { this.goal *= Math.exp(-z * dt * 2.6 * quick); this.zoomAt = null; }
    const p = on('KeyR') - on('KeyF');
    if (p) this.tiltBy(p * dt * .9);
  }
  tiltBy(a) {
    const auto = this.autoTilt(this.dist);
    this.tiltOffset = clamp(auto + this.tiltOffset + a, 0, 84 * DEG) - auto;
  }

  // ---- flights --------------------------------------------------------------------------------------------

  distFor(height_km, tilt) {
    let d = height_km * KM / Math.max(.1, Math.cos(tilt ?? 0));
    if (tilt === undefined) for (let i = 0; i < 12; i++) d = height_km * KM / Math.max(.1, Math.cos(this.autoTilt(d)));
    return clamp(d, this.minDist(), this.maxDist());
  }
  jump({ dir, height_km, heading, tilt }) {
    this.flight = null; this.spin.set(0, 0, 0); this.zoomAt = null;
    if (dir) this.focus.copy(dir).normalize();
    this.clampLat();
    if (heading !== undefined) this.heading = heading;
    if (dir || height_km) this.tiltOffset = 0;
    if (height_km) this.dist = this.goal = this.distFor(height_km, tilt);
    if (tilt !== undefined) this.tiltOffset = this.offsetFor(tilt, this.dist);
    this.wide = this.dist >= this.maxDist() * .999; this.wideAt = this.maxDist();
    this.ground = this.surface.radius(this.focus);
    this.fresh = true;
  }
  /** Smooth zoom-and-pan (van Wijk & Nuij): pulls back only as far as the trip needs. Resolves true on arrival,
   *  false when the user takes over. */
  flyTo(to) {
    this.flight?.done(false);
    if (this.calm) { this.jump(to); return Promise.resolve(true); }
    const from = this.focus.clone(), dest = (to.dir ? to.dir.clone() : from.clone()).normalize();
    const angle = 2 * Math.asin(Math.min(1, from.distanceTo(dest) / 2));
    const d1 = to.height_km ? this.distFor(to.height_km, to.tilt) : this.dist;
    const rho = 1.35, w0 = this.dist * .8, w1 = d1 * .8, u = angle, r2 = rho * rho;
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
    const axis = V().crossVectors(from, dest);
    if (axis.lengthSq() < 1e-24) axis.set(0, 0, 1); else axis.normalize();
    const h0 = Math.atan2(Math.sin(this.heading), Math.cos(this.heading)), h1 = to.heading ?? h0;
    const t0 = this.tiltOffset;
    this.spin.set(0, 0, 0); this.zoomAt = null;
    return new Promise(res => {
      this.flight = { t: 0, T: clamp(S / 1.7, .5, to.max || 5), S, wAt, uAt, from, dest, axis, angle, h0, h1, t0, d1,
        t1: to.tilt === undefined ? 0 : this.offsetFor(to.tilt, d1),
        done: ok => { this.flight = null; res(ok); } };
    });
  }
  fly(dt) {
    const F = this.flight;
    F.t = Math.min(F.T, F.t + dt);
    const x = F.t / F.T, e = x * x * x * (x * (x * 6 - 15) + 10), s = e * F.S;
    this.dist = this.goal = Math.min(F.wAt(s) / .8, this.maxDist());
    this.focus.copy(F.from).applyAxisAngle(F.axis, F.angle * clamp(F.uAt(s), 0, 1));
    this.clampLat();
    this.heading = F.h0 + (F.h1 - F.h0) * e;
    this.tiltOffset = F.t0 + (F.t1 - F.t0) * e;
    if (x >= 1) { this.focus.copy(F.dest); this.clampLat(); this.dist = this.goal = F.d1; F.done(true); }
  }
  stop() { this.flight?.done(false); this.spin.set(0, 0, 0); }

  // ---- input ----------------------------------------------------------------------------------------------

  zoomBy(k, x = this.w / 2 + this.shift.x, y = this.h / 2 + this.shift.y) {
    if (this.flight) this.stop();
    this.spin.set(0, 0, 0);
    this.goal = clamp(this.goal * k, this.minDist(), this.maxDist());
    const same = this.zoomAt && Math.hypot(this.zoomAt.x - x, this.zoomAt.y - y) < 3;
    if (same) return;
    const dir = V(), ok = this.hit(x, y, dir);
    this.zoomAt = ok && this.hitDist < this.dist * 8 ? { dir, r: this.surface.radius(dir), x, y } : null;
  }

  grab(x, y) {
    const dir = V(), ok = this.hit(x, y, dir);
    this.hold = ok && this.hitDist < this.dist * 6 ? { dir, r: this.surface.radius(dir) } : null;
    this.spin.set(0, 0, 0); this.zoomAt = null; this.trail = [];
    this.last = { x, y };
  }
  drag(x, y) {
    const dx = x - this.last.x, dy = y - this.last.y, old = this._drag || (this._drag = V());
    old.copy(this.focus);
    const per = 2 * Math.tan(this.fov / 2 * DEG) * this.dist / this.h;         // world units per pixel at the focus
    const far = Math.hypot(dx, dy) * per * 5;                                   // grazing rays must not fling the view
    if (!this.hold || !this.keep(this.hold.dir, this.hold.r, x, y, far)) {
      const c = 1 / Math.max(.25, Math.cos(this.tilt()));
      const rot = this._t[0].copy(this.right).multiplyScalar(-dx * per);
      rot.addScaledVector(this._t[1].crossVectors(this.focus, this.right), dy * per * Math.min(c, 2.5));
      this.turn(this._t[1].crossVectors(this.focus, rot));
      this.pose();
      this.hold = null;
    }
    this.last.x = x; this.last.y = y;
    const step = V().crossVectors(old, this.focus);
    this.trail.push({ t: performance.now(), step });
    if (this.trail.length > 6) this.trail.shift();
  }
  release() {
    const now = performance.now(), tr = (this.trail || []).filter(e => now - e.t < 90);
    if (tr.length > 1 && !this.calm) {
      const span = Math.max(.016, (now - tr[0].t) / 1000);
      this.spin.set(0, 0, 0);
      for (const e of tr) this.spin.add(e.step);
      this.spin.divideScalar(span);
      const cap = Math.min(2.5, this.dist * 2.5);
      if (this.spin.length() > cap) this.spin.setLength(cap);
    }
    this.hold = null;
  }

  listen() {
    const el = this.dom, P = this.pointers, off = this.offs = [];
    const on = (t, k, fn, o) => { t.addEventListener(k, fn, o); off.push(() => t.removeEventListener(k, fn, o)); };
    const at = e => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    el.style.touchAction = 'none';
    let press = null, pinch = null, tap = 0;

    on(el, 'pointerdown', e => {
      if (!this.enabled) return;
      const [x, y] = at(e);
      try { el.setPointerCapture(e.pointerId); } catch { /* synthetic events in tests */ }
      P.set(e.pointerId, { x, y });
      if (this.flight) this.stop();
      if (P.size === 1) {
        press = { x, y, t: performance.now(), button: e.button, turn: e.button === 2 || e.button === 1 || e.ctrlKey, id: e.pointerId };
        press.tool = !press.turn && this.tool?.down?.(x, y, e) === true;
        if (!press.tool) { this.grab(x, y); this.dragging = true; }
      } else if (P.size === 2) {
        if (press?.tool) { this.tool?.cancel?.(); press.tool = false; }
        if (press) press.many = true;
        const [a, b] = [...P.values()];
        pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), a: Math.atan2(b.y - a.y, b.x - a.x), mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2, mode: this.zoom > .04 ? null : 'pinch' };
        this.grab((a.x + b.x) / 2, (a.y + b.y) / 2);
      }
    });
    on(el, 'pointermove', e => {
      const [x, y] = at(e), p = P.get(e.pointerId);
      this.mouse = { x, y, touch: e.pointerType === 'touch' };
      if (!p) { this.tool?.hover?.(x, y, e); return; }
      const dx = x - p.x, dy = y - p.y;
      p.x = x; p.y = y;
      if (P.size === 2 && pinch) {
        const [a, b] = [...P.values()], d = Math.hypot(a.x - b.x, a.y - b.y), ang = Math.atan2(b.y - a.y, b.x - a.x), mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
        if (!pinch.mode) {             // two fingers together tilt; apart, closer or twisting they pinch. Wait to see which
          const spread = Math.max(Math.abs(d - pinch.d), Math.abs(Math.atan2(Math.sin(ang - pinch.a), Math.cos(ang - pinch.a))) * d * .5), moved = Math.hypot(mx - pinch.mx, my - pinch.my);
          if (spread < 12 && moved < 14) return;
          pinch.mode = spread >= moved ? 'pinch' : 'tilt';
          pinch.d = Math.max(20, d); pinch.a = ang; pinch.mx = mx; pinch.my = my;
          this.grab(mx, my);
          return;
        }
        if (pinch.mode === 'tilt') {
          this.tiltBy((pinch.my - my) * .006); this.heading += (mx - pinch.mx) * .006;
          pinch.mx = mx; pinch.my = my;
          return;
        }
        this.dist = this.goal = clamp(this.dist * pinch.d / Math.max(20, d), this.minDist(), this.maxDist());
        let tw = ang - pinch.a; tw = Math.atan2(Math.sin(tw), Math.cos(tw));
        this.heading -= tw * smooth(0, .12, this.zoom);
        pinch.d = Math.max(20, d); pinch.a = ang;
        this.pose();
        this.drag(mx, my);
        return;
      }
      if (!press || e.pointerId !== press.id) return;
      if (!press.moved && Math.hypot(x - press.x, y - press.y) < (e.pointerType === 'touch' ? 9 : 4)) { p.x -= dx; p.y -= dy; return; }
      press.moved = true;
      if (press.tool) this.tool?.move?.(x, y, e);
      else if (press.turn) { this.heading += dx * .006; this.tiltBy(-dy * .005); }
      else this.drag(x, y);
    });
    const up = e => {
      if (!P.delete(e.pointerId)) return;
      const [x, y] = at(e);
      if (P.size === 1) { const [q] = P.values(); pinch = null; this.grab(q.x, q.y); if (press) press.id = [...P.keys()][0]; return; }
      if (P.size) return;
      this.dragging = false; pinch = null;
      const pr = press; press = null;
      if (!pr) return;
      if (pr.tool) { this.tool?.up?.(x, y, e); return; }
      if (e.type === 'pointercancel') return;
      if (!pr.moved && !pr.many) {
        const now = performance.now();
        if (pr.turn) { this.bus.emit('menu', { x, y }); return; }
        if (now - tap < 320 && this.tapAt && Math.hypot(x - this.tapAt.x, y - this.tapAt.y) < 24) { tap = 0; this.zoomBy(.3, x, y); this.bus.emit('dbltap', { x, y }); return; }
        tap = now; this.tapAt = { x, y };
        this.bus.emit('tap', { x, y, touch: e.pointerType === 'touch', shift: e.shiftKey });
      } else if (!pr.turn) this.release();
    };
    on(el, 'pointerup', up); on(el, 'pointercancel', up);
    on(el, 'pointerleave', () => { this.mouse = null; });
    on(el, 'contextmenu', e => e.preventDefault());
    on(el, 'wheel', e => {
      e.preventDefault();
      if (!this.enabled) return;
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
