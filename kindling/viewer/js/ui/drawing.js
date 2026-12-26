// A machine as a workshop drawing: undyed line on indigo, washed with the colour of each material, turning at the
// speeds the workshop measured. Every part is made of prisms, and a part never leaves its own block, so drawing the
// blocks from back to front and each prism's near faces is exact enough without a depth buffer.
//
//   const d = new MachineDrawing(canvas, design, {mats, W, H}); d.draw(seconds); d.yaw += .1; d.focus = 'gear' | null
//   thumb(ctx, design, w, h)      a still, cached canvas
import { pencil } from './kit.js';

const TAU = Math.PI * 2, NX = 6, NY = 5, NZ = 4;
const AXIS = [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]];        // orient -> axis, sign

const ring = (n, r, phase = 0) => Array.from({ length: n }, (_, i) => [Math.cos(TAU * i / n + phase) * r, Math.sin(TAU * i / n + phase) * r]);
const rect = (w, h, x = 0, y = 0) => [[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]];
const cog = (teeth, r, d) => { const p = []; for (let i = 0; i < teeth; i++) for (const [a, q] of [[-.27, r - d], [-.16, r], [.16, r], [.27, r - d]]) p.push([Math.cos(TAU * (i + a) / teeth) * q, Math.sin(TAU * (i + a) / teeth) * q]); return p; };

// part -> prisms {p: outline in the plane across the axis, a, b: extent along it, round, turn, slide, tone}
const S = (p, a, b, o = {}) => ({ p, a, b, ...o });
const rod = (a, b, r = .085) => S(ring(8, r), a, b, { round: true, turn: 1 });
const SHAPES = {
  beam: [S(rect(.26, .26), -.5, .5)],
  plate: [S(rect(1, 1), -.09, .09)],
  shaft: [rod(-.5, .5)],
  wheel: [rod(-.5, -.1), S(ring(18, .48), -.1, .1, { turn: 1, spokes: 4 }), rod(.1, .5)],
  gear: [rod(-.5, -.1), S(cog(12, .49, .085), -.1, .1, { turn: 1, spokes: 4 }), rod(.1, .5)],
  pinion: [rod(-.5, -.16), S(cog(7, .27, .075), -.16, .16, { turn: 1 }), rod(.16, .5)],
  crank: [rod(-.5, -.2), S(rect(.16, .46, 0, .15), -.2, -.08, { turn: 1 }), S(ring(8, .06).map(([x, y]) => [x, y + .3]), -.08, .2, { turn: 1, round: true }), S(rect(.16, .46, 0, .15), .2, .32, { turn: 1 }), rod(.32, .5)],
  paddle: [rod(-.5, .5), ...[0, 1, 2].map(i => S(rect(.05, .96), -.4, .4, { turn: 1, phase: i * Math.PI / 3, faint: true }))],
  handle: [rod(-.5, 0), S(rect(.1, .5, 0, .2), 0, .1, { turn: 1 }), S(ring(8, .06).map(([x, y]) => [x, y + .4]), .1, .46, { turn: 1, round: true })],
  hammer: [S(rect(.14, .14), -.5, .1, { slide: .16 }), S(rect(.52, .52), .1, .44, { slide: .16 })],
  blade: [rod(-.5, -.025), S(cog(22, .49, .06), -.025, .025, { turn: 1 }), rod(.025, .5)],
  stone: [rod(-.5, -.17), S(ring(18, .48), -.17, .17, { turn: 1, round: true, eye: true }), rod(.17, .5)],
  screw: [S(ring(14, .44), -.5, .5, { turn: 1, round: true, helix: true })],
  drum: [S(ring(14, .47), -.5, -.4, { turn: 1, round: true }), S(ring(14, .34), -.4, .4, { turn: 1, round: true, rope: true }), S(ring(14, .47), .4, .5, { turn: 1, round: true, eye: true })],
  vessel: [S(ring(16, .46), -.46, .46, { round: true, bands: true, up: true })],
  pipe: [S(ring(10, .17), -.5, .5, { round: true })],
  valve: [S(ring(10, .17), -.5, -.15, { round: true }), S(ring(12, .29), -.15, .15, { round: true }), S(ring(10, .17), .15, .5, { round: true })],
  piston: [S(ring(14, .36), -.5, .12, { round: true }), S(ring(8, .09), .12, .5, { slide: .1, round: true })],
  grate: [S(rect(.96, .96), -.48, -.3, { up: true }), ...[-.3, 0, .3].map(x => S(rect(.12, .9, x, 0), -.3, -.18, { up: true })), S(ring(3, 0), 0, 0, { fire: true, up: true })],
  weight: [S(rect(.78, .78), -.4, .4), S(rect(.12, .12), .4, .5)],
  spring: [S(ring(12, .28), -.5, .5, { round: true, helix: true, thin: true })]
};

/** Wash colours by what a stuff is. props order as in core/names.py. */
export function washOf(m) {
  if (!m) return [122, 124, 122];
  if (m.slot < 4) return [[176, 126, 72], [206, 188, 142], [196, 160, 84], [142, 92, 66]][m.slot];
  const p = m.props || [], t = (m.text || '').toLowerCase();
  const named = [[/red|brick|copper/, [168, 88, 62]], [/gold|yellow|bronze/, [190, 148, 70]], [/black|coal/, [66, 66, 72]], [/pale|white|glass|clear/, [186, 190, 178]], [/clay|plaster/, [172, 126, 92]], [/iron|dark/, [104, 112, 122]]].find(([re]) => re.test(t));
  if (named) return named[1];
  return p[7] > .4 ? [138, 146, 152] : [150, 142, 128];
}

const V = new Float64Array(3);
export class MachineDrawing {
  constructor(canvas, design, { mats = [], W = 320, H = 260, names, paper = [31, 45, 60], line = '#efe7d6', bare = false } = {}) {
    Object.assign(this, { canvas, design, W, H, paper, line, bare });
    this.yaw = -.62; this.pitch = .5; this.focus = null; this.slow = 1;
    this.blocks = [];
    let lo = [9, 9, 9], hi = [-1, -1, -1];
    design.part.forEach((p, i) => {
      if (!p) return;
      const x = Math.floor(i / 20), y = Math.floor(i / 4) % 5, z = i % 4, name = names?.[p] || 'beam', w = design.omega?.[i] || 0;
      this.blocks.push({ x, y, z, name, o: AXIS[design.orient[i]] || AXIS[0], w, wash: washOf(mats.findLast?.(m => m.slot === design.mat[i]) || mats.find(m => m.slot === design.mat[i])) });
      lo = lo.map((v, k) => Math.min(v, [x, y, z][k])); hi = hi.map((v, k) => Math.max(v, [x, y, z][k]));
    });
    // parts that slide take their pace from the fastest thing turning beside them
    for (const b of this.blocks) if (['hammer', 'piston'].includes(b.name) && !b.w)
      for (const c of this.blocks) if (Math.abs(c.x - b.x) + Math.abs(c.y - b.y) + Math.abs(c.z - b.z) <= 2 && Math.abs(c.w) > Math.abs(b.w)) b.w = c.w;
    this.mid = lo.map((v, k) => (v + hi[k]) / 2);
    this.span = lo.map((v, k) => hi[k] - v + 1);
  }
  get moving() { return this.blocks.some(b => b.w); }
  parts() { const m = new Map(); for (const b of this.blocks) m.set(b.name, (m.get(b.name) || 0) + 1); return [...m].sort((a, b) => b[1] - a[1]); }

  draw(time) { for (const s = this.drawing(time); !s.next().done;); }
  /** The same in small steps. */
  * drawing(time) {
    const { W, H, blocks } = this, c = this.c = pencil(this.canvas, W, H);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const [ax, ay, az] = this.span, wide = Math.abs(cy) * ax + Math.abs(sy) * az, tall = ay * cp + (Math.abs(sy) * ax + Math.abs(cy) * az) * sp;
    const k = this.k = Math.min((W - (this.bare ? 6 : 36)) / wide, (H - (this.bare ? 6 : 44)) / tall), M = this.mid;
    const X = (x, z) => W / 2 + (x * cy + z * sy) * k, Y = (x, y, z) => H / 2 - (y * cp - (-x * sy + z * cy) * sp) * k;
    this.cam = { cy, sy, cp, sp };
    this.P = v => [X(v[0] - M[0], v[2] - M[2]), Y(v[0] - M[0], v[1] - M[1], v[2] - M[2])];
    this.depth = v => (-v[0] * sy + v[2] * cy) * cp + v[1] * sp;            // larger is nearer
    this.near = n => (-n[0] * sy + n[2] * cy) * cp + n[1] * sp;
    c.lineJoin = 'round'; c.lineCap = 'round';
    if (!this.bare) this.floor(c);
    blocks.sort((a, b) => this.depth([a.x, a.y, a.z]) - this.depth([b.x, b.y, b.z]));
    for (const b of blocks) { this.block(b, time); yield; }
  }
  floor(c) {
    const [ax, , az] = this.span, M = this.mid, y = M[1] - this.span[1] / 2, e = .7;
    const q = (x, z) => this.P([M[0] + x, y, M[2] + z]);
    c.strokeStyle = 'rgba(239,231,214,.16)'; c.lineWidth = 1; c.beginPath();
    for (let i = 0; i <= ax; i++) { const a = q(i - ax / 2, -az / 2 - e), b = q(i - ax / 2, az / 2 + e); c.moveTo(...a); c.lineTo(...b); }
    for (let i = 0; i <= az; i++) { const a = q(-ax / 2 - e, i - az / 2), b = q(ax / 2 + e, i - az / 2); c.moveTo(...a); c.lineTo(...b); }
    c.stroke();
  }
  block(b, time) {
    const parts = SHAPES[b.name] || SHAPES.beam, w = Math.sign(b.w) * Math.min(5, Math.abs(b.w)) * this.slow, dim = this.focus && this.focus !== b.name;
    const list = parts.map(s => {
      const [axis, sg] = s.up ? [1, 1] : b.o, mid = (s.a + s.b) / 2 * sg, v = [b.x, b.y, b.z];
      v[axis] += mid;
      return { s, axis, sg, d: this.depth(v) };
    }).sort((p, q) => p.d - q.d);
    for (const { s, axis, sg } of list) this.prism(b, s, axis, sg, w * time, dim);
  }
  prism(b, s, axis, sg, angle, dim) {
    const c = this.c, u = (axis + 1) % 3, v = (axis + 2) % 3, o = [b.x, b.y, b.z];
    if (s.fire) return this.fire(b, dim);
    // turning about +axis is from u to v, whichever way the part points
    const th = (s.turn ? angle : 0) + (s.phase || 0) + ((b.name === 'gear' || b.name === 'pinion') && (b.x + b.y + b.z) % 2 ? Math.PI / 12 : 0);
    const ct = Math.cos(th), st = Math.sin(th), off = s.slide ? Math.sin(angle) * s.slide - s.slide * .3 : 0;
    const n = s.p.length, A = [], B = [], N = [];
    const at = (p, t) => { const q = [...o]; q[u] += p[0] * ct - p[1] * st; q[v] += p[0] * st + p[1] * ct; q[axis] += t; return q; };
    const ta = (s.a + off) * sg, tb = (s.b + off) * sg, t0 = Math.min(ta, tb), t1 = Math.max(ta, tb);
    for (const p of s.p) { A.push(this.P(at(p, t0))); B.push(this.P(at(p, t1))); }
    for (let i = 0; i < n; i++) {
      const p = s.p[i], q = s.p[(i + 1) % n], dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy) || 1, nn = [0, 0, 0];
      const nx = dy / l, ny = -dx / l;
      nn[u] = nx * ct - ny * st; nn[v] = nx * st + ny * ct;
      N.push(nn);
    }
    const face = N.map(q => this.near(q) > 0), ax = [0, 0, 0]; ax[axis] = 1;
    const top = this.near(ax) > 0, cap = top ? B : A;
    const ink = dim ? .22 : 1, fat = this.bare ? .7 : 1;
    const color = nn => {
      const l = .62 + .3 * nn[1] + .2 * (nn[0] * .5 + nn[2] * .6), k = dim ? .12 : .74, P = this.paper;
      return `rgb(${b.wash.map((x, i) => Math.round(P[i] + (Math.min(255, x * l * 1.12) - P[i]) * k)).join(',')})`;
    };
    c.strokeStyle = this.line; c.lineWidth = fat;
    const order = s.round ? null : [...N.keys()].sort((i, j) => (A[i][1] + B[i][1]) - (A[j][1] + B[j][1]));
    for (let q = 0; q < n; q++) {
      const i = order ? order[q] : q, j = (i + 1) % n;
      if (!face[i]) continue;
      c.fillStyle = color(N[i]); c.globalAlpha = s.faint && !dim ? .86 : 1;
      c.beginPath(); c.moveTo(...A[i]); c.lineTo(...A[j]); c.lineTo(...B[j]); c.lineTo(...B[i]); c.closePath(); c.fill();
      if (s.round) { c.strokeStyle = c.fillStyle; c.lineWidth = .8; c.stroke(); c.strokeStyle = this.line; c.lineWidth = fat; }
      else { c.globalAlpha = .8 * ink * (n > 12 ? .45 : 1); c.stroke(); }
    }
    c.globalAlpha = .85 * ink;
    if (s.round) {
      c.beginPath();
      for (let i = 0; i < n; i++) if (face[i] !== face[(i + n - 1) % n]) { c.moveTo(...A[i]); c.lineTo(...B[i]); }       // silhouette
      const far = top ? A : B;
      for (let i = 0; i < n; i++) if (face[i]) { c.moveTo(...far[i]); c.lineTo(...far[(i + 1) % n]); }
      c.stroke();
      if (s.helix || s.rope || s.bands) this.wrap(s, A, B, face, n, ink, angle);
    }
    const an = [0, 0, 0]; an[axis] = top ? 1 : -1;
    c.globalAlpha = 1; c.fillStyle = s.bands ? (dim ? 'rgb(36,50,66)' : 'rgb(30,42,54)') : color(an);
    c.beginPath(); cap.forEach((p, i) => i ? c.lineTo(...p) : c.moveTo(...p)); c.closePath(); c.fill();
    c.globalAlpha = .9 * ink; c.stroke();
    if (s.spokes || s.eye) {
      const mid = this.P(at([0, 0], top ? t1 : t0));
      c.globalAlpha = .55 * ink; c.beginPath();
      for (const r of s.spokes ? [.74, .24] : [.24]) s.p.forEach((p, i) => { if (n > 24 && i % 4) return; const l = Math.hypot(...p), q = this.P(at([p[0] / l * .49 * r, p[1] / l * .49 * r], top ? t1 : t0)); i ? c.lineTo(...q) : c.moveTo(...q); });
      for (let i = 0; i < 4; i++) { const a = TAU * i / 4, e = this.P(at([Math.cos(a) * .36, Math.sin(a) * .36], top ? t1 : t0)); if (s.spokes) { c.moveTo(...mid); c.lineTo(...e); } }
      if (s.eye) { const e = this.P(at([0, .44], top ? t1 : t0)); c.moveTo(...this.P(at([0, .2], top ? t1 : t0))); c.lineTo(...e); }
      c.stroke();
    }
    c.globalAlpha = 1;
  }
  /** Threads of a screw, turns of rope, hoops of a pot. */
  wrap(s, A, B, face, n, ink, angle) {
    const c = this.c, turns = s.helix ? (s.thin ? 6 : 3) : s.rope ? 7 : 3, lerp = (i, t) => [A[i][0] + (B[i][0] - A[i][0]) * t, A[i][1] + (B[i][1] - A[i][1]) * t];
    c.globalAlpha = (s.helix ? .9 : .45) * ink; c.beginPath();
    for (let i = 0; i < n; i++) {
      if (!face[i]) continue;
      const j = (i + 1) % n;
      for (let k = s.helix ? -1 : 0; k < turns; k++) {
        const a = s.helix ? (k + i / n) / turns : (k + .5) / turns, b = s.helix ? (k + (i + 1) / n) / turns : a;
        if (a < 0 || b > 1) continue;
        c.moveTo(...lerp(i, a)); c.lineTo(...lerp(j, b));
      }
    }
    c.stroke();
  }
  fire(b, dim) {
    const c = this.c, [x, y] = this.P([b.x, b.y - .15, b.z]), r = this.k * .34;
    if (dim) return;
    for (const [q, col] of [[1, 'rgba(196,84,48,.85)'], [.55, 'rgba(236,180,92,.95)']]) {
      c.fillStyle = col; c.beginPath(); c.moveTo(x - r * q, y);
      c.quadraticCurveTo(x - r * q * .9, y - r * q * .8, x - r * .15 * q, y - r * 1.5 * q);
      c.quadraticCurveTo(x + r * .1 * q, y - r * .8 * q, x + r * .5 * q, y - r * 1.05 * q);
      c.quadraticCurveTo(x + r * q, y - r * .5 * q, x + r * q, y); c.closePath(); c.fill();
    }
  }
}

const thumbs = new WeakMap();
/** The canvas is handed out empty and filled in the spare time of the next pictures, one machine after another. */
export function thumb(ctx, design, w = 64, hh = 52) {
  let m = thumbs.get(ctx.data);
  if (!m) thumbs.set(ctx.data, m = new Map());
  const key = `${design.id}.${design.step}.${w}`, out = document.createElement('canvas'), dpr = Math.min(3, devicePixelRatio || 1);
  out.width = Math.round(w * dpr); out.height = Math.round(hh * dpr); out.style.width = w + 'px'; out.style.height = hh + 'px'; out.className = 'thumb';
  out.setAttribute('aria-hidden', 'true');
  const copy = to => to.getContext('2d').drawImage(m.get(key).cv, 0, 0);       // the same machine may be shown twice
  let t = m.get(key);
  if (t?.cv) { copy(out); return out; }
  if (!t) m.set(key, t = { cv: null, wait: [] });
  t.wait.push(out);
  ctx.chore(`thumb ${key}`, function* () {
    if (!ctx.app.opts.shot && !t.wait.some(c => c.isConnected)) { m.delete(key); return; }          // the panel was closed meanwhile
    const cv = document.createElement('canvas'), d = new MachineDrawing(cv, design, { mats: ctx.data.mats, names: ctx.data.manifest.names.parts, W: w, H: hh, bare: true });
    yield; yield* d.drawing(0); yield; t.cv = cv; t.wait.forEach(copy); t.wait = [];
    if (m.size > 200) m.delete(m.keys().next().value);
  });
  return out;
}
