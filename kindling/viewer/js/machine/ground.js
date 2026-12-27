// The trodden earth under machines: a small height mesh with a painted skin that fades out into whatever ground the
// planet has there. The paint is an ordinary 2D canvas, so yards, footpaths, soot and sawdust are brush strokes.
import * as THREE from 'three';
import { LIGHT } from './shade.js';
import { hash } from './kit.js';

export class Ground {
  /** `tiles` squares of `size` metres with `n` x `n` cells; `px` canvas pixels along an edge of one. One draw call. */
  constructor(yard, parent, { size = 44, n = 24, px = 512, tiles = 1 } = {}) {
    const cols = Math.ceil(Math.sqrt(tiles)), rows = Math.ceil(tiles / cols), s = n + 1;
    Object.assign(this, { size, n, px, tiles, cols, rows });
    const pos = this.pos = new Float32Array(tiles * s * s * 3), uv = new Float32Array(tiles * s * s * 2), idx = new Uint16Array(tiles * n * n * 6);
    let q = 0;
    this.axis = Float32Array.from({ length: s }, (_, i) => { const t = 2 * i / n - 1; return size / 2 * (t * .55 + t * t * t * .45); });   // finer in the middle
    for (let t = 0; t < tiles; t++) for (let j = 0; j < s; j++) for (let i = 0; i < s; i++) {
      const k = (t * s + j) * s + i; uv[k * 2] = (this.axis[i] / size + .5 + t % cols) / cols; uv[k * 2 + 1] = (this.axis[j] / size + .5 + Math.floor(t / cols)) / rows;
      if (i < n && j < n) { idx.set([k, k + s, k + s + 1, k, k + s + 1, k + 1], q); q += 6; }
    }
    const g = this.geo = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(tiles * s * s * 3).map((_, i) => i % 3 === 1 ? 1 : 0), 3)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); g.setIndex(new THREE.BufferAttribute(idx, 1));
    this.canvas = document.createElement('canvas'); this.canvas.width = px * cols; this.canvas.height = px * rows;
    this.g = this.canvas.getContext('2d');
    this.tex = new THREE.CanvasTexture(this.canvas); this.tex.flipY = false; this.tex.premultiplyAlpha = true; this.tex.colorSpace = THREE.NoColorSpace; this.tex.anisotropy = 4;
    this.mat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, defines: { LAMPS: yard.lamps }, uniforms: { ...yard.u, uSkin: { value: this.tex }, uThere: { value: 1 } }, transparent: true, depthWrite: true,
      polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      vertexShader: 'precision highp float; out vec3 vP, vN; out vec2 vS; void main() { vP = position; vN = normal; vS = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
      fragmentShader: `${LIGHT}
        in vec3 vP, vN; in vec2 vS; uniform sampler2D uSkin; uniform float uSnow, uThere; out vec4 o;
        void main() {
          vec4 t = texture(uSkin, vS); if (t.a < .01) discard;
          vec3 c = t.rgb / t.a; c = c * (c * (c * .305306011 + .682171111) + .012522878);
          float fw = length(fwidth(vP.xz)), fine = clamp(1.4 - fw * 14., 0., 1.);
          vec2 p = vP.xz; float a = noise(vec3(p * .9, 1.)), b = noise(vec3(p * 5.3, 2.)), d = noise(vec3(p * 27., 3.));
          float edge = smoothstep(.05, .95, t.a + (a * .5 + b * .35 + d * .25 * fine - .55) * (1. - t.a) * 1.1) * .94 * uThere;
          c *= .80 + .24 * a + .16 * b + .16 * (d - .5) * fine;
          float peb = smoothstep(.79, .84, noise(vec3(p * 31., 7.))) * fine; c = mix(c, vec3(.19, .17, .145), peb * .6);
          vec3 N = normalize(vN + vec3(noise(vec3(p * 9., 4.)) - .5, 0., noise(vec3(p * 9., 9.)) - .5) * .5 * fine + vec3(b - .5, 0., a - .5) * .15);
          c = mix(c, vec3(.80, .84, .88), uSnow * smoothstep(.25, .6, a * .6 + b * .5 + .15) * .9);
          vec3 col = c * diffuseLight(vP, N, 1., sunlight(vP, vec3(0., 1., 0.)), .1);
          vec4 q = linearToOutputTexel(vec4(finish(col), 1.)); o = vec4(q.rgb * edge, edge);
        }`
    });
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = 5; this.mesh.visible = false; parent.add(this.mesh);
  }
  /** Lay tile t centred on (cx, cz), following height(x, z) in metres. */
  shape(height, t = 0, cx = 0, cz = 0) {
    const { n, pos, axis } = this, s = n + 1, b = t * s * s, N = this.geo.attributes.normal.array;
    for (let j = 0; j < s; j++) for (let i = 0; i < s; i++) { const k = (b + j * s + i) * 3; pos[k] = cx + axis[i]; pos[k + 2] = cz + axis[j]; pos[k + 1] = height(pos[k], pos[k + 2]); }
    for (let j = 0; j < s; j++) for (let i = 0; i < s; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(n, i + 1), j0 = Math.max(0, j - 1), j1 = Math.min(n, j + 1), k = (b + j * s + i) * 3, y = (a, c) => pos[(b + c * s + a) * 3 + 1];
      const dx = (y(i1, j) - y(i0, j)) / (axis[i1] - axis[i0]), dz = (y(i, j1) - y(i, j0)) / (axis[j1] - axis[j0]), l = 1 / Math.hypot(dx, 1, dz);
      N[k] = -dx * l; N[k + 1] = l; N[k + 2] = -dz * l;
    }
    this.geo.attributes.position.needsUpdate = this.geo.attributes.normal.needsUpdate = true;
    this.mesh.visible = true;
  }
  /** Show the first `k` tiles only. */
  count(k) { this.geo.setDrawRange(0, k * this.n * this.n * 6); this.mesh.visible = k > 0; }
  /** How much of it all is there, 0..1. */
  fade(t) { this.mat.uniforms.uThere.value = t; }
  // ---- painting, in metres from the middle of a tile --------------------------------------------------------------
  begin(t = 0) {
    const { g, px, size, cols } = this, x = t % cols * px, y = Math.floor(t / cols) * px;
    if (this.open) g.restore(); this.open = true; g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.beginPath(); g.rect(x, y, px, px); g.clip(); g.clearRect(x, y, px, px);
    g.setTransform(px / size, 0, 0, px / size, x + px / 2, y + px / 2); return this;
  }
  spot(x, z, r, rgb, a = 1, hard = .45, sx = 1, turn = 0) {
    const g = this.g, c = rgb.join(','); g.save(); g.translate(x, z); g.rotate(-turn); g.scale(sx, 1);
    const w = g.createRadialGradient(0, 0, 0, 0, 0, r); w.addColorStop(0, `rgba(${c},${a})`); w.addColorStop(hard, `rgba(${c},${a})`); w.addColorStop(1, `rgba(${c},0)`);
    g.fillStyle = w; g.fillRect(-r, -r, r * 2, r * 2); g.restore(); return this;
  }
  /** A ragged patch made of overlapping spots. */
  patch(x, z, r, rgb, a = 1, seed = 1, sx = 1, turn = 0) {
    this.spot(x, z, r, rgb, a, .4, sx, turn);
    for (let i = 0; i < 9; i++) { const t = i * .7 + hash(seed, i) * .6, q = r * (.55 + .35 * hash(seed, i, 1)), c = Math.cos(turn), s = Math.sin(turn), u = Math.cos(t) * q * sx, w = Math.sin(t) * q; this.spot(x + u * c + w * s, z - u * s + w * c, r * (.35 + .3 * hash(seed, i, 2)), rgb, a * .7, .2); }
    return this;
  }
  path(pts, w, rgb, a = .8) {
    const g = this.g; g.save(); g.lineCap = g.lineJoin = 'round';
    for (const [k, q] of [[1.7, .22], [1.25, .35], [.8, .6]]) { g.strokeStyle = `rgba(${rgb.join(',')},${a * q})`; g.lineWidth = w * k; g.beginPath(); g.moveTo(...pts[0]); for (let i = 1; i < pts.length - 1; i++) { const m = [(pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2]; g.quadraticCurveTo(...pts[i], ...m); } g.lineTo(...pts[pts.length - 1]); g.stroke(); }
    g.restore(); return this;
  }
  /** Rub out everything on the far side of a line: it passes at `dist` from (0, 0) along the unit normal (nx, nz). */
  wipe(nx, nz, dist, soft = 1.6) {
    const g = this.g; g.save(); g.rotate(Math.atan2(nz, nx)); g.globalCompositeOperation = 'destination-out';
    const w = g.createLinearGradient(dist - soft, 0, dist, 0); w.addColorStop(0, '#0000'); w.addColorStop(1, '#000f'); g.fillStyle = w; g.fillRect(dist - soft, -this.size, this.size * 2, this.size * 2); g.restore(); return this;
  }
  end() { this.g.restore(); this.open = false; this.tex.needsUpdate = true; return this; }
  dispose() { this.mesh.parent?.remove(this.mesh); this.geo.dispose(); this.mat.dispose(); this.tex.dispose(); }
}
