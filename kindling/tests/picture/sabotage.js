// Is the exam worth trusting? Each entry here breaks the viewer on purpose, in a copy, the way it was broken once or could be. The exam must notice.
//   node tests/picture/sabotage.js --check                                    do all of them still fit the program? (no browser, a second; tests/test_picture.py runs it)
//   node tests/picture/sabotage.js --list
//   node tests/picture/sabotage.js --make <name> <folder>                     a broken copy to look at
//   tools/look.sh node tests/picture/sabotage.js --run <name,name|all> --clean <out of an exam of the sound viewer> [--out folder] [--books folder] [--wide] [--first] [--only jobs]
//        breaks a copy, runs the jobs named with it, and prints what fails there that did not fail on the sound viewer. Results stay in --out/results.json.
//        --first: stop at the first job that notices. --wide: all jobs, not only those named with it.
// `edits`: [file under viewer/js, text that occurs there exactly once, text to put there]. `jobs`: where it ought to show, as --only takes them; `full`: the same in the full set, run after them.
// When the program changes and an entry no longer fits, mend the entry: do not delete it.
const fs = require('fs'), path = require('path'), { spawn } = require('child_process'), root = path.resolve(__dirname, '../..');
const REGION = 'layers/region.js', FLOWS = 'layers/flows.js', RS = 'shaders/region.js', FS_ = 'shaders/flows.js', GS = 'shaders/globe-surface.js', SQ = 'layers/squares.js', CAM = 'camera.js', ROADS = 'land/roads.js', MACH = 'layers/machines.js';
const PUT = 'vec3 up = t.Y, rel = stand(t, aA.xy, aC.y, 0.) + (t.X * p.x + t.Z * p.z + up * p.y) * M;', SEEN = '// a river at the very rim of the planet goes: drawn', TREE = 's = tallOf(aU.x, needle) / uTall * mix(.35, 1., vis); { float D', CARD = 's = tallOf(aU.x, needle) / mix(${f(BROAD)}, ${f(FIR)}, needle) * mix(.35, 1., vis)';
const TOWN = 'const R = groundRadius(s.up), w = (i, x, y, z, ww)', KM5 = 'dist * ${f(1 / M)} ', near = (a, b) => `smoothstep(${a}., ${b}., ${KM5})`;

const LIST = [
  // ---- what the owner saw ----
  { name: 'grows', what: 'houses grow with the distance of the camera', edits: [[RS, PUT, PUT.replace('+ (t.X', '+ clamp(away(t, aA.xy) / 700., 1., 6.) * (t.X')]], jobs: ['drawn as large', 'quick/3'] },
  { name: 'second-river', what: 'above 5 km rivers are drawn by a formula of their own', edits: [[GS, SEEN, `rel += b.xyz * (sin(b.w * .021) * 420. + 260.) * ${near(4000, 7000)} * \${f(M)}; ${SEEN}`]], jobs: ['quick/2', 'quick/1'] },
  { name: 'straight-river', what: 'below 1 km a river runs straight through each square of ground', edits: [[SQ, "const keep = [a]; for (let from = a; from < b - 1;) {", 'const keep = [a]; if (t.level > 9) keep.push(b - 1); else for (let from = a; from < b - 1;) {']], jobs: ['quick/3', 'quick/2', 'close/tot/mouth'] },
  { name: 'drowned-roads', what: 'roads do not ask where water is: no bridges, the road on the river bed', edits: [[ROADS, 'crossings.sort((a, b) => a.s - b.s); return {', 'for (let i = 0; i < count; i++) if (kind[i] === 1) { kind[i] = LAND; up[i] = this.land.height(dir[i * 3], dir[i * 3 + 1], dir[i * 3 + 2]); } crossings.length = 0; return {']], jobs: ['flaws/land-whole', 'bridges from above', 'a road goes over', 'close/tot/Brashiog'] },
  { name: 'pole-wall', what: 'the camera stops 6 degrees before the poles', edits: [[CAM, 'this.righting(dt, far);\n    }', 'this.righting(dt, far);\n    }\n    if (Math.abs(f.z) > .9945) { const z = Math.sign(f.z) * .9945, c = V(f.x, f.y, 0); if (c.lengthSq() < 1e-16) c.set(w.x, w.y, 0); c.setLength(Math.sqrt(1 - z * z)); c.z = z; const n = V().crossVectors(f, c), s = n.length(); if (s > 1e-12) this.turn(n.multiplyScalar(Math.asin(s) / s)); }']], jobs: ['straight on over the poles', 'camera', 'pole/'] },
  { name: 'north-up', what: 'below 700 km north is always up, so that it whirls at the poles', edits: [[CAM, '    this.carry();\n    if (this.flight)', '    this.carry(); if (this.dist < 2.3) { const n = V(0, 0, 1).addScaledVector(f, -f.z); if (n.lengthSq() > 1e-16) { w.copy(n.normalize()); this.square(); } }\n    if (this.flight)']], jobs: ['straight on over the poles', 'camera', 'pole/'] },
  // ---- one place ----
  { name: 'river-40m', what: 'below 5 km rivers lie 40 m to one side', edits: [[GS, SEEN, `rel += b.xyz * 40. * (1. - ${near(4900, 5000)}) * \${f(M)}; ${SEEN}`]], jobs: ['quick/2', 'close/tot/mouth'] },
  { name: 'river-of-the-phone', what: 'rivers lie 12 points of the screen off on sharp screens only', edits: [[GS, SEEN, `rel += b.xyz * mpp * 12. * (uDpr > 1.2 ? 1. : 0.) * \${f(M)}; ${SEEN}`]], jobs: ['a sharp screen'] },
  { name: 'tier-town', what: 'a town stands 9 m further east on each better quality', edits: [[REGION, TOWN, 's.dir.copy(P.at.dir).addScaledVector(s.X, ctx.opts.quality * 9 * M).normalize(); ' + TOWN]], jobs: ['on every phone', 'route/'] },
  { name: 'visit-order', what: 'a town is turned by how many towns were visited before it', edits: [[REGION, 's.X.copy(p.at.X); s.Z.copy(p.at.Z);', 's.X.copy(p.at.X); s.Z.copy(p.at.Z); { const a = (tick % 7) * .02; s.X.multiplyScalar(Math.cos(a)).addScaledVector(p.at.Z, Math.sin(a)); s.Z.multiplyScalar(Math.cos(a)).addScaledVector(p.at.X, -Math.sin(a)); }']], jobs: ['route/', 'time/'] },
  { name: 'mark-off', what: 'the ink spot of a town lies in the middle of its cell, not on the town', edits: [[FLOWS, 'q.dir.set(p.x, p.y, p.z); q.up = p.up; towns.push(q);', '{ const c = t.at(r, S.cell) * 3; q.dir.set(grid.xyz[c], grid.xyz[c + 1], grid.xyz[c + 2]); } q.up = p.up; towns.push(q);']], jobs: ['the mark lies', 'a town keeps its lamps'] },
  { name: 'road-drift', what: 'from above 2 km roads lie 60 m to one side', edits: [[FS_, 'vQ = vec2(side * wide / px, wide / px); vRel = rel; gl_Position', 'rel += flat_ * 60. * M * step(2000. * M, dist); vQ = vec2(side * wide / px, wide / px); vRel = rel; gl_Position']], jobs: ['quick/3', 'one road until'] },
  { name: 'coarse-coast', what: 'the shore of coarse ground lies two points further inland', edits: [[SQ, 'shoreline(h, q.coast, o, inland); if (off', 'shoreline(h, q.coast, o, inland) + (t.level < 8 ? 2 : 0); if (off']], jobs: ['globe/mouth', 'ground/shore', 'close/tot/mouth', 'quick/1'], full: ['ladder/tot/mouth/straight/2'] },
  // ---- one size ----
  { name: 'trees-1.6', what: 'trees 1.6 times as large as they say', edits: [[RS, TREE, TREE.replace('mix(.35, 1., vis);', 'mix(.35, 1., vis) * 1.6;')], [RS, CARD, CARD + ' * 1.6']], jobs: ['a far tree', 'close/tot/mouth', 'drawn as large', 'quick/4'] },
  { name: 'houses-1.5', what: 'houses half as large again as they say', edits: [[RS, PUT, PUT.replace('+ (t.X', '+ 1.5 * (t.X')]], jobs: ['drawn as large'] },
  { name: 'giants', what: 'people 2.6 m tall', edits: [['layers/people.js', '* (old ? .96 : 1); p.dress', '* 1.5 * (old ? .96 : 1); p.dress']], jobs: ['crowd', 'drawn as large', 'flaws/near', 'close/tot/Brashiog'] },
  { name: 'wide-roads', what: 'roads twice as wide', edits: [[FS_, 'half_ = side < 0. ? hs.x : hs.y; vE', 'hs *= 2.; half_ = side < 0. ? hs.x : hs.y; vE']], jobs: ['no tree in a road', 'close/tot/Brashiog'] },
  { name: 'machine-1.4', what: 'machines 1.4 times as large as the workshop has them', edits: [[MACH, 'scale(v.set(M * s.R0, M, M * s.R0));', 'scale(v.set(M * s.R0, M, M * s.R0)); for (const p of parts) p.mesh.scale.setScalar(1.4);'], [MACH, 'part.design = L.design; part.mode = mode;', 'part.mesh.scale.setScalar(1.4); part.mesh.updateMatrix(); part.design = L.design; part.mode = mode;']], jobs: ['near-3', 'ui2/machines', 'drawn as large', 'close/tot/Brashiog'] },
  // ---- detail only refines ----
  { name: 'pop-streets', what: 'the streets of a town come at once at 1.6 km', edits: [[REGION, 'paint.update(view, shot());\n    },', 'streetMesh.scale.setScalar(1); if ((dist < 1.6) !== !!U.near) { U.near = dist < 1.6; paint.touch(); } streetMesh.visible &&= dist < 1.6; paint.update(view, shot());\n    },']], jobs: ['quick/3'] },
  { name: 'pop-trees', what: 'a tree ends 900 m from the eye, and no smear of wood takes its place', edits: [[RS, 'if (away < e * .93 || away > g * 1.12) return;', 'if (away > 900. || away < e * .93 || away > g * 1.12) return;']], jobs: ['far woods stand', 'quick/3'] },
  { name: 'near-river-gone', what: 'within 270 m of the eye no river is drawn', edits: [[GS, SEEN, `if (dist < 270. * \${f(M)}) { gl_Position = vec4(2., 2., 2., 1.); return; } ${SEEN}`]], jobs: ['Brashiog/quick/4', 'close/tot/mouth'] },
  { name: 'near-wood-gone', what: 'within 270 m of the eye the ground forgets its woods', edits: [[GS, 'wood = woodCover(forest, grove, loose) * ground, stand', 'wood = woodCover(forest, grove, loose) * ground * step(270., length(vRel) * ${f(1 / M)}), stand']], jobs: ['Brashiog/quick/4'] },
  { name: 'far-roads-gone', what: 'above 12 km no road is drawn', edits: [[FLOWS, 'if (strength < .004) continue; if (q.alive', 'if (strength < .004 || dist > 12) continue; if (q.alive']], jobs: ['zoom/', 'quick/2', 'quick/1'] },
  // ---- one land ----
  { name: 'cube-edge', what: 'each face of the cube is 5 % darker than the one before', edits: [[GS, 'c = air(c, dist, ndv, nl);', 'c = air(c, dist, ndv, nl) * (1. - .05 * vFace);']], jobs: ['ground/join', 'seam/', 'globe-3/seam', 'globe/edges'] },
  { name: 'sunk-ground', what: 'the ground is drawn 2.5 m lower than things stand', edits: [[GS, 'vec3 at = rel + p.xyz', 'rel -= D.xyz * 2.5 * ${f(M)}; vec3 at = rel + p.xyz']], jobs: ['close/tot/mouth'] },
  { name: 'floating', what: 'houses float 1.5 m above the ground', edits: [[RS, PUT, PUT.replace('aC.y, 0.)', 'aC.y, 1.5)')]], jobs: ['drawn as large', 'near-4', 'close/tot/Brashiog'] },
  { name: 'uphill', what: 'rivers climb and fall by 3 m on their way', edits: [['land/land.js', 'const lv = fallTo(', 'const lv = 3 * Math.sin(P[0] * 9000 + P[1] * 7000) + fallTo(']], jobs: ['flaws/land-downhill', 'close/tot/mouth'] },
  { name: 'old-squares', what: 'squares that had come but were not taken in when a god lifted the land are shown all the same: the ground from before', edits: [[SQ, "if (!this.source.touched(changed, e.q)) return true; this.wanted.delete(e.k);", "return true;"]], jobs: ['flaws/land$'] },
  { name: 'late-squares', what: 'squares still being worked out when a god lifted the land are taken for the new land', edits: [['land/index.js', "if (!error && (t.at && !r || this.now !== from && !(t.at && this.unchanged(version, t.at)))) {", "if (!error && t.at && !r) {"]], jobs: ['flaws/land$'] },
  { name: 'short-roads', what: 'every road ends a few points before the town', edits: [[ROADS, 'return { from: s0, to: s1, length: total, n: count,', 'return { from: s0, to: s1, length: total, n: count - 4,']], jobs: ['flaws/land-whole'] },
  { name: 'lost-piece', what: 'one piece of every road is not drawn', edits: [[ROADS, 'at.push({ key: p.key, s: total, len: p.len, turn }); total += p.len;', 'if (at.length !== 2) at.push({ key: p.key, s: total, len: p.len, turn }); total += p.len;']], jobs: ['flaws/land-whole'] },
  { name: 'short-rivers', what: 'rivers end a kilometre before the sea', edits: [['land/rivers.js', 'mouth[r] = k0; W[c]', 'mouth[r] = k0 = Math.max(1, k0 - 6); W[c]']], jobs: ['flaws/land-whole'] },
  { name: 'inland-landings', what: 'the landing stage for the sea stands up the road, not on the shore', edits: [[ROADS, 'place: dir.slice(i * 3, i * 3 + 3), to:', 'place: dir.slice(Math.max(0, i - 4) * 3, Math.max(0, i - 4) * 3 + 3), to:']], jobs: ['flaws/land-whole'] },
  { name: 'dry-jetties', what: 'the jetty of a town stands in the meadow', edits: [['town.js', "put('jetty', shore.x, shore.z,", "put('jetty', shore.x - shore.u * 14, shore.z - shore.v * 14,"]], jobs: ['flaws/land-whole'] },
  { name: 'old-recordings', what: 'a recording without `down` has no rivers', edits: [['land/rivers.js', '  // flood inwards from the sea, lowest rim first; ties by cell number', '  return down;\n  // flood inwards from the sea, lowest rim first; ties by cell number']], jobs: ['flaws/land-downhill', 'flaws/land-lines', 'a road is whole'] },
  // ---- water is respected ----
  { name: 'low-deck', what: 'bridges lie 1 m under the water', edits: [[REGION, 'const p = b.c.place, r = 1 + b.up * RELIEF * M;', 'const p = b.c.place, r = 1 + (b.up - (b.c.deck - b.c.level) - 1) * RELIEF * M;']], jobs: ['bridges from above', 'a road goes over', 'close/tot/Brashiog'] },
  { name: 'huge-boats', what: 'boats twice as large as they say', edits: [[FS_, 'vRel = aAt.xyz + (f * p.x + u * p.y + s * p.z) * M; vN = f * n.x + u * n.y + s * n.z; vD = up;', 'vRel = aAt.xyz + (f * p.x + u * p.y + s * p.z) * M * (1. + uAfloat); vN = f * n.x + u * n.y + s * n.z; vD = up;']], jobs: ['boats on their way tot'] },
  { name: 'boats-ashore', what: 'boats go on over land where the sea ends', edits: [[FLOWS, 'if (u > q.a && u < q.b) sea = q; shore', 'sea = q; shore'], [FLOWS, "if (L && L.water(v.x, v.y, v.z, wat).kind === '') continue;", '']], jobs: ['boats on their way tot'] },
  { name: 'flying-boats', what: 'boats go 2 m above the water', edits: [[FLOWS, 'const R = groundRadius(up), pool', 'const R = groundRadius(up) + (sea ? 2 * M : 0), pool']], jobs: ['boats on their way tot'] },
  { name: 'no-boats', what: 'no boat is ever drawn, and none is told of', edits: [[FLOWS, 'boats.show(nb);', 'boats.show(0);']], jobs: ['boats on their way tot'] },
  { name: 'high-water', what: 'rivers are drawn 2 m above their level, over their banks', edits: [[GS, 'rel += d * (c.x * k * ${f(RELIEF * M)});', 'rel += d * ((c.x * k + 2.) * ${f(RELIEF * M)});']], jobs: ['bridges and banks tot'] },
  { name: 'cart-beside', what: 'carts drive 7 m beside the road', edits: [[FLOWS, 'sea ? 5 : 1.3)', 'sea ? 5 : 7)']], jobs: ['carts keep', 'close/tot/Brashiog'] },
  { name: 'trees-on-roads', what: 'trees grow on the roads', edits: [[REGION, 'if (road?.has(box(x, y, z))) continue;', '']], jobs: ['no tree in a road', 'nothing grows'] },
  { name: 'turned-deck', what: 'bridges stand 25 degrees askew to their road', edits: [[REGION, 'uX: { value: X }, uY: { value: Y }, uZ: { value: Z }, uDye: { value: new THREE.Vector3(.7', 'uX: { value: X.clone().applyAxisAngle(Y, .44) }, uY: { value: Y }, uZ: { value: Z.clone().applyAxisAngle(Y, .44) }, uDye: { value: new THREE.Vector3(.7']], jobs: ['bridges from above', 'close/tot/Brashiog'] },
  // ---- land stays put in time ----
  { name: 'breathing-river', what: 'rivers are twice as wide in one season as in another', edits: [[GS, 'uniform highp sampler2DArray uRiver; uniform vec3 uEyeHi, uEyeLo; uniform float uPx, uDpr;', 'uniform highp sampler2DArray uRiver; uniform vec3 uEyeHi, uEyeLo; uniform float uPx, uDpr, uFlood;'], [GS, '* uDpr, half_ = a.w;', '* uDpr, half_ = a.w * uFlood;'], ['layers/globe.js', 'uPx: { value: .001 }, uDpr: { value: 1 },', 'uPx: { value: .001 }, uDpr: { value: 1 }, uFlood: { value: 1 },'], ['layers/globe.js', 'U.uDpr.value = view.dpr;', 'U.uDpr.value = view.dpr; U.uFlood.value = 1 + (view.t % 4) / 4;']], jobs: ['time/'] },
  // ---- alive, and quick ----
  { name: 'still-machines', what: 'no machine turns', edits: [[MACH, 'it.goal = !it.m.moving', 'it.goal = true']], jobs: ['machines turn'] },
  { name: 'racing-carts', what: 'carts go ten times too fast', edits: [[FLOWS, 'WALK = 1.4; ', 'WALK = 14; ']], jobs: ['carts keep', 'loads are'] },
  { name: 'standing-carts', what: 'carts stand still', edits: [[FLOWS, 'WALK = 1.4; ', 'WALK = 0; ']], jobs: ['carts get on', 'carts keep'] },
  { name: 'never-arrives', what: 'outside of tests houses never fade in: the exam sets the page to `shot`, the owner does not', edits: [[REGION, 's.fade + dt * 1.6', 's.fade + (shot() ? dt : 0) * 1.6']], jobs: ['the page of the owner', 'arrival', 'houses on every phone', 'close/tot/mouth'] },
  { name: 'slow-pictures', what: 'every picture takes 40 ms of work', edits: [['app.js', "    for (const l of this.layers) {\n      if (l.off || !l.update) continue;", "    if (!this.opts.shot || this.frames > 40) for (const t = performance.now(); performance.now() - t < 40;);\n    for (const l of this.layers) {\n      if (l.off || !l.update) continue;"]], jobs: ['pictures are made', 'camera', 'close/tot/mouth'] },
  { name: 'dark-nights', what: 'no lamp is lit in any town', edits: [[REGION, 'glowMesh.visible = glowPool.n > 0 && view.day < .98;', 'glowMesh.visible = false;'], [RS, 'rel = stand(t, aA.xy, aC.y, 0.)', 'rel = stand(t, aA.xy, aC.y, .0)']], jobs: ['ground/lamps', 'globe/night', 'does not flare', 'a town keeps its lamps', 'lies in the light'] },
  { name: 'town-ablaze', what: 'the lamps of a town make its ground as light as day', edits: [[GS, 'c += lights * dark * (1. - over * .7) * uNightGlow;', 'c += (lights + min(1., dot(lights, vec3(4.))) * .5) * dark * (1. - over * .7) * uNightGlow;']], jobs: ['night in a great town'] },
  { name: 'light-nights', what: 'in the dark the land keeps two thirds of its daylight', edits: [[GS, 'max(ice, snow * ground)), c, 1. - dark);', 'max(ice, snow * ground)), c, 1. - dark * .35);']], jobs: ['night in a great town'] },
  // ---- colours, and what must not be seen ----
  { name: 'bare-towns', what: 'the streets, yards and gardens of a town are not painted', edits: [[RS, '&& abs(uOnly - aC.w) > .1) vis = 0.;', '&& abs(uOnly - aC.w) > .1) vis = 0.; vis = 0.;']], jobs: ['a town is found'] },
  { name: 'seam-line', what: 'a dark line two pixels wide lies where faces of the cube meet', edits: [[GS, '  c = air(c, dist, ndv, nl);\n  c += (fract(', '  c = air(c, dist, ndv, nl);\n  if (abs(abs(d.x) - abs(d.y)) < mpp * 1.4 * ${f(M)}) c *= .93;\n  c += (fract(']], jobs: ['ground/join'] },
  { name: 'emerald', what: 'shallow water is green', edits: [[GS, 'const vec3 SHALLOW = vec3(.500,.675,.700)', 'const vec3 SHALLOW = vec3(.420,.720,.560)']], jobs: ['ground/bay'] },
  { name: 'sandy-snow', what: 'snow is beige', edits: [[GS, 'vec3 white = vec3(.850,.880,.915)', 'vec3 white = vec3(.850,.790,.680)']], jobs: ['white snow near'] },
  { name: 'grey-snow', what: 'snow is as dark as wet stone', edits: [[GS, 'vec3 white = vec3(.850,.880,.915)', 'vec3 white = vec3(.500,.520,.540)']], jobs: ['white snow near'] },
  { name: 'beaded-goods', what: 'the line of goods changes its colour every few metres', edits: [['ui/measures.js', 'gl_FragColor = vec4(vC.rgb, a); }`;', 'gl_FragColor = vec4(vC.rgb * (.7 + .3 * step(.4, fract((gl_FragCoord.x + gl_FragCoord.y) / 40.))), a); }`;']], jobs: ['words-goods'] },
  { name: 'restless-names', what: 'a name forgets on which side of its town it stood', edits: [['ui/marks.js', 'was: still || !t.on ? -1 : t.at', 'was: -1']], jobs: ['names while panning tot'] },
  { name: 'river-comes-late', what: 'on coarse ground a river runs 300 m beside its bed: one arrives at a town whose river jumps there seconds later', edits: [['land/land.js', 'const x = P[0] + (c[0] - P[0]) * t, y', 'const x = P[0] + (c[0] - P[0]) * t + (scale > 12 ? .001 : 0), y']], jobs: ['arriving at Rhyniog'] },
  { name: 'short-sight', what: 'when the camera is tilted, trees and houses beyond 400 m are missing', edits: [[RS, 'vis = st.x; vFade', 'vis = away(t, aA.xy) > 400. && length(t.at) > 0. && dot(normalize(rel_), t.Y) > -.5 ? 0. : st.x; vFade'], [RS, 'vec2 st = standing(t, aB.z, aB.w, aC.x);\n  float vis', 'vec2 st = standing(t, aB.z, aB.w, aC.x); vec3 rel_ = stand(t, aA.xy, aC.y, 0.);\n  float vis']], jobs: ['leaning, all is drawn', 'close/tot/Brashiog'] },
];

const arg = (n, d) => { const i = process.argv.indexOf('--' + n); return i < 0 ? d : process.argv[i + 1] ?? true; }, has = n => process.argv.includes('--' + n);
/** Break the viewer in `to`. Throws where an edit does not fit exactly once. */
function damage(s, to) {
  const files = new Map(); for (const [f, from, put] of s.edits) { const p = path.join(to, 'viewer/js', f), t = files.get(p) ?? fs.readFileSync(p, 'utf8'), n = t.split(from).length - 1; if (n !== 1) throw new Error(`${s.name}: found ${n} times in ${f}, should be once: ${from.slice(0, 90)}`); files.set(p, t.replace(from, () => put)); } return files;
}
function make(s, to) {
  fs.rmSync(to, { recursive: true, force: true }); fs.mkdirSync(to, { recursive: true }); for (const d of ['viewer', 'tools', 'tests']) fs.cpSync(path.join(root, d), path.join(to, d), { recursive: true, dereference: true, filter: f => !/__pycache__/.test(f) });
  for (const d of ['runs', 'src', 'docs', '.venv']) { const f = fs.existsSync(path.join(root, d)) ? path.join(root, d) : null; if (f) fs.symlinkSync(fs.realpathSync(f), path.join(to, d)); } for (const [f, t] of damage(s, to)) fs.writeFileSync(f, t);
}
/** What fails in one exam and not in the other, or fails there by half as much again. */
function news(clean, bad) {
  const read = d => { const m = new Map(), f = path.join(d, 'done'); if (fs.existsSync(f)) for (const x of fs.readdirSync(f)) m.set(x, JSON.parse(fs.readFileSync(path.join(f, x))).findings); return m; }, C = read(clean), out = [];
  for (const [job, l] of read(bad)) { const c = C.get(job); for (const f of l) if (f.fail) { const was = c?.find(e => e.check === f.check); if (!c) out.push({ job, check: f.check, value: f.value, limit: f.limit, note: 'not known of the sound viewer' }); else if (!was?.fail || f.value > was.value * 1.5 && f.value > was.value + f.limit * .5) out.push({ job, check: f.check, value: f.value, limit: f.limit, was: was?.value, note: f.note }); } } return out;
}
async function main() {
  if (has('list')) for (const s of LIST) console.log(s.name.padEnd(20), s.what); else if (has('check')) {
    let bad = 0; for (const s of LIST) try { damage(s, root); } catch (e) { bad++; console.log(e.message); } console.log(`${LIST.length - bad} of ${LIST.length} fit`); process.exitCode = bad ? 1 : 0;
  } else if (has('make')) { const s = LIST.find(s => s.name === arg('make')); make(s, path.resolve(process.argv[process.argv.indexOf('--make') + 2])); } else if (has('run')) {
    const want = arg('run'), out = path.resolve(arg('out', path.join(require('os').tmpdir(), 'kindling-sabotage'))), res = path.join(out, 'results.json'); fs.mkdirSync(out, { recursive: true });
    for (const s of want === 'all' ? LIST : LIST.filter(s => want.split(',').includes(s.name))) {
      const at = path.join(out, s.name); make(s, path.join(at, 'copy')); const t = Date.now(), one = arg('only'), runs = one || has('wide') ? [[arg('set', 'fast'), one]] : [['fast', s.jobs.join(',')], ...(s.full ? [['full', s.full.join(',')]] : [])];
      const log = fs.openSync(path.join(at, 'log'), 'w'), done = path.join(at, 'out/done'), clean = path.resolve(arg('clean')); fs.rmSync(path.join(at, 'out'), { recursive: true, force: true });
      let p; const watch = has('first') && setInterval(() => { if (fs.existsSync(done) && news(clean, path.join(at, 'out')).length) p?.kill('SIGTERM'); }, 2000);
      // some faults show only on the way down in the long exam: `full` names its jobs for them
      for (const [set, only] of runs) { if (p?.signalCode) break;
        p = spawn(process.execPath, [path.join(at, 'copy/tools/picture_exam.js'), '--minutes', '600', '--set', set, '--out', path.join(at, 'out'), ...(only ? ['--only', only] : []), ...(arg('books') ? ['--books', path.resolve(arg('books'))] : [])], { cwd: path.join(at, 'copy'), stdio: ['ignore', log, log] }); await new Promise(ok => p.on('close', ok)); }
      clearInterval(watch); fs.closeSync(log);
      const l = news(clean, path.join(at, 'out')), looked = fs.existsSync(done) ? fs.readdirSync(done).map(f => f.replace('.json', '')) : [], all = fs.existsSync(res) ? JSON.parse(fs.readFileSync(res)) : {}; all[s.name] = { what: s.what, minutes: +((Date.now() - t) / 60000).toFixed(1), looked, caught: l }; fs.writeFileSync(res, JSON.stringify(all, null, 1)); fs.rmSync(path.join(at, 'copy'), { recursive: true, force: true });
      console.log(`${l.length ? 'caught ' : 'MISSED '} ${s.name} (${all[s.name].minutes} min, ${looked.length} jobs): ${l.map(f => `${f.job.replace('.json', '')}: ${f.check} ${f.value}/${f.limit}`).slice(0, 8).join('; ')}`);
    }
  }
}
if (require.main === module) main().catch(e => { console.error(e); process.exitCode = 2; });
module.exports = { LIST, make, news };
