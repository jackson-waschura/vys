// Who follows whom, hung like the warp of a standing loom: the leader at the beam, everyone else on threads below.
// Drawn from the notable people of the frame nearest to now, so it shows the shape of power and not every follower.
import { world, folkCss, plural } from './kit.js';

const NS = 'http://www.w3.org/2000/svg';
const s = (tag, at, ...kids) => { const e = document.createElementNS(NS, tag); for (const k in at) if (at[k] !== undefined) e.setAttribute(k, at[k]); e.append(...kids); return e; };

/** {kids: Map uid -> [uid], n, depth} for the tree under `root`, or null when that person is not in the frame. */
export function treeOf(ctx, root, f) {
  const P = ctx.data.P, T = f.people, kids = new Map(), rank = new Map();
  for (let r = 0; r < T.n; r++) {
    const u = T.at(r, P.uid), l = T.at(r, P.leader_uid);
    rank.set(u, T.at(r, P.rank));
    if (l >= 0 && l !== u) { const a = kids.get(l); a ? a.push(u) : kids.set(l, [u]); }
  }
  if (!rank.has(root) && !kids.has(root)) return null;
  for (const a of kids.values()) a.sort((x, y) => rank.get(y) - rank.get(x) || x - y);
  let n = 0, depth = 0;
  const seen = new Set(), walk = (u, d) => { if (seen.has(u)) return; seen.add(u); n++; depth = Math.max(depth, d); for (const k of kids.get(u) || []) walk(k, d + 1); };
  walk(root, 0);
  return { kids, rank, n, depth, seen };
}

export function drawTree(ctx, root, f, { width = 340, marked = -1, onpick } = {}) {
  const w = world(ctx), t = treeOf(ctx, root, f);
  if (!t) return null;
  const P = ctx.data.P, pos = new Map(), big = Math.max(1, ...[...t.seen].map(u => t.rank.get(u) || 0)), size = u => 4 + 11 * Math.sqrt((t.rank.get(u) || 0) / big);
  let x = 0;
  const leaf = [...t.seen].filter(u => !(t.kids.get(u) || []).some(k => t.seen.has(k))).length, gap = Math.max(12, Math.min(46, (width - 60) / Math.max(1, leaf)));
  const done = new Set();
  const place = (u, d) => {
    if (done.has(u)) return null;
    done.add(u);
    const xs = (t.kids.get(u) || []).map(k => place(k, d + 1)).filter(v => v !== null);
    // small groups hang together; a thread takes at least the room of its own knot
    const X = xs.length ? (xs[0] + xs.at(-1)) / 2 : (x += Math.max(gap, size(u) * 1.6)) - gap / 2;
    pos.set(u, [X, d]);
    return X;
  };
  place(root, 0);
  const W = Math.max(width, x + 40), H = 74 + t.depth * 74 + 30, off = (W - x) / 2, at = u => [pos.get(u)[0] + off, 40 + pos.get(u)[1] * 74];
  const svg = s('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': `${w.person(root)} at the top, ${plural(t.n - 1, 'known follower')} in ${plural(t.depth, 'layer')}` });
  const threads = s('g', { fill: 'none', stroke: '#6f879b', 'stroke-width': 1.4 }), dots = s('g', {}), names = s('g', {});
  for (const u of t.seen) {
    const [a, b] = at(u);
    for (const k of t.kids.get(u) || []) {
      if (!pos.has(k)) continue;
      const [c, d] = at(k), hot = marked === k;
      threads.append(s('path', { d: `M${a} ${b}C${a} ${b + 38} ${c} ${d - 40} ${c} ${d}`, 'stroke-width': (1 + 3 * Math.sqrt((t.rank.get(k) || 0) / big)).toFixed(1), stroke: hot ? '#efe7d6' : undefined }));
    }
  }
  const order = [...t.seen].sort((p, q) => (t.rank.get(q) || 0) - (t.rank.get(p) || 0)), boxes = [];
  order.forEach((u, i) => {
    const [a, b] = at(u), r = f.people.find(u), seat = r >= 0 ? f.sites.find(f.people.at(r, P.site_uid)) : -1, hue = seat >= 0 ? f.sites.at(seat, ctx.data.S.folk) : r >= 0 ? f.people.at(r, P.folk) : 0, R = size(u), n = t.rank.get(u) || 0;
    const g = s('g', { role: 'button', tabindex: i < 24 ? 0 : -1, 'aria-label': `${w.person(u)}, ${plural(n, 'follower')}` },
      s('circle', { cx: a, cy: b, r: Math.max(R + 6, 14), fill: 'transparent' }), s('circle', { class: 'dot', cx: a, cy: b, r: R.toFixed(1), fill: r >= 0 ? folkCss(ctx, hue) : '#50677c', stroke: u === marked ? '#efe7d6' : '#182431', 'stroke-width': u === marked ? 3 : 1.5 }));
    const pick = () => onpick?.(u);
    g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); e.stopPropagation(); pick(); } });
    dots.append(g);
    // name whoever there is room for, the weightiest first
    const name = w.person(u), half = name.length * 3.7 + 4, y = b - R - 7, bx = [a - half, y - 12, a + half, y + 4];
    if (n > 0 && i < 60 && !boxes.some(o => o[0] < bx[2] && o[2] > bx[0] && o[1] < bx[3] && o[3] > bx[1])) { boxes.push(bx); names.append(s('text', { x: a, y, 'text-anchor': 'middle', 'pointer-events': 'none', style: 'paint-order:stroke;stroke:#182431;stroke-width:4px;stroke-linejoin:round' }, name)); }
  });
  // small knots hang close together: a tap goes to the nearest one, however roughly it was aimed
  svg.addEventListener('click', e => {
    const b = svg.getBoundingClientRect(), k = W / b.width, x = (e.clientX - b.left) * k, y = (e.clientY - b.top) * k; let best = 26, who = -1;
    for (const u of t.seen) { const [c, d] = at(u), l = Math.hypot(c - x, d - y) - size(u); if (l < best) { best = l; who = u; } }
    if (who >= 0) onpick?.(who);
  });
  svg.append(threads, dots, names);
  return { svg, ...t };
}
