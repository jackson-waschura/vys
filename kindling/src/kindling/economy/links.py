"""Who is near whom, really: every site floods outward over a cost-of-carrying field at once. Where two
floods meet, a link exists, and following the flood back gives the path a trader would walk."""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core.det import segsum
from ..core.grid import FACES
from ..core.names import J

KM_PER_WEEK = 120.       # a loaded walker on easy ground
BIG = 1e9
REFRESH = 13             # weeks between full rebuilds; newcomers are looked for every 4


def edge_cost(w, g):
    """[C,4] weeks to carry a load from each cell to each neighbour."""
    h = w.land.height
    sea = h < 0
    ice = jnp.clip(w.sky.ice, 0, 1)
    river = jnp.clip(jnp.log1p(jnp.maximum(w.water.flow, 0)) / 5, 0, 1) * ~sea
    walk = 1 + 1.5 * w.life.forest + 2 * jnp.clip(w.sky.snow / 200, 0, 1.5) + 1.0 * jnp.clip(w.water.lake, 0, 1)
    walk = walk * (1 - .55 * river) / (1 + 2.5 * w.road)     # boats in summer, sledges on ice
    boat = 3.0 + 2.5 * jnp.clip(jnp.abs(h) / 2000, 0, 1)     # open water: possible, slow, worse far out
    f = jnp.where(sea, boat * (1 - ice) + 1.3 * ice, walk)
    climb = jnp.abs(jnp.maximum(h, 0)[g.nbr] - jnp.maximum(h, 0)[:, None]) / 90   # 90 m up costs a km
    return (g.dist * .5 * (f[:, None] + f[g.nbr]) + climb / (1 + 1.5 * w.road[:, None])) / KM_PER_WEEK


def flood(w, cfg, g, n_iter):
    """dist [C] weeks, label [C] nearest site (-1), parent [C] next cell towards it."""
    C, S = cfg.n_cells, cfg.max_sites
    si = w.sites
    cost = edge_cost(w, g)
    here = jnp.where(si.alive, si.cell, C)
    label = jnp.full(C + 1, S, jnp.int32).at[here].min(jnp.arange(S, dtype=jnp.int32))[:C]
    label = jnp.where(label < S, label, -1)
    dist = jnp.where(label >= 0, 0., BIG)
    parent = jnp.arange(C, dtype=jnp.int32)

    def it(c):
        dist, label, parent, _, i = c
        d = dist[g.nbr] + cost
        k = jnp.argmin(d, 1)
        best = jnp.take_along_axis(d, k[:, None], 1)[:, 0]
        n = jnp.take_along_axis(g.nbr, k[:, None], 1)[:, 0]
        up = best < dist * (1 - 1e-6)
        return jnp.where(up, best, dist), jnp.where(up, label[n], label), jnp.where(up, n, parent), up.any(), i + 1

    # crowded worlds are settled in a few dozen rounds, so stop as soon as nothing moves
    dist, label, parent, _, _ = jax.lax.while_loop(lambda c: c[3] & (c[4] < n_iter), it,
                                                   (dist, label, parent, jnp.bool_(True), jnp.int32(0)))
    return dist, label, parent, cost


def _strides(parent, bits):
    """[bits, C]: the cell 2^k steps nearer home. Any walk is then a handful of look-ups, however long the path."""
    def it(p, _):
        return p[p], p
    return jax.lax.scan(it, parent, None, length=bits)[1]


def _walk(up, start, n):
    """The cell n steps from start on the way home (home itself if n is more than enough)."""
    for k in range(up.shape[0]):
        start = jnp.where((n >> k) & 1 == 1, up[k][start], start)
    return start


def rebuild(w, cfg, g):
    """New link, cost, path; `traded` is carried over for links that survive."""
    C, S, L = cfg.n_cells, cfg.max_sites, K.LINKS
    si = w.sites
    n_iter = cfg.n_face
    dist, label, parent, cost = flood(w, cfg, g, n_iter)

    # every cell edge where two floods touch is a candidate link; plus sites sharing one cell
    c = jnp.repeat(jnp.arange(C, dtype=jnp.int32), 4)
    n = jnp.asarray(g.nbr).reshape(-1)
    s = jnp.arange(S, dtype=jnp.int32)
    cell = jnp.clip(si.cell, 0)
    host = jnp.where(si.alive, label[cell], -1)
    a = jnp.concatenate([label[c], s, host])
    b = jnp.concatenate([label[n], host, s])
    ca, cb = jnp.concatenate([c, cell, cell]), jnp.concatenate([n, cell, cell])
    cst = jnp.concatenate([dist[c] + dist[n] + cost.reshape(-1), jnp.full(2 * S, .02)])
    ok = (a >= 0) & (b >= 0) & (a != b) & (cst < BIG / 2)
    # only border edges matter, a small part of all edges: gather them before sorting. S regions on C cells share
    # at most about 5 sqrt(S C) edges, well inside this room.
    room = min(a.shape[0], S * 64)
    few = jnp.nonzero(ok, size=room, fill_value=a.shape[0])[0]
    pick = lambda x, none: jnp.append(x, jnp.asarray(none, x.dtype))[few]
    a, b, ca, cb, cst = pick(a, S), pick(b, S), pick(ca, 0), pick(cb, 0), pick(cst, BIG)
    o = jnp.lexsort((cst, b, a))
    a, b, ca, cb, cst = a[o], b[o], ca[o], cb[o], cst[o]
    first = (a < S) & ((a != jnp.roll(a, 1)) | (b != jnp.roll(b, 1)) | (jnp.arange(a.shape[0]) == 0))
    a = jnp.where(first, a, S)
    o = jnp.lexsort((cst, a))
    a, b, ca, cb, cst = a[o], b[o], ca[o], cb[o], cst[o]
    start = jnp.searchsorted(a, jnp.arange(S), side="left")
    at = jnp.minimum(start[:, None] + jnp.arange(L), a.shape[0] - 1)
    good = (a[at] == jnp.arange(S)[:, None])
    link = jnp.where(good, b[at], -1)
    ca, cb, cst = ca[at], cb[at], cst[at]

    # walk both halves home, join them, and keep LINK_PATH evenly spaced cells
    up = _strides(parent, n_iter.bit_length())
    far = 2 ** n_iter.bit_length() - 1
    hops = (parent != jnp.arange(C)).astype(jnp.int32)        # how many steps from home each cell is
    for k in range(up.shape[0]):
        hops = hops + hops[up[k]]
    ends = (_walk(up, ca, far) == cell[:, None]) & (_walk(up, cb, far) == cell[jnp.clip(link, 0)])
    link = jnp.where(ends, link, -1)
    good = link >= 0
    la = hops[ca] + 1
    lb = jnp.where(ca == cb, 0, hops[cb] + 1)
    tot = la + lb
    k = jnp.arange(K.LINK_PATH)
    idx = jnp.where(tot[..., None] <= K.LINK_PATH, k,
                    jnp.round(k * (tot[..., None] - 1) / (K.LINK_PATH - 1)).astype(jnp.int32))
    full = lambda x: jnp.broadcast_to(x[..., None], idx.shape)
    fa = _walk(up, full(ca), jnp.maximum(la[..., None] - 1 - idx, 0))
    fb = _walk(up, full(cb), jnp.maximum(idx - la[..., None], 0))
    path = jnp.where(idx < la[..., None], fa, fb)
    path = jnp.where(good[..., None] & (idx < tot[..., None]), path, -1)

    same = (link[:, :, None] == si.link[:, None, :]) & good[:, :, None]   # [S, new, old]
    traded = (same * si.traded[:, None, :]).max(-1)
    return si.replace(link=link, cost=jnp.where(good, cst, 0.), path=path.astype(jnp.int32), traded=traded)


def refresh(w, cfg, g):
    """Drop links to the dead every week; rebuild all on a slow beat, sooner if someone new has settled."""
    si = w.sites
    t = jnp.clip(si.link, 0)
    gone = (si.link < 0) | ~si.alive[:, None] | ~si.alive[t] | (si.founded[t] >= w.step) | (si.founded[:, None] >= w.step)
    si = si.replace(link=jnp.where(gone, -1, si.link), cost=jnp.where(gone, 0., si.cost),
                    path=jnp.where(gone[..., None], -1, si.path), traded=jnp.where(gone, 0., si.traded))
    w = w.replace(sites=si)
    new = jnp.any(si.alive & (si.founded > w.step - 4) & (w.step > 0))
    due = (w.step % REFRESH == 0) | ((w.step % 4 == 0) & new)
    return w.replace(sites=jax.lax.cond(due, lambda x: rebuild(x, cfg, g), lambda x: x.sites, w))


def locate(xyz, n):
    """JAX twin of core.grid.locate."""
    F = jnp.asarray(FACES, jnp.float32)
    f = jnp.argmax(xyz @ F[:, 0].T, -1)
    c = (xyz * F[f, 0]).sum(-1)
    q = lambda v: jnp.clip(((jnp.arctan((xyz * v).sum(-1) / c) * 4 / jnp.pi + 1) * n / 2).astype(jnp.int32), 0, n - 1)
    return f.astype(jnp.int32) * n * n + q(F[f, 2]) * n + q(F[f, 1])


ROAD_EVERY = 4


def roads(w, cfg, g):
    """Feet make tracks; heavy traffic with carriers to spare makes roads. Rain, snow and neglect unmake them."""
    def go(w):
        si, C = w.sites, cfg.n_cells
        r = max(1, -(-cfg.n_face // K.LINK_PATH))       # fill gaps where long paths were thinned
        p = si.path[..., :-1].reshape(-1)
        q = si.path[..., 1:].reshape(-1)
        t = jnp.broadcast_to(si.traded[..., None], si.path[..., 1:].shape).reshape(-1)
        ok = (p >= 0) & (q >= 0) & (t > 0)
        # a gap of h cells is walked in r samples, each worth h/r of a passage, so every cell on the way counts once
        chord = jnp.linalg.norm(g.xyz[jnp.clip(p, 0)] - g.xyz[jnp.clip(q, 0)], axis=-1)
        part = jnp.clip(jnp.round(chord * K.RADIUS_KM / g.dist[jnp.clip(p, 0)].mean(-1)), 1, r) / r
        def sample(load, i):
            m = i / r
            at = p if r == 1 else locate(g.xyz[jnp.clip(p, 0)] * (1 - m) + g.xyz[jnp.clip(q, 0)] * m, cfg.n_face)
            return load + segsum(jnp.where(ok, t * part, 0.), jnp.where(ok, at, -1), C, 1e-3), None
        load, _ = jax.lax.scan(sample, jnp.zeros(C), jnp.arange(r))
        # carriers at a site look after the ground round it
        keep = segsum(si.labour[:, J["haul"]], jnp.where(si.alive, si.cell, -1), C, 1e-3)
        sea = w.land.height < 0
        track = .35 * load / (load + 1.)
        paved = .65 * jnp.maximum(load - 1, 0) / (load + 20.)
        goal = jnp.where(sea, 0., track + paved + .1 * keep / (keep + 5))
        up = jnp.maximum(goal - w.road, 0) * .06
        rot = .010 * (1 + jnp.clip(w.sky.rain / 40, 0, 2) + 2 * jnp.clip(w.water.lake, 0, 1)) * jnp.maximum(w.road - goal, 0)
        road = jnp.clip(w.road + up - rot, 0, 1)
        return jnp.where(road < 1e-3, jnp.where(goal > 0, road, 0.), road)
    return w.replace(road=jax.lax.cond(w.step % ROAD_EVERY == 0, go, lambda w: w.road, w))
