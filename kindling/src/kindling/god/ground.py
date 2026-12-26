"""What must stay true when the ground or the sea is changed: the sea keeps its volume, air keeps its heat, water still
runs downhill, nothing grows on the seabed, and people whose home goes under have to leave it."""
import functools
import heapq
import jax
import jax.numpy as jnp
import numpy as np
from ..core.state import Land
from .hand import HEIGHT, Hand

ESCAPE_KM = 60.          # refugees look this far for a settlement that will have them


def sea_volume(h, area):
    """km2 m of water below level 0."""
    return float((area * np.maximum(-h.astype(np.float64), 0)).sum())


def sea_rise(h, area, volume):
    """How far the sea stands above level 0 when it holds `volume` over ground `h`."""
    if volume <= 0:
        return 0.
    h = h.astype(np.float64)
    lo, hi = float(h.min()), float(h.max()) + volume / area.sum() + 1
    for _ in range(50):
        z = (lo + hi) / 2
        lo, hi = (z, hi) if (area * np.maximum(z - h, 0)).sum() < volume else (lo, z)
    return (lo + hi) / 2


def level_for_share(h, area, share):
    """Sea level that covers this share of the surface."""
    o = np.argsort(h, kind="stable")
    k = np.searchsorted(np.cumsum(area[o]) / area.sum(), share)
    return float(h[o[min(k, len(o) - 1)]])


def reshape(H: Hand, height, *, keep_volume=True, drown=.1):
    """Install new ground (m, relative to the old sea level) and make the rest of the world agree with it.
    drown: chance to die for someone whose home goes under the sea. Returns metres the sea rose."""
    h0 = H["land.height"].copy()
    height = np.asarray(height, np.float64)
    rise = 0.
    if keep_volume:
        rise = sea_rise(height, H.area, sea_volume(h0, H.area))
        rise = rise if abs(rise) >= .01 else 0.
    h = np.clip(height - rise, *HEIGHT).astype(np.float32)
    H["land.height"] = np.where(h == 0, np.float32(-.01), h)      # no cell exactly at sea level: systems differ on what that is
    h = H["land.height"].astype(np.float64)
    was, now = h0 > 0, h > 0
    fresh, lost = now & ~was, was & ~now
    # Air cools as it is lifted. Without this, new mountains would start with the warmth of the plain.
    lapse = .0065 * np.clip(float(H.w.causes.gravity) / 9.8, .3, 2.2)
    H["sky.temp"] = np.clip(H["sky.temp"] - lapse * (np.maximum(h, 0) - np.maximum(h0, 0)), -110, 95)
    for f, on_new, on_lost in (("land.soil", .12, 0), ("water.moist", .6, 1), ("water.flow", 0, 0), ("water.speed", 0, 0),
                               ("water.lake", 0, 0), ("sky.snow", 0, 0), ("life.forest", 0, 0), ("life.farm", 0, 0),
                               ("life.crop", 0, 0), ("life.game", .1, .3), ("road", 0, 0)):
        x = H[f]
        x[fresh], x[lost] = on_new, on_lost
    steps = np.abs(h - h0) > .5
    if steps.any() or fresh.any() or lost.any():
        reroute(H)
    if lost.any():
        flee(H, drown)
    return rise


def reroute(H: Hand):
    land = Land(*[jnp.array(H[f"land.{f}"]) for f in ("height", "plate", "stress", "ore", "down", "soil")])
    H["land.down"] = np.asarray(_router()(land, H.g).down)
    # settle the rivers at once where water is already known to run; `nature` refines this every week
    return H["land.down"]


@functools.lru_cache(maxsize=1)
def _router():
    try:
        from ..planet import reroute as f
        return jax.jit(f)
    except ImportError:                         # FALLBACK until `planet` is there
        return _flood_inward


def _flood_inward(land, g):
    """Priority flood: every land cell drains to the sea over the lowest pass."""
    h, nbr = np.asarray(land.height, np.float64), np.asarray(g.nbr)
    down = np.arange(len(h), dtype=np.int32)
    seen = h <= 0
    if not seen.any():
        seen[np.argmin(h)] = True
    heap = [(h[c], int(c)) for c in np.flatnonzero(seen)]
    heapq.heapify(heap)
    while heap:
        level, c = heapq.heappop(heap)
        for m in nbr[c]:
            if not seen[m]:
                seen[m], down[m] = True, c
                heapq.heappush(heap, (max(level, h[m]), int(m)))
    return land.replace(down=down)


def flee(H: Hand, drown):
    """Everyone whose settlement now lies under the sea drowns or gets away."""
    s = H.sites()
    under = s[H["land.height"][H["sites.cell"][s]] <= 0]
    if not len(under):
        return
    lived = H["sites.pop"].copy()
    doomed = np.zeros(H.cfg.max_sites)
    doomed[under] = drown
    H.kill(H.rng.random(H.cfg.max_people) < H.members(doomed), "accident")
    home = np.where(H["ppl.alive"], H["ppl.site"], -1)
    order = np.argsort(home, kind="stable")
    first, last = (np.searchsorted(home[order], under, side) for side in ("left", "right"))
    free = H.dry()
    free[H["sites.cell"][s]] = False
    # the nearest dry ground, seen from a drowned place, is always on the edge of some dry ground
    shore = list(np.flatnonzero(free & ~free[H.nbr].all(1)))
    lost = []
    for r, i, j in zip(under.tolist(), first, last):
        who, cell = order[i:j], int(H["sites.cell"][r])
        if len(who):
            to = H.nearest_site(cell, ESCAPE_KM, but=under)
            if to >= 0:
                to = H.settle(who, int(H["sites.cell"][to]))
            else:
                edge = np.array([c for c in shore if free[c]], int)
                if len(edge):
                    at = int(edge[np.argmin(H.km_to(cell, edge))])
                    to = H.settle(who, at, within=0, but=under)
                    free[at] = False
                    shore = edge.tolist() + [int(c) for c in H.nbr[at] if free[c]]
            if to < 0:                          # nowhere to go
                lost.append(who)
        H.end_site(r, int(lived[r]))
    if lost:
        H.kill(np.isin(np.arange(H.cfg.max_people), np.concatenate(lost)), "accident")
    H.count_people()


def new_earth(H: Hand, add):
    """Bury or bare the living surface where the ground moved a lot: 100 m of change leaves little of what grew there."""
    keep = np.exp(-np.abs(add) / 60.)
    land = H.land()
    for f in ("life.forest", "life.crop", "life.farm", "life.game"):
        H[f] = H[f] * np.where(land, keep, 1)
    H["road"] = H["road"] * keep
    H["land.soil"] = np.where(land, np.clip(H["land.soil"] * (.35 + .65 * keep), 0, 1), 0)


# --- moving water -------------------------------------------------------------------------------------------------------

def _spread(H: Hand, x, start, go):
    """Let x [C] improve along the grid from the cells `start` until nothing changes. go(from, to, value, km) -> (value
    on arrival, may it enter). Smaller is better. Only the moving edge is worked on, so a planet of 1.5 million cells
    costs seconds, not minutes."""
    edge, dist = np.asarray(start), np.asarray(H.g.dist, np.float64)
    while len(edge):
        a, b = np.repeat(edge, 4), H.nbr[edge].ravel()
        v, ok = go(a, b, x[a], dist[edge].ravel())
        ok = ok & (v < x[b] - 1e-6)
        b = b[ok]
        np.minimum.at(x, b, v[ok])
        edge = np.unique(b)
    return x


def sea_path(H: Hand, cell):
    """[C] km a wave travels over open water from `cell` (inf where it cannot get)."""
    sea, d = ~H.land(), np.full(H.cfg.n_cells, np.inf)
    d[cell] = 0
    _spread(H, d, [cell], lambda a, b, x, km: (x + km, sea[b]))
    # steps run along the grid, up to 1.4 times the true way; an unobstructed wave takes the straight one
    straight = H.km(cell)
    return np.where(d < 1.45 * straight + 2 * H.size_km, straight, d / 1.2)


def run_up(H: Hand, wave):
    """[C] m of water over land when a wave of height `wave` [C] m (at sea) reaches the coast. It doubles as it shoals,
    then loses 1 m of height per km of ground, so it gets far only over plains and up valleys."""
    h, sea = H["land.height"].astype(np.float64), ~H.land()
    level = np.where(sea, 2 * wave, 0.)
    x = -level
    coast = np.flatnonzero(sea & (level > 0) & ~sea[H.nbr].all(1))
    _spread(H, x, coast, lambda a, b, v, km: (v + np.where(sea[a], .5, 1.) * km, ~sea[b] & (-v - np.where(sea[a], .5, 1.) * km > h[b])))
    return np.where(sea, 0, np.clip(-x - h, 0, 60) * (x < 0))


def inundate(H: Hand, depth, *, sudden, salt=False):
    """Stand `depth` [C] m of water on the land, with what it does to fields, houses and people. Returns deaths."""
    depth = np.where(H.land(), np.clip(depth, 0, 40), 0)
    wet = 1 - np.exp(-depth / .5)
    H["water.lake"] = np.maximum(H["water.lake"], depth)
    H["water.moist"] = np.maximum(H["water.moist"], np.minimum(2 * wet, 1) * H.land())
    H["life.crop"] = H["life.crop"] * (1 - np.minimum(2 * wet, 1))
    H["sky.snow"] = H["sky.snow"] * (1 - wet)
    H["life.forest"] = H["life.forest"] * (1 - (.6 if sudden else .1) * wet * np.clip(depth / 6, 0, 1))
    H["life.game"] = H["life.game"] * (1 - .5 * wet)
    # river water leaves silt behind, the sea leaves salt
    s = H["land.soil"]
    H["land.soil"] = np.where(H.land(), np.clip(s * (1 - .35 * wet) if salt else s + .06 * wet * (1 - s), 0, 1), 0)
    d = H.at_sites(depth)
    wreck = np.clip(d / (6 if sudden else 12), 0, .95)
    return H.harm(wreck, np.clip((d - 1) / (12 if sudden else 120), 0, .9), "accident")


def channel(H: Hand, cell, to_cell, cut):
    """Easiest way for a river from `cell` to the sea (or `to_cell`): downhill where it can, through low passes where it
    must. It ends at the first sea it meets. Returns (path of cells, height of the river bed along it), empty when there
    is no way over land."""
    h64 = H["land.height"].astype(np.float64)
    h, dist, nbr = h64.tolist(), np.asarray(H.g.dist, np.float64), H.nbr
    best, back, heap, end = {cell: 0.}, {}, [(0., cell, h[cell])], -1
    while heap:
        d, c, low = heapq.heappop(heap)
        if d > best[c]:
            continue
        if c != cell and (c == to_cell or to_cell < 0 and h[c] <= 0):
            end = c
            break
        if h[c] <= 0:
            continue
        for m, km in zip(nbr[c].tolist(), dist[c].tolist()):
            # what counts is how much rock stands above the lowest bed reached so far
            nd = d + km * (1 + max(h[m] - low, 0) / 25)
            if nd < best.get(m, np.inf):
                best[m], back[m] = nd, c
                heapq.heappush(heap, (nd, m, min(low, h[m])))
    if end < 0:
        return [], []
    path = [end]
    while path[-1] != cell:
        path.append(back[path[-1]])
    path = path[::-1]
    n = len(path) - 1
    foot = h[end] if h[end] > 0 else .5
    # a straight grade from source to end is the least that flows; the bed follows the land where that is lower
    top = max(h[cell] - cut, foot + .05 * n)
    grade = top + (foot - top) * np.arange(n + 1) / n
    bed = np.minimum(h64[path], grade)
    bed[n] = h[end]
    low = foot
    for i in range(n - 1, -1, -1):
        low = bed[i] = max(bed[i], low + .03)
    return path, bed


def loops(down):
    """True when following the water from some cell never ends."""
    p = down.copy()
    for _ in range(int(len(down)).bit_length()):
        p = p[p]
    return bool((down[p] != p).any())
