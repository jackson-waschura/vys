"""Rough synthetic planets for testing nature on its own. The real ones come from `kindling.planet`."""
import heapq
import jax
import jax.numpy as jnp
import numpy as np
from ..core.grid import make_grid
from ..core.state import empty_world


def flow_down(h, nbr):
    """Every land cell drains to the sea: flood inward from the coast, lowest cell first."""
    C = len(h)
    down = np.arange(C, dtype=np.int32)
    seen = h <= 0
    heap = [(float(h[c]), int(c)) for c in np.flatnonzero(seen) if (h[nbr[c]] > 0).any()]
    if not heap:
        c = int(np.argmin(h)); heap = [(float(h[c]), c)]; seen[c] = True
    heapq.heapify(heap)
    level = h.copy()
    while heap:
        l, c = heapq.heappop(heap)
        for m in nbr[c]:
            if not seen[m]:
                seen[m] = True
                down[m] = c
                level[m] = max(l + .01, h[m])
                heapq.heappush(heap, (float(level[m]), int(m)))
    return down


def rough_planet(cfg, seed=0, relief=2600.0, **causes):
    g = make_grid(cfg.n_face)
    r = np.random.RandomState(seed)
    x = g.xyz.astype(np.float64)

    def waves(k, lo, hi):
        v = r.normal(size=(k, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        f = r.uniform(lo, hi, (k, 1))
        return (np.cos(x @ (v * f).T + r.uniform(0, 7, k)) / f[:, 0]).sum(1)
    w = empty_world(cfg, jax.random.key(seed))
    ca = w.causes.replace(seed=jnp.int32(seed), **{k: jnp.float32(v) for k, v in causes.items()})
    base = waves(24, 2, 5) + waves(40, 5, 25)
    sites = r.normal(size=(12, 3)); sites /= np.linalg.norm(sites, axis=1, keepdims=True)
    warp = np.stack([waves(16, 4, 14) for _ in range(3)], 1) * .06
    d = np.sort(-((x + warp) @ sites.T), axis=1)
    plate = np.argmax((x + warp) @ sites.T, 1)
    ridge = np.exp(-((d[:, 1] - d[:, 0]) / .06) ** 2)
    base = base / base.std()
    lvl = np.quantile(base, float(ca.water))
    h = (base - lvl) * 500
    h = np.where(h > 0, h + ridge * relief * np.clip(h / 250, 0, 1) + 60 * waves(30, 25, 50), h)
    h = np.where((base > lvl) & (h < 2), 2, h)
    down = flow_down(h, g.nbr)
    return w.replace(causes=ca, land=w.land.replace(
        height=jnp.asarray(h, jnp.float32), plate=jnp.asarray(plate, jnp.int32), down=jnp.asarray(down),
        soil=jnp.where(jnp.asarray(h) > 0, .45, 0.)))


def flat_strip(cfg, height, **causes):
    """A bare planet with a height you choose."""
    w = rough_planet(cfg, 0, **causes)
    h = np.asarray(height)
    return w.replace(land=w.land.replace(height=jnp.asarray(h, jnp.float32), down=jnp.asarray(flow_down(h, make_grid(cfg.n_face).nbr))))
