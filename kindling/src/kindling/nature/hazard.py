"""Sudden things. Each has a cause you can point at: strain along plate edges, dry forest, warm sea, dirty crowded towns."""
import functools
import jax
import jax.numpy as jnp
import numpy as np
from ..core.config import RADIUS_KM
from ..core.det import segcount
from ..core.grid import make_grid
from ..core.names import EV
from .air import around


KEPT = .80               # share of a slipping cell's strain that its neighbours take over; the rest is lost as shaking
CRACK = .15              # a long crack pries harder at its tip than a short one (stress there grows as root length)


def scramble(x, salt):
    """Cheap repeatable random number 0..1 for an integer id."""
    x = jnp.asarray(x).astype(jnp.uint32) * jnp.uint32(2654435761) + jnp.asarray(salt).astype(jnp.uint32) * jnp.uint32(40503)
    x = (x ^ (x >> 15)) * jnp.uint32(2246822519)
    x = (x ^ (x >> 13)) * jnp.uint32(3266489917)
    return ((x ^ (x >> 16)) >> 8).astype(jnp.float32) / 16777216.0


@functools.lru_cache(maxsize=8)
def _sizes(n):
    g = make_grid(n)
    km = float(np.sqrt(g.area.mean()))
    return g, km


def _four(a):
    return [a[..., k] for k in range(4)]


def faults(w, cfg):
    """(slip 0..1 how fast plates grind past each other here, squeeze -1..1 push together > 0), 0 inside plates."""
    g, km = _sizes(cfg.n_face)
    n = cfg.n_face
    p = w.land.plate
    spin = [scramble(p, w.causes.seed * 3 + 11 + i) * 2 - 1 for i in range(3)]      # each plate turns about its own axis
    other = [q != p for q in _four(around(p, n))]
    near = [_four(around(s, n)) for s in spin]
    x, y, z = g.xyz.T
    speed = squeeze = touching = 0.0
    for k in range(4):
        a, b, c = (near[i][k] - spin[i] for i in range(3))
        vx, vy, vz = b * z - c * y, c * x - a * z, a * y - b * x                    # how the neighbour moves relative to us
        d = g.xyz[g.nbr[:, k]] - g.xyz
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        speed = jnp.maximum(speed, jnp.where(other[k], vx * vx + vy * vy + vz * vz, 0))
        squeeze = squeeze - jnp.where(other[k], vx * d[:, 0] + vy * d[:, 1] + vz * d[:, 2], 0)
        touching = touching + other[k]
    speed, squeeze = jnp.sqrt(speed), squeeze / jnp.maximum(touching, 1)
    for _ in range(max(0, round(5 / km) - 1)):                      # keep the broken zone ~10 km wide on fine grids
        speed = jnp.maximum(speed, .85 * around(speed, cfg.n_face).max(1))
    return jnp.clip(speed / 1.4, 0, 1), jnp.clip(squeeze / 1.2, -1, 1)


def slip_all(stress, slip, strength, cfg, most=60):
    """Cells past their strength give way and shove most of the strain onto their neighbours, which may give way too.
    Quake sizes are not drawn from any table: they are how far that cascade happens to run.
    Returns (stress left, gave way bool, label of the cell each rupture began at)."""
    g, _ = _sizes(cfg.n_face)
    C = stress.shape[0]
    me = jnp.arange(C, dtype=jnp.int32)
    holds = jnp.where(slip > .04, 1.0, .06)                         # sound rock outside the broken zone takes little
    pass_on = KEPT / around(holds, cfg.n_face).sum(1)
    go = stress >= strength

    def body(s):
        st, go, done, lab, k = s
        got = around(jnp.where(go, st * pass_on, 0.0), cfg.n_face).sum(1) * holds * (1 + CRACK * jnp.sqrt(k))
        from_ = jnp.where(around(go, cfg.n_face), around(lab, cfg.n_face), -1).max(1)
        st = jnp.where(go, 0.0, st) + got
        lab = jnp.where((lab < 0) & (from_ >= 0), from_, lab)
        done = done | go
        return st, (st >= strength) & ~done, done, lab, k + 1
    st, go, done, lab, _ = jax.lax.while_loop(lambda s: s[1].any() & (s[4] < most), body,
                                              (stress, go, jnp.zeros(C, bool), jnp.where(go, me, -1), 0))
    # ruptures that met carry different labels only where they touch; one more pass is not worth its cost
    return jnp.clip(st, 0, 1), done, jnp.where(done, lab, -1)


def strength_of(seed, C):
    return .72 + .27 * scramble(jnp.arange(C), seed + 991)          # strong knots along a fault make big quakes possible


def load_rate(slip, tectonics):
    """Strain gained per week. A fast fault on an Earth-like planet refills in several decades."""
    return tectonics * slip / (28.0 * 52)


def magnitude(km2):
    """Moment-magnitude scaling: M = log10(area in km2) + 4."""
    return jnp.log10(jnp.maximum(km2, 1.0)) + 4.0


def _reach(cfg):
    _, km = _sizes(cfg.n_face)
    return max(4, min(24, round(40 / km))), float(np.exp(-km / 11.0))


def quake_intensity(w_before, w_after, cfg):
    """[C] 0..1 shaking felt between two worlds one step apart. 0.2 rattles, 0.5 cracks walls, 0.9 levels a town.
    Pass the world as it was before `nature.step` and the one after it. All zero in a quiet week."""
    fell = w_before.land.stress - w_after.land.stress
    return jax.lax.cond((fell > .3).any(), lambda f: _shake(f, w_after.water.moist * (w_after.land.height > 0), cfg),
                        lambda f: jnp.zeros_like(f), fell)


def _shake(fell, wet, cfg):
    g, km = _sizes(cfg.n_face)
    reps, fade = _reach(cfg)
    src = jnp.where(fell > .3, fell, 0.0)
    # the mean release nearby says how big the rupture is
    size = src
    for _ in range(max(2, min(12, round(12 / km)))):
        size = .2 * size + .2 * around(size, cfg.n_face).sum(1)
    peak = jnp.sqrt(jnp.clip(size * 1.6, 0, 1))
    peak = jnp.where(src > 0, jnp.maximum(peak, .12), 0)
    out = peak
    for _ in range(reps):
        out = jnp.maximum(out, fade * around(out, cfg.n_face).max(1))
    return jnp.clip(out * (.85 + .3 * wet), 0, 1)                   # soft wet ground shakes harder


def shaking(w, cells):
    """0..1 shaking at some cells, from this week's quake events alone (for systems that no longer hold the world as it
    was before). Coarser than `quake_intensity`: it knows each quake's centre and size, not the shape of its rupture."""
    g_xyz = make_grid(round((w.land.height.shape[0] / 6) ** .5)).xyz
    x = jnp.asarray(g_xyz)[jnp.clip(cells, 0)]
    q = jnp.asarray(g_xyz)[jnp.clip(w.ev.cell, 0)]
    km = RADIUS_KM * jnp.sqrt(jnp.maximum(2 - 2 * x @ q.T, 0))
    M = 5 + 4 * w.ev.mag                                            # inverse of the event's scaling
    half = jnp.sqrt(10 ** (M - 4) / jnp.pi)                         # radius of the broken patch
    i = jnp.clip((M - 5) / 2.6, .15, 1) * jnp.exp(-jnp.maximum(km - half, 0) / 11)
    return jnp.where(w.ev.kind == EV["quake"], i, 0).max(-1)


def biggest(lab, done, area, C):
    """The week's largest rupture: (its label, km2)."""
    n = segcount(lab, C, done)
    best = jnp.argmax(n)
    return best, jnp.where(lab == best, area, 0).sum()


def blob(cell, radius_km, cfg):
    """1 at `cell` fading to 0 at radius_km."""
    g, _ = _sizes(cfg.n_face)
    x = jnp.asarray(g.xyz)
    d = RADIUS_KM * jnp.sqrt(jnp.maximum(2 - 2 * x @ x[cell], 0))
    return jnp.clip(1 - d / jnp.maximum(radius_km, 1e-3), 0, 1)


def fires(key, dry, wind3, cfg, rate):
    """Up to 4 fires start this week where forest is dry (dry 0..1 = chance to carry flame) and run with the wind.
    Returns (burnt bool, label, start cells [4], started bool [4])."""
    g, km = _sizes(cfg.n_face)
    C = dry.shape[0]
    k1, k2 = jax.random.split(key)
    u = jax.random.uniform(k1, (C,))
    score = rate * g.area * dry / jnp.maximum(u, 1e-9)              # > 1 where lightning takes hold
    top, cell = jax.lax.top_k(score, 4)
    ok = top > 1

    def run(_):
        lab = jnp.full(C, -1, jnp.int32).at[jnp.where(ok, cell, C)].set(jnp.arange(4), mode="drop")
        d = g.xyz[g.nbr] - g.xyz[:, None]
        d = d / jnp.linalg.norm(d, axis=-1, keepdims=True)
        help_ = jnp.clip(1 - .12 * (d * wind3[:, None]).sum(-1), .3, 2.2)      # neighbour upwind of us carries fire here
        for i in range(max(3, min(14, round(26 / km)))):
            luck = scramble(jnp.arange(C) + i * C, jax.random.key_data(k2).ravel()[-1])
            carry = (around(lab, cfg.n_face) >= 0) * help_
            near = jnp.where(around(lab, cfg.n_face) >= 0, around(lab, cfg.n_face), -1).max(1)
            catch = (lab < 0) & (luck < 1.15 * dry * jnp.minimum(carry.sum(1), 1.6))
            lab = jnp.where(catch, near, lab)
        return lab
    lab = jax.lax.cond(ok.any(), run, lambda _: jnp.full(C, -1, jnp.int32), 0)
    return lab >= 0, lab, cell, ok
