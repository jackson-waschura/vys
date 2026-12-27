"""Sudden things. Each has a cause you can point at: strain along plate edges, dry forest, warm sea, dirty crowded towns."""
import functools
import jax
import jax.numpy as jnp
import numpy as np
from ..core.config import RADIUS_KM
from ..core.det import segcount
from ..core.grid import make_grid
from ..core.names import EV
from .air import around, toward
from .water import smooth01


KEPT = .40               # share of a slipping cell's strain that its neighbours take over; the rest is lost as shaking
PRY = .22                # extra pull at the tip of a running crack ...
CRACK = .065             # ... which grows with the root of its length (per sqrt of 10 km): long cracks are hard to stop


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


# The crust is broken on blocks of about 9 km at every map size. How far a crack runs depends on how finely rock is cut up,
# so this is what makes a big map have the same quakes as a small one.
def crust_n(n):
    """Largest divisor of n that is <= 64."""
    return max(d for d in range(1, min(n, 64) + 1) if n % d == 0)


def _middle(n):
    """[6*m*m] the cell of the n-map in the middle of each crust block."""
    m = crust_n(n)
    k = n // m
    f, j, i = np.meshgrid(np.arange(6), np.arange(m), np.arange(m), indexing="ij")
    return (((f * n + j * k + k // 2) * n + i * k + k // 2).ravel()).astype(np.int32)


def _onto(x, n):
    """Crust blocks -> the cells of the n-map they cover."""
    m = crust_n(n)
    k = n // m
    return x if k == 1 else jnp.repeat(jnp.repeat(x.reshape(6, m, m), k, 1), k, 2).reshape(-1)


def faults(w, cfg):
    """Per crust block: (slip 0..1 how fast plates grind past each other here, squeeze -1..1 push together > 0), 0 inside plates."""
    n = crust_n(cfg.n_face)
    g, km = _sizes(n)
    p = w.land.plate[_middle(cfg.n_face)]
    spin = [scramble(p, w.causes.seed * 3 + 11 + i) * 2 - 1 for i in range(3)]      # each plate turns about its own axis
    other = [q != p for q in _four(around(p, n))]
    near = [_four(around(s, n)) for s in spin]
    (x, y, z), to = g.xyz.T, toward(n)
    speed = squeeze = touching = 0.0
    for k in range(4):
        a, b, c = (near[i][k] - spin[i] for i in range(3))
        vx, vy, vz = b * z - c * y, c * x - a * z, a * y - b * x                    # how the neighbour moves relative to us
        d = to[:, k]
        speed = jnp.maximum(speed, jnp.where(other[k], vx * vx + vy * vy + vz * vz, 0))
        squeeze = squeeze - jnp.where(other[k], vx * d[:, 0] + vy * d[:, 1] + vz * d[:, 2], 0)
        touching = touching + other[k]
    speed, squeeze = jnp.sqrt(speed), squeeze / jnp.maximum(touching, 1)
    return jnp.clip(speed / 1.4, 0, 1), jnp.clip(squeeze / 1.2, -1, 1)


def crust(w, stress, weeks, cfg):
    """Load the faults for some weeks and let go what is past its strength. Returns (stress [C], gave way [C] bool,
    label [C] = a cell where that rupture began, slip [C], squeeze [C])."""
    n, m = cfg.n_face, crust_n(cfg.n_face)
    k = n // m
    slip, squeeze = faults(w, cfg)
    # one point strained to its limit is enough to start a rupture
    was = stress.reshape(6, m, k, m, k).max((2, 4)).reshape(-1)
    now, broke, lab = slip_all(jnp.clip(was + weeks * load_rate(slip, w.causes.tectonics), 0, 1), slip, _strength(w.causes.seed, m), cfg)
    lab = jnp.where(broke, jnp.asarray(_middle(n))[jnp.clip(lab, 0)], -1)
    up = lambda x: _onto(x, n)
    return jnp.clip(jnp.where(up(broke), up(now), stress + up(now - was)), 0, 1), up(broke), up(lab), up(slip), up(squeeze)


def slip_all(stress, slip, strength, cfg, most=200):
    """Crust blocks past their strength give way. The tip of the crack pries at the next cells, which join if they were loaded
    enough, and ground that slipped not long ago is slack and stops it. Quake sizes are not drawn from any table: they
    are how far that happens to run. Part of the strain moves onto the neighbours, which is why quakes breed quakes.
    Returns (stress left, gave way bool, label of the block each rupture began at)."""
    n = crust_n(cfg.n_face)
    _, km = _sizes(n)
    C = stress.shape[0]
    me = jnp.arange(C, dtype=jnp.int32)
    holds = jnp.where(slip > .04, 1.0, .06)                         # sound rock outside the broken zone takes little
    pass_on = KEPT / around(holds, n).sum(1)

    def body(s):
        st, go, done, lab, k = s
        got = around(jnp.where(go, st * pass_on, 0.0), n).sum(1) * holds
        from_ = around(jnp.where(go, lab, -1), n).max(1)
        pry = jnp.where(from_ >= 0, holds * jnp.minimum(PRY + CRACK * jnp.sqrt((k + 1) * km / 10), .5), 0)
        st = jnp.where(go, 0.0, st) + got
        done = done | go
        go = (st + pry >= strength) & (from_ >= 0) & ~done
        return st, go, done, jnp.where(go, from_, lab), k + 1
    go = stress >= strength
    st, _, done, lab, _ = jax.lax.while_loop(lambda s: s[1].any() & (s[4] < most), body,
                                             (stress, go, jnp.zeros(C, bool), jnp.where(go, me, -1), 0))
    return jnp.clip(st, 0, 1), done, jnp.where(done, lab, -1)


def strength_of(seed, C):
    """How much strain each stretch of ground bears: knots a few km to 40 km long that lock a fault and let it load up."""
    n = round((C / 6) ** .5)
    return _onto(_strength(seed, crust_n(n)), n)


def _strength(seed, n):
    _, km = _sizes(n)
    f, j, i = np.meshgrid(np.arange(6), np.arange(n), np.arange(n), indexing="ij")
    u = 0.0
    for size, salt in ((8, 991), (18, 992), (40, 993)):
        k = max(1, round(size / km))
        u = u + scramble(jnp.asarray((f * 4096 + j // k) * 4096 + i // k).ravel(), seed + salt) / 3
    return .45 + .54 * smooth01(u, .2, .8)


def load_rate(slip, tectonics):
    """Strain gained per week. A fast fault on an Earth-like planet refills in several decades."""
    return tectonics * slip / (28.0 * 52)


def magnitude(km2):
    """Moment-magnitude scaling: M = log10(area in km2) + 4."""
    return jnp.log10(jnp.maximum(km2, 1.0)) + 4.0


def _reach(cfg):
    _, km = _sizes(cfg.n_face)
    return max(4, min(48, round(40 / km))), float(np.exp(-km / 11.0))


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
    size = jax.lax.fori_loop(0, max(2, min(16, round(12 / km))), lambda _, q: .2 * q + .2 * around(q, cfg.n_face).sum(1), src)
    peak = jnp.sqrt(jnp.clip(size * 1.6, 0, 1))
    peak = jnp.where(src > 0, jnp.maximum(peak, .12), 0)
    out = jax.lax.fori_loop(0, reps, lambda _, q: jnp.maximum(q, fade * around(q, cfg.n_face).max(1)), peak)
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
    return jnp.where((w.ev.kind == EV["quake"]) & (w.ev.a < 0), i, 0).max(-1)


def biggest(lab, done, area, C, care=0.0):
    """The rupture of the week most worth telling, by size and by how near people it began: (its label, km2)."""
    best = jnp.argmax(segcount(lab, C, done) * (.15 + care))
    _, km = _sizes(crust_n(round((C / 6) ** .5)))
    return best, jnp.where(lab == best, area, 0).sum() * min(1.0, 11 / km)      # a fault zone is some 11 km wide, however big the cells


def blob(cell, radius_km, cfg):
    """1 at `cell` fading to 0 at radius_km."""
    g, _ = _sizes(cfg.n_face)
    x = jnp.asarray(g.xyz)
    d = RADIUS_KM * jnp.sqrt(jnp.maximum(2 - 2 * x @ x[cell], 0))
    return jnp.clip(1 - d / jnp.maximum(radius_km, 1e-3), 0, 1)


def parched(moist, T, snow):
    """0..1 how readily dead leaves and grass would carry a flame."""
    return smooth01(-moist, -.26, -.05) * smooth01(T, 8, 30) * (1 - smooth01(snow, 0, 5))


def fuel(plants):
    return smooth01(plants, .15, .6)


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
        help_ = jnp.clip(1 - .12 * (toward(cfg.n_face) * wind3.T[:, None]).sum(-1), .3, 2.2)      # neighbour upwind of us carries fire here
        salt = jax.random.key_data(k2).ravel()[-1]

        def spread(i, lab):
            from_ = around(lab, cfg.n_face)
            carry = ((from_ >= 0) * help_).sum(1)
            catch = (lab < 0) & (scramble(jnp.arange(C) + i * C, salt) < 1.15 * dry * jnp.minimum(carry, 1.6))
            return jnp.where(catch, from_.max(1), lab)
        return jax.lax.fori_loop(0, max(3, min(32, round(26 / km))), spread, lab)
    lab = jax.lax.cond(ok.any(), run, lambda _: jnp.full(C, -1, jnp.int32), 0)
    return lab >= 0, lab, cell, ok
