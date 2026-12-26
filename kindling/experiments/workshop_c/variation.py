"""Blind variation. Nothing here knows what any part is for; every change is as likely as its arithmetic says.

random_design(key, avail)            a small clump of random blocks standing on the ground
mutate(key, design, avail)           one to a few random edits
join(key, a, b)                      part of one design stuck onto another
is_valid(design)                     hangs together, touches the ground, not empty
"""
import jax
import jax.numpy as jnp
import numpy as np

from kindling.core.names import N_PARTS
from kindling.core.state import Design
from .physics import N, NB, NX, NY, NZ, Y, nbr, reach

SHAPE = (NX, NY, NZ)
_GROUND = jnp.asarray((Y == 0))


def is_valid(design: Design):
    """Single design -> bool. A path longer than 14 blocks from the ground counts as not connected."""
    solid = design.part > 0
    return solid.any() & (reach(solid, jnp.asarray(_GROUND)) == solid).all() & (design.part >= 0).all() & (
        design.part < N_PARTS).all()


def settle(design: Design) -> Design:
    """Drop whatever is no longer joined to the ground."""
    keep = reach(design.part > 0, jnp.asarray(_GROUND))
    z = lambda a: jnp.where(keep, a, 0)
    return Design(z(design.part), z(design.orient), z(design.mat))


def _pick(key, mask):
    """A random true position of a flat mask (0 if none)."""
    u = jax.random.uniform(key, mask.shape)
    return jnp.argmax(jnp.where(mask, u, -1.))


def _block(key, avail):
    k = jax.random.split(key, 3)
    part = jax.random.randint(k[0], (), 1, N_PARTS)
    orient = jax.random.randint(k[1], (), 0, 6)
    return part, orient, _pick(k[2], avail).astype(jnp.int32)


def _put(ds, c, part, orient, mat):
    x, y, z = c // 20, c // 4 % 5, c % 4
    return Design(ds.part.at[x, y, z].set(part), ds.orient.at[x, y, z].set(orient), ds.mat.at[x, y, z].set(mat))


def _beside(solid):
    b = jnp.zeros_like(solid)
    for d in range(6):
        b = b | nbr(solid, d, False)
    return b


def random_design(key, avail, most=14) -> Design:
    """1..most random blocks, each laid against an earlier one, the first on the ground. avail: [M] bool."""
    kn, ks, kb = jax.random.split(key, 3)
    n = jax.random.randint(kn, (), 2, most + 1)
    z = jnp.zeros(SHAPE, jnp.int32)
    c0 = _pick(ks, jnp.asarray(_GROUND).ravel())

    def add(ds, ik):
        i, k = ik
        k1, k2 = jax.random.split(k)
        solid = ds.part > 0
        c = jnp.where(i == 0, c0, _pick(k1, (_beside(solid) & ~solid).ravel()))
        new = _put(ds, c, *_block(k2, avail))
        return jax.tree.map(lambda a, b: jnp.where(i < n, a, b), new, ds), None

    return jax.lax.scan(add, Design(z, z, z), (jnp.arange(most), jax.random.split(kb, most)))[0]


def _shift(a, s):
    for ax in range(3):
        a = jnp.roll(a, s[ax], ax)
    return a


def _moved(ds, s):
    """Design slid by s blocks; what leaves the box is lost."""
    inside = _shift(jnp.pad(jnp.ones(SHAPE, bool), 0), s)
    g = jnp.stack(jnp.meshgrid(*[jnp.arange(n) for n in SHAPE], indexing="ij"))
    ok = jnp.ones(SHAPE, bool)
    for ax, n in enumerate(SHAPE):
        q = g[ax] - s[ax]
        ok &= (q >= 0) & (q < n)
    return Design(*[jnp.where(ok & inside, _shift(a, s), 0) for a in (ds.part, ds.orient, ds.mat)])


def _edit(key, ds, avail):
    k = jax.random.split(key, 6)
    kind = jax.random.choice(k[0], 9, p=jnp.array([.27, .12, .14, .09, .12, .08, .06, .06, .06]))
    solid = ds.part > 0
    part, orient, mat = _block(k[1], avail)
    rim = (_beside(solid) & ~solid) | (jnp.asarray(_GROUND) & ~solid.any())
    here, there = _pick(k[2], solid.ravel()), _pick(k[3], rim.ravel())
    any_solid = solid.any()
    p, o, m = ds.part.ravel(), ds.orient.ravel(), ds.mat.ravel()
    h2 = _pick(k[4], (solid.ravel()) & (jnp.arange(N) != here))
    d = jax.random.randint(k[5], (), 0, 6)

    def add(): return _put(ds, there, part, orient, mat)
    def part_(): return _put(ds, here, part, o[here], m[here])
    def turn(): return _put(ds, here, p[here], orient, m[here])
    def stuff(): return _put(ds, here, p[here], o[here], mat)
    def drop(): return _put(ds, here, 0, 0, 0)

    def swap():
        a = _put(ds, here, p[h2], o[h2], m[h2])
        return _put(a, h2, p[here], o[here], m[here])

    def copy(): return _put(ds, there, p[here], o[here], m[here])

    def slip():
        """Push a block one place over, into the gap it leaves open."""
        t = jnp.asarray(NB)[here, d]
        free = (t < N) & (p[jnp.minimum(t, N - 1)] == 0)
        a = _put(_put(ds, here, 0, 0, 0), jnp.minimum(t, N - 1), p[here], o[here], m[here])
        return jax.tree.map(lambda u, v: jnp.where(free, u, v), a, ds)

    def slide():
        s = jnp.zeros(3, jnp.int32).at[d // 2].set(1 - 2 * (d % 2))
        return _moved(ds, s)

    new = [f() for f in (add, part_, turn, stuff, drop, swap, copy, slip, slide)]
    new = jax.tree.map(lambda *a: jnp.stack(a)[kind], *new)
    fresh = _put(ds, there, part, orient, mat)
    return jax.tree.map(lambda a, b: jnp.where(any_solid, a, b), new, fresh)


def mutate(key, design: Design, avail, most=4) -> Design:
    """1..most random edits (few more often than many), then anything left hanging in the air falls off."""
    k = jax.random.split(key, most + 1)
    n = 1 + jnp.minimum(jax.random.geometric(k[0], .5) - 1, most - 1)

    def one(ds, ik):
        i, kk = ik
        new = _edit(kk, ds, avail)
        return jax.tree.map(lambda a, b: jnp.where(i < n, a, b), new, ds), None

    return settle(jax.lax.scan(one, design, (jnp.arange(most), k[1:]))[0])


def join(key, a: Design, b: Design) -> Design:
    """b, slid by a random step, fills the places a leaves empty on one side of a random cut."""
    k = jax.random.split(key, 4)
    s = jnp.array([jax.random.randint(k[0], (), -2, 3), 0, jax.random.randint(k[1], (), -1, 2)])
    b = _moved(b, s)
    ax = jax.random.randint(k[2], (), 0, 4)
    g = jnp.stack(jnp.meshgrid(*[jnp.arange(n) for n in SHAPE], indexing="ij"))
    cut = jax.random.randint(k[3], (), 1, 5)
    side = jnp.where(ax < 3, jnp.take(g, jnp.minimum(ax, 2), 0) >= cut, a.part == 0)
    return settle(Design(*[jnp.where(side & (y > 0) | (side & (ax < 3)), v, u) for u, v, y in
                           ((a.part, b.part, b.part), (a.orient, b.orient, b.part), (a.mat, b.mat, b.part))]))
