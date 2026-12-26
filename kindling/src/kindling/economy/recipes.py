"""How people turn one stuff into another. `mats.src` keeps only what went in and by which process, so shares, heat and
yield are asked of the law of materials itself, for every heat at which anyone here ever works."""
import jax
import jax.numpy as jnp
import numpy as np

from .. import materials
from ..core import config as K
from ..core.struct import struct

# People judge a fire by its colour, so they know these heats and none between. Everything is tried and repeated at one of them.
HEATS = np.array([20, 350, 525, 700, 850, 1000, 1150, 1350, 1600, 1900], np.float32)
SHARES = np.array([.55, .45, .7, .3, .85, .15, .95, .05], np.float32)     # as in materials.slots
SAME = .1                # products closer than this pass for the same stuff
R = np.arange(K.N_RAW, K.N_MATS)


@struct
class Book:
    """For each made slot r and each heat h: the best way to repeat it without going above that heat."""
    a: jnp.ndarray       # [R] int32
    b: jnp.ndarray       # [R] int32, -1 none
    proc: jnp.ndarray    # [R] int32
    part: jnp.ndarray    # [R,H] mass share of a in the charge
    out: jnp.ndarray     # [R,H] tonnes of product from a tonne of charge; 0 = cannot be made at this heat


def heat_index(fire):
    """Hottest colour a fire of so many degrees reaches."""
    return jnp.clip((jnp.asarray(fire)[..., None] >= HEATS).sum(-1) - 1, 0, len(HEATS) - 1)


def book(w):
    m = w.mats
    a, b, proc = m.src[R, 0], m.src[R, 1], m.src[R, 2]
    share = jnp.where(b[:, None] >= 0, SHARES, 1.)                                            # [R,F]
    pa, pb = m.props[jnp.clip(a, 0)], m.props[jnp.where(b >= 0, b, jnp.clip(a, 0))]
    f = lambda pa, pb, x, p, t: materials.react_full(pa, pb, x, p, t, w.key)
    f = jax.vmap(f, (None, None, 0, None, None))
    f = jax.vmap(f, (None, None, None, None, 0))
    real = m.alive[R] & (a >= 0)
    def eight(x):
        real, pa, pb, share, proc, goal = x
        def ask():
            made, out = jax.vmap(f, (0, 0, 0, 0, None))(pa, pb, share, proc, jnp.asarray(HEATS))           # [8,H,F]
            return jnp.where(materials.distance(made, goal[:, None, None]) < SAME, out, 0.)
        return jax.lax.cond(real.any(), ask, lambda: jnp.zeros((8, len(HEATS), len(SHARES))))
    # slots fill from the first up, so young planets skip most of this
    out = jax.lax.map(eight, jax.tree.map(lambda x: x.reshape(-1, 8, *x.shape[1:]), (real, pa, pb, share, jnp.clip(proc, 0), m.props[R])))
    out = jnp.where(real[:, None, None], out.reshape(len(R), len(HEATS), -1), 0.)
    k = jnp.argmax(out - 1e-4 * jnp.arange(len(SHARES)), -1)
    best = jnp.take_along_axis(out, k[..., None], -1)[..., 0]
    part = jnp.take_along_axis(jnp.broadcast_to(share[:, None], out.shape), k[..., None], -1)[..., 0]
    # a hot fire can always be let down
    def hotter(c, x):
        o, p = c
        take = x[0] > o + 1e-3
        c = jnp.where(take, x[0], o), jnp.where(take, x[1], p)
        return c, c
    _, (best, part) = jax.lax.scan(hotter, (jnp.zeros(len(R)), jnp.ones(len(R))), (best.T, part.T))
    return Book(a, b, proc, part.T, best.T)


def try_out(w, a, b, process, temp):
    """Work one small batch of something: (world, slot of what came out, share of a in it, tonnes out per tonne in)."""
    got = materials.preview(w.mats, w.key, a, b, process, temp)
    w, slot = materials.discover(w, a, b, process, temp)
    return w, slot.astype(jnp.int32), got.share, got.out


def known(w):
    """[S,R] A way of making something is remembered only while its product is around to be copied: in store, or at a
    neighbour's."""
    si = w.sites
    near = ((si.link >= 0)[..., None] & (si.stock[jnp.clip(si.link, 0)][:, :, K.N_RAW:] > .02)).any(1)
    return w.mats.alive[R] & ((si.stock[:, K.N_RAW:] > .0005) | near) & si.alive[:, None]


def edge(w, bk, fire, price=None):
    """`price` [S,M]: what the product fetches, if more than its worth here.
    (worth gained per tonne of charge [S,R], tonnes out per tonne in [S,R], share of a [S,R]) at each site's fire."""
    h = heat_index(fire)
    out, part, v = bk.out[:, h].T, bk.part[:, h].T, w.sites.value
    cost = part * v[:, jnp.clip(bk.a, 0)] + (1 - part) * jnp.where(bk.b >= 0, v[:, jnp.clip(bk.b, 0)], 0.)
    gets = v if price is None else price
    return jnp.where(out > 0, out * gets[:, K.N_RAW:] - cost, 0.), out, part
