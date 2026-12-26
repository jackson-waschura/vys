"""Making machines blindly and changing them blindly. Nothing here knows what any part is for."""
import jax
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.names import N_PARTS, PART
from ..core.state import Design
from .physics import NB_, NBR, XYZ, _Y, _nb, _pad, _together

_flat = lambda d: jnp.stack([d.part.reshape(-1), d.orient.reshape(-1), d.mat.reshape(-1)])          # [3, 120]
_make = lambda a: Design(*(v.astype(jnp.int32).reshape(K.DESIGN_SHAPE) for v in a))
_SIZE = np.array(K.DESIGN_SHAPE)
_STEP = np.array([20, 4, 1])


def _standing(full):
    lab, _, _ = _together(full[:, None] & _nb(full))
    return full & (lab[:, None] == jnp.where(full & (_Y == 0), lab, -1)[_Y == 0]).any(-1)


def is_valid(design: Design):
    """Every index in range, at least one block, and every block joined to the ground through its neighbours."""
    a = _flat(design)
    full = a[0] > 0
    inside = ((a >= 0) & (a < jnp.array([N_PARTS, 6, K.N_MATS])[:, None])).all()
    return inside & full.any() & (_standing(full) == full).all()


def settle(design: Design) -> Design:
    """Drop blocks that nothing holds up. Useful after a blind change."""
    keep = _standing(design.part.reshape(-1) > 0).reshape(K.DESIGN_SHAPE)
    return jax.tree.map(lambda a: jnp.where(keep, a, 0), design)


def _any(key, mask):
    """Index of a random True (0 if there is none)."""
    return jnp.argmax(mask * (jax.random.uniform(key, mask.shape) + 1e-3))


def random_design(key, avail_mats_mask, smallest=2, largest=6) -> Design:
    """A blind heap of 2..6 touching blocks that stands on the ground, made of one or two stuffs. Nothing about it is
    meant. `smallest` and `largest` are plain ints."""
    kn, k0, ks, kp, ko, km = jax.random.split(key, 6)
    n = jax.random.randint(kn, (), smallest, largest + 1)
    full = jnp.zeros(NB_, bool).at[_any(k0, jnp.asarray(_Y == 0))].set(True)

    def more(full, x):
        i, k = x
        spot = _any(k, ~full & _nb(full).any(-1))
        return full.at[spot].set(full[spot] | (i < n)), None
    full, _ = jax.lax.scan(more, full, (jnp.arange(1, largest), jax.random.split(ks, largest - 1)))
    two = jax.vmap(lambda k: _any(k, avail_mats_mask))(jax.random.split(km, 2))
    a = jnp.stack([jax.random.randint(kp, (NB_,), 1, N_PARTS), jax.random.randint(ko, (NB_,), 0, 6),
                   two[jax.random.randint(jax.random.fold_in(km, 1), (NB_,), 0, 2)]])
    return _make(jnp.where(full, a, 0))


# what a change does, and how often
OPS = dict(grow=.29, part=.13, orient=.12, stuff=.09, drop=.10, copy=.07, swap=.05, recast=.04, shift=.04, wedge=.07)


def _change(key, a, avail):
    """One blind change to a flat design. Moves are written as "each block now holds what was at src", 120 = nothing."""
    k = jax.random.split(key, 7)
    op = jnp.searchsorted(jnp.cumsum(jnp.array(list(OPS.values()))), jax.random.uniform(k[0]) * .9999)
    is_ = dict(zip(OPS, jnp.arange(len(OPS)) == op))
    full, me = a[0] > 0, jnp.arange(NB_)
    here, there = _any(k[1], full), _any(k[2], full)
    side, part, o1, ax, off = jax.random.randint(k[3], (5,), 0, jnp.array([6, N_PARTS - 1, 6, 3, 6]))
    part = part + 1
    coin = jax.random.uniform(k[4], (4,))
    mat = _any(k[5], avail)
    beside = jnp.asarray(NBR)[here, side]                              # the side of a random block, if it is free
    free = (beside < NB_) & (_pad(a[0])[beside] == 0)
    spot = jnp.where(free, beside, _any(k[6], ~full & _nb(full).any(-1)))
    # a new block is as often as not in line with the join, and often of its neighbour's stuff
    along = jnp.where(coin[0] < .4, side ^ (o1 & 1), jnp.where(coin[0] < .65, a[1, here], o1))
    fresh = jnp.stack([part, along, jnp.where(coin[1] < .5, a[2, here], mat)])

    swap = me.at[here].set(there).at[there].set(here)
    xyz = jnp.asarray(XYZ)
    d, s = off // 2, 1 - 2 * (off % 2)
    q = xyz[:, d] - s                                                  # shift the whole thing one block along d
    shift = jnp.where((q >= 0) & (q < jnp.asarray(_SIZE)[d]), me - s * jnp.asarray(_STEP)[d], NB_)
    # wedge: everything beyond a cut moves out by one, and the gap is bridged where something was cut through
    s = jnp.where(coin[2] < .5, 1, -1)
    q, step = xyz[:, ax] * s, s * jnp.asarray(_STEP)[ax]
    cut = q == q[here]
    room = ~(full & (q == jnp.where(s > 0, jnp.asarray(_SIZE)[ax] - 1, 0))).any()
    inner = jnp.where(xyz[:, ax] == jnp.where(s > 0, 0, jnp.asarray(_SIZE)[ax] - 1), NB_, me - step)
    wedge = jnp.where(room, jnp.where(cut, NB_, jnp.where(q > q[here], inner, me)), me)
    seam = is_["wedge"] & room & cut & full & (_pad(full)[inner] | (me == here))
    src = jnp.select([is_["swap"], is_["shift"], is_["wedge"]], [swap, shift, wedge], me)
    b = _pad(a.T)[src].T
    bridge = jnp.stack([jnp.full(NB_, jnp.where(coin[3] < .5, PART["beam"], PART["shaft"])), jnp.full(NB_, ax * 2), a[2]])
    b = jnp.where(seam, bridge, b)

    at = jnp.where(is_["grow"] | is_["copy"], spot, here)
    now = b[:, at]
    new = jnp.select([is_["grow"], is_["copy"], is_["part"], is_["orient"], is_["stuff"], is_["drop"], is_["wedge"] & room],
                     [fresh, a[:, here], now.at[0].set(part), now.at[1].set(o1), now.at[2].set(mat), jnp.zeros(3, a.dtype),
                      jnp.stack([part, jnp.where(coin[0] < .7, ax * 2 + (o1 & 1), o1), a[2, here]])], now)
    b = b.at[:, at].set(new)
    b = b.at[2].set(jnp.where(is_["recast"] & full & (a[2] == a[2, here]), mat, b[2]))
    return jnp.where((b[0] > 0).any(), b, a)


def mutate(key, design: Design, avail_mats_mask, steps=4) -> Design:
    """One to `steps` blind changes (few more often than many), then whatever nothing holds up falls away."""
    kn, ks = jax.random.split(key)
    n = jnp.searchsorted(1 - .5 ** jnp.arange(1, steps), jax.random.uniform(kn)) + 1

    def one(a, x):
        i, k = x
        return jnp.where(i < n, _change(k, a, avail_mats_mask), a), None
    a, _ = jax.lax.scan(one, _flat(design), (jnp.arange(steps), jax.random.split(ks, steps)))
    new = settle(_make(a))
    return jax.tree.map(lambda x, y: jnp.where((new.part > 0).any(), x, y), new, design)


def join(key, one: Design, other: Design) -> Design:
    """Set the second machine beside or into the first at a random offset. Where they meet, usually the first wins."""
    k = jax.random.split(key, 2)
    off = jax.random.randint(k[0], (3,), jnp.array([-3, -1, -2]), jnp.array([4, 3, 3]))
    q = jnp.asarray(XYZ) - off
    src = jnp.where(((q >= 0) & (q < _SIZE)).all(-1), q @ jnp.asarray(_STEP), NB_)
    a, b = _flat(one), _pad(_flat(other).T)[src].T
    b_wins = jax.random.uniform(k[1]) < .3
    return settle(_make(jnp.where(jnp.where(b_wins, b[0] == 0, a[0] > 0), a, b)))
