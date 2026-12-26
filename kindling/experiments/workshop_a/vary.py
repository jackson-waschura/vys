"""Blind change. Nothing here knows which parts belong together."""
import jax
import jax.numpy as jnp
import numpy as np

from kindling.core import config as K
from kindling.core.names import N_PARTS
from kindling.core.state import Design
from .designs import _pick, settle_design
from .physics import NBR, _pad

_flat = lambda d: jnp.stack([d.part.reshape(-1), d.orient.reshape(-1), d.mat.reshape(-1)])          # [3, 120]
_make = lambda a: Design(*(v.reshape(K.DESIGN_SHAPE) for v in a))


def _shift(a, off):
    """Move a flat design by whole blocks; what leaves the bench is lost."""
    x = a.reshape(3, *K.DESIGN_SHAPE)
    for ax in range(3):
        n = K.DESIGN_SHAPE[ax]
        src = jnp.arange(n) - off[ax]
        y = jnp.take(x, jnp.clip(src, 0, n - 1), axis=ax + 1)
        s = [1, 1, 1, 1]
        s[ax + 1] = n
        x = jnp.where(((src >= 0) & (src < n)).reshape(s), y, 0)
    return x.reshape(3, -1)


def _change(key, a, avail):
    k = jax.random.split(key, 9)
    full = a[0] > 0
    near = ~full & _pad(full)[NBR].any(-1)
    here, there, spot = _pick(k[0], full), _pick(k[1], full), _pick(k[2], near)
    part, orient = jax.random.randint(k[3], (), 1, N_PARTS), jax.random.randint(k[4], (), 0, 6)
    mat = _pick(k[5], avail)
    coin = jax.random.uniform(k[6], (3,))
    nb = jnp.asarray(NBR)[spot]
    mate = nb[_pick(k[7], _pad(full)[nb])]                      # the block the new one leans on
    fresh = jnp.stack([part, jnp.where(coin[0] < .5, a[1, mate], orient), jnp.where(coin[1] < .5, a[2, mate], mat)])
    off = jax.random.choice(k[8], jnp.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]))
    op = jax.random.choice(k[8], 9, p=jnp.array([.16, .14, .14, .28, .10, .06, .04, .04, .04]))
    out = jnp.stack([
        a.at[0, here].set(part), a.at[1, here].set(orient), a.at[2, here].set(mat),
        a.at[:, spot].set(fresh), a.at[:, here].set(0), a.at[:, spot].set(a[:, mate]),
        a.at[:, here].set(a[:, there]).at[:, there].set(a[:, here]),
        a.at[2].set(jnp.where(full & (a[2] == a[2, here]), mat, a[2])), _shift(a, off)])[op]
    return jnp.where((out[0] > 0).any(), out, a)


def mutate(key, design: Design, avail, steps=4) -> Design:
    """One to four blind changes, then whatever nothing holds up falls away."""
    kn, *ks = jax.random.split(key, steps + 1)
    n = 1 + jnp.minimum(jax.random.geometric(kn, .5) - 1, steps - 1)
    a = _flat(design)
    for i, k in enumerate(ks):
        a = jnp.where(i < n, _change(k, a, avail), a)
    return settle_design(_make(a.astype(jnp.int32)))


def join(key, one: Design, other: Design) -> Design:
    """Set the second machine beside or into the first at a random offset; the first keeps its blocks."""
    k = jax.random.split(key, 3)
    off = jnp.stack([jax.random.randint(k[0], (), -3, 4), jax.random.randint(k[1], (), -1, 3), jax.random.randint(k[2], (), -2, 3)])
    a, b = _flat(one), _shift(_flat(other), off)
    return settle_design(_make(jnp.where(a[0] > 0, a, b).astype(jnp.int32)))
