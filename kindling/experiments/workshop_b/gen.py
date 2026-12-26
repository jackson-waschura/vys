"""Blind making and changing of designs. Nothing in here has an opinion about what is useful."""
import jax
import jax.numpy as jnp
import numpy as np
from kindling.core import config as K
from kindling.core.names import N_PARTS
from kindling.core.state import Design

SHAPE, N = K.DESIGN_SHAPE, K.N_BLOCKS
_STEP = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
_XYZ = np.stack(np.unravel_index(np.arange(N), SHAPE), -1)


def _neighbours():
    t = np.full((N, 6), N, np.int32)
    for i, p in enumerate(_XYZ):
        for d, s in enumerate(_STEP):
            q = p + s
            if np.all(q >= 0) and np.all(q < SHAPE):
                t[i, d] = np.ravel_multi_index(q, SHAPE)
    return t


NBR = _neighbours()                                       # [N, 6], N = outside


def _shift(m, d):
    ax, back = d // 2, d % 2
    pad = [(0, 0, 0)] * 3
    pad[ax] = (1, -1, 0) if back else (-1, 1, 0)
    return jax.lax.pad(m, jnp.asarray(False), pad)


def standing(part):
    """[6,5,4] bool: blocks joined to the ground through other blocks."""
    solid = part > 0
    s = solid & (_XYZ[:, 1].reshape(SHAPE) == 0)

    def go(s, _):
        for d in (3, 2, 1, 0, 5, 4):
            s = s | (solid & _shift(s, d))
        return s, None
    return jax.lax.scan(go, s, None, length=6)[0]


def is_valid(design) -> jnp.ndarray:
    """Indices in range, something there, and every block joined to the ground."""
    p, o, m = design.part, design.orient, design.mat
    rng = jnp.all((p >= 0) & (p < N_PARTS) & (o >= 0) & (o < 6) & (m >= 0) & (m < K.N_MATS))
    return rng & jnp.any(p > 0) & jnp.all(standing(p) == (p > 0))


def _any(key, mask):
    """Index of a random True (0 if there is none)."""
    return jnp.argmax(mask * (jax.random.uniform(key, mask.shape) + 1e-3))


def _place(d3, i, part, orient, mat, when=True):
    p, o, m = d3
    put = lambda a, v: a.at[i].set(jnp.where(when, v, a[i]))
    return put(p, part), put(o, orient), put(m, mat)


def _grow(key, d3, avail):
    """A random part on a random free side of a random block. Half the time made of what its neighbour is made of,
    and more often than not in line with it."""
    k = jax.random.split(key, 8)
    p, o, m = d3
    i = _any(k[0], p > 0)
    side = jax.random.randint(k[1], (), 0, 6)
    j = jnp.asarray(NBR)[i, side]
    part = jax.random.randint(k[2], (), 1, N_PARTS)
    ori = jnp.where(jax.random.uniform(k[3]) < .4, side ^ jax.random.randint(k[4], (), 0, 2),
                    jnp.where(jax.random.uniform(k[5]) < .4, o[i], jax.random.randint(k[6], (), 0, 6)))
    mat = jnp.where(jax.random.uniform(k[7]) < .5, m[i], _any(jax.random.fold_in(key, 1), avail))
    jj = jnp.minimum(j, N - 1)
    return _place(d3, jj, part, ori, mat, (j < N) & (p[jj] == 0))


def _flat(d):
    return d.part.reshape(N), d.orient.reshape(N), d.mat.reshape(N)


def _design(d3):
    p, o, m = [x.reshape(SHAPE) for x in d3]
    keep = standing(p)
    z = lambda a: jnp.where(keep, a, 0).astype(jnp.int32)
    return Design(z(p), z(o), z(m))


def random_design(key, avail, extra=4):
    """One to 1 + `extra` random blocks in a clump that reaches the ground."""
    k = jax.random.split(key, 6)
    z = jnp.zeros(N, jnp.int32)
    i = _any(k[0], jnp.asarray((_XYZ[:, 1] == 0) & (_XYZ[:, 0] > 0) & (_XYZ[:, 0] < 5)))
    d3 = _place((z, z, z), i, jax.random.randint(k[1], (), 1, N_PARTS), jax.random.randint(k[2], (), 0, 6), _any(k[3], avail))
    n = jax.random.randint(k[4], (), 1, extra + 1)

    def more(d3, x):
        i, kk = x
        new = _grow(kk, d3, avail)
        return jax.tree.map(lambda a, b: jnp.where(i < n, b, a), d3, new), None
    d3, _ = jax.lax.scan(more, d3, (jnp.arange(extra), jax.random.split(k[5], extra)))
    return _design(d3)


def _tweak(key, d3, avail):
    """One small blind change."""
    k = jax.random.split(key, 7)
    p, o, m = d3
    i = _any(k[0], p > 0)
    kind = jax.random.choice(k[1], 8, p=jnp.asarray([.30, .10, .15, .13, .11, .09, .04, .08]))
    grown = _grow(k[2], d3, avail)
    gone = _place(d3, i, 0, 0, 0)
    other = _place(d3, i, jax.random.randint(k[3], (), 1, N_PARTS), o[i], m[i])
    turned = _place(d3, i, p[i], jax.random.randint(k[4], (), 0, 6), m[i])
    stuff = _place(d3, i, p[i], o[i], _any(k[5], avail))
    side = jax.random.randint(k[6], (), 0, 6)
    j = jnp.asarray(NBR)[i, side]
    copied = _place(d3, jnp.minimum(j, N - 1), p[i], o[i], m[i], j < N)      # the same again beside it
    mt = _any(k[5], avail)
    remade = (p, o, jnp.where((m == m[i]) & (p > 0), mt, m))                 # one material swapped for another throughout
    pick = lambda *xs: jnp.stack(xs)[kind]
    return jax.tree.map(pick, grown, gone, other, turned, stuff, copied, remade, wedge(k[2], d3, i, avail))


def wedge(key, d3, i, avail):
    """Push everything on one side of block i one block further out and put a random part in the gap."""
    k = jax.random.split(key, 5)
    ax, sg = jax.random.randint(k[0], (), 0, 3), jnp.where(jax.random.bernoulli(k[1]), 1, -1)
    xyz, step = jnp.asarray(_XYZ), jnp.asarray([20, 4, 1])[ax] * sg
    pos = xyz[:, ax] * sg
    beyond = pos >= pos[i]                                                   # block i itself moves out
    last = jnp.where(sg > 0, jnp.asarray(SHAPE)[ax] - 1, 0) * sg
    fits = ~jnp.any((d3[0] > 0) & (pos == last))
    src = jnp.clip(jnp.arange(N) - step, 0, N - 1)
    moved = jax.tree.map(lambda a: jnp.where(beyond, jnp.where(pos == pos[i], 0, a[src]), a), d3)
    # bridge the gap wherever something was cut: straight blocks carry on, the chosen one gets the new part
    seam = (pos == pos[i]) & (d3[0] > 0) & (d3[0][src] > 0) & (pos > jnp.where(sg > 0, 0, 1 - jnp.asarray(SHAPE)[ax]))
    fill = jnp.where(jnp.arange(N) == i, jax.random.randint(k[2], (), 1, N_PARTS), 1)      # beams elsewhere
    along = ax * 2 + (sg < 0)
    ori = jnp.where(jnp.arange(N) == i, jnp.where(jax.random.uniform(k[3]) < .7, along ^ jax.random.randint(k[4], (), 0, 2), d3[1]), along)
    put = seam | (jnp.arange(N) == i)
    moved = (jnp.where(put, fill, moved[0]), jnp.where(put, ori, moved[1]), jnp.where(put, d3[2], moved[2]))
    return jax.tree.map(lambda a, b: jnp.where(fits, b, a), d3, moved)


def slide(d3, key):
    """Move the whole thing one block along x or z if it fits."""
    d = jnp.asarray([0, 1, 4, 5])[jax.random.randint(key, (), 0, 4)]
    p = d3[0]
    fits = ~jnp.any((p > 0) & (jnp.asarray(NBR)[:, d] == N))
    src = jnp.asarray(NBR)[:, d ^ 1]
    moved = jax.tree.map(lambda a: jnp.where(src < N, a[jnp.minimum(src, N - 1)], 0), d3)
    return jax.tree.map(lambda a, b: jnp.where(fits, b, a), d3, moved)


def mutate(key, design, avail, most=4):
    k = jax.random.split(key, 3)
    d3 = _flat(design)
    n = 1 + jnp.minimum(jax.random.geometric(k[0], .55) - 1, most - 1)

    def go(d3, x):
        i, kk = x
        new = _tweak(kk, d3, avail)
        return jax.tree.map(lambda a, b: jnp.where(i < n, b, a), d3, new), None
    d3, _ = jax.lax.scan(go, d3, (jnp.arange(most), jax.random.split(k[1], most)))
    moved = slide(d3, k[2])
    d3 = jax.tree.map(lambda a, b: jnp.where(jax.random.uniform(jax.random.fold_in(key, 9)) < .1, b, a), d3, moved)
    return _design(d3)


def join(key, a, b):
    """Put two designs in one frame, b shifted at random; where they clash a wins or b wins."""
    k = jax.random.split(key, 3)
    s = jax.random.randint(k[0], (3,), jnp.asarray([-3, -1, -2]), jnp.asarray([4, 2, 3]))
    src = jnp.asarray(_XYZ) - s
    inside = jnp.all((src >= 0) & (src < jnp.asarray(SHAPE)), -1)
    at = jnp.where(inside, src[:, 0] * 20 + src[:, 1] * 4 + src[:, 2], 0)
    fa, fb = _flat(a), jax.tree.map(lambda x: jnp.where(inside, x[at], 0), _flat(b))
    over = jnp.where(jax.random.uniform(k[1]) < .7, (fa[0] == 0) & (fb[0] > 0), fb[0] > 0)
    return _design(jax.tree.map(lambda x, y: jnp.where(over, y, x), fa, fb))
