"""Small order-independent segment helpers."""
import jax
import jax.numpy as jnp
import numpy as np

from ..core.config import EVENTS_PER_STEP
from ..core.det import segsum
from ..core.events import emit
from ..core.grid import FACES


def seg_best(score, seg, n, where):
    """Row with the highest score in each segment, -1 if none. Ties go to the lowest row."""
    Q = score.shape[0]
    ok = where & (seg >= 0) & (seg < n)
    idx = jnp.where(ok, seg, n)
    top = jax.ops.segment_max(jnp.where(ok, score, -jnp.inf), idx, num_segments=n + 1)
    row = jax.ops.segment_min(jnp.where(ok & (score == top[idx]), jnp.arange(Q), Q), idx, num_segments=n + 1)[:n]
    return jnp.where(row < Q, row, -1).astype(jnp.int32)


def four_draws(key, Q):
    """[4, Q] Gumbel noise from one draw, reused at shifted rows: four quick, nearly independent opinions."""
    z = jax.random.gumbel(key, (Q,))
    return jnp.stack([jnp.roll(z, k * (Q // 4)) for k in range(4)])


def tell(ev, kind, cell, a, b, mag, where):
    """core.events.emit after picking the few biggest rows, so thousands of sites are never sorted."""
    _, i = jax.lax.top_k(jnp.where(where, mag, -1.), min(EVENTS_PER_STEP, where.shape[0]))
    return emit(ev, kind, cell[i], a[i], b, mag[i], where[i])


def seg_mean(x, seg, n, count):
    return segsum(x, seg, n) / jnp.maximum(count, 1)


def hash01(x, salt=0):
    """A fixed pseudo-random number in [0,1) for each integer id."""
    h = (x.astype(jnp.uint32) + jnp.uint32(salt)) * jnp.uint32(2654435761)
    h = (h ^ (h >> 15)) * jnp.uint32(2246822519)
    h = (h ^ (h >> 13)) * jnp.uint32(3266489917)
    return ((h ^ (h >> 16)) >> 8).astype(jnp.float32) / 2.0**24


def hue_mean(folk, seg, n, where):
    a = folk * 2 * jnp.pi
    s = jnp.where(where, seg, -1)
    return jnp.mod(jnp.arctan2(segsum(jnp.sin(a), s, n), segsum(jnp.cos(a), s, n)) / (2 * jnp.pi), 1.0)


def hue_dist(a, b):
    """0 same people, 1 opposite sides of the ring."""
    d = jnp.abs(a - b)
    return 2 * jnp.minimum(d, 1 - d)


def locate(xyz, n):
    """core.grid.locate for use inside jit."""
    F = jnp.asarray(FACES, jnp.float32)
    f = jnp.argmax(xyz @ F[:, 0].T, -1)
    c, u, v = (jnp.sum(xyz * F[f][..., k, :], -1) for k in range(3))
    i, j = (jnp.clip(((jnp.arctan(t / c) * 4 / np.pi + 1) * n / 2).astype(jnp.int32), 0, n - 1) for t in (u, v))
    return (f * n * n + j * n + i).astype(jnp.int32)
