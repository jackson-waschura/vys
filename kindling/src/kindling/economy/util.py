import jax
import jax.numpy as jnp

from ..core import events


def emit_top(ev, kind, cell, a, b, mag, where, k):
    """Emit at most k rows, the largest first: one step has room for only 16 events from everybody."""
    cell, a, b, mag, where = [x.reshape(-1) for x in jnp.broadcast_arrays(cell, a, b, mag, where)]
    o = jax.lax.top_k(jnp.where(where, mag, -jnp.inf), min(k, mag.shape[0]))[1]       # ties: lowest index first
    return events.emit(ev, kind, cell[o], a[o], b[o], mag[o], where[o])


def sat(x, half):
    return x / (x + half)
