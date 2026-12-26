"""Emit events from inside jit. `a`/`b` meaning by kind is documented in docs/CONTRACTS.md."""
import jax.numpy as jnp
from .config import EVENTS_PER_STEP as N


def emit(ev, kind, cell, a, b, mag, where):
    """Append rows (1-D arrays, any length) for which `where` holds, largest `mag` first.
    Rows past the per-step limit are dropped."""
    where = jnp.atleast_1d(where)
    g = lambda x, t: jnp.broadcast_to(jnp.asarray(x, t), where.shape)
    kind, cell, a, b, mag = g(kind, jnp.int32), g(cell, jnp.int32), g(a, jnp.int32), g(b, jnp.int32), g(mag, jnp.float32)
    order = jnp.argsort(jnp.where(where, -mag, jnp.inf), stable=True)[:N]
    ok = where[order]
    slot = jnp.where(ok, ev.n + jnp.arange(order.shape[0]), N)
    put = lambda old, new: old.at[slot].set(new[order], mode="drop")
    return ev.replace(kind=put(ev.kind, kind), cell=put(ev.cell, cell), a=put(ev.a, a), b=put(ev.b, b),
                      mag=put(ev.mag, mag), n=jnp.minimum(N, ev.n + ok.sum()).astype(jnp.int32))


def clear(ev):
    return ev.replace(kind=ev.kind * 0, n=jnp.int32(0))
