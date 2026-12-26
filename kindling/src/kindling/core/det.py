"""Scatter-adds whose result does not depend on the order the GPU adds things in.

Floats are rounded to int32 steps of `q` first. Use these for EVERY float scatter-add in the
simulation; replays must be bit-identical.
"""
import jax
import jax.numpy as jnp


def segsum(x, seg, n, q=1e-3):
    """Sum float x by segment. Segment ids outside 0..n-1 are ignored. |sum|/q must stay < 2^31."""
    x = jnp.asarray(x)
    ok = (seg >= 0) & (seg < n)
    idx = jnp.where(ok, seg, n)
    v = jnp.round(x / q).astype(jnp.int32)
    return (jax.ops.segment_sum(v, idx, num_segments=n + 1)[:n]).astype(jnp.float32) * q


def segcount(seg, n, where=None):
    ok = (seg >= 0) & (seg < n)
    if where is not None:
        ok = ok & where
    return jax.ops.segment_sum(ok.astype(jnp.int32), jnp.where(ok, seg, n), num_segments=n + 1)[:n]
