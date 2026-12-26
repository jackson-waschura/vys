"""Know-how bitsets: people.know[Q, KNOW_WORDS] uint32, bit d = understands design d."""
import jax.numpy as jnp


def has(know, d):
    d = jnp.asarray(d)
    w = jnp.take_along_axis(know, (jnp.clip(d, 0) // 32)[..., None], -1)[..., 0]
    return (d >= 0) & (((w >> (jnp.clip(d, 0) % 32).astype(jnp.uint32)) & 1) == 1)


def bit(d, words):
    """Bitset with only d set (all zero when d < 0)."""
    d = jnp.asarray(d)
    w = jnp.arange(words)
    return jnp.where((d[..., None] >= 0) & (w == d[..., None] // 32),
                     jnp.uint32(1) << (jnp.clip(d, 0)[..., None] % 32).astype(jnp.uint32), jnp.uint32(0))


def unpack(know, n):
    d = jnp.arange(n)
    return ((know[..., d // 32] >> (d % 32).astype(jnp.uint32)) & 1).astype(bool)
