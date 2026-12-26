"""Smooth random fields on the sphere, sampled at 3-D points so there is no seam and no pole.

The same key gives the same field at any grid size, which is why a rough draft and the full-size
planet show the same continents.
"""
import jax
import jax.numpy as jnp
import numpy as np

_CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.int32)
_GRADS = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                   [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]],
                  np.float32)
# A rotation between octaves hides the lattice directions.
_TURN = np.array([[0.00, 0.80, 0.60], [-0.80, 0.36, -0.48], [-0.60, -0.48, 0.64]], np.float32)


def _hash(ix, iy, iz, salt):
    h = (ix.astype(jnp.uint32) * jnp.uint32(0x8DA6B343)) ^ (iy.astype(jnp.uint32) * jnp.uint32(0xD8163841)) \
        ^ (iz.astype(jnp.uint32) * jnp.uint32(0xCB1AB31F)) ^ salt
    h = (h ^ (h >> 15)) * jnp.uint32(0x2C1B3C6D)
    h = (h ^ (h >> 12)) * jnp.uint32(0x297A2D39)
    return h ^ (h >> 15)


def salt(key, n=0):
    return jax.random.bits(jax.random.fold_in(key, n), (), jnp.uint32)


def perlin(p, s):
    """Gradient noise, about -1..1 with standard deviation near 0.27. p [..., 3], s uint32."""
    q = jnp.floor(p)
    f = p - q
    q = q.astype(jnp.int32)[..., None, :] + _CORNERS
    w = (f * f * f * (f * (f * 6 - 15) + 10))[..., None, :]
    dot = jnp.sum(jnp.asarray(_GRADS)[_hash(q[..., 0], q[..., 1], q[..., 2], s) & 15] * (f[..., None, :] - _CORNERS), -1)
    return jnp.sum(jnp.prod(jnp.where(_CORNERS == 1, w, 1 - w), -1) * dot, -1)


def _octaves(p, key, freq, octaves, finest, add, first):
    """Fold `add(state, noise, k)` over octaves; those with waves shorter than `finest` radians are left out."""
    keep = max(1, sum(k == 0 or finest * freq * 2 ** k <= 1.0 for k in range(octaves)))
    s0 = salt(key)
    shift = jax.random.uniform(jax.random.fold_in(key, 1), (3,)) * 64.0
    turns = jnp.asarray(np.stack([np.linalg.matrix_power(_TURN, k) for k in range(keep)]).astype(np.float32))

    def one(state, k):
        v = perlin((p @ turns[k]) * (freq * 2.0 ** k) + shift, s0 + k.astype(jnp.uint32) * jnp.uint32(7919))
        return add(state, v, k), None
    return jax.lax.scan(one, first, jnp.arange(keep))[0]


def fbm(p, key, freq=1.0, octaves=5, gain=0.5, finest=0.0):
    """Layered noise with standard deviation close to 1."""
    var = sum(gain ** (2 * k) for k in range(octaves))
    out = _octaves(p, key, freq, octaves, finest, lambda o, v, k: o + v * gain ** k, jnp.zeros(p.shape[:-1]))
    return out / (0.27 * var ** 0.5)


def fields(p, key, specs, finest=0.0):
    """Many fbm fields in one loop, which compiles once. specs: (key number, freq, octaves, gain) each -> list of [C]."""
    rows = []
    for i, (n, freq, octaves, gain) in enumerate(specs):
        var = sum(gain ** (2 * o) for o in range(octaves))
        for o in range(octaves):
            if o == 0 or finest * freq * 2 ** o <= 1.0:
                rows.append((i, freq * 2.0 ** o, gain ** o / (0.27 * var ** .5), o, i))
    at, freq, amp = (jnp.asarray(np.array([r[c] for r in rows])) for c in (0, 1, 2))
    turn = jnp.asarray(np.stack([np.linalg.matrix_power(_TURN, r[3]) for r in rows]).astype(np.float32))
    def dice(n):
        k = jax.random.fold_in(key, n)
        return salt(k), jax.random.uniform(jax.random.fold_in(k, 1), (3,)) * 64.0
    s0, shift = jax.vmap(dice)(jnp.asarray([s[0] for s in specs]))
    who = np.array([r[4] for r in rows])
    salts, shifts = s0[who] + jnp.asarray(np.array([r[3] * 7919 for r in rows], np.uint32)), shift[who]

    def one(out, r):
        i, f, a, t, s, sh = r
        return out.at[i].add(a * perlin((p @ t) * f + sh, s)), None
    out = jax.lax.scan(one, jnp.zeros((len(specs), p.shape[0])),
                       (at, freq.astype(jnp.float32), amp.astype(jnp.float32), turn, salts, shifts))[0]
    return [out[i] for i in range(len(specs))]


def ridged(p, key, freq=1.0, octaves=4, gain=0.5, finest=0.0):
    """0..1, high along sharp connected crests."""
    def add(s, v, k):
        r = jnp.clip(1.0 - jnp.abs(v) * 2.2, 0.0, 1.0) ** 2
        return s[0] + r * gain ** k * s[1], jnp.clip(r * 1.6, 0.25, 1.0)
    z = jnp.zeros(p.shape[:-1])
    return _octaves(p, key, freq, octaves, finest, add, (z, z + 1))[0] / sum(gain ** k for k in range(octaves))


def smooth(x, lo, hi):
    t = jnp.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)
