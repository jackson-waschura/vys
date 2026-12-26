"""What a machine really delivers in the weather it stands in: a smooth mix of its test-bench probes."""
import jax.numpy as jnp
import numpy as np

from ..core.names import PROBES


def _coords(speed, wind, temp):
    """Stretch conditions so neighbouring probes sit one unit apart. The power 1.5 keeps a trickle or a
    breeze close to the still-water probe, as flow power falls off much faster than speed."""
    s, v, t = jnp.maximum(speed, 0.), jnp.maximum(wind, 0.), jnp.asarray(temp)
    x = jnp.where(s < 1, s ** 1.5, 1 + jnp.minimum(s - 1, 1.5) / 1.5)
    y = jnp.where(v < 7, (jnp.maximum(v - 1, 0.) / 6) ** 1.5, 1 + jnp.minimum(v - 7, 7.) / 7)
    z = jnp.clip((15 - t) / 35, 0, 1)
    return jnp.stack([x, y, z], -1)


_P = np.array(PROBES, np.float32)


def weights(speed, wind, temp):
    """[..., N_PROBES] weights summing to 1. Far probes get exactly zero: still water turns no wheel."""
    c = _coords(*jnp.broadcast_arrays(jnp.float32(speed), jnp.float32(wind), jnp.float32(temp)))
    p = _coords(_P[:, 0], _P[:, 1], _P[:, 2])
    d2 = ((c[..., None, :] - p) ** 2).sum(-1)
    w = jnp.exp(-6 * (d2 - d2.min(-1, keepdims=True)))
    w = jnp.maximum(w / w.sum(-1, keepdims=True) - .005, 0)
    return w / w.sum(-1, keepdims=True)


def blend(profile, speed, wind, temp):
    """(effect [..., E], hottest charge C, fuel kg/week) of one copy under the given conditions.
    Conditions broadcast against the profile's leading dims."""
    w = weights(speed, wind, temp)
    return ((w[..., None] * profile.effect).sum(-2), (w * profile.temp).sum(-1), (w * profile.fuel).sum(-1))
