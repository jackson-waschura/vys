"""Put a design together by hand from a list of blocks. Used by tests and demonstrations only."""
import jax.numpy as jnp
import numpy as np
from kindling.core import config as K
from kindling.core.names import ORIENTS, PART
from kindling.core.state import Design


def build(blocks, mat=0, shape=K.DESIGN_SHAPE):
    """blocks: (x, y, z, part name, orient such as "+z", optional material slot)."""
    p, o, m = (np.zeros(shape, np.int32) for _ in range(3))
    for b in blocks:
        x, y, z, name, ori = b[:5]
        p[x, y, z], o[x, y, z], m[x, y, z] = PART[name], ORIENTS.index(ori), b[5] if len(b) > 5 else mat
    return Design(jnp.asarray(p), jnp.asarray(o), jnp.asarray(m))
