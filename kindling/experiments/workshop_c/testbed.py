"""Synthetic materials and hand-drawn machines for tests. Drawings are text, one line per block."""
import jax.numpy as jnp
import numpy as np

from kindling.core.config import N_MATS, TIERS
from kindling.core.names import N_PROPS, ORIENTS, PART
from kindling.core.state import Causes, Design, Mats, empty_design

_M = {   # density strength tough hard melt ignite energy conduct fibrous toxic food tight
    0: ("wood", [600, 40, .55, 2.0, 420, 300, 16, .05, .35, 0, 0, .45]),
    1: ("fibre", [350, 14, .50, .7, 380, 260, 15, .03, .90, 0, 0, .10]),
    2: ("grain", [750, 1.2, .20, 1.3, 330, 320, 15, .04, .05, 0, .25, .10]),
    3: ("meat", [1000, .8, .60, .4, 300, 380, 8, .10, .15, .05, .16, .30]),
    4: ("granite", [2700, 70, .12, 6.6, 1500, 9999, 0, .07, 0, .01, 0, .40]),
    5: ("glass", [2450, 45, .04, 7.0, 1120, 9999, 0, .04, 0, .01, 0, .85]),
    6: ("clay", [1850, 6., .15, 3., 1560, 9999, 0, .05, 0, .02, 0, .6]),
    7: ("softstone", [2350, 18, .10, 3.0, 1250, 9999, 0, .05, 0, .03, 0, .20]),
    8: ("firestone", [3500, 85, .07, 8.6, 2350, 9999, 0, .09, 0, .02, 0, .35]),
    9: ("copper", [8900, 120, .72, 2.9, 1080, 9999, 0, .88, 0, .03, 0, .92]),
    10: ("coal", [1350, 12, .10, 2.2, 2500, 420, 23, .13, 0, .16, 0, .22]),
    16: ("iron", [7800, 350, .7, 5.0, 1530, 9999, 0, .75, 0, 0, 0, .95]),
    17: ("bronze", [8700, 260, .65, 4.2, 960, 9999, 0, .70, 0, .02, 0, .95]),
}
MAT = {n: i for i, (n, _) in _M.items()}
NAMES = {i: n for i, (n, _) in _M.items()}


def mats(*only) -> Mats:
    p, a = np.zeros((N_MATS, N_PROPS), np.float32), np.zeros(N_MATS, bool)
    for i, (n, v) in _M.items():
        if not only or n in only:
            p[i], a[i] = v, True
    p[0], a[0] = _M[0][1], True
    return Mats(jnp.asarray(a), jnp.asarray(p), jnp.full((N_MATS, 3), -1, jnp.int32), jnp.zeros(N_MATS, jnp.int32))


def causes(**kw) -> Causes:
    c = lambda x: jnp.float32(x)
    base = dict(seed=jnp.int32(0), tilt=c(23), ecc=c(.02), year_scale=c(1), sun=c(1), uv=c(.1), day_hours=c(24),
                gravity=c(9.8), air=c(1.2), water=c(.6), tectonics=c(.4), metal=c(.5))
    base.update({k: c(v) for k, v in kw.items()})
    return Causes(**base)


def build(*blocks) -> Design:
    """Blocks as (x, y, z, part, orient, material name)."""
    p, o, m = (np.zeros((6, 5, 4), np.int32) for _ in range(3))
    for x, y, z, part, ori, mat in blocks:
        assert p[x, y, z] == 0, (x, y, z)
        p[x, y, z], o[x, y, z], m[x, y, z] = PART[part], ORIENTS.index(ori), MAT[mat]
    return Design(*map(jnp.asarray, (p, o, m)))


MACHINES = {
    "hand on a hammer": [(2, 1, 1, "handle", "-y", "wood"), (2, 0, 1, "hammer", "-y", "wood")],
    "hand on a stone hammer": [(2, 1, 1, "handle", "-y", "wood"), (2, 0, 1, "hammer", "-y", "granite")],
    "hand quern": [(2, 0, 1, "stone", "+y", "softstone"), (2, 1, 1, "handle", "-y", "wood")],
    "hand saw": [(2, 0, 1, "blade", "+x", "iron"), (3, 0, 1, "handle", "-x", "wood")],
    "winch": [(2, 0, 1, "drum", "+z", "wood"), (2, 0, 2, "handle", "-z", "wood"), (2, 0, 0, "beam", "+y", "wood")],
    "geared winch": [(2, 0, 1, "drum", "+z", "wood"), (2, 0, 2, "gear", "+z", "wood"), (2, 1, 2, "pinion", "+z", "wood"),
                     (2, 1, 1, "handle", "+z", "wood"), (2, 0, 0, "beam", "+y", "wood"), (2, 1, 3, "beam", "+y", "wood")],
    "water saw": [(2, 0, 1, "paddle", "+z", "wood"), (2, 0, 2, "blade", "+z", "iron"), (2, 0, 0, "beam", "+y", "wood")],
    "geared water saw": [(2, 0, 1, "paddle", "+z", "wood"), (2, 0, 2, "gear", "+z", "wood"), (2, 1, 2, "pinion", "+z", "wood"),
                         (2, 1, 1, "blade", "+z", "iron"), (2, 0, 0, "beam", "+y", "wood"), (2, 1, 3, "beam", "+y", "wood"),
                         (2, 0, 3, "beam", "+y", "wood")],
    "big water wheel mill": [(2, 0, 1, "paddle", "+z", "wood"), (2, 1, 1, "wheel", "+z", "wood"), (1, 1, 1, "paddle", "+z", "wood"),
                             (3, 1, 1, "paddle", "+z", "wood"), (2, 2, 1, "paddle", "+z", "wood"), (2, 1, 2, "gear", "+z", "wood"),
                             (2, 1, 0, "beam", "+y", "wood"), (2, 0, 0, "beam", "+y", "wood"),
                             (2, 1, 3, "gear", "+y", "wood"), (2, 0, 3, "stone", "+y", "granite")],
    "windmill": [(1, 3, 1, "wheel", "+x", "wood"), (1, 4, 1, "paddle", "+x", "wood"), (1, 2, 1, "paddle", "+x", "wood"),
                 (1, 3, 0, "paddle", "+x", "wood"), (1, 3, 2, "paddle", "+x", "wood"), (2, 3, 1, "pinion", "+x", "wood"),
                 (3, 3, 1, "gear", "+y", "wood"), (3, 2, 1, "shaft", "+y", "wood"), (3, 1, 1, "shaft", "+y", "wood"),
                 (3, 0, 1, "stone", "+y", "granite"), (4, 2, 1, "beam", "+y", "wood"), (4, 1, 1, "beam", "+y", "wood"),
                 (4, 0, 1, "beam", "+y", "wood")],
    "campfire": [(2, 0, 1, "grate", "+y", "clay")],
    "walled fire": [(2, 0, 1, "grate", "+y", "clay"), (2, 1, 1, "vessel", "+y", "clay"), (1, 0, 1, "plate", "+y", "clay"),
                    (3, 0, 1, "plate", "+y", "clay"), (2, 0, 0, "plate", "+y", "clay"), (2, 0, 2, "plate", "+y", "clay")],
    "bellows furnace": [(2, 0, 1, "grate", "+y", "clay"), (2, 1, 1, "vessel", "+y", "firestone"), (1, 0, 1, "plate", "+y", "clay"),
                        (2, 0, 0, "plate", "+y", "clay"), (2, 0, 2, "plate", "+y", "clay"),
                        (3, 0, 1, "piston", "-x", "clay"), (4, 0, 1, "handle", "-x", "wood")],
    "chimney fire": [(2, 0, 1, "grate", "+y", "clay"), (1, 0, 1, "vessel", "+y", "clay"), (2, 1, 1, "pipe", "+y", "clay"),
                     (2, 2, 1, "pipe", "+y", "clay"), (2, 3, 1, "pipe", "+y", "clay"), (2, 4, 1, "pipe", "+y", "clay")],
    "screw pump": [(2, 0, 1, "screw", "+y", "wood"), (2, 1, 1, "screw", "+y", "wood"), (2, 2, 1, "handle", "-y", "wood"),
                   (3, 0, 1, "beam", "+y", "wood"), (3, 1, 1, "beam", "+y", "wood")],
    "hand pump": [(2, 0, 1, "valve", "+y", "wood"), (2, 1, 1, "piston", "-y", "bronze"), (2, 2, 1, "handle", "-y", "wood"),
                  (3, 1, 1, "valve", "+x", "bronze"), (4, 1, 1, "pipe", "+x", "bronze")],
    "steam hammer": [(2, 0, 1, "grate", "+y", "clay"), (2, 1, 1, "vessel", "+y", "iron"), (3, 1, 1, "valve", "+x", "iron"),
                     (4, 1, 1, "piston", "+y", "iron"), (4, 0, 1, "hammer", "-y", "granite"), (5, 1, 1, "valve", "+x", "iron")],
    "steam engine": [(1, 0, 1, "grate", "+y", "clay"), (1, 1, 1, "vessel", "+y", "iron"), (2, 1, 1, "valve", "+x", "iron"),
                     (3, 1, 1, "piston", "-y", "iron"), (4, 1, 1, "valve", "+x", "iron"), (3, 2, 1, "crank", "-y", "iron"),
                     (3, 2, 2, "wheel", "+z", "granite"), (3, 2, 0, "drum", "+z", "wood"), (3, 1, 2, "beam", "+y", "wood"),
                     (3, 1, 0, "beam", "+y", "wood"), (3, 0, 1, "beam", "+y", "wood")],
    "one valve engine": [(1, 0, 1, "grate", "+y", "clay"), (1, 1, 1, "vessel", "+y", "iron"), (2, 1, 1, "valve", "+x", "iron"),
                         (3, 1, 1, "piston", "-y", "wood"), (3, 2, 1, "crank", "-y", "iron"), (3, 2, 2, "wheel", "+z", "granite"),
                         (3, 1, 2, "beam", "+y", "wood")],
    "no valve engine": [(1, 0, 1, "grate", "+y", "clay"), (1, 1, 1, "vessel", "+y", "iron"), (2, 1, 1, "pipe", "+x", "iron"),
                        (3, 1, 1, "piston", "-y", "iron"), (4, 1, 1, "valve", "+x", "iron"), (3, 2, 1, "crank", "-y", "iron"),
                        (3, 2, 2, "wheel", "+z", "granite"), (3, 1, 2, "beam", "+y", "wood")],
    "steam jet wheel": [(1, 0, 1, "grate", "+y", "clay"), (1, 1, 1, "vessel", "+y", "iron"), (2, 1, 1, "pipe", "+x", "iron"),
                        (3, 1, 1, "paddle", "+z", "wood"), (3, 2, 1, "wheel", "+z", "wood"), (3, 2, 2, "beam", "+y", "wood"),
                        (3, 1, 2, "beam", "+y", "wood"), (3, 0, 2, "beam", "+y", "wood")],
    "kettle wheel": [(1, 0, 1, "grate", "+y", "clay"), (1, 1, 1, "vessel", "+y", "iron"), (2, 1, 1, "pipe", "+x", "iron"),
                     (3, 1, 1, "paddle", "+z", "fibre")],
    "steam screw": [(1, 0, 1, "grate", "+y", "clay"), (1, 1, 1, "vessel", "+y", "iron"), (2, 1, 1, "screw", "+x", "iron"),
                    (3, 1, 1, "shaft", "+x", "wood"), (4, 1, 1, "stone", "+x", "wood"), (2, 0, 1, "beam", "+y", "wood"),
                    (3, 0, 1, "beam", "+y", "wood"), (4, 0, 1, "beam", "+y", "wood")],
    "hand screw": [(2, 0, 1, "screw", "+y", "wood"), (2, 1, 1, "handle", "-y", "wood")],
    "wind quern": [(2, 2, 1, "paddle", "+y", "fibre"), (2, 1, 1, "shaft", "+y", "wood"), (2, 0, 1, "stone", "+y", "wood")],
    "panemone": [(2, 2, 1, "wheel", "+y", "wood"), (2, 2, 2, "paddle", "+y", "wood"), (2, 2, 0, "paddle", "+y", "wood"),
                 (1, 2, 0, "plate", "+y", "wood"), (1, 1, 0, "beam", "+y", "wood"), (1, 0, 0, "beam", "+y", "wood"),
                 (2, 1, 1, "shaft", "+y", "wood"), (2, 0, 1, "stone", "+y", "wood")],
    "fanned fire": [(2, 0, 1, "grate", "+y", "clay"), (3, 0, 1, "paddle", "+x", "wood"), (4, 0, 1, "pinion", "+x", "wood"),
                    (4, 1, 1, "gear", "+x", "wood"), (5, 1, 1, "handle", "-x", "wood"), (4, 2, 1, "beam", "+y", "wood")],
    "locked gears": [(2, 0, 1, "paddle", "+z", "wood"), (2, 0, 2, "gear", "+z", "wood"), (3, 0, 2, "gear", "+z", "wood"),
                     (2, 1, 2, "gear", "+z", "wood"), (3, 1, 2, "pinion", "+z", "wood")],
}


def machine(name):
    return build(*MACHINES[name])
