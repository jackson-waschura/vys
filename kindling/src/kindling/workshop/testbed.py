"""A stand-in planet and a way to write machines down, for tests, benchmarks and demonstrations. The simulation never
uses this file: its materials are rolled per planet and its machines are found by the people on it."""
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.names import N_PROPS, ORIENTS, PART
from ..core.state import Causes, Design, Mats

_ROWS = {  # density strength tough hard melt ignite energy conduct fibrous toxic food tight
    "wood": [600, 40, .55, 2.0, 420, 300, 16, .05, .35, 0, 0, .45], "fibre": [350, 14, .5, .7, 380, 260, 15, .03, .9, 0, 0, .1],
    "grain": [750, 1.2, .2, 1.3, 330, 320, 15, .04, .05, 0, .25, .1], "meat": [1000, .8, .6, .4, 300, 380, 8, .1, .15, .05, .16, .3],
    "granite": [2700, 70, .12, 6.6, 1500, 9999, 0, .07, 0, .01, 0, .4], "obsidian": [2450, 45, .04, 7.0, 1120, 9999, 0, .04, 0, .01, 0, .85],
    "raw clay": [1850, 1.6, .36, 1.2, 1560, 9999, 0, .05, 0, .02, 0, .32], "limestone": [2350, 18, .1, 3.0, 1250, 9999, 0, .05, 0, .03, 0, .2],
    "firestone": [3500, 85, .07, 8.6, 2350, 9999, 0, .09, 0, .02, 0, .35], "iron ore": [4900, 40, .1, 5.6, 1370, 9999, 0, .3, 0, .03, 0, .25],
    "copper": [8900, 180, .72, 2.9, 1080, 9999, 0, .9, 0, .03, 0, .92], "coal": [1350, 12, .1, 2.2, 2500, 420, 23, .13, 0, .16, 0, .22],
    "tin ore": [7000, 12, .06, 2.6, 980, 9999, 0, .36, 0, .55, 0, .2], "salt": [2150, 7, .07, 2.2, 790, 9999, 0, .08, 0, .05, 0, .15],
    "tar": [930, .2, .5, .2, 15, 220, 30, .04, 0, .28, 0, .6], "sulphur": [2000, 2.5, .05, 1.6, 120, 240, 9, .05, 0, .42, 0, .15],
    "charcoal": [620, 15, .09, 2.0, 3400, 390, 30, .3, .04, 0, 0, .12], "iron": [7800, 300, .7, 5.0, 1530, 9999, 0, .6, 0, .02, 0, .92],
    "fired clay": [1900, 40, .1, 6.0, 1700, 9999, 0, .06, 0, .01, 0, .75], "bronze": [8700, 330, .6, 4.5, 950, 9999, 0, .6, 0, .05, 0, .93]}
NAMES = list(_ROWS)
SLOT = {n: i for i, n in enumerate(NAMES)}


def mats(raw_only=False) -> Mats:
    """16 raw materials, and unless `raw_only` also charcoal, iron, fired clay and bronze."""
    p = np.zeros((K.N_MATS, N_PROPS), np.float32)
    p[:, 4], p[:, 5] = 100, 9999
    p[:len(NAMES)] = list(_ROWS.values())
    n = K.N_RAW if raw_only else len(NAMES)
    return Mats(jnp.arange(K.N_MATS) < n, jnp.asarray(p), jnp.full((K.N_MATS, 3), -1, jnp.int32), jnp.zeros(K.N_MATS, jnp.int32))


def causes(**kw) -> Causes:
    c = Causes(jnp.int32(0), *[jnp.float32(x) for x in (23, .02, 1, 1, .1, 24, 9.8, 1.2, .6, .4, .5)])
    return c.replace(**{k: jnp.float32(v) for k, v in kw.items()})


def build(*blocks) -> Design:
    """Each block is "x y z part orient material"; the material may be left out and is then wood."""
    a = np.zeros((3, *K.DESIGN_SHAPE), np.int32)
    for b in blocks:
        x, y, z, part, orient, *mat = b.split(None, 5)
        a[:, int(x), int(y), int(z)] = PART[part], ORIENTS.index(orient), SLOT[mat[0]] if mat else 0
    return Design(*(jnp.asarray(v) for v in a))
