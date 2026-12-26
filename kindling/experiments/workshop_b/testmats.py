"""A stand-in planet's materials, for tests when `kindling.materials` is not wanted. Slots 0..3 as in core.config."""
import jax.numpy as jnp
import numpy as np
from kindling.core import config as K
from kindling.core.state import Causes, Mats

NAMES = ["wood", "fibre", "grain", "meat", "granite", "obsidian", "raw clay", "limestone", "firestone", "iron ore",
         "copper", "coal", "poison ore", "salt", "tar", "sulphur", "charcoal", "iron", "fired clay", "bronze"]
_P = [  # density strength tough hard melt ignite energy conduct fibrous toxic food tight
    [600, 40, .55, 2.0, 420, 300, 16, .05, .35, 0, 0, .45], [350, 14, .5, .7, 380, 260, 15, .03, .9, 0, 0, .1],
    [750, 1.2, .2, 1.3, 330, 320, 15, .04, .05, 0, .25, .1], [1000, .8, .6, .4, 300, 380, 8, .1, .15, .05, .16, .3],
    [2700, 70, .12, 6.6, 1500, 9999, 0, .07, 0, .01, 0, .4], [2450, 45, .04, 7.0, 1120, 9999, 0, .04, 0, .01, 0, .85],
    [1850, 1.6, .36, 1.2, 1560, 9999, 0, .05, 0, .02, 0, .32], [2350, 18, .1, 3.0, 1250, 9999, 0, .05, 0, .03, 0, .2],
    [3500, 85, .07, 8.6, 2350, 9999, 0, .09, 0, .02, 0, .35], [4900, 40, .1, 5.6, 1370, 9999, 0, .3, 0, .03, 0, .25],
    [8900, 180, .72, 2.9, 1080, 9999, 0, .9, 0, .03, 0, .92], [1350, 12, .1, 2.2, 2500, 420, 23, .13, 0, .16, 0, .22],
    [7000, 12, .06, 2.6, 980, 9999, 0, .36, 0, .55, 0, .2], [2150, 7, .07, 2.2, 790, 9999, 0, .08, 0, .05, 0, .15],
    [930, .2, .5, .2, 15, 220, 30, .04, 0, .28, 0, .6], [2000, 2.5, .05, 1.6, 120, 240, 9, .05, 0, .42, 0, .15],
    [620, 15, .09, 2.0, 3400, 390, 30, .3, .04, 0, 0, .12], [7800, 300, .7, 5.0, 1530, 9999, 0, .6, 0, .02, 0, .92],
    [1900, 40, .1, 6.0, 1700, 9999, 0, .06, 0, .01, 0, .75], [8700, 330, .6, 4.5, 950, 9999, 0, .6, 0, .05, 0, .93]]
SLOT = {n: i for i, n in enumerate(NAMES)}


def mats(early=False):
    """`early`: only raw materials; otherwise also charcoal, iron, fired clay and bronze."""
    p = np.zeros((K.N_MATS, 12), np.float32)
    p[:, 5] = 9999
    p[:, 4] = 100
    p[:len(_P)] = _P
    n = K.N_RAW if early else len(_P)
    return Mats(jnp.arange(K.N_MATS) < n, jnp.asarray(p), jnp.full((K.N_MATS, 3), -1, jnp.int32), jnp.zeros(K.N_MATS, jnp.int32))


def causes(**kw):
    c = Causes(jnp.int32(0), *[jnp.float32(x) for x in (23, .02, 1, 1, .1, 24, 9.8, 1.2, .6, .4, .5)])
    return c.replace(**{k: jnp.float32(v) for k, v in kw.items()})
