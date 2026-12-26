"""Test bench: hand-made materials, a way to write designs down, pictures of them."""
import numpy as np
import jax.numpy as jnp
from kindling.core import config as K
from kindling.core.names import N_PROPS, ORIENTS, PART, PARTS
from kindling.core.state import Causes, Design, Mats

# density strength tough hard melt ignite energy conduct fibrous toxic food tight
ROWS = {
    0: ("wood", [600, 40, .55, 2.0, 420, 300, 16, .05, .35, 0, 0, .45]),
    1: ("fibre", [350, 14, .50, .7, 380, 260, 15, .03, .90, 0, 0, .10]),
    2: ("grain", [750, 1.2, .20, 1.3, 330, 320, 15, .04, .05, 0, .25, .10]),
    3: ("meat", [1000, .8, .60, .4, 300, 380, 8, .10, .15, .05, .16, .30]),
    4: ("stone", [2700, 70, .12, 6.6, 1500, 9999, 0, .07, 0, .01, 0, .40]),
    5: ("clay", [1850, 1.6, .36, 1.2, 1560, 9999, 0, .05, 0, .02, 0, .32]),
    6: ("coal", [1350, 12, .10, 2.2, 2500, 420, 23, .13, 0, .16, 0, .22]),
    7: ("ore", [4300, 24, .09, 3.8, 1020, 9999, 0, .25, 0, .12, 0, .20]),
    8: ("soft metal", [8900, 120, .72, 2.9, 1080, 9999, 0, .88, 0, .03, 0, .92]),
    9: ("hard metal", [7800, 400, .75, 6.5, 1500, 9999, 0, .5, 0, .01, 0, .95]),
    10: ("glassy stone", [2450, 45, .04, 7.0, 1120, 9999, 0, .04, 0, .01, 0, .85])}
MAT = {n: i for i, (n, _) in ROWS.items()}


def bench_mats():
    props = np.zeros((K.N_MATS, N_PROPS), np.float32)
    alive = np.zeros(K.N_MATS, bool)
    for i, (_, r) in ROWS.items():
        props[i], alive[i] = r, True
    return Mats(jnp.asarray(alive), jnp.asarray(props), jnp.full((K.N_MATS, 3), -1, jnp.int32), jnp.zeros(K.N_MATS, jnp.int32))


def earth(**kw):
    c = dict(seed=0, tilt=23., ecc=.02, year_scale=1., sun=1., uv=.1, day_hours=24., gravity=9.8, air=1.2, water=.6,
             tectonics=.4, metal=.5)
    c.update(kw)
    return Causes(**{k: jnp.int32(v) if k == "seed" else jnp.float32(v) for k, v in c.items()})


def build(blocks, default="wood"):
    """blocks: {(x, y, z): "part orient material"}; orient and material may be left out."""
    a = np.zeros((3, *K.DESIGN_SHAPE), np.int32)
    for at, text in blocks.items():
        w = text.split(None, 2)
        o = w[1] if len(w) > 1 else "+z"
        a[(slice(None), *at)] = PART[w[0]], ORIENTS.index(o), MAT[w[2] if len(w) > 2 else default]
    return Design(*(jnp.asarray(v) for v in a))


_LETTER = dict(empty=".", beam="=", plate="#", shaft="-", wheel="O", gear="G", pinion="p", crank="C", paddle="P", handle="H",
               hammer="T", blade="B", stone="S", screw="W", drum="D", vessel="V", pipe="I", valve="v", piston="U",
               grate="F", weight="M", spring="Z")


def ascii_art(d, prof=None):
    """One panel per slice across the river (z), up is up, river runs left to right. Each block: part, orient, material."""
    pt, o, m = (np.asarray(v) for v in (d.part, d.orient, d.mat))
    zs = [z for z in range(4) if pt[:, :, z].any()]
    ys = [y for y in range(4, -1, -1) if pt[:, y].any()]
    out = ["  " + "   ".join(f"z={z}".ljust(23) for z in zs)]
    for y in ys:
        out.append(f"{y} " + "   ".join(" ".join(" . " if not pt[x, y, z] else _LETTER[PARTS[pt[x, y, z]]]
                   + "xXyYzZ"[o[x, y, z]] + "0123456789abcdef"[min(m[x, y, z], 15)] for x in range(6)) for z in zs))
    used = sorted({int(v) for v in pt[pt > 0]})
    out.append("  " + ", ".join(f"{_LETTER[PARTS[u]]} {PARTS[u]}" for u in used) + "; then axis (capital = negative), material slot")
    return "\n".join(out)
