"""Which parts people can make from what they have, stated as physical properties of stuff, never as a list of discoveries.

Eight parts are a matter of cutting, tying and propping, and are open to anyone. Each of the others wants something of
its material (a vessel must be tight and carry some pull, a gear must not chip) and becomes thinkable at a place as soon
as such a stuff is in store there, or when somebody has met a machine that has one.
"""
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.names import N_PARTS, P, PART

PRIMITIVE = np.zeros(N_PARTS, bool)
PRIMITIVE[[PART[n] for n in ("beam", "plate", "shaft", "wheel", "paddle", "handle", "hammer", "weight")]] = True
TRIFLE = .003             # t in store that counts as having some

# part: least strength MPa, toughness, hardness, tightness, density
_NEEDS = dict(
    beam=(8, 0, 0, 0, 0), plate=(3, 0, 0, 0, 0), shaft=(15, .10, 0, 0, 0), wheel=(10, 0, 0, 0, 0), gear=(30, .35, 0, 0, 0),
    pinion=(30, .35, 0, 0, 0), crank=(30, .35, 0, 0, 0), paddle=(5, 0, 0, 0, 0), handle=(10, .20, 0, 0, 0),
    hammer=(20, 0, 2, 0, 0), blade=(20, 0, 3, 0, 0), stone=(15, 0, 4, 0, 0), screw=(20, .35, 0, 0, 0), drum=(10, .30, 0, 0, 0),
    vessel=(15, 0, 0, .6, 0), pipe=(5, 0, 0, .4, 0), valve=(5, .40, 0, .3, 0), piston=(30, 0, 0, .6, 0), grate=(3, 0, 0, 0, 0),
    weight=(3, 0, 0, 0, 1400), spring=(14, .50, 0, 0, 0))
NEEDS = np.zeros((N_PARTS, 5), np.float32)
NEEDS[0] = 1e9
for _n, _v in _NEEDS.items():
    NEEDS[PART[_n]] = _v


def fit(props):
    """[N_PARTS, M] bool: this stuff meets what this part asks of it."""
    have = props[:, jnp.array([P["strength"], P["toughness"], P["hardness"], P["tight"], P["density"]])]
    ok = (have[None] >= jnp.asarray(NEEDS)[:, None]).all(-1)
    fireproof = (props[:, P["melt"]] >= 900) & (props[:, P["ignite"]] > 900)
    return ok.at[PART["grate"]].set(ok[PART["grate"]] & fireproof)


def in_stock(stock, mats):
    """[..., M] bool: stuffs on hand that hold a shape at all. Food is for eating."""
    pr = mats.props
    solid = mats.alive & (pr[:, P["strength"]] >= 1) & (pr[:, P["melt"]] > 60) & (pr[:, P["food"]] < .02)
    return solid & (stock > TRIFLE)


def parts_open(avail, fits, met):
    """[..., N_PARTS] bool: primitive, or some stuff in store will do, or met in a machine somebody here understands."""
    return (jnp.asarray(PRIMITIVE) | (avail[..., None, :] & fits).any(-1) | met).at[..., 0].set(False)


def parts_met(design):
    """[D, N_PARTS] which parts each design has."""
    p = design.part.reshape(-1, K.N_BLOCKS)
    return (p[:, :, None] == jnp.arange(N_PARTS)).any(1).at[:, 0].set(False)
