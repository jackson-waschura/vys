"""What a material is good for, read off its measured properties. No material is ever named here
except the living ones, so whatever the materials package rolls or people smelt finds its own use."""
import jax.numpy as jnp

from ..core import config as K
from ..core.names import P, PROCESSES

PR = {n: i for i, n in enumerate(PROCESSES)}


def tool_quality(props):
    """[..., M] 0..1. A tool must be hard AND not shatter; strength helps a little."""
    h, t, s = props[..., P["hardness"]], props[..., P["toughness"]], props[..., P["strength"]]
    return jnp.clip(jnp.clip(h / 8, 0, 1.2) ** .6 * (.25 + .75 * jnp.clip(t, 0, 1)) * jnp.clip(s / 200, 0, 1) ** .3, 0, 1)


def person_weeks(props):
    """[..., M] person-weeks of food in a tonne, less what its poison costs."""
    return 1000 * jnp.maximum(props[..., P["food"]], 0) * (1 - .8 * jnp.clip(props[..., P["toxic"]], 0, 1))


def fuel_gj(props):
    """[..., M] GJ from burning a tonne; 0 if it will not catch in an ordinary fire. Food is not fuel."""
    e, ig = props[..., P["energy"]], props[..., P["ignite"]]
    return jnp.where((ig < 900) & (props[..., P["food"]] < .02), jnp.maximum(e, 0), 0.)


def building(props):
    """[..., M] 0..1 use as wall or beam."""
    s = jnp.clip(props[..., P["strength"]] / 30, 0, 1)
    solid = (props[..., P["food"]] < .02) & (props[..., P["fibrous"]] < .7) & (props[..., P["melt"]] > 100)
    return jnp.where(solid & (props[..., P["strength"]] > 2), s, 0.)


def softens(props):
    """[..., M] temperature at which a charge gives way: it melts, or chars if it burns first."""
    m, ig = props[..., P["melt"]], props[..., P["ignite"]]
    return jnp.where(ig < 9000, jnp.minimum(jnp.where(m > 0, m, ig), ig), m)


def spoil(props, src):
    """[M] share lost per week at 10 C. Wet flesh rots; dry seed and fermented or heated food keep."""
    i = jnp.arange(K.N_MATS)
    food = props[:, P["food"]] > .02
    kept = (src[:, 2] == PR["ferment"]) | (src[:, 2] == PR["heat"]) | (src[:, 2] == PR["burn"])
    made_from_meat = (src[:, 0] == K.MEAT) | (src[:, 1] == K.MEAT)
    f = jnp.where(i == K.GRAIN, .008, jnp.where(i == K.MEAT, .09, jnp.where(kept, .006, jnp.where(made_from_meat, .07, .01))))
    burns = props[:, P["ignite"]] < 900
    return jnp.where(food, f, jnp.where(i < K.N_LIVING, .0015, jnp.where(burns, .0005, 0.)))


def by_fire(process):
    return (process == PR["heat"]) | (process == PR["burn"])
