"""Planets grown from causes. Public: causes_from_seed, planet_key, init, step, drafts, describe, describe_world, reroute,
accumulate, summarize, geology, mineral_habits, HABIT_NAMES, HABIT_PLACES."""
import functools
import jax
import jax.numpy as jnp
from . import crust, ore
from . import ore as _ore
from ..core.config import Cfg
from .causes import LIMITS, causes_from_seed
from .noise import fbm, smooth
from .ore import HABIT_NAMES, HABIT_PLACES
from .rivers import accumulate, reroute, river_length

SALT = 0x91A7E7


def planet_key(seed):
    """The World.key that `drafts` assumes for a seed. Create worlds with it to get the planet the draft showed."""
    return jax.random.PRNGKey(seed)


def mineral_habits(w):
    """[12] index into HABIT_NAMES / HABIT_PLACES: where each of this world's minerals forms."""
    return _ore.assign(w.causes, w.key)[0]


def _size(cfg):
    """Only the grid matters here, so worlds that differ in people or designs share one compiled function."""
    return Cfg(n_face=cfg.n_face)


def geology(causes, cfg, g, key):
    """How every cell came to be (crust.Geology). `key` is World.key."""
    return _geology(causes, _size(cfg), g, key)


@functools.partial(jax.jit, static_argnums=1)
def _geology(causes, cfg, g, key):
    return crust.shape(causes, cfg, g, jax.random.fold_in(key, SALT))


def _soil(geo, causes, cfg, g, key):
    """0..1 fertility: river mud and young ash are rich, thin slopes, salt flats and long-leached rock are poor."""
    R = 9.8 / causes.gravity
    k = jax.random.fold_in(key, SALT + 1)
    patch = fbm(jnp.asarray(g.xyz), k, 5.0, 4, .55)
    steep = smooth(geo.slope / R, 25, 170)
    ash = jnp.maximum(geo.arc * geo.cont, geo.hot)
    s = 0.36 + 0.09 * patch + 0.42 * geo.gravel + 0.30 * smooth(ash, .2, .8) + 0.14 * smooth(geo.wet, .1, .5) \
        - 0.13 * geo.core - 0.18 * smooth(geo.wet, .65, 1) - 0.30 * geo.basin * (1 - smooth(geo.wet, .08, .3))
    return jnp.where(geo.height >= 0, jnp.clip(s * (1 - 0.8 * steep), 0.02, 1), 0.0)


def _stress(geo, causes, cfg, g, key):
    """Strain already stored in the crust: high along moving borders, uneven along their length."""
    k = jax.random.fold_in(key, SALT + 2)
    locked = jnp.clip(0.74 + 0.28 * fbm(jnp.asarray(g.xyz), k, 4.5, 3, .5), 0.08, 1)
    return jnp.clip((0.12 + 0.88 * causes.tectonics ** 0.7) * locked * geo.grind + 0.05 * causes.tectonics * geo.old_root, 0, 1)


@functools.partial(jax.jit, static_argnums=1)
def _land(causes, cfg, g, key, easy):
    geo = crust.shape(causes, cfg, g, jax.random.fold_in(key, SALT))
    return dict(height=geo.height, plate=geo.plate, stress=_stress(geo, causes, cfg, g, key),
                ore=_ore.deposit(geo, causes, cfg, g, jax.random.fold_in(key, SALT + 3), easy), down=geo.down,
                soil=_soil(geo, causes, cfg, g, key))


def init(w, cfg, g):
    habit, first = _ore.assign(w.causes, w.key)
    land = _land(w.causes, _size(cfg), g, w.key, habit[first])
    land["ore"] = land["ore"][:, habit]
    return w.replace(land=w.land.replace(**land))


def step(w, cfg, g, key):
    """The ground is changed afterwards only by `nature` and `god`."""
    return w


from .drafts import describe, describe_world, drafts, summarize  # noqa: E402
