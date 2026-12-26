"""Draw the dozen numbers a planet grows from. They are correlated the way a real history would tie them."""
import jax
import jax.numpy as jnp
from ..core.state import Causes
from .noise import smooth

LIMITS = dict(tilt=(0, 60), ecc=(0, .5), year_scale=(.5, 30), sun=(.6, 1.6), uv=(0, 1), day_hours=(6, 200),
              gravity=(3, 20), air=(.3, 4), water=(.1, .85), tectonics=(0, 1), metal=(0, 1))


def causes_from_seed(seed, **override) -> Causes:
    """Causes for a seed (traceable, so it can be vmapped). Any field can be fixed by keyword; values are
    clamped to their documented range."""
    unknown = set(override) - set(LIMITS)
    if unknown:
        raise TypeError(f"unknown causes: {sorted(unknown)}; known: {sorted(LIMITS)}")
    seed = jnp.asarray(seed, jnp.int32)
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 0xCA05E)
    n = jax.random.normal(key, (12,))
    u = jax.random.uniform(jax.random.fold_in(key, 1), (12,))
    # Four hidden facts about the system tie the visible numbers together.
    mass, star, spin, age = n[0], n[1], n[2], n[3]

    gravity = 9.8 * jnp.exp(0.34 * mass)
    # A big young world keeps its heat, so its crust still moves; a small old one has gone quiet.
    tectonics = jax.nn.sigmoid(0.55 * mass - 0.75 * age + 0.75 * n[4])
    # Weight holds air down, and volcanoes supply it.
    air = 1.15 * jnp.exp(0.35 * mass + 0.45 * n[5] + 0.5 * (tectonics - 0.5))
    # One world in five has been braked by a moon or a close star and turns slowly.
    slowed = u[0] < 0.2
    day = 25.0 * jnp.exp(0.42 * spin) * jnp.where(slowed, 1.8 + 4.0 * u[1], 1.0)
    # Half the worlds have ordinary years; the rest stretch from two to thirty of ours.
    long_year = jnp.exp(jnp.log(2.0) + u[2] ** 0.9 * jnp.log(15.0))
    year = jnp.where(u[3] < 0.5, jnp.exp(0.25 * n[6]), long_year)
    tilt = 60.0 * jax.nn.sigmoid(-0.45 + 1.0 * n[7])
    ecc = 0.45 * u[5] ** 3
    # A season that lasts for years runs nearly to its end, so a slow orbit needs less lean to be as cruel. Worlds that
    # both lean hard and dawdle lose their air to the frozen side, and nobody is there to tell of it.
    slow = jnp.clip(jnp.log(year) / jnp.log(30.0), 0, 1)
    tilt = tilt + smooth(slow, .3, .6) * (13.0 + 17.0 * jax.nn.sigmoid(n[7]) - tilt)
    ecc = ecc * (1 - 0.7 * slow)
    air = jnp.maximum(air, 1.0 * slow)
    # Only worlds where someone could have stood up are drawn: pick how warm the world is (mean 11 to 29 C) and find
    # the sunlight that gives it. Thick air is a blanket, so worlds under it have a dimmer sun. The balance is the
    # one `nature` keeps: 2 W/m2 per degree, 14 W/m2 per e-fold of air.
    warmth = jnp.clip(18.0 + 5.0 * star, 11, 29)
    sun = 1.0 + (warmth - 14.0 - 7.0 * jnp.log(jnp.clip(air, 0.3, 4.0) / 1.2)) / 116.0
    # The magnetic shield needs a turning, molten core; thick air stops much of what gets past it.
    shield = 0.55 * tectonics + 0.45 * jnp.clip(25.0 / day, 0, 1)
    uv = (0.12 + 0.75 * u[6] ** 1.5 + 0.12 * star) * (1.35 - shield) * jnp.exp(-0.35 * (air - 1.2))
    water = 0.10 + 0.75 * jax.nn.sigmoid(0.45 + 0.85 * n[8] - 0.35 * star)   # hot worlds lose their seas
    metal = jax.nn.sigmoid(0.1 + 0.75 * n[9] + 0.45 * star + 0.25 * mass)

    c = dict(tilt=tilt, ecc=ecc, year_scale=year, sun=sun, uv=uv, day_hours=day, gravity=gravity, air=air,
             water=water, tectonics=tectonics, metal=metal)
    c.update(override)
    c = {k: jnp.clip(jnp.asarray(v, jnp.float32), *LIMITS[k]) for k, v in c.items()}
    return Causes(seed=seed, **c)
