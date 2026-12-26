"""The systems joined into one world.

    create(cfg, seed, causes=None) -> World      deterministic; causes default to the ones the seed draws
    step(w, cfg, g) -> World                     one week, jit-able with cfg static
    run(w, cfg, n) -> (World, Events)            n weeks in one scan; events stacked per week
    founders(w) -> [S] bool                      the settlements the world began with

Randomness is a pure function of (planet key, week, system), so any week can be replayed from the world before it.
"""
import functools
import jax
import jax.numpy as jnp
from .. import economy, invent, lead, materials, nature, people, planet
from ..core import events
from ..core.grid import make_grid
from ..core.state import empty_world

INITS = (planet, materials, nature, people, economy, lead, invent)
STEPS = (nature, people, economy, lead, invent)      # order is part of the contract: a system's place picks its dice


def create(cfg, seed, causes=None):
    if causes is None:
        causes = planet.causes_from_seed(seed)
    g = make_grid(cfg.n_face)
    w = empty_world(cfg, planet.planet_key(seed)).replace(causes=causes)
    for m in INITS:
        f = getattr(m, "init", None)       # a package that is not written yet is simply absent from the world
        if f:
            w = f(w, cfg, g)
    return w


def step(w, cfg, g=None):
    g = make_grid(cfg.n_face) if g is None else g
    key = jax.random.fold_in(w.key, w.step)
    w = w.replace(ev=events.clear(w.ev))
    for i, m in enumerate(STEPS):
        f = getattr(m, "step", None)
        if f:
            w = f(w, cfg, g, jax.random.fold_in(key, i))
    return w.replace(step=w.step + 1)


@functools.partial(jax.jit, static_argnums=(1, 2))
def run(w, cfg, n):
    def one(w, _):
        w = step(w, cfg)
        return w, w.ev
    return jax.lax.scan(one, w, length=n)


def founders(w):
    return w.sites.alive & (w.sites.founded == 0)
