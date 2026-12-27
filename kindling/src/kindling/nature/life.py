"""Living land: forest, wild game, crops, soil, pollution and sickness."""
import math
import types
import jax
import jax.numpy as jnp
from ..core.det import segsum
from ..core.grid import make_grid
from ..core.names import E, J
from .air import around, finer
from .hazard import _sizes, scramble
from .water import smooth01

WOOD_PER_KM2 = 15000.0           # t standing in a closed forest
YEAR = 52.0
ROAM = 16.0                      # km2: spread of daily walks along each axis is sqrt(2 * ROAM), about 6 km
FIRES = .85 * .05 / YEAR         # share of dry forest lost to fire per week; measured by running `hazard.fires`
SOIL_AGE = 800 * YEAR            # how long good ground takes to build
FOREST_GROW = 1 / (9 * YEAR)     # so a clearing closes again in a few decades


def growing(T, moist, light=1.0):
    """0..1 how well plants grow this week."""
    return smooth01(T, 2, 17) * (1 - smooth01(T, 34, 48)) * smooth01(moist, .06, .45) * light


def _walking(w, cfg):
    """The ground people walk, on cells of about 4 km where the map is finer than that, so the cost and the reach are the same
    at every size: (cells an edge, km2 of each, [S] where each site is or -1, spread: one figure per cell -> spread over walks of ~10 km)."""
    n = cfg.n_face
    m = min((d for d in range(1, n + 1) if n % d == 0), key=lambda d: (d < min(n, 96), d))
    k = n // m
    g, km = _sizes(m)
    c = jnp.clip(w.sites.cell, 0)
    c = (c // (n * n)) * m * m + (c // n % n) // k * m + (c % n) // k
    rounds = math.ceil(ROAM / km ** 2 / .2)
    a = ROAM / km ** 2 / rounds
    spread = lambda x: jax.lax.fori_loop(0, rounds, lambda _, x: x + a * (around(x, m).sum(1) - 4 * x), x)
    return m, g.area, jnp.where(w.sites.alive, c, -1), spread


def workers_near(w, cfg, per_site):
    """Spread a per-site amount over the ground its people can walk to (~10 km); result is per km2."""
    m, area, c, spread = _walking(w, cfg)
    x = segsum(jnp.where(w.sites.alive, jnp.minimum(per_site, 1e6), 0.0), c, 6 * m * m, q=1e-2)
    return finer(spread(x) / area, cfg.n_face)


def felled(w, cfg, tonnes):
    """[C] t of wood per km2 of forest taken this week from ground within a walk of each site, `tonnes` [S] in all: more where
    more stands, none from bare ground, so that the trees lost are the wood people got."""
    m, area, c, spread = _walking(w, cfg)
    f = w.life.forest
    k = cfg.n_face // m
    if k > 1:
        f = f.reshape(6, m, k, m, k).mean((2, 4)).reshape(-1)
    t = segsum(jnp.where(w.sites.alive, jnp.minimum(tonnes, 1e6), 0.0), c, 6 * m * m, q=1e-3)
    reach = spread(f)                                                   # walking there is as far as walking back
    rate = spread(jnp.where(reach > 1e-6, t / jnp.maximum(reach, 1e-6), 0.0))
    return finer(rate / area, cfg.n_face)


def forest_rates(suit, T, moist):
    """(growth, loss) per week. Drought and killing cold or heat thin a forest faster than age does."""
    loss = .10 * (.25 + .75 * smooth01(T, -8, 8)) + .25 * smooth01(-moist, -.10, -.02) + 1.2 * smooth01(-T, 45, 65) + .8 * smooth01(T, 38, 50)
    return FOREST_GROW * suit, FOREST_GROW * loss


def forest(f, suit, T, moist, farm, felled_t_km2, n, pace=1.0):
    """`felled_t_km2`: t felled this week for every km2 of closed forest that stood here."""
    grow, loss = forest_rates(suit, T, moist)
    seeds = around(f, n).max(1) * .02
    grown = pace * (grow * (f + seeds) * (1 - f) - loss * f)
    return jnp.clip(jnp.minimum(f - jnp.minimum(f * felled_t_km2 / WOOD_PER_KM2, f) + grown, 1 - farm), 0, 1)


def game(x, f, suit, T, snow, moist, farm, dirt, hunters, height, ice, n):
    """Wild food. It breeds back from what is left, so taking a little is free and taking too much ends it."""
    land = height > 0
    open_ = 4 * f * (1 - f)                                        # forest edge feeds more animals than deep forest
    room = jnp.where(land, .08 + .92 * smooth01(moist, .03, .4) * (.35 + .3 * f + .35 * open_),
                     .75 * smooth01(height, -900, -20) * (1 - .7 * ice))
    room = room * jnp.where(land, .3 + .7 * smooth01(T, -30, 5), 1.0) * (1 - .8 * farm) * (1 - .6 * dirt) + .02
    breed = .030 * (.2 + .8 * jnp.where(land, suit, .6)) * x * (1 - x / room)
    wander = .02 * (jnp.where(around(land, n) == land[:, None], around(x, n) - x[:, None], 0)).sum(1) / 4
    take = x * (1 - jnp.exp(-.07 * hunters))
    return jnp.clip(x + jnp.maximum(breed, -.06 * x) + wander - take, 0, 1)


def crop(c, farm, soil, suit_t, moist, uv, dark, lake, T, dirt):
    """Standing crop, 0..1: 13 perfect weeks from bare ground to fully ripe. It then stands until someone reaps it (economy) or
    frost, flood or drought takes it."""
    rate = suit_t * smooth01(moist, .08, .38) * (.35 + .65 * soil) * (1 - .55 * uv) * (1 - .6 * dark) * (1 - .5 * dirt)
    c = c + rate / 13.0 * (farm > 0)
    c = c * (1 - .75 * smooth01(-T, .5, 5)) * (1 - .6 * smooth01(lake, .2, 1.0)) * (1 - .25 * smooth01(-moist, -.07, -.02))
    return jnp.where(farm > 0, jnp.clip(c, 0, 1), 0.0)


def soil(s, f, suit, farm, dirt, runoff, slope, ash, silt, land):
    """Leaf litter builds soil over generations; ploughing, bare wet slopes and poison spend it."""
    cover = jnp.clip(f + .6 * suit * (1 - farm), 0, 1)
    best = .22 + .53 * cover
    gain = jnp.maximum(best - s, 0) * cover / SOIL_AGE
    fade = jnp.maximum(s - best, 0) * .4 / SOIL_AGE                 # rich old soils under thin plants fade even more slowly
    tilled = farm * suit * s / (70 * YEAR)
    wash = s * (1 - cover) * jnp.clip(slope / .05, 0, 1.5) * jnp.clip(runoff / 25, 0, 2) / (60 * YEAR)
    s = s + gain - fade - tilled - wash - s * dirt / (40 * YEAR) + .0004 * ash * (1 - s) + silt * (1 - s)
    return jnp.where(land, jnp.clip(s, 0, 1), 0.0)


def sickness(w, cfg, T, moist, dirt, lake, key_salt, t):
    """A town falls ill when people live packed together, in warm wet dirty ground, or trade with a town that is ill.
    Germs change with the months: each site's current strain is mild or fierce, so outbreaks end as well as begin.
    Returns (level 0..1, the level it is heading for)."""
    s = w.sites
    c = jnp.clip(s.cell, 0)
    p = w.life.plague
    pop = s.pop.astype(jnp.float32)
    crowd = pop / (pop + 120) * (.6 + .5 * jnp.clip(pop / (s.house + 5), 0, 3))
    wet = smooth01(moist[c], .25, .8) * .6 + .4 * smooth01(lake[c], .05, 1)
    warm = .35 + .65 * smooth01(T[c], 5, 27)
    weak = 1.3 - .6 * jnp.clip(s.fed, 0, 1)
    epoch = jnp.floor((t + (jnp.maximum(s.uid, 0) * 7) % 26) / 26).astype(jnp.int32)
    strain = scramble(epoch * 4099 + jnp.maximum(s.uid, 0), key_salt)
    fierce = .35 + 1.9 * strain ** 5
    spread = .62 * crowd * (.35 + .8 * wet * warm + 1.1 * dirt[c]) * weak * fierce
    ln = s.link
    near = jnp.where((ln >= 0) & s.alive[jnp.clip(ln, 0)], p[jnp.clip(ln, 0)] * s.traded / (s.traded + 2), 0).max(1)
    new = p + spread * (p + .02 * near + .0006) * (1 - p) - .19 * p
    peak = jnp.clip(1 - .19 / jnp.maximum(spread, .19), 0, 1)       # where it would settle if nothing changed
    return jnp.where(s.alive, jnp.clip(new, 0, 1), 0.0), peak


def wood_taken(w):
    """[S] t of wood that came in at each site last week, by the very sum `economy` makes: hands and tools, sawing machines, and
    how thick the wood stands. Stores have changed a little since, so it can differ by the odd per cent."""
    from ..economy import make, needs                                   # `economy` is built on `nature`: see the end of __init__
    s, cell = w.sites, jnp.clip(w.sites.cell, 0)
    pop = jnp.where(s.alive, s.pop, 0).astype(jnp.float32)
    here = segsum(pop, jnp.where(s.alive, cell, -1), w.road.shape[0], 1.)
    tool = needs.tools(w)[0] * (.75 + .25 * jnp.clip(s.output[:, E["press"]] / (.002 * pop + 1e-3), 0, 1))
    now = types.SimpleNamespace(cell=cell, mult=.7 + 1.1 * tool, share=pop / jnp.maximum(here[cell], 1), ripe=needs.worth_reaping(w, cell))
    return make.timber(w, now, s.output, jax.tree.map(jnp.asarray, make_grid(round((w.road.shape[0] / 6) ** .5))))
