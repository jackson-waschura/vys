"""Raw materials: four living ones that are the same everywhere, twelve minerals rolled per planet.

Minerals come from geological archetypes, pushed along shared hidden directions (bond strength, heaviness,
impurity) so that properties move together as they do in nature, and sometimes half-blended with a second archetype
to make oddities such as a burnable ore. A planet has its own mood: some archetypes are plentiful, some missing.
"""
import jax
import jax.numpy as jnp
import numpy as np
from ..core.config import FIBRE, GRAIN, MEAT, N_LIVING, N_MATS, N_MINERAL, N_RAW, WOOD
from ..core.names import N_PROPS, P, PROCESSES
from .law import D, HI, HRD, LO, MLT, NO_FIRE, STR, TGH, TOX, CON, classes, react, scale

HEAT = PROCESSES.index("heat")

# density strength tough hard melt ignite energy conduct fibrous toxic food tight
# For living stuff `melt` is where it falls apart, not where it runs.
LIVING = np.zeros((N_LIVING, N_PROPS), np.float32)
LIVING[WOOD] = [600, 40, .55, 2.0, 420, 300, 16, .05, .35, 0, 0, .45]
LIVING[FIBRE] = [350, 14, .50, .7, 380, 260, 15, .03, .90, 0, 0, .10]
LIVING[GRAIN] = [750, 1.2, .20, 1.3, 330, 320, 15, .04, .05, 0, .25, .10]
LIVING[MEAT] = [1000, .8, .60, .4, 300, 380, 8, .10, .15, .05, .16, .30]

N_ = NO_FIRE
_A = [  # name, base commonness, props, spread along (bond, weight, impurity), planet mood group
    ("hard stone",      3.0, [2700, 70, .12, 6.6, 1500, N_, 0, .07, 0, .01, 0, .40], (1., .4, .4)),
    ("glassy stone",    1.3, [2450, 45, .04, 7.0, 1120, N_, 0, .04, 0, .01, 0, .85], (.7, .3, .4)),
    ("clay",            2.2, [1850, 1.6, .36, 1.2, 1560, N_, 0, .05, 0, .02, 0, .32], (.7, .5, .8)),
    ("soft stone",      1.6, [2350, 18, .10, 3.0, 1250, N_, 0, .05, 0, .03, 0, .20], (.8, .5, .6)),
    ("fireproof stone", 0.7, [3500, 85, .07, 8.6, 2350, N_, 0, .09, 0, .02, 0, .35], (1., .5, .3)),
    ("fibrous stone",   0.4, [2500, 28, .40, 2.5, 1480, N_, 0, .04, .62, .40, 0, .15], (.7, .3, .7)),
    ("easy ore",        1.5, [4300, 24, .09, 3.8, 1020, N_, 0, .25, 0, .12, 0, .20], (.9, 1., .7)),
    ("stubborn ore",    1.6, [4900, 40, .10, 5.6, 1370, N_, 0, .30, 0, .03, 0, .25], (.8, .8, .5)),
    ("poison ore",      0.8, [7000, 12, .06, 2.6, 980, N_, 0, .36, 0, .55, 0, .20], (1., 1., 1.)),
    ("deep ore",        0.7, [3100, 30, .08, 6.4, 1960, N_, 0, .22, 0, .02, 0, .25], (.9, .9, .4)),
    ("native metal",    0.8, [9800, 120, .72, 2.9, 1010, N_, 0, .88, 0, .03, 0, .92], (1.5, 1.2, .8)),
    ("black burnable",  1.4, [1350, 12, .10, 2.2, 2500, 420, 23, .13, 0, .16, 0, .22], (.8, .6, 1.)),
    ("oily seep",       0.8, [930, .2, .50, .2, 15, 220, 30, .04, 0, .28, 0, .60], (.8, .4, .8)),
    ("yellow burnable", 0.5, [2000, 2.5, .05, 1.6, 120, 240, 9, .05, 0, .42, 0, .15], (.6, .5, .6)),
    ("salt",            1.2, [2150, 7, .07, 2.2, 790, N_, 0, .08, 0, .05, 0, .15], (.5, .5, .8)),
    ("acid",            0.8, [1550, .2, .10, .4, 55, N_, 0, .10, 0, .85, 0, .10], (.6, .5, .4)),
]
KINDS = [a[0] for a in _A]
_COMMON = np.array([a[1] for a in _A], np.float32)
_PROPS = np.array([a[2] for a in _A], np.float32)
_SPREAD = np.array([a[3] for a in _A], np.float32)
_IS_ORE = np.array(["ore" in k for k in KINDS])
_IS_NATIVE = np.array([k == "native metal" for k in KINDS])
_WET = np.array([k in ("clay", "salt", "oily seep", "black burnable") for k in KINDS])
_HOT = np.array([k in ("glassy stone", "yellow burnable", "acid", "fireproof stone") for k in KINDS])

# How one step along each hidden direction moves the properties (density and strength as log factors).
_LOAD = np.zeros((3, N_PROPS), np.float32)
_LOAD[0, [D, STR, HRD, MLT, CON]] = [.03, .32, .11, .105, .02]       # bond: hard, strong, high-melting together
_LOAD[1, [D, MLT, CON, TOX, STR]] = [.20, -.045, .08, .15, -.08]     # weight: dense, soft-melting, often poisonous
_LOAD[2, [TOX, TGH, MLT, STR, P["tight"]]] = [.35, -.10, -.035, -.15, -.1]
_NOISE = np.array([.05, .18, .12, .06, .04, .06, .08, .07, .08, .3, 0, .15], np.float32)

N_ROLLS = 32


def _mix_kinds(p, q, t):
    """Partway between two archetypes, in log space for density and strength."""
    lg = lambda x: x.at[..., D].set(jnp.log(x[..., D])).at[..., STR].set(jnp.log(x[..., STR]))
    m = lg(p) * (1 - t) + lg(q) * t
    return m.at[..., D].set(jnp.exp(m[..., D])).at[..., STR].set(jnp.exp(m[..., STR]))


def _roll(key, causes):
    """One rough planet's worth of minerals, common ones first. Slot 0 is always a hard stone."""
    k = jax.random.split(key, 9)
    n = N_MINERAL
    wet, hot = causes.water - .5, causes.tectonics - .4
    mood = 1.1 * jax.random.normal(k[0], (len(KINDS),))
    weight = jnp.log(jnp.asarray(_COMMON)) + mood + 1.2 * wet * _WET + 1.4 * hot * _HOT + (
        causes.metal - .5) * (1.4 * _IS_ORE + 2.0 * _IS_NATIVE)
    # Draw one by one, making repeats of a kind less likely each time.
    noise = jax.random.gumbel(k[1], (n, len(KINDS)))

    def draw(count, g):
        j = jnp.argmax(weight - 1.3 * count + g)
        return count.at[j].add(1), j
    count0 = jnp.zeros(len(KINDS)).at[0].set(1)
    _, kinds = jax.lax.scan(draw, count0, noise[1:])
    kinds = jnp.concatenate([jnp.zeros(1, kinds.dtype), kinds])
    p = jnp.asarray(_PROPS)[kinds]
    # Oddities: a quarter of the minerals (never the first) lean towards a second archetype.
    other = jax.random.categorical(k[2], jnp.log(jnp.asarray(_COMMON)), shape=(n,))
    lean = jnp.where(jax.random.uniform(k[3], (n,)) < .28, jax.random.uniform(k[4], (n,), minval=.1, maxval=.32), 0.).at[0].set(0.)
    q = jnp.asarray(_PROPS)[other]
    ign = jnp.where(p[:, P["energy"]] > 1, p[:, P["ignite"]], q[:, P["ignite"]])
    p = _mix_kinds(p, q, lean[:, None]).at[:, P["ignite"]].set(ign)
    # Correlated shifts. The planet itself also has a lean (heavier, tighter-bound or dirtier rock everywhere).
    z = jnp.clip(jax.random.normal(k[5], (n, 3)) + .45 * jax.random.normal(k[6], (3,)), -2.2, 2.2) * jnp.asarray(_SPREAD)[kinds]
    shift = z @ jnp.asarray(_LOAD) + jnp.asarray(_NOISE) * jnp.clip(jax.random.normal(k[7], p.shape), -2, 2)
    grow = jnp.exp(shift)
    p = p * grow
    p = p.at[:, P["ignite"]].set(jnp.where(p[:, P["energy"]] > 3., jnp.clip(p[:, P["ignite"]], 90, 700), NO_FIRE))
    p = p.at[:, P["energy"]].set(jnp.where(p[:, P["energy"]] > 3., p[:, P["energy"]], 0.))
    p = p.at[:, CON].set(jnp.clip(p[:, CON], 0, .97)).at[:, TOX].min(.97).at[:, TGH].set(jnp.clip(p[:, TGH], .02, .92))
    p = p.at[:, HRD].min(9.6).at[:, P["tight"]].min(.96)
    p = jnp.clip(p, LO, HI)
    rarity = jnp.asarray(-_COMMON)[kinds] + .8 * jax.random.normal(k[8], (n,))
    order = jnp.argsort(rarity.at[0].set(-99.), stable=True)
    return p[order], kinds[order]


# What `react` makes of wood in an airless fire on any planet; a test keeps this copy honest. Written out
# because every extra call of `react` in a jitted function costs seconds of compiling.
CHARCOAL = np.array([620, 15.2, .09, 2, 3400, 390, 30.28, .3, .042, 0, 0, .12], np.float32)


def metal_route(raw, key):
    """How hot each raw mineral must get to give a workable metal when heated with wood charcoal.
    0 for metal found native, 9999 if it gives none. Rows of `raw` are minerals."""
    coal = jnp.asarray(CHARCOAL)
    hot = raw[:, MLT] + 60.
    made = jax.vmap(lambda p, t: react(p, coal, .65, HEAT, t, key))(raw, hot)
    good = lambda p: (classes(p)[1] > .6) & (p[:, STR] > 45) & (p[:, TGH] > .28) & (p[:, TOX] < .55)
    return jnp.where(good(raw), 0., jnp.where(good(made) & (classes(raw)[2] > .5), hot, 9999.))


@jax.jit
def roll_minerals(key, causes):
    """-> (props [N_MINERAL, N_PROPS], kinds [N_MINERAL] int32 index into KINDS, metal_route [N_MINERAL] C).

    Rolls many candidate geologies and keeps the first livable one: a hard stone, a metal route a charcoal fire can
    reach, and no two minerals alike. Row 0 is the planet's common hard stone and later rows tend to be rarer.
    """
    ks = jax.random.split(jax.random.fold_in(key, 0x0FE), N_ROLLS)
    props, kinds = jax.vmap(lambda k: _roll(k, causes))(ks)

    def flaw(raw):
        hard = jnp.any((raw[:, HRD] > 5.4) & (raw[:, STR] > 30))
        route = metal_route(raw, key)
        easiest = route.min()
        u = scale(raw)
        gap = jnp.sqrt(jnp.sum((u[:, None] - u[None]) ** 2, -1)) + 9 * jnp.eye(N_MINERAL)
        return 1e4 * ~hard + jnp.maximum(easiest - 1320., 0.) + 300. * jnp.sum(gap < .09), route
    flaws, route = jax.vmap(flaw)(props)
    best = jnp.argmin(flaws)                        # ties go to the earliest roll
    return props[best], kinds[best].astype(jnp.int32), route[best]


def habits(props):
    """Where a mineral tends to sit: [..., 4] weights for (worn lowland, coast and dry basins, highland and old
    rock, volcanoes and plate edges). Sums to 1. Offered to `planet` for laying out ore."""
    org, met, ore, stone = classes(props)
    soft = jax.nn.sigmoid((3. - props[..., HRD]) / .8)
    low = 1.2 * soft * stone + .9 * org
    basin = 1.6 * stone * jax.nn.sigmoid((900 - props[..., MLT]) / 80) + .5 * org * jax.nn.sigmoid((200 - props[..., MLT]) / 60)
    high = .5 * stone * (1 - soft) + .8 * ore + .4 * met
    edge = .7 * met + .5 * ore + .8 * props[..., TOX] + .6 * stone * (1 - soft)
    w = jnp.stack([low, basin, high, edge], -1) + .08
    return w / w.sum(-1, keepdims=True)


def init(w, cfg=None, g=None):
    minerals, _, _ = roll_minerals(w.key, w.causes)
    props = jnp.zeros((N_MATS, N_PROPS), jnp.float32).at[:N_LIVING].set(LIVING).at[N_LIVING:N_RAW].set(minerals)
    # Empty slots must be harmless if read by accident.
    props = props.at[N_RAW:].set(jnp.asarray(LO)).at[N_RAW:, P["ignite"]].set(NO_FIRE)
    return w.replace(mats=w.mats.replace(alive=jnp.arange(N_MATS) < N_RAW, props=props,
                                         src=jnp.full((N_MATS, 3), -1, jnp.int32), found=jnp.zeros(N_MATS, jnp.int32)))


def step(w, cfg=None, g=None, key=None):
    """Materials only change when someone makes something (`discover`), so a week on its own does nothing."""
    return w
