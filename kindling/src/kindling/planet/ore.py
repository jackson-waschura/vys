"""Twelve minerals, each with its own geological habit, and no two on one planet share a habit.

Package `materials` rolls what each mineral is; `assign` then gives it the kind of place such stuff forms in: burnable
black rock in buried swamps, salt in dry basins, native metal in river gravels. Leftovers land where they may."""
import jax
import jax.numpy as jnp
import numpy as np
from ..core.config import N_MINERAL
from . import rivers
from .noise import fbm, smooth

# (short name, where a prospector should look, density of good ground kt/km2, chance a planet has none, share of
#  suitable ground that carries any, follows `metal`)
HABITS = [
    ("bedrock", "bare uplands almost anywhere", 30.0, 0.0, .75, 0.0),
    ("river clay", "flat ground beside rivers", 22.0, 0.0, .80, 0.0),
    ("buried swamp", "old wet lowlands and filled hollows", 26.0, .18, .30, 0.2),
    ("volcanic arc", "volcano chains above a sinking plate", 11.0, .10, .30, 1.0),
    ("old core", "the quiet ancient hearts of continents", 20.0, .10, .26, 1.0),
    ("river gravel", "gravels downstream of mountain belts", 2.4, .15, .40, 1.0),
    ("dry basin", "hollows under dry skies", 24.0, .12, .55, 0.0),
    ("rift vent", "floors of rift valleys", 10.0, .12, .45, 1.0),
    ("mountain root", "crushed belts, new and worn down", 9.0, .10, .26, 1.0),
    ("fire mountain", "around hotspot volcanoes", 13.0, .12, .55, 0.5),
    ("star scar", "the rims of impact craters", 7.0, .20, .60, 1.0),
    ("warm red earth", "deeply weathered wet tropics", 14.0, .18, .30, 0.6),
]
RICHEST = 25.0       # times the density above that the luckiest ground can hold
ENOUGH = 4000.0      # kt of the easiest metal's ore that every planet has somewhere
HABIT_NAMES = [h[0] for h in HABITS]
HABIT_PLACES = [h[1] for h in HABITS]

_AT = {n: i for i, n in enumerate(HABIT_NAMES)}
# How gladly each archetype of `materials.rocks` settles in each habit.
LIKES = {
    "hard stone": {"bedrock": 3, "mountain root": 2, "old core": 1},
    "glassy stone": {"fire mountain": 3, "volcanic arc": 2, "star scar": 1.5},
    "clay": {"river clay": 3.5, "warm red earth": 2},
    "soft stone": {"river clay": 2, "dry basin": 1.5, "buried swamp": 1},
    "fireproof stone": {"mountain root": 2, "warm red earth": 2, "old core": 1, "star scar": 1},
    "fibrous stone": {"mountain root": 2.5, "rift vent": 1.5},
    "easy ore": {"volcanic arc": 3, "rift vent": 2.5, "mountain root": 2},
    "stubborn ore": {"old core": 3, "warm red earth": 2, "mountain root": 1},
    "poison ore": {"rift vent": 3, "mountain root": 2, "volcanic arc": 2},
    "deep ore": {"warm red earth": 2.5, "star scar": 2.5, "old core": 2},
    "native metal": {"river gravel": 3.5, "star scar": 2, "mountain root": 1.5},
    "black burnable": {"buried swamp": 4, "dry basin": 1},
    "oily seep": {"buried swamp": 3, "dry basin": 2.5, "rift vent": 1},
    "yellow burnable": {"fire mountain": 3, "rift vent": 2, "volcanic arc": 1.5},
    "salt": {"dry basin": 4},
    "acid": {"fire mountain": 2.5, "rift vent": 1.5, "volcanic arc": 1},
}


@jax.jit
def assign(causes, world_key):
    """-> (habit of each mineral [12] int32, mineral whose metal is easiest to win). `world_key` is World.key."""
    try:
        from ..materials import rocks
    except ImportError:                          # FALLBACK: without `materials`, habits follow slot order
        return jnp.arange(N_MINERAL, dtype=jnp.int32), jnp.int32(3)
    _, kinds, route = rocks.roll_minerals(world_key, causes)
    first, names = jnp.argmin(route), rocks.KINDS
    like = np.zeros((len(names), N_MINERAL), np.float32)
    for i, k in enumerate(names):
        for h, v in LIKES.get(k, {}).items():
            like[i, _AT[h]] = v
    score = jnp.asarray(like)[kinds] + 0.35 * jax.random.normal(jax.random.fold_in(world_key, 0x4AB17), (N_MINERAL,) * 2)
    score = score.at[0, 0].set(99.0)             # slot 0 is every planet's common hard stone

    # The keenest pair settles first, then the next among what is left.
    def pick(s, _):
        m, h = jnp.divmod(jnp.argmax(s), N_MINERAL)
        return s.at[m].set(-jnp.inf).at[:, h].set(-jnp.inf), (m, h)
    _, (m, h) = jax.lax.scan(pick, score, None, length=N_MINERAL)
    return jnp.zeros(N_MINERAL, jnp.int32).at[m].set(h.astype(jnp.int32)), first


def habitat(geo, causes, g):
    """[C, 12] 0..1: how well the ground suits each mineral, before luck."""
    lat = jnp.abs(g.lat) * 180 / jnp.pi
    R = 9.8 / causes.gravity
    h = geo.height / R
    land = (geo.height >= 0).astype(jnp.float32)
    area = jnp.asarray(g.area)
    rough = smooth(geo.slope / R, 6, 60)
    mountain = jnp.clip(jnp.maximum(geo.root * 1.3, geo.old_root * 1.1), 0, 1)
    # Gravel carries what the river has cut through on its way: the mean ore-bearing share of its whole catchment.
    source = jnp.maximum(mountain, geo.arc * geo.cont) * land * area
    carried = rivers.accumulate(geo.down, source) / jnp.maximum(rivers.accumulate(geo.down, area), 1.0)
    big = smooth(jnp.log10(jnp.maximum(geo.area_up, 1)), 2.6, 3.8)
    low = 1 - smooth(h, 250, 900)
    dry = 1 - smooth(geo.wet, .10, .32)
    f = [0.25 + 0.75 * rough,
         jnp.clip(jnp.maximum(geo.gravel, 0.8 * big * low) + 0.3 * geo.basin, 0, 1),
         low * (0.35 + 0.65 * jnp.maximum(geo.basin, geo.gravel)) * smooth(geo.wet, .16, .5) * geo.cont * (1 - geo.root),
         smooth(geo.arc, .25, .7),
         smooth(geo.core, .25, .8),
         smooth(carried, .06, .35) * jnp.maximum(big, geo.gravel) * (1 - rough * .5),
         dry * jnp.maximum(geo.basin, low * 0.25 * (1 - rough)),
         smooth(geo.part, .18, .6),
         smooth(mountain, .22, .65),
         smooth(geo.hot, .12, .5),
         geo.crater,
         (1 - smooth(lat, 22, 36)) * smooth(geo.wet, .38, .7) * (1 - rough) * smooth(h, 20, 150)]
    return jnp.clip(jnp.stack(f, -1), 0, 1) * land[:, None]


def deposit(geo, causes, cfg, g, key, easy):
    """[C, 12] kt within reach, by HABIT. `easy` is the habit of the mineral whose metal is easiest to win."""
    p = jnp.asarray(g.xyz)
    finest = 1.5 * 1.5708 / cfg.n_face
    dens, none, share, follows = (jnp.asarray(np.array([h[i] for h in HABITS], np.float32)) for i in (2, 3, 4, 5))
    k = jax.random.split(jax.random.fold_in(key, 77), 2)
    metal = causes.metal
    present = jax.random.uniform(k[0], (N_MINERAL,)) >= none * jnp.where(follows > .5, 1.7 - 1.4 * metal, 1.0)
    roll = jnp.exp(0.55 * jax.random.normal(k[1], (N_MINERAL,)))
    # People must be able to start: the easiest metal is never missing, though it may be scarce.
    present = present | (jnp.arange(N_MINERAL) == easy)
    plenty = present * roll * ((0.15 + 1.7 * metal ** 1.3) * follows + (1 - follows))
    share = jnp.clip(share * (1 + follows * (0.9 * metal - .45)), .05, .9)
    cut = jax.scipy.stats.norm.ppf(1 - share)

    def field(m):
        kk = jax.random.fold_in(key, 100 + m)
        # Provinces some 150 km across decide which part of the world has it; pockets decide which valley.
        n = (0.75 * fbm(p, kk, 1.8, 3, .5) + 0.66 * fbm(p, jax.random.fold_in(kk, 1), 7.0, 3, .6))
        return n - cut[m]
    over = jax.lax.map(field, jnp.arange(N_MINERAL)).T
    luck = lambda x: smooth(x, 0.0, 0.55) * jnp.exp(0.9 * x)
    suit = habitat(geo, causes, g)
    # The easiest metal also shows as thin veins in bare uplands, but only in the luckiest tenth or so of them.
    veins = (0.45 * jnp.maximum(suit[:, 0] - 0.4, 0)) ** 1.5 * luck(over[:, easy] + cut[easy] - 1.3)
    rich = suit ** 1.5 * luck(over)
    rich = jnp.where(jnp.arange(N_MINERAL) == easy, jnp.maximum(rich, veins[:, None]), rich)
    ore = dens * jnp.minimum(plenty * rich, RICHEST) * jnp.asarray(g.area)[:, None]
    # Under a hundredth of the richest ground is not worth calling a deposit.
    ore = jnp.where(ore < 0.01 * dens * jnp.asarray(g.area)[:, None], 0.0, ore)
    # Nor may luck and sea leave it all but gone: what is short of a start lies as lodes in the few best upland spots.
    lode = suit[:, 0] ** .5 * jnp.exp(2.5 * over[:, easy])
    lode = jnp.where(lode > .05 * lode.max(), lode, 0.0)
    short = jnp.maximum(ENOUGH - ore[:, easy].sum(), 0.0)
    return ore.at[:, easy].add(short * lode / jnp.maximum(lode.sum(), 1e-9))
