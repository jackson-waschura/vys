"""Many rough planets at once, how livable and how interesting each is, and one plain sentence about it."""
import functools
import jax
import jax.numpy as jnp
import numpy as np
from ..core.config import N_MINERAL
from ..core.grid import make_grid
from ..core.state import Land
from . import ore as _ore, rivers
from .causes import causes_from_seed
from .noise import smooth

_R = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if abs(x) + abs(y) + abs(z) in (1, 3)], float)
REGIONS = (_R / np.linalg.norm(_R, axis=1, keepdims=True)).astype(np.float32)     # 14 evenly spread directions


def climate_guess(causes, h, g):
    """(yearly mean C, half the summer-winter difference C) for each cell, from a three-term energy balance.
    Against one run of `nature` on ten seeds the land means per latitude band were off by 8 C rms (worst 21 C) and
    the summer-winter difference by 17 C rms: good enough to rank drafts, not to plan a harvest."""
    c = causes
    tilt = jnp.deg2rad(c.tilt)
    x, up = jnp.sin(g.lat), jnp.maximum(h, 0)
    beam = 340.0 * c.sun / jnp.sqrt(1 - c.ecc ** 2) * 0.68
    mean = (beam - 204 + 14 * jnp.log(c.air / 1.2)) / 2.0
    spread = jnp.clip(.55 * (c.air / 1.2) * (c.day_hours / 24) ** .8, .15, 3.0)       # heat carried poleward
    p2 = 1.5 * x ** 2 - 0.5
    zonal = -1.2 * beam * 0.625 * (1 - 1.5 * jnp.sin(tilt) ** 2) / (2 + 6 * spread) * p2
    beat = 2 * jnp.pi / (52 * c.year_scale)                                            # per week
    swing = beam * 1.4 * jnp.sin(tilt) * jnp.abs(x) / jnp.sqrt((2 + 2 * spread) ** 2 + (beat * 70) ** 2)
    swing = swing + beam * 2 * c.ecc * 0.8 / jnp.sqrt(4 + (beat * 90) ** 2)
    base = mean + zonal
    base = jnp.minimum(base, 27 + 0.35 * (base - 27))        # hot ground radiates hard and grows cloud
    return base - .0065 * c.gravity / 9.8 * up, swing


@jax.jit
def summarize(causes, land, g):
    """Numbers a person would ask about first. Areas are shares, lengths km, heights m, ore Mt."""
    h, area = land.height, jnp.asarray(g.area)
    n = h.shape[0]
    dry = h >= 0
    A = area * dry
    tot = jnp.maximum(A.sum(), 1.0)
    share = lambda m: (A * m).sum() / tot
    lab = rivers.components(dry, g)
    size = jnp.zeros(n + 1).at[:n].set(rivers.segsum(area, jnp.where(dry, lab, -1), n))
    length = rivers.river_length(land.down, rivers.down_dist(land.down, g))
    up = rivers.accumulate(land.down, A)
    end = land.down
    for _ in range(int(n - 1).bit_length()):
        end = end[end]
    T, sw = climate_guess(causes, h, g)
    slope = (jnp.abs(jnp.maximum(h, 0)[:, None] - jnp.maximum(h, 0)[g.nbr]) / g.dist).max(-1)
    # Ground that could feed people: a growing season, not too steep, some fertility.
    warm = smooth(T + .8 * sw, 6, 15) * (1 - smooth(T + .8 * sw, 40, 55))
    good = warm * (1 - smooth(slope, 80, 260)) * smooth(land.soil, .1, .4)
    region = jnp.argmax(jnp.asarray(g.xyz) @ REGIONS.T, -1)
    onehot = jax.nn.one_hot(region, len(REGIONS))
    ore = land.ore.sum(0)
    where = (land.ore.T @ onehot) / jnp.maximum(ore, 1e-6)[:, None]       # share of each mineral in each region
    ground = (A @ onehot) / tot
    apart = 0.5 * jnp.abs(where - ground).sum(-1)                         # 0 spread like the land .. 1 all in one place
    has = ore > 1.0
    return dict(
        land=A.sum() / area.sum(), biggest=size.max() / tot, continents=(size > 12000).sum(), islands=((size > 0) & (size <= 12000)).sum(),
        highest=h.max(), relief=jnp.sqrt((A * (h - (A * h).sum() / tot) ** 2).sum() / tot), river_km=(length * dry).max(),
        basin_km2=up.max(), closed=share(h[end] >= 0), flat=share(slope < 20), good=share(good), good_km2=(A * good).sum(),
        temp=(A * T).sum() / tot, swing=(A * sw).sum() / tot, frozen=share(T + sw < 4), scorched=share(T + sw > 46),
        shaken=share(land.stress > .3), ore_mt=ore / 1000, ore_apart=jnp.where(has, apart, 0.0), missing=(~has).sum(),
        apart=(apart * has)[1:].sum() / jnp.maximum(has[1:].sum(), 1))


@jax.jit
def score(causes, s):
    """(livability, interest) 0..1. Livable = enough good ground to start on. Interesting = regions that need each
    other, tall relief, long rivers, more than one land, and some pressure without being hopeless."""
    live = smooth(s["good_km2"], 4e3, 2.5e5) * smooth(s["good"], .02, .4)
    press = jnp.stack([smooth(jnp.log(causes.year_scale), 0, 2.7) * smooth(s["swing"], 4, 20), smooth(s["swing"], 8, 30),
                       causes.uv, smooth(s["shaken"], .05, .3), smooth(s["frozen"], 0, .4), smooth(s["scorched"], 0, .3),
                       smooth(jnp.abs(jnp.log(causes.gravity / 9.8)), .1, .7), smooth(jnp.abs(jnp.log(causes.air / 1.2)), .2, 1.2),
                       smooth(causes.day_hours, 40, 140), smooth(s["closed"], .2, .6)])
    press = 1 - jnp.prod(1 - .5 * press)
    lands = jnp.where(s["continents"] >= 2, 1.0, .45) * jnp.where(s["biggest"] > .93, .6, 1.0)
    want = (.30 * smooth(s["apart"], .35, .8) + .14 * smooth(s["relief"] * causes.gravity / 9.8, 200, 900)
            + .14 * smooth(s["river_km"], 150, 600) + .14 * lands + .28 * press)
    return live, want


_keys = jax.jit(jax.vmap(jax.random.PRNGKey))
_causes = jax.jit(jax.vmap(causes_from_seed))


@functools.partial(jax.jit, static_argnums=0)
def _many(cfg, g, causes, keys, habit, first):
    from . import _land

    def one(c, k, habit, first):
        d = _land(c, cfg, g, k, habit[first])
        d["ore"] = d["ore"][:, habit]
        land = Land(**d)
        s = summarize(c, land, g)
        return land, s, *score(c, s)
    return jax.vmap(one)(causes, keys, habit, first)


def drafts(key, n, cfg_small):
    """n rough planets, best first. Each is what `causes_from_seed(seed)` + `init` with `planet_key(seed)` gives at
    that size, so choosing one and building it larger keeps its continents.

    -> dict of numpy arrays with a leading [n]: seed, causes (Causes), height [n,C], plate, down, soil, ore, habit [n,12],
    live, interest, score, summary (dict), and text (list of str)."""
    seeds = jax.random.randint(key, (n,), 1, 2 ** 31 - 1, jnp.int32)
    c, k = _causes(seeds), _keys(seeds)
    # One at a time: this is quick to run but slow to compile, and `init` has compiled it already.
    each = [_ore.assign(jax.tree.map(lambda x: x[i], c), k[i]) for i in range(n)]
    habit, first = (jnp.stack(x) for x in zip(*each))
    c, habit, land, s, live, want = jax.device_get(
        (c, habit, *_many(cfg_small, make_grid(cfg_small.n_face), c, k, habit, first)))
    total = live ** .5 * want
    o = np.argsort(-total, kind="stable")
    pick = lambda x: jax.tree.map(lambda a: a[o], x)
    c, s, habit = pick(c), pick(s), habit[o]
    at = lambda t, i: jax.tree.map(lambda a: a[i], t)
    return dict(seed=np.asarray(seeds)[o], causes=c, height=land.height[o], plate=land.plate[o], down=land.down[o],
                soil=land.soil[o], ore=land.ore[o], habit=habit, live=live[o], interest=want[o], score=total[o], summary=s,
                text=[describe(at(c, i), at(s, i), habit[i]) for i in range(n)])


_FEW = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def _num(x):
    x = int(round(float(x)))
    return _FEW[x] if 0 <= x <= 12 else str(x)


def describe_world(w, cfg):
    """The full sentence about a finished world: what `describe` can say once the map is known. Not for use inside jit."""
    g = make_grid(cfg.n_face)
    from . import mineral_habits
    return describe(jax.device_get(w.causes), jax.device_get(summarize(w.causes, w.land, g)), np.asarray(mineral_habits(w)))


def describe(causes, summary=None, habit=None):
    """One plain sentence: what this world is, and the two or three things that make it hard. With causes alone it says
    nothing about the shape of the land; prefer `describe_world`."""
    c = {k: float(getattr(causes, k)) for k in ("tilt", "ecc", "year_scale", "sun", "uv", "day_hours", "gravity", "air", "water",
                                               "tectonics", "metal")}
    s = {k: np.asarray(v) for k, v in (summary or {}).items()}
    g = lambda k, d: float(s[k]) if k in s else d
    seed = int(causes.seed)
    say = lambda *w: w[seed % len(w)]
    temp, swing = g("temp", 15.), g("swing", 12. * c["tilt"] / 23)

    # --- what it looks like ---
    lands, big, islands = int(g("continents", 2)), g("biggest", .6), int(g("islands", 5))
    if not s:                                              # only the causes are known, so claim nothing about the map
        w = c["water"]
        place = "a sea world" if w > .7 else "a world mostly under water" if w > .55 else "a world half land, half sea" if w > .4 else "a dry world of wide lands"
    elif c["water"] > .7 and big < .6:
        place = "a sea world of scattered islands"
    elif lands <= 1 or big > .93:
        place = "one great continent ringed by sea" if c["water"] > .4 else "a single vast land with a few small seas"
    elif big > .7:
        place = "one broad continent and a few outlying lands"
    else:
        place = f"{_num(max(2, lands))} separate lands"
    size = "heavy " if c["gravity"] > 13 else "light " if c["gravity"] < 7 else ""
    place = place if not size else f"a {size.strip()} world " + (
        {"a sea world": "nearly all sea", "a world mostly under water": "mostly under water", "a world half land, half sea": "half land, half sea",
         "a dry world of wide lands": "of dry wide lands"}[place] if not s else "of " + place.replace("a sea world of ", ""))

    # --- what makes it hard, worst first ---
    half = c["year_scale"] / 4                            # calendar years one season lasts
    how = lambda x: f"about {_num(x)} years" if x >= 1.5 else "more than a year" if x > 1.1 else "about a year"
    hard = []
    add = lambda sev, text: hard.append((sev, len(hard), text))
    frozen, scorched = g("frozen", 0.), g("scorched", 0.)
    both = c["year_scale"] > 3.5 and swing > 3 and scorched > .3 and temp - swing < 5
    if both:
        add(.7 + .1 * np.log(c["year_scale"]) + .2 * scorched, say(
            f"winter and summer each last {how(half)} and both of them kill",
            f"the land freezes for {how(half)} and then bakes for {how(half)}",
            f"people must outlive {how(half)} of ice and then {how(half)} of furnace heat"))
    elif c["year_scale"] > 3.5 and swing > 3:
        cold = temp - swing
        add(.55 + .18 * np.log(c["year_scale"] / 3.5) + .02 * min(swing, 20),
            f"each winter lasts {how(half)}" + (", longer than any store of grain" if half > 2 and cold < 8 else "")
            if cold < 12 else f"the summers burn for {how(half)} at a stretch")
    elif swing > 16:
        add(.35 + swing / 60, f"the seasons swing {int(round(2 * swing / 5) * 5)} degrees between summer and winter")
    if c["ecc"] > .22:
        add(.3 + c["ecc"], "the whole globe bakes and then chills as its orbit swings close to the sun and away")
    if frozen > .22:
        add(.4 + frozen, "most of the land never thaws" if frozen > .5 else say("the ice never leaves the high country and the poles", "a third of the ground stays locked in ice" if .27 < frozen < .4
                                                               else "ice holds the ends of the world all year"))
    if scorched > .15 and not both:
        add(.45 + scorched, "a whole belt of land is too hot to work in by day" if scorched < .4 else "the heat kills by midday across most of the land")
    if c["uv"] > .42:
        add(.3 + .6 * c["uv"], say("an hour in the open sun blisters skin", "the sunlight itself is poison", "bare skin burns before noon"))
    if c["air"] < .62:
        add(.75 - .6 * c["air"], say("the air is too thin to push a sail or hold the day's warmth", "thin air leaves the wind too weak to do much work"))
    if c["air"] > 2.2:
        add(.2 + .12 * c["air"], "the air is thick enough that a gale hits like a flood")
    if c["gravity"] > 13:
        add(.35 + (c["gravity"] - 13) / 14, say(f"every load weighs {_times(c['gravity'])}", "nothing tall stands for long under its own weight"))
    if c["day_hours"] > 60:
        add(.3 + c["day_hours"] / 300, f"night goes on for {int(round(c['day_hours'] / 20) * 10)} hours")
    if g("shaken", c["tectonics"] * .25) > .13:
        add(.32 + 1.2 * g("shaken", c["tectonics"] * .25), say("the ground breaks along the best harbours and valleys", "quakes keep knocking down whatever is built near the mountains"))
    if g("closed", 0) > .42:
        add(.25 + .5 * g("closed", 0), "most rivers die in salt basins and never reach the sea" if g("closed", 0) > .5 else "nearly half the land drains to salt basins, not the sea")
    if g("flat", .3) < .1 and "flat" in s:
        add(.42, "there is hardly any level ground")
    if g("good", .5) < .12:
        add(.55, "good soil is a thin strip here and there")
    if c["water"] > .74:
        add(.45, "there is little land and a lot of sea between")
    if c["metal"] < .3:
        add(.62 - .5 * c["metal"], say("metal is scarce everywhere", "the rock gives up very little metal"))
    lack = _lack(s, habit)
    hard.sort(key=lambda t: (-t[0], t[1]))
    lines = [t[2] for t in hard[:3 if len(hard) > 2 and hard[2][0] > .6 and not lack else 2]]
    if lack:
        lines.append(lack)
    if not lines:
        lines = ["the weather is kind, and the trouble will come from the neighbours"]
    text = lines[0] if len(lines) == 1 else ", ".join(lines[:-1]) + (", and " if len(lines) > 2 or "," in lines[0] or " and " in "".join(lines) else " and ") + lines[-1]
    return f"{place[0].upper()}{place[1:]}, where {text}."


def _times(g):
    x = g / 9.8
    return "half as much again as on Earth" if x < 1.75 else "twice what it would on Earth"


_GONE = {"buried swamp": "no buried swamps left anything to dig up and burn", "volcanic arc": "no volcano chain left its ores",
         "river gravel": "the river gravels hold nothing bright", "rift vent": "no rift ever brought up its ores",
         "dry basin": "no old sea left its beds behind", "fire mountain": "no fire mountain ever broke through",
         "old core": "the old rock is barren", "mountain root": "the mountains are barren stone"}


def _lack(s, habit):
    """What the world has none of, said in terms of the ground."""
    if "ore_mt" not in s:
        return None
    none = [i for i in range(N_MINERAL) if s["ore_mt"][i] < 1e-3]
    if habit is not None:
        named = [_GONE[_ore.HABIT_NAMES[int(habit[i])]] for i in none if _ore.HABIT_NAMES[int(habit[i])] in _GONE]
        if len(none) < 4 and named:
            return named[0]
    return f"{_num(len(none))} of the twelve minerals are nowhere to be found" if len(none) >= 3 else None
