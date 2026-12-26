"""The actions. Each takes an opened world (Hand) and a cleaned action, and returns (importance 0..1, subject or -1)."""
import jax.numpy as jnp
import numpy as np
from ..core import config as K
from ..core.names import J, T
from . import ground, impact
from .hand import SITE_REACH, Hand
from .spec import BadAction


def _raise(H: Hand, a, sign=1):
    add = sign * a["amount"] * H.bump(a["cell"], a["radius_km"])
    ground.new_earth(H, add)
    ground.reshape(H, H["land.height"] + add)
    return .3 + .7 * min(1, a["amount"] / 2000) * min(1, a["radius_km"] / 60), -1


def _lower(H, a):
    return _raise(H, a, -1)


def _flood(H, a):
    c, h = a["cell"], H["land.height"].astype(np.float64)
    if h[c] <= 0:
        raise BadAction("that is already sea")
    km = H.km(c)
    # still water has one level: hills stay dry, hollows fill deepest
    depth = np.where(km <= max(a["radius_km"], .7 * H.size_km), np.clip(h[c] + a["amount"] - h, 0, 2 * a["amount"]), 0)
    ground.inundate(H, depth, sudden=False)
    H.tell("flood", H.care(depth), min(1, .3 + a["amount"] / 15))
    return .3 + min(.7, a["amount"] / 20), -1


def _river(H, a):
    c, to = a["cell"], a["to_cell"]
    h = H["land.height"].astype(np.float64)
    if h[c] <= 0:
        raise BadAction("a river has to start on land")
    if to == c:
        raise BadAction("a river cannot end where it starts")
    if to < 0 and not (h <= 0).any():
        raise BadAction("this planet has no sea for a river to reach; give 'to_cell'")
    if to >= 0 and h[to] >= h[c]:
        raise BadAction("water does not run uphill, and that place lies higher than the source")
    path, bed = ground.channel(H, c, to, a["amount"])
    if not path and to >= 0 and h[to] <= 0:         # out at sea: any coast will do
        path, bed = ground.channel(H, c, -1, a["amount"])
    if not path:
        raise BadAction("no way over land was found for that river")
    new = h.copy()
    new[path] = bed
    # a funnel round the source, so that the land about it leans towards the channel
    near = H.bump(c, max(a["radius_km"], 1.3 * H.size_km))
    dip = np.where(h > 0, np.maximum(bed[0] + .5 + .5 * H.km(c), h - a["amount"] * near), h)
    dip[path] = new[path]
    new = np.where(near > 0, np.minimum(new, dip), new)
    cut = new - h
    ground.new_earth(H, cut * .3)
    # the spoil goes out to sea, so the sea is not asked to rise
    ground.reshape(H, new, keep_volume=False)
    down = H["land.down"].copy()
    old = down.copy()
    down[path[:-1]] = path[1:]
    if ground.loops(down):
        down = old
    H["land.down"] = down
    line = np.zeros(H.cfg.n_cells, bool)
    line[path] = True
    banks = (line | line[H.nbr].any(1)) & H.land()
    H["water.moist"] = np.where(banks, np.maximum(H["water.moist"], .7), H["water.moist"])
    return .35 + .5 * min(1, len(path) * H.size_km / 200), -1


def _fault(H, a):
    c, r = a["cell"], a["radius_km"]
    plate = H["land.plate"]
    # an uneven outline: three waves round the rim
    d = H.xyz - H.xyz[c]
    e = np.cross(H.xyz[c], [0, 0, 1.] if abs(H.xyz[c, 2]) < .9 else [1., 0, 0])
    e /= np.linalg.norm(e)
    ang = np.arctan2(d @ np.cross(H.xyz[c], e), d @ e)
    ph = H.rng.random(3) * 2 * np.pi
    rim = r * (1 + .16 * np.sin(2 * ang + ph[0]) + .1 * np.sin(3 * ang + ph[1]) + .07 * np.sin(5 * ang + ph[2]))
    piece = H.km(c) <= np.maximum(rim, .75 * H.size_km)
    free = np.setdiff1d(np.arange(256), np.unique(plate))
    if not len(free):
        raise BadAction("the crust cannot break into more pieces")
    old = int(plate[c])
    new = int(free[0])
    try:
        # every plate turns about an axis fixed by its number; take the number whose motion fits what was asked
        from ..nature.hazard import scramble
        spin = lambda p: np.stack([np.asarray(scramble(p, int(H.w.causes.seed) * 3 + 11 + i)) * 2 - 1 for i in range(3)], -1)
        v = np.linalg.norm(np.cross(spin(free) - spin(np.array([old])), H.xyz[c]), axis=1) / 1.4
        new = int(free[np.argmin(np.abs(np.clip(v, 0, 1) - a["amount"]))])
    except ImportError:                         # FALLBACK without `nature`: any new number is still a new plate
        pass
    plate[piece] = new
    edge = (plate[H.nbr] != plate[:, None]).any(1) & (piece | piece[H.nbr].any(1))
    H["land.stress"] = np.where(edge, np.maximum(H["land.stress"], .35 + .3 * a["amount"] * H.rng.random(len(plate))), H["land.stress"])
    return .5 + .3 * a["amount"], new


def _ore(H, a):
    c, m = a["cell"], a["mineral"]
    w = H.bump(c, a["radius_km"]) * H.area * H.land()
    if w.sum() <= 0:
        raise BadAction("there is no land here to put ore in")
    ore = H["land.ore"]
    if a["amount"] >= 0:
        ore[:, m] = np.clip(ore[:, m] + a["amount"] * w / w.sum(), 0, 1e6)
    else:
        # taken from where it is, richest reach first
        have = ore[:, m] * (w > 0)
        ore[:, m] -= (have * min(1., -a["amount"] / max(have.sum(), 1e-9))).astype(np.float32)
        np.maximum(ore, 0, out=ore)
    return .3 + .4 * min(1, abs(a["amount"]) / 2e4), m + K.N_LIVING


def _climate(H, a):
    c = H.w.causes
    for f in ("tilt", "ecc", "year_scale", "sun", "uv", "day_hours", "gravity", "air", "tectonics"):
        if a.get(f) is not None:
            H[f"causes.{f}"] = a[f]
    if a["d_temp"]:
        # the same balance `nature` keeps: 116 degrees for one Earth sun
        H["causes.sun"] = np.clip(float(H["causes.sun"]) + a["d_temp"] / 116., .6, 1.6)
    rise = a["sea_m"]
    if a.get("water") is not None:
        rise = ground.level_for_share(H["land.height"], H.area, a["water"])
    if rise:
        ground.reshape(H, H["land.height"].astype(np.float64) - rise, keep_volume=False, drown=.05)
        H["causes.water"] = np.clip((H.area * ~H.land()).sum() / H.area.sum(), .1, .85)
    span = dict(tilt=20, ecc=.2, year_scale=5, sun=.15, uv=.4, day_hours=60, gravity=6, air=1.5, tectonics=.5)
    moved = [abs(float(H[f"causes.{f}"]) - float(getattr(c, f))) / s for f, s in span.items()]
    return min(1, .4 + max(*moved, abs(rise) / 100)), -1


def _drought(H, a):
    x = a["amount"] * H.bump(a["cell"], a["radius_km"]) ** .5 * H.land()
    for f in ("water.moist", "water.flow", "water.speed", "water.lake", "sky.snow"):
        H[f] = H[f] * (1 - x)
    # what a year without rain leaves: failed fields, herds dead at dry waterholes, some trees gone and the rest tinder
    for f, k in (("life.crop", .9), ("life.game", .6), ("life.forest", .15)):
        H[f] = H[f] * (1 - k * x)
    H.tell("drought", H.care(x), .3 + .6 * a["amount"])
    return .3 + .5 * a["amount"], -1


def _quake(H, a):
    # Strain the whole patch to within a hair of its strength and one point past it. `nature` lets that point go next
    # week, each failing cell pushes its neighbours over, and how far the rupture runs decides the magnitude.
    c, km = a["cell"], H.km(a["cell"])
    try:
        from ..nature.hazard import strength_of
        strong = np.asarray(strength_of(H.w.causes.seed, H.cfg.n_cells))
    except ImportError:                         # FALLBACK without `nature`
        strong = np.full(H.cfg.n_cells, .8)
    patch = km <= max(a["radius_km"], .7 * H.size_km)
    s = H["land.stress"]
    s[patch] = np.maximum(s, np.clip(strong - .04 - .5 * (1 - a["amount"]), 0, 1))[patch]
    s[c] = 1
    return .3 + .5 * a["amount"] * min(1, a["radius_km"] / 60), -1


def _burn(H, near, share=1.):
    """Set fire to dry growth where `near` > 0; near is the chance that a cell with perfect fuel catches."""
    fuel = np.maximum(H["life.forest"], .35 * H["life.crop"] * H["life.farm"])
    dry = np.clip((fuel - .1) / .4, 0, 1) * np.clip((.45 - H["water.moist"]) / .3, .08, 1) * (H["sky.snow"] < 5) * H.land()
    lit = near * dry > H.rng.random(len(dry))
    for _ in range(max(1, int(25 / H.size_km))):
        lit |= lit[H.nbr].any(1) & (.55 * dry > H.rng.random(len(dry)))
    b = lit * share
    H["sky.ash"] = np.clip(H["sky.ash"] + .3 * b * H["life.forest"], 0, 1)
    H["life.forest"] = H["life.forest"] * (1 - .85 * b)
    H["life.game"] = H["life.game"] * (1 - .5 * b)
    H["life.crop"] = H["life.crop"] * (1 - b)
    return lit


def _eruption(H, a):
    c, size = a["cell"], a["amount"]
    r = a["radius_km"] or 8 + 50 * size ** .5
    km = H.km(c)
    near = np.clip(1 - km / max(r, .75 * H.size_km), 0, 1)
    wet = H["land.height"][c] < 0
    # a cone about a third as wide as the ground it burns, up to 2 km high; mass comes from below, so the sea is displaced
    cone = 2000 * size * np.clip(1 - km / max(.45 * r, .75 * H.size_km), 0, 1) ** 1.5 * min(1, (.45 * r / H.size_km) ** 2)
    cone *= 1.6 if wet else 1
    kill = np.clip(1.6 * near ** 1.2, 0, 1)
    plume = np.clip(1.3 - km / (2.5 * r), 0, 1)
    soil = H["land.soil"].copy()
    sites = H.at_sites(kill)
    H.harm(sites, .8 * np.clip(H.at_sites(near) * 1.5 - .15, 0, 1), "accident")
    ground.reshape(H, H["land.height"] + cone)
    H["land.soil"] = np.where(H.land(), np.clip(np.maximum(soil, .1) * (1 - .5 * kill) + .15 * plume * (1 - kill), 0, 1), 0)
    for f, k in (("life.forest", kill), ("life.game", .9 * kill), ("life.crop", np.clip(kill + .8 * plume, 0, 1)), ("road", kill)):
        H[f] = H[f] * (1 - k)
    H["sky.ash"] = np.clip(H["sky.ash"] + .8 * plume * size ** .5 + .32 * size, 0, 1)
    # the plumbing also brings ore up, of the sort that forms round fire mountains
    m = _habit(H, "fire mountain", 9)
    H["land.ore"][:, m] = np.clip(H["land.ore"][:, m] + 6 * near ** 2 * size * H.area * H.land(), 0, 1e6)
    H.tell("eruption", c, .25 + size)
    return .4 + .6 * size, -1


def _habit(H, name, plain):
    """The mineral that forms in this kind of place on this planet."""
    try:
        from .. import planet
        return int(np.flatnonzero(habits(H.w) == planet.HABIT_NAMES.index(name))[0])
    except (ImportError, AttributeError, IndexError, ValueError):
        return plain                            # FALLBACK: `planet` numbers minerals by habit when it knows no better


def habits(w):
    """planet.mineral_habits(w) as it was when the planet was made. That is a function of the causes, which a god may have
    changed since (the sea level, the crust's unrest), so ask again with the numbers the seed draws, and believe the
    answer whose minerals are the ones lying in the ground."""
    from .. import planet
    from ..materials import roll_minerals
    drawn, now, best = planet.causes_from_seed(int(w.causes.seed)), w.causes, (-1, None)
    real = np.asarray(w.mats.props)[K.N_LIVING:K.N_RAW]
    for water in (now.water, drawn.water):
        for unrest in (now.tectonics, drawn.tectonics):
            c = now.replace(water=jnp.float32(water), tectonics=jnp.float32(unrest))
            same = int(np.isclose(np.asarray(roll_minerals(w.key, c)[0]), real, rtol=1e-3).all(1).sum())
            if same > best[0]:
                best = same, c
            if same == K.N_MINERAL:
                break
        else:
            continue
        break
    return np.asarray(planet.mineral_habits(w.replace(causes=best[1])))


def _meteor(H, a):
    c, g = a["cell"], float(H.w.causes.gravity)
    v = a["speed_kms"] * 1000
    rock = np.clip(impact.rock_for(a["radius_km"], v, g), 20, 5000) if a["radius_km"] > 0 else a["amount"]
    E = impact.energy(rock, v)
    h0 = H["land.height"].astype(np.float64)
    km, area = H.km(c), H.area
    sea = h0[c] <= 0
    water = max(-h0[c], 0.)
    v_ground = impact.through_water(rock, v, water) if sea else v
    radius, depth = impact.crater(impact.transient(rock, v_ground, g, impact.CRUST), g)
    hole, thrown, floor = impact.bowl(km, area, H.size_km, radius, depth)

    # 1. The sea is struck first: the wave starts as high as the cavity's lip, never higher than the water was deep.
    if sea and water > 5:
        lip_km = impact.transient(rock, v, g, impact.SEA) / 2000
        first = min(water, .14 * lip_km * 1000)
        way = np.maximum(ground.sea_path(H, c), lip_km)
        wave = np.where(np.isfinite(way), first * lip_km / way, 0)
        depth_on_land = ground.run_up(H, wave)
        if depth_on_land.max() > .3:
            hit = H.care(depth_on_land)
            big = float(np.clip(.3 + depth_on_land[hit] / 25, 0, 1))
            ground.inundate(H, depth_on_land, sudden=True, salt=True)
            H.tell("flood", hit, big)

    # 2. Shock and heat. Forest falls further out than walls; the flash lights whatever is dry.
    blast = impact.blast_km(E) * (.5 if sea and water > rock else 1)
    shock = np.exp(-(km / blast) ** 2 * .7)
    crushed = km <= max(radius, .75 * H.size_km)
    H.harm(H.at_sites(np.where(crushed, 1, np.clip(1.25 * shock, 0, 1))),
           H.at_sites(np.where(crushed, max(.25, min(1, (radius / (.6 * H.size_km)) ** 2)), .75 * shock ** 2)), "accident")
    H["life.forest"] = H["life.forest"] * (1 - .8 * shock)
    H["life.crop"] = H["life.crop"] * (1 - np.clip(1.5 * shock, 0, 1))
    H["life.game"] = H["life.game"] * (1 - .8 * shock)
    _burn(H, .9 * np.exp(-(km / (1.3 * blast)) ** 2) * (.3 if sea else 1))

    # 3. The ground: a bowl, and what came out of it lying round it. Ore in the bowl goes the same way; half of it is
    #    broken small and scattered, the deep rock now showing carries metals that nobody could reach before.
    ore = H["land.ore"].astype(np.float64)
    spill = thrown * area * (h0 > 0)
    flung = ore * .5 * floor[:, None] * (h0 > 0)[:, None]
    # a crater smaller than its cell only touches its own share of the ground
    flung *= min(1., (radius / (.75 * H.size_km)) ** 2)
    if spill.sum() > 0:
        ore = ore - flung + spill[:, None] / spill.sum() * flung.sum(0)
    near = H.bump(c, max(6 * radius, 60.)) * (h0 > 0)
    region = (near[:, None] * ore).sum(0) / max((near * area).sum(), 1e-9)       # kt/km2 of each mineral around here
    show = floor * min(1., (radius / (.75 * H.size_km)) ** 2) * min(1, depth / .8)
    ore += show[:, None] * area[:, None] * 2.5 * region
    scar = _habit(H, "star scar", 10)
    ore[:, scar] += show * area * 7. * (.4 + float(H.w.causes.metal))
    H["land.ore"] = np.clip(ore, 0, 1e6)
    ground.new_earth(H, hole + 3 * thrown)
    ground.reshape(H, h0 - hole + thrown)
    # a hole in the land fills with rain later, on its own
    if crushed.any():
        for f in ("life.forest", "life.crop", "life.farm", "road"):
            H[f] = H[f] * np.where(crushed, 1 - min(1., (radius / (.75 * H.size_km)) ** 2), 1)

    # 4. Dust. Near by it is dark at noon; the rest spreads round the planet and settles over a year or more (`nature`).
    veil = impact.dust(E) * (.5 if sea else 1)
    H["sky.ash"] = np.clip(np.maximum(H["sky.ash"], np.exp(-km / (6 * radius + 20)) * min(1, 3 * veil + .2)) + veil, 0, 1)

    # 5. The shaking adds a little load to every fault around: only those already near breaking go next week.
    M = impact.magnitude(E)
    H["land.stress"] = np.clip(H["land.stress"] + .2 * np.clip((M - 5) / 3, 0, 1) * np.exp(-km / (20 + 12 * max(M - 5, 0))), 0, 1)
    size = float(np.clip((np.log10(E) - 16) / 6, .1, 1))
    H.tell("meteor", c, size)
    return .4 + .6 * size, -1


def _plague(H, a):
    x = H.at_sites(H.bump(a["cell"], max(a["radius_km"], .7 * H.size_km)) ** .5)
    near = H.nearest_site(a["cell"], max(a["radius_km"], .7 * H.size_km))
    if near < 0:
        raise BadAction("nobody lives within reach of that")
    x[near] = max(x[near], .6)
    H["life.plague"] = np.clip(np.maximum(H["life.plague"], a["amount"] * x), 0, 1)
    H.tell("epidemic", H["sites.cell"][near], a["amount"], a=H["sites.uid"][near])
    return .3 + .5 * a["amount"], -1


def _protect(H, a):
    x = np.clip(a["amount"] * H.bump(a["cell"], a["radius_km"]) ** .5, 0, 1)
    for f in ("land.stress", "sky.ash", "life.dirt"):
        H[f] = H[f] * (1 - x)
    s = H.at_sites(x)
    H["life.plague"] = H["life.plague"] * (1 - s)
    H["sites.wear"] = H["sites.wear"] * (1 - .8 * s[:, None])
    p = H.members(s)
    H["ppl.health"] = np.where(H["ppl.alive"], np.maximum(H["ppl.health"], H["ppl.health"] * (1 - p) + p), H["ppl.health"])
    return .3 + .2 * a["amount"], -1


def _strike(H, a):
    if a["uid"] >= 0:
        r = H.person(a["uid"])
        rank, s = int(H["ppl.rank"][r]), int(H["ppl.site"][r])
        a["cell"] = int(H["sites.cell"][s]) if s >= 0 else max(a["cell"], 0)
        led = s >= 0 and H["sites.head"][s] == r
        who = np.arange(H.cfg.max_people) == r
        if led:
            H.tell("leader_dies", a["cell"], .3 + min(.7, rank / 100), a=a["uid"], b=H["sites.uid"][s])
        H.kill(who, "accident")
        return .3 + min(.6, rank / 60), a["uid"]
    x = H.bump(a["cell"], a["radius_km"])
    lit = _burn(H, x)
    burnt = float((H.area * lit).sum())
    hit = H.at_sites(x)
    H.harm(.3 * hit, a["amount"] * hit, "accident")
    if burnt > 0:
        H.tell("fire", H.care(lit * 1.), min(1, .1 + np.log10(burnt + 1) / 4))
    return .25 + min(.5, burnt / 4000), -1


def _inspire(H, a):
    t = T[a["temper"]]
    if a["uid"] >= 0:
        r = H.person(a["uid"])
        p = (np.arange(H.cfg.max_people) == r) * 1.
        a["cell"] = int(H["sites.cell"][H["ppl.site"][r]])
        H["ppl.fame"][r] += 1
    else:
        near = H.nearest_site(a["cell"], max(a["radius_km"], .7 * H.size_km))
        if near < 0:
            raise BadAction("nobody lives within reach of that")
        x = H.at_sites(H.bump(a["cell"], max(a["radius_km"], .7 * H.size_km)) ** .5)
        x[near] = 1
        p = H.members(x)
    H["ppl.temper"][:, t] = np.clip(H["ppl.temper"][:, t] + a["amount"] * p, -1, 1)
    if a["temper"] == "curious" and a["amount"] > 0:
        # a gleam in the eye is worth something at the workbench too; dead rows hold other notes, leave them be
        k = J["invent"]
        s = H["ppl.skill"]
        s[:, k] = np.where(H["ppl.alive"], np.clip(s[:, k] + .25 * a["amount"] * p, 0, 1), s[:, k])
    return .25 + .1 * abs(a["amount"]), a["uid"]


def _move(H, a):
    r, to = H.person(a["uid"]), a["to_cell"]
    a["cell"] = to
    home = int(H["ppl.site"][r])
    if not H["land.height"][to] > 0:
        raise BadAction("that is open sea; choose a place on land")
    host = H.nearest_site(to, max(SITE_REACH, .8 * H.size_km))
    if host == home and host >= 0:
        raise BadAction("they already live there")
    if host < 0 and not H.dry()[to]:
        raise BadAction("that place is under water")
    # company, closest first: children and mother, followers, then neighbours of the same kind
    p = {k: H[f"ppl.{k}"] for k in ("alive", "site", "uid", "mum", "leader", "trust", "folk")}
    near = p["alive"] & (p["site"] == home) & (np.arange(len(p["uid"])) != r)
    hue = np.abs((p["folk"] - p["folk"][r] + .5) % 1 - .5)
    kin = (p["mum"] == a["uid"]) | ((p["uid"] == p["mum"][r]) & (p["mum"][r] >= 0)) | ((p["mum"] == p["mum"][r]) & (p["mum"][r] >= 0))
    tie = 3. * kin + (1 + p["trust"]) * (p["leader"] == r) + .5 * (p["leader"] == p["leader"][r]) * (p["leader"][r] >= 0) - hue
    rows = [r, *[int(i) for i in np.argsort(np.where(near, -tie, np.inf), kind="stable")[:min(a["party"], int(near.sum()))]]]
    if host < 0 and H["sites.alive"].all():
        raise BadAction("this world has no room for another settlement")
    H.settle(rows, to)
    H.count_people()
    H["ppl.fame"][r] += 1
    return .25 + min(.5, len(rows) / 100), a["uid"]


def _gift(H, a, measure):
    from ..core.state import Design
    d = {k: np.asarray(a["design"][k], np.int32).reshape(K.DESIGN_SHAPE) for k in ("part", "orient", "mat")}
    alive = H["mats.alive"]
    used = np.unique(d["mat"][d["part"] > 0])
    if not alive[used].all():
        raise BadAction(f"material {int(used[~alive[used]][0])} does not exist on this planet yet")
    prof = measure(Design(**{k: jnp.array(v) for k, v in d.items()}), H.w.mats, H.w.causes)
    if not bool(prof.ok):
        raise BadAction("the workshop finds that this machine falls apart or does nothing")
    # a free page of the library, else the one that matters least: unused, then least known, then oldest
    lib_alive, D = H["lib.alive"], H.cfg.max_designs
    if not lib_alive.all():
        slot = int(np.argmin(lib_alive))
    else:
        m, on = H["sites.machine"], H["sites.alive"][:, None] & (H["sites.count"] > 0)
        busy = np.bincount(m[on & (m >= 0)], minlength=D)[:D] > 0
        slot = int(np.lexsort((np.arange(D), H["lib.step"], H["lib.knowers"], busy))[0])
        if busy[slot]:
            raise BadAction("every design in the library is in use somewhere; there is no room for another")
        # whoever understood the old machine must not wake up understanding the new one
        H["ppl.know"][:, slot // 32] &= np.uint32(0xFFFFFFFF) ^ (np.uint32(1) << np.uint32(slot % 32))
        dead = H["sites.machine"] == slot
        H["sites.machine"][dead], H["sites.count"][dead], H["sites.wear"][dead] = -1, 0, 0
        H["lib.parent"][H["lib.parent"] == slot] = -1
    for k, v in d.items():
        H[f"lib.design.{k}"][slot] = v
    for k in type(prof).__dataclass_fields__:
        H[f"lib.prof.{k}"][slot] = np.asarray(getattr(prof, k))
    site = H.nearest_site(a["cell"])
    for k, v in dict(alive=True, parent=-1, maker=-1, maker_uid=-1, site=site, step=H.step, knowers=0).items():
        H[f"lib.{k}"][slot] = v
    return .6, slot


ACTS = {"raise": _raise, "lower": _lower, "flood": _flood, "river": _river, "fault": _fault, "ore": _ore, "climate": _climate,
        "drought": _drought, "quake": _quake, "eruption": _eruption, "meteor": _meteor, "plague": _plague, "protect": _protect,
        "strike": _strike, "inspire": _inspire, "move": _move, "gift": _gift}
