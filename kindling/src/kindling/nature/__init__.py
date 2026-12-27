"""Weekly climate and living land.

    init(w, cfg, g) -> World        spin-up, so step 0 is an ordinary spring week of this planet
    step(w, cfg, g, key) -> World   one week
    quake_intensity(w_before, w_after, cfg=None) -> [C] 0..1 shaking (compare the world before and after `step`)
    shaking(w, cells) -> 0..1 at some cells, from this week's quake events only

Weather is a pure function of (planet key, week), so it needs no hidden state and does not change when people do
something different. Lightning and eruptions use the step's own key.
"""
import dataclasses
import jax
import jax.numpy as jnp
from ..core import events
from ..core.config import RADIUS_KM, Cfg
from ..core.det import segsum
from ..core.grid import make_grid
from ..core.names import EV, J
from ..core.state import empty_world
from . import air, hazard, life, water
from .hazard import quake_intensity as _quake_intensity, shaking  # noqa: F401
from .water import smooth01

# Stops the compiler from working the same field out again inside every later formula that reads it.
_once = jax.lax.optimization_barrier
SUN_W = 1361.0
SEA_CAP = 240.0          # W week/m2/K: the top ~35 m of sea, as deep as the warmth of one ordinary year is stirred down
CRUST_EVERY = 4
SPELL = .45              # a dry spell of one standard deviation cuts rain by e^-this
DROUGHT = 1.2             # how dry a spell (in its own standard deviations) must be to be called a drought
POUR = 300.0             # mm/week: air can hardly be wrung harder than this, the rest is carried on
ASH_FADE = 1 / 42.0      # per week, high haze settling out
WEEK_S = 604800.0


def quake_intensity(w_before, w_after, cfg=None):
    if cfg is None:
        cfg = Cfg(round((w_after.land.height.shape[0] / 6) ** .5))
    return _quake_intensity(w_before, w_after, cfg)


def _absorbed(w, al, n, t, sea, snow_cover):
    """W/m2 of sunlight kept by each cell, the noon sun's height, and how near the sun is."""
    g = make_grid(n)
    decl, near = air.orbit(w.causes, t)
    day, noon = air.sunlight(g.lat, decl)
    T = w.sky.temp
    P2 = 1.5 * jnp.sin(g.lat) ** 2 - .5
    dry = 1 - smooth01(w.water.moist, .05, .4)
    ground = jnp.where(sea, .285, .30 + .07 * dry * (1 - w.life.forest) - .015 * w.life.forest) + .08 * P2
    cloudy = .30 * smooth01(T, 30, 52) * jnp.where(sea, 1.0, .75)   # very warm places boil up bright cloud
    white = jnp.where(sea, w.sky.ice, snow_cover * (1 - .45 * w.life.forest))
    alb = ground + cloudy
    alb = alb + (jnp.maximum(alb, .57) - alb) * white
    beam = SUN_W * w.causes.sun * near * day * (1 - .55 * w.sky.ash)
    return beam * (1 - alb), noon, near


def _odd_years(key, t, al):
    """[2, A] warm/cold and wet/dry spells that last a year or so and cover whole regions."""
    return air.noise(jax.random.fold_in(key, 7001), t, 45.0, al.slow, 2)


def sea_cap(causes):
    """W week/m2/K of the water that takes part in a year. Heat mixes down as the root of the time it is given: seasons that
    last for years warm and cool far more water than ours do."""
    return SEA_CAP * jnp.sqrt(jnp.maximum(causes.year_scale, .05))


def _climate(w, cfg, t, pace=1.0, rivers=True):
    """Weather, water and plants for week `t` (float). Returns the new world and what hazards need to know.
    rivers=False: every cell keeps its own water, for worlds whose cells drain nowhere."""
    n = cfg.n_face
    g, al = make_grid(n), air.aloft(n)
    ca, land_, sky, wat, lif = w.causes, w.land, w.sky, w.water, w.life
    h = land_.height
    land = h > 0
    sea = ~land
    up = jnp.maximum(h, 0)
    seaf = air.coarse(sea.astype(jnp.float32), al, n)
    lp = air.lapse(ca)
    kf, kt = jax.random.fold_in(w.key, 7000), jax.random.fold_in(w.key, 7002)
    fast = air.noise(kf, t, 2.5, al.fast, 2)
    slow = _odd_years(w.key, t, al)

    # haze: thick smoke soon thins out and joins a thin veil that drifts round the planet and settles over a year
    veil = air.coarse(sky.ash, al, n)
    m, veil = air.air_n(n), air.faces(veil, air.air_n(n))
    lap = air.faces(al.lap, m)
    for _ in range(3):
        near = air.beside(veil, m)
        veil = veil + .5 * air.add4(lambda k: lap[k] * (near[k] - veil)) / al.lap_all.max()
    veil = veil.reshape(-1)
    veil = .97 * veil + .03 * (veil * al.area).sum()
    ash = jnp.clip((.55 * (sky.ash - air.fine(air.coarse(sky.ash, al, n), al)) + air.fine(veil, al)) * (1 - ASH_FADE), 0, 1)

    cover = smooth01(sky.snow, 1, 22)
    absorbed, noon, near = _absorbed(w, al, n, t, sea, cover)
    absorbed, ash, cover = _once((absorbed, ash, cover))
    T0 = sky.temp + lp * up
    cap = jnp.where(sea, sea_cap(ca) * (1 - .8 * sky.ice), 3 + 6 * wat.moist) + 15 * ca.air / 1.2
    push = 13 * fast[0] + 6 * slow[0]
    T, Ta = air.heat(T0, cap, absorbed + air.fine(push, al), ca, al, n)
    T = jnp.clip(T, -110, 95)
    T, Ta = _once((T, Ta))
    temp = T - lp * up

    V = air.winds(Ta, ca, al, fast[1])
    s_rain, s_wind = air.storms(kt, t, V, Ta, seaf, al)
    V3 = air.fine(V, al)
    calm = jnp.sqrt(V3[0] ** 2 + V3[1] ** 2 + V3[2] ** 2 + 1.0)
    rough = jnp.where(land, .95 - .3 * lif.forest + jnp.clip(up / 5000, 0, .6), 1.15)
    wind = jnp.clip(calm * rough + air.fine(s_wind, al) * rough, .2, 40)
    temp, V3, calm, wind = _once((temp, V3, calm, wind))

    b = water.ground(temp, sky.rain, sky.snow, wat.moist, land_.soil, lif.forest, wind, land)
    # what machines lift onto fields leaves the river for good, or until it seeps back out of the soil
    drawn = water.lifted(w, g, cfg.n_cells) if cfg.max_sites > 1 else (0.0, 0.0)
    b["moist"] = jnp.where(land, jnp.minimum(b["moist"] + sum(drawn) / (g.area * 1e3) / water.capacity(land_.soil), 1), 1.0)
    b, drawn = _once((b, drawn))
    # vapour enters from open sea and wet ground, then travels until it rains out
    humid_gap = jnp.where(sea, 9.0 * jnp.exp(.04 * jnp.clip(T, -40, 45)) * (.5 + .07 * wind) * (1 - .92 * sky.ice), b["et"])
    hc = air.coarse(up, al, n)
    spread = air.coarse(jnp.maximum(up - air.fine(hc, al), 0), al, n)
    barrier = hc + 1.5 * spread
    evap = air.coarse(humid_gap, al, n)
    wet = jnp.exp(-.12 * fast[1]) * (1 + s_rain)
    rain_c, rh = air.vapour(evap, V, Ta - lp * hc, barrier, wet, Ta, al)
    per_km = [air.faces(g.dist[:, k], n) for k in range(4)]
    grade = [(x - air.faces(up, n)) / d for x, d in zip(air.beside(up, n), per_km)]
    to = air.faces(air.toward(n).transpose(1, 2, 0), n)
    tilt = [air.add4(lambda k: to[k, i] * grade[k]).reshape(-1) * .5 for i in range(3)]   # m/km uphill
    climb = (tilt[0] * V3[0] + tilt[1] * V3[1] + tilt[2] * V3[2]) / (calm + 1)
    face = 1 + .75 * jnp.tanh(climb / 45) + .5 * jnp.tanh((up - air.fine(hc, al)) / 900)
    # A dry spell is sinking air: it must act on the rain itself. Drying the clouds (`wet`) only lets vapour pile up until
    # as much falls as before.
    rain = jnp.maximum(air.fine(rain_c, al), 0) * jnp.where(land, face, 1.0) * jnp.exp(SPELL * air.fine(slow[1], al))
    rain = POUR * (1 - jnp.exp(-rain / POUR))
    # everything that went up comes down somewhere
    rain = rain * ((humid_gap * g.area).sum() / jnp.maximum((rain * g.area).sum(), 1.0))
    rain = jnp.clip(rain, 0, 900)
    rain, tilt = _once((rain, tilt))

    # rivers
    local = b["runoff"] * g.area * 1e3 / WEEK_S - drawn[0] / WEEK_S     # mm over km2 -> m3/s
    q = water.gather_rivers(local, land_.down, land, n) if rivers else jnp.round(local / water.FLOW_Q) * water.FLOW_Q
    me = jnp.arange(cfg.n_cells, dtype=jnp.int32)
    pit = land & (land_.down == me)
    # half of what runs is last week's water still in the channel, so machines can draw on a river that gets none this week
    flow = jnp.where(land, jnp.maximum(wat.flow + .55 * (q - wat.flow), 0), 0.0)
    q = jnp.maximum(q, 0)
    surge = q / (wat.flow + 6 * jnp.sqrt(jnp.maximum(wat.flow, 0)) + 25)
    over = jnp.where(land & ~pit, jnp.clip(surge - 1.05, 0, 4) * smooth01(q, 15, 120), 0)
    stage = wat.lake * .45 + 1.1 * over
    # Inland sea: spreads as it deepens, so evaporation eventually balances the river; above 40 m it finds a way out.
    fill = jnp.maximum(wat.lake + (q * WEEK_S - drawn[1]) / (g.area * 1e6), 0)
    lose = b["pet"] * 1.2e-3 * jnp.minimum(1 + fill / .8, 60.0)
    basin = jnp.minimum(jnp.maximum(fill - lose, 0), 40.0)
    lake = jnp.where(pit, basin, jnp.where(land, jnp.where(stage < .02, 0, stage), 0))

    rush = jnp.where(land, jnp.clip(wat.speed, 0, 2), .6)
    want_ice = smooth01(-jnp.where(sea, T, temp), 1.0 + 1.2 * rush, 5.0 + 2.5 * rush)
    ice = sky.ice + jnp.clip(want_ice - sky.ice, -.22, .16)
    flow, q, ice = _once((flow, q, ice))
    steepest = jnp.asarray(g.dist)[me, jnp.argmax(g.nbr == land_.down[:, None], axis=1)]
    speed = jnp.where(land & ~pit, water.river_speed(flow, h, land_.down, steepest, ice, ca.gravity), 0)

    # Dangerous light: strongest under a high sun, on mountains, under thin or clear air.
    glare = ca.uv * jnp.clip(noon, 0, 1) ** 1.2 * jnp.clip(near * ca.sun, .2, 2.0) * jnp.exp(up / 7000) * (1.2 / jnp.clip(ca.air, .3, 4)) ** .3
    uv = jnp.clip(1.15 * glare * (1 - .35 * air.fine(rh, al) ** 2) * (1 - .7 * ash), 0, 1)

    light = jnp.clip(.25 + absorbed / 180, 0, 1) * (1 - .4 * ash)
    suit = jnp.where(land, life.growing(temp, b["moist"], light) * (1 - .35 * uv), 0)
    suit = _once(suit)
    wood = life.felled(w, cfg, life.wood_taken(w)) if cfg.max_sites > 1 else 0.0
    forest = jnp.where(land, life.forest(lif.forest, suit, temp, b["moist"], lif.farm, wood, n, pace), 0)
    new = w.replace(sky=sky.replace(temp=temp, rain=rain, snow=b["snow"], ice=jnp.clip(ice, 0, 1), wind=wind, uv=uv, ash=ash),
                    water=wat.replace(flow=flow, speed=speed, moist=jnp.clip(b["moist"], 0, 1), lake=lake),
                    life=lif.replace(forest=forest))
    return new, dict(suit=suit, V3=V3, over=over, q=q, runoff=b["runoff"], tilt=tilt, land=land, pit=pit, evap=humid_gap, light=light,
                     chill=-push, dry=-slow[1], drawn=sum(drawn))


def _living(w, x, cfg):
    """Game, crops, soil and pollution, after this week's weather."""
    g = make_grid(cfg.n_face)
    lif, wat, land = w.life, w.water, x["land"]
    lab = lambda j: life.workers_near(w, cfg, w.sites.labour[:, J[j]])
    hunters, farmers = lab("forage"), lab("farm")
    a, b, c = x["tilt"]
    slope = jnp.sqrt(a ** 2 + b ** 2 + c ** 2) / 1000
    # Machines that lift water wet the fields around their site. `economy` counts on this and only adds what is carried by hand.
    mm = x["drawn"] / 1000 / (g.area * jnp.maximum(lif.farm, 1e-5))
    wetted = jnp.clip(wat.moist + 2.0 * mm / water.capacity(w.land.soil), 0, 1)     # led to the roots, so worth twice as much
    warm = smooth01(w.sky.temp, 3, 16) * (1 - smooth01(w.sky.temp, 33, 46))
    crop = life.crop(lif.crop, lif.farm, w.land.soil, warm, wetted, w.sky.uv, 1 - x["light"], wat.lake * ~x["pit"], w.sky.temp, lif.dirt)
    farm = lif.farm * (1 - .004 * (1 - smooth01(farmers, 0, .05)))   # untended fields go back to grass
    farm = jnp.where(land, jnp.where(farm < 1e-6, 0, farm), 0)
    # filth washes one stretch down the river each week and slowly breaks down on the way
    move = lif.dirt * jnp.clip(.02 + .35 * smooth01(wat.flow, .5, 60), 0, .4) * (1 - w.sky.ice)
    came = water.downstream(move * g.area, w.land.down, land, cfg.n_cells) / g.area
    leaves = jnp.where(land & ~x["pit"], move, 0)
    rot = .006 + .012 * smooth01(w.sky.temp, 0, 25) + jnp.where(land, 0, .06)
    dirt = jnp.clip((lif.dirt - leaves + came) * (1 - rot), 0, 1)
    soil = life.soil(w.land.soil, lif.forest, x["suit"], farm, dirt, x["runoff"], slope, w.sky.ash, .0012 * jnp.minimum(x["over"], 1), land)
    game = life.game(lif.game, lif.forest, x["suit"], w.sky.temp, w.sky.snow, wat.moist, farm, dirt, hunters, w.land.height, w.sky.ice, cfg.n_face)
    return w.replace(land=w.land.replace(soil=soil),
                     life=lif.replace(game=game, crop=crop, farm=farm, dirt=dirt)), dict(killed=jnp.maximum(lif.crop - crop, 0) * (lif.crop < 1))


def _near_people(w, cfg):
    """[C] 0..1: how much a hazard here matters to someone. Used only to decide which events are worth telling."""
    n = cfg.n_face
    s = w.sites
    m, c = air.air_n(n), jnp.clip(s.cell, 0)                        # on cells of 15 to 28 km, whatever the size of the map
    k = n // m
    c = (c // (n * n)) * m * m + (c // n % n) // k * m + (c % n) // k
    p = segsum(jnp.where(s.alive, s.pop.astype(jnp.float32), 0), jnp.where(s.alive, c, -1), 6 * m * m, q=1e-2)
    p = p / (p + 60)
    p = jnp.maximum(p, .5 * air.around(p, m).max(1))
    return air.finer(p, n)


def _hazards(w, w0, x, lost, cfg, key):
    n, C = cfg.n_face, cfg.n_cells
    g = make_grid(n)
    k_fire, k_volc, k_size = jax.random.split(key, 3)
    ev, s, land = w.ev, w.sites, x["land"]
    care = _near_people(w, cfg)
    height, soil, stress = w.land.height, w.land.soil, w.land.stress
    forest, game, crop, ash, lake = w.life.forest, w.life.game, w.life.crop, w.sky.ash, w.water.lake

    # --- quakes and volcanoes. Rock is slow, so it is looked at every CRUST_EVERY weeks, or at once if a god has just
    # strained it to the limit. Vents are fixed places where plates are pushed together; a slipping fault can uncork one.
    def move(stress):
        s, broke, lab, slip, squeeze = _once(hazard.crust(w, stress, CRUST_EVERY, cfg))
        vent = (hazard.scramble(jnp.arange(C), w.causes.seed + 313) < g.area / 700) & (slip > .1) & (squeeze > -.2) & (height > -1500)
        shaken = broke | air.around(broke, n).any(1)
        odds = jnp.where(vent, w.causes.tectonics * (.4 + squeeze) * CRUST_EVERY / (500.0 * 52) * jnp.where(shaken, 60, 1), 0)
        odds = odds / jnp.maximum(jax.random.uniform(k_volc, (C,)), 1e-9)
        v = jnp.argmax(odds).astype(jnp.int32)
        centre, km2 = hazard.biggest(lab, broke, g.area, C, care)
        return s, broke.any(), centre, km2, v, odds[v] > 1
    due = (w.step % CRUST_EVERY == 0) | (stress.max() >= .999)
    still = lambda s: (s, jnp.bool_(False), jnp.int32(0), jnp.float32(0), jnp.int32(0), jnp.bool_(False))
    stress, big, centre, km2, v, blow = jax.lax.cond(due, move, still, stress)
    M = hazard.magnitude(km2)
    felt = jnp.where(big, care[centre], 0)
    q_mag = jnp.clip((M - 5) / 4, 0, 1)                             # M5 -> 0, M9 -> 1
    ev = events.emit(ev, EV["quake"], centre, -1, -1, q_mag, big & ((M >= 7.4) | ((M >= 5.6) & (felt > .25))))

    # A great quake under the sea lifts the water above it.
    wave_km = jnp.clip((M - 6.6) * 45, 0, 90)
    drowned = jax.lax.cond(big & (M > 6.8) & ~land[centre],
                           lambda _: hazard.blob(centre, wave_km * 1.6, cfg) * land * (1 - smooth01(height, 8, 45)) * (~air.around(land, n)).any(1),
                           lambda _: jnp.zeros(C), 0)
    lake = lake + 4 * drowned
    crop, soil = crop * (1 - jnp.minimum(2 * drowned, 1)), soil * (1 - .15 * drowned)
    hit = jnp.argmax(drowned * (.05 + care))
    ev = events.emit(ev, EV["flood"], hit, -1, -1, jnp.clip(.35 + .6 * drowned[hit], 0, 1), drowned[hit] > .2)

    # --- eruptions
    # a table fits here: chamber size is not simulated, and real eruption sizes follow this power law
    size = jnp.clip(.05 * jax.random.uniform(k_size, (), minval=.008, maxval=1.0) ** -.62, 0, 1)

    def erupt(a):
        height, soil, forest, game, crop, ash = a
        r = 10 + 55 * jnp.sqrt(size)
        near = hazard.blob(v, r, cfg)
        # ash falls downwind
        x0 = jnp.asarray(g.xyz)[v] + x["V3"][:, v] / (jnp.linalg.norm(x["V3"][:, v]) + 1) * r * .8 / RADIUS_KM
        d = RADIUS_KM * jnp.linalg.norm(jnp.asarray(g.xyz) - x0 / jnp.linalg.norm(x0), axis=-1)
        plume = jnp.clip(1.3 - d / (r * 2.2), 0, 1)
        kill = jnp.clip(1.6 * near ** 1.5, 0, 1)
        height = height + jnp.where(height > -1500, 70 * size * near ** 3 * jnp.where(land, 1, 0), 0)
        soil = jnp.where(land, jnp.clip(soil * (1 - .4 * kill) + .12 * plume * (1 - kill), 0, 1), 0)
        return (height, soil, forest * (1 - kill), game * (1 - .9 * kill), crop * (1 - jnp.clip(kill + .8 * plume, 0, 1)),
                jnp.clip(ash + .8 * plume * jnp.sqrt(size) + .32 * size, 0, 1))
    height, soil, forest, game, crop, ash = jax.lax.cond(blow, erupt, lambda a: a, (height, soil, forest, game, crop, ash))
    ev = events.emit(ev, EV["eruption"], v, -1, -1, jnp.clip(.25 + size, 0, 1), blow)

    # --- fire
    dry = hazard.fuel(jnp.maximum(forest, .35 * crop * w.life.farm)) * hazard.parched(w.water.moist, w.sky.temp, w.sky.snow)
    dry = dry * (w.step % 2 == 1)                                   # lightning is dealt every other week, at twice the rate
    burnt, flab, start, lit = hazard.fires(k_fire, dry, x["V3"], cfg, 1.3e-5 * (1 + 3 * care))
    patch = segsum(jnp.where(burnt, g.area * (.3 + care), 0), jnp.where(burnt, flab, -1), 4, q=1e-2)
    ev = events.emit(ev, jnp.full(4, EV["fire"]), start, -1, -1, jnp.clip(jnp.log10(patch + 1) / 3.6 - .15, 0, 1),
                     lit & (patch > 450) & (jnp.arange(4) == jnp.argmax(patch)))
    b = burnt.astype(jnp.float32)
    ash = jnp.clip(ash + .30 * b * forest, 0, 1)
    soil = jnp.clip(soil + .01 * b * forest * land, 0, 1)
    forest, game, crop = forest * (1 - .85 * b), game * (1 - .5 * b), crop * (1 - b)

    # --- floods, droughts and frosts are told where they reach people or are immense
    weight = x["over"] * smooth01(x["q"], 60, 900) * (.12 + care)
    f = jnp.argmax(weight)
    was = w0.water.lake[f]
    ev = events.emit(ev, EV["flood"], f, -1, -1, jnp.clip(weight[f] * .8, 0, 1), (weight[f] > .2) & (was < .25))
    game = jnp.where(x["over"] > 1, game * .9, game)

    c = jnp.clip(s.cell, 0)
    farmed = s.alive * smooth01(w.life.farm[c] * jnp.asarray(g.area)[c] / (s.pop + 1.0), .0005, .004) * (s.pop / (s.pop + 40.0))
    # A drought is a long dry spell and thirsty soil under fields that could otherwise be growing, not every dry season.
    al, t = air.aloft(n), w.step.astype(jnp.float32)
    now = air.fine(x["dry"], al)[c]
    thirst = farmed * smooth01(-w.water.moist[c], -.42, -.12) * smooth01(w.sky.temp[c], -5, 5)
    # last week's weather is worked out again only if there may be something to tell
    before = jax.lax.cond(((now >= DROUGHT) & (thirst > .2)).any(), lambda: -air.fine(_odd_years(w.key, t - 1, al)[1], al)[c], lambda: now)
    # Told once, where it first bites; not again as the same spell creeps over the neighbours.
    d = jnp.argmax(jnp.where((now >= DROUGHT) & (before < DROUGHT), thirst, 0))
    known = (before >= DROUGHT) & (thirst > .1) & (jnp.asarray(g.xyz)[c] @ jnp.asarray(g.xyz)[c[d]] > .8)     # within 190 km
    ev = events.emit(ev, EV["drought"], c[d], -1, -1, jnp.clip(.2 + .8 * thirst[d], 0, 1),
                     (thirst[d] > .2) & (now[d] >= DROUGHT) & (before[d] < DROUGHT) & ~known.any())
    # frost is news when a cold snap (W/m2 below the season's normal) takes green crops, not when autumn does
    snap = air.fine(x["chill"], al)[c] > 17
    frost = farmed * lost["killed"][c] * (w.sky.temp[c] < -.5) * (w0.life.crop[c] > .3) * snap
    z = jnp.argmax(frost)
    ev = events.emit(ev, EV["freeze"], c[z], -1, -1, jnp.clip(.2 + frost[z], 0, 1), frost[z] > .2)
    # A long winter closing the rivers is told once, at the largest town it reaches, when half of all people are iced in.
    pop = jnp.where(s.alive, s.pop, 0).astype(jnp.float32)
    iced = lambda ice: (pop * (ice[c] > .85) * (w.water.flow[c] > 1)).sum() / jnp.maximum(pop.sum(), 1)
    long_ = w.causes.year_scale > 2.5
    ev = events.emit(ev, EV["freeze"], c[jnp.argmax(pop * (w.sky.ice[c] > .85))], -1, -1, .8,
                     long_ & (iced(w0.sky.ice) < .35) & (iced(w.sky.ice) >= .35))

    # --- sickness
    plague, peak = life.sickness(w, cfg, w.sky.temp, w.water.moist, w.life.dirt, lake, w.causes.seed + 57, t)
    worst = plague * (pop / (pop + 80))
    p = jnp.argmax(jnp.where((plague > .3) & (w.life.plague <= .3), worst, 0))
    ev = events.emit(ev, EV["epidemic"], c[p], s.uid[p], -1, jnp.clip(jnp.maximum(peak[p], plague[p]) * pop[p] / (pop[p] + 80), 0, 1),
                     (plague[p] > .3) & (w.life.plague[p] <= .3) & (worst[p] > .06))
    return w.replace(ev=ev, land=w.land.replace(height=height, soil=soil, stress=stress), sky=w.sky.replace(ash=ash),
                     water=w.water.replace(lake=lake), life=w.life.replace(forest=forest, game=game, crop=crop, plague=plague))


def step(w, cfg, g, key):
    del g                                                           # geometry comes from cfg so it is always constant
    w1, x = _climate(w, cfg, w.step.astype(jnp.float32))
    w1, x = _once((w1, x))
    w2, lost = _living(w1, x, cfg)
    return _hazards(_once(w2), w, x, lost, cfg, key)


# --- start-up -----------------------------------------------------------------------------------------------------------

def _small(w, cfg):
    """The same planet on a grid of at most 16 cells per face edge, for running decades of climate cheaply."""
    n = cfg.n_face
    m = max(d for d in range(1, min(n, 16) + 1) if n % d == 0)
    k = n // m
    g = make_grid(n)
    a = jnp.asarray(g.area)
    tot = lambda x: x.reshape(6, m, k, m, k).sum((2, 4)).reshape(-1)
    c2 = dataclasses.replace(cfg, n_face=m, max_sites=1, max_people=1, max_designs=1)
    s = empty_world(c2, w.key)
    land = (w.land.height > 0).astype(jnp.float32)
    share = tot(land * a) / tot(a)
    hi = tot(land * a * w.land.height) / jnp.maximum(tot(land * a), 1e-6)
    lo = tot((1 - land) * a * w.land.height) / jnp.maximum(tot((1 - land) * a), 1e-6)
    h = jnp.where(share >= .5, jnp.maximum(hi, 1), jnp.minimum(lo, -1))
    soil = jnp.where(h > 0, tot(land * a * w.land.soil) / jnp.maximum(tot(land * a), 1e-6), 0)
    return s.replace(causes=w.causes, land=s.land.replace(height=h, soil=soil)), c2


def _first_guess(w, n):
    """Annual-mean balance without transport, softened; decades of spin-up erase the difference."""
    g = make_grid(n)
    up = jnp.maximum(w.land.height, 0)
    land = w.land.height > 0
    T = 30 * jnp.clip(w.causes.sun, .6, 1.3) - 45 * jnp.sin(g.lat) ** 2 - air.lapse(w.causes) * up
    z = jnp.zeros_like(T)
    return w.replace(sky=w.sky.replace(temp=T, rain=z + 15, ice=smooth01(-T, 2, 10), snow=jnp.where(land & (T < -5), 60, 0), wind=z + 5),
                     water=w.water.replace(moist=jnp.where(land, .35, 1.0)), life=w.life.replace(forest=jnp.where(land, .4, 0)))


def init(w, cfg, g):
    n, C = cfg.n_face, cfg.n_cells
    del g
    g = make_grid(n)
    small, c2 = _small(w, cfg)
    small = _first_guess(small, c2.n_face)
    year = 52.0 * jnp.maximum(w.causes.year_scale, .05)
    whole = lambda weeks: (jnp.ceil(weeks / year) * year).astype(jnp.int32)
    lead_in, watch = whole(676 * jnp.sqrt(jnp.maximum(w.causes.year_scale, 1.))), whole(260)                         # then at least five years are watched, by season (13 parts)
    settle = 8
    t0 = w.step.astype(jnp.int32) - settle - watch

    def one(j, q):
        y, acc, n = q
        y, d = _climate(y, c2, (t0 - lead_in + j).astype(jnp.float32), pace=jnp.where(j < lead_in, 25.0, 4.0))
        s = jnp.clip(jnp.floor(jnp.mod((j - lead_in) / year, 1.0) * 13), 0, 12).astype(jnp.int32)
        on = (j >= lead_in).astype(jnp.float32)
        grow, loss = life.forest_rates(d["suit"], y.sky.temp, y.water.moist)
        now = dict(T=y.sky.temp + air.lapse(w.causes) * jnp.maximum(y.land.height, 0), moist=y.water.moist, rain=y.sky.rain, light=d["light"],
                   runoff=d["runoff"], uv=y.sky.uv, tinder=hazard.parched(y.water.moist, y.sky.temp, y.sky.snow), grow=grow, loss=loss)
        return y, {k: acc[k].at[s].set(acc[k][s] + on * now[k]) for k in acc}, n.at[s].set(n[s] + on)
    acc = {k: jnp.zeros((13, c2.n_cells)) for k in ("T", "moist", "rain", "light", "runoff", "uv", "tinder", "grow", "loss")}
    small, yr, n13 = jax.lax.fori_loop(0, lead_in + watch, one, (small, acc, jnp.zeros(13)))
    # a year of a few weeks leaves some parts of it unseen: those get the year's mean
    yr = {k: jnp.where(n13[:, None] > 0, x / jnp.maximum(n13, 1)[:, None], x.sum(0) / n13.sum()) for k, x in yr.items()}

    # Paint the coarse climate onto the fine map, land from land and sea from sea.
    al2 = air.stencil(n, c2.n_face)
    h, sl = w.land.height, small.land.height
    land, land2 = h > 0, sl > 0
    up, lp = jnp.maximum(h, 0), air.lapse(w.causes)
    lift = lambda x: (x[..., al2[0]] * al2[1]).sum(-1)

    def paint(x, m=None):
        m = land2 if m is None else m
        q = jnp.where(m == land2, 1.0, 0.0)
        good = lift(q)
        return jnp.where(good > .08, lift(jnp.where(q > 0, x, 0)) / jnp.maximum(good, .08), lift(x))
    both = lambda x: jnp.where(land, paint(x), paint(x, ~land2))
    T = both(small.sky.temp + lp * jnp.maximum(sl, 0)) - lp * up
    Ty, My, Ry = both(yr["T"]) - lp * up, paint(yr["moist"]), both(yr["rain"])
    # Growth answers to height, which the fine map knows, and to dry and cold weeks, which only the weekly run saw.
    by_season = lambda T, moist, light, uv: [x.mean(0) for x in life.forest_rates(life.growing(T, moist, light) * (1 - .35 * uv), T, moist)]
    seen, rough = (yr["grow"].mean(0), yr["loss"].mean(0)), by_season(yr["T"] - lp * jnp.maximum(sl, 0), yr["moist"], yr["light"], yr["uv"])
    grow, loss = (x * jnp.clip(paint(a) / jnp.maximum(paint(b), 1e-9), .3, 3) for x, a, b in
                  zip(by_season(Ty, My, both(yr["light"]), both(yr["uv"])), seen, rough))
    # Growth against ageing and fire. Fire needs standing wood, so it thins a dry forest without ending it.
    tinder = paint(yr["tinder"].mean(0))
    burn = life.FIRES * tinder / (tinder + .01)
    forest = jax.lax.fori_loop(0, 40, lambda _, f: .5 * f + .5 * jnp.clip(1 - (loss + burn * hazard.fuel(f)) / jnp.maximum(grow, 1e-9), 0, 1),
                               jnp.full(C, .5)) * land
    # Snow that outlasts the year is glacier: on heights the coarse map cannot see, work it out from the year's balance.
    gain = (Ry * smooth01(-Ty, -2.5, 1.5) - 24.0 * jax.nn.softplus((Ty - .5) / 1.2) * 1.2)
    held = jnp.zeros(C)
    for i in range(26):
        held = jnp.clip(held + gain[i % 13] * year / 13, 0, 1900)
    m0 = jnp.where(land, paint(small.water.moist), 1.0)
    run_ = jnp.where(land, paint(yr["runoff"].mean(0)), 0) * g.area * 1e3 / WEEK_S
    flow = water.gather_rivers(run_, w.land.down, land, n)
    pit = land & (w.land.down == jnp.arange(C))
    rise = flow * WEEK_S / (g.area * 1e6)
    pet = (6.2 * jnp.exp(.062 * jnp.clip(Ty, -40, 50))).mean(0) * 1.15e-3
    lake = jnp.where(pit, jnp.clip((rise / pet - 1) * .8, 0, 40), 0)
    w = w.replace(
        sky=w.sky.replace(temp=T, rain=both(small.sky.rain), snow=jnp.where(land, held, 0), ice=both(small.sky.ice), wind=both(small.sky.wind),
                          uv=jnp.zeros(C), ash=jnp.zeros(C)),
        water=w.water.replace(flow=jnp.where(land, flow, 0), speed=jnp.zeros(C), moist=m0, lake=lake),
        life=w.life.replace(forest=forest, game=jnp.where(land, .31 + .35 * forest, .4 * smooth01(h, -900, -20)),
                            farm=jnp.zeros(C), crop=jnp.zeros(C), dirt=jnp.zeros(C), plague=jnp.zeros(cfg.max_sites)))
    w = w.replace(land=w.land.replace(stress=_strain(w, cfg)))
    start = w.step

    def calm(i, y):
        z, x = _climate(y, cfg, (start - settle + i).astype(jnp.float32))
        return _living(z, x, cfg)[0]
    w = jax.lax.fori_loop(0, settle, calm, w)
    # The first people know the seasons of their planet: `lead` makes their memory of it and drops this.
    return w.replace(learn=w.learn.replace(lead={"seasons": (Ty.T, jnp.float32(-settle))}))


def _strain(w, cfg):
    """Fault strain after a few centuries of loading and slipping, so the first quakes are neither early nor late."""
    C = cfg.n_cells
    slip = hazard.crust(w, jnp.zeros(C), 0, cfg)[3]
    s = jnp.where(w.land.stress.max() > 0, w.land.stress, hazard.scramble(jnp.arange(C), w.causes.seed + 5) * .7 * (slip > 0))
    return jax.lax.fori_loop(0, 120, lambda i, x: hazard.crust(w, x, 104, cfg)[0], s)


# `economy` is built on `nature`, yet nature needs its sum for felled wood. Loaded here, last, and never while a step is being traced.
from .. import economy as _economy  # noqa: E402, F401
