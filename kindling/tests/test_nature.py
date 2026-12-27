import dataclasses
import functools
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kindling import nature
from kindling.core.config import TIERS
from kindling.core.grid import locate, make_grid
from kindling.core.names import E, EV, J
from kindling.core.state import empty_world
from kindling.nature import air, hazard, life, water
from kindling.nature.testworld import rough_planet

CFG = TIERS["test"]
G = make_grid(CFG.n_face)
AREA, LAT = np.asarray(G.area, np.float64), np.asarray(G.lat)
EARTH = dict(water=.65, sun=1.0, tilt=23, ecc=.02, year_scale=1, day_hours=24, air=1.2, gravity=9.8, tectonics=.4)

_init = jax.jit(nature.init, static_argnums=1)


def _plain(w):
    """Drops the "weak type" marks that hand-made worlds carry, which would compile the step again."""
    return w.replace(key=0, **{k: jax.tree.map(lambda x: jnp.asarray(np.asarray(x)), getattr(w, k)) for k in
                               ("step", "causes", "land", "sky", "water", "life", "sites", "ev")}).replace(key=w.key)


def _run(w, weeks):
    """Weekly global figures and maps. Runs in 52-week pieces so it is compiled only once."""
    out, w = [], _plain(w)
    for _ in range(weeks // 52):
        w, y = _year(w)
        out.append(jax.tree.map(np.asarray, y))
    return w, jax.tree.map(lambda *x: np.concatenate(x), *out)


@jax.jit
def _year(w, weeks=52, keep_events=False):
    """`weeks` can be less than 52: the world then stands still for the rest. One function, so the step is compiled once."""
    def week(w):
        ev = jax.tree.map(lambda a, b: jnp.where(keep_events, a, b), w.ev, nature.events.clear(w.ev))
        w = nature.step(w.replace(ev=ev), CFG, G, jax.random.fold_in(w.key, w.step))
        return w.replace(step=w.step + 1)

    def f(w, i):
        w = jax.lax.cond(i < weeks, week, lambda w: w, w)
        mean = lambda x: (x * G.area).sum() / G.area.sum()
        land = w.land.height > 0
        g = jnp.array([mean(w.sky.temp), mean(w.sky.rain), mean(w.life.forest), mean(w.sky.snow), mean(w.water.moist * land), mean(w.land.soil)])
        return w, (g, w.sky.temp, w.sky.rain, w.ev)
    return jax.lax.scan(f, w, jnp.arange(52))


def _week(w, **kw):
    return _year(_plain(w), 1, **kw)[0]


@functools.lru_cache(maxsize=None)
def grown(**kw):
    return _init(rough_planet(CFG, 1, **{**EARTH, **kw}), CFG, G)


def mean(x, where):
    return float((np.asarray(x) * AREA * where).sum() / (AREA * where).sum())


@pytest.fixture(scope="module")
def earth():
    w = grown()
    land = np.asarray(w.land.height) > 0
    w2, (g, T, R, ev) = _run(w, 104)
    return w, w2, np.asarray(g), np.asarray(T)[52:], np.asarray(R)[52:], land


def test_step_zero_is_like_the_same_week_a_year_later(earth):
    w, _, g, T, _, land = earth
    assert abs(g[0, 0] - g[52, 0]) < 2.0
    assert abs(g[0, 3] - g[52, 3]) < .35 * g[:, 3].mean() + 5


def test_earthlike_causes_give_an_earthlike_climate(earth):
    _, _, g, T, R, land = earth
    year = T.mean(0)
    assert 11 < mean(year, np.ones_like(LAT)) < 19
    tropics, poles = mean(year, abs(LAT) < .3), mean(year, abs(LAT) > 1.2)
    assert 22 < tropics < 32 and -35 < poles < 0
    assert 500 < g[52:, 1].sum() < 1500                              # mm of rain a year over the globe


def test_seasons_are_opposite_and_stronger_on_land(earth):
    _, _, _, T, _, land = earth
    n, s = land & (LAT > .5), land & (LAT < -.5)
    north, south = np.array([[mean(t, h) for t in T] for h in (n, s)])
    assert 10 < np.argmax(north) < 26 and (np.argmax(south) > 34 or np.argmax(south) < 4)
    swing = T.max(0) - T.min(0)
    mid = (abs(LAT) > .5) & (abs(LAT) < 1.1)
    assert mean(swing, mid & land) > 1.5 * mean(swing, mid & ~land)


def test_subtropics_are_drier_than_the_rain_belt(earth):
    _, _, _, _, R, land = earth
    r = R.sum(0)
    belt, sub = mean(r, abs(LAT) < .2), mean(r, (abs(LAT) > .35) & (abs(LAT) < .65))
    assert belt > 1.8 * sub


def test_lee_of_a_range_is_dry():
    """A wall of mountains across the westerlies: rain falls on the side the wind comes from."""
    w = grown()
    lon = np.asarray(G.lon)
    h = np.full(CFG.n_cells, -3000.0)
    h[(abs(lon) < 1.1) & (abs(LAT) < 1.1)] = 100
    flat = h.copy()
    h[(abs(lon) < .13) & (abs(LAT) < 1.1)] = 4000
    out = []
    for height in (flat, h):
        v = w.replace(land=w.land.replace(height=jnp.asarray(height, jnp.float32), down=jnp.arange(CFG.n_cells, dtype=jnp.int32)))
        v, (_, _, R, _) = _run(_run(v, 52)[0], 52)
        out.append(np.asarray(R).sum(0))
    band = (LAT > .60) & (LAT < .95)
    west, east = band & (lon > -.6) & (lon < -.15), band & (lon > .15) & (lon < .6)
    ratio = [mean(r, east) / mean(r, west) for r in out]
    assert ratio[1] < .8 * ratio[0], ratio


def test_long_years_swing_much_harder():
    a, b = grown(), grown(year_scale=20)
    span = []
    for w, n in ((a, 52), (b, 1040)):
        T = np.asarray(_run(w, n)[1][1])
        land = np.asarray(w.land.height) > 0
        span.append(mean(T.max(0) - T.min(0), land))
    assert span[1] > 1.8 * span[0], span


def test_a_century_brings_no_drift_and_no_spam():
    w = w0 = grown()
    decades, told = [], 0
    for _ in range(10):
        w, (g, _, _, ev) = _run(w, 520)
        decades.append(g.mean(0))
        told += (ev.kind > 0).sum()
    first, last = decades[0], decades[-1]
    assert np.isfinite(decades).all()
    assert abs(first[0] - last[0]) < 3 and abs(first[1] / last[1] - 1) < .2 and abs(first[2] - last[2]) < .06
    assert 5 < told < 600                                           # under six a year on an empty world
    land = np.asarray(w.land.height) > 0                            # the land began near its own balance
    for part, f, most in (("life", "forest", .09), ("life", "game", .08), ("land", "soil", .05)):
        assert abs(mean(getattr(getattr(w0, part), f), land) - mean(getattr(getattr(w, part), f), land)) < most, f
    for x in jax.tree.leaves((w.land, w.sky, w.water, w.life)):
        assert np.isfinite(np.asarray(x)).all()


def test_rivers_deliver_every_drop():
    w = grown()
    land = w.land.height > 0
    local = jnp.where(land, jnp.asarray(np.random.RandomState(0).uniform(0, 3, CFG.n_cells), jnp.float32), 0)
    q = np.asarray(water.gather_rivers(local, w.land.down, land, CFG.n_face), np.float64)
    down, L = np.asarray(w.land.down), np.asarray(land)
    ends = ~L | (down == np.arange(CFG.n_cells))
    assert abs(q[ends].sum() / np.asarray(local, np.float64).sum() - 1) < 1e-3
    # every cell carries at least what the cells above it bring
    up = np.bincount(down[L & ~ends], q[L & ~ends], CFG.n_cells) + np.asarray(local)
    np.testing.assert_allclose(q, up, rtol=1e-3, atol=2e-2)


def test_soil_water_budget_closes():
    r = np.random.RandomState(1)
    u = lambda a, b: jnp.asarray(r.uniform(a, b, 500), jnp.float32)
    rain, snow, moist, soil = u(0, 120), u(0, 3000), u(0, 1), u(0, 1)
    b = water.ground(u(-30, 40), rain, snow, moist, soil, u(0, 1), u(0, 20), jnp.ones(500, bool))
    cap = water.capacity(soil)
    left = b["et"] + b["runoff"] + (b["snow"] - snow) + (b["moist"] - moist) * cap
    np.testing.assert_allclose(np.asarray(rain), np.asarray(left), atol=.02)
    assert all(float(b[k].min()) >= -1e-4 for k in ("et", "runoff", "snow", "moist"))


def test_rain_returns_what_the_sea_and_land_gave():
    w = grown()
    w2, x = jax.jit(lambda w: nature._climate(w, CFG, jnp.float32(3)))(w)
    assert abs(mean(w2.sky.rain, 1.0) / mean(x["evap"], 1.0) - 1) < 1e-3


def test_frozen_rivers_do_not_turn_wheels():
    s = lambda ice: float(water.river_speed(jnp.float32([50.]), jnp.float32([100., 60.])[:1], jnp.int32([0]), jnp.float32([5.]), jnp.float32([ice]), 9.8)[0])
    assert s(1.0) == 0 and s(0.0) > .3


def test_quake_sizes_have_a_heavy_tail_and_shake_the_ground():
    # built once by hand: no weather needed
    cfg = TIERS["small"]
    w = rough_planet(cfg, 1, **EARTH)
    C = cfg.n_cells

    @jax.jit
    def many(s):
        def f(s, _):
            s, broke, lab, _, _ = hazard.crust(w, s, 8, cfg)
            return s, jnp.sort(hazard.segcount(lab, C, broke))[-6:]
        return jax.lax.scan(f, s, None, length=1800)
    s = nature._strain(w, cfg)
    s, n = many(s)
    n = np.asarray(n).ravel()
    n = n[n > 0]
    assert len(n) > 100 and n.max() >= 10 * np.median(n)             # most are small, a few run a long way
    counts = [(n >= k).sum() for k in (1, 8, 30)]
    assert counts[0] > counts[1] > counts[2] > 3
    fault = int(np.argmax(np.asarray(hazard.crust(w, s, 0, cfg)[3])))
    a = w.replace(land=w.land.replace(stress=jnp.asarray(hazard.blob(fault, 40., cfg) * .9)))
    b = w.replace(land=w.land.replace(stress=jnp.zeros(cfg.n_cells)))
    i = np.asarray(nature.quake_intensity(a, b))
    g = make_grid(cfg.n_face)
    km = 300 * np.linalg.norm(g.xyz - g.xyz[fault], axis=1)
    assert i[fault] > .6 and i[km > 150].max() < .1 and np.asarray(nature.quake_intensity(b, b)).max() == 0


def test_ash_from_a_great_eruption_cools_the_planet():
    w = grown()
    foul = w.replace(sky=w.sky.replace(ash=w.sky.ash + .35))
    a, b = (np.asarray(_run(v, 52)[1][0])[:, 0] for v in (w, foul))
    assert -9 < (b - a)[20:52].mean() < -1.0


def _village(w, cell, pop, **labour):
    s = w.sites
    lab = s.labour
    for k, v in labour.items():
        lab = lab.at[0, J[k]].set(v)
    return w.replace(sites=s.replace(alive=s.alive.at[0].set(True), cell=s.cell.at[0].set(cell), uid=s.uid.at[0].set(7), pop=s.pop.at[0].set(pop),
                                     house=s.house.at[0].set(pop), fed=s.fed.at[0].set(1.), labour=lab))


def test_people_change_the_land_and_it_recovers():
    w = grown()
    cell = int(np.argmax(np.asarray(w.life.forest * (w.land.height > 5) * w.life.game)))
    a = _run(w, 520)[0]
    hunted = _run(_village(w, cell, 3000, forage=1500.), 520)[0]
    cut = _run(_village(w, cell, 40000, wood=30000.), 520)[0]
    assert hunted.life.game[cell] < .5 * a.life.game[cell]
    assert cut.life.forest[cell] < .9 * a.life.forest[cell]
    left = hunted.replace(sites=w.sites)
    assert _run(left, 1040)[0].life.game[cell] > 1.5 * hunted.life.game[cell]


def test_crops_ripen_in_season_and_die_of_cold():
    x = jnp.zeros(1)
    c = x
    grow = lambda c, T, moist: life.crop(c, x + .2, x + .8, jnp.float32([1.0 if T > 5 else 0.0]), x + moist, x, x, x, x + T, x)
    for _ in range(18):
        c = grow(c, 22., .5)
    assert c[0] == 1
    assert grow(c, -6., .5)[0] < .4
    dry = x
    for _ in range(18):
        dry = grow(dry, 22., .05)
    assert dry[0] < .1


def test_lifted_water_saves_a_dry_field_and_leaves_less_downstream():
    w = grown()
    land, down = np.asarray(w.land.height) > 0, np.asarray(w.land.down)
    inland = land[down] & land & (down != np.arange(CFG.n_cells))
    cell = int(np.argmax(np.asarray((w.water.flow > 5) * (w.water.flow < 80) * (w.sky.temp > 12)) * inland * (2 - np.asarray(w.water.moist))))
    v = _village(w, cell, 200, farm=60.)
    v = v.replace(life=v.life.replace(farm=v.life.farm.at[cell].set(.3), crop=v.life.crop * 0), water=v.water.replace(moist=jnp.where(land, .06, 1.)))
    pump = v.replace(sites=v.sites.replace(output=v.sites.output.at[0, E["lift"]].set(8000.)))
    a, b = _week(v), _week(pump)
    river, lake = water.lifted(pump, G, CFG.n_cells)
    m3 = float(river.sum() + lake.sum())
    assert m3 > 1e5 and float(water.lifted(v, G, CFG.n_cells)[0].sum()) == 0
    assert m3 < 1.001 * 8000 * 250 and float(river[cell]) <= .5 * float(v.water.flow[cell]) * water.WEEK_S
    assert b.life.crop[cell] > 1.5 * a.life.crop[cell]
    # the river below is poorer by exactly that much (its flow follows with a lag of .55), and the soil above richer
    lost = float(a.water.flow[down[cell]] - b.water.flow[down[cell]]) * water.WEEK_S / .55
    assert abs(lost / float(river.sum()) - 1) < .05
    gained = float((b.water.moist - a.water.moist)[cell] * water.capacity(v.land.soil[cell])) * AREA[cell] * 1e3
    assert abs(gained / m3 - 1) < .05


def test_filthy_crowded_towns_fall_ill_more_often():
    w = grown()
    warm = int(np.argmax(np.asarray((w.sky.temp > 20) * w.water.moist * (w.land.height > 5))))
    v = _village(w, warm, 1500)
    s = v.sites
    n = 32                                                          # the same town many times, half of them filthy
    s = s.replace(alive=s.alive.at[:n].set(True), cell=s.cell.at[:n].set(warm), pop=s.pop.at[:n].set(1500),
                  house=s.house.at[:n].set(1500.), fed=s.fed.at[:n].set(1.), uid=s.uid.at[:n].set(jnp.arange(n)))
    v = v.replace(sites=s)

    @jax.jit
    def sick(dirt):
        def f(p, t):
            q = life.sickness(v.replace(life=v.life.replace(plague=p)), CFG, v.sky.temp, v.water.moist, v.life.dirt + dirt, v.water.lake, 5, t)[0]
            return q, q[:n].mean()
        return jax.lax.scan(f, v.life.plague, jnp.arange(1500.))[1].mean()
    assert sick(.6) > 1.5 * sick(0.) and sick(.6) < .6


def test_same_key_same_world_and_ranges_hold():
    w = grown(year_scale=8, uv=.8)
    a, b = _run(w, 104)[0], _run(w, 104)[0]
    for x, y in zip(*(jax.tree.leaves(v.replace(key=0)) for v in (a, b))):
        assert (np.asarray(x) == np.asarray(y)).all()
    for name, x in [(k, getattr(a.sky, k)) for k in ("ice", "uv", "ash")] + [("moist", a.water.moist)] + \
                   [(k, getattr(a.life, k)) for k in ("forest", "game", "farm", "crop", "dirt", "plague")] + [("stress", a.land.stress), ("soil", a.land.soil)]:
        assert 0 <= float(x.min()) and float(x.max()) <= 1, name
    assert float(a.sky.uv.max()) > .3


def test_coarse_and_fine_atmosphere_maps():
    for n in (16, 48, 96):
        al = air.aloft(n)
        g, c = make_grid(n), make_grid(air.air_n(n))
        x = jnp.asarray(c.xyz[:, 0] * c.xyz[:, 2] + c.xyz[:, 1])
        want = g.xyz[:, 0] * g.xyz[:, 2] + g.xyz[:, 1]
        assert abs(np.asarray(air.fine(x, al)) - want).max() < .03
        assert (np.asarray(air.around(jnp.asarray(want), n)) == want[g.nbr]).all()


def test_neighbours_are_the_same_whichever_way_they_are_read():
    n = 8
    x = jnp.asarray(np.random.default_rng(1).normal(size=6 * n * n).astype(np.float32))
    want = np.asarray(x)[np.asarray(make_grid(n).nbr)]
    np.testing.assert_array_equal(np.stack([np.asarray(b).reshape(-1) for b in air.beside(x, n)], 1), want)
    np.testing.assert_array_equal(air.around(x, n), want)


def test_shaking_from_events_fades_with_distance_and_size():
    w = grown()
    near = np.argsort(np.linalg.norm(G.xyz - G.xyz[100], axis=1))
    cells = jnp.asarray([100, near[40], near[600]], jnp.int32)
    q = lambda mag: np.asarray(nature.shaking(w.replace(ev=nature.events.emit(nature.events.clear(w.ev), EV["quake"], 100, -1, -1, mag, True)), cells))
    big, small = q(.8), q(.3)
    assert big[0] > big[1] > big[2] and big[0] > .7 and big[2] < .05 and small[1] < big[1]
    assert np.asarray(nature.shaking(w.replace(ev=nature.events.clear(w.ev)), cells)).max() == 0


def test_a_dry_spell_is_really_dry():
    """The spell named in a drought event must be the thing that keeps the rain away."""
    w = grown()
    _, (_, _, R, _) = _run(w, 520)
    al = air.aloft(CFG.n_face)
    spell = np.asarray(jax.vmap(lambda t: air.fine(nature._odd_years(w.key, t, al)[1], al))(jnp.arange(520.)))
    R, land = np.asarray(R), np.asarray(w.land.height) > 0
    usual = np.stack([R[i::52].mean(0) for i in range(52)])[np.arange(520) % 52]
    dry, wet = (R[m & land].sum() / usual[m & land].sum() for m in (spell < -1.2, spell > 1.2))
    assert dry < .7 and wet > 1.3


@pytest.mark.parametrize("kw", [dict(ecc=.5, year_scale=20, tilt=60), dict(sun=.7, day_hours=200), dict(sun=1.4, air=4., gravity=3),
                                dict(water=0., air=.3, gravity=20), dict(water=1., tectonics=1), dict(year_scale=.2, day_hours=6, uv=1)])
def test_harsh_causes_stay_in_range(kw):
    w, _ = _run(grown(**kw), 104)
    unit = [w.sky.ice, w.sky.uv, w.sky.ash, w.water.moist, w.land.stress, w.land.soil, *jax.tree.leaves(w.life)]
    for x in map(np.asarray, unit):
        assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    for x in map(np.asarray, (w.sky.rain, w.sky.snow, w.sky.wind, w.water.flow, w.water.speed, w.water.lake)):
        assert np.isfinite(x).all() and x.min() >= 0
    assert -170 < float(w.sky.temp.min()) and float(w.sky.temp.max()) < 96


def _crowded(w):
    """Every site row in use, on land, some sharing a cell, with absurd amounts of labour and machine work."""
    n = CFG.max_sites
    c = jnp.asarray(np.random.RandomState(3).choice(np.flatnonzero(np.asarray(w.land.height) > 0), n), jnp.int32).at[1].set(0).at[0].set(0)
    s = w.sites
    s = s.replace(alive=s.alive | True, cell=c, uid=jnp.arange(n), pop=s.pop * 0 + 20000, house=s.house + 1., labour=s.labour + 2e4, output=s.output + 1e7,
                  link=s.link.at[:, 0].set(jnp.roll(jnp.arange(n), 1)), traded=s.traded + 50)
    return w.replace(sites=s, life=w.life.replace(farm=w.life.farm.at[c].set(.5), plague=w.life.plague.at[0].set(1.)))


def test_shapes_types_full_tables_and_owned_fields():
    w = _crowded(grown())
    full = w.replace(ev=w.ev.replace(n=jnp.int32(16), kind=w.ev.kind + 3))
    out = _week(full, keep_events=True)
    sig = lambda w: [(x.shape, x.dtype) for x in jax.tree.leaves(w)]
    assert jax.tree.structure(out) == jax.tree.structure(w) and sig(out) == sig(w)
    assert int(out.ev.n) == 16 and (np.asarray(out.ev.kind) == 3).all()     # a full table keeps what it had
    same = lambda a, b: all((np.asarray(x) == np.asarray(y)).all() for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))
    for part in ("causes", "road", "mats", "lib", "ppl", "sites", "learn", "next_uid"):
        assert same(getattr(out, part), getattr(w, part)), part
    for f in ("plate", "ore", "down"):
        assert same(getattr(out.land, f), getattr(w.land, f)), f
    v, _ = _run(w, 104)
    for x in jax.tree.leaves((v.land, v.sky, v.water, v.life)):
        x = np.asarray(x)
        assert np.isfinite(x).all()
    assert float(v.life.plague.max()) <= 1 and float(v.water.flow.min()) >= 0


def test_a_strained_point_goes_off_at_once():
    w = grown().replace(step=jnp.int32(5))                          # not a week the crust is looked at
    slip = np.asarray(hazard.crust(w, w.land.stress, 0, CFG)[3])
    c = int(np.argmax(slip * (np.asarray(w.land.height) > 0)))
    near = np.asarray(hazard.blob(c, 90., CFG)) > 0
    hard = np.asarray(hazard.strength_of(w.causes.seed, CFG.n_cells))
    s = np.where(near, hard - .04, np.asarray(w.land.stress)); s[c] = 1
    v = _week(_village(w, c, 500).replace(land=w.land.replace(stress=jnp.asarray(s, jnp.float32))))
    k = np.asarray(v.ev.kind)
    assert (k == EV["quake"]).any() and int(v.ev.cell[int(np.argmax(k == EV["quake"]))]) == c
    assert float(v.land.stress[c]) < .7 and float(nature.quake_intensity(w.replace(land=w.land.replace(stress=jnp.asarray(s, jnp.float32))), v)[c]) > .5


def test_reach_of_people_is_the_same_on_every_map():
    seen = []
    for n in (48, 96, 256):
        cfg = dataclasses.replace(CFG, n_face=n)
        g = make_grid(n)
        w = empty_world(cfg, jax.random.key(0))
        x0 = g.xyz[locate(np.array([.9, .3, .3]) / np.linalg.norm([.9, .3, .3]), n)]
        w = w.replace(sites=w.sites.replace(alive=w.sites.alive.at[0].set(True), cell=w.sites.cell.at[0].set(int(locate(x0, n)))))
        x = np.asarray(life.workers_near(w, cfg, jnp.zeros(CFG.max_sites).at[0].set(100.)), np.float64) * np.asarray(g.area)
        km = 300 * np.linalg.norm(g.xyz - x0, axis=1)
        assert abs(x.sum() - 100) < 3
        seen.append(((x * km ** 2).sum() / x.sum()) ** .5)
    assert max(seen) < 1.35 * min(seen) and 5 < min(seen) and max(seen) < 14, seen


def test_trees_lost_are_the_wood_people_get():
    """Taken from where trees stand, within a walk of the town, and by the same sum as economy hands the wood out by."""
    from kindling.economy import make, needs
    w = grown()
    g = make_grid(CFG.n_face)
    cell = int(np.argmax(np.asarray(w.life.forest * (w.land.height > 5) * (np.asarray(w.land.height)[g.nbr] < 0).any(1))))      # a wooded coast
    w = _village(w, cell, 60, wood=20., work=5.)
    s = w.sites.replace(stock=w.sites.stock.at[0, 5].set(3.).at[0, 0].set(4.), output=w.sites.output.at[0, E["cut"]].set(30.))
    w = w.replace(sites=s)
    got = np.asarray(make.timber(w, needs.look(w, CFG, jax.tree.map(jnp.asarray, g)), s.output, g))
    took = life.wood_taken(w)
    assert np.allclose(took, got, rtol=1e-4) and got[0] > 5
    rate = life.felled(w, CFG, took)
    lost = np.asarray(jnp.minimum(rate / life.WOOD_PER_KM2, 1) * w.life.forest, np.float64) * life.WOOD_PER_KM2 * g.area
    assert abs(lost.sum() / got.sum() - 1) < .01 and (lost[np.asarray(w.land.height) <= 0] == 0).all()


def test_a_longer_year_warms_more_of_the_sea():
    year = lambda k: float(nature.sea_cap(grown().causes.replace(year_scale=jnp.float32(k))))
    assert year(1) == nature.SEA_CAP and abs(year(16) / year(1) - 4) < 1e-3
