import functools
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kindling import nature
from kindling.core.config import TIERS
from kindling.core.grid import make_grid
from kindling.core.names import E, EV, J
from kindling.nature import air, hazard, life, water
from kindling.nature.testworld import rough_planet

CFG = TIERS["test"]
G = make_grid(CFG.n_face)
AREA, LAT = np.asarray(G.area, np.float64), np.asarray(G.lat)
EARTH = dict(water=.65, sun=1.0, tilt=23, ecc=.02, year_scale=1, day_hours=24, air=1.2, gravity=9.8, tectonics=.4)

_init = jax.jit(nature.init, static_argnums=1)


def _run(w, weeks):
    """Weekly global figures and maps. Runs in 52-week pieces so it is compiled only once."""
    out = []
    for _ in range(weeks // 52):
        w, y = _year(w)
        out.append(jax.tree.map(np.asarray, y))
    return w, jax.tree.map(lambda *x: np.concatenate(x), *out)


@jax.jit
def _year(w):
    def f(w, _):
        w = nature.step(w.replace(ev=nature.events.clear(w.ev)), CFG, G, jax.random.fold_in(w.key, w.step))
        mean = lambda x: (x * G.area).sum() / G.area.sum()
        land = w.land.height > 0
        g = jnp.array([mean(w.sky.temp), mean(w.sky.rain), mean(w.life.forest), mean(w.sky.snow), mean(w.water.moist * land), mean(w.land.soil)])
        return w.replace(step=w.step + 1), (g, w.sky.temp, w.sky.rain, w.ev)
    return jax.lax.scan(f, w, None, length=52)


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
    w = grown()
    decades, told = [], 0
    for _ in range(10):
        w, (g, _, _, ev) = _run(w, 520)
        decades.append(g.mean(0))
        told += (ev.kind > 0).sum()
    first, last = decades[0], decades[-1]
    assert np.isfinite(decades).all()
    assert abs(first[0] - last[0]) < 3 and abs(first[1] / last[1] - 1) < .2 and abs(first[2] - last[2]) < .06
    assert 5 < told < 600                                           # under six a year on an empty world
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
    slip, _ = hazard.faults(w, cfg)
    hard = hazard.strength_of(w.causes.seed, cfg.n_cells)
    rate = hazard.load_rate(slip, .4)

    @jax.jit
    def many(s):
        def f(s, _):
            s, broke, lab = hazard.slip_all(jnp.clip(s + rate * 8, 0, 1), slip, hard, cfg)
            return s, jnp.sort(hazard.segcount(lab, cfg.n_cells, broke))[-6:]
        return jax.lax.scan(f, s, None, length=3000)
    s = nature._strain(w, cfg)
    s, n = many(s)
    n = np.asarray(n).ravel()
    n = n[n > 0]
    assert len(n) > 100 and n.max() >= 12 * np.median(n)             # most are small, a few run a long way
    counts = [(n >= k).sum() for k in (1, 8, 30)]
    assert counts[0] > counts[1] > counts[2] > 3
    fault = int(np.argmax(np.asarray(slip)))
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


def test_lifted_water_saves_a_dry_field():
    w = grown()
    cell = int(np.argmax(np.asarray((w.land.height > 5) * (w.water.flow > 20) * (w.sky.temp > 15))))
    v = _village(w, cell, 200, farm=60.)
    v = v.replace(life=v.life.replace(farm=v.life.farm.at[cell].set(.01)), water=v.water.replace(moist=v.water.moist * 0 + .03),
                  sky=v.sky.replace(temp=v.sky.temp * 0 + 22))
    x = dict(land=v.land.height > 0, tilt=jnp.zeros((CFG.n_cells, 3)), light=jnp.ones(CFG.n_cells), pit=jnp.zeros(CFG.n_cells, bool),
             suit=v.life.forest, runoff=v.life.crop, over=v.life.crop)
    field = lambda v: float(nature._living(v, x, CFG)[0].life.crop[cell])
    pump = v.replace(sites=v.sites.replace(output=v.sites.output.at[0, E["lift"]].set(2000.)))
    assert field(pump) > 5 * field(v) + .02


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


def test_shaking_from_events_fades_with_distance_and_size():
    w = grown()
    near = np.argsort(np.linalg.norm(G.xyz - G.xyz[100], axis=1))
    cells = jnp.asarray([100, near[40], near[600]], jnp.int32)
    q = lambda mag: np.asarray(nature.shaking(w.replace(ev=nature.events.emit(nature.events.clear(w.ev), EV["quake"], 100, -1, -1, mag, True)), cells))
    big, small = q(.8), q(.3)
    assert big[0] > big[1] > big[2] and big[0] > .7 and big[2] < .05 and small[1] < big[1]
    assert np.asarray(nature.shaking(w.replace(ev=nature.events.clear(w.ev)), cells)).max() == 0
