import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kindling import planet
from kindling.core.config import TIERS, Cfg
from kindling.core.grid import make_grid
from kindling.core.state import empty_world
from kindling.planet import rivers
from kindling.planet.causes import LIMITS

CFG = dataclasses.replace(TIERS["small"], n_face=16, max_people=8, max_sites=2, max_designs=2)
G = make_grid(CFG.n_face)
SEEDS = range(1, 9)


def make(seed, cfg=CFG, **over):
    w = empty_world(cfg, planet.planet_key(seed)).replace(causes=planet.causes_from_seed(seed, **over))
    return jax.device_get(planet.init(w, cfg, make_grid(cfg.n_face)))


@pytest.fixture(scope="module")
def worlds():
    return [make(s) for s in SEEDS]


def test_causes_stay_in_range_and_vary():
    c = jax.vmap(planet.causes_from_seed)(jnp.arange(2000))
    for k, (lo, hi) in LIMITS.items():
        v = np.asarray(getattr(c, k))
        assert np.isfinite(v).all() and v.min() >= lo and v.max() <= hi
        assert np.quantile(v, .95) - np.quantile(v, .05) > (0.12 if k == "sun" else .3) * (hi - lo) * (1 if k != "ecc" else .4), k
    assert (np.asarray(c.year_scale) > 10).mean() > .05
    heavy = np.asarray(c.gravity) > 12
    assert np.asarray(c.air)[heavy].mean() > np.asarray(c.air)[~heavy].mean()
    assert float(planet.causes_from_seed(3, tilt=99).tilt) == 60
    with pytest.raises(TypeError):
        planet.causes_from_seed(3, tillt=9)


def test_fields_are_sane_and_sea_share_is_met(worlds):
    for w in worlds:
        l = w.land
        for f in dataclasses.fields(l):
            assert np.isfinite(getattr(l, f.name)).all(), f.name
        sea = G.area[l.height < 0].sum() / G.area.sum()
        assert abs(sea - w.causes.water) < .02
        assert (np.abs(l.height) > 0).all()
        assert l.stress.min() >= 0 and l.stress.max() <= 1 and l.soil.min() >= 0 and l.soil.max() <= 1
        assert (l.ore >= 0).all() and (l.ore[l.height < 0] == 0).all()
        assert l.plate.min() >= 0 and l.plate.max() < 256
        assert 300 < l.height.max() < 20000


def test_rivers_fall_to_sinks_without_loops(worlds):
    me = np.arange(CFG.n_cells)
    for w in worlds:
        d, h = w.land.down, w.land.height
        land = h >= 0
        move = d != me
        assert (d[~land] == me[~land]).all()
        assert (G.nbr[move] == d[move][:, None]).any(1).all()
        assert (h[move] > h[d[move]]).all()            # strictly downhill, so no loops are possible
        assert (land & ~move).sum() <= .01 * land.sum() + 6
        up = np.asarray(planet.accumulate(jnp.asarray(d), G.area))
        ends = ~move
        assert np.isclose(up[ends].sum(), G.area.sum(), rtol=1e-4)
    s = [jax.device_get(planet.summarize(w.causes, w.land, G)) for w in worlds]
    assert np.median([x["river_km"] for x in s]) > 250


def test_accumulate_matches_walking_the_rivers(worlds):
    d = worlds[0].land.down
    want = np.zeros(CFG.n_cells)
    for c in range(CFG.n_cells):
        i = c
        while True:
            want[i] += 1
            if d[i] == i:
                break
            i = d[i]
    got = np.asarray(planet.accumulate(jnp.asarray(d), jnp.ones(CFG.n_cells)))
    assert np.allclose(got, want, atol=.01)


def test_same_seed_same_planet_and_same_shape_when_larger():
    a, b = make(5), make(5)
    assert all(np.array_equal(getattr(a.land, f.name), getattr(b.land, f.name)) for f in dataclasses.fields(a.land))
    big = make(5, dataclasses.replace(CFG, n_face=32))
    h = big.land.height.reshape(6, 16, 2, 16, 2).mean((2, 4)).reshape(-1)
    assert np.mean((h >= 0) == (a.land.height >= 0)) > .88
    assert np.mean(big.land.plate.reshape(6, 32, 32)[:, ::2, ::2].reshape(-1) == a.land.plate) > .85
    assert .5 < big.land.ore.sum() / a.land.ore.sum() < 2


def test_no_seam_at_cube_edges(worlds):
    n = CFG.n_face
    face = np.arange(CFG.n_cells) // (n * n)
    cross = face[G.nbr] != face[:, None]
    for w in worlds:
        step = np.abs(w.land.height[:, None] - w.land.height[G.nbr])
        assert step[cross].mean() < 1.35 * step[~cross].mean()


def test_gravity_flattens_and_plates_make_mountains_and_stress():
    light, heavy = make(11, gravity=5), make(11, gravity=15)
    r = light.land.height.max() / heavy.land.height.max()
    assert 2 < r < 4.5
    quiet, wild = make(12, tectonics=.02), make(12, tectonics=1)
    assert wild.land.stress.mean() > 3 * quiet.land.stress.mean()
    assert wild.land.height.max() > quiet.land.height.max()
    p = wild.land.plate
    border = (p[G.nbr] != p[:, None]).any(1)
    assert wild.land.stress[border].mean() > 2.5 * wild.land.stress[~border].mean()


def test_ores_have_homes_and_metal_scales_them(worlds):
    missing = np.array([(w.land.ore.sum(0) < 1).sum() for w in worlds])
    assert missing.max() >= 1 and missing.max() < 9
    for w in worlds:
        assert w.land.ore[:, 0].sum() > 0
        share = (w.land.ore > 0).sum(0) / (w.land.height >= 0).sum()
        assert np.median(share[1:]) < .35               # most minerals are absent from most ground
    assert sorted(np.asarray(planet.mineral_habits(worlds[0]))) == list(range(12))
    from kindling.materials import rocks
    assert set(rocks.KINDS) == set(planet.ore.LIKES)        # every kind of mineral knows where it belongs
    at_home = []
    for w in worlds:
        kinds = np.asarray(rocks.roll_minerals(w.key, w.causes)[1])
        hab = np.asarray(planet.mineral_habits(w))
        at_home += [planet.HABIT_NAMES[h] == "buried swamp" for k, h in zip(kinds, hab) if rocks.KINDS[k] == "black burnable"]
    assert np.mean(at_home) >= .5
    poor, rich = make(4, metal=.05), make(4, metal=.95)
    assert rich.land.ore[:, 1:].sum() > 1.3 * poor.land.ore[:, 1:].sum()


def test_head_start_does_not_change_the_answer(worlds):
    w = worlds[1]
    h = jnp.asarray(w.land.height) + 40 * jnp.asarray(np.random.default_rng(0).normal(size=CFG.n_cells), jnp.float32) * (w.land.height > 0)
    tilt = rivers._tilt(CFG.n_cells)
    cold = rivers.fill(h, h < 0, G, tilt)
    warm = rivers.fill(h, h < 0, G, tilt, jnp.asarray(w.land.down))
    assert np.abs(np.asarray(cold - warm)).max() < .01


def test_reroute_after_digging_and_raising(worlds):
    w = worlds[2]
    same = planet.reroute(jax.tree.map(jnp.asarray, w.land), G)
    assert np.mean(np.asarray(same.down) == w.land.down) > .97
    h = w.land.height.copy()
    up = np.asarray(planet.accumulate(jnp.asarray(w.land.down), G.area)) * (h >= 0)
    dam = int(np.argmax(np.where(w.land.down != np.arange(len(h)), up, 0)))
    h[dam] += 3000
    new = jax.device_get(planet.reroute(w.land.replace(height=jnp.asarray(h)), G))
    assert new.down[dam] != dam
    path, c = set(), dam
    while new.down[c] != c:
        assert c not in path
        path.add(c)
        c = int(new.down[c])
    assert (np.asarray(rivers.accumulate(jnp.asarray(new.down), G.area))[dam]) < up[dam]
    # a dry world with no sea at all still drains somewhere
    dry = jax.device_get(planet.reroute(w.land.replace(height=jnp.abs(jnp.asarray(h)) + 1), G))
    assert (dry.down == np.arange(len(h))).sum() < .02 * len(h)


def test_drafts_match_the_real_planet_and_read_well():
    d = planet.drafts(jax.random.PRNGKey(0), 6, CFG)
    assert (np.diff(d["score"]) <= 0).all() and ((0 <= d["score"]) & (d["score"] <= 1)).all()
    w = make(int(d["seed"][0]))
    assert np.mean((w.land.height >= 0) == (d["height"][0] >= 0)) > .99
    for t in d["text"]:
        assert t[0].isupper() and t.endswith(".") and 40 < len(t) < 420 and t.count(".") == 1
    assert len(set(d["text"])) == 6
