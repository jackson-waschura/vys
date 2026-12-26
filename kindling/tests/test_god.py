import json
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kindling import god
from kindling.core import know
from kindling.core.config import RADIUS_KM, Cfg
from kindling.core.grid import make_grid
from kindling.core.names import EVENTS, J, T
from kindling.core.state import empty_profile, empty_world
from kindling.god import BadAction, ground, impact

CFG = Cfg(16, 512, 24, 16, 32, 4)
G = make_grid(CFG.n_face)
C, Q, S = CFG.n_cells, CFG.max_people, CFG.max_sites
AREA = np.asarray(G.area, np.float64)


def make_world(seed=0):
    """Two continents, eight settlements of twenty people led by their first member. Nothing from sibling packages."""
    w = empty_world(CFG, jax.random.PRNGKey(seed))
    r = np.random.RandomState(seed)
    v = r.normal(size=(24, 3))
    f = r.uniform(1.5, 7, 24)
    h = (np.sin(G.xyz @ v.T * f / 2 + r.uniform(0, 6, 24)) / f).sum(1)
    h = (h - np.quantile(h, .55)) * 1500
    h = np.where(np.abs(h) < 5, 5, h).astype(np.float32)
    land = h > 0
    cells = []
    for c in r.permutation(np.flatnonzero(land & (h < 900))):
        if all(np.arccos(np.clip(G.xyz[c] @ G.xyz[d], -1, 1)) * RADIUS_KM > 70 for d in cells):
            cells.append(c)
        if len(cells) == 8:
            break
    n = len(cells)
    site = np.where(np.arange(Q) < n * 20, np.arange(Q) // 20, -1)
    alive = site >= 0
    uid = np.where(alive, 1000 + np.arange(Q), -1)
    boss = np.where(alive & (np.arange(Q) % 20 > 0), site * 20, -1)
    on = np.arange(S) < n
    i, x = lambda a: jnp.array(a, jnp.int32), lambda a: jnp.array(a, jnp.float32)
    w = w.replace(
        step=jnp.int32(260), next_uid=jnp.int32(5000), next_site_uid=jnp.int32(40),
        land=w.land.replace(height=x(h), soil=x(land * .5), ore=x(np.where(land[:, None], r.uniform(0, 60, (C, 12)), 0)),
                            stress=x(land * .2), plate=i(np.argmax(G.xyz @ r.normal(size=(3, 6)), 1))),
        sky=w.sky.replace(temp=x(20 - .0065 * np.maximum(h, 0)), snow=x(land * (h > 1500) * 40.)),
        water=w.water.replace(moist=x(np.where(land, .3, 1)), flow=x(land * 20.), speed=x(land * 1.)),
        life=w.life.replace(forest=x(land * .7), game=x(np.full(C, .4)), farm=x(land * .1), crop=x(land * .5), dirt=x(land * .2)),
        mats=w.mats.replace(alive=jnp.arange(48) < 16),
        ppl=w.ppl.replace(alive=jnp.array(alive), uid=i(uid), site=i(site), health=x(alive * .8), leader=i(boss),
                          root=i(np.where(alive, site * 20, np.arange(Q))), rank=i(np.where(alive & (np.arange(Q) % 20 == 0), 19, 0)),
                          trust=x(alive * .6), mum=i(np.where(alive & (np.arange(Q) % 20 > 15), uid - 3, -1)), folk=x(np.where(alive, site / 8, 0))),
        sites=w.sites.replace(alive=jnp.array(on), cell=i(np.where(on, np.resize(cells, S), -1)), uid=i(np.where(on, np.arange(S), -1)),
                              pop=i(on * 20), head=i(np.where(on, np.arange(S) * 20, -1)), house=x(on * 20.),
                              stock=x(on[:, None] * np.full((S, 48), 2.)), machine=i(np.where(on[:, None] & (np.arange(6) < 2), np.arange(6), -1)),
                              count=x(on[:, None] * (np.arange(6) < 2) * 10.)),
        lib=w.lib.replace(alive=jnp.arange(16) < 5, step=i(np.arange(16)), knowers=i(np.arange(16)[::-1])))
    return w.replace(land=w.land.replace(down=jnp.asarray(ground._flood_inward(w.land, G).down)))


W = make_world()
H = np.asarray(W.land.height)
SITES = np.asarray(W.sites.cell)[:8]
PEAK, DEEP = int(np.argmax(H)), int(np.argmin(H))
KM = lambda c: np.arccos(np.clip(np.asarray(G.xyz, np.float64) @ np.asarray(G.xyz[c], np.float64), -1, 1)) * RADIUS_KM


def do(w=W, **a):
    return god.apply(w, CFG, G, a)


def events(w):
    return [EVENTS[k] for k in np.asarray(w.ev.kind)[:int(w.ev.n)]]


def volume(w):
    return (AREA * np.maximum(-np.asarray(w.land.height, np.float64), 0)).sum()


def drains(w):
    """Every cell's water ends in the sea or an inland sink, never in a circle, never out of the sea."""
    d = np.asarray(w.land.down)
    assert ((d == np.arange(C)) | (np.asarray(G.nbr) == d[:, None]).any(1)).all(), "water jumps"
    assert not ground.loops(d)


def sound(w, was=W):
    """What no action may break."""
    for path, x in jax.tree_util.tree_leaves_with_path(w):
        x = np.asarray(x)
        assert not np.issubdtype(x.dtype, np.floating) or np.isfinite(x).all(), path
    assert jax.tree.map(lambda x: (x.shape, x.dtype), w) == jax.tree.map(lambda x: (x.shape, x.dtype), was)
    for x in (w.land.stress, w.land.soil, w.sky.ash, w.sky.ice, w.water.moist, w.life.forest, w.life.game, w.life.farm, w.life.crop,
              w.life.dirt, w.life.plague, w.road, w.ppl.health, w.ppl.trust, w.ppl.skill[:Q - S - 1] * w.ppl.alive[:Q - S - 1, None]):
        assert float(x.min()) >= 0 and float(x.max()) <= 1
    assert float(jnp.abs(w.ppl.temper).max()) <= 1
    for x in (w.land.ore, w.water.lake, w.water.flow, w.sky.snow, w.sites.stock, w.sites.house, w.sites.count):
        assert float(x.min()) >= 0
    p, s = w.ppl, w.sites
    alive, site = np.asarray(p.alive), np.asarray(p.site)
    assert np.array_equal(np.bincount(site[alive], minlength=S), np.asarray(s.pop))
    assert np.asarray(s.alive)[site[alive]].all(), "someone lives nowhere"
    lead = np.asarray(p.leader)[alive]
    assert alive[lead[lead >= 0]].all(), "someone follows the dead"
    h = np.asarray(s.head)
    ok = np.asarray(s.alive) & (h >= 0)
    assert alive[h[ok]].all() and (site[h[ok]] == np.flatnonzero(ok)).all()
    c = np.asarray(s.cell)[np.asarray(s.alive)]
    assert (np.asarray(w.land.height)[c] > 0).all(), "a settlement lies under the sea"
    assert len(set(c.tolist())) == len(c), "two settlements share a cell"
    sea = np.asarray(w.land.height) <= 0
    for x in (w.land.soil, w.life.forest, w.life.farm, w.life.crop, w.sky.snow, w.water.lake, w.road):
        assert not np.asarray(x)[sea].any()
    drains(w)
    assert events(w).count("god_act") == 1
    return w


DESIGN = {"part": [1] * 60 + [0] * 60, "orient": [0] * 120, "mat": [4] * 120}
AT = int(SITES[0])
ALL = [dict(type="raise", cell=AT), dict(type="raise", cell=DEEP, amount=6000, radius_km=200), dict(type="lower", cell=PEAK, amount=3000, radius_km=150),
       dict(type="lower", cell=AT, amount=5000, radius_km=60), dict(type="flood", cell=AT, amount=10), dict(type="river", cell=PEAK),
       dict(type="river", cell=PEAK, to_cell=AT, amount=600), dict(type="fault", cell=AT), dict(type="ore", cell=AT, mineral=3),
       dict(type="ore", cell=AT, mineral=3, amount=-1e6), dict(type="climate", d_temp=-12, tilt=50), dict(type="climate", sea_m=150),
       dict(type="climate", water=.3), dict(type="climate", water=.9), dict(type="drought", cell=AT), dict(type="quake", cell=AT),
       dict(type="eruption", cell=AT, amount=1), dict(type="eruption", cell=DEEP, amount=1), dict(type="meteor", cell=AT),
       dict(type="meteor", cell=DEEP, amount=1500), dict(type="meteor", cell=PEAK, radius_km=80), dict(type="plague", cell=AT),
       dict(type="protect", cell=AT), dict(type="strike", cell=AT), dict(type="strike", uid=1000), dict(type="inspire", cell=AT),
       dict(type="inspire", uid=1003, temper="harsh", amount=-1), dict(type="move", uid=1000, to_cell=PEAK, party=8),
       dict(type="move", uid=1005, to_cell=int(SITES[1]), party=400), dict(type="gift", cell=AT, design=DESIGN)]


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    monkeypatch.setattr(god, "measure", lambda d, mats, causes: empty_profile().replace(ok=jnp.array(True), life=jnp.float32(99)))


@pytest.mark.parametrize("a", ALL, ids=lambda a: "-".join(str(v) for k, v in a.items() if k not in ("cell", "design")))
def test_every_action_is_sound_and_repeats_exactly(a):
    before = jax.tree.map(lambda x: np.array(x), W)
    w = sound(do(**a))
    again = god.apply(jax.tree.map(jnp.array, W), CFG, G, json.loads(json.dumps(god.clean(a, C))))
    assert all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(jax.tree.leaves(w), jax.tree.leaves(again)))
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(W))), "the old world was changed"
    e = np.flatnonzero(np.asarray(w.ev.kind) == EVENTS.index("god_act"))[0]
    assert god.KINDS[int(w.ev.a[e])] == a["type"]
    assert god.describe(god.clean(a, C)).endswith(".")


def test_same_blow_twice_rolls_new_dice():
    a = dict(cell=AT, type="strike", amount=.5)
    one = do(**a)
    two = do(one, **a)
    assert int(W.sites.pop[0]) > int(one.sites.pop[0]) > int(two.sites.pop[0])


def test_ground_falls_off_with_distance_and_the_sea_keeps_its_volume():
    w = do(type="raise", cell=DEEP, amount=6000, radius_km=250)
    d = np.asarray(w.land.height, np.float64) - H
    far = KM(DEEP) > 251
    rise = -d[far].mean()
    assert np.allclose(d[far], -rise, atol=.01) and rise > 5          # filling the sea lifts it everywhere else
    assert abs(volume(w) / volume(W) - 1) < 1e-4
    near = np.argsort(KM(DEEP))[:40]
    assert (np.diff((d + rise)[near][np.argsort(KM(DEEP)[near])]) < 1).all() and d[DEEP] == pytest.approx(6000 - rise, abs=1)
    dry = do(type="lower", cell=PEAK, amount=200, radius_km=60)       # a dent in the mountains does not move the sea
    assert np.array_equal(np.asarray(dry.land.height)[KM(PEAK) > 61], H[KM(PEAK) > 61])


def test_lifting_air_cools_it():
    w = do(type="raise", cell=AT, amount=1000, radius_km=100)
    assert float(w.sky.temp[AT] - W.sky.temp[AT]) == pytest.approx(-6.5, abs=.1)


def catchment(w, c):
    d = np.asarray(w.land.down)
    p = np.arange(C)
    hit = p == c
    for _ in range(200):
        p = d[p]
        hit |= p == c
    return int(hit.sum())


def test_river_reaches_the_sea_and_draws_in_its_valley():
    more = 0
    for at in SITES[:6].tolist():
        w = do(type="river", cell=at, amount=400, radius_km=60)
        c, seen, h, down = at, 0, np.asarray(w.land.height), np.asarray(w.land.down)
        while down[c] != c and seen < C:
            assert h[down[c]] < h[c]
            c, seen = down[c], seen + 1
        assert h[c] <= 0
        more += catchment(w, at) - catchment(W, at)
        assert catchment(w, at) >= catchment(W, at)
    assert more > 0


def test_fault_makes_a_new_plate_with_a_loaded_rim():
    w = do(type="fault", cell=AT, radius_km=120)
    p, q = np.asarray(W.land.plate), np.asarray(w.land.plate)
    assert q[AT] not in p and (q == q[AT]).sum() >= 5 and np.array_equal(p[q != q[AT]], q[q != q[AT]])
    assert float(w.land.stress.max()) > float(W.land.stress.max())


def test_quake_is_a_primed_patch_that_nature_breaks():
    hazard = pytest.importorskip("kindling.nature.hazard")

    def magnitude(w):
        slip, _ = hazard.faults(w, CFG)
        _, broke, lab = hazard.slip_all(w.land.stress, slip, hazard.strength_of(w.causes.seed, C), CFG)
        return float(hazard.magnitude(hazard.biggest(lab, broke, jnp.asarray(G.area), C)[1])) if bool(broke.any()) else 0.
    small, large = (magnitude(do(type="quake", cell=AT, radius_km=r)) for r in (60, 130))
    assert magnitude(W) == 0 and 7.5 < small < large


def test_ore_adds_exactly_what_was_asked_and_takes_no_more_than_there_is():
    tot = lambda w: np.asarray(w.land.ore, np.float64).sum(0)
    w = do(type="ore", cell=AT, mineral=5, amount=2500, radius_km=80)
    d = tot(w) - tot(W)
    assert d[5] == pytest.approx(2500, rel=1e-3) and not np.delete(d, 5).any()
    w = do(type="ore", cell=AT, slot=9, amount=-1e6, radius_km=80)
    assert not np.asarray(w.land.ore)[KM(AT) < 79, 5].any()
    assert do(type="ore", cell=AT, mineral=5, amount=-30).land.ore.sum() == pytest.approx(float(W.land.ore.sum()) - 30, rel=1e-5)


def test_climate():
    w = do(type="climate", water=.75, tilt=99, d_temp=-5)
    assert (AREA * (np.asarray(w.land.height) <= 0)).sum() / AREA.sum() == pytest.approx(.75, abs=.02)
    assert float(w.causes.tilt) == 60 and float(w.causes.sun) == pytest.approx(1 - 5 / 116)
    assert float(w.causes.water) == pytest.approx(.75, abs=.02)


def test_meteor_on_land():
    w = do(type="meteor", cell=AT, amount=1500)
    h = np.asarray(w.land.height)
    ring = np.asarray(G.nbr)[AT]
    assert h[AT] < H[AT] - 100 and (h[ring] > H[ring]).all()
    d = h.astype(np.float64) - H
    d -= np.median(d)                                                  # what fell into the sea lifted it a little
    solid, dug = (AREA * d).sum(), (AREA * np.maximum(-d, 0)).sum()    # rock is moved, not made; a tenth leaves as dust
    assert -.2 * dug < solid <= 0
    assert "meteor" in events(w) and int(w.sites.pop[0]) < 5
    ash = np.asarray(w.sky.ash)
    assert ash.min() > .3 and ash[AT] == ash.max()                     # dust reaches the far side
    assert (np.asarray(w.land.ore)[AT] > .4 * np.asarray(W.land.ore)[AT]).all() and w.land.ore[AT].sum() > 2 * W.land.ore[AT].sum()
    far = int(np.argmax(KM(AT)[SITES]))
    assert int(w.sites.pop[far]) == 20                                 # nobody is touched by the blast on the far side
    small = do(type="meteor", cell=AT, amount=40)
    assert np.abs(np.asarray(small.land.height) - H).max() < 40 and float(small.sky.ash.min()) < .01


def test_meteor_at_sea_sends_a_wave():
    shore = (H > 0) & (H[np.asarray(G.nbr)] <= 0).any(1)
    low = np.flatnonzero(shore & (H < 120))
    c = int(low[np.argmin(KM(DEEP)[low])])
    w0 = W.replace(sites=W.sites.replace(cell=W.sites.cell.at[7].set(c)))
    w = sound(do(w0, type="meteor", cell=DEEP, amount=2500), w0)
    assert "flood" in events(w) and float(w.water.lake[c]) > 1 and int(w.sites.pop[7]) < 20
    inland = H > 1000
    assert not np.asarray(w.water.lake)[inland].any()
    assert float(w.land.soil[c]) < float(W.land.soil[c])               # salt


def test_impact_numbers_are_in_the_published_range():
    r, d = impact.crater(impact.transient(50, 12800, 9.8, impact.CRUST), 9.8)
    assert .4 < r < .9 and .1 < d < .3                                 # Barringer: 1.2 km across, 170 m deep
    r, _ = impact.crater(impact.transient(12000, 20000, 9.8, impact.CRUST), 9.8)
    assert 60 < r < 110                                                # Chicxulub: some 180 km across
    for want in (2., 15., 60.):
        rock = impact.rock_for(want, 20000, 9.8)
        assert impact.crater(impact.transient(rock, 20000, 9.8, impact.CRUST), 9.8)[0] == pytest.approx(want, rel=.01)


def test_drowned_people_flee():
    w = do(type="climate", sea_m=float(H[AT]) + 20)
    rows = np.arange(20)
    alive = np.asarray(w.ppl.alive)[rows]
    gone = (~alive).sum()
    assert gone < 8 and (np.asarray(w.land.height)[np.asarray(w.sites.cell)[np.asarray(w.ppl.site)[rows][alive]]] > 0).all()
    assert "site_abandoned" in events(w)


def test_strike_a_leader():
    w = do(type="strike", uid=1000)
    assert not bool(w.ppl.alive[0]) and int(w.ppl.alive.sum()) == 159 and "leader_dies" in events(w)


def test_inspire_touches_only_the_living_in_reach():
    w = do(type="inspire", cell=AT, radius_km=5, amount=.5)
    d = np.asarray(w.ppl.temper - W.ppl.temper)
    assert np.allclose(d[:20, T["curious"]], .5) and not np.delete(d, T["curious"], 1).any() and not d[20:].any()
    assert float(w.ppl.skill[0, J["invent"]]) > 0 and not np.asarray(w.ppl.skill)[160:].any()


def test_move_founds_or_joins():
    free = np.flatnonzero((H > 0) & (np.min([KM(int(c)) for c in SITES], 0) > 40))[0]
    w = do(type="move", uid=1000, to_cell=int(free), party=5)
    s = int(w.ppl.site[0])
    assert s == 8 and int(w.sites.pop[8]) == 6 and int(w.sites.cell[8]) == free and int(w.sites.uid[8]) == 40
    assert int(w.next_site_uid) == 41 and int(w.sites.head[0]) == -1 and "site_founded" in events(w)
    assert float(w.sites.stock[0].sum() + w.sites.stock[8].sum()) == pytest.approx(float(W.sites.stock[0].sum()), rel=1e-5)
    assert (np.asarray(w.ppl.leader)[:20][np.asarray(w.ppl.site)[:20] == 8][1:] == 0).all()
    w = do(type="move", uid=1000, to_cell=int(SITES[1]))
    assert int(w.ppl.site[0]) == 1 and int(w.sites.pop[1]) == 21


def test_gift_takes_a_free_page_and_wipes_an_old_one():
    w = do(type="gift", cell=int(SITES[2]), design=DESIGN)
    assert bool(w.lib.alive[5]) and int(w.lib.maker[5]) == -1 and int(w.lib.site[5]) == 2 and int(w.lib.step[5]) == 260
    assert int(w.lib.design.part[5].sum()) == 60 and float(w.lib.prof.life[5]) == 99
    full = W.replace(lib=W.lib.replace(alive=jnp.ones(16, bool)),
                     ppl=W.ppl.replace(know=jnp.where(W.ppl.alive[:, None], jnp.uint32(0xFFFFFFFF), 0).astype(jnp.uint32)))
    w = do(full, type="gift", cell=AT, design=DESIGN)
    slot = int(np.flatnonzero(np.asarray(w.lib.step) == 260)[0])
    assert slot == 15 and not bool(know.has(w.ppl.know, jnp.full(Q, slot)).any())       # the least known page
    assert bool(know.has(w.ppl.know, jnp.full(Q, 14))[0])


def test_the_world_can_say_no(monkeypatch):
    sea = DEEP
    for a, says in [(dict(type="strike", uid=77), "nobody alive"), (dict(type="move", uid=1000, to_cell=sea), "sea"),
                    (dict(type="move", uid=1000, to_cell=AT), "already"), (dict(type="river", cell=sea), "land"),
                    (dict(type="ore", cell=sea, mineral=1, radius_km=3), "no land"), (dict(type="flood", cell=sea), "already sea"),
                    (dict(type="plague", cell=sea, radius_km=3), "nobody lives"),
                    (dict(type="gift", cell=AT, design={**DESIGN, "mat": [40] * 120}), "material 40")]:
        with pytest.raises(BadAction, match=says):
            do(**a)
    monkeypatch.setattr(god, "measure", lambda *a: empty_profile())
    with pytest.raises(BadAction, match="falls apart"):
        do(type="gift", cell=AT, design=DESIGN)


@pytest.mark.parametrize("a, says", [
    (None, "object"), ([], "object"), ({}, "unknown action"), ({"type": "rase", "cell": 1}, "did you mean 'raise'"), ({"type": ["raise"]}, "unknown"),
    ({"type": "raise"}, "needs a cell"), ({"type": "raise", "cell": C}, "run from 0"), ({"type": "raise", "cell": -1}, "run from"),
    ({"type": "raise", "cell": 1.5}, "whole"), ({"type": "raise", "cell": True}, "number"), ({"type": "raise", "cell": "7"}, "number"),
    ({"type": "raise", "cell": 1, "amount": float("nan")}, "finite"), ({"type": "raise", "cell": 1, "amount": float("inf")}, "finite"),
    ({"type": "raise", "cell": 1, "amount": 10**400}, "finite"), ({"type": "ore", "cell": 1}, "mineral"), ({"type": "ore", "cell": 1, "mineral": 12}, "0 to 11"),
    ({"type": "climate"}, "something to change"), ({"type": "climate", "water": .5, "sea_m": 3}, "not both"), ({"type": "move", "uid": 3}, "to_cell"),
    ({"type": "strike", "uid": -5}, "not a person"), ({"type": "inspire", "cell": 1, "temper": "evil"}, "one of"), ({"type": "gift", "cell": 1, "design": 4}, "object"),
    ({"type": "gift", "cell": 1, "design": {**DESIGN, "part": [1] * 119}}, "120"), ({"type": "gift", "cell": 1, "design": {**DESIGN, "part": [99] * 120}}, "0 to 21"),
    ({"type": "gift", "cell": 1, "design": {**DESIGN, "part": [[[[[1]]]]]}}, "shaped"), ({"type": "gift", "cell": 1, "design": {**DESIGN, "part": [0] * 120}}, "no blocks")])
def test_nonsense_is_refused_in_words(a, says):
    with pytest.raises(BadAction, match=says):
        god.clean(a, C)


def test_clean_completes_clamps_and_reports():
    odd = []
    a = god.clean({"type": "raise", "cell": 3.0, "amount": 1e9, "radius": 5}, C, odd)
    assert a == {"type": "raise", "cell": 3, "radius_km": 30., "amount": 6000.} and "radius_km" in odd[0]
    for a in ALL:
        c = god.clean(a, C)
        assert god.clean(c, C) == c == json.loads(json.dumps(c))
    nested = np.array(DESIGN["part"]).reshape(6, 5, 4).tolist()
    assert god.clean({"type": "gift", "cell": 1, "design": {**DESIGN, "part": nested}}, C)["design"]["part"] == DESIGN["part"]
    assert {x["type"] for x in json.loads(json.dumps(god.catalogue()))} == set(god.KINDS)


# --- attempts to break it -------------------------------------------------------------------------------------------------

def test_every_action_on_an_empty_world_works_or_says_why():
    bare = empty_world(CFG, jax.random.PRNGKey(3))                         # no land, no life, nobody, height 0 everywhere
    dry = bare.replace(land=bare.land.replace(height=jnp.full(C, 50.)))    # and one without any sea
    for w in (bare, dry):
        for a in ALL:
            try:
                x = god.apply(w, CFG, G, a)
            except BadAction as e:
                assert str(e)
                continue
            assert all(np.isfinite(y).all() for y in map(np.asarray, jax.tree.leaves(x)) if np.issubdtype(y.dtype, np.floating))
            assert events(x).count("god_act") == 1


def test_long_random_abuse_keeps_the_world_sound():
    r, w, done, refused = np.random.RandomState(5), W, 0, 0
    for n in range(90):
        if int(w.ppl.alive.sum()) < 20:                                    # few outlive forty disasters; begin again
            w = make_world(n)
        w = w.replace(step=w.step + 1, ev=w.ev.replace(kind=w.ev.kind * 0, n=jnp.int32(0)))
        kind = god.KINDS[r.randint(len(god.KINDS))]
        a = {"type": kind, "cell": int(r.randint(C)), "uid": int(r.choice(np.asarray(w.ppl.uid)[np.asarray(w.ppl.alive)])), "to_cell": int(r.randint(C)),
             "party": int(r.randint(30)), "mineral": int(r.randint(12)), "design": DESIGN}
        for k, (_, lo, hi, _) in god.ACTIONS[kind][1].items():
            if k not in a and k not in ("temper", "water", "sea_m") and r.rand() < .6:
                a[k] = float(r.choice([lo, hi, r.uniform(lo, hi)]))
        if kind == "climate":
            a["sea_m"] = float(r.uniform(-300, 300))
        if kind in ("strike", "inspire") and r.rand() < .5:
            del a["uid"]
        try:
            new = god.apply(w, CFG, G, a)
        except BadAction:
            refused += 1
            continue
        w, done = sound(new), done + 1
    assert done > 60


def test_a_quiet_deed_done_twice_in_a_week_differs():
    a = dict(type="strike", cell=int(np.flatnonzero((H > 0) & (np.min([KM(int(c)) for c in SITES], 0) > 30))[0]), amount=0., radius_km=60)
    w0 = W.replace(water=W.water.replace(moist=jnp.full(C, .33)), life=W.life.replace(forest=jnp.full(C, .3) * (H > 0)))
    one = do(w0, **a)
    twice = god.apply(w0.replace(ev=one.ev), CFG, G, a)                     # same world, but one deed later in the same week
    assert int(one.ppl.alive.sum()) == 160
    assert not np.array_equal(one.life.forest, twice.life.forest)


def test_river_never_runs_uphill_and_never_bridges_the_sea():
    top = do(type="raise", cell=AT, amount=3000, radius_km=60)
    with pytest.raises(BadAction, match="uphill"):
        do(type="river", cell=int(np.flatnonzero(H > 0)[np.argmin(H[H > 0])]), to_cell=PEAK)
    w = do(top, type="river", cell=AT, to_cell=DEEP)                       # far out at sea: it ends at the coast
    h, h0 = np.asarray(w.land.height), np.asarray(top.land.height)
    assert np.array_equal(h[h0 <= 0], h0[h0 <= 0]), "a river built land in the sea"
    drains(w)


def island_world():
    """Two peaks in a wide sea."""
    a, b = 0, int(np.argmax(KM(0)))
    h = np.where((KM(a) < 60) | (KM(b) < 60), 300., -500.)
    w = W.replace(land=W.land.replace(height=jnp.array(h, jnp.float32)), sites=W.sites.replace(alive=W.sites.alive & False))
    return a, b, w.replace(ppl=w.ppl.replace(alive=w.ppl.alive & False))


def test_no_river_between_islands():
    a, b, w = island_world()
    w = do(w, type="raise", cell=a, amount=100)
    with pytest.raises(BadAction, match="no way over land"):
        do(w, type="river", cell=a, to_cell=b)


def test_waves_go_round_land_and_not_through_it():
    h = np.where(np.abs(np.degrees(np.asarray(G.lat))) < 12, 500., -1000.).astype(np.float32)      # a belt of land parts two seas
    w = W.replace(land=W.land.replace(height=jnp.array(h)))
    hand = god.Hand(w, CFG, G, {})
    north = int(np.argmax(G.lat))
    d = ground.sea_path(hand, north)
    lat = np.asarray(G.lat)
    assert np.isinf(d[(h > 0) | (lat < 0)]).all() and np.isfinite(d[(h <= 0) & (lat > 0)]).all()
    assert np.allclose(d[(h <= 0) & (lat > 0)], hand.km(north)[(h <= 0) & (lat > 0)], rtol=.01)      # nothing in the way
    # the edge search gives what sweeping the whole planet gives
    h = H + 0
    hand = god.Hand(W, CFG, G, {})
    wave = np.where(h <= 0, 60 * np.exp(-KM(DEEP) / 200), 0)
    level, sea, dist, nbr = np.where(h <= 0, 2 * wave, 0.), h <= 0, np.asarray(G.dist, np.float64), np.asarray(G.nbr)
    for _ in range(80):
        came = np.where(sea[nbr], level[nbr] - .5 * dist, level[nbr] - dist).max(1)
        level = np.where(sea, level, np.where(came > h, np.maximum(level, came), level))
    assert np.allclose(ground.run_up(hand, wave), np.where(sea, 0, np.clip(level - h, 0, 60) * (level > 0)), atol=1e-3)
    assert ground.run_up(hand, wave).max() > 5


def test_a_drowned_town_is_remembered_by_its_size():
    w = do(type="climate", sea_m=float(H[AT]) + 20)
    k = np.asarray(w.ev.kind)[:int(w.ev.n)] == EVENTS.index("site_abandoned")
    assert k.any() and np.allclose(np.asarray(w.ev.mag)[:int(w.ev.n)][k], 20 / 80)


def test_refugees_when_every_row_is_taken():
    """More drowned places than rows to found new ones: they crowd together or die, and nobody is left in a dead place."""
    n = S
    cells = np.flatnonzero(H > 0)[:: max(1, (H > 0).sum() // n)][:n]
    site = np.where(np.arange(Q) < n * 15, np.arange(Q) // 15, -1)
    i = lambda x: jnp.array(x, jnp.int32)
    w = W.replace(ppl=W.ppl.replace(alive=jnp.array(site >= 0), site=i(site), leader=i(np.full(Q, -1)), uid=i(np.arange(Q)), mum=i(np.full(Q, -1))),
                  sites=W.sites.replace(alive=jnp.ones(S, bool), cell=i(cells), uid=i(np.arange(S)), pop=i(np.full(S, 15)), head=i(np.arange(S) * 15)))
    for water in (.7, .9, .95):
        x = sound(do(w, type="climate", water=water), w)
        assert 0 < int(x.ppl.alive.sum()) <= S * 15


def test_minerals_keep_their_habits_when_the_sky_changes():
    planet, materials = pytest.importorskip("kindling.planet"), pytest.importorskip("kindling.materials")
    from kindling.god import acts
    drifted = 0
    for seed in range(4):
        c = planet.causes_from_seed(seed, tectonics=.9)                     # made with one cause fixed by hand
        w = empty_world(CFG, planet.planet_key(seed)).replace(causes=c)
        w = materials.init(w, CFG, G)
        want = np.asarray(planet.mineral_habits(w))
        now = w.replace(causes=c.replace(water=jnp.float32(.85)))           # and the sea raised since
        assert np.array_equal(acts.habits(now), want)
        drifted += not np.array_equal(np.asarray(planet.mineral_habits(now)), want)
    assert drifted                                                          # it would have gone wrong otherwise


def test_drought_starves_the_land_and_only_there():
    w = do(type="drought", cell=AT, amount=1., radius_km=100)
    far = KM(AT) > 101
    for a, b in ((w.life.crop, W.life.crop), (w.life.game, W.life.game), (w.water.moist, W.water.moist), (w.water.flow, W.water.flow)):
        assert float(a[AT]) < .45 * float(b[AT]) and np.array_equal(np.asarray(a)[far], np.asarray(b)[far])
    assert np.array_equal(np.asarray(w.life.game)[H <= 0], np.asarray(W.life.game)[H <= 0])       # fish do not notice
