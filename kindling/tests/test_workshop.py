"""The workshop's physics: known machines behave, nothing makes energy, blind change keeps designs valid."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kindling.workshop as W
from kindling.core.config import N_MATS
from kindling.core.names import E, EFFECTS, P, PART, PROBES
from kindling.core.state import empty_design
from kindling.workshop import testbed as T

N, MATS, EARTH = 64, T.mats(), T.causes()
STILL, SLOW, FAST, BREEZE, GALE, FROST = 0, 1, 2, 3, 4, 6
MECH = [E[e] for e in ("crush", "cut", "lift", "haul", "press", "spin")]

WHEEL = ["2 0 0 paddle +z", "2 1 0 wheel +z", "2 0 1 beam +y"]
SAILS = ["1 3 1 wheel +x", "1 4 1 paddle +x", "1 2 1 paddle +x", "1 3 0 paddle +x", "1 3 2 paddle +x", "2 0 1 beam +y", "2 1 1 beam +y"]
KILN = ["2 0 1 grate +y granite", "1 0 1 plate +x fired clay", "3 0 1 plate +x fired clay", "2 0 0 plate +z fired clay"]
BOIL = ["1 0 1 grate +y granite", "1 1 1 vessel +y copper", "2 0 1 beam +y"]
ENGINE = ["0 0 1 grate +x granite", "1 0 1 grate +x granite", "0 1 1 vessel +x copper", "1 1 1 vessel +x copper", "2 1 1 valve +x copper",
          "3 1 1 piston +x iron", "4 1 1 crank +x iron", "4 1 0 wheel +z granite", "4 1 2 gear +z iron", "5 1 2 pinion +z iron",
          "5 1 3 stone +z granite", "4 0 0 beam +y granite", "4 0 1 plate +y granite", "3 0 1 plate +y granite", "5 0 2 beam +y granite",
          "5 0 3 beam +y granite", "4 0 2 beam +y granite"]
FLAME = ["1 0 1 beam +y granite", "1 1 1 grate +y granite", "3 1 1 piston +x copper", "3 0 1 beam +y", "3 2 1 valve +y copper", "4 1 1 blade +x iron"]
_no = lambda bs, part, other=None: [b.replace(part, other) if other else None for b in bs if part in b and other] + [b for b in bs if part not in b]

HAND = {
    "nothing": ["2 0 1 beam +y"], "hammer": ["2 0 1 hammer -y granite"], "loose": ["2 0 1 stone +y granite", "3 0 1 handle -x", "2 3 1 beam +y"],
    "hand hammer": ["2 0 1 hammer -y granite", "2 1 1 handle -y"], "hand mill": ["2 0 1 stone +y granite", "2 1 1 handle -y"],
    "hand saw": ["2 0 1 blade +x iron", "3 0 1 handle -x"], "hand winch": ["2 0 1 drum +z", "2 0 2 handle -z", "2 0 0 beam +y"],
    "hand pump": ["2 0 1 valve +y copper", "2 1 1 piston +x copper", "3 1 1 handle -x", "2 2 1 valve +y copper"],
    "hand screw": ["2 0 1 screw +y", "2 1 1 screw +y", "2 2 1 handle -y", "3 0 1 beam +y"],
    "idle hand": ["2 0 1 shaft +y", "2 1 1 handle -y"],
    "river mill": WHEEL + ["2 1 1 shaft +z", "2 1 2 stone +z granite", "2 0 2 beam +y"],
    "river mill, geared": WHEEL + ["2 1 1 gear +z", "2 2 1 pinion +z", "2 2 2 stone +z granite", "2 0 2 beam +y", "2 1 2 beam +y"],
    "river mill, dough": WHEEL + ["2 1 1 gear +z grain", "2 2 1 pinion +z grain", "2 2 2 stone +z granite", "2 0 2 beam +y", "2 1 2 beam +y"],
    "trip hammer": WHEEL + ["2 1 1 shaft +z", "2 1 2 crank +y iron", "2 0 2 hammer -y granite", "2 0 3 beam +y", "2 1 3 beam +y"],
    "no crank": WHEEL + ["2 1 1 shaft +z", "2 0 2 hammer -y granite", "2 0 3 beam +y", "2 1 3 beam +y"],
    "open lane": ["3 0 1 paddle +z", "3 0 2 stone +z granite"],
    "dammed": ["3 0 1 paddle +z", "3 0 2 stone +z granite", "2 0 0 plate +x", "2 0 2 plate +x", "2 0 3 plate +x"],
    "hidden": ["3 0 1 paddle +z", "3 0 2 stone +z granite", "2 0 1 plate +x"],
    "wind mill": SAILS + ["2 2 1 beam +y", "2 3 1 stone +x granite"],
    "wind mill, walled": SAILS + ["2 2 1 beam +y", "2 3 1 stone +x granite"] + [f"0 {y} {z} plate +x" for y, z in ((2, 1), (3, 0), (3, 1), (3, 2), (4, 1))],
    "locked": ["2 0 0 paddle +z", "2 0 1 gear +z", "2 0 2 gear +z", "3 0 1 gear +z", "3 0 2 pinion +z", "3 0 3 stone +z granite"],
    "unlocked": ["2 0 0 paddle +z", "2 0 1 gear +z", "2 0 2 gear +z", "3 0 1 beam +y", "3 0 2 pinion +z", "3 0 3 stone +z granite"],
    "campfire": KILN[:1], "walled": KILN, "chimney": KILN + ["2 1 1 pipe +y fired clay", "2 2 1 pipe +y fired clay"],
    "bellows": KILN + ["2 0 2 piston +z fired clay", "2 0 3 handle -z"],
    "bellows, valve": KILN + ["2 0 2 piston +z fired clay", "2 0 3 handle -z", "2 1 2 valve -y fired clay"],
    "engine": ENGINE, "engine, pipes": [b.replace("valve", "pipe") for b in ENGINE], "engine, cold": [b.replace("grate", "plate") for b in ENGINE],
    "screw engine": BOIL + ["2 1 1 screw +x copper", "3 1 1 stone +x granite"],
    "screw engine, wood": BOIL + ["2 1 1 screw +x", "3 1 1 stone +x granite"],
    "screw engine, glass": [b.replace("copper", "obsidian") for b in BOIL + ["2 1 1 screw +x copper", "3 1 1 stone +x granite"]],
    "flame engine": FLAME + ["2 1 1 valve +x copper"], "flame engine, pipe": FLAME + ["2 1 1 pipe +x copper"],
}


@functools.lru_cache(maxsize=1)
def bench():
    return jax.jit(jax.vmap(W.measure, (0, None, None)))


def run(designs, mats=MATS, causes=EARTH):
    """Always one batch size, so the physics compiles once."""
    n = len(designs)
    ds = jax.tree.map(lambda *x: jnp.stack(x), *designs, *[empty_design()] * (N - n))
    return jax.tree.map(lambda a: np.asarray(a)[:n], bench()(ds, mats, causes))


class Shop:
    def __init__(self):
        self.p, self.info = run([T.build(*b) for b in HAND.values()])
        self.i = {k: n for n, k in enumerate(HAND)}

    def w(self, name, probe=STILL, kind=None):
        u = self.info["work"][self.i[name], probe]
        return float(u[E[kind]] if kind else u.sum())

    def c(self, name, probe=STILL):
        return float(self.p.temp[self.i[name], probe])

    def ok(self, name):
        return bool(self.p.ok[self.i[name]])


@pytest.fixture(scope="module")
def shop():
    return Shop()


@pytest.fixture(scope="module")
def heaps():
    """Random designs, then the same after many blind changes."""
    keys = lambda s: jax.random.split(jax.random.key(s), N)
    ds = jax.jit(jax.vmap(lambda k: W.random_design(k, MATS.alive)))(keys(0))
    change = jax.jit(jax.vmap(lambda k, d: W.mutate(k, d, MATS.alive)))
    old = ds
    for i in range(1, 16):
        old = change(keys(i), old)
    return ds, old, jax.jit(jax.vmap(W.join))(keys(99), ds, old), change


def test_dead_things_do_nothing(shop):
    for name in ("nothing", "hammer", "idle hand", "engine, cold", "locked", "no crank", "hidden"):
        assert max(shop.w(name, p) for p in range(8)) < .5 and not shop.ok(name), name
    assert not shop.ok("loose") and shop.p.crew[shop.i["idle hand"]] == 0


def test_hand_tools_give_tens_of_watts(shop):
    for name, kind in (("hand hammer", "crush"), ("hand mill", "crush"), ("hand saw", "cut"), ("hand winch", "haul"), ("hand pump", "lift"), ("hand screw", "lift")):
        assert shop.ok(name) and 8 < shop.w(name, STILL, kind) < 75, name
        assert shop.p.crew[shop.i[name]] >= 1
    assert shop.w("hand pump", FROST) == 0 and shop.w("hand screw", FROST) == 0
    # sixty hours of a person's week, in tonnes
    assert .05 < shop.p.effect[shop.i["hand mill"], STILL, E["crush"]] < .3


def test_rivers_turn_wheels_and_frost_stops_them(shop):
    for name in ("river mill", "river mill, geared", "trip hammer"):
        assert shop.w(name) == 0 and shop.w(name, FROST) == 0
        assert 10 < shop.w(name, FAST) < 4000 and shop.w(name, FAST) > 2 * shop.w(name, SLOW) > 0
    assert shop.w("river mill, geared", FAST) > 1.5 * shop.w("river mill", FAST)
    assert shop.w("dammed", FAST) > 1.4 * shop.w("open lane", FAST)
    assert shop.w("unlocked", FAST) > 50


def test_weak_stuff_breaks(shop):
    assert shop.w("river mill, dough", FAST) < 1 and not shop.ok("river mill, dough")


def test_wind(shop):
    assert shop.w("wind mill", GALE) > 3 * shop.w("wind mill", BREEZE) > 30 and shop.w("wind mill") < 1
    assert shop.w("wind mill, walled", GALE) < .2 * shop.w("wind mill", GALE)


def test_fires_get_hotter_step_by_step(shop):
    t = [shop.c(n) for n in ("campfire", "walled", "bellows", "bellows, valve")]
    assert 400 < t[0] and t[0] + 50 < t[1] and t[1] + 50 < t[2] and t[2] + 20 < t[3] < 1700, t
    assert shop.c("chimney") > shop.c("walled") + 50


def test_engines_run_on_fire_alone(shop):
    i = shop.i["engine"]
    assert shop.info["hands_w"][i, STILL] == 0 and shop.info["flow_w"][i, STILL] == 0
    assert shop.w("engine") > 50 and shop.w("engine", FROST) > 50 and shop.ok("engine")
    assert shop.info["steam_w"][i, STILL] < .1 * shop.info["heat_w"][i, STILL]
    assert shop.w("engine, pipes") < .3 * shop.w("engine")
    # smaller and poorer ones on the way there
    assert shop.w("engine") > shop.w("screw engine") > 1.2 * shop.w("screw engine, wood") > 0
    assert shop.w("flame engine") > 1 and shop.w("flame engine, pipe") < .1
    assert shop.p.burst[shop.i["screw engine, glass"]] > 5 * shop.p.burst[shop.i["screw engine"]]


def supply(designs, fuel, hours, causes):
    """[design, probe] W the world offers, whatever the solver says: people, moving water and air, burning."""
    pr, part = np.array(PROBES), np.asarray(designs.part)
    lanes = lambda y: (part[:, :, y] == PART["paddle"]).any(1).reshape(len(part), -1).sum(1)[:, None]
    people = 76. * np.minimum((part == PART["handle"]).sum((1, 2, 3)), 8)[:, None]
    flow = 500. * 4 * (lanes(slice(0, 1)) > 0) * pr[:, 0] ** 3 * (pr[:, 2] > 0) + .5 * causes.air * lanes(slice(2, 5)) * (1.2 * pr[:, 1]) ** 3
    return people + flow, fuel * float((MATS.props[:, P["energy"]] * MATS.alive).max()) * 1e6 / hours


def test_nothing_makes_energy(shop, heaps):
    for ds in (*heaps[:3], jax.tree.map(lambda *x: jnp.stack(x), *[T.build(*b) for b in HAND.values()], *[empty_design()] * (N - len(HAND)))):
        p, info = jax.tree.map(np.asarray, bench()(ds, MATS, EARTH))
        work = info["work"][..., MECH].sum(-1)
        moving, fire = supply(ds, p.fuel, info["hours"], EARTH)
        assert (work <= info["hands_w"] + info["flow_w"] + info["steam_w"] + .006 * info["pulse_w"] + 1e-2).all()
        assert (work <= moving + .06 * fire + 1e-2).all()
        assert (p.power <= moving + .06 * fire + 1e-2).all()
        assert (info["warm_w"] + info["charge_w"] + info["steam_w"] <= 1.001 * info["heat_w"] + moving + 1).all()


def test_numbers_stay_in_range_on_other_worlds(heaps):
    for causes in (EARTH, T.causes(gravity=3, air=.3), T.causes(gravity=20, air=4)):
        for ds in heaps[:3]:
            p = jax.tree.map(np.asarray, bench()(ds, MATS, causes)[0])
            assert all(np.isfinite(x).all() for x in jax.tree.leaves(p))
            assert (p.effect >= 0).all() and (p.life >= 1).all() and (p.life <= 5000).all() and (p.fuel >= 0).all()
            assert (p.burst >= 0).all() and (p.burst <= 1).all() and (p.crew >= 0).all() and (p.crew <= 8).all()
            assert (p.temp > -21).all() and (p.temp < 2500).all() and p.effect.shape == (N, 8, 8)
            np.testing.assert_allclose(p.mass.sum(-1), p.mass[:, np.asarray(MATS.alive)].sum(-1), rtol=1e-5)


def test_same_answer_every_time_and_in_any_order(heaps):
    ds = heaps[1]
    a = bench()(ds, MATS, EARTH)[0]
    b = bench()(jax.tree.map(lambda x: x[::-1], ds), MATS, EARTH)[0]
    assert all((np.asarray(x) == np.asarray(y)[::-1]).all() for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def test_blind_change_keeps_designs_whole(heaps):
    first, old, joined, change = heaps
    ok = jax.vmap(W.is_valid)
    for ds in (first, old, joined):
        assert ok(ds).all() and MATS.alive[ds.mat].all()
    keys = jax.random.split(jax.random.key(5), N)
    a, b = change(keys, old), change(keys, old)
    assert all((x == y).all() for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))
    assert (a.part != old.part).any() and len({bytes(np.asarray(p)) for p in old.part}) > .9 * N
    assert not W.is_valid(empty_design()) and not W.is_valid(T.build("2 2 1 beam +y"))
    few = jnp.arange(N_MATS) == 4
    assert (jax.vmap(lambda k: W.random_design(k, few))(keys).mat.max((1, 2, 3)) == 4).all()


def test_words_say_what_was_measured(shop):
    say = lambda n: W.describe(T.build(*HAND[n]), jax.tree.map(lambda x: x[shop.i[n]], shop.p), MATS)
    assert "raises" in say("hand pump") and "Frost stops it" in say("hand pump") and "running water" in say("river mill")
    assert "fire alone drives it" in say("engine") and "nothing" in say("nothing").lower()
    for n in HAND:
        assert not any(w in say(n).lower() for w in ("mill", "engine", "pump", "furnace", "windmill", "bellows")), say(n)
    assert "people give" in W.explain(None, jax.tree.map(lambda x: x[shop.i["hand mill"]], shop.info), STILL)


def test_blend_reads_the_weather(shop):
    p = jax.tree.map(lambda x: x[shop.i["river mill, geared"]], shop.p)
    crush = lambda *at: float(W.blend(p, *at)[0][E["crush"]])
    assert crush(2.5, 1, 15) > .7 * p.effect[FAST, E["crush"]] and crush(0, 1, 15) == 0 and crush(0, 1, -20) == 0
    speeds = [crush(v, 1, 15) for v in np.linspace(0, 2.5, 11)]
    assert all(b >= a - 1e-6 for a, b in zip(speeds, speeds[1:]))
    w = np.asarray(W.weights(jnp.array([0., 1.3, 2.]), jnp.array([3., 9., 0.]), jnp.array([-5., 10., 30.])))
    np.testing.assert_allclose(w.sum(-1), 1, atol=1e-5)
