"""PYTHONPATH=experiments:src .venv/bin/python -m pytest experiments/workshop_c/test_workshop_c.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kindling.core.names import E, PROBES
from kindling.core.state import empty_design
from . import testbed as tb
from .physics import AREA, NP, measure
from .variation import is_valid, join, mutate, random_design
from .words import describe

MS, CS = tb.mats(), tb.causes()
VW, VA, TA = np.array(PROBES).T
MECH = [E[k] for k in ("crush", "cut", "lift", "haul", "press", "spin")]
B = 128


@pytest.fixture(scope="module")
def bench():
    f = jax.jit(jax.vmap(measure, (0, None, None)))

    def go(ds, ms=MS, cs=CS):
        n = ds.part.shape[0]
        pad = jax.tree.map(lambda a: jnp.concatenate([a, jnp.zeros((B - n, *a.shape[1:]), a.dtype)]), ds)
        return jax.tree.map(lambda a: np.asarray(a)[:n], f(pad, ms, cs))
    return go


@pytest.fixture(scope="module")
def hand_made(bench):
    names = list(tb.MACHINES)
    ds = jax.tree.map(lambda *a: jnp.stack(a), *[tb.machine(n) for n in names])
    p, x = bench(ds)
    return {n: (jax.tree.map(lambda a: a[i], p), {k: x[k][i] for k in ("power", "use", "fire_in", "steam_heat", "engine", "T", "eng_in")})
            for i, n in enumerate(names)}


def eff(hm, name, e):
    return hm[name][0].effect[:, E[e]]


def test_hand_tools(hand_made):
    p = hand_made["hand saw"][0]
    assert p.crew == 1 and 30 < p.power[0] <= 77
    assert (eff(hand_made, "hand on a hammer", "crush") > 0).all()
    assert eff(hand_made, "hand on a stone hammer", "crush")[0] > 2 * eff(hand_made, "hand on a hammer", "crush")[0]


def test_gearing_matters(hand_made):
    assert eff(hand_made, "geared winch", "haul")[0] > 1.5 * eff(hand_made, "winch", "haul")[0]
    assert eff(hand_made, "geared water saw", "cut")[2] > 1.5 * eff(hand_made, "water saw", "cut")[2]


def test_water_and_wind_need_water_and_wind(hand_made):
    w = hand_made["geared water saw"][0].power
    assert (w[[0, 3, 4, 6, 7]] < 1).all() and 20 < w[1] < 80 and 500 < w[2] < 2000
    v = hand_made["windmill"][0].power
    assert v[4] > 200 and (v[[0, 1, 2]] < 5).all()


def test_air_makes_fire_hotter(hand_made):
    t = [hand_made[n][0].temp[0] for n in ("campfire", "walled fire", "bellows furnace")]
    assert 400 < t[0] < t[1] < t[2] < 1700
    assert t[2] > t[1] + 200
    assert hand_made["chimney fire"][0].fuel[0] > 2 * hand_made["campfire"][0].fuel[0]


def test_water_is_raised(hand_made):
    p, x = hand_made["hand pump"]
    # thousand m3-metres a week of water at 9.8 m/s2 is 16.2 W
    assert p.effect[0, E["lift"]] * 16.2 <= p.power[0] and p.effect[0, E["lift"]] > .3
    assert p.effect[6, E["lift"]] == 0


@pytest.mark.parametrize("name,least", [("steam engine", 50), ("steam hammer", 30), ("one valve engine", 3)])
def test_fire_alone_turns_a_shaft(hand_made, name, least):
    p, x = hand_made[name]
    assert p.crew == 0 and p.fuel[0] > 0
    assert p.power[0] > least                              # still air (1 m/s), still water, nobody pushing
    assert x["engine"].sum(0)[0] < .1 * x["steam_heat"][0] < .1 * x["fire_in"][0]


def test_engine_needs_its_valve(hand_made):
    assert hand_made["no valve engine"][0].power[0] < .05 * hand_made["steam engine"][0].power[0]


def test_nothing_from_nothing(bench):
    ds = jax.vmap(random_design, (0, None))(jax.random.split(jax.random.key(1), B), MS.alive)
    for r in range(8):
        p, x = bench(ds)
        useful = x["use"][:, :, MECH].sum(-1)
        assert (useful <= x["power"] + 1e-2).all()
        supply = (2000 * VW ** 3 + 7.2 * VA ** 3) * AREA + 77 * p.crew[:, None] + x["head_in"]
        assert (np.maximum(x["driver"], 0).sum(1) <= supply + 1).all()
        assert (x["eng_in"] <= .14 * x["steam_heat"] + x["head_in"] + 1).all()
        assert (x["use"][:, :, E["warm"]] <= x["fire_in"] + 1).all()
        assert (x["steam_heat"] <= x["fire_in"] + 1).all()
        for leaf in jax.tree.leaves(p):
            assert np.isfinite(leaf).all()
        assert (p.effect >= 0).all() and (p.life <= 5000).all() and ((p.burst >= 0) & (p.burst <= 1)).all()
        assert (p.crew <= 8).all()
        ds = jax.vmap(mutate, (0, 0, None))(jax.random.split(jax.random.key(50 + r), B), ds, MS.alive)


def test_energy_balance_of_mechanisms(bench):
    """Torque in = torque out for every turning mechanism, water and steam included."""
    ds = jax.tree.map(lambda *a: jnp.stack(a), *[tb.machine(n) for n in tb.MACHINES])
    p, x = bench(ds)
    M, W = x["M"], x["W"]
    c = lambda k: M[k][:, :, None]
    resist = (c("C") + (c("B") + 1e-3) * W + (c("D") + 1e-7) * W ** 2) * W
    given = x["driver"] + x["engine"]
    on = W > 1e-3
    assert on.any()
    np.testing.assert_allclose(given[on], resist[on], rtol=.02, atol=.5)


def test_materials_decide(bench):
    hot = lambda pot, bed: tb.build(*[(a, b, c, k, o, {"vessel": pot, "grate": bed}.get(k, m)) for a, b, c, k, o, m in tb.MACHINES["bellows furnace"]])
    ds = jax.tree.map(lambda *a: jnp.stack(a), hot("firestone", "clay"), hot("bronze", "clay"), hot("clay", "coal"))
    p, _ = bench(ds)
    assert p.ok[0] and p.effect[1, 0, E["smelt"]] < .2 * p.effect[0, 0, E["smelt"]]     # a bronze pot melts
    assert p.temp[2, 0] > p.temp[0, 0]                                                    # coal burns hotter
    pot = lambda m: tb.build(*[(a, b, c, k, o, m if k in ("vessel", "valve", "piston") else mm) for a, b, c, k, o, mm in tb.MACHINES["steam engine"]])
    p, _ = bench(jax.tree.map(lambda *a: jnp.stack(a), pot("iron"), pot("glass"), pot("clay")))
    assert p.power[0, 0] > 3 * p.power[2, 0]
    assert p.burst[1] > 10 * p.burst[0]


def test_planet_matters(bench):
    ds = jax.tree.map(lambda *a: jnp.stack(a), tb.machine("windmill"), tb.machine("hand on a stone hammer"))
    thin, _ = bench(ds, cs=tb.causes(air=.5))
    thick, _ = bench(ds, cs=tb.causes(air=3.))
    assert thick.power[0, 4] > 3 * thin.power[0, 4]
    heavy, _ = bench(ds, cs=tb.causes(gravity=18.))
    assert heavy.power[1, 0] < 1                                                          # too heavy to lift there


def test_locked_and_loose(bench):
    # Two shafts joined twice with different ratios cannot turn.
    lock = tb.build((2, 0, 0, "paddle", "+z", "wood"), (2, 0, 1, "gear", "+z", "wood"), (2, 0, 2, "pinion", "+z", "wood"),
                    (2, 1, 1, "pinion", "+z", "wood"), (2, 1, 2, "gear", "+z", "wood"))
    air = tb.build((2, 0, 0, "grate", "+y", "clay"), (2, 3, 0, "beam", "+y", "wood"))
    p, x = bench(jax.tree.map(lambda *a: jnp.stack(a), lock, air, empty_design()))
    assert p.power[0].max() == 0 and not p.ok[1] and not p.ok[2] and p.mass[2].sum() == 0


def test_variation_is_sound():
    ks = jax.random.split(jax.random.key(3), 256)
    ds = jax.vmap(random_design, (0, None))(ks, tb.mats("wood", "clay").alive)
    ok = jax.jit(jax.vmap(is_valid))
    assert ok(ds).all()
    assert set(np.unique(ds.mat)) <= {0, 6}
    a, b = jax.vmap(random_design, (0, None))(jax.random.split(ks[0], 256), MS.alive), ds
    for kids in (jax.vmap(join)(ks, a, b), jax.vmap(mutate, (0, 0, None))(ks, a, MS.alive)):
        solid = (kids.part > 0).any((1, 2, 3))
        assert solid.mean() > .9 and (ok(kids) | ~solid).all()
    again = jax.vmap(mutate, (0, 0, None))(ks, a, MS.alive)
    assert all((np.asarray(u) == np.asarray(v)).all() for u, v in zip(jax.tree.leaves(again), jax.tree.leaves(kids)))


def test_words_come_from_measurements(hand_made):
    say = lambda n: describe(tb.machine(n), hand_made[n][0], MS)
    assert "river" in say("geared water saw") and "Cuts" in say("geared water saw")
    assert "wind" in say("windmill") and "fire alone" in say("steam engine")
    assert "person" in say("hand saw") and "engine" not in say("steam engine")


assert NP == 8
