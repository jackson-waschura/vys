"""PYTHONPATH=experiments:src .venv/bin/python -m pytest experiments/workshop_b/test_workshop_b.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kindling.core import config as K
from kindling.core.names import E, PART
from kindling.core.state import empty_design
from .build import build
from .describe import describe
from .examples import CU, FE, ST, examples
from .gen import is_valid, join, mutate, random_design
from .physics import evaluate_full
from .testmats import SLOT, causes, mats

M, C = mats(), causes()
B = 64
FULL = jax.jit(jax.vmap(lambda d, m, c: evaluate_full(d, m, c), (0, None, None)))
stack = lambda ds: jax.tree.map(lambda *x: jnp.stack(x), *ds)


def measure(designs, m=M, c=C):
    """Any number up to B, padded so that everything shares one compilation."""
    ds = list(designs) + [empty_design()] * (B - len(designs))
    P, L = jax.tree.map(np.asarray, FULL(stack(ds), m, c))
    cut = lambda t: jax.tree.map(lambda x: x[:len(designs)], t)
    return cut(P), cut(L)


@pytest.fixture(scope="module")
def ex():
    e = examples()
    P, L = measure(list(e.values()))
    ix = {n: i for i, n in enumerate(e)}
    return ix, P, L


def eff(ex, name, channel, probe):
    ix, P, _ = ex
    return float(P.effect[ix[name], probe, E[channel]])


def test_fire_alone_turns_a_winch(ex):
    ix, P, L = ex
    i = ix["steam engine, 2 fires"]
    assert L.steam[i, 0] > 100 and L.crew[i, 0] == 0 and L.water_wind[i, 0] == 0
    assert P.effect[i, 0, E["haul"]] > .05                                       # kW of pull, still weather, nobody pushing
    assert L.steam[i, 0] < .08 * L.to_steam[i, 0]                                # and no better than steam can do


def test_engine_parts_each_help(ex):
    pull = [eff(ex, n, "crush", 0) for n in ("steam: pot on piston", "steam: inlet valve", "steam: both valves")]
    assert 0 < pull[0] < pull[1] < pull[2]


def test_ladders(ex):
    assert eff(ex, "hand hammer", "crush", 0) > .01
    assert eff(ex, "quern, rim grip", "crush", 0) > 2 * eff(ex, "quern, axle grip", "crush", 0)          # longer arm
    assert eff(ex, "water mill, geared up", "crush", 2) > 2 * eff(ex, "water mill, direct", "crush", 2)   # gearing
    ix, P, _ = ex
    t = lambda n: P.temp[ix[n], 0]
    assert t("campfire") > 600 and t("bellows, valve") > t("bellows, no valve") + 100
    assert eff(ex, "hand pump, foot valve only", "lift", 0) > .1


def test_frost_stops_water(ex):
    assert eff(ex, "water mill, direct", "crush", 6) == 0
    assert eff(ex, "hand screw", "lift", 6) < .02 * eff(ex, "hand screw", "lift", 0)
    assert eff(ex, "wind mill, direct", "crush", 7) > .9 * eff(ex, "wind mill, direct", "crush", 3) > 0


def test_plausible_sizes(ex):
    ix, P, L = ex
    assert np.all(L.crew[ix["hand hammer"]] <= 75.1)
    w = L.water_wind
    assert 20 < w[ix["water mill, direct"], 1] < 500 < w[ix["water mill, 3 wide 2 stones"], 2] < 1e4


def _crowd(key, n):
    k = jax.random.split(key, 3)
    f = jax.jit(jax.vmap(lambda k, n: random_design(k, M.alive, 24)), static_argnums=())
    return f(jax.random.split(k[0], n), jnp.zeros(n))


def test_no_free_energy_even_when_bred_for_it():
    """Breed designs for the ratio of work out to energy in, from random heaps and from the machines above."""
    D = _crowd(jax.random.key(3), B)
    e = stack(list(examples().values()))
    D = jax.tree.map(lambda a, b: a.at[:b.shape[0]].set(b), D, e)
    step = jax.jit(lambda k, D: jax.vmap(lambda k, d: mutate(k, d, M.alive))(jax.random.split(k, B), D))
    worst = 0.
    for r in range(40):
        P, L = jax.tree.map(np.asarray, FULL(D, M, C))
        work = L.useful[..., [0, 1, 2, 5, 6, 7]].sum(-1)
        given = L.water_wind + L.crew + L.steam
        assert np.all(work <= given + 1e-2)
        assert np.all(L.steam <= .09 * L.to_steam + .0401 * L.fire + 1e-3)
        assert np.all(L.crew <= 75.1 * np.minimum((np.asarray(D.part) == PART["handle"]).sum((1, 2, 3)), 8)[:, None] + 1e-3)
        assert np.all(L.useful[..., 3:5].sum(-1) <= L.fire + 1e-2)
        # streams: no more than what flows through the paddles' faces, sides crowded in included
        wet = (np.asarray(D.part)[:, :, 0] == PART["paddle"]).sum((1, 2))[:, None]
        dry = (np.asarray(D.part)[:, :, 2:] == PART["paddle"]).sum((1, 2, 3))[:, None]
        v, u = np.array([0, 1, 2.5, 0, 0, 1, 0, 0]), np.array([1, 1, 1, 7, 14, 7, 1, 7])
        assert np.all(L.water_wind <= 500 * wet * (1.14 * v) ** 3 + .6 * dry * u ** 3 + 1e-2)
        for x in jax.tree.leaves(P):
            assert np.isfinite(x).all()
        worst = max(worst, float((work / np.maximum(given, 1.)).max()))
        s = (work / np.maximum(given, 1.)).max(-1) + L.trimmed.max(-1) / 100
        top = np.argsort(-s)[:B // 2]
        D = step(jax.random.key(50 + r), jax.tree.map(lambda x: x[np.concatenate([top, top])], D))
    assert .3 < worst < 1


def test_weak_and_hot_things_fail():
    mill = [(2, 0, z, "paddle", "+x") for z in range(1)] + [(3, 0, 0, "gear", "+x"), (3, 0, 1, "pinion", "+x"), (4, 0, 1, "stone", "+x", ST)]
    salt, tar = SLOT["fibre"], SLOT["tar"]
    P, L = measure([build(mill), build(mill, salt), build([(1, 0, 0, "grate", "+y", ST), (1, 1, 0, "vessel", "+y", tar)]),
                    build([(1, 0, 0, "grate", "+y", ST), (1, 1, 0, "vessel", "+y", CU)]),
                    build([(1, 0, 0, "grate", "+y", ST), (1, 1, 0, "vessel", "+y", SLOT["raw clay"]), (1, 2, 0, "pipe", "+y", CU), (1, 3, 0, "vessel", "+y", CU)])])
    assert P.life[1] < .5 * P.life[0] and L.strain[1].max() > 3 * L.strain[0].max()
    assert not P.ok[2] and P.ok[3]
    assert P.burst[4] > .3 and P.burst[3] < .05                                  # a weak pot with no way out for the steam


def test_other_planets():
    e = examples()
    ds = [e["hand screw"], e["wind mill, direct"], e["steam engine, 2 fires"]]
    A, _ = measure(ds)
    G, _ = measure(ds, c=causes(gravity=18.))
    T, _ = measure(ds, c=causes(air=3.5))
    assert G.effect[0, 0, E["lift"]] < A.effect[0, 0, E["lift"]]
    assert T.power[1, 3] > 2 * A.power[1, 3]


def test_generators_stay_valid_and_repeat():
    ks = jax.random.split(jax.random.key(1), 128)
    early = mats(early=True).alive
    D = jax.vmap(lambda k: random_design(k, early))(ks)
    D2 = jax.vmap(lambda k, d: mutate(k, d, early))(ks, D)
    D3 = jax.vmap(join)(ks, D2, D)
    for d in (D, D2, D3):
        some = (d.part > 0).any((1, 2, 3))
        assert np.all(jax.vmap(is_valid)(d) | ~some) and some.mean() > .9
        assert np.all(np.asarray(d.mat) < K.N_RAW)
    a, b = FULL(jax.tree.map(lambda x: x[:B], D3), M, C), FULL(jax.tree.map(lambda x: x[:B], D3), M, C)
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))
    assert not is_valid(empty_design()) and not is_valid(build([(1, 0, 0, "beam", "+y"), (4, 3, 2, "gear", "+y")]))


def test_words(ex):
    ix, P, _ = ex
    e = examples()
    say = lambda n: describe(e[n], jax.tree.map(lambda x: x[ix[n]], P), M)
    assert "river" in say("water mill, geared up") and "running water" in say("water mill, geared up")
    assert "with nobody pushing" in say("wind mill, direct") and "1 person" in say("hand screw")
    assert "fuel" in say("campfire") and "fire alone" not in say("campfire")
    assert "fire alone drives it" in say("steam engine, 2 fires") and "fire alone" not in say("wind mill, direct")


def test_blend_hits_the_tests_and_freezes(ex):
    from .blend import blend
    ix, P, _ = ex
    p = jax.tree.map(lambda x: jnp.asarray(x[ix["water mill, geared up"]]), P)
    at = lambda *w: float(blend(p, *w).effect[E["crush"]])
    assert np.isclose(at(1., 1., 15.), p.effect[1, 0], rtol=1e-4) and np.isclose(at(2.5, 1., 15.), p.effect[2, 0], rtol=1e-4)
    assert 0 < at(.5, 1., 15.) < at(1., 1., 15.) < at(1.7, 1., 15.) < at(2.5, 1., 15.)
    assert at(2.5, 1., -10.) == 0
