"""PYTHONPATH=experiments:src .venv/bin/python -m pytest experiments/workshop_a/test_workshop_a.py"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import workshop_a as W
from kindling.core import config as K
from kindling.core.names import E, N_PARTS, PART, PROBES
from kindling.core.state import Design, empty_design
from workshop_a import cheat, physics, vary
from workshop_a.bench import bench_mats, build, earth

MATS, EARTH = bench_mats(), earth()
STILL, SLOW, FAST, WIND, GALE, BOTH, FROST, FROSTWIND = range(8)
N = 64


@functools.lru_cache(maxsize=1)
def bench():
    return jax.jit(jax.vmap(physics.measure, (0, None, None)))


def run(designs, mats=MATS, causes=EARTH):
    """Always the same batch size, so the test file compiles the physics once."""
    n = len(designs)
    pad = designs + [empty_design()] * (N - n)
    out = bench()(jax.tree.map(lambda *x: jnp.stack(x), *pad), mats, causes)
    return jax.tree.map(lambda a: np.asarray(a)[:n], out)


def heaps(seed, lo=2, hi=14):
    return jax.jit(jax.vmap(lambda k: W.random_design(k, MATS.alive, lo, hi)))(jax.random.split(jax.random.key(seed), N))


ENGINE = {(0, 0, 1): "grate +x stone", (1, 0, 1): "grate +x stone", (0, 1, 1): "vessel +x soft metal",
          (1, 1, 1): "vessel +x soft metal", (2, 1, 1): "valve +x soft metal", (3, 1, 1): "piston +x hard metal",
          (4, 1, 1): "crank +x hard metal", (4, 1, 0): "wheel +z stone", (4, 1, 2): "gear +z hard metal",
          (5, 1, 2): "pinion +z hard metal", (5, 1, 3): "stone +z stone", (4, 0, 0): "beam +y stone",
          (4, 0, 1): "plate +y stone", (3, 0, 1): "plate +y stone", (5, 0, 2): "beam +y stone",
          (5, 0, 3): "beam +y stone", (4, 0, 2): "beam +y stone"}


def test_empty_and_dead_things_do_nothing():
    p, _ = run([empty_design(), build({(0, 0, 0): "beam +y"}), build({(0, 0, 0): "stone +y stone"}),
                build({(0, 0, 0): "vessel +y clay", (1, 0, 0): "hammer -y stone"})])
    assert not p.ok.any() and (p.effect == 0).all() and (p.power == 0).all()


def test_hand_tools_give_tens_of_watts():
    p, i = run([build({(0, 1, 0): "handle -y", (0, 0, 0): "hammer -y stone"}), build({(0, 0, 0): "handle +z", (0, 0, 1): "blade +z stone"}),
                build({(0, 1, 0): "handle +y", (0, 0, 0): "stone +y stone"}), build({(0, 0, 0): "handle +z", (0, 0, 1): "drum +z"}),
                build({(0, 1, 0): "handle +y", (0, 0, 0): "screw +y"})])
    assert p.ok.all()
    w = i["work"][:, STILL].sum(-1)
    assert (w > 8).all() and (w < 75).all(), w
    assert (i["hands_w"] <= 75.01).all()
    assert p.effect[4, FROST, E["lift"]] == 0            # nothing to lift from ice


def test_river_mill_and_gearing():
    slow = {(0, 0, 0): "paddle +z", (0, 0, 1): "stone +z stone"}
    fast = {(0, 0, 0): "paddle +z", (0, 0, 1): "gear +z", (1, 0, 1): "pinion +z", (1, 0, 2): "stone +z stone"}
    back = {(0, 0, 0): "paddle +z", (0, 0, 1): "pinion +z", (1, 0, 1): "gear +z", (1, 0, 2): "stone +z stone"}
    p, _ = run([build(d) for d in (slow, fast, back)])
    c = p.effect[..., E["crush"]]
    assert c[1, FAST] > 3 * c[0, FAST] > 3 * c[2, FAST]    # the wheel is slow, the stone wants speed
    assert c[1, STILL] == c[1, FROST] == c[1, WIND] == 0
    assert 300 < p.power[1, FAST] < 5000
    assert p.crew.max() < 1


def test_wind_is_hidden_by_walls_and_low_ground():
    m = {(3, 0, 0): "beam +y", (3, 1, 0): "beam +y", (3, 2, 0): "paddle +x", (4, 2, 0): "blade +x stone"}
    low = {(3, 0, 0): "beam +y", (3, 1, 0): "paddle +x", (4, 1, 0): "blade +x stone"}
    shut = {**m, (2, 0, 0): "beam +y", (2, 1, 0): "beam +y", (2, 2, 0): "plate +x"}
    p, _ = run([build(d) for d in (m, low, shut)])
    assert p.effect[0, GALE, E["cut"]] > .2 and (p.power[1] == 0).all()
    assert p.power[2, GALE] < .05 * p.power[0, GALE]


def test_opposed_paddles_and_locked_gears():
    same = {(0, 0, 0): "beam +y", (0, 1, 0): "beam +y", (0, 2, 0): "paddle +x", (1, 2, 0): "shaft +x", (2, 2, 0): "paddle +x", (3, 2, 0): "blade +x stone"}
    against = {**same, (2, 2, 0): "paddle -x"}
# two shafts geared together twice at different ratios cannot turn
    ring = {(1, 0, 0): "paddle +z", (1, 0, 1): "gear +z", (1, 1, 1): "gear +z", (1, 0, 2): "gear +z", (1, 1, 2): "pinion +z", (1, 0, 3): "stone +z stone"}
    p, i = run([build(d) for d in (same, against, ring)])
    assert p.power[1, GALE] < .5 * p.power[0, GALE]
    assert (p.power[2] == 0).all() and i["jam"][2].any()


def test_air_makes_fire_hotter():
    g = {(2, 1, 1): "grate +x stone", (2, 0, 1): "plate +y clay"}
    walls = {q: "plate +x clay" for q in [(2, 1, 0), (2, 1, 2), (2, 2, 1)]}
    blow = {(3, 1, 1): "piston +x stone", (4, 1, 1): "handle +x"}
    more = {(1, 1, 1): "piston +x stone", (0, 1, 1): "handle +x", (3, 1, 0): "valve +z stone", (1, 1, 0): "valve +z stone"}
    p, _ = run([build(d) for d in (g, {**g, **blow}, {**g, **walls}, {**g, **walls, **blow}, {**g, **walls, **blow, **more})])
    t = p.temp[:, STILL]
    assert 500 < t[0] < 750 and t[1] > t[0] + 80 and t[2] > t[0] + 80 and t[3] > t[2] + 150 and t[4] > 1150, t
    assert p.fuel[3, STILL] > 1.3 * p.fuel[2, STILL]
    w, _ = run([build({(0, 0, 0): "grate +x"})])
    assert not w.ok[0]                                    # a wooden grate burns


def test_fire_alone_turns_a_shaft():
    cold = {k: v for k, v in ENGINE.items() if not v.startswith("grate")}
    still = {**ENGINE, (2, 1, 1): "pipe +x soft metal"}
    clay = {k: v.replace("soft metal", "clay") for k, v in ENGINE.items()}
    p, i = run([build(d) for d in (ENGINE, cold, still, clay)])
    fuel_w = p.fuel[0, FROST] * 16e6 / physics.WEEK
    assert p.ok[0] and i["hands_w"][0].max() == 0 and i["flow_w"][0].max() == 0
    assert 200 < p.power[0, STILL] < .06 * fuel_w and p.power[0, FROST] > 200
    assert p.effect[0, FROST, E["crush"]] > .3
    assert p.power[1].max() == 0 and p.power[2, STILL] < .3 * p.power[0, STILL]
    assert p.burst[3] > p.burst[0] or p.effect[3, STILL, E["crush"]] < .5 * p.effect[0, STILL, E["crush"]]


def test_nothing_gives_more_than_it_gets():
    d = heaps(5, 4, 20)
    check = jax.jit(jax.vmap(lambda a, b, c: cheat.ratios(a, b, c, MATS, EARTH)))
    mix = jax.jit(jax.vmap(lambda k, a, b: vary.mutate(k, vary.join(k, a, b), MATS.alive)))
    for r in range(25):
        p, i = bench()(d, MATS, EARTH)
        q = np.asarray(check(d, p, i))
        assert np.isfinite(q).all()
        assert q[:, 0].max() < 1 and q[:, 1].max() < 1 and q[:, 2].max() < 1 and q[:, 3].max() < .1, q.max(0)
        # breed from the worst offenders
        o = np.argsort(-(q / np.array([1, 1, 1, .1])).max(-1), kind="stable")[:16]
        d = mix(jax.random.split(jax.random.key(100 + r), N), jax.tree.map(lambda a: a[np.tile(o, 4)], d),
                jax.tree.map(lambda a: a[np.repeat(o, 4)], d))


def test_the_balance_is_solved():
    p, i = bench()(heaps(7, 6, 24), MATS, EARTH)
    moving = np.asarray((i["speed"] > .02) & (i["p_in"] > 1))
    gap = np.abs(np.asarray(i["p_in"] - i["p_load"] - i["p_drag"])) / np.maximum(np.asarray(i["p_in"]), 1)
    assert moving.sum() > 50 and np.quantile(gap[moving], .95) < .05, np.quantile(gap[moving], [.5, .95, 1])


def test_same_answer_alone_together_and_mirrored():
    d = heaps(9, 3, 16)
    p, _ = bench()(d, MATS, EARTH)
    q, _ = bench()(jax.tree.map(lambda a: a[::-1], d), MATS, EARTH)
    jax.tree.map(lambda a, b: np.testing.assert_array_equal(np.asarray(a), np.asarray(b)[::-1]), p, q)
    # seen in a mirror across the river, propellers of the other hand do the same work
    o = d.orient[..., ::-1]
    flip = jnp.where(o // 2 == 2, o ^ 1, o)
    flip = jnp.where((d.part[..., ::-1] == PART["paddle"]) & (o // 2 < 2), o ^ 1, flip)
    m, _ = bench()(Design(d.part[..., ::-1], flip, d.mat[..., ::-1]), MATS, EARTH)
    same = np.isclose(np.asarray(m.effect), np.asarray(p.effect), rtol=.05, atol=1e-3).all((1, 2))
    assert same.mean() > .95, same.mean()


def test_odd_worlds_stay_finite():
    d = heaps(11, 3, 20)
    junk = Design(d.part.at[0].set(99), d.orient.at[1].set(-5), d.mat.at[2].set(77))
    dead = MATS.replace(props=MATS.props * 0)
    for m, c in ((MATS, earth(gravity=20., air=.3)), (MATS, earth(gravity=3., air=4.)), (dead, EARTH)):
        p, _ = bench()(junk, m, c)
        for leaf in jax.tree.leaves(p):
            assert np.isfinite(np.asarray(leaf, float)).all()
        assert (p.effect >= 0).all() and (p.life >= 1).all() and (p.life <= 5000).all() and (p.burst >= 0).all() and (p.burst <= 1).all()
        assert (p.crew >= 0).all() and (p.crew <= 8).all()


def test_validity_and_words():
    ok = [build({(0, 0, 0): "beam"}), build({(0, 0, 0): "beam", (0, 1, 0): "beam"})]
    bad = [empty_design(), build({(0, 1, 0): "beam"}), build({(0, 0, 0): "beam", (2, 1, 0): "beam"})]
    assert all(bool(W.is_valid(d)) for d in ok) and not any(bool(W.is_valid(d)) for d in bad)
    assert not bool(W.is_valid(ok[0].replace(part=ok[0].part * 0 + N_PARTS)))
    assert bool(jax.vmap(W.is_valid)(heaps(3)).all())
    assert set(np.unique(np.asarray(jax.vmap(lambda k: W.random_design(k, jnp.arange(K.N_MATS) == 4))(
        jax.random.split(jax.random.key(0), 20)).mat))) <= {0, 4}
    d = build(ENGINE)
    p, _ = run([d])
    text = W.describe(d, jax.tree.map(lambda a: a[0], p), MATS)
    assert "whatever the weather" in text and "fuel" in text
    assert "nothing" in W.describe(ok[0], jax.tree.map(lambda a: a[0], run([ok[0]])[0]), MATS)
    e = W.blend(jax.tree.map(lambda a: a[0], p), 0., 1., -20.)
    np.testing.assert_allclose(e, p.effect[0, FROST], rtol=.05)
