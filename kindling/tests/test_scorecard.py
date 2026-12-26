import functools
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import scorecard as sc                       # noqa: E402
from kindling import world                   # noqa: E402
from kindling.core.config import TIERS       # noqa: E402
from kindling.history.observe import own     # noqa: E402

CFG = TIERS["test"]
WEEKS = 2 * sc.SEASON


def test_survival_counts_the_living_for_as_long_as_they_were_seen():
    # by hand: 5 towns, ends at 1 and 3, others still standing after 2, 4, 4 years
    curve = dict(sc.km([(1, True), (2, False), (3, True), (4, False), (4, False)]))
    assert curve == {0.: 1., 1: .8, 3: pytest.approx(.8 * 2 / 3)}
    s = sc.survival([(1, True), (2, False), (3, True), (4, False), (4, False)])
    assert s["median"] is None and s["median_of_ended"] == 2 and s["at"]["2"] == .8 and s["at"]["5"] is None


def test_survival_is_not_fooled_by_many_young_towns():
    """Everything truly lasts 30 years; founded evenly over 40 watched years. The median of the dead ones alone is right
    only by luck; the curve is right."""
    born = np.arange(0, 40, .1)
    s = sc.survival([(min(30, 40 - b), b + 30 <= 40) for b in born])
    assert s["median"] == 30 and s["at"]["20"] == 1 and s["mean_first_20"] == 20
    rng = np.random.default_rng(1)
    life = rng.exponential(10, 4000)
    b = rng.uniform(0, 20, 4000)
    s = sc.survival([(min(x, 20 - y), x <= 20 - y) for x, y in zip(life, b)])
    assert s["median"] == pytest.approx(10 * np.log(2), rel=.08) and s["median_of_ended"] < 6


def test_depths():
    d, root = sc.depths(np.array([-1, 0, 1, -1, 3, 2]))
    assert d.tolist() == [0, 1, 2, 0, 1, 3] and root.tolist() == [0, 0, 0, 3, 3, 0]


def test_a_people_outlives_its_leader_and_ends_when_swallowed():
    t = sc.Tally()
    def tell(step, leader):
        t.trees(step, dict(alive=np.ones(40, bool), uid=np.arange(40), leader=np.array(leader)))
    a, b = [-1] + [0] * 19, [-1] + [20] * 19
    tell(0, a + b)
    assert len(t.peoples) == 2
    tell(13, [1, -1] + [1] * 18 + b)                                  # an heir takes over
    assert len(t.peoples) == 2 and all(p["end"] is None for p in t.peoples)
    tell(26, [20] + [0] * 19 + b)                                     # the first follows the second
    assert [p["end"] for p in t.peoples].count(26) == 1
    assert next(p for p in t.peoples if p["end"])["why"] == "joined a bigger one"
    tell(39, [-1] * 40)
    assert sorted(p["why"] for p in t.peoples) == ["broke up", "joined a bigger one"]


def _card(change=0., seeds=(1, 2, 3)):
    r = lambda s: dict(seed=s, luck=0, people=dict(end=100 + 10 * s + change * s, extinct=False), towns={}, hierarchy={}, jobs=dict(farm=1.), speed={},
                       industry=dict(tonnes=dict(wood=1.), work={}, materials=[]))
    return dict(tier="test", years=5, complete=True, runs=[r(s) for s in seeds])


def test_compare_pairs_planets_and_is_honest_about_spread(capsys):
    row = sc.compare(_card(), _card(5.))[0]
    # changes 5, 10, 15: mean 10, sd 5, t(2) = 4.303
    assert row["change"] == pytest.approx(10) and row["half"] == pytest.approx(4.303 * 5 / 3 ** .5, rel=1e-3)
    assert not row["clear"] and row["up"] == 3
    assert not any(x["clear"] for x in sc.compare(_card(), _card()))
    assert sc.compare(_card(), _card(5., (3, 4)))[0]["half"] is None
    with pytest.raises(SystemExit):
        sc.compare(_card(), _card(seeds=(9,)))


def test_distance():
    r = lambda goods, work, jobs: dict(industry=dict(tonnes=goods, work=work), jobs=jobs)
    a = r(dict(wood=3., grain=100., ore=1.), {}, dict(farm=1.))
    assert sc.distance(a, a)["all"] == 0
    b = r(dict(wood=1., ore=3.), dict(x=1.), dict(wood=1.))
    d = sc.distance(a, b)
    assert d == dict(all=pytest.approx(2.5 / 3), goods=pytest.approx(.5), machines=1., jobs=1.) and sc.distance(b, a) == d


def test_what_an_industry_is():
    r = lambda seed, luck, task, power, stuff, hands=5.: dict(seed=seed, luck=luck, industry=dict(what=dict(hands=hands, task=task, power=power, stuff=stuff)))
    river, wind = (dict(spin=1.), dict(river=1.), dict(wood=1.)), (dict(crush=1.), dict(wind=.5, river=.5), dict(wood=1.))
    v = sc.industry([r(1, 0, *river), r(1, 1, *river), r(2, 0, *wind), r(2, 1, *wind), r(3, 0, *wind, hands=.1)])
    assert v["within"]["all"] == 0 and v["between"] == dict(all=.5, task=1., power=.5, stuff=0.) == v["between_twins"]
    assert (v["pairs"], v["twins"], v["without"]) == (1, 2, 1)
    assert sc.industry([dict(seed=1, luck=0, industry={})])["between"] is None       # an old card


def test_camps_and_towns_apart():
    each = [dict(born=0, end=20), dict(born=0, end=52 * 4), dict(born=52, end=None), dict(born=52 * 10 - 5, end=None)]
    r = dict(people=dict(headcount=[9] * 10), towns=dict(each=each))
    assert [sc._split(r, k) for k in ("camps", "towns", "median", "5")] == [1., 2., 4., .5]
    assert sc._split(r, "camps_share") == pytest.approx(1 / 3)                         # the one still in its first year is neither
    assert sc._split(dict(towns={}), "camps") is None


@functools.lru_cache
def watched():
    w = own(world.create(CFG, 4))
    f = sc.compile_watch(CFG)
    t, out = sc.Tally(), []
    t.start(w)
    for _ in range(WEEKS // sc.SEASON):
        w, n = f(w, jnp.int32(0))
        n = jax.device_get(n)
        out.append(n)
        for i in range(sc.SEASON):
            t.week({k: x[i] for k, x in n.items()})
    return w, t, out, f


def _needed(jaxpr):
    """The operations that the results depend on, in order, with what they work on. Leaves out what only feeds notes."""
    live, out = {v for v in jaxpr.outvars if not hasattr(v, "val")}, []
    for q in reversed(jaxpr.eqns):
        if live & {*q.outvars}:
            live |= {v for v in q.invars if not hasattr(v, "val")}
            out.append((q.primitive.name, *[str(v.aval) for v in (*q.invars, *q.outvars)], len(str(q.params.get("jaxpr", "")))))
    return out[::-1]


def test_watching_does_not_touch_the_world():
    """With the notes thrown away, exactly the operations of `world.step` are left. (Bits may differ once compiled: the
    compiler rounds differently in different company.)"""
    w = jax.eval_shape(lambda: own(world.create(CFG, 4)))
    before = [m.step for m in world.STEPS]
    a = _needed(jax.make_jaxpr(lambda w: jax.tree.leaves(world.step(w, CFG)))(w).jaxpr)
    b = _needed(jax.make_jaxpr(lambda w: jax.tree.leaves(sc.watch(w, CFG, None)[0]))(w).jaxpr)
    assert len(a) > 500 and a == b
    assert before == [m.step for m in world.STEPS]                      # and everything was put back


def test_saves_and_takes_up_again(tmp_path):
    w, t, *_ = watched()
    sc.save(tmp_path / "x.npz", w, t)
    w2, t2 = sc.load(tmp_path / "x.npz")
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(jax.tree.leaves(w), jax.tree.leaves(w2), strict=True))
    assert t2.weeks == t.weeks == WEEKS and t2.towns == t.towns and np.array_equal(t2.raw, t.raw) and t2.now == t.now
    assert sc.load(tmp_path / "none.npz") is None


def test_other_dice_change_the_story_but_not_the_planet():
    w, t, out, f = watched()
    v, _ = f(own(world.create(CFG, 4)), jnp.int32(1))
    assert np.array_equal(np.asarray(w.mats.props[:16]), np.asarray(v.mats.props[:16]))
    assert not np.array_equal(out[0]["alive"][-1], np.asarray(v.ppl.alive)) or not np.array_equal(out[0]["leader"][-1], np.asarray(v.ppl.leader))


def test_makes_a_card(capsys):
    w, t, *_ = watched()
    t.close(int(w.ppl.alive.sum()))
    r = json.loads(sc.store.dumps(dict(seed=4, luck=0, **sc.result(t, w, .5))))
    assert r["people"]["end"] == int(w.ppl.alive.sum()) and r["industry"]["tonnes"]["wood"] > 0
    assert sum(r["jobs"].values()) == pytest.approx(1, abs=1e-3)
    assert t.task.sum() == pytest.approx(t.saved.sum(), rel=1e-4) == pytest.approx(t.stuff.sum(), rel=1e-4)
    sc.table(dict(tier="test", years=.5, complete=True, runs=[r, {**r, "seed": 5}], variety=sc.variety([r])))
    said = capsys.readouterr().out
    assert "people at the end" in said and "why towns end" in said
