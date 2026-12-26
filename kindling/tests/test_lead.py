import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kindling import lead
from kindling.core import grid
from kindling.core.config import Cfg, STEPS_PER_YEAR as YEAR
from kindling.core.names import EV, J, PL, T
from kindling.core.state import empty_world
from kindling.lead import follow, jobs, policy, raid, toy, tree

CFG = Cfg(16, 1024, 12, 32, 32, 4)
G = grid.make_grid(16)
YEARS = 14


def look(w):
    p = w.ppl
    Q = CFG.max_people
    q = p.leader
    for _ in range(11):                      # 2^11 > max people: whatever is left is on a cycle
        q = jnp.where(q >= 0, q[jnp.clip(q, 0)], -1)
    kids = tree.isum(jnp.ones(Q, jnp.int32), p.leader, Q)
    room = follow.span(w.learn.lead["craft"], p.temper)
    has = p.leader >= 0
    finite = jax.tree.reduce(jnp.logical_and, jax.tree.map(
        lambda a: jnp.isfinite(a).all(), (p.trust, p.plan, w.sites.stock, {k: v for k, v in w.learn.lead.items()})))
    return {"cycle": (q >= 0).sum(), "dead": (has & (~p.alive | ~p.alive[jnp.clip(p.leader, 0)])).sum(), "over": (kids > room).sum(),
            "kids": kids.max(), "big": p.rank.max(), "depth": tree.stats(p.leader)[1].max(), "pop": w.sites.pop.sum(),
            "plan": jnp.abs(jnp.where(p.alive, p.plan.sum(1), 1) - 1).max(), "finite": finite, "kind": w.ev.kind, "a": w.ev.a,
            "b": w.ev.b, "mag": w.ev.mag, "fed": (w.sites.pop * w.sites.fed).sum(), "trust": (p.trust * has).sum() / jnp.maximum(has.sum(), 1)}


@functools.lru_cache
def begin():
    return jax.jit(lambda k: lead.init(toy.make(CFG, G, k, 12, 36), CFG, G))


@functools.lru_cache
def runner():
    return jax.jit(lambda w: toy.run(w, CFG, G, YEARS * YEAR, look))


@functools.lru_cache
def long_run(seed, fixed=False):
    w, o = runner()(lead.set_fixed_plan(begin()(jax.random.key(seed)), fixed))
    return w, jax.tree.map(np.asarray, o)


def test_forest_arithmetic_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 300
    up = np.array([-1 if i == 0 or rng.random() < .05 else rng.integers(max(0, i - 6), i) for i in range(n)])
    perm = rng.permutation(n)                                  # hide the ordering
    leader = np.full(n, -1)
    leader[perm] = np.where(up >= 0, perm[up], -1)
    keep, own = rng.random(n).astype(np.float32), rng.random((n, 3)).astype(np.float32)
    root, depth, rank = map(np.asarray, tree.stats(jnp.asarray(leader, jnp.int32)))
    want_rank, x = np.zeros(n, int), np.zeros((n, 3))
    for j in range(n):
        i = perm[j]                                            # parents come before children in this order
        x[i] = own[i] if leader[i] < 0 else keep[i] * x[leader[i]] + (1 - keep[i]) * own[i]
        d, a = 0, i
        while leader[a] >= 0:
            a, d = leader[a], d + 1
            want_rank[a] += 1
        assert root[i] == a and depth[i] == d
    assert (rank == want_rank).all()
    got = tree.flow_down(jnp.asarray(leader, jnp.int32), jnp.asarray(keep), jnp.asarray(own))
    assert np.allclose(got, x, atol=1e-5)


def test_long_run_no_cycles_span_held_and_layers_appear():
    w, o = long_run(4)
    assert o["cycle"].max() == 0 and o["dead"].max() == 0 and o["over"].max() == 0
    assert o["kids"].max() <= 12
    assert o["big"].max() > 40 and o["depth"].max() >= 3       # far more than one span: only possible through layers
    assert o["finite"].all() and o["plan"].max() < 1e-4 and o["pop"][-1] > 100
    seen = set(np.unique(o["kind"]))
    assert {EV["leader_rises"], EV["leader_dies"], EV["split"], EV["merge"]} <= seen
    named = o["kind"] == EV["leader_rises"]
    assert (o["a"][named] >= 0).all() and (o["b"][named] >= 0).all() and ((o["mag"] >= 0) & (o["mag"] <= 1)).all()


def test_replay_is_bit_identical():
    """A different compiled program (one season at a time) must tell exactly the same story."""
    _, o = long_run(4)
    w = begin()(jax.random.key(4))
    f = jax.jit(lambda w: toy.run(w, CFG, G, 13, look))
    for q in range(8):
        w, part = f(w)
        for k in part:
            assert (np.asarray(part[k]) == o[k][13 * q:13 * q + 13]).all(), k


def test_learned_plans_hold_up_against_a_fixed_split():
    """Four planets the training never saw. A smoke test: the measurement is `tools/leader_experiment.py --compare`."""
    fed = {f: np.array([long_run(s, f)[1]["fed"].sum() for s in range(500, 504)]) for f in (True, False)}
    print("person-weeks of food eaten, learned / fixed:", np.round(fed[False] / fed[True], 3))
    assert fed[False].sum() > .95 * fed[True].sum()
    assert not np.array_equal(fed[False], fed[True])


def small(n, **ppl):
    """n grown people at settlement 0 of an otherwise empty world with two linked settlements."""
    w = empty_world(CFG, jax.random.key(1))
    Q, S = CFG.max_people, CFG.max_sites
    al = jnp.arange(Q) < n
    p = w.ppl.replace(alive=al, uid=jnp.where(al, jnp.arange(Q) + 100, -1).astype(jnp.int32), born=jnp.full(Q, -30 * YEAR, jnp.int32),
                      site=jnp.where(al, 0, -1).astype(jnp.int32), health=al * .9)
    p = p.replace(**ppl)
    live = jnp.arange(S) < 2
    s = w.sites.replace(alive=live, cell=jnp.where(live, jnp.arange(S) * 3 + 5, -1).astype(jnp.int32), uid=jnp.where(live, jnp.arange(S), -1).astype(jnp.int32),
                        pop=jax.ops.segment_sum(p.alive * 1, jnp.where(p.alive, p.site, S), S + 1)[:S].astype(jnp.int32), fed=live * 1., warm=live * 1.,
                        link=w.sites.link.at[0, 0].set(1).at[1, 0].set(0), cost=w.sites.cost.at[:2, 0].set(1.))
    props = w.mats.props.at[jnp.array([2, 3]), 10].set(.2)
    return w.replace(ppl=p, sites=s, mats=w.mats.replace(props=props))


@functools.lru_cache
def initial():
    return jax.jit(lambda w: lead.init(w, CFG, G))


def linked(w, leader):
    """Give a small world a given tree as last week's memory."""
    w = initial()(w)
    leader = jnp.full(CFG.max_people, -1, jnp.int32).at[:len(leader)].set(jnp.array(leader, jnp.int32))
    root, _, rank = lead.stats(leader)
    m = {**w.learn.lead, "boss": leader, "rank": rank, "root": root}
    return w.replace(ppl=w.ppl.replace(leader=leader, rank=rank, root=root), learn=w.learn.replace(lead=m))


@functools.lru_cache
def fill():
    return jax.jit(lambda w, m: follow.succeed(w, m, 0))


@pytest.mark.parametrize("custom,heir", [(follow.HEIR, 2), (follow.MOST_FOLLOWED, 3), (follow.STRONGEST, 4)])
def test_succession_follows_the_custom(custom, heir):
    # 0 leads 1; 1 leads 2 (its child), 3 (has three followers) and 4 (the fighter)
    Q = CFG.max_people
    w = small(8, mum=jnp.full(Q, -1, jnp.int32).at[2].set(101), skill=jnp.zeros((Q, 10)).at[4, J["fight"]].set(.9))
    w = linked(w, [-1, 0, 1, 1, 1, 3, 3, 3])
    m = {**w.learn.lead, "custom": jnp.full(Q, custom, jnp.int32)}
    w = w.replace(ppl=w.ppl.replace(alive=w.ppl.alive.at[1].set(False)))
    leader, trust, _, dead, chosen, _ = fill()(w, m)
    assert bool(dead[1]) and np.flatnonzero(np.asarray(chosen)).tolist() == [heir]
    assert int(leader[heir]) == 0                               # takes the dead leader's place under the same lord
    assert all(int(leader[i]) == heir for i in (2, 3, 4) if i != heir)
    assert [int(leader[i]) for i in (5, 6, 7)] == [3, 3, 3]


def test_line_wiped_out_and_rows_reused():
    w = linked(small(6), [-1, 0, 1, 2, 3, 3])
    al = w.ppl.alive.at[jnp.array([1, 2])].set(False)
    uid = w.ppl.uid
    w2 = w.replace(ppl=w.ppl.replace(alive=al.at[2].set(True), uid=uid.at[2].set(999)))     # a newborn sits in a dead leader's row
    leader, *_ = fill()(w2, w.learn.lead)
    assert [int(x) for x in leader[:6]] == [-1, -1, -1, 0, 3, 3]


def test_temper_changes_plans_and_jobs_match_orders():
    w = small(200)
    te = jnp.zeros((CFG.max_people, 8))
    share = {}
    for name in ("bold", "curious", "patient"):
        v = linked(w.replace(ppl=w.ppl.replace(temper=te.at[0, T[name]].set(1.))), [-1])
        share[name] = np.asarray(policy.plans(v, v.learn.lead, policy.features(v, CFG, v.learn.lead), 0)[0][0])
    assert share["bold"][PL["raid"]] > 1.5 * share["patient"][PL["raid"]]
    assert share["curious"][PL["invent"]] > 1.5 * share["bold"][PL["invent"]]
    v = linked(w, [-1] + [0] * 199)
    order = jnp.broadcast_to(jnp.array([.3, .2, .1, .1, .1, .1, .05, .05]), (CFG.max_people, 8))
    job = np.asarray(jobs.assign(v, v.ppl.leader, jnp.ones(CFG.max_people), v.ppl.root, order, 3))[:200]
    n = np.bincount(job, minlength=10) / 200
    assert abs(n[J["farm"]] + n[J["forage"]] - .3) < .06 and abs(n[J["wood"]] - .2) < .05 and abs(n[J["fight"]] - .05) < .03
    skilled = v.replace(ppl=v.ppl.replace(skill=v.ppl.skill.at[:20, J["mine"]].set(1.)))
    job = np.asarray(jobs.assign(skilled, v.ppl.leader, jnp.ones(CFG.max_people), v.ppl.root, order, 3))[:200]
    assert (job[:20] == J["mine"]).mean() > 3 * (job[20:] == J["mine"]).mean()


def test_orders_bend_more_through_wilful_middlemen():
    w = small(6)
    plan = jnp.full((CFG.max_people, 8), 1 / 8).at[0].set(jnp.eye(8)[1])
    chain = jnp.full(CFG.max_people, -1, jnp.int32).at[1:6].set(jnp.arange(5))
    got = []
    for loyal in (1., -1.):
        v = w.replace(ppl=w.ppl.replace(temper=w.ppl.temper.at[:, T["loyal"]].set(loyal)))
        o, _ = jobs.orders(v, chain, jnp.full(CFG.max_people, .6), plan, plan * 0)
        got.append(np.asarray(o[1:6, 1]))
        assert (np.diff(got[-1]) < 0).all()                     # every layer loses some of the message
    assert got[0][-1] > got[1][-1] + .2


def test_trust_falls_when_promises_break():
    w = linked(small(4), [-1, 0, 0, 0])
    trust = jnp.full(CFG.max_people, .6)
    fine, hungry = trust, trust
    m1 = m2 = {**w.learn.lead, "hope": jnp.full(CFG.max_people, .9)}
    bad = w.replace(sites=w.sites.replace(fed=w.sites.fed * .3))
    for _ in range(12):
        fine, m1 = follow.trust_step(w, m1, w.ppl.leader, fine)
        hungry, m2 = follow.trust_step(bad, m2, w.ppl.leader, hungry)
    assert float(fine[1]) > .5 and float(hungry[1]) < .3


def test_raid_moves_goods_and_people_without_making_any():
    Q = CFG.max_people
    site = jnp.full(Q, -1, jnp.int32).at[:60].set(0).at[60:80].set(1)
    w = small(80, site=site, folk=jnp.where(jnp.arange(Q) < 60, 0., .5), skill=jnp.zeros((Q, 10)).at[:60, J["fight"]].set(.8),
              temper=jnp.zeros((Q, 8)).at[0, T["bold"]].set(1.).at[0, T["greedy"]].set(1.).at[0, T["harsh"]].set(.5))
    w = linked(w, [-1] + [0] * 5 + [1 + i // 11 for i in range(54)] + [-1] + [60] * 5 + [61] * 5 + [62] * 5 + [63] * 4)
    w = w.replace(ppl=w.ppl.replace(job=jnp.where(jnp.arange(Q) < 60, J["fight"], J["farm"])),
                  sites=w.sites.replace(stock=w.sites.stock.at[1, 2].set(10.)))
    m = {**w.learn.lead, "fare": w.learn.lead["fare"].at[0].set(.2)}
    head = jnp.full(CFG.max_sites, -1, jnp.int32).at[0].set(0).at[1].set(60)
    f = jax.jit(lambda k: raid.raids(w, CFG, m, w.ppl.leader, jnp.full(Q, .7), head, k))
    won = beaten = 0
    for k in range(24):                                         # the weekly tree keys allow each direction half the time
        v, leader, trust, _, out = f(jnp.uint32(k))
        assert abs(float(v.sites.stock.sum()) - 10.) < 1e-3
        assert int(v.sites.pop.sum()) == int(v.ppl.alive.sum()) <= 80
        q = leader
        for _ in range(8):
            q = jnp.where(q >= 0, q[jnp.clip(q, 0)], -1)
        assert int((q >= 0).sum()) == 0
        if bool(out["won"][0]):
            won += 1
            assert float(v.sites.stock[0, 2]) > .5
            beaten += bool(out["taken_by_me"][0]) and int(lead.stats(leader)[0][60]) == 0
    assert won >= 5 and beaten >= 1
    peaceful = {**m, "fare": m["fare"].at[0].set(1.)}
    calm = w.replace(ppl=w.ppl.replace(temper=w.ppl.temper * 0), sites=w.sites.replace(stock=w.sites.stock * 0))
    quiet = jax.jit(lambda k: raid.raids(calm, CFG, peaceful, w.ppl.leader, jnp.full(Q, .7), head, k)[4]["go"].any())
    assert not any(bool(quiet(jnp.uint32(k))) for k in range(6))


def test_tribute_and_relief_conserve_goods_but_for_the_carriers():
    Q = CFG.max_people
    w = small(20, site=jnp.full(Q, -1, jnp.int32).at[:10].set(0).at[10:20].set(1))
    w = linked(w, [-1] * 10 + [0] + [-1] * 9)
    head = jnp.full(CFG.max_sites, -1, jnp.int32).at[0].set(0).at[1].set(10)
    s0 = jnp.zeros_like(w.sites.stock).at[0, 2].set(5.).at[1, 5].set(3.)
    v = raid.tribute(w.replace(sites=w.sites.replace(stock=s0)), CFG, w.ppl.leader, head)
    assert float(v.sites.stock[1, 2]) > .05                     # the hungry vassal is fed
    assert 0 < float(v.sites.stock[0, 5]) < .1                  # and sends a little ore up
    assert abs(float(v.sites.stock[:, 5].sum()) - 3) < 1e-3 and 4.8 < float(v.sites.stock[:, 2].sum()) <= 5.0001
