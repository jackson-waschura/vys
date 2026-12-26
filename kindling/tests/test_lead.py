import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kindling import lead
from kindling.core import events, grid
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
            "b": w.ev.b, "mag": w.ev.mag, "fed": (w.sites.pop * w.sites.fed).sum(), "trust": (p.trust * has).sum() / jnp.maximum(has.sum(), 1),
            "job": p.job.astype(jnp.int8), "who": jnp.where(p.alive & (follow.age(p, w.step) > follow.GROWN), p.uid, -1)}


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
    job = np.asarray(jobs.assign(v, v.ppl.leader, jnp.ones(CFG.max_people), order, 3))[:200]
    n = np.bincount(job, minlength=10) / 200
    assert abs(n[J["farm"]] + n[J["forage"]] - .3) < .06 and abs(n[J["wood"]] - .2) < .05 and abs(n[J["fight"]] - .05) < .03
    skilled = v.replace(ppl=v.ppl.replace(skill=v.ppl.skill.at[:20, J["mine"]].set(1.)))
    job = np.asarray(jobs.assign(skilled, v.ppl.leader, jnp.ones(CFG.max_people), order, 3))[:200]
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


# ---- adversarial: hostile worlds, wholesale turnover, ownership and types

@functools.lru_cache
def one_week():
    return jax.jit(lambda w, k: lead.step(w.replace(ev=events.clear(w.ev)), CFG, G, k))


def faults(w):
    p, s, ev = w.ppl, w.sites, w.ev
    bad = [f"{jax.tree_util.keystr(k)} not finite" for k, v in jax.tree_util.tree_leaves_with_path(w)
           if jnp.issubdtype(v.dtype, jnp.floating) and not np.isfinite(np.asarray(v)).all()]
    f = toy.forest_faults(p.leader, p.alive, follow.span(w.learn.lead["craft"], p.temper))
    bad += [f"cycles, dead links, over-full: {f}"] if any(f) else []
    bad += [n for n in ("trust", "health") if float(getattr(p, n).min()) < 0 or float(getattr(p, n).max()) > 1]
    bad += ["plan"] if float(jnp.abs(p.plan.sum(1) - 1).max()) > 1e-3 or float(p.plan.min()) < 0 else []
    bad += ["negative stock"] if float(s.stock.min()) < 0 else []
    head, jobs_ = np.asarray(s.head), np.asarray(p.job)
    bad += ["dead head"] if not np.asarray(p.alive)[head[head >= 0]].all() else []
    bad += ["job"] if jobs_.min() < 0 or jobs_.max() > 9 or jobs_[~np.asarray(p.alive)].any() else []
    n = int(ev.n)
    k, a, b, m = (np.asarray(x[:n]) for x in (ev.kind, ev.a, ev.b, ev.mag))
    bad += ["event"] if n and (a.min() < 0 or m.min() < 0 or m.max() > 1 or (b[k != EV["collapse"]] < 0).any()) else []
    return bad


def hostile(name):
    w = toy.make(CFG, G, jax.random.key(1), 12, 36)
    p, s, Q, S = w.ppl, w.sites, CFG.max_people, CFG.max_sites
    at = lambda x: jnp.asarray(x, jnp.int32)
    full = p.replace(alive=jnp.ones(Q, bool), uid=at(jnp.arange(Q)), site=at(jnp.arange(Q) % S))
    return {
        "nothing": lambda: empty_world(CFG, jax.random.key(0)),
        "everyone dead": lambda: w.replace(ppl=p.replace(alive=p.alive & False)),
        "every row taken": lambda: w.replace(ppl=full, sites=s.replace(pop=at(jnp.bincount(full.site, length=S)))),
        "one city": lambda: w.replace(ppl=full.replace(site=full.site * 0), sites=s.replace(alive=jnp.arange(S) < 1, pop=at((jnp.arange(S) < 1) * Q))),
        "all extreme": lambda: w.replace(ppl=p.replace(temper=jnp.sign(p.temper), job=p.job * 0 + J["fight"])),
        "absurd riches": lambda: w.replace(sites=s.replace(stock=s.stock * 0 + 2e5, value=s.value + 2000., machine=s.machine * 0, count=s.count + 1e4)),
        "endless winter": lambda: w.replace(causes=w.causes.replace(year_scale=jnp.float32(20)), sky=w.sky.replace(temp=w.sky.temp * 0 - 90)),
        "notes in dead rows": lambda: w.replace(ppl=p.replace(skill=jnp.where(p.alive[:, None], p.skill, 1e6))),
    }[name]()


@pytest.mark.parametrize("name", ["nothing", "everyone dead", "every row taken", "one city", "all extreme", "absurd riches",
                                  "endless winter", "notes in dead rows"])
def test_hostile_worlds_stay_sane(name):
    w = initial()(hostile(name))
    for t in range(15):
        w = one_week()(w, jax.random.key(t))
        assert not faults(w), (t, faults(w))
        w = w.replace(step=w.step + 1)


def test_step_keeps_types_and_writes_only_what_it_may():
    """A weakly typed output once made every scan over the real world compile twice (minutes)."""
    w = initial()(toy.make(CFG, G, jax.random.key(2), 12, 36))
    out = one_week()(w, jax.random.key(0))
    leaves = lambda t: dict((jax.tree_util.keystr(k), v) for k, v in jax.tree_util.tree_leaves_with_path(t))
    a, b = leaves(w), leaves(out)
    assert a.keys() == b.keys()
    assert not [k for k in a if (a[k].shape, a[k].dtype) != (b[k].shape, b[k].dtype)]
    mine = (".learn.lead", ".ppl.leader", ".ppl.trust", ".ppl.plan", ".ppl.rank", ".ppl.root", ".ppl.job")
    assert not [k for k in a if k.startswith(mine) and (getattr(a[k], "weak_type", False) or getattr(b[k], "weak_type", False))]
    may = mine + (".ev", ".ppl.fame", ".sites.head", ".sites.stock", ".sites.pop", ".ppl.alive", ".ppl.health", ".ppl.site")
    assert not [k for k in a if not k.startswith(may) and k != ".key" and not np.array_equal(np.asarray(a[k]), np.asarray(b[k]))]


@functools.lru_cache
def upheaval():
    """People die, are born into dead people's rows and move at random: far worse than any real week."""
    Q, S = CFG.max_people, CFG.max_sites

    @jax.jit
    def f(w, key, rate):
        p, k = w.ppl, jax.random.split(key, 8)
        u = lambda i: jax.random.uniform(k[i], (Q,))
        alive = p.alive & (u(0) >= rate)
        born = ~alive & (u(1) < 2 * rate)
        new = lambda x, old: jnp.where(born, x, old).astype(jnp.int32)
        site = jnp.where(born | (u(2) < .05), jax.random.randint(k[3], (Q,), 0, S), p.site).astype(jnp.int32)
        alive = alive | born
        p = p.replace(alive=alive, site=site, uid=new(w.next_uid + jnp.cumsum(born) - 1, p.uid), born=new(w.step - u(4) * 50 * YEAR, p.born),
                      mum=new(p.uid[jax.random.randint(k[5], (Q,), 0, Q)], p.mum), health=jnp.where(alive, .8, 0.),
                      temper=jnp.where(born[:, None], jax.random.uniform(k[6], (Q, 8), minval=-1., maxval=1.), p.temper))
        pop = jax.ops.segment_sum(alive * 1, jnp.where(alive, site, S), S + 1)[:S].astype(jnp.int32)
        s = w.sites.replace(pop=pop, alive=pop > 0, fed=jax.random.uniform(k[7], (S,)), stock=w.sites.stock + .05)
        return w.replace(ppl=p, sites=s, next_uid=(w.next_uid + born.sum()).astype(jnp.int32))
    return f


@pytest.mark.parametrize("rate", [.02, .3])
def test_wholesale_turnover_never_breaks_the_forest_or_makes_goods(rate):
    w = initial()(toy.make(CFG, G, jax.random.key(3), 12, 36))
    total = lambda w: np.asarray(w.sites.stock, np.float64).sum()
    for t in range(80):
        w = upheaval()(w, jax.random.key(t), rate)
        before, dead = total(w), np.asarray(~w.ppl.alive)
        w = one_week()(w, jax.random.key(t))
        assert not faults(w), (t, faults(w))
        assert total(w) <= before * (1 + 1e-7) + 1e-3
        assert np.asarray(~w.ppl.alive)[dead].all()                 # raids kill; nobody is raised from the dead
        w = w.replace(step=w.step + 1)


def test_people_keep_their_craft():
    """Same person, same crew, similar orders: most must hold the same job a year later (a reshuffle would leave ~25%)."""
    o = long_run(4)[1]
    job, uid = o["job"], o["who"]
    same = (uid[YEAR:] == uid[:-YEAR]) & (uid[YEAR:] >= 0)
    assert (job[YEAR:] == job[:-YEAR])[same].mean() > .55


def test_busy_week_keeps_the_biggest_news():
    ev = empty_world(CFG, jax.random.key(0)).ev
    n = 40
    ev = ev.replace(n=jnp.int32(12))
    out = lead._tell(ev, (EV["leader_dies"], jnp.ones(n, bool), jnp.zeros(n, jnp.int32), jnp.arange(n), 0, jnp.linspace(0, 1, n), 0.),
                     (EV["conquest"], jnp.arange(5) == 3, 0, jnp.arange(5), 1, .1, 2.))
    assert int(out.n) == 16
    assert sorted(np.asarray(out.kind[12:]).tolist()) == sorted([EV["conquest"]] + [EV["leader_dies"]] * 3)
    assert set(np.asarray(out.a[12:]).tolist()) == {3, 37, 38, 39}


def test_hungry_bold_leader_calls_people_to_arms():
    Q = CFG.max_people
    site = jnp.full(Q, -1, jnp.int32).at[:60].set(0).at[60:80].set(1)
    w = small(80, site=site, folk=jnp.where(jnp.arange(Q) < 60, 0., .5),
              temper=jnp.zeros((Q, 8)).at[0, T["bold"]].set(1.).at[0, T["greedy"]].set(1.))
    w = linked(w, [-1] + [0] * 5 + [1 + i // 11 for i in range(54)] + [-1] + [60] * 5 + [61] * 5 + [62] * 5 + [63] * 4)
    w = w.replace(ppl=w.ppl.replace(job=jnp.where(w.ppl.alive, J["farm"], 0)), sites=w.sites.replace(stock=w.sites.stock.at[1, 2].set(10.)))
    m = {**w.learn.lead, "fare": w.learn.lead["fare"].at[0].set(.2)}
    head = jnp.full(CFG.max_sites, -1, jnp.int32).at[0].set(0).at[1].set(60)
    f = jax.jit(lambda m: raid.raids(w, CFG, m, w.ppl.leader, jnp.full(Q, .7), head, 5)[3])
    for _ in range(6):                                          # nobody is a fighter yet, so no raid can start
        m = f(m)
    assert float(m["muster"][0]) >= 4 and float(m["muster"][1]) == 0
    x = policy.features(w, CFG, m)
    calm = policy.plans(w, {**m, "call": m["call"] * 0}, x, 0)[0][0, PL["raid"]]
    assert float(policy.plans(w, m, x, 0)[0][0, PL["raid"]]) > 4 * float(calm)
    for _ in range(20):                                         # a chance that never comes sends them home for half a year
        m = f(m)
    assert int(m["raid_after"][0]) > int(w.step)


def test_describe_leader_says_what_drives_them():
    w = linked(small(4, temper=jnp.zeros((CFG.max_people, 8)).at[0, T["bold"]].set(1.)), [-1, 0, 0, 0])
    text = lead.describe_leader(w, 0)
    assert "Bold" in text and "Leads 3 people, 3 of them directly" in text and "toward raid" in text and "arms" not in text
    m = {**w.learn.lead, "muster": w.learn.lead["muster"].at[0].set(3.)}
    w = w.replace(learn=w.learn.replace(lead=m), sites=w.sites.replace(head=w.sites.head.at[0].set(0)))
    assert "calling people to arms" in lead.describe_leader(w, 0)
    assert lead.describe_leader(w, 9) == "Dead."


def test_loyalty_is_years_of_trust_and_outlives_the_leader():
    w = linked(small(6), [-1, 0, 0, 0, 0, 0])
    Q = CFG.max_people
    f = jax.jit(lambda m, t: follow.trust_step(w, m, w.ppl.leader, t))
    m, trust = {**w.learn.lead, "bond": jnp.zeros(Q), "hope": jnp.full(Q, .9)}, jnp.full(Q, .8)
    seen = []
    for _ in range(5 * YEAR):
        trust, m = f(m, trust)
        seen.append(float(m["bond"][1]))
    assert seen[YEAR] < .35 and seen[-1] > 1.5 * seen[YEAR]             # it takes years
    lost = w.replace(ppl=w.ppl.replace(alive=w.ppl.alive.at[0].set(False), trust=trust))
    kept = fill()(lost, m)[1]
    fresh = fill()(lost, {**m, "bond": m["bond"] * 0})[1]
    assert float(kept[1:6].mean()) > float(fresh[1:6].mean()) + .05     # an old people takes to the heir, a new one wavers


def neighbours(n0, n1, n2, **temper):
    """Three settlements in a row, 0 - 1 - 2, each under its own first row; every grown person of 0 and 1 bears arms."""
    Q, S = CFG.max_people, CFG.max_sites
    n = n0 + n1 + n2
    site = jnp.where(jnp.arange(Q) < n0, 0, jnp.where(jnp.arange(Q) < n0 + n1, 1, jnp.where(jnp.arange(Q) < n, 2, -1))).astype(jnp.int32)
    te = jnp.zeros((Q, 8))
    for k, v in temper.items():
        te = te.at[:, T[k]].set(v)
    w = small(n, site=site, temper=te, folk=jnp.where(site == 2, .5, 0.))
    live = jnp.arange(S) < 3
    s = w.sites.replace(alive=live, cell=jnp.where(live, jnp.arange(S) * 3 + 5, -1).astype(jnp.int32), uid=jnp.where(live, jnp.arange(S), -1).astype(jnp.int32),
                        link=w.sites.link.at[0, 0].set(1).at[1, 0].set(0).at[1, 1].set(2).at[2, 0].set(1), cost=w.sites.cost.at[:3, :2].set(1.),
                        fed=live * 1., warm=live * 1., pop=jax.ops.segment_sum(w.ppl.alive * 1, jnp.where(site >= 0, site, S), S + 1)[:S].astype(jnp.int32))
    w = w.replace(sites=s, ppl=w.ppl.replace(job=jnp.where(site == 2, J["farm"], J["fight"]) * w.ppl.alive))
    head = jnp.full(S, -1, jnp.int32).at[0].set(0).at[1].set(n0).at[2].set(n0 + n1)
    return w, head


def fight(w, head, one_chief, mem=None, weeks=16):
    """Outcomes of a season of raids from the same start, with settlement 0 sworn to the head of 1 or not."""
    h = np.asarray(head)
    lead_ = np.full(CFG.max_people, -1)
    site = np.asarray(w.ppl.site)
    for s in range(3):
        rows = np.flatnonzero(site == s)
        lead_[rows[1:]] = [rows[0] if i < 10 else rows[1 + (i - 10) // 10] for i in range(len(rows) - 1)]
    if one_chief:
        lead_[h[0]] = h[1]
    job = w.ppl.job
    w = linked(w, lead_[:int((site >= 0).sum())])
    w = w.replace(ppl=w.ppl.replace(job=job))              # `init` had handed out other work
    m = {**w.learn.lead, **(mem or {})}
    f = jax.jit(lambda k: raid.raids(w, CFG, m, w.ppl.leader, jnp.full(CFG.max_people, .8), head, k))
    return w, [f(jnp.uint32(k)) for k in range(weeks)]


def test_a_chief_marches_with_all_his_villages():
    w, head = neighbours(20, 40, 40, bold=.6, greedy=.6)
    w = w.replace(sites=w.sites.replace(stock=w.sites.stock.at[2, 2].set(8.)))
    alone, both = (fight(w, head, c)[1] for c in (False, True))
    taken = lambda runs: sum(bool(r[4]["taken_by_me"][1]) for r in runs)
    assert taken(both) > taken(alone)                                    # with the second village's men they need not even fight
    assert any(bool(r[4]["won"][1]) for r in alone)
    for v, leader, *_ in alone + both:
        q = leader
        for _ in range(8):
            q = jnp.where(q >= 0, q[jnp.clip(q, 0)], -1)
        assert int((q >= 0).sum()) == 0 and abs(float(v.sites.stock.sum()) - 8.) < 1e-3


def test_the_hopeless_submit_without_a_fight():
    w, head = neighbours(4, 90, 8, greedy=.5, bold=-.3)
    w = w.replace(sites=w.sites.replace(stock=w.sites.stock.at[2, 2].set(2.)))
    runs = [r for r in fight(w, head, False)[1] if bool(r[4]["go"][1])]
    assert runs and all(bool(r[4]["bloodless"][1]) for r in runs)
    for v, leader, _, _, out in runs:
        assert np.asarray(v.ppl.alive & (v.ppl.site == 2)).sum() == 8                       # nobody dies or is dragged off
        assert int(out["root"][1]) == int(lead.stats(leader)[0][head[2]])                    # and they have a new lord


def test_old_scores_and_trade_weigh_on_war():
    w, head = neighbours(4, 22, 40)
    w = w.replace(sites=w.sites.replace(stock=w.sites.stock.at[2, 2].set(.5)))
    S = CFG.max_sites
    count = lambda w, m=None: sum(bool(r[4]["go"][1]) for r in fight(w, head, False, m)[1])
    sore = {"sore": jnp.zeros(S).at[1].set(1.), "foe": jnp.full(S, -1, jnp.int32).at[1].set(2)}
    friends = w.replace(sites=w.sites.replace(traded=w.sites.traded.at[1, 1].set(5.)))
    assert count(w, sore) > count(w) >= count(friends)


def test_leaders_send_porters_where_trade_pays():
    w = small(60, site=jnp.where(jnp.arange(CFG.max_people) < 60, jnp.arange(CFG.max_people) % 2, -1).astype(jnp.int32))
    s = w.sites.replace(value=w.sites.value.at[0, 5].set(1.).at[1, 5].set(200.))
    pay = lambda t: np.asarray(policy.trade_pay(w.replace(sites=s.replace(stock=s.stock.at[0, 5].set(t)))))
    assert pay(0.).max() == 0 and (pay(5.)[:2] > 3).all() and pay(5.)[2:].max() == 0


def test_a_conquered_village_stays_while_the_lord_is_strong():
    """An oath sworn at sword point used to be forgotten within weeks, and the same place was conquered again and again."""
    w, head = neighbours(4, 90, 8, greedy=.5, bold=-.3)
    w = w.replace(sites=w.sites.replace(stock=w.sites.stock.at[2, 2].set(2.)))
    S, Q = CFG.max_sites, CFG.max_people
    def held(strong):
        rows = [r for r in fight(w, head, False)[1] if bool(r[4]["taken_by_me"][1])]
        assert rows
        v, leader, trust, m, out = rows[0]
        if not strong:
            v = v.replace(ppl=v.ppl.replace(health=jnp.where(v.ppl.site == 1, .1, v.ppl.health)))      # sickness in the lord's town
        _, l2, _, _, o2 = jax.jit(lambda k: raid.raids(v, CFG, {**m, "raid_after": jnp.full(S, 10**6)}, leader, trust, head, k))(jnp.uint32(3))
        f = jax.jit(lambda k: follow.choose(v, CFG, G, m, l2, jnp.full(Q, .2), head, k, o2["awe"])[0][head[2]])
        return float(o2["awe"][2]), sum(int(f(jnp.uint32(k))) >= 0 for k in range(40))
    (a1, n1), (a0, n0) = held(True), held(False)
    assert a1 > .6 and a0 < .4 and n1 > n0 + 10
