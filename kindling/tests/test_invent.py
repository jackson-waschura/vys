import functools

import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from kindling import invent
from kindling.core import config as K, events, know as kn
from kindling.core.config import Cfg
from kindling.core.names import EV, J, PART, PARTS
from kindling.core.state import Design, empty_world
from kindling.invent import edits, library, means, spread, yard
from kindling.workshop import evaluate, testbed
from kindling.workshop.physics import measure

jax.config.update("jax_compilation_cache_dir", str(pathlib.Path(__file__).parents[1] / ".jax_cache"))      # compiling the step is most of the time here
CFG = Cfg(16, 256, 6, 64, 32, 4)
STOCK = jnp.array([0, 1, 4, 5, 6, 8])                # wood, fibre, granite, limestone, clay, coal in the raw testbed


def world(seed=0, tinker=6.):
    """Four villages of 40 on a river with wind, enough stuff in store, and nothing invented yet."""
    S, Q, n = CFG.max_sites, CFG.max_people, 160
    s, q = jnp.arange(S), jnp.arange(Q)
    on, al = s < 4, q < n
    w = empty_world(CFG, jax.random.key(seed))
    w = w.replace(
        step=jnp.int32(2000), next_uid=jnp.int32(n), mats=testbed.mats(True), water=w.water.replace(speed=w.water.speed + 1.8),
        sky=w.sky.replace(wind=w.sky.wind + 6, temp=w.sky.temp + 9),
        ppl=w.ppl.replace(alive=al, uid=jnp.where(al, q, -1), site=jnp.where(al, q % 4, -1), health=al * 1., job=jnp.where(q % 12 < 4, J["invent"], J["work"]),
                          temper=jax.random.uniform(jax.random.key(3), (Q, 8), minval=-1)),
        sites=w.sites.replace(alive=on, uid=jnp.where(on, s, -1), cell=s * 3, pop=on * 40, labour=(on[:, None] * jnp.ones((S, 10))).at[:, J["invent"]].mul(tinker),
                              want=on[:, None] * jnp.ones((S, 8)) * .5, stock=jnp.zeros((S, K.N_MATS)).at[:4, STOCK].set(5.)))
    return invent.init(w, CFG, None)


@jax.jit
def weeks(w):
    def one(w, _):
        w = invent.step(w.replace(ev=events.clear(w.ev)), CFG, None, jax.random.fold_in(w.key, w.step))
        return w.replace(step=w.step + 1), w.ev
    return jax.lax.scan(one, w, length=8)


def years(w, n):
    out = []
    for _ in range(int(n * 6.5)):
        w, ev = weeks(w)
        ev = jax.device_get(ev)
        out += [(int(ev.kind[t, i]), int(ev.a[t, i]), int(ev.b[t, i])) for t in range(8) for i in range(int(ev.n[t]))]
    return w, out


@functools.lru_cache
def seven_years():
    return years(world(), 7)


def quern():
    """A crank handle and a millstone on one axle, held by a beam."""
    part, ori, mat = (np.zeros(K.DESIGN_SHAPE, np.int32) for _ in range(3))
    for x, p, m in ((0, "handle", 0), (1, "stone", 4)):
        part[x, 0, 1], ori[x, 0, 1], mat[x, 0, 1] = PART[p], 0, m
    return Design(jnp.asarray(part), jnp.asarray(ori), jnp.asarray(mat))


@functools.lru_cache
def measured():
    return jax.jit(evaluate)(quern(), testbed.mats(True), world().causes)


def plant(w, slot, **row):
    lib, p = w.lib, measured()
    put = lambda x, v: x.at[slot].set(v)
    row = dict(alive=True, maker=0, maker_uid=0, site=0, step=w.step, knowers=1) | row
    return w.replace(lib=lib.replace(design=jax.tree.map(put, lib.design, quern()), prof=jax.tree.map(put, lib.prof, p), **{k: put(getattr(lib, k), v) for k, v in row.items()}))


def teach(w, row, slot):
    return w.replace(ppl=w.ppl.replace(know=w.ppl.know.at[row].set(kn.bit(jnp.int32(slot), w.ppl.know.shape[1]))))


def knows(w, slot):
    return np.asarray(kn.has(w.ppl.know, jnp.full(w.ppl.know.shape[0], slot)) & w.ppl.alive)


def test_people_invent_working_machines_from_what_they_have():
    w, ev = seven_years()
    made = [e for e in ev if e[0] in (EV["invention"], EV["first_of_kind"])]
    lib = jax.device_get(w.lib)
    assert len(made) >= 3 and made[0][0] == EV["first_of_kind"]
    assert len(made) == invent.report(w)["inventions"]
    fits = np.asarray(means.fit(w.mats.props))
    fame, uid = np.asarray(w.ppl.fame), np.asarray(w.ppl.uid)
    for _, d, who in made:
        assert who in uid and fame[uid == who][0] > 0
        if not lib.alive[d]:
            continue
        part, mat = lib.design.part[d], lib.design.mat[d]
        assert lib.prof.ok[d] and lib.prof.effect[d].max() > 0
        assert set(np.unique(mat[part > 0])) <= set(np.asarray(STOCK).tolist())
        # every sort of part is either primitive or something in store is fit for it
        assert all(means.PRIMITIVE[p] or fits[p][np.asarray(STOCK)].any() for p in np.unique(part[part > 0]))
    alive = np.flatnonzero(lib.alive)
    assert (lib.knowers[alive] > 0).any()
    for d in alive:
        assert lib.maker_uid[d] >= 0 and all(p == -1 or (lib.alive[p] and p != d) for p in lib.parent[d])


def test_same_seed_same_history_and_other_seed_another():
    a, b, c = (years(world(s), 1)[0] for s in (1, 1, 2))
    raw = lambda w: [np.asarray(x) for x in jax.tree.leaves(w.replace(key=0))]
    assert all(np.array_equal(x, y) for x, y in zip(raw(a), raw(b)))
    assert not all(np.array_equal(x, y) for x, y in zip(raw(a), raw(c)))
    for x in raw(seven_years()[0]):
        assert not np.issubdtype(x.dtype, np.floating) or np.isfinite(x).all()


def test_nobody_there_nothing_invented_and_more_hands_more_tries():
    w = world()
    empty = w.replace(ppl=w.ppl.replace(alive=w.ppl.alive & False, site=w.ppl.site * 0 - 1))
    assert invent.report(years(empty, 1)[0])["prototypes"] == 0
    few, many = (invent.report(years(world(tinker=t), 1)[0])["prototypes"] for t in (.05, 6.))
    assert many > 2 * few > 0                                                           # the bench has only so many places a week


def idle(w):
    """Nobody has time for inventing, so what is known can only be passed on. A few hands are free to mind machines."""
    return w.replace(sites=w.sites.replace(labour=(w.sites.labour * 0).at[:, J["work"]].set(4. * w.sites.alive), want=w.sites.want * 0 + .02))


def test_know_how_dies_with_the_last_who_had_it_and_is_worked_out_from_machines_and_gifts():
    slot, gift = 5, 7
    w = plant(idle(world()), gift, maker=-1, maker_uid=-1, site=2, knowers=0)
    w = teach(plant(w, slot), 1, slot)                                      # person 1 lives at site 1
    si = w.sites
    w = w.replace(sites=si.replace(machine=si.machine.at[1, 0].set(slot), count=si.count.at[1, 0].set(3.)))
    w, ev = years(w, .5)
    assert not any(k == EV["knowhow_lost"] for k, *_ in ev) and knows(w, slot).any()
    w = w.replace(ppl=w.ppl.replace(alive=w.ppl.alive & ~jnp.asarray(knows(w, slot))))
    w, ev = years(w, .5)
    assert (EV["knowhow_lost"], slot) in [e[:2] for e in ev]
    assert bool(w.lib.alive[slot])                                                      # it still stands there
    w, _ = years(w, 16)
    got = knows(w, slot)
    assert got.any() and invent.report(w)["by_study"] >= 2
    assert set(np.asarray(w.ppl.site)[knows(w, gift)]) == {2}                           # and what a god left in a field at site 2
    # with the machine gone as well as the people, the blueprint is gone for good
    w = w.replace(ppl=w.ppl.replace(alive=w.ppl.alive & ~jnp.asarray(got)), sites=w.sites.replace(machine=w.sites.machine * 0 - 1, count=w.sites.count * 0))
    w, _ = years(w, .5)
    assert not w.lib.alive[slot]


def test_know_how_travels_with_trade():
    slot = 9
    w = idle(world())
    w = plant(w, slot)
    w = teach(w, jnp.arange(0, 160, 4), slot)                                           # all of site 0 can make it
    si = w.sites
    link = si.link.at[1, 0].set(0)
    w = w.replace(sites=si.replace(link=link, traded=si.traded.at[1, 0].set(20.), machine=si.machine.at[0, 0].set(slot), count=si.count.at[0, 0].set(3.),
                                   want=si.want.at[:2].set(.5)))
    w, _ = years(w, 9)
    at = set(np.asarray(w.ppl.site)[knows(w, slot)])
    assert 1 in at and not at & {2, 3} and invent.report(w)["by_trade"] >= 1


def test_news_comes_with_visitors_and_sooner_to_those_who_need_it():
    """Site 0 has a quern. Nothing is traded. 1 and 2 are near and 3 is weeks away; 1 and 3 long for flour, 2 does not."""
    slot, D, S = 9, CFG.max_designs, CFG.max_sites
    w = teach(plant(idle(world()), slot), jnp.arange(0, 160, 4), slot)
    si = w.sites
    w = w.replace(sites=si.replace(link=si.link.at[1:4, 0].set(0), cost=si.cost.at[1:4, 0].set(jnp.array([.3, .3, 12.])), traded=si.traded * 0))
    known = jnp.zeros((S, w.ppl.know.shape[1]), jnp.uint32).at[0].set(kn.bit(jnp.int32(slot), w.ppl.know.shape[1]))
    need = jnp.zeros((S, 8)).at[jnp.array([1, 3]), 0].set(9.)
    air = w.learn.invent["air"].at[:, 0].add(1e-6)
    f = lambda key: spread.go_round(w, CFG, key, known, known, jnp.zeros(D, jnp.int32), air, need)[1]
    got = np.asarray(jax.jit(jax.vmap(f))(jax.random.split(jax.random.key(1), 4000))).mean(0)
    assert got[1] > 1.5 * got[2] > 0 and got[1] > 5 * got[3] and got[0] == 0 and got[4:].max() == 0


def test_only_dead_or_useless_blueprints_go_and_leave_no_trace():
    D = CFG.max_designs
    w = world()
    w = w.replace(step=w.step + 500, lib=w.lib.replace(alive=w.lib.alive | True, step=w.lib.step * 0 + 10, maker=w.lib.maker * 0, maker_uid=w.lib.maker_uid * 0,
                                                      parent=jnp.stack([jnp.arange(D) - 1, jnp.arange(D) * 0 - 1], 1)))
    knowers, live, tops = jnp.full(D, 5).at[3].set(0).at[4].set(0).at[10].set(1), jnp.zeros(D, jnp.int32).at[4].set(2), jnp.ones(D, jnp.int32).at[10].set(0)
    gone, _ = library.give_up(w, knowers, live, live * 0, tops, 2)
    assert set(np.flatnonzero(gone)) == {3, 10}                                         # 4 is unknown but stands; 10 serves nowhere
    w = w.replace(ppl=w.ppl.replace(know=~w.ppl.know))
    v = library.strike(w, gone)
    bits = np.asarray(kn.unpack(v.ppl.know, D))
    assert not bits[:, [3, 10]].any() and bits[:, 4].all()
    assert not np.isin(np.asarray(v.lib.parent), [3, 10]).any() and v.lib.parent[6, 0] == 5


def test_kinds_and_names_come_from_what_was_measured():
    p = measured()
    assert bool(p.ok)
    kind = invent.kind_text(int(invent.kind_of(p, yard.has_handle(quern()))))
    assert kind.startswith("hand ")
    assert invent.name_design(quern(), p, "Oru", "Tamby").startswith("Oru's ") and invent.name_design(quern(), p, "Oru", "Tamby").endswith(" of Tamby")
    # what turns only when a cold wind blows is a windmill, fire or no fire
    frost = p.replace(effect=p.effect.at[:7].set(0.), fuel=p.fuel + 100)
    assert int(yard.source_of(frost, jnp.bool_(False))[int(jnp.argmax(p.effect[7]))]) == yard.WIND
    # an unhandled thing that runs the same in still air on fuel is driven by fire
    assert int(yard.source_of(p.replace(fuel=p.fuel + 100), jnp.bool_(False))[0]) in (yard.FIRE,)


def test_what_melts_nothing_is_no_furnace_and_runs_are_paid_for():
    p = measured()
    fire = p.replace(effect=jnp.zeros_like(p.effect).at[:, 4].set(2.).at[:, 5].set(.05), temp=jnp.full_like(p.temp, 1100.), fuel=p.fuel + 100)
    text = lambda p: invent.kind_text(int(invent.kind_of(p, jnp.bool_(False))))
    assert "furnace" in text(fire) and "furnace" not in text(fire.replace(temp=fire.temp * 0 + 600.))
    # a machine of four jobs of which one is wanted takes a whole crew for that one
    g, run = jnp.array([4., 4., 4., 4., 0, 0, 0, 0]), jnp.array([1.2, 0.])
    u, _ = yard.saving(g, 0., run, 0., jnp.zeros(8).at[2].set(9.), 0., 2., 9.)
    assert abs(float(u) - (4 * float(yard.minded(run, 9.)) - 1.2)) < 1e-4


def test_changes_keep_to_the_parts_and_stuffs_on_hand():
    open_ = jnp.asarray(means.PRIMITIVE)
    stuff = jnp.zeros((len(PARTS), K.N_MATS)).at[:, jnp.array([0, 4])].set(1.)
    go = jax.jit(jax.vmap(lambda k: invent.mutate(k, quern(), open_, stuff)))
    d = jax.device_get(go(jax.random.split(jax.random.key(0), 200)))
    full = d.part > 0
    assert full.any((1, 2, 3)).all() and (d.part < len(PARTS)).all() and (d.orient[full] < 6).all()
    assert set(np.unique(d.part)) <= set(np.flatnonzero(means.PRIMITIVE)) | {0, PART["stone"]}
    assert set(np.unique(d.mat[full])) <= {0, 4}
    assert (np.asarray([(d.part[i] != np.asarray(quern().part)).any() or (d.mat[i] != np.asarray(quern().mat)).any() or (d.orient[i] != np.asarray(quern().orient)).any()
                        for i in range(200)])).mean() > .8


def test_nothing_in_the_step_adds_floats_in_an_order_a_gpu_may_change():
    """Also inside gradients: the slope of a table lookup is such an addition."""
    bad = []

    def walk(j):
        for e in j.eqns:
            if e.primitive.name == "scatter-add" and jnp.issubdtype(e.outvars[0].aval.dtype, jnp.floating) and not e.params["unique_indices"]:
                bad.append(e.outvars[0].aval.shape)
            for v in e.params.values():
                for x in v if isinstance(v, (tuple, list)) else [v]:
                    x = getattr(x, "jaxpr", x)
                    if hasattr(x, "eqns"):
                        walk(x)
    w = world()
    walk(jax.make_jaxpr(lambda w: invent.step(w, CFG, None, w.key))(w).jaxpr)
    assert not bad


def test_no_machine_people_made_gives_more_than_it_takes():
    w, _ = seven_years()
    y = w.learn.invent["yard"]
    a = np.asarray(yard.unpack(y["blocks"].reshape(-1, 2, K.N_BLOCKS)))[np.asarray(y["q"]).reshape(-1) > 0]
    assert len(a) > 40
    a = jnp.asarray(np.resize(a, (160, 3, K.N_BLOCKS)))
    f = jax.jit(jax.vmap(lambda a: (lambda p, i: (i["work"].sum(1), i["hands_w"] + i["flow_w"] + i["steam_w"] + i["pulse_w"], i["charge_w"] + i["warm_w"], i["heat_w"]))(
        *measure(edits.unflat(a), w.mats, w.causes))))
    work, driven, heat, burned = (np.asarray(x) for x in f(a))
    assert work.max() > 50 and (work <= driven + 1).all() and (heat <= burned + 1).all()


def test_a_hairs_breadth_better_is_no_new_beginning():
    yd = yard.fresh(1)
    yd = {**yd, "q": yd["q"].at[0, 0].set(1.).at[0, 4].set(1.), "tries": yd["tries"].at[0, :5].set(10)}
    q = jnp.zeros((2, yard.N_CH)).at[0, 0].set(1.02).at[1, 1].set(3.)
    row = {k: jnp.zeros((2, *v.shape[2:]), v.dtype) for k, v in yd.items() if k not in ("q", "tries")}
    new, won, gain = yard.bring(yd, jnp.zeros(2, jnp.int32), q, jnp.tile(jnp.arange(yard.N_CH) * 4, (2, 1)), row, jnp.zeros(2, bool))
    assert won[0, 0] and won[1, 1] and won.sum() == 2 and gain[0, 0] < .05 < gain[1, 1]
    assert new["tries"][0, 0] >= 8 and new["tries"][0, 4] == 0


def test_what_serves_far_better_does_not_wait_in_the_yard():
    """Nothing stands there for years that is several times better than all anybody knows."""
    w, _ = seven_years()
    m, y = w.learn.invent, w.learn.invent["yard"]
    u, add = jax.vmap(jax.vmap(yard.saving, (0, 0, 0, 0, None, None, None, None)))(y["g"], y["heat"], y["run"], y["make"], m["need"], m["hot"], m["price"], m["hands"])
    main = np.argmax(np.asarray(add), -1) == np.arange(yard.N_NICHE) // 4
    far = (np.asarray(y["q"]) > 0) & main & (np.asarray(u) > 4 * np.asarray(m["have"]) + 1) & np.asarray(w.sites.alive)[:, None]
    known = np.asarray(m["have"]) > .15
    assert known.sum() >= 10 and far.sum() < .5 * known.sum()


def test_a_small_tool_is_worth_showing_where_many_have_the_same_chore():
    """It spares its owner half a day a week. One household's chore is not worth the fuss in a town of 100; everybody's is."""
    w = world()
    w = w.replace(sites=w.sites.replace(pop=w.sites.alive * 100.))
    yd = yard.fresh(CFG.max_sites)
    yd = {**yd, "q": yd["q"].at[:, 0].set(1.), "g": yd["g"].at[:, 0, 0].set(.5), "tries": yd["tries"].at[:, 0].set(30)}
    mem = {**w.learn.invent, "yard": yd, "need": jnp.zeros((CFG.max_sites, 8)).at[0, 0].set(20.).at[1, 0].set(.6), "hands": jnp.full(CFG.max_sites, 9.)}
    _, (s, m, yes, _) = invent._ripe(w, mem, 4)
    assert set(np.asarray(s)[np.asarray(yes)]) == {0}
