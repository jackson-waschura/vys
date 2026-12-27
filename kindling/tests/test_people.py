import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kindling import people
from kindling.core import config as K, know
from kindling.core.det import segcount
from kindling.core.names import EV, J, T
from kindling.people import journeys, sandbox, seasons
from kindling.people.tools import hue_dist, hue_mean

CFG = K.TIERS["test"]


@functools.lru_cache
def start(seed=0):
    return sandbox.world(CFG, seed)


@functools.lru_cache
def lived(years=60, rich=.5):
    return decades(start()[0], years // 10, rich)


def decades(w, n, rich, seed=5):
    out = []
    for _ in range(n):
        w, o = sandbox.run(w, CFG, start()[1], 520, jax.random.key(seed), 0., rich)
        out.append(o)
    return w, jax.tree.map(lambda *x: jnp.concatenate(x), *out)


def kinds(ev, name):
    used = np.arange(K.EVENTS_PER_STEP) < np.asarray(ev.n)[..., None]
    return int((used & (np.asarray(ev.kind) == EV[name])).sum())


def check(w):
    """Everything that must hold in any world after `people.step`."""
    p, s = w.ppl, w.sites
    alive, site = np.asarray(p.alive), np.asarray(p.site)
    pop = np.bincount(site[alive], minlength=CFG.max_sites)
    assert (np.asarray(s.pop) == pop).all() and (np.asarray(s.alive) == (pop > 0)).all()
    assert len(set(np.asarray(p.uid)[alive])) == alive.sum() and np.asarray(p.uid)[alive].max() < int(w.next_uid)
    lead = np.asarray(p.leader)[alive]
    assert alive[lead[lead >= 0]].all()
    head = np.asarray(s.head)[np.asarray(s.alive)]
    assert alive[head[head >= 0]].all()
    link = np.asarray(s.link)
    assert np.asarray(s.alive)[link[link >= 0]].all()
    for x, lo in ((p.health, 0), (p.temper, -1), (p.folk, 0), (p.trust, 0)):
        x = np.asarray(x)[alive]
        assert np.isfinite(x).all() and x.min() >= lo and x.max() <= 1
    sk = np.asarray(p.skill)[alive]
    assert sk.min() >= 0 and sk.max() <= 1 and (sk[:, 0] == 0).all()
    assert np.isfinite(np.asarray(s.stock)).all() and np.asarray(s.stock).min() >= 0
    # no loops of leaders
    L, at = np.asarray(p.leader), np.flatnonzero(alive)
    for _ in range(len(L)):
        at = at[at >= 0]
        if not len(at):
            break
        at = L[at]
    assert not len(at)


def test_founders():
    for seed in range(3):
        w, g = start(seed)
        s, p = w.sites, w.ppl
        n = int(s.alive.sum())
        assert 3 <= n <= 6 and 60 <= int(p.alive.sum()) <= 192
        cells = np.asarray(s.cell)[:n]
        assert (np.asarray(w.land.height)[cells] > 0).all()
        x = np.asarray(g.xyz)[cells]
        gap = np.arccos(np.clip(x @ x.T, -1, 1)) * K.RADIUS_KM + 1e3 * np.eye(n)
        assert gap.min() > 60
        hue = np.asarray(hue_mean(p.folk, p.site, CFG.max_sites, p.alive))[:n]
        assert min(float(hue_dist(a, b)) for i, a in enumerate(hue) for b in hue[:i]) > .2
        good = np.asarray(people.livability(w, g))
        assert good[cells].mean() > 2 * good[np.asarray(w.land.height) > 0].mean() or good[cells].mean() > .5
        assert (people.food_need(w)[:n] < s.pop[:n]).all()
        check(w)


def test_an_unmade_planet_still_gets_people():
    from kindling.core.grid import make_grid
    from kindling.core.state import empty_world
    g = make_grid(CFG.n_face)
    w = jax.jit(people.init, static_argnums=1)(empty_world(CFG, jax.random.key(3)), CFG, g)
    w = stepper()(plain(w), CFG, g, jax.random.key(1))
    check(w)
    assert kinds(w.ev, "first_people") == int(w.sites.alive.sum()) >= 3


def test_decades_keep_every_invariant():
    w, (ev, pop, sites, _) = lived()
    check(w)
    assert int(pop.min()) > 30 and int(pop.max()) <= CFG.max_people - CFG.max_sites
    assert kinds(ev, "first_people") == int(start()[0].sites.alive.sum())
    assert kinds(ev, "site_founded") >= 2
    a = np.asarray(people.age_years(w))[np.asarray(w.ppl.alive)]
    assert a.max() < 115 and .1 < (a < 15).mean() < .7
    when, why = people.death_of(w.ppl)
    dead = np.asarray(when) >= 0
    assert dead.any() and len(set(np.asarray(why)[dead])) >= 3 and (np.asarray(when)[dead] < int(w.step)).all()


def test_replay_is_identical():
    w, _ = lived()
    one, two = decades(w, 1, .4, 9)[0], decades(w, 1, .4, 9)[0]
    for x, y in zip(jax.tree.leaves(one.replace(key=0)), jax.tree.leaves(two.replace(key=0))):
        assert np.array_equal(x, y)


@functools.lru_cache
def stepper():
    return jax.jit(functools.partial(people.step), static_argnums=1)


def plain(w):
    """Strict types, so every test shares one compiled step."""
    return jax.tree.map(lambda x: x if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else jnp.asarray(x, x.dtype), w)


_kill = jax.jit(people.kill)


def kill(w, who):
    return _kill(plain(w), who)


def weeks(w, n, change=lambda w: w):
    """Run only `people`, holding the rest of the world as `change` leaves it."""
    g = start()[1]
    for i in range(n):
        w = stepper()(plain(change(w)), CFG, g, jax.random.key(int(w.step)))
        w = w.replace(step=w.step + 1, ev=w.ev.replace(n=jnp.int32(0)) if i < n - 1 else w.ev)
    return w


def causes(w):
    when, why = (np.asarray(x) for x in people.death_of(w.ppl))
    return np.bincount(why[when >= 0], minlength=len(people.CAUSES)), {c: i for i, c in enumerate(people.CAUSES)}


@pytest.mark.parametrize("what", ["hunger", "cold", "sun", "illness"])
def test_each_hardship_kills_in_its_own_name(what):
    w, _ = lived()
    before = causes(w)[0]
    sky = w.sky

    def held(fed=1., warm=1., house=1., **more):
        """Every settlement, new ones too, kept at these levels."""
        return lambda w: w.replace(sites=w.sites.replace(fed=w.sites.alive * fed, warm=w.sites.alive * warm, house=w.sites.pop * house), **more)
    n = 52 if what == "sun" else 26
    bad = weeks(w, n, {"hunger": held(fed=.1), "cold": held(warm=.45, house=0., sky=sky.replace(temp=sky.temp * 0 - 8)),
                        "sun": held(house=0., sky=sky.replace(uv=sky.uv * 0 + 1), life=w.life.replace(forest=w.life.forest * 0)),
                        "illness": held(life=w.life.replace(plague=w.life.plague * 0 + .9))}[what])
    calm = weeks(w, n, held())
    check(bad)
    n, at = causes(bad)
    assert int(bad.ppl.alive.sum()) < .93 * int(calm.ppl.alive.sum())
    n = n - before
    assert n[at[what]] == n.max()


def test_clothes_keep_the_sun_off():
    """The law that makes a planet under an angry star care about fibre."""
    from kindling.core.names import P
    w, _ = lived()
    props = w.mats.props.at[K.FIBRE, P["fibrous"]].set(.9)
    w = w.replace(mats=w.mats.replace(props=props), sky=w.sky.replace(uv=w.sky.uv * 0 + 1))
    burn = lambda each: float(people.bodies.weather_wear(w.replace(sites=w.sites.replace(
        stock=w.sites.stock.at[:, K.FIBRE].set(each * w.sites.pop))))[0]["sun"][w.ppl.alive].mean())
    bare, half, full, heaps = map(burn, (0., .003, .006, .1))
    assert full < half < bare and .3 < full / bare < .4 and heaps == full


def test_quakes_kill_under_roofs():
    w, _ = lived()
    s = int(jnp.argmax(w.sites.pop))
    def risk(house):
        ev = w.ev.replace(kind=w.ev.kind.at[0].set(EV["quake"]), cell=w.ev.cell.at[0].set(w.sites.cell[s]),
                          a=w.ev.a.at[0].set(-1), mag=w.ev.mag.at[0].set(.7), n=jnp.int32(1))
        p, why = people.bodies.disaster(w.replace(ev=ev, sites=w.sites.replace(house=w.sites.pop * house)), start()[1])
        assert people.CAUSES[int(why[s])] == "falling walls"
        return float(p[s])
    assert .02 < risk(1.) < .5 and risk(0.) < .2 * risk(1.)


def test_death_of_a_leader_hands_on():
    w, _ = lived()
    Q = CFG.max_people
    p = w.ppl
    rows = np.flatnonzero(np.asarray(p.alive))[:9]
    # chain: r0 leads r1..r3, r1 leads r4, r4 leads r5; r6..r8 follow r3
    L = np.full(Q, -1)
    L[rows[1:9]] = rows[[0, 0, 0, 1, 4, 3, 3, 3]]
    rank = np.zeros(Q, int)
    rank[rows[:5]] = [8, 2, 0, 3, 1]
    w = w.replace(ppl=p.replace(leader=jnp.asarray(L, jnp.int32), rank=jnp.asarray(rank, jnp.int32), trust=p.trust * 0 + .8,
                                root=jnp.arange(Q, dtype=jnp.int32).at[rows].set(int(rows[0]))))
    die = lambda i: kill(w, jnp.zeros(Q, bool).at[rows[np.array(i)]].set(True))
    a = die([0])                                    # the top: most followed (r3) inherits
    assert int(a.ppl.leader[rows[3]]) == -1 and set(np.asarray(a.ppl.leader)[rows[[1, 2]]]) == {rows[3]}
    assert float(a.ppl.trust[rows[1]]) < .6 and (np.asarray(a.ppl.root)[rows[1:]] == rows[3]).all()
    assert int(people.died_now(a).sum()) == 1 and int(a.ppl.rank[rows[0]]) == 8
    b = die([1, 4])                                 # two links of one chain at once
    assert int(b.ppl.leader[rows[5]]) == rows[0]
    c = die([0, 3])
    for x in (a, b, c):
        check(x)
    # another system clears `alive` without telling anyone
    raw = w.replace(ppl=w.ppl.replace(alive=w.ppl.alive.at[rows[0]].set(False), health=w.ppl.health.at[rows[0]].set(0.)))
    raw = weeks(raw, 1)
    check(raw)
    assert not raw.ppl.alive[rows[0]]
    assert people.CAUSES[int(people.death_of(raw.ppl)[1][rows[0]])] == "violence"


def test_greedy_heads_make_the_weak_starve():
    from kindling.people.bodies import rations
    w, _ = lived()
    s = int(jnp.argmax(w.sites.pop))
    h = int(w.sites.head[s])
    here = np.asarray(w.ppl.alive & (w.ppl.site == s))
    kids = here & (np.asarray(people.age_years(w)) < 10)
    def spread(greedy, harsh):
        t = w.ppl.temper.at[h].set(0.).at[h, T["greedy"]].set(greedy).at[h, T["harsh"]].set(harsh)
        x = w.replace(ppl=w.ppl.replace(temper=t), sites=w.sites.replace(fed=w.sites.fed.at[s].set(.6)))
        r = np.asarray(rations(x))
        need = np.asarray(people.bodies.appetite(x))
        assert (r * need)[here].sum() <= .601 * need[here].sum() + .01      # nobody conjures food
        return r[kids].mean()
    assert spread(1., 1.) < spread(-1., -1.) - .05


def test_skill_grows_by_doing_climbs_with_a_master_and_is_lost():
    w, _ = lived()
    from kindling.people.learning import practise
    alive = w.ppl.alive & (people.age_years(w) > 15) & (people.age_years(w) < 40)
    job = jnp.where(w.ppl.alive, J["mine"], 0).astype(jnp.int32)
    w = w.replace(ppl=w.ppl.replace(job=job, skill=jnp.where(w.ppl.alive[:, None], 0., w.ppl.skill)))
    def years(w, n):
        def f(w, _):
            w = w.replace(ppl=w.ppl.replace(skill=practise(w)))
            return w, None
        return jax.jit(lambda w: jax.lax.scan(f, w, None, length=52 * n)[0])(w)
    m = np.array(alive)
    alone = np.asarray(years(w, 8).ppl.skill)[m, J["mine"]].mean()
    rows = np.asarray(people.seg_best(w.ppl.health, w.ppl.site, CFG.max_sites, alive))
    rows = rows[rows >= 0]
    taught = w.replace(ppl=w.ppl.replace(skill=w.ppl.skill.at[rows, J["mine"]].set(1.)))
    m[rows] = False
    beside = years(taught, 8)
    beside_ = np.asarray(beside.ppl.skill)[m, J["mine"]].mean()
    assert .2 < alone < .7 and beside_ > alone + .1
    idle = beside.replace(ppl=beside.ppl.replace(job=jnp.where(w.ppl.alive, J["wood"], 0).astype(jnp.int32)))
    # without the master, and doing something else, the craft fades
    idle = kill(idle, jnp.zeros(CFG.max_people, bool).at[rows].set(True))
    idle = years(idle.replace(sites=idle.sites.replace(labour=people.labour(idle))), 15)
    assert np.asarray(idle.ppl.skill)[m, J["mine"]].mean() < beside_ - .1


def test_knowhow_passes_only_from_those_who_have_it():
    w, _ = lived()
    p = w.ppl
    s = np.argsort(-np.asarray(w.sites.pop))[:2]
    a = np.asarray(people.age_years(w))
    who = np.flatnonzero(np.asarray(p.alive) & (np.asarray(p.site) == s[0]) & (a > 20) & (a < 60))[0]
    w = w.replace(ppl=p.replace(know=p.know.at[who].set(know.bit(jnp.array(37), 16) | know.bit(jnp.array(5), 16)),
                                health=p.health.at[who].set(.9)))
    def f(w, k):
        kn, pupil, d, t = people.share_knowhow(w, CFG, k)
        return w.replace(ppl=w.ppl.replace(know=kn)), (pupil.sum(), jnp.where(pupil, d, 5))
    w2, (n, d) = jax.jit(lambda w: jax.lax.scan(f, w, jax.random.split(jax.random.key(0), 520)))(w)
    k37 = np.asarray(know.has(w2.ppl.know, jnp.full(CFG.max_people, 37)))
    site = np.asarray(p.site)
    assert k37[site == s[0]].sum() > 3 and k37[site != s[0]].sum() == 0
    assert int(n.sum()) == int(jax.lax.population_count(w2.ppl.know).sum()) - 2 and set(np.unique(d)) == {5, 37}


def test_children_take_after_their_families():
    w, _ = lived()
    p = w.ppl
    from kindling.people.life import find_mothers
    m = np.asarray(find_mothers(p))
    ok = np.asarray(p.alive) & (m >= 0) & (np.asarray(p.born) > 0)
    assert ok.sum() > 20
    t = np.asarray(p.temper)
    r = np.corrcoef(t[ok].ravel(), t[m[ok]].ravel())[0, 1]
    assert .25 < r < .95
    assert np.asarray(people.women(p.uid))[m[ok]].all()
    gap = np.asarray(p.born)[ok] - np.asarray(p.born)[m[ok]]
    assert gap.min() > 14 * 52


def test_bands_leave_hunger_and_stock_goes_with_them():
    """A starving but provisioned planet: people scatter, and no goods appear from nowhere."""
    w, _ = lived()
    w = w.replace(sites=w.sites.replace(stock=w.sites.stock.at[:, K.WOOD].set(5. * w.sites.alive)))
    total = float(w.sites.stock.sum())
    n0 = int(w.next_site_uid)
    hungry = lambda w: w.replace(sites=w.sites.replace(fed=w.sites.alive * .55, warm=w.sites.alive * 1., house=w.sites.pop * 1.))
    w2 = weeks(w, 78, hungry)
    check(w2)
    assert int(w2.next_site_uid) >= n0 + 2
    assert float(jnp.where(w2.sites.alive[:, None], w2.sites.stock, 0).sum()) <= total * 1.001


def test_people_walk_to_better_places():
    w, _ = lived()
    s = np.flatnonzero(np.asarray(w.sites.pop) >= 20)
    hue = hue_mean(w.ppl.folk, w.ppl.site, CFG.max_sites, w.ppl.alive)[s]
    apart = np.asarray(hue_dist(hue[:, None], hue[None])) + 9 * np.eye(len(s))
    a, b = s[list(np.unravel_index(apart.argmin(), apart.shape))]              # two settlements of one people
    S = CFG.max_sites
    def world(w):
        st = w.sites
        link = jnp.full((S, 6), -1, jnp.int32).at[a, 0].set(int(b)).at[b, 0].set(int(a))
        return w.replace(sites=st.replace(link=link * st.alive[:, None] - ~st.alive[:, None], cost=st.cost * 0 + .3,
                                          fed=(st.alive * 1.).at[a].set(.7), warm=st.alive * 1., house=st.pop * 1.))
    before = np.asarray(w.ppl.alive & (w.ppl.site == a))
    w2 = weeks(w, 60, world)
    stayed = np.asarray(w2.ppl.alive) & (np.asarray(w2.ppl.uid) == np.asarray(w.ppl.uid)) & before
    assert (np.asarray(w2.ppl.site)[stayed] == b).sum() >= 2


def test_a_crowded_array_fills_gently():
    w, (_, pop, *_) = decades(lived()[0], 7, 8.)
    check(w)
    lim = CFG.max_people - CFG.max_sites
    assert .85 * lim < int(pop[-1]) and int(pop.max()) <= lim


# ---------------------------------------------------------------- trying to break it

def shapes(cfg):
    """The world and grid at any size, as shapes only."""
    from kindling.core.grid import Grid
    from kindling.core.state import empty_world
    C, f = cfg.n_cells, lambda *s, t=jnp.float32: jax.ShapeDtypeStruct(s, t)
    w = jax.eval_shape(lambda: empty_world(cfg, jax.random.key(0)))
    return w, Grid(f(C, 3), f(C), f(C), f(C), f(C, 4, t=jnp.int32), f(C, 4))


def test_shapes_and_types_never_change():
    for cfg in (CFG, K.TIERS["small"], K.Cfg(8, 100, 7, 32, 8, 4)):
        w, g = shapes(cfg)
        a = jax.eval_shape(lambda w, g: people.init(w, cfg, g), w, g)
        b = jax.eval_shape(lambda w, g: people.step(w, cfg, g, jax.random.key(0)), w, g)
        c = jax.eval_shape(lambda w: people.kill(w, w.ppl.alive), w)
        for (path, x), *ys in zip(jax.tree_util.tree_leaves_with_path(w), *map(jax.tree.leaves, (a, b, c))):
            for y in ys:
                assert (x.shape, x.dtype) == (y.shape, y.dtype), path
        for path, y in jax.tree_util.tree_leaves_with_path(b):      # a weak type would compile everything twice
            assert not y.weak_type, path


def test_nothing_grows_out_of_hand_on_the_full_tier():
    cfg = K.TIERS["full"]
    w, g = shapes(cfg)
    top = jax.make_jaxpr(lambda w, g: people.step(w, cfg, g, jax.random.key(0)))(w, g)
    size, sorts = [], []

    def walk(j):
        for e in j.eqns:
            size.extend((int(np.prod(v.aval.shape)), str(e.primitive), v.aval.shape) for v in e.outvars)
            if e.primitive.name == "sort":
                sorts.append(max(v.aval.shape[0] for v in e.invars))
            for sub in jax.tree.leaves(list(e.params.values()), is_leaf=lambda x: hasattr(x, "eqns") or hasattr(x, "jaxpr")):
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    walk(sub)
    walk(top.jaxpr)
    assert len(size) > 1000 and max(size)[0] <= cfg.max_people * K.KNOW_WORDS, max(size)
    assert max(sorts, default=0) <= 64


def finite(w):
    return all(np.isfinite(x).all() for x in jax.tree.leaves(w.replace(key=0)) if np.asarray(x).dtype.kind == "f")


def test_an_empty_planet_stays_empty():
    w, _ = start()
    w = weeks(kill(w, w.ppl.alive), 1)
    assert kinds(w.ev, "site_abandoned") >= 3 and not w.sites.alive.any() and int(people.died_now(w.replace(step=w.step - 1)).sum()) > 60
    w = weeks(w, 5)
    assert finite(w) and int(w.ev.n) == 0 and not w.ppl.alive.any()


@pytest.mark.parametrize("temp,fewer", [(np.nan, False), (90., True), (-200., True)])
def test_absurd_weather(temp, fewer):
    """Broken numbers from outside do not spread; killing weather kills even beside a fire."""
    w, _ = lived()
    sky, n = w.sky, int(w.ppl.alive.sum())
    w = weeks(w, 26, lambda w: w.replace(sky=sky.replace(temp=sky.temp * 0 + temp), sites=w.sites.replace(warm=w.sites.alive * 1.)))
    w = w.replace(sky=sky)
    assert finite(w)
    if fewer:
        assert int(w.ppl.alive.sum()) < .3 * n
    else:
        check(w)


def test_only_the_old_die_of_old_age():
    w, _ = lived()
    when, why = map(np.asarray, people.death_of(w.ppl))
    old = (when >= 0) & (why == people.CAUSES.index("old age"))
    assert old.any() and ((when - np.asarray(w.ppl.born))[old] >= 49.9 * 52).all()


def test_abandoned_children_are_taken_in():
    w, _ = lived()
    a, b = np.argsort(-np.asarray(w.sites.pop))[:2]
    link = jnp.full((CFG.max_sites, 6), -1, jnp.int32).at[a, 0].set(int(b))
    young = np.asarray(people.age_years(w)) < 14
    here = np.asarray(w.ppl.alive & (w.ppl.site == a))
    assert (here & young).any()
    w = kill(w.replace(sites=w.sites.replace(link=link)), jnp.asarray(here & ~young))
    w = weeks(w, 1)
    assert not w.sites.alive[a]
    alive = np.asarray(w.ppl.alive) & here
    assert alive.any() and (np.asarray(w.ppl.site)[alive & young] == b).all()


def isles(w, far):
    """Everything under water but the home of the largest site and one cell `far` steps away. Only that site lives."""
    g = start()[1]
    s = int(jnp.argmax(w.sites.pop))
    home = c = 5 * 256 + 100
    for _ in range(far):
        c = int(g.nbr[c, 0])
    w = kill(w, w.ppl.alive & (w.ppl.site != s))
    n = w.life.game * 0
    on = lambda v: n.at[jnp.array([home, c])].set(v)
    st = w.sites
    st = st.replace(alive=st.alive & (jnp.arange(CFG.max_sites) == s), cell=jnp.full_like(st.cell, 9).at[s].set(home), link=st.link * 0 - 1)
    w = w.replace(land=w.land.replace(height=on(300.) - 100, soil=on(.8)), sites=st, sky=w.sky.replace(temp=n + 18, ice=n, snow=n),
                  water=w.water.replace(lake=n, moist=on(.5), flow=on(50.)), life=w.life.replace(game=on(.9), forest=on(.6)))
    return w, s, home, c


def test_a_ruin_is_refound_with_what_still_stands():
    w, s, home, c = isles(lived()[0], 1)
    r = (s + 7) % CFG.max_sites
    st = w.sites
    st = st.replace(cell=st.cell.at[r].set(c), uid=st.uid.at[r].set(9999), stock=st.stock.at[r].set(0.).at[r, K.WOOD].set(10.),
                    machine=st.machine.at[r].set(-1).at[r, :2].set(jnp.array([3, 4])), count=st.count.at[r, :2].set(2.), wear=st.wear.at[r].set(.1))
    lib = w.lib.replace(alive=w.lib.alive.at[jnp.array([3, 4])].set(True), step=w.lib.step.at[4].set(w.step))      # 4 is a newer design in a reused slot
    ppl = w.ppl.replace(skill=w.ppl.skill.at[CFG.max_people - CFG.max_sites + r, people.graves.LEFT].set(w.step - 520.))
    w = w.replace(sites=st, lib=lib, ppl=ppl)
    for i in range(12):
        w = weeks(w, 13, lambda w: w.replace(sites=w.sites.replace(fed=w.sites.alive * .5, warm=w.sites.alive * 1.)))
        if w.sites.alive[r]:
            break
    st = w.sites
    assert st.alive[r] and int(st.cell[r]) == c and int(st.uid[r]) != 9999
    assert int(st.machine[r, 0]) == 3 and int(st.machine[r, 1]) == -1 and float(st.count[r, 0]) == 2 and float(st.count[r, 1]) == 0
    assert .2 < float(st.wear[r, 0]) < .5 and float(st.stock[r, K.WOOD]) > 2
    check(w)


def test_what_holds_people_to_a_place():
    """Roofs, fields and machines weigh in; hunger empties them of worth; the copied table is economy's own."""
    from kindling.economy.needs import UNIT
    from kindling.people import journeys as go
    assert np.allclose(go.SAVES, np.asarray(UNIT))
    w, g = lived()[0], start()[1]
    s = int(jnp.argmax(w.sites.pop))
    st = w.sites.replace(fed=w.sites.alive * 1., house=w.sites.pop * 0., output=w.sites.output * 0)
    worth = lambda st, fed=1.: float(go.holdings(w.replace(sites=st), g, jnp.tile(people.graves.FRESH, (CFG.max_sites, 1)).at[:, people.graves.FED].set(fed))[s])
    bare = worth(st)
    housed = worth(st.replace(house=st.pop * 1.))
    made = worth(st.replace(house=st.pop * 1., output=st.output.at[s, 0].set(.02 * float(st.pop[s]))))
    assert bare < housed < made
    assert worth(st.replace(house=st.pop * 1., fed=st.fed * .3), .3) < .2 * housed


def test_empty_stores_on_short_rations_set_people_moving():
    """Waiting until half the band can no longer walk is what used to kill whole camps."""
    from kindling.people import journeys as go
    w, g = lived()[0], start()[1]
    fresh = jnp.tile(people.graves.FRESH, (CFG.max_sites, 1))
    w = w.replace(sites=w.sites.replace(fed=w.sites.alive * .7, stock=w.sites.stock * 0))
    full = w.replace(sites=w.sites.replace(stock=w.sites.stock.at[:, K.GRAIN].set(w.sites.pop * 1.)))
    urge = lambda w: float(go.restlessness(w, fresh, go.holdings(w, g, fresh))[0][w.ppl.alive].mean())
    assert float(go.dread(full)[w.sites.alive].max()) == 0 and float(go.dread(w)[w.sites.alive].min()) > .3
    assert urge(w) > urge(full) + .3


def test_equal_places_do_not_trade_people():
    """Were the luckiest of many tales counted as gain, content people would wander for ever between equal towns."""
    w, _ = lived()
    a, b = np.argsort(-np.asarray(w.sites.pop))[:2]
    p, S = w.ppl, CFG.max_sites
    here = np.flatnonzero(np.asarray(p.alive & ((p.site == a) | (p.site == b))))
    site = p.site.at[here].set(jnp.asarray(np.where(np.arange(len(here)) % 2, a, b), jnp.int32))
    link = jnp.full((S, 6), -1, jnp.int32).at[a, 0].set(int(b)).at[b, 0].set(int(a))
    w = w.replace(ppl=p.replace(site=site, folk=p.folk * 0 + .3, leader=p.leader * 0 - 1), sites=w.sites.replace(link=link))
    v = weeks(w, 52, lambda w: w.replace(sites=w.sites.replace(fed=w.sites.alive * 1., warm=w.sites.alive * 1., house=w.sites.pop * 1.)))
    same = np.asarray(v.ppl.alive & (v.ppl.uid == w.ppl.uid))[here]
    assert (np.asarray(v.ppl.site)[here] != np.asarray(site)[here])[same].mean() < .1


@pytest.mark.parametrize("better", [False, True])
def test_a_hungry_band_does_not_wander_between_equal_valleys(better):
    """It splits once at most, or moves on for land that looks richer; it used to camp somewhere new every six weeks until dead."""
    w, s, home, c = isles(lived()[0], 1)
    if better:
        w = w.replace(life=w.life.replace(game=w.life.game.at[home].set(.1), forest=w.life.forest.at[home].set(.1)), land=w.land.replace(soil=w.land.soil.at[home].set(.1)))
    places = []
    for i in range(8):
        v = weeks(w, 13, lambda w: w.replace(sites=w.sites.replace(fed=w.sites.alive * .7, warm=w.sites.alive * 1., stock=w.sites.stock * 0)))
        places.append(int(v.next_site_uid - w.next_site_uid))
        w = v
    assert (sum(places) >= 1) if better else sum(places) <= 1


def test_water_keeps_the_timid_from_their_friends():
    w, s, home, c = isles(lived()[0], 3)
    r = (s + 7) % CFG.max_sites
    p, st = w.ppl, w.sites
    move = np.flatnonzero(np.asarray(p.alive))[::2]
    w = w.replace(ppl=p.replace(site=p.site.at[move].set(r), temper=p.temper.at[:, T["bold"]].set(-.1).at[:, T["curious"]].set(-.4).at[:, T["wander"]].set(1.)),
                  sites=st.replace(alive=st.alive.at[r].set(True), cell=st.cell.at[r].set(c), uid=st.uid.at[r].set(9999)))
    was = np.asarray(w.ppl.site)
    feed = lambda w: w.replace(sites=w.sites.replace(fed=(w.sites.alive * 1.).at[s].set(.5), warm=w.sites.alive * 1., link=w.sites.link * 0 - 1))
    def crossed(w):
        x = weeks(w, 104, feed)
        same = np.asarray(x.ppl.alive & (x.ppl.uid == w.ppl.uid)) & (was == s)
        return int((np.asarray(x.ppl.site)[same] == r).sum())
    assert crossed(w) == 0
    frozen = w.replace(sky=w.sky.replace(ice=w.sky.ice + 1))
    assert crossed(frozen) > 0


def test_every_row_taken():
    """All settlements and all people the arrays can hold, all hungry and restless at once."""
    w, _ = lived()
    Q, S = CFG.max_people, CFG.max_sites
    lim = Q - S - 1
    p, row = w.ppl, np.arange(Q)
    src = np.flatnonzero(np.asarray(p.alive))[row % int(p.alive.sum())]
    on = jnp.asarray(row < lim)
    full = p.replace(alive=on, uid=jnp.where(on, row, -1), site=jnp.where(on, row % S, -1), born=p.born[src], health=jnp.where(on, .9, 0.),
                     temper=p.temper[src], folk=p.folk[src], mum=p.mum * 0 - 1, leader=p.leader * 0 - 1, root=jnp.asarray(row),
                     skill=jnp.where(on[:, None], 0., p.skill))
    full = jax.tree.map(lambda x, y: jnp.asarray(x, y.dtype), full, p)
    good = np.argsort(-np.asarray(people.livability(w, start()[1])))[:S]
    w = w.replace(ppl=full, next_uid=jnp.int32(lim), next_site_uid=jnp.int32(S + 500),
                  sites=w.sites.replace(alive=w.sites.alive | True, cell=jnp.asarray(good, jnp.int32), uid=jnp.arange(S, dtype=jnp.int32) + 500,
                                        link=w.sites.link * 0 - 1, head=w.sites.head * 0 - 1, pop=segcount(full.site, S, full.alive)))
    for hungry in (1., .5):
        x = weeks(w, 40, lambda w: w.replace(sites=w.sites.replace(fed=w.sites.alive * hungry, warm=w.sites.alive * 1., house=w.sites.pop * 1.)))
        check(x)
        assert finite(x) and int(x.ppl.alive.sum()) <= lim


def years_long(cal, scale=16., step=0, stock=0.):
    """The one town `s` of `isles`, on a planet with years `scale` times ours, whose people remember `cal` [16] C."""
    w, s, home, c = isles(lived()[0], 1)
    S = CFG.max_sites
    memory = jnp.full((S, seasons.BINS), seasons.UNLIVED, jnp.float32).at[s].set(jnp.asarray(cal, jnp.float32))
    w = w.replace(step=jnp.int32(step), causes=w.causes.replace(year_scale=jnp.float32(scale)),
                  sky=w.sky.replace(temp=w.sky.temp * 0 + float(cal[0])), learn=w.learn.replace(lead={"calendar": memory}),
                  sites=w.sites.replace(stock=w.sites.stock * 0))
    food = float(w.sites.pop[s]) * stock / 1000 / float(w.mats.props[2, people.journeys.P["food"]])
    return w.replace(sites=w.sites.replace(stock=w.sites.stock.at[s, 2].set(food))), s


def test_people_see_a_winter_of_years_coming():
    """They go by the calendar they lived through. Food laid in for the lean time calms them; a mild year alarms nobody."""
    winter = [14.] * 2 + [-25.] * 8 + [14.] * 6
    g, late = start()[1], int(16 * 52 / 16 * 1.6)
    gloom = lambda *a, **k: (lambda w, s: float(journeys.bleak(w, g)[s]))(*years_long(*a, **k))
    calm, worried, stocked = gloom([14.] * 16, step=late), gloom(winter, step=late), gloom(winter, step=late, stock=150.)
    assert worried > calm + .1 and stocked < calm + .4 * (worried - calm)
    w, s = years_long(winter, step=late)
    x = np.asarray(seasons.outlook(w))[s]
    assert abs(x[0]) < 1 and x[-1] < -25


def test_a_winter_nobody_remembers_is_seen_as_it_comes():
    cold = np.array([10., 2., -6.] + [seasons.UNLIVED] * 13)
    w, s = years_long(cold, step=int(3.5 * 52))
    w = w.replace(sky=w.sky.replace(temp=w.sky.temp * 0 - 10.))
    x = np.asarray(seasons.outlook(w))[s]
    assert (np.diff(x) <= 1e-4).all() and -30 <= x[-1] < -5


def test_movers_take_the_calendar_along_and_fit_it_to_the_sun():
    w, s = years_long(list(10 + 20 * np.cos(np.arange(16) / 16 * 2 * np.pi)))
    g, r = start()[1], (s + 5) % CFG.max_sites
    lat = np.asarray(g.lat)
    home, near, over = (int(np.argmin(np.abs(lat - x))) for x in (.8, .1, -.8))
    cal, old = seasons.memory(w), jnp.full(CFG.max_sites, s)
    def brought(cell):
        v = w.replace(sites=w.sites.replace(cell=w.sites.cell.at[r].set(cell)))
        return np.asarray(seasons.carry(v, g, cal, jnp.arange(CFG.max_sites) == r, old, jnp.full(CFG.max_sites, home)))[r]
    was = np.asarray(cal[s])
    assert np.ptp(brought(home)) == pytest.approx(np.ptp(was), rel=.01)
    assert np.ptp(brought(near)) < .3 * np.ptp(was)
    assert np.corrcoef(brought(over), was)[0, 1] < -.99


def test_guests_count_the_mouths_they_bring():
    """A hungry crowd used to fall on one small village after another."""
    w, s, home, c = isles(lived()[0], 1)
    r = (s + 7) % CFG.max_sites
    p, st = w.ppl, w.sites
    few = np.flatnonzero(np.asarray(p.alive))[:6]
    w = w.replace(ppl=p.replace(site=p.site.at[few].set(r)), sites=st.replace(alive=st.alive.at[r].set(True), cell=st.cell.at[r].set(c),
                  uid=st.uid.at[r].set(9999), pop=st.pop.at[r].set(6)))
    big = 0
    for i in range(6):
        w = weeks(w, 13, lambda w: w.replace(sites=w.sites.replace(fed=w.sites.alive * .7, warm=w.sites.alive * 1., stock=w.sites.stock * 0)))
        big = max(big, int(w.sites.pop[r]) if int(w.sites.uid[r]) == 9999 else 0)
    assert big < 60
