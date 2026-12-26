import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kindling import people
from kindling.core import config as K, know
from kindling.core.names import EV, J, T
from kindling.people import sandbox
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
    w = stepper()(w, CFG, g, jax.random.key(1))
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


def weeks(w, n, change=lambda w: w):
    """Run only `people`, holding the rest of the world as `change` leaves it."""
    g = start()[1]
    for i in range(n):
        w = stepper()(change(w), CFG, g, jax.random.key(i))
        w = w.replace(step=w.step + 1, ev=w.ev.replace(n=jnp.int32(0)) if i < n - 1 else w.ev)
    return w


def causes(w):
    when, why = (np.asarray(x) for x in people.death_of(w.ppl))
    return np.bincount(why[when >= 0], minlength=len(people.CAUSES)), {c: i for i, c in enumerate(people.CAUSES)}


@pytest.mark.parametrize("what", ["hunger", "cold", "sun", "illness"])
def test_each_hardship_kills_in_its_own_name(what):
    w, _ = lived()
    before = causes(w)[0]
    s, sky = w.sites, w.sky
    live = s.alive * 1.
    ok = dict(fed=live, warm=live, house=s.pop * 1.)
    set_ = {"hunger": lambda w: w.replace(sites=w.sites.replace(**{**ok, "fed": .1 * live})),
            "cold": lambda w: w.replace(sites=w.sites.replace(**{**ok, "warm": .45 * live, "house": 0 * live}),
                                        sky=sky.replace(temp=sky.temp * 0 - 8)),
            "sun": lambda w: w.replace(sites=w.sites.replace(**{**ok, "house": 0 * live}),
                                       sky=sky.replace(uv=sky.uv * 0 + 1), life=w.life.replace(forest=w.life.forest * 0)),
            "illness": lambda w: w.replace(sites=w.sites.replace(**ok), life=w.life.replace(plague=.9 * live))}[what]
    calm = weeks(w, 26, lambda w: w.replace(sites=w.sites.replace(**ok)))
    bad = weeks(w, 26, set_)
    check(bad)
    n, at = causes(bad)
    assert int(bad.ppl.alive.sum()) < .93 * int(calm.ppl.alive.sum())
    n = n - before
    assert n[at[what]] == n.max()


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
    die = lambda i: people.kill(w, jnp.zeros(Q, bool).at[rows[np.array(i)]].set(True))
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
    idle = people.kill(idle, jnp.zeros(CFG.max_people, bool).at[rows].set(True))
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
    s = np.flatnonzero(np.asarray(w.sites.alive))
    a, b = s[0], s[1]
    S = CFG.max_sites
    def world(w):
        st = w.sites
        link = jnp.full((S, 6), -1, jnp.int32).at[a, 0].set(int(b)).at[b, 0].set(int(a))
        return w.replace(sites=st.replace(link=link * st.alive[:, None] - ~st.alive[:, None], cost=st.cost * 0 + .3,
                                          fed=(st.alive * 1.).at[a].set(.75), warm=st.alive * 1., house=st.pop * 1.))
    before = np.asarray(w.ppl.alive & (w.ppl.site == a))
    w2 = weeks(w, 60, world)
    stayed = np.asarray(w2.ppl.alive) & (np.asarray(w2.ppl.uid) == np.asarray(w.ppl.uid)) & before
    assert (np.asarray(w2.ppl.site)[stayed] == b).sum() >= 2


def test_a_crowded_array_fills_gently():
    w, (_, pop, *_) = decades(lived()[0], 7, 8.)
    check(w)
    lim = CFG.max_people - CFG.max_sites
    assert .85 * lim < int(pop[-1]) and int(pop.max()) <= lim
