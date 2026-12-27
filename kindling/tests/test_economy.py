"""Economy on small made-up worlds: weather, minerals and machines here are written by hand, no sibling packages."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kindling import economy as eco
from kindling.core import config as K, know
from kindling.core.grid import make_grid
from kindling.core.names import E, EV, J, P, PROBES
from kindling.core.state import empty_world
from kindling.economy import links, machines, make, market as tr, needs, recipes

CFG = K.TIERS["test"]
G = jax.tree.map(jnp.asarray, make_grid(CFG.n_face))
WHEEL, FURNACE, PUMP, BOMB = 0, 1, 2, 3
SOFT, HARD, METAL = 4, 5, K.N_RAW          # soft ore, hard ore, the metal made from the soft one


def props(**k):
    x = np.zeros(len(P), np.float32)
    x[P["ignite"]], x[P["melt"]], x[P["density"]] = 9999, 1500, 2500
    for n, v in k.items():
        x[P[n]] = v
    return x


@pytest.fixture(autouse=True)
def nobody_discovers(monkeypatch):
    """One hand-written law of materials: SOFT gives six tenths METAL above 950 C, and nothing new is ever found.
    The tests at the end use the real one."""
    monkeypatch.setattr(recipes, "book", plain_book)
    monkeypatch.setattr(recipes, "try_out", lambda w, a, b, process, temp: (w, jnp.int32(-1), jnp.float32(1), jnp.float32(0)))
    monkeypatch.setattr(needs, "food_need", lambda w: .85 * w.sites.pop * w.sites.alive)


def plain_book(w):
    m, H = w.mats, len(recipes.HEATS)
    a, b, proc = m.src[recipes.R].T
    out = jnp.where((m.alive[recipes.R] & (a >= 0))[:, None] & (recipes.HEATS > 950), .6, 0.)
    return recipes.Book(a, b, proc, jnp.where(b >= 0, .5, 1.)[:, None] * jnp.ones(H), out)


@functools.lru_cache(maxsize=16)
def world(cells=(100, 101, 104), pop=40, jobs=None):
    """Flat green land at 15 C with a river everywhere; one people per site, everyone understands design 0-2."""
    w = empty_world(CFG, jax.random.key(0))
    C, S, Q, n = CFG.n_cells, CFG.max_sites, CFG.max_people, len(cells)
    one = jnp.ones(C)
    m = np.zeros((K.N_MATS, len(P)), np.float32)
    m[K.WOOD] = props(density=600, strength=40, toughness=.55, hardness=2, melt=420, ignite=300, energy=16, fibrous=.35)
    m[K.FIBRE] = props(density=350, strength=14, toughness=.5, hardness=.7, melt=380, ignite=260, energy=15, fibrous=.9)
    m[K.GRAIN] = props(density=750, strength=1.2, melt=330, ignite=320, energy=15, food=.25)
    m[K.MEAT] = props(density=1000, strength=.8, melt=300, ignite=380, energy=8, food=.16, toxic=.05)
    for i in range(4, 16):
        m[i] = props(strength=20, toughness=.1, hardness=3, melt=3000)
    m[SOFT] = props(strength=20, toughness=.1, hardness=3, melt=1000, conduct=.25)
    m[HARD] = props(strength=70, toughness=.12, hardness=6.6, melt=1500)
    m[METAL] = props(density=8800, strength=350, toughness=.8, hardness=4, melt=1000, conduct=.9)
    src = np.full((K.N_MATS, 3), -1)
    src[METAL] = [SOFT, -1, 0]
    alive = np.arange(K.N_MATS) < K.N_RAW
    w = w.replace(
        land=w.land.replace(height=100 * one, soil=.6 * one, ore=jnp.zeros((C, 12)).at[:, 0].set(2000.).at[:, 1].set(2000.)),
        sky=w.sky.replace(temp=15 * one, rain=15 * one, wind=4 * one),
        water=w.water.replace(flow=5 * one, speed=1.5 * one, moist=.5 * one),
        life=w.life.replace(forest=.6 * one, game=.5 * one, farm=.002 * one, crop=.5 * one),
        mats=w.mats.replace(alive=jnp.asarray(alive), props=jnp.asarray(m), src=jnp.asarray(src, jnp.int32)))
    # designs: a water wheel mill, a furnace, a wind pump, and something that explodes
    pr = w.lib.prof
    eff, temp, fuel = np.zeros((CFG.max_designs, 8, 8), np.float32), np.zeros((CFG.max_designs, 8), np.float32), np.zeros((CFG.max_designs, 8), np.float32)
    mass = np.zeros((CFG.max_designs, K.N_MATS), np.float32)
    for i, (v, wind, t) in enumerate(PROBES):
        eff[WHEEL, i, E["crush"]] = v * 1.0
        eff[FURNACE, i, E["smelt"]], temp[FURNACE, i], fuel[FURNACE, i] = 1., 1150, 1500
        eff[PUMP, i, E["lift"]] = wind * 2.
        eff[BOMB, i, E["warm"]] = 20.
    mass[WHEEL, K.WOOD], mass[FURNACE, HARD], mass[PUMP, K.WOOD], mass[BOMB, K.WOOD] = 600, 800, 400, 500
    d = jnp.arange(CFG.max_designs)
    w = w.replace(lib=w.lib.replace(alive=d < 4, prof=pr.replace(
        effect=jnp.asarray(eff), temp=jnp.asarray(temp), fuel=jnp.asarray(fuel), mass=jnp.asarray(mass),
        crew=jnp.where(d < 4, 1., 0.), life=jnp.full(d.shape, 300.), burst=jnp.where(d == BOMB, .9, 0.), ok=d < 4)))
    q = jnp.arange(Q)
    live = q < n * pop
    job = jnp.asarray(np.array([J["farm"]] * 5 + [J["forage"]] * 4 + [J["wood"]] * 4 + [J["mine"]] * 2 + [J["build"]] * 2
                               + [J["work"]] * 2 + [J["haul"]]))[q % 20]
    if jobs is not None:
        job = jnp.asarray(jobs)[q % len(jobs)]
    site = jnp.where(live, q // pop, -1)
    w = w.replace(ppl=w.ppl.replace(
        alive=live, uid=jnp.where(live, q, -1), site=site, job=job, health=live * 1.,
        root=q // pop * pop, know=jnp.where(live[:, None], know.bit(jnp.int32(WHEEL), 16) | know.bit(jnp.int32(FURNACE), 16)
                                            | know.bit(jnp.int32(PUMP), 16), jnp.uint32(0))))
    on = jnp.arange(S) < n
    lab = jax.ops.segment_sum(live * 1., jnp.clip(site, 0) * K.N_JOBS + job, num_segments=S * K.N_JOBS).reshape(S, K.N_JOBS)
    w = w.replace(sites=w.sites.replace(
        alive=on, cell=jnp.zeros(S, jnp.int32).at[:n].set(jnp.asarray(cells)), uid=jnp.where(on, 1000 + jnp.arange(S), -1),
        founded=jnp.full(S, -100), pop=on * pop, head=jnp.where(on, jnp.arange(S) * pop, -1), labour=lab))
    return _init()(w)


@functools.lru_cache(maxsize=1)
def _init():
    return jax.jit(lambda w: eco.init(w, CFG, G))


look = jax.jit(lambda w: needs.look(w, CFG, G))
mine = jax.jit(lambda w, n, out: make.mine(w, n, out, G, jax.random.key(1))[1])


def edit(w, **k):
    return w.replace(sites=w.sites.replace(**k))


@functools.lru_cache(maxsize=1)
def _step():
    return jax.jit(lambda w, key: eco.step(w, CFG, G, key))


def strong(w):
    """Same array types every time, so the big step compiles once for the whole file."""
    same = lambda x: x if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else jax.lax.convert_element_type(x, x.dtype)
    return jax.tree.map(same, w)


def run(w, n, weather=lambda w: w, each=lambda w: None):
    """Steps with a stand-in for nature: crops grow with warmth and water, woods and game regrow."""
    f, orders = _step(), w.sites.labour
    for i in range(n):
        w = edit(w, labour=orders)
        w = weather(w.replace(step=w.step + 1, ev=w.ev.replace(n=jnp.int32(0), kind=w.ev.kind * 0)))
        grow = jnp.clip((w.sky.temp - 4) / 12, 0, 1) * jnp.clip(w.water.moist / .4, 0, 1) / 16
        crop = jnp.where(w.life.crop >= 1, 0., w.life.crop)
        crop = jnp.where(w.sky.temp < -2, crop * .3, crop)
        w = w.replace(life=w.life.replace(crop=jnp.clip(crop + grow, 0, 1)))
        w = f(strong(w), jax.random.fold_in(w.key, w.step))
        each(w)
    return w


def kinds(w):
    return [int(k) for k in np.asarray(w.ev.kind)[:int(w.ev.n)]]


def sane(w):
    for x in jax.tree.leaves((w.sites, w.life, w.land.ore, w.road, w.sky.ash, w.ppl.health)):
        assert np.isfinite(np.asarray(x, np.float64)).all()
    s = w.sites
    assert (s.stock >= 0).all() and (s.count >= 0).all() and (s.value >= 0).all()
    for x in (s.fed, s.warm, s.want, s.wear, w.road, w.life.farm, w.life.crop, w.life.dirt, w.sky.ash):
        assert x.min() >= 0 and x.max() <= 1


# ---------------------------------------------------------------- blend

def test_blend_hits_its_probes_and_still_water_turns_nothing():
    v, wind, t = np.array(PROBES, np.float32).T
    wt = eco.weights(v, wind, t)
    assert np.allclose(np.diag(wt), 1, atol=.02)
    w = world()
    wheel = jax.tree.map(lambda x: x[WHEEL], w.lib.prof)
    e = lambda s: float(eco.blend(wheel, s, 1., 15.)[0][E["crush"]])
    assert e(0.) == 0 and e(.15) == 0
    xs = [e(s) for s in np.linspace(0, 3, 40)]
    assert all(b >= a - 1e-5 for a, b in zip(xs, xs[1:])) and xs[-1] == pytest.approx(2.5, abs=.02)


# ---------------------------------------------------------------- a year of living

def test_village_lives_and_stays_finite():
    w0 = world()
    fed = []
    w = run(w0, 104, each=lambda w: fed.append(np.asarray(w.sites.fed[:3])))
    sane(w)
    assert np.mean(fed) > .75
    assert (np.asarray(w.sites.warm[:3]) > .8).all()
    assert (np.asarray(w.sites.fed[3:]) == 0).all()


def test_replay_is_identical():
    a, b = run(world(), 9), run(world(), 9)
    for x, y in zip(jax.tree.leaves(a.sites), jax.tree.leaves(b.sites)):
        assert np.array_equal(np.asarray(x), np.asarray(y))


# ---------------------------------------------------------------- trade

def rich_and_poor():
    """Site 0 has metal and no food to spare, site 1 grain and no metal, site 2 nothing much."""
    w = world()
    st = w.sites.stock.at[0, METAL].set(2.).at[0, K.GRAIN].set(.3).at[0, K.MEAT].set(0.).at[1, K.GRAIN].set(20.)
    v = w.sites.value.at[0, METAL].set(5.).at[1, METAL].set(400.).at[0, K.GRAIN].set(200.).at[1, K.GRAIN].set(5.)
    return edit(w, stock=st, value=v)


def test_trade_conserves_every_material():
    w = rich_and_poor()
    before = np.asarray(w.sites.stock, np.float64).sum(0)
    f = jax.jit(lambda w: tr.trade(w, CFG, G))
    for _ in range(40):
        w = f(w)
    after = np.asarray(w.sites.stock, np.float64).sum(0)
    assert np.allclose(before, after, atol=2e-4, rtol=1e-6)
    assert float(w.sites.stock[1, METAL]) > .05 and float(w.sites.stock[0, K.GRAIN]) > .5


def test_trade_conserves_with_many_crowded_sites():
    cells = [int(c) for c in np.random.RandomState(1).choice(CFG.n_cells, 40, replace=False)] + [100, 100, 100]
    w = world(tuple(cells), pop=20)
    r = np.random.RandomState(2)
    w = edit(w, stock=w.sites.stock * jnp.asarray(r.uniform(0, 3, w.sites.stock.shape), jnp.float32),
             value=w.sites.value * jnp.asarray(r.uniform(0, 5, w.sites.value.shape), jnp.float32))
    before = np.asarray(w.sites.stock, np.float64).sum(0)
    f = jax.jit(lambda w: tr.trade(w, CFG, G))
    for _ in range(10):
        w = f(w)
    assert float(w.sites.traded.sum()) > .05
    assert np.allclose(before, np.asarray(w.sites.stock, np.float64).sum(0), atol=5e-4, rtol=2e-6)


def test_strangers_barter_but_kin_share():
    w = rich_and_poor()
    w = edit(w, stock=w.sites.stock.at[0, METAL].set(0.))         # site 0 has nothing to pay with
    f = jax.jit(lambda w: tr.trade(w, CFG, G))
    got = lambda w: float(f(w).sites.stock[0, K.GRAIN] - w.sites.stock[0, K.GRAIN])
    one_people = w.replace(ppl=w.ppl.replace(root=w.ppl.root * 0))
    assert got(one_people) > 3 * got(w) >= 0


def test_route_opening_is_told_once():
    w, n = rich_and_poor(), 0
    f = jax.jit(lambda w: tr.trade(w.replace(ev=w.ev.replace(n=jnp.int32(0))), CFG, G))
    for _ in range(12):
        w = f(w)
        n += sum(k == EV["trade_opened"] and {int(w.ev.a[i]), int(w.ev.b[i])} == {1000, 1001} for i, k in enumerate(kinds(w)))
    assert n == 1


# ---------------------------------------------------------------- links

def test_links_join_neighbours_with_connected_paths():
    w = world(cells=(100, 103, 163, 700, 900))
    s = w.sites
    assert int(s.link[0, 0]) == 1 or int(s.link[0, 0]) == 2
    for a in range(5):
        for k in range(6):
            b = int(s.link[a, k])
            if b < 0:
                continue
            p = [int(c) for c in s.path[a, k] if c >= 0]
            assert p[0] == int(s.cell[a]) and p[-1] == int(s.cell[b])
            if len(p) < K.LINK_PATH:
                assert all(y in G.nbr[x] for x, y in zip(p, p[1:]))
            assert float(s.cost[a, k]) > 0


def test_paths_go_round_mountains_and_like_roads():
    base = world(cells=(100, 104))
    straight = float(base.sites.cost[0, 0])
    wall = base.land.height.at[102].set(9000.)
    hill = base.replace(land=base.land.replace(height=wall))
    rebuild = jax.jit(lambda w: links.rebuild(w, CFG, G))
    s = rebuild(hill)
    assert 102 not in np.asarray(s.path[0, 0]) and float(s.cost[0, 0]) > straight
    paved = base.replace(road=base.road.at[jnp.arange(100, 105)].set(1.))
    assert float(rebuild(paved).cost[0, 0]) < .5 * straight


def test_traffic_makes_roads_and_neglect_unmakes_them():
    w = world()
    w = edit(w, traded=jnp.where(w.sites.link >= 0, 20., 0.))
    f = jax.jit(lambda w: links.roads(w, CFG, G))
    for _ in range(30):
        w = f(w)
    mid = int(w.sites.path[1, 0, 1]) if int(w.sites.path[1, 0, 2]) >= 0 else 102
    busy = float(w.road[102])
    assert busy > .15 and float(w.road[500]) == 0 and mid >= 0
    w = edit(w, traded=w.sites.traded * 0)
    for _ in range(60):
        w = f(w)
    assert float(w.road[102]) < .7 * busy


def test_roads_count_a_traveller_once_on_any_grid():
    """The same traffic wears the same road whether or not paths had to be thinned."""
    got = []
    for n in (16, 48):
        cfg, g = K.Cfg(n, 64, 4, 64, 32, 4), jax.tree.map(jnp.asarray, make_grid(n))
        a, b = 8 * n + 3, 8 * n + n - 4
        w = empty_world(cfg, jax.random.key(0))
        w = edit(w.replace(land=w.land.replace(height=w.land.height + 100)), alive=jnp.arange(4) < 2, cell=jnp.array([a, b, 0, 0]))
        w = w.replace(sites=links.rebuild(w, cfg, g))
        w = edit(w, traded=jnp.where(w.sites.link >= 0, 5., 0.))
        road = np.asarray(jax.jit(lambda w: links.roads(w, cfg, g))(w).road)[a + 2:b - 1]
        assert road.min() > 0 and road.max() < 1.6 * road.min()
        got.append(road.mean())
    assert got[1] == pytest.approx(got[0], rel=.25)


# ---------------------------------------------------------------- mines, fire, hands

def test_deep_wet_mines_need_pumps_and_run_dry():
    w = world(jobs=(J["mine"],))
    ore = w.land.ore.at[:, 0].set(.12 * G.area).at[:, 1].set(0.)
    w = w.replace(land=w.land.replace(ore=ore), water=w.water.replace(moist=jnp.ones(CFG.n_cells)))
    n = look(w)
    dug = lambda lift: float(mine(w, n, jnp.zeros((CFG.max_sites, 8)).at[:, E["lift"]].set(lift))[0].sum())
    assert dug(1000.) > 3 * dug(0.)
    seen, left = [], [float(w.land.ore[100, 0])]
    w = w.replace(land=w.land.replace(ore=ore * .336), water=w.water.replace(moist=jnp.full(CFG.n_cells, .3)))
    w = run(w, 60, weather=lambda w: edit(w, value=w.sites.value.at[:, SOFT].set(50.)), each=lambda w: (seen.extend(kinds(w)), left.append(float(w.land.ore[100, 0]))))
    assert seen.count(EV["mine_dry"]) >= 1 and left[-1] == left[-2]


def test_soft_tools_barely_scratch_hard_rock():
    w = world(jobs=(J["mine"],))
    only_hard = w.replace(land=w.land.replace(ore=w.land.ore.at[:, 0].set(0.)))
    out = jnp.zeros((CFG.max_sites, 8))
    dug = lambda w: float(mine(w, look(w), out)[0].sum())
    bare = edit(only_hard, stock=only_hard.sites.stock.at[:, 4:].set(0.))
    armed = edit(bare, stock=bare.sites.stock.at[:, HARD].set(1.))
    assert dug(armed) > 5 * dug(bare) > 0


def test_furnace_turns_ore_to_metal_once_the_metal_is_known():
    w = world(jobs=(J["work"],) * 3 + (J["wood"],) * 4 + (J["mine"],) * 2 + (J["farm"],) * 5)
    w = w.replace(mats=w.mats.replace(alive=w.mats.alive.at[METAL].set(True)))
    st = w.sites.stock.at[:, SOFT].set(20.).at[:, K.WOOD].set(60.)
    m = w.sites.machine.at[0, 0].set(FURNACE).at[1, 0].set(FURNACE)
    w = edit(w, stock=st.at[0, METAL].set(.01), machine=m, count=w.sites.count.at[:2, 0].set(1.),
             value=w.sites.value.at[:, METAL].set(300.), link=w.sites.link * 0 - 1)
    a = run(w, 3)                       # links come back at week 4; until then site 1 has never seen the metal
    assert float(a.sites.stock[0, METAL]) > .3
    assert float(a.sites.stock[1, METAL]) == 0
    # the ore is now worth something because the metal is
    assert float(a.sites.value[0, SOFT]) > float(a.sites.value[1, SOFT])


def test_a_furnace_goes_cold_when_what_it_makes_is_worth_nothing():
    """And it burns no wood and counts as no work, however much ore lies beside it."""
    w = with_machine(FURNACE, jobs=(J["work"],))
    w = w.replace(mats=w.mats.replace(alive=w.mats.alive.at[METAL].set(True)))
    w = edit(w, stock=w.sites.stock.at[:, SOFT].set(200.).at[:, METAL].set(1.).at[:, K.WOOD].set(100.), link=w.sites.link * 0 - 1)
    def go(price):
        a = edit(w, value=(w.sites.value * 0).at[:, METAL].set(price))
        n = look(a)
        out, hot, cap, fuel, _, _ = machines.run(a, n)
        return float(out[0, E["smelt"]]), float(hot[0]), float(fuel[0])
    (much, hot, fuel), (little, still_hot, less) = go(300.), go(1e-3)
    assert much > 1 and hot > 1000 and still_hot > 1000              # a trial charge still tells how hot it gets
    assert little <= machines.TRIAL + 1e-6 and less < .1 * fuel


def test_cold_burns_wood_and_clothes_and_roofs_save_it():
    w = world()
    cold = w.replace(sky=w.sky.replace(temp=jnp.full(CFG.n_cells, -20.)))
    heat = lambda w: float(look(w).heat_kw[0])
    assert heat(w) < .2 * heat(cold)
    housed = edit(cold, house=cold.sites.pop * 1.)
    naked = edit(cold, stock=cold.sites.stock.at[:, K.FIBRE].set(0.))
    assert heat(housed) < .8 * heat(cold) and heat(cold) < .95 * heat(naked)
    bare = edit(cold, stock=cold.sites.stock.at[:, K.WOOD].set(0.).at[:, K.FIBRE].set(0.), labour=cold.sites.labour * 0)
    assert float(run(bare, 1).sites.warm[0]) < .3


# ---------------------------------------------------------------- machines

def with_machine(d, know_bit=True, **kw):
    w = world(**kw)
    w = edit(w, machine=w.sites.machine.at[:, 0].set(jnp.where(w.sites.alive, d, -1)),
             count=w.sites.count.at[:, 0].set(3. * w.sites.alive), stock=w.sites.stock.at[:, K.WOOD].set(50.))
    if not know_bit:
        w = w.replace(ppl=w.ppl.replace(know=w.ppl.know * 0))
    return w


def test_frozen_river_stops_the_mill():
    w = with_machine(WHEEL)
    out = lambda w: float(run(w, 1).sites.output[0, E["crush"]])
    ice = w.replace(water=w.water.replace(speed=w.water.speed * 0))
    assert out(w) > .1 and out(ice) == 0


def test_people_build_what_they_want_and_only_what_they_understand():
    w = edit(world(), want=jnp.zeros((CFG.max_sites, 8)).at[:, E["crush"]].set(.6))
    ev = []
    a = run(w, 6, each=lambda w: ev.extend(kinds(w)))
    assert WHEEL in np.asarray(a.sites.machine[0]) and EV["machine_built"] in ev
    fool = w.replace(ppl=w.ppl.replace(know=w.ppl.know * 0))
    assert (np.asarray(run(fool, 6).sites.machine) == -1).all()


def test_without_anyone_who_understands_it_a_machine_dies():
    life = lambda w: w.replace(lib=w.lib.replace(prof=w.lib.prof.replace(life=w.lib.prof.life * 0 + 5.)))
    ev = []
    a = run(life(with_machine(WHEEL)), 60)
    b = run(life(with_machine(WHEEL, know_bit=False)), 60, each=lambda w: ev.extend(kinds(w)))
    assert float(a.sites.count[0].sum()) >= 3
    assert float(b.sites.count[0].sum()) == 0 and EV["machine_worn_out"] in ev


def test_brittle_machines_wear_faster_in_the_cold():
    w = with_machine(FURNACE, know_bit=False)
    share = jnp.ones((CFG.max_sites, 6))
    wear = jax.jit(lambda w: machines.wear(w, needs.look(w, CFG, G), share, jnp.zeros(CFG.max_sites), jax.random.key(0))[0])
    age = lambda w: float(wear(strong(w)).sites.wear[0, 0])
    cold = w.replace(sky=w.sky.replace(temp=jnp.full(CFG.n_cells, -30.)))
    assert age(cold) > 3 * age(w)
    tough = lambda w: edit(w, machine=jnp.where(w.sites.machine >= 0, WHEEL, -1))
    assert age(tough(cold)) / age(tough(w)) < age(cold) / age(w)


def test_bursts_hurt_the_crew():
    w = with_machine(BOMB)
    ev = []
    w = w.replace(sky=w.sky.replace(temp=jnp.full(CFG.n_cells, -10.)))
    a = run(w, 4, each=lambda w: ev.extend(kinds(w)))
    assert EV["machine_burst"] in ev and float(a.sites.count[0, 0]) < 3
    hurt, crew = np.asarray(a.ppl.health) < np.asarray(w.ppl.health), (np.asarray(a.ppl.job) == J["work"]) & np.asarray(w.ppl.alive)
    assert hurt[crew].sum() >= 2 and hurt[crew].mean() > 3 * hurt[~crew & np.asarray(w.ppl.alive)].mean()


def test_quake_breaks_the_near_town_not_the_far_one():
    w = with_machine(FURNACE, cells=(100, 1400, 104))
    w = edit(w, house=w.sites.pop * 1.)
    ev = w.ev.replace(kind=w.ev.kind.at[0].set(EV["quake"]), cell=w.ev.cell.at[0].set(100), mag=w.ev.mag.at[0].set(1.), n=jnp.int32(1))
    a = machines.disasters(w, G, ev, jax.random.key(0))
    assert float(a.sites.house[0]) < .7 * 40 and float(a.sites.house[1]) == 40
    assert float(a.sites.count[0, 0]) < 3 and float(a.sites.count[1, 0]) == 3


# ---------------------------------------------------------------- new materials, want

def test_curious_people_find_new_materials(monkeypatch):
    def law(w, a, b, process, temp):
        m = w.mats
        slot = jnp.argmin(m.alive).astype(jnp.int32)
        return w.replace(mats=m.replace(alive=m.alive.at[slot].set(True), props=m.props.at[slot].set(m.props[METAL]),
                                        src=m.src.at[slot].set(jnp.stack([a, b, process])))), slot, jnp.float32(.5), jnp.float32(.5)
    monkeypatch.setattr(recipes, "try_out", law)
    w = world(jobs=(J["invent"], J["work"], J["farm"]))
    w = edit(w, stock=w.sites.stock.at[:, SOFT].set(5.))
    zero, S = jnp.zeros((CFG.max_sites, 8)), CFG.max_sites

    @jax.jit
    def craft(w, k):
        w, stock, *_ = make.workshops(w, needs.look(w, CFG, G), zero, jnp.zeros(S), jnp.zeros(S), w.sites.stock, jnp.ones(S), k)
        return edit(w, stock=stock)
    seen = 0
    for i in range(20):
        w = craft(strong(w.replace(ev=w.ev.replace(n=jnp.int32(0)))), jax.random.key(i))
        seen += kinds(w).count(EV["new_material"])
    made = int(w.mats.alive[K.N_RAW:].sum())
    assert made == seen > 0 and float(w.sites.stock[:, K.N_RAW:].sum()) > 0


def test_want_points_at_what_the_place_lacks():
    w = world()
    dry = w.replace(water=w.water.replace(moist=jnp.full(CFG.n_cells, .1)))
    cold = w.replace(sky=w.sky.replace(temp=jnp.full(CFG.n_cells, -20.)))
    want = lambda w: np.asarray(run(w, 12).sites.want[0])
    a, b, c = want(w), want(dry), want(cold)
    assert b[E["lift"]] > a[E["lift"]] + .1 and b[E["lift"]] == b.max()
    assert c[E["warm"]] > a[E["warm"]] + .2


def test_nobody_keeps_digging_what_nobody_wants():
    w = world()
    cheap = edit(w, value=w.sites.value.at[:, K.WOOD].set(0.).at[:, 4:].set(0.))
    dear = edit(w, value=w.sites.value.at[:, K.WOOD].set(5.).at[:, 4:].set(5.))
    a, b = needs.sensible(cheap, G), needs.sensible(dear, G)
    assert float(a[0, J["wood"]]) < .3 * float(b[0, J["wood"]]) and float(a[0, J["work"]]) > float(b[0, J["work"]])
    assert np.allclose(a.sum(1), w.sites.labour.sum(1), rtol=1e-5)
    assert np.allclose(run(cheap, 1).sites.labour, a, atol=1e-5)          # what was done is what others get to see


def test_hungry_and_cold_people_do_not_wait_for_orders():
    w = world()
    w = edit(w, fed=w.sites.fed * 1., warm=w.sites.warm * 1.)
    w = w.replace(life=w.life.replace(crop=w.life.crop * 0))
    base = needs.sensible(w, G)
    hungry, cold = needs.sensible(edit(w, fed=w.sites.fed * .6), G), needs.sensible(edit(w, warm=w.sites.warm * .4), G)
    assert float(hungry[0, J["forage"]]) > float(base[0, J["forage"]]) + 1 and float(hungry[0, J["build"]]) < .5 * float(base[0, J["build"]])
    assert float(cold[0, J["wood"]]) > float(base[0, J["wood"]]) + 1
    field = edit(w, fed=w.sites.fed * .6).replace(life=w.life.replace(crop=w.life.crop + .5))         # half grown will do
    assert bool(look(field).ripe[0]) and float(needs.sensible(field, G)[0, J["farm"]]) > float(hungry[0, J["farm"]]) + 1
    for x in (hungry, cold):
        assert np.allclose(x.sum(1), base.sum(1), rtol=1e-5) and (np.asarray(x) >= 0).all()


def test_activity_reports_what_runs():
    share, kw = eco.activity(with_machine(WHEEL), CFG, G)
    assert 0 < float(share[0, 0]) <= 1 and float(share[0, 1]) == 0 and kw.shape == share.shape


# ---------------------------------------------------------------- trying to break it

def test_step_keeps_the_contract():
    w = strong(world())
    a = _step()(w, w.key)
    assert jax.tree.structure(a) == jax.tree.structure(w)
    for (path, x), y in zip(jax.tree_util.tree_leaves_with_path(w), jax.tree.leaves(a)):
        assert x.shape == y.shape and x.dtype == y.dtype, path
    # only what it owns, may add to, or has said it writes
    mine = lambda w: w.replace(sites=0, road=0, ev=0, mats=0, sky=w.sky.replace(ash=0), ppl=w.ppl.replace(health=0, fame=0),
                               life=w.life.replace(farm=0, dirt=0, crop=0), land=w.land.replace(ore=0), key=0)
    for (path, x), y in zip(jax.tree_util.tree_leaves_with_path(mine(w)), jax.tree.leaves(mine(a))):
        assert np.array_equal(np.asarray(x), np.asarray(y)), path
    for f in ("alive", "cell", "uid", "founded", "pop", "head"):
        assert np.array_equal(getattr(w.sites, f), getattr(a.sites, f)), f


def test_a_world_without_people_stays_empty():
    w = world()
    nobody = edit(w, alive=w.sites.alive & False, stock=w.sites.stock * 0, link=w.sites.link * 0 - 1, machine=w.sites.machine * 0 - 1,
                  labour=w.sites.labour * 0, pop=w.sites.pop * 0, head=w.sites.head * 0 - 1, house=w.sites.house * 0)
    nobody = nobody.replace(ppl=w.ppl.replace(alive=w.ppl.alive & False, site=w.ppl.site * 0 - 1))
    a = run(nobody, 14)
    sane(a)
    assert float(a.sites.stock.sum()) == 0 and float(a.road.sum()) == 0 and (np.asarray(a.sites.link) == -1).all()
    assert np.array_equal(a.land.ore, w.land.ore) and int(a.ev.n) == 0


def crowded():
    """Every table full: each site row alive, a dozen on one cell, all material slots known, all yards full."""
    r = np.random.RandomState(5)
    cells = tuple([200] * 12 + [int(c) for c in r.choice(CFG.n_cells, CFG.max_sites - 12, replace=False)])
    w = world(cells, pop=16)
    M, S = K.N_MATS, CFG.max_sites
    src = np.stack([r.randint(0, 16, M), r.randint(-1, 16, M), r.randint(0, 7, M)], 1)
    pr = np.abs(r.normal(size=(M - 16, len(P)))) * np.asarray(w.mats.props).max(0) * .5
    w = w.replace(mats=w.mats.replace(alive=w.mats.alive | True, src=w.mats.src.at[16:].set(src[16:]),
                                      props=w.mats.props.at[16:].set(jnp.asarray(pr, jnp.float32))))
    return edit(w, stock=jnp.asarray(r.uniform(0, 9, (S, M)), jnp.float32), machine=jnp.asarray(r.randint(0, 4, (S, 6)), jnp.int32),
                count=jnp.asarray(r.randint(1, 30, (S, 6)), jnp.float32), wear=jnp.asarray(r.uniform(0, 1, (S, 6)), jnp.float32))


def test_full_tables_and_a_full_week_of_events():
    w = crowded()
    def drown(w):                                  # other systems have already used up every event row
        return w.replace(ev=w.ev.replace(n=jnp.int32(16), kind=w.ev.kind * 0 + EV["fire"], a=w.ev.a * 0 - 1, cell=w.ev.cell * 0))
    a = run(w, 27, weather=drown, each=lambda w: (sane(w), kinds(w) == [EV["fire"]] * 16 or pytest.fail("an event row was overwritten")))
    assert (np.asarray(a.sites.link[:, 0]) >= 0).all()


def test_links_do_not_change_with_the_order_things_are_found():
    s = crowded().sites
    link, cell = np.asarray(s.link), np.asarray(s.cell)
    for i in range(CFG.max_sites):
        mine = link[i][link[i] >= 0]
        assert len(set(mine)) == len(mine) and i not in mine
        cost = np.asarray(s.cost[i])[link[i] >= 0]
        assert (np.diff(cost) >= 0).all() and (cost > 0).all()
        for k in np.flatnonzero(link[i] >= 0):
            p = [int(c) for c in s.path[i, k] if c >= 0]
            assert p[0] == cell[i] and p[-1] == cell[link[i, k]]


def test_a_long_road_is_thinned_but_whole():
    s = world(cells=(5, 16 * 16 * 1 + 8 * 16 + 8)).sites                 # another face of the cube
    p = np.asarray(s.path[0, 0])
    assert int(s.link[0, 0]) == 1 and p[0] == int(s.cell[0]) and p[p >= 0][-1] == int(s.cell[1])
    q = np.asarray(s.path[1, 0])
    assert float(s.cost[0, 0]) == pytest.approx(float(s.cost[1, 0]), rel=1e-5) and (q >= 0).sum() == (p >= 0).sum()


@pytest.mark.parametrize("hell", ["furnace", "deep frost", "flood", "desert", "crushing riches", "ghost town", "violence"])
def test_extreme_worlds_stay_finite(hell):
    w = with_machine(WHEEL)
    one = jnp.ones(CFG.n_cells)
    w = {"furnace": lambda: w.replace(sky=w.sky.replace(temp=90 * one, wind=60 * one, uv=one, ash=one), life=w.life.replace(dirt=one)),
         "deep frost": lambda: w.replace(sky=w.sky.replace(temp=-120 * one, snow=5000 * one, ice=one)),
         "flood": lambda: w.replace(water=w.water.replace(flow=1e6 * one, speed=30 * one, moist=one, lake=50 * one), sky=w.sky.replace(rain=2000 * one)),
         "desert": lambda: w.replace(water=w.water.replace(flow=0 * one, speed=0 * one, moist=0 * one), life=jax.tree.map(jnp.zeros_like, w.life)),
         "crushing riches": lambda: edit(w, stock=w.sites.stock * 0 + 1e6, value=w.sites.value * 0 + 2000),
         "ghost town": lambda: edit(w, pop=w.sites.pop * 0, labour=w.sites.labour * 0, head=w.sites.head * 0 - 1),
         "violence": lambda: w.replace(ev=w.ev.replace(a=w.ev.a * 0 - 1))}[hell]()
    def shake(w):
        if hell != "violence":
            return w
        k = jnp.resize(jnp.array([EV["quake"], EV["flood"], EV["eruption"]]), 10)
        return w.replace(ev=w.ev.replace(kind=w.ev.kind.at[:10].set(k), cell=w.ev.cell * 0 + 100, a=w.ev.a * 0 - 1, mag=w.ev.mag * 0 + 1, n=jnp.int32(10)))
    a = run(w, 30, weather=shake)
    sane(a)
    assert float(a.sites.stock.max()) < 2e6


def test_idle_hands_make_nothing():
    """With nobody working and no machine there is no way for any stock to rise."""
    w = world()
    w = edit(w, labour=w.sites.labour * 0, link=w.sites.link * 0 - 1, stock=w.sites.stock + 1.)
    f = lambda w: np.asarray(w.sites.stock)
    a = run(w.replace(step=jnp.int32(1)), 1)
    assert (f(a) <= f(w) + 1e-6).all() and np.array_equal(a.land.ore, w.land.ore)


def test_ore_in_store_is_ore_from_the_ground():
    w = world(jobs=(J["mine"],))
    w = edit(w, link=w.sites.link * 0 - 1, value=w.sites.value.at[:, SOFT].set(50.))
    lost = lambda a, b: np.asarray(a.land.ore, np.float64).sum() - np.asarray(b.land.ore, np.float64).sum()
    n = look(w)
    after, t = jax.jit(lambda w, n: make.mine(w, n, jnp.zeros((CFG.max_sites, 8)), G, jax.random.key(1)))(w, n)
    assert lost(w, after) * 1000 == pytest.approx(float(t.sum()) * (1 + make.SPOILED), rel=.02) and float(t.sum()) > 1


def test_a_big_deposit_misses_the_kilos_taken_from_it():
    heap, take = jnp.full((40, K.N_MINERAL), 5000.3), jnp.full((40, K.N_MINERAL), 1e-4)
    dig = lambda heap, key: (heap - make.whole_steps(take, heap, key), None)
    left = jax.lax.scan(dig, heap, jax.random.split(jax.random.key(0), 200))[0]
    assert (np.asarray(heap, np.float64) - np.asarray(left)).mean() == pytest.approx(200 * 1e-4, rel=.05)
    assert float(make.whole_steps(0 * take, heap, jax.random.key(1)).max()) == 0


def test_a_good_mill_is_not_torn_down_for_doing_its_job():
    """Six kinds of machine fill the yard. The mill has ended the longing for flour; the others do nothing here."""
    w = with_machine(WHEEL)
    lib, D = w.lib, CFG.max_designs
    idle = jnp.arange(D)
    pr = lib.prof
    pr = pr.replace(effect=pr.effect.at[10:15].set(0.).at[20].set(0.).at[20, :, E["warm"]].set(9.), mass=pr.mass.at[10:21, K.WOOD].set(300.),
                    life=pr.life, ok=pr.ok.at[20].set(True), crew=pr.crew.at[20].set(0.))
    w = w.replace(lib=lib.replace(alive=(idle < 4) | ((idle >= 10) & (idle <= 20)), prof=pr),
                  sky=w.sky.replace(temp=w.sky.temp * 0 - 15.), ppl=w.ppl.replace(know=w.ppl.know | jnp.uint32(1 << 20)))
    yard = jnp.array([WHEEL, 10, 11, 12, 13, 14])
    w = edit(w, machine=jnp.where(w.sites.alive[:, None], yard, -1), count=w.sites.alive[:, None] * jnp.array([4., 1, 1, 1, 1, 1]),
             want=jnp.zeros((CFG.max_sites, 8)).at[:, E["warm"]].set(.9))
    n = look(w)
    out = jax.jit(machines.run)(w, n)
    assert float(out[0][0, E["crush"]]) > .1
    a = jax.jit(machines.build)(edit(w, output=out[0]), n, out[1], jnp.full(CFG.max_sites, 50.), w.key)[0]
    assert WHEEL in np.asarray(a.machine[0]) and 20 in np.asarray(a.machine[0])


def yards(w, kinds, copies):
    on = w.sites.alive[:, None]
    row = lambda x, none, t: jnp.where(on, jnp.array(list(x) + [none] * (6 - len(x)), t), none)
    return edit(w, machine=row(kinds, -1, jnp.int32), count=row(copies, 0, jnp.float32), wear=jnp.zeros((CFG.max_sites, 6)))


def designs(w, **rows):
    """More designs in the library: d10=dict(lift=2., crew=1., wood=400) and so on; everyone understands them."""
    lib, pr, ids = w.lib, w.lib.prof, [int(k[1:]) for k in rows]
    for i, x in zip(ids, rows.values()):
        x = dict(x)
        crew, wood, temp, fuel = x.pop("crew", 1.), x.pop("wood", 300.), x.pop("temp", 0.), x.pop("fuel", 0.)
        eff = jnp.zeros((8, 8))
        for k, v in x.items():
            eff = eff.at[:, E[k]].set(v)
        pr = pr.replace(effect=pr.effect.at[i].set(eff), crew=pr.crew.at[i].set(crew), mass=pr.mass.at[i].set(0.).at[i, K.WOOD].set(wood),
                        temp=pr.temp.at[i].set(temp), fuel=pr.fuel.at[i].set(fuel), burst=pr.burst.at[i].set(0.), ok=pr.ok.at[i].set(True))
        lib = lib.replace(alive=lib.alive.at[i].set(True))
    bits = functools.reduce(lambda a, b: a | b, [know.bit(jnp.int32(i), 16) for i in ids])
    return w.replace(lib=lib.replace(prof=pr), ppl=w.ppl.replace(know=jnp.where(w.ppl.alive[:, None], w.ppl.know | bits, w.ppl.know)))


wish = lambda **k: jnp.zeros((CFG.max_sites, 8)).at[:, jnp.array([E[e] for e in k])].set(jnp.array(list(k.values())))


def build(w, hands=50.):
    n = look(w)
    f = jax.jit(lambda w, n: machines.build(w, n, jnp.zeros(CFG.max_sites), jnp.full(CFG.max_sites, hands), w.key)[0])
    return f(w, n)


def test_lukewarm_hearths_are_no_foundry():
    """A machine that heats its charge no more than an open fire is built for what else it does, not by the dozen for ore."""
    w = edit(designs(world(), d10=dict(smelt=.5, haul=2., temp=500.)), want=wish(smelt=.9, haul=.3), stock=world().sites.stock.at[:, SOFT].set(50.))
    a = build(w)
    assert 10 in np.asarray(a.machine[0]) and float(a.count[0].sum()) <= 3
    # and a yard full of them is no reason to do without a real furnace
    w = yards(edit(w, want=wish(smelt=.9), stock=w.sites.stock.at[:, HARD].set(50.)), [10], [90.])
    w = w.replace(lib=w.lib.replace(prof=w.lib.prof.replace(fuel=w.lib.prof.fuel * 0)))
    assert FURNACE in np.asarray(build(w).machine[0])


def test_pumps_are_kept_through_a_wet_season():
    """All yards taken. It rains, so twenty pumps stand idle; what they did in the dry months is remembered, and the yard of a
    kind that does next to nothing all year goes instead."""
    w = designs(world(), d10=dict(lift=4.), d11=dict(haul=.01), d12=dict(haul=.01), d13=dict(haul=.01), d14=dict(haul=.01), d15=dict(haul=.01), d20=dict(warm=60., crew=0.))
    w = w.replace(sky=w.sky.replace(temp=w.sky.temp * 0 - 15.), water=w.water.replace(moist=w.water.moist * 0 + .9))
    w = edit(yards(w, [10, 11, 12, 13, 14, 15], [20., 2, 2, 2, 2, 2]), want=wish(warm=.9))
    S = CFG.max_sites
    mem = dict(uid=w.sites.uid, air=jnp.full((S, 8), 1 / 8), hands=w.sites.labour[:, J["work"]], stands=w.sites.machine, stood=jnp.full((S, 6), 99),
               earns=jnp.array([30., .1, .1, .1, .1, .1]) * jnp.ones((S, 1)))
    a = build(w.replace(learn=w.learn.replace(invent=mem)))
    assert 10 in np.asarray(a.machine[0]) and 20 in np.asarray(a.machine[0])
    # whoever has no better place to put it must want it more than that
    few = build(w.replace(learn=w.learn.replace(invent={**mem, "earns": mem["earns"] * 0 + 500.})))
    assert np.array_equal(few.machine, w.sites.machine)


def test_a_great_workshop_is_not_taken_apart_in_an_afternoon():
    w = designs(world(), d10=dict(haul=.01, wood=900.), d20=dict(warm=60., crew=0.))
    w = edit(yards(w.replace(sky=w.sky.replace(temp=w.sky.temp * 0 - 15.)), [10] * 6, [90.] * 6), want=wish(warm=.9))
    assert np.array_equal(build(w, hands=5.).machine, w.sites.machine)
    assert 20 in np.asarray(build(w, hands=500.).machine[0])


def test_no_more_machines_than_people_to_work_them():
    w = edit(designs(world(), d10=dict(lift=6., crew=2., wood=100.)), want=wish(lift=.97))
    w = w.replace(water=w.water.replace(moist=w.water.moist * 0 + .05), life=w.life.replace(farm=w.life.farm * 0 + .5))
    w = edit(w, stock=w.sites.stock.at[:, K.WOOD].set(500.))
    for _ in range(12):
        w = w.replace(sites=build(w, hands=200.))
    c = np.asarray((w.sites.count * (w.sites.machine == 10))[0].sum())
    assert 1 <= c * 2 <= max(float(w.sites.labour[0, J["work"]]), 2)


def test_the_best_runs_first_and_nothing_runs_at_a_loss():
    w = designs(world(jobs=(J["work"],)), d10=dict(crush=.1, spin=3e-3, crew=1.), d11=dict(spin=3e-3, crew=1.), d12=dict(haul=.01, crew=5.))
    w = yards(w, [10, 11, 12], [5., 5., 5.])
    go = jax.jit(machines.run)
    n = look(w)
    load = lambda **k: n.replace(load=wish(**k))
    share = np.asarray(go(w, load(crush=.5, spin=.015, haul=1.))[4][0])
    assert share[0] > .9 and share[1] < .01                  # the mill's own spindle has done the spinning
    assert share[2] == 0                                     # five people to spare a fiftieth of one
    share = np.asarray(go(w, load(spin=.03))[4][0])
    assert share[0] > .9 and share[1] > .9                   # where there is work for both, both run


def test_ruins_keep_their_machines_and_forgotten_designs_vanish():
    w = with_machine(WHEEL)
    left = edit(w, alive=w.sites.alive.at[1].set(False))
    a = run(left, 10)
    assert float(a.sites.count[1, 0]) == 3 and 0 < float(a.sites.wear[1, 0]) < .1 and float(a.sites.output[1].sum()) == 0
    struck = run(w.replace(lib=w.lib.replace(alive=w.lib.alive.at[WHEEL].set(False))), 1)
    assert (np.asarray(struck.sites.machine) != WHEEL).all() and float(struck.sites.output[0, E["crush"]]) == 0


def test_library_is_surveyed_the_same_in_slices(monkeypatch):
    w = edit(crowded(), machine=jnp.full((CFG.max_sites, 6), -1), count=jnp.zeros((CFG.max_sites, 6)))
    n, S = look(w), CFG.max_sites
    f = lambda: jax.jit(lambda w, n: machines.build(w, n, jnp.zeros(S), jnp.full(S, 9.), w.key)[0])(w, n)
    a = f()
    monkeypatch.setattr(machines, "AT_ONCE", 10)
    b = f()
    assert np.array_equal(a.machine, b.machine) and np.array_equal(a.count, b.count)
    assert int((a.count != w.sites.count).sum()) > 0


# ---------------------------------------------------------------- need, worth, stores

def test_a_new_world_has_no_loose_types():
    """A weakly typed leaf makes the big step compile twice."""
    s = _init()(strong(world())).sites
    assert not [jax.tree_util.keystr(p) for p, x in jax.tree_util.tree_leaves_with_path(s) if x.weak_type]
    assert s.warm.dtype == s.fed.dtype == jnp.float32


worth = jax.jit(lambda w, n: (needs.new_value(w, n, n.blown) - .85 * w.sites.value) / .15)
CLOTH = METAL + 1


def with_cloth(own, woven):
    """Raw fibre and a cloth made of it lie side by side."""
    w = world()
    m = w.mats
    w = w.replace(mats=m.replace(alive=m.alive.at[CLOTH].set(True), props=m.props.at[CLOTH].set(jnp.asarray(
        props(density=600, strength=60, toughness=.8, hardness=.7, melt=380, ignite=260, energy=15, fibrous=.94)))))
    pop = w.sites.pop * 1.
    return edit(w, link=w.sites.link * 0 - 1, stock=w.sites.stock.at[:, K.FIBRE].set(own * pop).at[:, CLOTH].set(woven * pop))


def test_cloth_stops_being_wanted_once_all_are_dressed():
    price = lambda w: float(worth(w, look(w))[0, CLOTH])
    bare, some, plenty = price(with_cloth(0., 0.)), price(with_cloth(0., .006)), price(with_cloth(0., .03))
    assert bare > 1.5 * some > 6 * plenty
    # whatever they are dressed in counts
    assert price(with_cloth(.03, 0.)) < .2 * bare


def test_idle_spindles_do_no_work():
    """Twice the wheels in a village that is dressed spin no more thread, and longing for spinning does not grow."""
    w = with_machine(WHEEL)
    eff = w.lib.prof.effect
    w = w.replace(lib=w.lib.replace(prof=w.lib.prof.replace(effect=eff.at[WHEEL].set(0.).at[WHEEL, :, E["spin"]].set(.01))))
    f = lambda k: run(edit(w, count=w.sites.count * k), 1).sites.output[0, E["spin"]]
    few, many = float(f(1.)), float(f(20.))
    assert 0 < few <= many * 1.001 and many < 1.1e-4 * 40 + 1e-6


def test_cloth_is_worth_more_in_the_cold_and_under_a_fierce_sun():
    w = with_cloth(0., 0.)
    sky = lambda w, **k: w.replace(sky=w.sky.replace(**{n: jnp.full(CFG.n_cells, v) for n, v in k.items()}))
    price = lambda w: float(worth(w, look(w))[0, CLOTH])
    mild, cold, fierce = price(sky(w, temp=30., uv=0.)), price(sky(w, temp=-15., uv=0.)), price(sky(w, temp=30., uv=1.))
    assert cold > mild + 10 and fierce > mild + 1


def test_a_neighbours_longing_is_a_price_here():
    w = world()
    near = int(jnp.argmax(w.sites.link[0] >= 0))
    other = int(w.sites.link[0, near])
    v = w.sites.value.at[:, HARD].set(0.)
    quiet, keen = edit(w, value=v), edit(w, value=v.at[other, HARD].set(500.))
    price = lambda w: float(look(w).sells[0, HARD])
    assert price(quiet) == 0 and 100 < price(keen) < 500


def test_food_keeps_in_jars_and_salted_meat_outlasts_fresh():
    w = with_cloth(0., 0.)
    m = w.mats
    pot = m.replace(props=m.props.at[CLOTH].set(jnp.asarray(props(density=2000, strength=20, toughness=.1, hardness=5, melt=1500, tight=.9))),
                    src=m.src.at[CLOTH].set(jnp.array([5, -1, 0])))
    food = w.sites.stock.at[:, K.MEAT].set(1.).at[:, CLOTH].set(0.)
    lost = lambda stock: 1 - float(make.rot(w.replace(mats=pot), look(w), stock)[0, K.MEAT])
    assert 0 < lost(food.at[:, CLOTH].set(2.)) < .6 * lost(food)


def test_short_stores_are_eked_out_but_a_good_catch_is_eaten():
    w = edit(world(), stock=world().sites.stock.at[:, :K.N_LIVING].set(0.).at[:, K.MEAT].set(.25))
    n, none = look(w), jnp.zeros((CFG.max_sites, 8))
    ate = lambda got: float(make.kitchen(w, n, none, jnp.zeros(CFG.max_sites), got)[1][0])
    assert ate(jnp.zeros_like(w.sites.stock)) < .9 < ate(w.sites.stock)


def test_hunters_dress_in_hides_even_in_deep_frost():
    w = world(jobs=(J["forage"],))
    w = w.replace(sky=w.sky.replace(temp=jnp.full(CFG.n_cells, -20.)))
    meat, hides = make.wild(w, look(w), CFG, G)
    assert float(meat[0]) > 0 and .02 < float(hides[0] / meat[0]) <= .06
    sea = w.replace(life=w.life.replace(game=w.life.game * 0))               # fish only
    assert float(make.wild(sea, look(sea), CFG, G)[1][0]) == 0


def test_people_without_a_roof_build_one():
    w = world(jobs=(J["work"],))
    lab = lambda house: float(needs.sensible(edit(w, house=house, stock=w.sites.stock.at[:, K.WOOD].set(50.)), G)[0, J["build"]])
    assert lab(w.sites.pop * 0.) > 10 and lab(w.sites.pop * 1.) == 0


# ---------------------------------------------------------------- from ore to metal

def test_ore_next_door_is_dug_and_carried_home():
    w = world(jobs=(J["mine"],))
    ore = w.land.ore * 0
    cell = int(w.sites.cell[0])
    beside, far = int(G.nbr[cell, 0]), int(G.nbr[int(G.nbr[cell, 0]), 0])
    dug = lambda c: float(mine(*(lambda w: (w, look(w)))(w.replace(land=w.land.replace(ore=ore.at[c, 0].set(2000.)))), jnp.zeros((CFG.max_sites, 8)))[0, 0])
    home, near = dug(cell), dug(beside)
    assert home > 2 * near > 0 and dug(far) == 0


def test_an_unfamiliar_stone_is_worth_a_pocketful():
    w = world()
    few, many = edit(w, stock=w.sites.stock.at[:, HARD].set(0.)), edit(w, stock=w.sites.stock.at[:, HARD].set(5.))
    price = lambda w: float(worth(w, look(w))[0, HARD])
    assert price(few) > 20 and price(many) < price(few) / 5


def test_only_smokeless_fuel_blown_on_gets_past_an_open_fire():
    f = lambda e, wind=5.: float(needs.ember_heat(jnp.float32(e), jnp.float32(wind)))
    assert f(8) <= 730 and f(16) <= 730 and 950 < f(28) < f(30) < 1150 and f(30, 15.) > f(30, 0.) + 50


def test_a_pot_of_embers_makes_a_little_metal_and_eats_its_fuel():
    w = world(jobs=(J["work"],))
    char = METAL + 1
    m = w.mats
    w = w.replace(mats=m.replace(alive=m.alive.at[METAL].set(True).at[char].set(True), props=m.props.at[char].set(jnp.asarray(
        props(density=400, strength=2, melt=3400, ignite=350, energy=31)))))
    def go(coal, logs=0.):
        a = edit(w, stock=w.sites.stock.at[:, SOFT].set(20.).at[:, METAL].set(.01).at[:, char].set(coal).at[:, K.WOOD].set(logs), value=w.sites.value.at[:, METAL].set(300.),
                 link=w.sites.link * 0 - 1)
        n = look(a)
        zero = jnp.zeros(CFG.max_sites)
        return make.workshops(a, n, jnp.zeros((CFG.max_sites, 8)), zero, zero, a.sites.stock, jnp.full(CFG.max_sites, 10.), a.key)[1][0]
    with_it, without, by_wood = go(2.), go(0.), go(0., 20.)
    assert .005 < float(with_it[METAL]) - .01 < .1 and float(with_it[char]) < 1.95
    assert float(without[METAL]) == pytest.approx(.01)
    assert float(by_wood[METAL]) > .015 and float(by_wood[K.WOOD]) < 19.9          # embers of an ordinary log fire


# ---------------------------------------------------------------- the real law of materials

def test_what_was_found_can_be_made_again(monkeypatch):
    """Discover with the planet's own chemistry, then look the recipe up: same stuff, true share and yield, and never colder."""
    monkeypatch.undo()
    from kindling import materials
    w = materials.init(world(), CFG, G)
    found = []
    f = jax.jit(recipes.try_out)
    for a, b, p, t in ((K.WOOD, -1, 0, 525.), (K.WOOD, -1, 0, 700.), (4, K.WOOD, 0, 1350.), (5, K.WOOD, 0, 1350.), (6, K.WOOD, 0, 1600.),
                       (7, K.WOOD, 0, 1600.), (K.GRAIN, -1, 1, 20.), (K.FIBRE, -1, 4, 20.), (9, 10, 0, 1350.)):
        was = w.mats.alive
        w, slot, share, out = f(w, jnp.int32(a), jnp.int32(b), jnp.int32(p), jnp.float32(t))
        if not bool(was[slot]) and float(out) > .01:
            found.append((int(slot), t, float(share), float(out)))
    assert len(found) >= 3
    bk = jax.jit(recipes.book)(w)
    for slot, t, share, was in found:
        h, r = int(recipes.heat_index(t)), slot - K.N_RAW
        out, part = float(bk.out[r, h]), float(bk.part[r, h])
        assert out >= was - 2e-3                      # as good a yield as the first time, or a better one
        assert out > was + 1e-3 or min(abs(part - share), abs(1 - part - share)) < 1e-5 or int(bk.b[r]) < 0
    out = np.asarray(bk.out)
    assert (np.diff(out, axis=1) >= 0).all() and out.max() <= 1 and (out[~np.asarray(w.mats.alive)[K.N_RAW:]] == 0).all()


def test_metal_that_is_dirt_here_and_a_treasure_there_finds_its_way():
    """Strangers with little to offer still get some: the price lies between what the two think of it."""
    w = world()
    near = int(jnp.argmax(w.sites.link[0] >= 0))
    other = int(w.sites.link[0, near])
    st = w.sites.stock.at[:, METAL].set(0.).at[0, METAL].set(500.)
    v = (w.sites.value * 0 + 1.).at[0, METAL].set(1.).at[other, METAL].set(180.)
    a = tr.trade(edit(w, stock=st, value=v), CFG, G)
    got = float(a.sites.stock[other, METAL])
    assert got > .01 and float(a.sites.stock[:, METAL].sum()) == pytest.approx(500., rel=1e-6)


def test_hungry_people_stay_at_the_pump():
    w = with_machine(WHEEL)
    pr = w.lib.prof
    w = w.replace(lib=w.lib.replace(prof=pr.replace(crew=pr.crew.at[WHEEL].set(2.))), life=w.life.replace(crop=w.life.crop * 0))
    w = edit(w, fed=w.sites.fed * .5, want=w.sites.want.at[:, E["crush"]].set(.9))
    with_, without = needs.sensible(w, G), needs.sensible(edit(w, machine=w.sites.machine * 0 - 1), G)
    assert float(with_[0, J["work"]]) > float(without[0, J["work"]]) + 1
    assert np.allclose(with_.sum(1), without.sum(1), rtol=1e-5) and float(with_[0, J["forage"]]) > 0


def test_what_the_land_offers_decides_what_food_asks_for():
    """Dry fields give grain for the millstone, damp ones roots for the press, warm damp ones fruit that wants neither; and
    where people live on game little of either is needed."""
    w = world()
    ask = lambda moist, temp, **k: look(edit(w, **k).replace(water=w.water.replace(moist=w.water.moist * 0 + moist), sky=w.sky.replace(temp=w.sky.temp * 0 + temp)))
    dry, damp, warm = ask(.3, 12.), ask(.9, 8.), ask(.9, 28.)
    c, p = E["crush"], E["press"]
    assert float(dry.seed[0]) == 1 and float(damp.seed[0]) == 0 and float(damp.root[0]) > .9
    assert float(dry.load[0, c]) > 1.2 * float(damp.load[0, c]) and float(damp.load[0, p]) > 1.2 * float(dry.load[0, p])
    assert float(warm.load[0, p]) < .8 * float(damp.load[0, p])
    game = ask(.3, 12., stock=w.sites.stock.at[:, K.MEAT].add(50.))
    assert float(game.staple[0]) < .5 * float(dry.staple[0])
    # grinding by machine feeds more people from grain than from roots
    idle, got = jnp.zeros(CFG.max_sites), jnp.zeros_like(w.sites.stock)
    def saved(n, e):
        ate = lambda out: float((w.sites.stock - make.kitchen(w, n, out, idle, got)[0])[0, K.GRAIN])
        none = jnp.zeros((CFG.max_sites, K.N_EFFECTS))
        return ate(none) - ate(none.at[:, e].set(9.))
    assert saved(dry, c) > 1.2 * saved(damp, p) > 0
