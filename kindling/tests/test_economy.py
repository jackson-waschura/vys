"""Economy on small made-up worlds: weather, minerals and machines here are written by hand, no sibling packages."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kindling import economy as eco
from kindling.core import config as K, know
from kindling.core.grid import make_grid
from kindling.core.names import E, EV, J, PL, P, PROBES
from kindling.core.state import empty_world
from kindling.economy import links, machines, make, market as tr, needs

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
    """Keep `materials` out of these tests; the one about discovery puts its own law in."""
    monkeypatch.setattr(make, "_materials", lambda: lambda w, a, b, process, temp: (w, jnp.int32(-1)))
    monkeypatch.setattr(needs, "food_need", lambda w, pop: .85 * pop)
    monkeypatch.setattr(machines, "shaking", lambda w, cells, km, live: jnp.where(
        live & (w.ev.kind == EV["quake"]), w.ev.mag * jnp.exp(-km / 25), 0.).max(1))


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
mine = jax.jit(lambda w, n, out: make.mine(w, n, out, G)[1])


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
    f = _step()
    for i in range(n):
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
    w = run(w, 60, each=lambda w: (seen.extend(kinds(w)), left.append(float(w.land.ore[100, 0]))))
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


def test_cold_burns_wood_and_clothes_and_roofs_save_it():
    w = world()
    cold = w.replace(sky=w.sky.replace(temp=jnp.full(CFG.n_cells, -20.)))
    heat = lambda w: float(look(w).heat_kw[0])
    assert heat(w) < .2 * heat(cold)
    housed = edit(cold, house=cold.sites.pop * 1.)
    naked = edit(cold, stock=cold.sites.stock.at[:, K.FIBRE].set(0.))
    assert heat(housed) < .8 * heat(cold) and heat(cold) < .95 * heat(naked)
    bare = edit(cold, stock=cold.sites.stock.at[:, K.WOOD].set(0.).at[:, K.FIBRE].set(0.))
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
                                        src=m.src.at[slot].set(jnp.stack([a, b, process])))), slot
    monkeypatch.setattr(make, "_materials", lambda: law)
    w = world(jobs=(J["invent"], J["work"], J["farm"]))
    w = edit(w, stock=w.sites.stock.at[:, SOFT].set(5.))
    zero, S = jnp.zeros((CFG.max_sites, 8)), CFG.max_sites

    @jax.jit
    def craft(w, k):
        w, stock, _ = make.workshops(w, needs.look(w, CFG, G), zero, jnp.zeros(S), jnp.zeros(S), w.sites.stock, jnp.ones(S), k)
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
    a, b = needs.sensible(cheap), needs.sensible(dear)
    assert float(a[0, J["wood"]]) < .3 * float(b[0, J["wood"]]) and float(a[0, J["work"]]) > float(b[0, J["work"]])
    assert np.allclose(a.sum(1), w.sites.labour.sum(1), rtol=1e-5)
    assert np.array_equal(run(w, 1).sites.labour, w.sites.labour)       # orders themselves belong to `people`


def test_activity_reports_what_runs():
    share, kw = eco.activity(with_machine(WHEEL), CFG, G)
    assert 0 < float(share[0, 0]) <= 1 and float(share[0, 1]) == 0 and kw.shape == share.shape
