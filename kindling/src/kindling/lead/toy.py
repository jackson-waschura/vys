"""A small stand-in world so `lead` can be tested, trained and measured without the other packages.

NOT the real economy: one page of plain rules (crops that need a warm season, thinning game, cold winters, tools from
ore, houses from wood) that make labour choices matter. A standing crop of 1 is 10 t. Units follow core.state: tonnes, person-weeks, weeks.
"""
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K
from ..core.det import segcount, segsum
from ..core.names import E, J, P
from ..core.state import empty_world
from . import tree

CFG = K.Cfg(16, 2048, 24, 32, 32, 4)
ORE, TOOL = 4, 16
YEAR = K.STEPS_PER_YEAR


def make(cfg, g, key, n_sites=20, pop=36):
    """Founders scattered over one region; kin live together. Pure JAX, so it can be vmapped over keys."""
    w = empty_world(cfg, key)
    k = jax.random.split(jax.random.fold_in(key, 5), 16)
    Q, S, C = cfg.max_people, cfg.max_sites, cfg.n_cells
    U = lambda i, *s: jax.random.uniform(k[i], s)
    xyz = jnp.asarray(g.xyz)
    # sites: random cells of the mid latitudes on one face, distinct by construction
    band = (jnp.arange(C) < cfg.n_face ** 2)
    cell = jnp.argsort(jnp.where(band, U(0, C), 2.), stable=True)[:S].astype(jnp.int32)
    live = jnp.arange(S) < n_sites
    d = jnp.sqrt(((xyz[cell][:, None] - xyz[cell][None]) ** 2).sum(-1)) * K.RADIUS_KM
    d = jnp.where(live[:, None] & live[None] & ~jnp.eye(S, dtype=bool), d, jnp.inf)
    link = jnp.argsort(d, 1, stable=True)[:, :K.LINKS].astype(jnp.int32)
    dk = jnp.take_along_axis(d, link, 1)
    near = jnp.isfinite(dk)
    n = n_sites * pop
    alive = jnp.arange(Q) < n
    site = jnp.where(alive, jnp.arange(Q) // pop, -1).astype(jnp.int32)
    temper = jnp.clip(.45 * jax.random.normal(k[1], (Q, K.N_TEMPER)), -1, 1)
    folk = jnp.mod(U(2, S)[jnp.clip(site, 0)] + .02 * U(3, Q), 1.)
    age = (U(4, Q) * 50 * YEAR).astype(jnp.int32)
    raw = jnp.arange(K.N_MATS) < 8
    props = w.mats.props.at[jnp.array([0, 1, 2, 3]), P["food"]].set(jnp.array([0, 0, .2, .2]))
    props = props.at[0, P["energy"]].set(16.).at[0, P["hardness"]].set(2.).at[0, P["strength"]].set(40.)
    props = props.at[jnp.array([ORE, TOOL]), P["hardness"]].set(jnp.array([4., 7.]))
    props = props.at[jnp.array([ORE, TOOL]), P["strength"]].set(jnp.array([30., 300.])).at[TOOL, P["toughness"]].set(.7)
    stock = jnp.zeros((S, K.N_MATS)).at[:, 2].set(pop * .005 * 12).at[:, 0].set(pop * .05) * live[:, None]
    c = jnp.arange(C)
    w = w.replace(
        next_uid=jnp.int32(n), next_site_uid=jnp.int32(n_sites),
        land=w.land.replace(soil=.1 + .85 * U(5, C), ore=w.land.ore.at[:, 0].set(100 * U(6, C) ** 2)),
        water=w.water.replace(moist=.3 + .6 * U(7, C)),
        life=w.life.replace(forest=.1 + .8 * U(8, C), game=.2 + .7 * U(9, C)),
        mats=w.mats.replace(alive=raw | (jnp.arange(K.N_MATS) == TOOL), props=props),
        ppl=w.ppl.replace(alive=alive, uid=jnp.where(alive, jnp.arange(Q), -1).astype(jnp.int32), born=jnp.where(alive, -age, 0),
                          site=site, health=jnp.where(alive, jnp.float32(.9), 0.), temper=temper, skill=.35 * U(10, Q, K.N_JOBS), folk=folk),
        sites=w.sites.replace(alive=live, cell=cell, uid=jnp.where(live, jnp.arange(S), -1).astype(jnp.int32),
                              pop=jnp.where(live, pop, 0).astype(jnp.int32), stock=stock, house=live * pop * .7,
                              warm=live * 1., fed=live * 1., link=jnp.where(near, link, -1),
                              cost=jnp.where(near, dk / 60, 0.)))
    return _weather(w, g)


def _weather(w, g):
    """A year whose winters differ from place to place and year to year."""
    a = 2 * jnp.pi * w.step / YEAR
    yr = w.step // YEAR
    bad = 14 * tree.unit(yr, 0, jax.random.bits(w.key, (), jnp.uint32) + 5)
    lat, lon = jnp.asarray(g.lat), jnp.asarray(g.lon)
    t = 13 - 14 * jnp.sin(jnp.abs(lat)) + 13 * jnp.sin(a) - bad * jnp.clip(-jnp.sin(a), 0, 1) + 2 * jnp.sin(3 * lon)
    return w.replace(sky=w.sky.replace(temp=t))


def step(w, cfg, g, key):
    """People, nature and economy in one, run before lead.step."""
    p, s, S, Q = w.ppl, w.sites, cfg.max_sites, cfg.max_people
    w = _weather(w, g)
    c = jnp.clip(s.cell, 0)
    T = w.sky.temp[c]
    pop = jnp.maximum(s.pop, 1).astype(jnp.float32)
    yrs = (w.step - p.born) / YEAR
    power = jnp.clip((yrs - 4) / 12, 0, 1) * jnp.clip((75 - yrs) / 20, .2, 1) * p.health
    sk = jnp.take_along_axis(p.skill, p.job[:, None], 1)[:, 0]
    eff = jnp.where(p.alive, power * (.5 + sk), 0.)
    L = jnp.stack([segsum(jnp.where(p.job == j, eff, 0.), p.site, S) for j in range(K.N_JOBS)], 1)
    st = s.stock
    kit = 1 + .9 * jnp.clip(st[:, TOOL] / (.01 * pop), 0, 1)
    know = s.output[:, 0]                                        # craft knowledge of the place, kept by the toy only
    gain = kit * (1 + know)
    know = jnp.clip(know + .0008 * L[:, J["invent"]] / (1 + .1 * L[:, J["invent"]]) - .0003 * know, 0, 1.5)
    # food: gathering thins out; crops store summer work and pay in autumn. 1 t = 200 person-weeks
    wild = w.life.game[c] ** 2 * 45
    gather = wild * (1 - jnp.exp(-6.0 * L[:, J["forage"]] / jnp.maximum(wild, 1))) * jnp.clip((T + 20) / 25, .25, 1)
    warm = jnp.clip((T - 5) / 10, 0, 1)
    fields = 20 * (1 - jnp.exp(-L[:, J["farm"]] / 20))             # good land runs out
    sky = .35 + .95 * tree.unit(s.uid, w.step // YEAR, jax.random.bits(w.key, (), jnp.uint32) + 6)     # wet and dry years
    crop = w.life.crop[c] * 10 + warm * .062 * sky * fields * w.land.soil[c] * (.4 + w.water.moist[c]) * gain
    reap = jnp.where(T < 9, .25, 0.) * crop
    crop = (crop - reap) * .999
    food = st[:, 2] * .993 + gather * kit ** .5 / 200 + reap * 1.2
    need = pop / 200
    ate = jnp.minimum(food, need)
    # heat, wood, houses, tools
    forest = w.life.forest[c]
    wood = st[:, 0] + .25 * L[:, J["wood"]] * (.2 + forest) * gain
    room = jnp.clip(s.house / pop, 0, 1)
    cold = jnp.clip(14 - T, 0, 40) * .0022 * pop * (1.5 - .8 * room)
    burn = jnp.minimum(wood, cold)
    ore = st[:, ORE] + .02 * L[:, J["mine"]] * jnp.clip(w.land.ore[c, 0] / 30, 0, 1) * gain
    beams = jnp.minimum(wood - burn, .04 * L[:, J["build"]])
    forge = jnp.minimum(ore, .012 * L[:, J["work"]])
    stock = (st.at[:, 2].set(food - ate).at[:, 0].set(wood - burn - beams).at[:, ORE].set(ore - forge)
             .at[:, TOOL].set(st[:, TOOL] * .994 + .8 * forge))
    fed = jnp.where(s.alive, ate / need, 0.)
    warmth = jnp.where(s.alive, jnp.where(cold > 1e-6, burn / jnp.maximum(cold, 1e-6), 1.), 0.)
    # haulers even out food with the first two links
    move = jnp.zeros((S,))
    for k in range(2):
        o = jnp.clip(s.link[:, k], 0)
        gap = jnp.where(s.link[:, k] >= 0, stock[:, 2] / pop - stock[o, 2] / pop[o], 0.)
        q = jnp.round(jnp.clip(gap * .1 * pop, 0, .04 * L[:, J["haul"]]) / 1e-4) * 1e-4
        move = move - q + segsum(q * .95, jnp.where(s.link[:, k] >= 0, o, -1), S, 1e-4)
    stock = jnp.maximum(stock.at[:, 2].add(move), 0)
    want = s.want.at[:, E["haul"]].set(jnp.clip(1 - fed, 0, 1)).at[:, E["crush"]].set(.4).at[:, E["warm"]].set(1 - warmth)
    value = jnp.zeros((S, K.N_MATS)).at[:, 2].set(1 + 3 * jnp.clip(1 - stock[:, 2] / (need * 20), 0, 1)).at[:, 0].set(.3).at[:, TOOL].set(6.)
    # bodies
    site = jnp.clip(p.site, 0)
    heal = .05 * (fed[site] - .72) + .03 * (warmth[site] - .75)
    health = jnp.clip(p.health + jnp.where(heal < 0, 1.6 * heal, heal), 0, 1)
    k = jax.random.split(key, 4)
    risk = .0001 + .00004 * jnp.exp(jnp.clip(yrs - 25, 0, 80) / 9) + .06 * jnp.clip(.3 - health, 0, .3) + .0012 * (yrs < 3)
    alive = p.alive & (jax.random.uniform(k[0], (Q,)) > risk)
    fertile = alive & (yrs > 16) & (yrs < 42) & (health > .5)
    # The free row a child gets depends only on order, so this stays exact on replay.
    birth = fertile & (jax.random.uniform(k[1], (Q,)) < .0045 * jnp.clip(fed[site] * 3 - 2, 0, 1) * jnp.clip(2.5 - pop[site] / 150, 0, 1))
    mums = jnp.nonzero(birth, size=64, fill_value=-1)[0]
    free = jnp.nonzero(~alive & ~p.alive, size=64, fill_value=-1)[0]
    ok = (mums >= 0) & (free >= 0)
    row = jnp.where(ok, free, Q)
    m = jnp.clip(mums, 0)
    put = lambda a, v: a.at[row].set(v, mode="drop")
    order = jnp.cumsum(ok) - 1
    mix = .5 * (p.temper[m] + p.temper[jnp.roll(m, 1)])
    learned = jnp.clip(p.skill + .006 * jax.nn.one_hot(p.job, K.N_JOBS) * (1 - p.skill), 0, 1)
    p = p.replace(
        alive=put(alive, True), uid=put(p.uid, (w.next_uid + order).astype(jnp.int32)), born=put(p.born, w.step),
        site=put(p.site, p.site[m]), health=put(health, .8), mum=put(p.mum, p.uid[m]),
        temper=put(p.temper, jnp.clip(mix + .3 * jax.random.normal(k[2], (64, K.N_TEMPER)), -1, 1)),
        skill=put(learned, .3 * jax.random.uniform(k[3], (64, K.N_JOBS))),
        folk=put(p.folk, p.folk[m]), fame=put(p.fame, 0.))
    n = segcount(p.site, S, p.alive)
    live = s.alive & (n > 0)
    return w.replace(
        ppl=p, next_uid=w.next_uid + ok.sum().astype(jnp.int32),
        life=w.life.replace(crop=w.life.crop.at[jnp.where(s.alive, c, cfg.n_cells)].set(crop / 10, mode="drop"),
                            farm=w.life.farm.at[jnp.where(s.alive, c, cfg.n_cells)].set(.2, mode="drop")),
        sites=s.replace(alive=live, pop=n, labour=L, stock=stock * live[:, None], fed=fed, warm=warmth, want=want, value=value,
                        output=s.output.at[:, 0].set(know), house=s.house * .9985 + beams * 12))


def run(w, cfg, g, weeks, follow=None, lead=True):
    """Scan toy + lead. `follow(w)` picks what to record each week. Keys depend only on the planet key and the week."""
    from . import step as lead_step
    from ..core.events import clear

    def one(w, _):
        k = jax.random.split(jax.random.fold_in(w.key, w.step), 2)
        w = w.replace(ev=clear(w.ev))
        w = step(w, cfg, g, k[0])
        w = lead_step(w, cfg, g, k[1]) if lead else w
        out = follow(w) if follow else None
        return w.replace(step=w.step + 1), out

    return jax.lax.scan(one, w, None, length=weeks)


def forest_faults(leader, alive, span):
    """numpy check used by the tests: number of (cycles, links to the dead, over-full leaders)."""
    leader, alive = np.asarray(leader), np.asarray(alive)
    Q = len(leader)
    p = leader.copy()
    for _ in range(int(np.ceil(np.log2(Q))) + 1):
        p = np.where(p >= 0, p[np.clip(p, 0, None)], -1)
    bad = (leader >= 0) & (~alive | ~alive[np.clip(leader, 0, None)])
    kids = np.bincount(leader[leader >= 0], minlength=Q)
    return int((p >= 0).sum()), int(bad.sum()), int((kids > np.asarray(span)).sum())
