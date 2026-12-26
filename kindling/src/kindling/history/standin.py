"""NOT the simulation. A cheap make-believe world with the right shapes, for testing the recorder and the viewer before
or without the real packages. People are born, move, lead and die, sites trade, random block piles count as machines;
none of it means anything. Recordings made with it say so in their title.
"""
import functools
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K, events
from ..core.det import segcount
from ..core.grid import make_grid
from ..core.names import EV, N_PARTS
from ..core.state import empty_world


def _noise(xyz, key, waves=24, lo=1.5, hi=9.):
    k1, k2, k3 = jax.random.split(key, 3)
    d = jax.random.normal(k1, (waves, 3))
    f = jnp.geomspace(lo, hi, waves)
    d = d / jnp.linalg.norm(d, axis=1, keepdims=True) * f[:, None]
    return (jnp.sin(xyz @ d.T + jax.random.uniform(k2, (waves,)) * 6.28) / f ** .8).sum(1)


def _design(key, step, maker, maker_uid, site):
    """Random blocks and a random profile."""
    k = jax.random.split(key, 9)
    shape = K.DESIGN_SHAPE
    part = jnp.where(jax.random.uniform(k[0], shape) < .35, jax.random.randint(k[1], shape, 1, N_PARTS), 0)
    eff = jnp.zeros((8, 8)).at[:, jax.random.randint(k[2], (), 0, 8)].set(jax.random.uniform(k[3], (8,)) * 8)
    return dict(part=part, orient=jax.random.randint(k[4], shape, 0, 6), mat=jnp.where(part > 0, jax.random.randint(k[5], shape, 0, 12), 0),
                effect=eff, power=eff.sum(1) * 700., omega=jnp.where(part > 3, jax.random.normal(k[6], shape) * 4, 0.),
                mass=jnp.zeros(K.N_MATS).at[:12].set(jax.random.uniform(k[7], (12,)) * 90), crew=1. * jax.random.randint(k[8], (), 0, 4))


def create(cfg, seed=0, people=200):
    g = jax.tree.map(jnp.asarray, make_grid(cfg.n_face))
    key = jax.random.key(seed)
    w = empty_world(cfg, key)
    k = jax.random.split(key, 12)
    C, S, Q = cfg.n_cells, cfg.max_sites, cfg.max_people
    h = _noise(g.xyz, k[0])
    h = (h - jnp.quantile(h, .55)) * 1400
    low = jnp.argmin(jnp.where(h[g.nbr] < h[:, None], h[g.nbr], jnp.inf), 1)
    down = jnp.where(h[g.nbr].min(1) < h, g.nbr[jnp.arange(C), low], jnp.arange(C))
    wet = jnp.clip(.5 + .3 * _noise(g.xyz, k[1]), 0, 1)
    n0 = max(4, S // 12)
    score = jnp.where((h > 0) & (h < 900), jax.random.uniform(k[2], (C,)) + wet, -1)
    cell = jax.lax.top_k(score, S)[1].astype(jnp.int32)
    on, who = jnp.arange(S) < n0, jnp.arange(Q) < min(people, Q)
    site = jnp.arange(Q) % n0
    p, s = w.ppl, w.sites
    p = p.replace(alive=who, uid=jnp.where(who, jnp.arange(Q), -1), born=jnp.where(who, -jax.random.randint(k[3], (Q,), 0, 2000), 0),
                  site=jnp.where(who, site, -1), health=jnp.where(who, .9, 0.), temper=jnp.tanh(jax.random.normal(k[4], (Q, 8))),
                  folk=((site % 5) / 5 + .015 * jax.random.normal(k[5], (Q,))) % 1.)
    mats = w.mats.replace(alive=jnp.arange(K.N_MATS) < K.N_RAW, props=jax.random.uniform(k[6], w.mats.props.shape)
                          * jnp.array([9000., 300, 1, 10, 1800, 900, 20, 1, 1, 1, 1, 1]))
    w = w.replace(land=w.land.replace(height=h, down=down.astype(jnp.int32), soil=wet, plate=(g.xyz @ jax.random.normal(k[7], (3, 12))).argmax(1).astype(jnp.int32)),
                  water=w.water.replace(moist=wet), life=w.life.replace(forest=jnp.where(h > 0, wet, 0.)), ppl=p, mats=mats,
                  causes=w.causes.replace(seed=jnp.int32(seed)),
                  sites=s.replace(alive=on, cell=jnp.where(on, cell, -1), uid=jnp.where(on, jnp.arange(S), -1)),
                  next_uid=jnp.int32(min(people, Q)), next_site_uid=jnp.int32(n0))
    return _census(w)


def _census(w):
    """Heads, followers and headcounts from who lives where: the lowest row in a site leads it, sites with near ids unite."""
    p, s = w.ppl, w.sites
    S, Q = s.alive.shape[0], p.alive.shape[0]
    at = jnp.where(p.alive, p.site, -1)
    pop = segcount(at, S)
    row = jnp.arange(Q)
    head = jax.ops.segment_min(jnp.where(at >= 0, row, Q), jnp.where(at >= 0, at, S), S + 1)[:S]
    top = jax.ops.segment_min(head, jnp.arange(S) // 4, S // 4 + 1)[jnp.arange(S) // 4]
    boss = jnp.where(at < 0, -1, jnp.where(head[at] == row, jnp.where(top[at] == row, -1, top[at]), head[at]))
    root = jnp.where(at < 0, row, top[at])
    rank = segcount(boss, Q)
    rank = rank + segcount(jnp.where(at >= 0, root, -1), Q) * (root == row)
    return w.replace(ppl=p.replace(leader=boss.astype(jnp.int32), root=root.astype(jnp.int32), rank=rank),
                     sites=s.replace(pop=pop, head=jnp.where(s.alive & (head < Q), head, -1).astype(jnp.int32)))


@functools.lru_cache(maxsize=8)
def step_fn(cfg):
    g = jax.tree.map(jnp.asarray, make_grid(cfg.n_face))
    C, S, Q, D = cfg.n_cells, cfg.max_sites, cfg.max_people, cfg.max_designs

    def step(w):
        t = w.step + 1
        key = jax.random.fold_in(w.key, t)
        k = jax.random.split(key, 16)
        ev = events.clear(w.ev)
        season = jnp.sin(2 * jnp.pi * t / 52)
        weather = _noise(g.xyz, k[0], 12, 2., 6.) * 2.5
        h = w.land.height
        temp = 28 - 45 * jnp.abs(jnp.sin(g.lat)) ** 1.5 + 14 * season * jnp.sin(g.lat) - jnp.maximum(h, 0) * .0065 + weather
        rain = jnp.maximum(0, 15 + 6 * weather) * w.land.soil
        snow = jnp.clip(w.sky.snow + jnp.where(temp < 0, rain, -4 * temp), 0, 4000)
        flow = jnp.where(h > 0, 2 + 60 * w.land.soil ** 4 * (1 + .4 * season), 0.)
        q = jax.random.uniform(k[1]) < .004                       # a quake lifts a stretch of land
        c0 = jax.random.randint(k[2], (), 0, C)
        near = jnp.clip(1 - (1 - g.xyz @ g.xyz[c0]) * 60, 0, 1)
        h = h + jnp.where(q, 60 * near, 0.)
        ev = events.emit(ev, EV["quake"], c0, -1, -1, .6, q)

        # people
        p, s = w.ppl, w.sites
        row = jnp.arange(Q)
        u = jax.random.uniform(k[3], (4, Q))
        age = (t - p.born) / 52
        dies = p.alive & (u[0] < jnp.where(age > 55, .02, .0002) + jnp.maximum(-5 - temp[jnp.clip(s.cell[p.site], 0)], 0) * 1e-5)
        ev = events.emit(ev, EV["leader_dies"], s.cell[p.site], p.uid, s.uid[p.site], .5,
                         dies & (s.head[jnp.clip(p.site, 0)] == row))
        alive = p.alive & ~dies
        room = jnp.clip(1.2 - alive.sum() / (.8 * Q), 0, 1)
        births = alive & (age > 16) & (age < 45) & (u[1] < .0021 * room)
        nb = jnp.minimum(births.sum(), (~alive).sum())
        mum = jnp.argsort(~births, stable=True)
        free = jnp.argsort(alive, stable=True)
        is_new = row < nb
        to = jnp.where(is_new, free, Q)
        put = lambda a, v: a.at[to].set(v, mode="drop")
        mut = jax.random.normal(k[4], (Q, 9))
        p = p.replace(alive=put(alive, True), uid=put(p.uid, w.next_uid + row), born=put(p.born, t), mum=put(p.mum, p.uid[mum]),
                      site=put(p.site, p.site[mum]), health=put(p.health, .8), fame=put(p.fame, 0.),
                      temper=put(p.temper, jnp.clip(p.temper[mum] + .2 * mut[:, :8], -1, 1)),
                      folk=put(p.folk, (p.folk[mum] + .004 * mut[:, 8]) % 1.))
        # wandering, and new sites
        move = p.alive & (u[2] < .0008)
        found = (jax.random.uniform(k[5]) < .03) & (s.alive.sum() < S * .8)
        slot = jnp.argmin(s.alive)
        lead = jnp.argmax(jnp.where(p.alive, u[3], -1))
        goes = found & p.alive & (p.site == p.site[lead]) & (u[3] > .7)
        # a site keeps its cell for life; a reused row takes an unused one
        used = jnp.zeros(C + 1, bool).at[jnp.where(s.alive, s.cell, C)].set(True)[:C]
        spot = jnp.argmax(jnp.where((h > 0) & (h < 900) & ~used, jax.random.uniform(k[6], (C,)) + w.land.soil, -1)).astype(jnp.int32)
        s = s.replace(alive=s.alive.at[slot].set(jnp.where(found, True, s.alive[slot])),
                      cell=s.cell.at[slot].set(jnp.where(found, spot, s.cell[slot])),
                      uid=s.uid.at[slot].set(jnp.where(found, w.next_site_uid, s.uid[slot])),
                      founded=s.founded.at[slot].set(jnp.where(found, t, s.founded[slot])))
        other = jax.random.randint(k[7], (Q,), 0, S)
        dest = jnp.where(goes, slot, jnp.where(move & s.alive[other], other, p.site))
        p = p.replace(site=jnp.where(p.alive, dest, p.site).astype(jnp.int32))
        ev = events.emit(ev, EV["site_founded"], spot, w.next_site_uid, -1, .5, found)
        empty = s.alive & (segcount(jnp.where(p.alive, p.site, -1), S) == 0)
        ev = events.emit(ev, EV["site_abandoned"], s.cell, s.uid, -1, .5, empty)
        s = s.replace(alive=s.alive & ~empty)

        # things: random block piles, old library slots reused
        lib = w.lib
        inv = jax.random.uniform(k[8]) < .06
        d = t % D
        maker = jnp.argmax(jnp.where(p.alive, u[3], -1))
        n = _design(k[9], t, maker, p.uid[maker], p.site[maker])
        pick = lambda a, v: a.at[d].set(jnp.where(inv, v, a[d]))
        ds, pf = lib.design, lib.prof
        dad = jnp.where(lib.alive[(d - 7) % D], (d - 7) % D, -1)
        lib = lib.replace(alive=pick(lib.alive, True), maker=pick(lib.maker, maker), maker_uid=pick(lib.maker_uid, p.uid[maker]),
                          site=pick(lib.site, p.site[maker]), step=pick(lib.step, t), parent=pick(lib.parent, jnp.stack([dad, -1])),
                          design=ds.replace(part=pick(ds.part, n["part"]), orient=pick(ds.orient, n["orient"]), mat=pick(ds.mat, n["mat"])),
                          prof=pf.replace(effect=pick(pf.effect, n["effect"]), power=pick(pf.power, n["power"]), omega=pick(pf.omega, n["omega"]),
                                          mass=pick(pf.mass, n["mass"]), crew=pick(pf.crew, n["crew"]), life=pick(pf.life, 200.), ok=pick(pf.ok, True)))
        home = jnp.clip(p.site[maker], 0)
        ev = events.emit(ev, EV["invention"], s.cell[home], d, p.uid[maker], .5, inv)
        ms = jax.random.randint(k[10], (), 0, 6)
        ev = events.emit(ev, EV["machine_built"], s.cell[home], d, s.uid[home], .5, inv)
        s = s.replace(machine=s.machine.at[home, ms].set(jnp.where(inv, d, s.machine[home, ms]).astype(jnp.int32)),
                      count=s.count.at[home, ms].set(jnp.where(inv, 1. + t % 5, s.count[home, ms])))

        # links to the next rows, a straight walk over the ground
        S_i = jnp.arange(S)
        link = jnp.stack([(S_i + 1) % S, (S_i - 1) % S], 1)
        ok = s.alive[:, None] & s.alive[link]
        a, b = g.xyz[jnp.clip(s.cell, 0)], g.xyz[jnp.clip(s.cell, 0)][link]
        f = jnp.linspace(0, 1, K.LINK_PATH)[None, None, :, None]
        way = a[:, None, None] * (1 - f) + b[:, :, None] * f
        ok = ok & (jnp.einsum("sk,slk->sl", a, b) > .9)
        path = jnp.where(ok[..., None], _cell_of(way, cfg.n_face), -1)
        s = s.replace(link=jnp.full((S, K.LINKS), -1).at[:, :2].set(jnp.where(ok, link, -1)),
                      path=jnp.full((S, K.LINKS, K.LINK_PATH), -1).at[:, :2].set(path),
                      traded=jnp.zeros((S, K.LINKS)).at[:, :2].set(jnp.where(ok, .9 * s.traded[:, :2] + jax.random.uniform(k[11], (S, 2)), 0.)),
                      fed=jnp.where(s.alive, .8 + .2 * jax.random.uniform(k[12], (S,)), 0.), warm=jnp.where(s.alive, jnp.clip(temp[jnp.clip(s.cell, 0)] / 20 + .6, 0, 1), 0.),
                      output=jnp.where(s.alive[:, None], .5 * (s.count[..., None] * (s.machine >= 0)[..., None] * lib.prof.effect[jnp.clip(s.machine, 0), 0]).sum(1), 0.),
                      labour=jnp.where(s.alive[:, None], s.pop[:, None] * .1, 0.) * jnp.ones(K.N_JOBS))
        cell_pop = segcount(jnp.where(p.alive, s.cell[p.site], -1), C)
        road = jnp.clip(w.road * .999 + .003 * (segcount(jnp.where(path >= 0, path, -1).reshape(-1), C) > 0), 0, 1)
        life = w.life.replace(forest=jnp.clip(w.life.forest + jnp.where(cell_pop > 0, -.004, .0008) * (h > 0), 0, 1),
                              farm=jnp.where(cell_pop > 0, .6, w.life.farm * .99),
                              dirt=jnp.clip(w.life.dirt * .995 + 1e-4 * cell_pop, 0, 1))
        w = w.replace(step=t, land=w.land.replace(height=h), sky=w.sky.replace(temp=temp, rain=rain, snow=snow, ice=jnp.clip(-temp / 10, 0, 1), wind=3 + jnp.abs(weather)),
                      water=w.water.replace(flow=flow, speed=jnp.where(temp > 0, flow / 60, 0.), moist=jnp.clip(.98 * w.water.moist + .001 * rain, 0, 1)),
                      life=life, road=road, lib=lib, ppl=p, sites=s, ev=ev, next_uid=w.next_uid + nb, next_site_uid=w.next_site_uid + found)
        w2 = _census(w)
        rises = w2.sites.alive & (w2.sites.head >= 0) & (w2.sites.head != w.sites.head)
        return w2.replace(ev=events.emit(w2.ev, EV["leader_rises"], s.cell, p.uid[jnp.clip(w2.sites.head, 0)], s.uid, .5, rises))
    return step


def _cell_of(v, n):
    """core.grid.locate for traced arrays."""
    from ..core.grid import FACES
    F = jnp.asarray(FACES, jnp.float32)
    f = jnp.argmax(v @ F[:, 0].T, -1)
    c, a, b = (jnp.sum(v * F[f, i], -1) for i in range(3))
    idx = lambda x: jnp.clip(((jnp.arctan(x / c) * 4 / jnp.pi + 1) * n / 2).astype(jnp.int32), 0, n - 1)
    return (f * n * n + idx(b) * n + idx(a)).astype(jnp.int32)


def apply_fn(w, action):
    """Two actions: raise ground, and strike one person down."""
    if action["type"] == "raise":
        g = make_grid(int(np.sqrt(w.road.shape[0] / 6) + .5))
        near = jnp.clip(1 - jnp.arccos(jnp.clip(g.xyz @ g.xyz[action["cell"]], -1, 1)) * K.RADIUS_KM / action["radius_km"], 0, 1)
        w = w.replace(land=w.land.replace(height=w.land.height + action["amount"] * near))
    elif action["type"] == "strike":
        hit = w.ppl.uid == action["uid"]
        w = _census(w.replace(ppl=w.ppl.replace(alive=w.ppl.alive & ~hit)))
    else:
        raise ValueError(f"unknown action {action['type']}")
    return w.replace(ev=events.emit(w.ev, EV["god_act"], action.get("cell", 0), -1, -1, 1., True))
