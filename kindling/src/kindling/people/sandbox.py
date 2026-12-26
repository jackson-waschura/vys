"""A toy planet, weather and larder, only for testing and tuning `people` without its siblings.

Not used by the simulation. `python -m kindling.people.sandbox small 200 0` prints a century-scale census.
"""
import sys
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.events import clear
from ..core.grid import make_grid
from ..core.names import EV, EVENTS, J, P
from ..core.state import empty_world
from . import CAUSES, age_years, food_need, init, livability, step
from .tools import seg_best


def _noise(xyz, key, waves=40, rough=6.):
    k = jax.random.split(key, 3)
    d = jax.random.normal(k[0], (waves, 3))
    f = 1.5 * jnp.exp(jax.random.uniform(k[1], (waves,)) * jnp.log(rough))
    d = d / jnp.linalg.norm(d, axis=1, keepdims=True) * f[:, None] * 1.6
    x = (jnp.cos(xyz @ d.T + 6.28 * jax.random.uniform(k[2], (waves,))) / f).sum(1)
    return (x - x.mean()) / x.std()


def world(cfg, seed=0, tilt=23., warmth=0., water=.5, uv=.1):
    g = make_grid(cfg.n_face)
    w = empty_world(cfg, jax.random.key(seed))
    xyz = jnp.asarray(g.xyz)
    ks = jax.random.split(jax.random.key(seed + 1000), 8)
    h = _noise(xyz, ks[0])
    h = (h - jnp.quantile(h, water)) * 700
    green = jnp.clip(.5 + .35 * _noise(xyz, ks[1]), 0, 1) * (h > 0)
    river = jnp.where(jax.random.uniform(ks[2], h.shape) < .12, 60., 2.) * (h > 0) * green
    ore = jnp.clip(jnp.stack([_noise(xyz, k) for k in jax.random.split(ks[3], K.N_MINERAL)], 1) - 1.5, 0) * 100
    props = w.mats.props.at[K.GRAIN, P["food"]].set(.22).at[K.MEAT, P["food"]].set(.12)
    w = w.replace(land=w.land.replace(height=h, soil=green * .9, ore=ore),
                  water=w.water.replace(flow=river, speed=(river > 10) * 1., moist=.2 + .5 * green),
                  life=w.life.replace(forest=green * .8, game=green),
                  sky=w.sky.replace(uv=jnp.full(h.shape, uv), wind=jnp.full(h.shape, 3.)),
                  causes=w.causes.replace(tilt=jnp.float32(tilt), uv=jnp.float32(uv)),
                  mats=w.mats.replace(props=props, alive=w.mats.alive.at[:K.N_RAW].set(True)))
    w = weather(w, g, warmth)
    return jax.jit(init, static_argnums=1)(w, cfg, g), g


def weather(w, g, warmth=0., key=None):
    season = jnp.sin(2 * jnp.pi * w.step / 52) * w.causes.tilt / 23
    lat = jnp.asarray(g.lat)
    t = 27 - 38 * jnp.sin(lat)**2 + 14 * season * jnp.sin(lat) - 6.5 * w.land.height.clip(0) / 1000 + warmth
    if key is not None:
        # good and bad years over whole regions
        yr = jax.random.fold_in(key, w.step // 52)
        t = t + 2.5 * _noise(jnp.asarray(g.xyz), yr, 8, 2.)
    return w.replace(sky=w.sky.replace(temp=t))


def larder(w, cfg, g, key, rich=1.):
    """Food from what the land gives and how many hands gather it; game shrinks when overhunted."""
    st, c = w.sites, jnp.clip(w.sites.cell, 0)
    yr = jax.random.fold_in(key, w.step // 52)
    luck = jnp.clip(1 + .30 * _noise(jnp.asarray(g.xyz), yr, 8, 2.), .35, 1.6)[c]
    seasonal = .55 + .9 * jnp.exp(-((w.sky.temp[c] - 18) / 11)**2)
    craft = st.labour.sum(1) / jnp.maximum(st.pop, 1)
    most = rich * 260 * livability(w, g)[c] * luck * seasonal * craft.clip(.3, 1.2)
    got = most * (1 - jnp.exp(-1.9 * st.labour.sum(1) / jnp.maximum(most, 1)))
    need = jnp.maximum(food_need(w), .1)
    have = st.stock[:, K.GRAIN] * 220 * .985 + got
    ate = jnp.minimum(have, need)
    keep = jnp.minimum(have - ate, need * 30)
    n = jnp.maximum(st.pop, 1)
    cold = jnp.clip((12 - w.sky.temp[c]) / 35, 0, 1.6)
    warm = 1 - cold * jnp.clip(1 - 1.3 * w.life.forest[c] - .25, 0, 1)
    over = jnp.zeros(cfg.n_cells).at[c].max(jnp.where(st.alive, st.pop / 260., 0.))
    game = jnp.clip(w.life.game + .004 * w.life.game * (w.land.soil / .9 + .05 - w.life.game) - .003 * over * w.life.game,
                    .03, 1)
    # links to the six nearest sites, plague that flares in crowded places and burns out
    x = jnp.asarray(g.xyz)[c]
    gap = jnp.arccos(jnp.clip(x @ x.T, -1, 1)) * K.RADIUS_KM + 1e6 * ~st.alive[None] + 1e6 * jnp.eye(cfg.max_sites)
    d, near = jax.lax.top_k(-gap, K.LINKS)
    ok = st.alive[:, None] & (-d < 130)
    link = jnp.where(ok, near, -1).astype(jnp.int32)
    u = jax.random.uniform(jax.random.fold_in(key, w.step), (cfg.max_sites,))
    near_sick = jnp.where(ok, w.life.plague[near], 0.).max(1)
    pl = w.life.plague
    pl = jnp.where((pl < .02) & (u < .00004 * n**.7 + .02 * near_sick), .6, pl * .90) * st.alive
    st = st.replace(stock=st.stock.at[:, K.GRAIN].set(keep / 220), fed=jnp.where(st.alive, ate / need, 0.),
                    warm=jnp.where(st.alive, warm.clip(0, 1), 0.), house=st.house + (n * 1.05 - st.house) * .01,
                    link=link, cost=jnp.where(ok, -d / 40, 0.))
    job = jnp.where(age_years(w) < 10, 0, jnp.where(w.ppl.job > 0, w.ppl.job,
                    1 + (w.ppl.uid % (K.N_JOBS - 2)))).astype(jnp.int32)
    # crude following: the unled follow the best-known adult of their site
    q = w.ppl
    top = seg_best(q.fame + age_years(w) / 100, q.site, cfg.max_sites, q.alive & (age_years(w) > 18))
    boss = top[jnp.clip(q.site, 0)]
    me = jnp.arange(cfg.max_people)
    free = q.alive & (q.leader < 0) & (boss >= 0) & (boss != me) & (q.leader[jnp.clip(boss, 0)] < 0)
    leader = jnp.where(free, boss, q.leader)
    r = leader
    for _ in range(6):
        r = jnp.where((r >= 0) & (leader[jnp.clip(r, 0)] >= 0), leader[jnp.clip(r, 0)], r)
    rank = jax.ops.segment_sum((q.alive & (leader >= 0)).astype(jnp.int32), jnp.clip(leader, 0), cfg.max_people)
    trust = jnp.where(q.alive, q.trust + .01 * (w.sites.fed[jnp.clip(q.site, 0)] * .8 - q.trust), 0.)
    return w.replace(sites=st.replace(head=jnp.where(st.alive, top, -1)), life=w.life.replace(game=game, plague=pl),
                     ppl=q.replace(job=job, leader=leader.astype(jnp.int32), rank=rank, trust=trust,
                                   root=jnp.where(r >= 0, r, me).astype(jnp.int32)))


def tick(w, cfg, g, key, warmth=0., rich=1.):
    k = jax.random.fold_in(key, w.step)
    w = w.replace(ev=clear(w.ev))
    w = weather(w, g, warmth, key)
    w = step(w, cfg, g, k)
    w = larder(w, cfg, g, key, rich)
    return w.replace(step=w.step + 1)


@partial(jax.jit, static_argnums=(1, 3))
def run(w, cfg, g, n, key, warmth=0., rich=1.):
    def f(w, _):
        w = tick(w, cfg, g, key, warmth, rich)
        return w, (w.ev, w.ppl.alive.sum(), w.sites.alive.sum(), w.sites.pop.max())
    return jax.lax.scan(f, w, None, length=n)


if __name__ == "__main__":
    tier, years, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    opt = {k: float(v) for k, v in (x.split("=") for x in sys.argv[4:])}
    warmth, rich = opt.pop("warmth", 0.), opt.pop("rich", 1.)
    cfg = K.TIERS[tier]
    w, g = world(cfg, seed, warmth=warmth, **opt)
    print("bands", w.sites.pop[:6], "livability", livability(w, g)[w.sites.cell[:6]].round(2))
    key, counts, t0 = jax.random.key(seed + 5), np.zeros(len(EVENTS), int), time.time()
    dead = np.zeros(len(CAUSES), int)
    for y in range(0, years, 10):
        w, (ev, pop, sites, big) = run(w, cfg, g, 520, key, warmth, rich)
        k = np.asarray(ev.kind)[np.arange(16)[None] < np.asarray(ev.n)[:, None]]
        counts += np.bincount(k, minlength=len(EVENTS))
        p = w.ppl
        q = ~p.alive & (p.uid >= 0) & (p.skill[:, 0] > w.step - 520)
        dead += np.bincount(np.asarray(p.skill[:, 1]).astype(int)[np.asarray(q)], minlength=len(CAUSES))
        a = np.asarray(age_years(w))[np.asarray(p.alive)]
        if y % max(10, years // 20) == 0 and pop[-1] > 0:
            print(f"y{y+10:4d} pop {int(pop[-1]):6d} (min {int(pop.min())}) sites {int(sites[-1]):4d} big {int(big[-1]):4d} "
                  f"health {float(p.health[p.alive].mean()):.2f} fed {float(w.sites.fed[w.sites.alive].mean()):.2f} "
                  f"kids {np.mean(a < 15):.2f} old {np.mean(a > 60):.2f} skill {float(p.skill[p.alive].max(1).mean()):.2f} "
                  f"cells {len(set(np.asarray(w.sites.cell)[np.asarray(w.sites.alive)]))} {time.time()-t0:.0f}s", flush=True)
    print({EVENTS[i]: int(c) for i, c in enumerate(counts) if c})
    print({CAUSES[i]: int(c) for i, c in enumerate(dead) if c}, "(deaths whose rows survived the decade)")
