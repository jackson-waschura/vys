"""Orders travel down the tree, then each group shares out jobs so the totals match and skills are used."""
import jax
import jax.numpy as jnp
from ..core import config as K
from ..core.det import segsum
from ..core.names import J, PL, T
from . import tree
from .follow import GROWN, age, pos
from .tree import unit

# order of the working list: food is split between farm and forage by what the land offers
WORK = jnp.array([J["farm"], J["forage"], J["wood"], J["build"], J["mine"], J["work"], J["invent"], J["haul"], J["fight"]],
                 jnp.int32)


def bend(w, leader, trust):
    """Share of their own will each middle leader puts into the orders they pass on: 0.03..0.85."""
    t = lambda n: w.ppl.temper[:, T[n]]
    boss = jnp.clip(leader, 0)
    d = (.22 - .16 * t("loyal") + .12 * t("bold") + .08 * t("curious") + .06 * t("wander") - .06 * t("patient")
         + .45 * (.5 - trust) - .12 * pos(w.ppl.temper[boss, T["harsh"]]) + .08 * (w.ppl.site != w.ppl.site[boss]))
    return jnp.clip(d, .03, .85)


def orders(w, leader, trust, plan, z):
    """[Q, N_PLAN] the split each person has actually been told to follow, and the hunch behind it."""
    got = tree.flow_down(leader, 1 - bend(w, leader, trust), jnp.concatenate([plan, z], 1))
    o = jnp.maximum(got[:, :K.N_PLAN], 1e-4)
    return o / o.sum(1, keepdims=True), got[:, K.N_PLAN:]


def farm_share(w):
    """[S] part of the food workers who should be in the fields rather than out gathering."""
    c = jnp.clip(w.sites.cell, 0)
    grow = jnp.clip((w.sky.temp[c] + 2) / 12, 0, 1)
    field = 1.5 * w.land.soil[c] * (.3 + .7 * w.water.moist[c]) * grow + w.life.crop[c] * (w.life.farm[c] > .01)
    wild = 1.3 * w.life.game[c] / (1 + w.sites.pop / 60)
    return jnp.clip((field + .01) / (field + wild + .02), .03, .97)


def assign(w, leader, trust, root, order, seed):
    p = w.ppl
    Q = p.alive.shape[0]
    years = age(p, w.step) / K.STEPS_PER_YEAR
    site = jnp.clip(p.site, 0)
    child = years < GROWN / K.STEPS_PER_YEAR
    works = p.alive & (years >= 7) & (p.health > .15) & (p.site >= 0)

    f = farm_share(w)[site]
    o = lambda n: order[:, PL[n]]
    base = jnp.stack([o("food") * f, o("food") * (1 - f), o("fuel"), o("build"), o("mine"), o("make"), o("invent"),
                      o("trade"), o("raid")], 1)
    old = jnp.clip((years - 50) / 20, 0, 1)
    heavy = jnp.array([.3, .2, .8, .8, 1.2, .4, -.8, .4, 1.8])
    taste = 2.2 * p.skill[:, WORK] + .5 * (p.job[:, None] == WORK) - heavy * old[:, None]
    taste = taste.at[:, 6].add(.4 * p.temper[:, T["curious"]]).at[:, 8].add(.4 * p.temper[:, T["bold"]])
    taste = taste - 6. * child[:, None] * (jnp.arange(9) > 2)
    lean = (base + 1e-5) * jnp.exp(taste)

    # A work group is everyone in one place under one top leader. Scale each job until the group's total fits its orders.
    S = w.sites.alive.shape[0]
    gkey = jnp.where(works, site, S)
    srt = tree.order_pairs(gkey, root, S, Q)
    a, b = gkey[srt], root[srt]
    newg = jnp.concatenate([jnp.ones(1, bool), (a[1:] != a[:-1]) | (b[1:] != b[:-1])])
    gid_s = (jnp.cumsum(newg) - 1).astype(jnp.int32)
    gid = jnp.zeros(Q, jnp.int32).at[srt].set(gid_s)
    first = jax.ops.segment_min(jnp.arange(Q, dtype=jnp.int32), gid_s, num_segments=Q)
    place = jnp.zeros(Q, jnp.int32).at[srt].set(jnp.arange(Q, dtype=jnp.int32) - first[gid_s])
    seg = jnp.where(works, gid, -1)
    quota = segsum(base, seg, Q) + 1e-3
    scale = jnp.ones((Q, 9))
    share = lambda: (lambda v: v / v.sum(1, keepdims=True))(lean * scale[gid])
    for _ in range(4):
        scale = jnp.clip(scale * quota / (segsum(share(), seg, Q) + 1e-3), 1e-4, 1e4)
    prob = share()
    # Evenly spread draws: a group of ten told "30% wood" sends three, not a lucky one or six.
    season = w.step // K.STEPS_PER_SEASON
    x = jnp.mod(unit(root, season, seed + 61) + place * .6180340, 1.)
    k = jnp.clip((jnp.cumsum(prob, 1) < x[:, None]).sum(1), 0, 8)
    job = WORK[k]

    # People who do not trust their leader stay home; a harsh leader can force them, at a price in trust.
    boss = jnp.clip(leader, 0)
    slack = jnp.clip(.9 * (.4 - trust), 0, .4) * (1 - .7 * jnp.clip(p.temper[boss, T["harsh"]], 0, 1)) * (leader >= 0)
    idle = unit(p.uid, w.step // 2, seed + 62) < jnp.where(child, 0., slack)
    return jnp.where(works & ~idle, job, J["rest"]).astype(jnp.int32)
