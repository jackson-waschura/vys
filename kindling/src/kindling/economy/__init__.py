"""Physical goods and machines at sites: made, used, broken, carried and fouled, one week at a time.

    init(w, cfg, g), step(w, cfg, g, key)
    activity(w, cfg, g) -> (running share [S,6], kW [S,6])
    blend(profile, speed, wind, temp) -> (effect[..., E], temp, fuel)     re-exported by `workshop`

`sites.labour` belongs to `people`, who work it out afresh every week from jobs. `step` leaves it as it was really spent,
so that nature loses the trees and game that were taken and people learn the crafts they practised.

Events added beyond the contract's table: a `quake` with a = site uid means that quake damaged that site
(mag = share of houses lost); nature's own quake events have a = -1.
"""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core.names import E, EFFECTS, J, P, PL, PROCESSES
from . import links, machines, make, needs
from .blend import blend, weights
from .market import trade

__all__ = ["init", "step", "blend", "weights", "activity"]


def activity(w, cfg, g):
    """For viewers and recorders: (share of the week each machine slot is running [S,6], power it turns in kW [S,6])."""
    n = needs.look(w, cfg, jax.tree.map(jnp.asarray, g))
    share = machines.run(w, n)[4]
    d = jnp.clip(w.sites.machine, 0)
    p = jnp.einsum("sp,skp->sk", weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp), w.lib.prof.power[d])
    return share, share * p * w.sites.count * (w.sites.machine >= 0) / 1000


def init(w, cfg, g):
    """Fills only what `people` left empty, then learns prices and neighbours."""
    g = jax.tree.map(jnp.asarray, g)
    si = w.sites
    pop = si.pop.astype(jnp.float32)
    bare = si.alive & (si.stock.sum(1) <= 0)
    kit = jnp.zeros(K.N_MATS).at[jnp.array([K.WOOD, K.FIBRE, K.GRAIN, K.MEAT])].set(jnp.array([.4, .01, .06, .03]))
    si = si.replace(stock=jnp.where(bare[:, None], pop[:, None] * kit, si.stock),
                    house=jnp.where(bare & (si.house <= 0), pop * .6, si.house),
                    warm=si.alive.astype(jnp.float32), fed=si.alive.astype(jnp.float32))
    w = w.replace(sites=si)
    n = needs.look(w, cfg, g)
    zero = jnp.zeros((cfg.max_sites, K.N_EFFECTS))
    # start with a settled idea of need and worth rather than a first year of drift
    want = needs.new_want(w.replace(sites=si.replace(want=zero)), n, zero) / .08
    w = w.replace(sites=si.replace(want=jnp.clip(want, 0, .98)))
    w = w.replace(sites=w.sites.replace(value=jnp.clip(needs.new_value(w, n, zero[:, 0] + needs.OPEN_FIRE) / .15, 0, 2000)))
    return w.replace(sites=links.rebuild(w, cfg, g))


def step(w, cfg, g, key):
    g = jax.tree.map(jnp.asarray, g)
    k = jax.random.split(jax.random.fold_in(key, 0xEC0), 4)
    ev0 = w.ev
    w = links.refresh(w, cfg, g)
    w = machines.disasters(w, g, ev0, k[0])
    w = w.replace(sites=w.sites.replace(labour=needs.sensible(w, g)))
    si = w.sites
    n = needs.look(w, cfg, g)
    out, hot, cap, machine_gj, share, crew = machines.run(w, n)
    earns = machines.earned(w, n, share)

    # hands: crafts get whoever is not minding a machine
    alive = si.alive.astype(jnp.float32)
    work = jnp.maximum(si.labour[:, J["work"]] - crew, 0) * alive
    builders = si.labour[:, J["build"]] * alive
    plan = w.ppl.plan[jnp.clip(si.head, 0)]
    bent = jnp.where(si.head >= 0, plan[:, PL["make"]] / jnp.maximum(plan[:, PL["make"]] + plan[:, PL["build"]], 1e-3), .4)
    homeless = jnp.clip(1.1 - si.house / jnp.maximum(n.pop, 1), 0, 1)
    bent = jnp.clip(bent * (1 - .5 * homeless), .1, .9)
    fitters = builders * bent + .4 * work

    w, grain, straw = make.fields(w, n, out, g)
    meat, fibre = make.wild(w, n, cfg, g)
    wood = make.timber(w, n, out, g)
    w, ore = make.mine(w, n, out, g, jax.random.fold_in(key, 0x0E))
    gain = jnp.zeros_like(si.stock).at[:, :K.N_LIVING].set(jnp.stack([wood, fibre + .04 * straw, grain, meat], 1))
    gain = gain.at[:, K.N_LIVING:K.N_RAW].set(ore)
    w = w.replace(sites=w.sites.replace(stock=si.stock + gain))

    idle = .12 * si.labour[:, J["rest"]] * alive + .3 * work
    stock, fed, milling, _ = make.kitchen(w, n, out, idle, gain)
    stock, warm, burnt = make.hearths(w, n, out, stock, machine_gj)
    stock, house = make.houses(w, n, out, stock, builders * (1 - bent))
    hands = jnp.maximum(.6 * work - .5 * milling, 0)
    w, stock, waste, ran = make.workshops(w, n, out, hot, cap, stock, hands, k[1])
    stock = make.rot(w, n, stock)
    # a spindle without fibre and a mill without grain stand still, however many there are: what is written down is the work
    # done, or a village would take pride in its idle wheels and make more of them
    done = n.load.at[:, E["crush"]].add(ran[:, PROCESSES.index("crush")] / .3 + 12 * make.MINE_T * si.labour[:, J["mine"]])
    done = done.at[:, E["spin"]].add(ran[:, PROCESSES.index("spin")]).at[:, E["press"]].add(ran[:, PROCESSES.index("press")])
    done = done.at[:, E["smelt"]].set(ran[:, PROCESSES.index("heat")] + machines.TRIAL * (hot > 0))
    counted = jnp.array([e not in ("cut", "haul") for e in EFFECTS])
    done = jnp.where(counted, jnp.minimum(out, done), out)
    on = si.alive
    w = w.replace(sites=w.sites.replace(
        stock=jnp.where(on[:, None], stock, si.stock), house=house, warm=jnp.where(on, warm, 0.),
        fed=jnp.where(on, fed, 0.), output=jnp.where(on[:, None], done, 0.)))
    tox = jnp.clip(w.mats.props[:, P["toxic"]], 0, 1)
    w = make.foul(w, n, g, burnt.sum(1) * on, waste, (burnt * tox).sum(1) * on + (ore * tox[K.N_LIVING:K.N_RAW]).sum(1) * .2)

    w, fitters = machines.wear(w, n, share, fitters, k[2])
    # prices and longing are judged on what machines gave this week, then acted on
    w = w.replace(sites=w.sites.replace(want=needs.new_want(w, n, out), value=needs.new_value(w, n, jnp.maximum(hot, n.blown))))
    w = machines.remember(w, earns)
    si, ev, fame = jax.lax.cond(w.step % machines.BUILD_EVERY == 1, lambda: machines.build(w, n, hot, fitters, k[3], earns),
                                lambda: (w.sites, w.ev, jnp.zeros_like(w.ppl.fame)))
    w = w.replace(sites=si, ev=ev, ppl=w.ppl.replace(fame=w.ppl.fame + fame))
    w = trade(w, cfg, g)
    return links.roads(w, cfg, g)
