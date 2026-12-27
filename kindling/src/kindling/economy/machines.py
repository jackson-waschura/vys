"""Machines at sites: running them on the crew and fuel there is, wearing them out, mending them if someone
still understands them, losing them to bursts and quakes, and choosing which to build next."""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core.det import segsum
from ..core.names import E, EV, J, P
from ..nature.hazard import shaking
from . import roles
from .blend import weights
from .needs import HEARTH, HEAT_GJ, OPEN_FIRE, UNIT, gap, melting
from .recipes import heat_index
from .util import emit_top

BUILD_EVERY = 4
AT_ONCE = 1024           # sites that look through the library together
TRIAL = .05              # t of charge a week that goes into a furnace just to see
SCRAP = .5               # share of a dead machine's material that can be used again
UNDO = .25               # work of taking a machine apart, as a share of the work of making it


def prices(w, gains):
    """[S,E] ww that a unit of each effect spares here. A hearth would burn dear wood too; what is melted is worth what it `gains` [S]."""
    logs = jnp.minimum(w.sites.value[:, K.WOOD], 20)
    return jnp.broadcast_to(UNIT, (logs.shape[0], K.N_EFFECTS)).at[:, E["warm"]].max(HEAT_GJ / HEARTH / 16 * logs).at[:, E["smelt"]].set(gains)


def run(w, n):
    """(output [S,E], hottest charge at each site C, hot capacity t/week, fuel wanted GJ, run share [S,6], crew used)"""
    si, lib = w.sites, w.lib
    d = jnp.clip(si.machine, 0)
    on = (si.machine >= 0) & (si.count > 0) & si.alive[:, None] & lib.alive[d]
    wt = weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp)                 # [S,8]
    eff = jnp.einsum("sp,skpe->ske", wt, lib.prof.effect[d]) * on[..., None]
    temp = jnp.einsum("sp,skp->sk", wt, lib.prof.temp[d]) * on
    fuel = jnp.einsum("sp,skp->sk", wt, lib.prof.fuel[d]) * on * .016              # GJ/week a copy
    eff = melting(eff * (1 - .35 * si.wear)[..., None], temp)
    cnt = jnp.where(on, si.count, 0.)
    made = eff * cnt[..., None]

    # no point firing a furnace that has nothing worth melting, beyond a small trial charge. The hottest sets what can be made
    top = jnp.where(made[..., E["smelt"]] > 0, temp, 0.).max(1)
    made = made.at[..., E["smelt"]].multiply(temp >= .9 * top[:, None])
    rung = jnp.clip(heat_index(top) - heat_index(OPEN_FIRE), 0, n.melts.shape[1] - 1)
    worth_it, gains = (jnp.take_along_axis(x, rung[:, None], 1)[:, 0] for x in (n.melts, n.metal))
    load = n.load.at[:, E["smelt"]].set(jnp.maximum(worth_it, jnp.minimum(TRIAL, .06 * n.pop)))
    unit = prices(w, gains)
    worth = (jnp.minimum(made, load[:, None, :]) * unit[:, None]).sum(-1)
    crew = lib.prof.crew[d] * cnt
    # the crew goes first to the machines that give most per hand
    o = jnp.argsort(-worth / (crew + .1), axis=1, stable=True)

    # what an hour of it costs: its crew could do other work, its fuel had to be felled
    toil = .6 * crew + (fuel * cnt / 16) * jnp.minimum(si.value[:, K.WOOD], 20)[:, None]
    trial = jnp.minimum(TRIAL, .06 * n.pop) / jnp.maximum(made[..., E["smelt"]].sum(1), 1e-6)

    def turn(c, k):
        """The best machine runs first, for as long as another hour of it saves more than it takes; the next has only what that
        left undone. A spindle that turns with the millstone anyway leaves the spinning wheels little to do."""
        left, hands = c
        i = o[:, k][:, None]
        m = jnp.take_along_axis(made, i[..., None], 1)[:, 0]
        men, cost = (jnp.take_along_axis(x, i, 1)[:, 0] for x in (crew, toil))
        most = jnp.where(men > 0, jnp.minimum(1, hands / jnp.maximum(men, 1e-6)), 1.)[:, None]
        till = jnp.minimum(jnp.where(m > 0, left / jnp.maximum(m, 1e-6), 0.), most)                      # [S,E] where each of its jobs is done
        net = (jnp.minimum(till[..., None] * m[:, None], left[:, None]) * unit[:, None]).sum(-1) - till * cost[:, None]
        j = jnp.argmax(net, 1)[:, None]
        x = jnp.where(jnp.take_along_axis(net, j, 1) > 0, jnp.take_along_axis(till, j, 1), 0.)
        x = jnp.maximum(x, jnp.where(m[:, E["smelt"], None] > 0, jnp.minimum(trial[:, None], most), 0.))      # just to see
        return (jnp.maximum(left - x * m, 0), jnp.maximum(hands - x[:, 0] * men, 0)), x[:, 0]
    _, ran = jax.lax.scan(turn, (load, si.labour[:, J["work"]]), jnp.arange(d.shape[1]))
    share = jnp.take_along_axis(ran.T, jnp.argsort(o, axis=1, stable=True), 1)
    # half the winter's firewood is off limits to machines
    have = (si.stock * roles.fuel_gj(w.mats.props)).sum(1)
    home = .5 * (n.heat_kw * .6048 / .35 + .08 * n.pop)
    burn = (fuel * cnt * share).sum(1)
    lit = jnp.clip((have - home) / jnp.maximum(burn, 1e-6), 0, 1)[:, None]
    share = share * jnp.where(fuel > 0, lit, 1.)
    out = (made * share[..., None]).sum(1)
    smelting = made[..., E["smelt"]] * share
    hot = jnp.where(smelting > 1e-3, temp, 0.).max(1)
    cap = jnp.where(temp >= .9 * hot[:, None], smelting, 0.).sum(1)
    return out, hot, cap, (fuel * cnt * share).sum(1), share, (crew * share).sum(1)


def known_here(w, d):
    """[S,6] does anyone living at the site understand these designs?"""
    si, pp = w.sites, w.ppl
    s = jnp.where(pp.alive, pp.site, -1)
    S = si.pop.shape[0]
    mine = d[jnp.clip(s, 0)]                                                        # [Q,6]
    word = jnp.take_along_axis(pp.know, jnp.clip(mine, 0) // 32, 1)                 # as know.has, without a copy of `know` per yard
    k = (mine >= 0) & ((word >> (jnp.clip(mine, 0) % 32).astype(jnp.uint32)) & 1 == 1) & (s >= 0)[:, None]
    seg = jnp.where(s >= 0, s, S)
    return jax.ops.segment_max(k.astype(jnp.int32), seg, num_segments=S + 1)[:S] > 0


def all_known(w, D):
    """[S,D] bool. One bit of every word at a time, so it stays small with a million people."""
    pp, S = w.ppl, w.sites.pop.shape[0]
    seg = jnp.where(pp.alive & (pp.site >= 0), pp.site, S)
    words = pp.know[:, :-(-D // 32)]
    def one(b):
        return jax.ops.segment_max(((words >> b) & 1).astype(jnp.int8), seg, num_segments=S + 1)[:S] > 0
    x = jax.lax.map(one, jnp.arange(32, dtype=jnp.uint32))           # [32,S,W]
    return jnp.moveaxis(x, 0, 2).reshape(S, -1)[:, :D]


def _toughness(w, d):
    m = w.lib.prof.mass[d]
    return (m * w.mats.props[:, P["toughness"]]).sum(-1) / jnp.maximum(m.sum(-1), 1e-3)


def wear(w, n, share, hands, key):
    """Wear, repair, retirement and bursts. `hands`: worker-weeks free for mending. Returns (world, hands left)."""
    si, lib = w.sites, w.lib
    k1, k2, k3 = jax.random.split(key, 3)
    d = jnp.clip(si.machine, 0)
    # A design struck from the library is gone from the yards too: its number may soon mean another machine.
    # Abandoned places keep theirs, rusting, for whoever comes next.
    on = (si.machine >= 0) & (si.count > 0) & lib.alive[d]
    cnt = jnp.where(on, si.count, 0.)
    mass_t = lib.prof.mass[d] / 1000                                                # [S,6,M]
    tough = _toughness(w, d)
    frost = 1 + 4 * (1 - tough) * jnp.clip(-n.temp / 30, 0, 1.5)[:, None]
    grit = 1 + w.sky.ash[n.cell][:, None]
    age = (.2 + .8 * share) * frost * grit / jnp.maximum(lib.prof.life[d], 1)
    we = jnp.where(on, si.wear + age, 0.)

    # mending needs someone who knows how it works, spare hands and spare parts, and is done to what is in use
    knows = known_here(w, si.machine)
    weight = mass_t.sum(-1) * cnt
    fix = jnp.where(on & knows & (share > .02), jnp.clip(we - .15, 0, .06), 0.)
    work = fix * (3 * weight + .2 * cnt)
    fix = fix * jnp.clip(hands / jnp.maximum(work.sum(1), 1e-6), 0, 1)[:, None]
    parts = (fix * cnt)[..., None] * .4 * mass_t
    enough = jnp.where(parts.sum(1) > 0, jnp.clip(.5 * si.stock / jnp.maximum(parts.sum(1), 1e-9), 0, 1), 1.).min(1)
    fix, parts = fix * enough[:, None], parts * enough[:, None, None]
    we = we - fix
    hands = jnp.maximum(hands - (fix * (3 * weight + .2 * cnt)).sum(1), 0)

    # a worn-out batch loses its worst third at a time
    dead = we >= 1
    lost = jnp.where(dead, jnp.ceil(cnt / 3), 0.)
    we = jnp.where(dead, .7, we)
    # tired machines burst more
    p = jnp.clip(lib.prof.burst[d], 0, 1) * share * (.5 + we * we * 3)
    pop1 = jax.random.uniform(k1, p.shape) < 1 - (1 - jnp.clip(p, 0, .9)) ** jnp.minimum(cnt, 200)
    pop1 = pop1 & on
    gone = jnp.minimum(cnt, lost + pop1)
    left = cnt - gone
    stock = si.stock - parts.sum(1) + SCRAP * (gone[..., None] * mass_t).sum(1)

    empty = on & (left <= 0)
    ev = emit_top(w.ev, EV["machine_burst"], si.cell[:, None], si.machine, si.uid[:, None],
                  jnp.clip(.3 + mass_t.sum(-1) * .1 + 4 * jnp.clip(lib.prof.crew[d], 0, 8) / (n.pop[:, None] + 8), 0, 1), pop1, 2)
    ev = emit_top(ev, EV["machine_worn_out"], si.cell[:, None], si.machine, si.uid[:, None],
                  jnp.where(knows, .25, .6), empty & dead & ~pop1 & si.alive[:, None], 2)

    # whoever stood closest is hurt; people health is owned by `people`, this is the one place we touch it
    pp = w.ppl
    s = jnp.where(pp.alive, pp.site, -1)
    hurt = (pop1 * jnp.clip(lib.prof.crew[d] * .5 + 1, 1, 4)).sum(1)
    crew_now = segsum((pp.job == J["work"]).astype(jnp.float32), s, si.pop.shape[0], 1.)
    risk = jnp.where(pp.job == J["work"], 1., .02) * (hurt / jnp.maximum(crew_now + .02 * n.pop, 1))[jnp.clip(s, 0)]
    hit = (s >= 0) & (jax.random.uniform(k2, risk.shape) < risk)
    harm = hit * (.2 + .7 * jax.random.uniform(k3, risk.shape))
    pp = pp.replace(health=jnp.clip(pp.health - harm, 0, 1))

    si = si.replace(wear=jnp.where(empty, 0., jnp.clip(we, 0, 1)), count=left, machine=jnp.where(left > 0, si.machine, -1),
                    stock=jnp.maximum(stock, 0))
    return w.replace(sites=si, ppl=pp, ev=ev), hands


def survey(w, n, hot, G, wt, can):
    """What each site makes of the whole library, one site at a time: (its 6 best designs [S,6], their worth [S,6],
    best design whose materials it may lack [S], that worth [S]).
    Worth is ww per week a copy would save, after its crew, its fuel and the work of making it."""
    si, lib, pr = w.sites, w.lib, w.lib.prof
    t = pr.mass.sum(-1) / 1000
    make = (4 * t + .5) / jnp.clip(pr.life, 10, 500)
    uses = (pr.mass > .5).astype(jnp.float32)                                        # kg

    def one(x):
        wt, G, hot, labour, stock, machine, count, can, log = x
        temp, fuel = pr.temp @ wt, pr.fuel @ wt
        eff = melting(jnp.tensordot(wt, pr.effect, (0, 1)), temp) * UNIT             # [D,E]
        # a hotter furnace than the site has opens new metals, not just more of the same
        heat = (temp > OPEN_FIRE) * jnp.clip((temp - 300) / 900, 0, 1.3) * (1 + jnp.clip((temp - jnp.maximum(hot, OPEN_FIRE)) / 300, 0, 2))
        boost = jnp.where(jnp.arange(K.N_EFFECTS) == E["smelt"], heat[:, None], 1.)
        add = jnp.minimum(eff, G)
        save = (add * boost).sum(-1)
        # a machine nobody is free to mind is worth little more than its timber
        minding = (jnp.where(machine >= 0, count, 0.) * pr.crew[jnp.clip(machine, 0)]).sum()
        free = jnp.clip(labour / (minding + pr.crew + .01), 0, 1)
        save = save * jnp.where(pr.crew > 0, .1 + .9 * free, 1.)
        # idle machines need no crew; one that gives four things of which one is wanted runs, and is minded, for that one
        use = ((add ** 2 / jnp.maximum(eff, 1e-6)).sum(-1) / jnp.maximum(add.sum(-1), 1e-6))
        sc = save - use * (.6 * pr.crew + fuel / 1000 * log) - make - pr.burst * 8
        sc = jnp.where(can, sc, -1e9)
        none = uses @ (stock < .003).astype(jnp.float32) > 0
        best, pick = jax.lax.top_k(jnp.where(none, -1e9, sc), 6)
        dream = jnp.argmax(sc)
        return pick, best, dream, sc[dream]

    x = (wt, G, hot, si.labour[:, J["work"]], si.stock, si.machine, si.count, can, jnp.minimum(si.value[:, K.WOOD], 20))
    if si.pop.shape[0] <= AT_ONCE:
        return jax.vmap(one)(x)
    return jax.lax.map(one, x, batch_size=AT_ONCE)                                   # sites x designs x effects is too much at once


def earned(w, n, share):
    """[S,6] ww each kind of machine here spares people this week, less its crew and its fuel."""
    si, pr = w.sites, w.lib.prof
    d, wt = jnp.clip(si.machine, 0), weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp)
    ran = jnp.where((si.machine >= 0) & si.alive[:, None], si.count * share, 0.)
    gave = melting(jnp.einsum("sp,skpe->ske", wt, pr.effect[d]), jnp.einsum("sp,skp->sk", wt, pr.temp[d])) * ran[..., None]
    use = jnp.minimum(1, n.load / jnp.maximum(gave.sum(1), 1e-6)).at[:, E["smelt"]].set(1.)        # no more was fired than pays
    heat = jnp.where(gave[..., E["smelt"]] > 0, jnp.einsum("sp,skp->sk", wt, pr.temp[d]), 0.).max(1)
    rung = jnp.clip(heat_index(heat) - heat_index(OPEN_FIRE), 0, n.metal.shape[1] - 1)[:, None]
    unit = prices(w, jnp.take_along_axis(n.metal, rung, 1)[:, 0])
    cost = .6 * pr.crew[d] + jnp.einsum("sp,skp->sk", wt, pr.fuel[d]) / 1000 * jnp.minimum(si.value[:, K.WOOD], 20)[:, None]
    return jnp.maximum((gave * (use * unit)[:, None]).sum(-1) - ran * cost, 0)


def remember(w, now):
    """Towns know what each kind in their yards has done for them, [S,6] ww a week, averaged over the past year or for as long as it
    stands. Kept with what `invent` remembers of a place."""
    si, mem = w.sites, w.learn.invent
    if "earns" not in mem:                                    # a world saved before this was kept, or one without inventors
        return w
    same = (mem["stands"] == si.machine) & (mem["uid"] == si.uid)[:, None] & (si.machine >= 0)
    weeks = jnp.where(same, mem["stood"], 0)
    old = jnp.where(same, mem["earns"], 0.)
    r = jnp.maximum(1 / 40, 1 / (weeks + 1.))
    return w.replace(learn=w.learn.replace(invent={**mem, "stands": si.machine, "stood": jnp.minimum(weeks + 1, 9999), "earns": old + (now - old) * r}))


def usual(w, n, now):
    """([S,8] air, [S] hands for machines, [S,6] what each kind has earned) over the past year. A mill is not judged by a dry week,
    nor a pump by a wet one. `now` [S,6]: what the kinds earned this week."""
    si, mem = w.sites, w.learn.invent
    air, hands = weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp), si.labour[:, J["work"]]
    if "earns" not in mem:
        return air, hands, now
    old = mem["uid"] == si.uid
    return (jnp.where(old[:, None], mem["air"], air), jnp.where(old, mem["hands"], hands),
            jnp.where(old[:, None] & (mem["stands"] == si.machine), mem["earns"], now))


def build(w, n, hot, hands, key, earns=None):
    """Every few weeks each site makes more of the most useful design its people understand and can supply.
    `hands` [S]: weekly labour for it. `earns` [S,6]: what each kind here earned this week. What it wants but cannot supply raises the worth of the missing stuff.
    Returns (sites, events, fame earned by inventors [Q])."""
    si, lib = w.sites, w.lib
    S, D, row = si.pop.shape[0], lib.alive.shape[0], jnp.arange(si.pop.shape[0])
    wt = weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp)
    mass_t = lib.prof.mass / 1000
    t = mass_t.sum(-1)
    now = earned(w, n, jnp.ones((S, 6))) if earns is None else earns
    air, crowd, year = usual(w, n, now)
    m, cnt = jnp.clip(si.machine, 0), jnp.where(si.machine >= 0, si.count, 0.)
    at = lambda wt, d: melting(jnp.einsum("sp,skpe->ske", wt, lib.prof.effect[d]), jnp.einsum("sp,skp->sk", wt, lib.prof.temp[d]))
    # what is still missing once the machines standing idle for want of hands are counted, but not those that are not worth
    # their crew and fuel
    each = at(wt, m)
    toil = .6 * lib.prof.crew[m] + jnp.einsum("sp,skp->sk", wt, lib.prof.fuel[m]) / 1000 * jnp.minimum(si.value[:, K.WOOD], 20)[:, None]
    own = ((cnt * ((each * UNIT).sum(-1) > toil))[..., None] * each).sum(1)
    G = jnp.maximum(gap(si.want, n.pop) - jnp.maximum(own - si.output, 0) * UNIT, 0)
    # longing lingers, but nobody builds another mill in a week when those they have keep up
    G = G * jnp.clip((n.load - si.output) / (.1 * n.load + 1e-6), 0, 1)
    can = all_known(w, D) & lib.alive & lib.prof.ok & (t > 1e-4) & si.alive[:, None]
    pick, psc, dream, ds = survey(w, n, hot, G, wt, can)
    # enough of everything for the best few?
    copies = jnp.where(mass_t[pick] > 0, .8 * si.stock[:, None, :] / jnp.maximum(mass_t[pick], 1e-9), 1e6).min(-1)
    copies = jnp.minimum(copies, 1e6)
    ok = (psc > 0) & (copies >= 1)
    best = jnp.argmax(jnp.where(ok, psc, -1e9), 1)
    d, top, most = pick[row, best], psc[row, best], jnp.floor(copies[row, best])
    held = si.machine == d[:, None]
    held_any = held.any(1)
    gives = at(wt, d[:, None])[:, 0] * UNIT
    main = jnp.argmax(jnp.minimum(gives, G), 1)                                      # the job it is built for
    enough = jnp.ceil(G[row, main] / jnp.maximum(gives[row, main], 1e-6) * .5 - .1)
    enough = jnp.maximum(enough, jnp.where(held_any, 0., 1.))                        # one that is too big still beats none
    # and no more than there are people to work it, after those that do the same job as well or better for each hand
    have, crew = at(air, m) * UNIT, lib.prof.crew[m]
    good = have[row, :, main] / (crew + .1) >= (at(air, d[:, None])[row, 0, main] * UNIT[main] / (lib.prof.crew[d] + .1))[:, None] * .999
    busy = (cnt * crew * (good & (jnp.argmax(have, -1) == main[:, None]) | held)).sum(1)
    free_hands = jnp.maximum(si.labour[:, J["work"]], crowd) - busy
    minded = jnp.where(lib.prof.crew[d] > 0, jnp.floor(free_hands / jnp.maximum(lib.prof.crew[d], 1e-3)), 1e6)
    enough = jnp.minimum(enough, jnp.maximum(minded, jnp.where(held_any, 0., 1.)))

    # place: beside its own kind, else a free yard, else the yard of what serves least. A kind is judged by what it did over the
    # past year, or this week if that is more: pumps are not worthless because it rains, nor a new mill because it is new
    free = si.machine < 0
    worth = jnp.maximum(year, now)
    # taking it apart is work, and half of the stuff is lost. That has to be earned back in the newcomer's life
    undo = UNDO * cnt * (4 * t[m] + .5)
    wasted = (1 - SCRAP) * (1 - si.wear) * cnt * jnp.einsum("skm,sm->sk", mass_t[m], si.value)
    worth = worth + (undo + wasted) / jnp.clip(lib.prof.life[d], 10, 500)[:, None]
    budget = hands * BUILD_EVERY
    worth = jnp.where(free, -1e12, jnp.where(undo < budget[:, None], worth, 1e12))
    slot = jnp.where(held_any, jnp.argmax(held, 1), jnp.argmin(worth, 1))
    old_w = worth[row, slot]
    budget = budget - jnp.where(held_any | free[row, slot], 0., undo[row, slot])

    x = jnp.minimum(jnp.maximum(budget, 0) / (4 * t[d] + .5), jnp.minimum(most, jnp.minimum(enough, 50)))
    num = jnp.where(ok[row, best], jnp.floor(x + jax.random.uniform(key, (S,)) * (x < 1)), 0.)
    num = jnp.minimum(num, most)
    allow = held_any | (old_w < -1e11) | (top * num > 1.5 * old_w + .2)
    num = jnp.where(allow, num, 0.)
    did = num > 0
    put = (jnp.arange(6) == slot[:, None]) & did[:, None]
    scrap = put & ~free & ~held
    back = SCRAP * ((si.count * scrap)[..., None] * mass_t[jnp.clip(si.machine, 0)]).sum(1)
    cnt0 = jnp.where(put & held, si.count, 0.)
    count = jnp.where(put, cnt0 + num[:, None], si.count)
    we = jnp.where(put, si.wear * cnt0 / jnp.maximum(count, 1), si.wear)
    stock = jnp.maximum(si.stock - num[:, None] * mass_t[d], 0) + back

    world_n = segsum(jnp.where(si.machine >= 0, si.count, 0.).reshape(-1), si.machine.reshape(-1), D, 1.)[d]
    ev = emit_top(w.ev, EV["machine_built"], si.cell, d, si.uid, jnp.clip(1 / (1 + .5 * world_n), .05, 1), did & ~held_any, 3)
    fame = segsum(jnp.where(did, .01 * jnp.minimum(num, 5), 0.),
                  jnp.where(did & (lib.maker[d] >= 0) & (w.ppl.uid[jnp.clip(lib.maker[d], 0)] == lib.maker_uid[d]), lib.maker[d], -1),
                  w.ppl.fame.shape[0], 1e-3)

    # longing: the best design that would help but lacks materials
    lack = (mass_t[dream] > 0) & (si.stock < 1.3 * mass_t[dream])
    pull = jnp.clip(ds * 30, 0, 200)[:, None] / jnp.maximum(t[dream], .05)[:, None]
    value = jnp.where((ds > 0)[:, None] & lack, jnp.maximum(si.value, jnp.minimum(pull, 1500)), si.value)
    si = si.replace(machine=jnp.where(put, d[:, None], si.machine), count=count, wear=we, stock=stock, value=value)
    return si, ev, fame


def disasters(w, g, ev0, key):
    """Quakes, floods and eruptions of this week (written by nature) break houses and machines. Brittle
    machines and brittle walls suffer most."""
    si, S = w.sites, w.sites.pop.shape[0]
    cell = jnp.clip(si.cell, 0)
    f, v = (ev0.kind == EV[k] for k in ("flood", "eruption"))
    live = (jnp.arange(ev0.kind.shape[0]) < ev0.n) & (ev0.a < 0) & (ev0.cell >= 0)
    km = jnp.arccos(jnp.clip(g.xyz[cell] @ g.xyz[jnp.clip(ev0.cell, 0)].T, -1, 1)) * K.RADIUS_KM
    shook = shaking(w.replace(ev=ev0), cell)
    reach = jnp.where(v, 30., 8.)
    wash = jnp.where(live & (f | v), jnp.clip(ev0.mag, 0, 1) * jnp.exp(-(km / reach) ** 2), 0.).max(1)
    hit = jnp.where(si.alive, jnp.maximum(jnp.clip(shook - .15, 0, 1), wash * .7), 0.)
    b = roles.building(w.mats.props)
    stuff = si.stock * b
    tough = (stuff * w.mats.props[:, P["toughness"]]).sum(1) / jnp.maximum(stuff.sum(1), 1e-3)
    house_loss = hit * (.85 - .6 * jnp.clip(tough, 0, 1))
    d = jnp.clip(si.machine, 0)
    x = si.count * jnp.clip(hit[:, None] * (1 - .8 * _toughness(w, d)), 0, .9)
    lost = jnp.minimum(jnp.floor(x + jax.random.uniform(key, x.shape)), si.count) * (si.machine >= 0) * (hit[:, None] > .02)
    left = si.count - lost
    stock = si.stock + SCRAP * (lost[..., None] * w.lib.prof.mass[d] / 1000).sum(1)
    share = lost.sum(1) / jnp.maximum(si.count.sum(1), 1)
    ev = emit_top(w.ev, EV["quake"], cell, si.uid, -1, jnp.clip(house_loss + .3 * share, 0, 1),
                  si.alive & (shook > .25), 2)
    return w.replace(ev=ev, sites=si.replace(house=si.house * (1 - house_loss), stock=stock, count=left,
                     machine=jnp.where(left > 0, si.machine, -1), wear=jnp.where(left > 0, si.wear, 0.)))
