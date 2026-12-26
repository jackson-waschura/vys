"""Machines at sites: running them on the crew and fuel there is, wearing them out, mending them if someone
still understands them, losing them to bursts and quakes, and choosing which to build next."""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core import know
from ..core.det import segsum
from ..core.names import E, EV, J, P
from . import roles
from .blend import weights
from .needs import UNIT, gap
from .util import emit_top

BUILD_EVERY = 4
SCRAP = .5               # share of a dead machine's material that can be used again


def run(w, n):
    """(output [S,E], hottest charge at each site C, hot capacity t/week, fuel wanted GJ, run share [S,6], crew used)"""
    si, lib = w.sites, w.lib
    d = jnp.clip(si.machine, 0)
    on = (si.machine >= 0) & (si.count > 0) & si.alive[:, None]
    wt = weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp)                 # [S,8]
    eff = jnp.einsum("sp,skpe->ske", wt, lib.prof.effect[d]) * on[..., None]
    temp = jnp.einsum("sp,skp->sk", wt, lib.prof.temp[d]) * on
    fuel = jnp.einsum("sp,skp->sk", wt, lib.prof.fuel[d]) * on * .016              # GJ/week a copy
    eff = eff * (1 - .35 * si.wear)[..., None]
    cnt = jnp.where(on, si.count, 0.)
    made = eff * cnt[..., None]

    # no point turning a mill with nothing to grind: throttle to the busiest effect
    # and no point firing a furnace that has nothing worth melting, beyond a small trial charge
    load = n.load.at[:, E["smelt"]].set(jnp.where(n.pays, n.load[:, E["smelt"]], jnp.minimum(n.load[:, E["smelt"]], .05)))
    util = jnp.where(made > 0, jnp.minimum(1, load[:, None, :] / jnp.maximum(made.sum(1, keepdims=True), 1e-6)), 0.).max(-1)
    worth = (jnp.minimum(made, load[:, None, :]) * UNIT).sum(-1)
    crew = lib.prof.crew[d] * cnt
    # the crew goes to the machines that give most per hand
    o = jnp.argsort(-worth / (crew + .1), axis=1, stable=True)
    need = jnp.take_along_axis(crew * util, o, 1)
    hands = si.labour[:, J["work"], None]
    got = jnp.clip((hands - (jnp.cumsum(need, 1) - need)) / jnp.maximum(need, 1e-6), 0, 1)
    got = jnp.where(need > 0, got, 1.)
    inv = jnp.argsort(o, axis=1, stable=True)
    share = jnp.take_along_axis(got, inv, 1) * util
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
    k = know.has(pp.know[:, None, :], d[jnp.clip(s, 0)]) & (s >= 0)[:, None]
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
    on = (si.machine >= 0) & (si.count > 0) & si.alive[:, None]
    cnt = jnp.where(on, si.count, 0.)
    mass_t = lib.prof.mass[d] / 1000                                                # [S,6,M]
    tough = _toughness(w, d)
    frost = 1 + 4 * (1 - tough) * jnp.clip(-n.temp / 30, 0, 1.5)[:, None]
    grit = 1 + w.sky.ash[n.cell][:, None]
    age = (.2 + .8 * share) * frost * grit / jnp.maximum(lib.prof.life[d], 1)
    we = jnp.where(on, si.wear + age, 0.)

    # mending needs someone who knows how it works, spare hands and spare parts
    knows = known_here(w, si.machine)
    weight = mass_t.sum(-1) * cnt
    fix = jnp.where(on & knows, jnp.clip(we - .15, 0, .06), 0.)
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
                  jnp.where(knows, .25, .6), empty & dead & ~pop1, 2)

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


def score(w, n, G, d_eff, d_temp, d_fuel, hot):
    """[S,D] ww per week a copy would save here, after its crew and fuel and the work of making it."""
    lib = w.lib
    # a hotter furnace than the site has opens new metals, not just more of the same
    heat = jnp.clip((d_temp - 300) / 900, 0, 1.3) * (1 + jnp.clip((d_temp - jnp.maximum(hot, 700)[:, None]) / 300, 0, 2))
    boost = jnp.where(jnp.arange(K.N_EFFECTS) == E["smelt"], heat[..., None], 1.)
    save = (jnp.minimum(d_eff * UNIT, G[:, None, :]) * boost).sum(-1)
    t = lib.prof.mass.sum(-1) / 1000
    make = (4 * t + .5) / jnp.clip(lib.prof.life, 10, 500)
    # a machine nobody is free to mind is worth little more than its timber
    si, crew = w.sites, lib.prof.crew
    minding = (jnp.where(si.machine >= 0, si.count, 0.) * crew[jnp.clip(si.machine, 0)]).sum(1, keepdims=True)
    free = jnp.clip(si.labour[:, J["work"], None] / (minding + crew + .01), 0, 1)
    save = save * jnp.where(crew > 0, .1 + .9 * free, 1.)
    use = jnp.clip(save / jnp.maximum((d_eff * UNIT).sum(-1), 1e-6), 0, 1)       # idle machines need no crew
    return save - use * (.6 * crew + d_fuel / 1000 * 1.6) - make - lib.prof.burst * 8, 4 * t + .5


def build(w, n, hot, hands, key):
    """Every few weeks each site makes more of the most useful design its people understand and can supply.
    `hands` [S]: weekly labour for it. What it wants but cannot supply raises the worth of the missing stuff."""
    si, lib = w.sites, w.lib
    S, D, M = si.pop.shape[0], lib.alive.shape[0], K.N_MATS
    wt = weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp)
    d_eff = jnp.einsum("sp,dpe->sde", wt, lib.prof.effect)
    # what is still missing once the machines standing idle for want of hands are counted
    own = jnp.where(si.machine >= 0, si.count, 0.)[..., None] * jnp.take_along_axis(d_eff, jnp.clip(si.machine, 0)[..., None], 1)
    G = jnp.maximum(gap(si.want, n.pop) - jnp.maximum(own.sum(1) - si.output, 0) * UNIT, 0)
    sc, labour = score(w, n, G, d_eff, wt @ lib.prof.temp.T, wt @ lib.prof.fuel.T, hot)
    mass_t = lib.prof.mass / 1000
    t = mass_t.sum(-1)
    can = all_known(w, D) & lib.alive & lib.prof.ok & (t > 1e-4) & si.alive[:, None]
    sc = jnp.where(can, sc, -1e9)
    # first cut: is each material there at all? then check amounts for the best few
    none = (si.stock < .003).astype(jnp.float32) @ (mass_t > .0005).astype(jnp.float32).T
    pick = jax.lax.top_k(jnp.where(none > 0, -1e9, sc), 6)[1]                          # [S,6]
    psc = jnp.take_along_axis(jnp.where(none > 0, -1e9, sc), pick, 1)
    copies = jnp.where(mass_t[pick] > 0, .8 * si.stock[:, None, :] / jnp.maximum(mass_t[pick], 1e-9), 1e6).min(-1)
    copies = jnp.minimum(copies, 1e6)
    ok = (psc > 0) & (copies >= 1)
    best = jnp.argmax(jnp.where(ok, psc, -1e9), 1)
    any_ok = ok[jnp.arange(S), best]
    d = pick[jnp.arange(S), best]
    top = psc[jnp.arange(S), best]
    each, lack_e = d_eff[jnp.arange(S), d] * UNIT, G
    main = jnp.argmax(jnp.minimum(each, lack_e), 1)                                  # the job it is built for
    enough = jnp.ceil(lack_e[jnp.arange(S), main] / jnp.maximum(each[jnp.arange(S), main], 1e-6) * .5 - .1)
    x = jnp.minimum(hands * BUILD_EVERY / labour[d], jnp.minimum(copies[jnp.arange(S), best], jnp.minimum(enough, 50)))
    num = jnp.where(any_ok, jnp.floor(x + jax.random.uniform(key, (S,)) * (x < 1)), 0.)
    num = jnp.minimum(num, jnp.floor(copies[jnp.arange(S), best]))

    # place: beside its own kind, else a free yard, else scrap what serves least
    held = si.machine == d[:, None]
    free = si.machine < 0
    worth = jnp.take_along_axis(sc, jnp.clip(si.machine, 0), 1)
    worth = jnp.where(free, -1e12, jnp.maximum(worth, -1e6) * jnp.maximum(si.count, 1))
    slot = jnp.where(held.any(1), jnp.argmax(held, 1), jnp.argmin(worth, 1))
    old_w = worth[jnp.arange(S), slot]
    allow = held.any(1) | (old_w < -1e11) | (top * num > 1.5 * jnp.maximum(old_w, 0) + .2)
    num = jnp.where(allow, num, 0.)
    did = num > 0
    at = (jnp.arange(6) == slot[:, None]) & did[:, None]
    scrap = at & ~free & ~held
    back = SCRAP * ((si.count * scrap)[..., None] * mass_t[jnp.clip(si.machine, 0)]).sum(1)
    cnt0 = jnp.where(at & held, si.count, 0.)
    count = jnp.where(at, cnt0 + num[:, None], si.count)
    we = jnp.where(at, si.wear * cnt0 / jnp.maximum(count, 1), si.wear)
    stock = jnp.maximum(si.stock - num[:, None] * mass_t[d], 0) + back

    world_n = segsum(jnp.where(si.machine >= 0, si.count, 0.).reshape(-1), si.machine.reshape(-1), D, 1.)[d]
    ev = emit_top(w.ev, EV["machine_built"], si.cell, d, si.uid, jnp.clip(1 / (1 + .5 * world_n), .05, 1), did & ~held.any(1), 3)
    fame = segsum(jnp.where(did, .01 * jnp.minimum(num, 5), 0.),
                  jnp.where(did & (lib.maker[d] >= 0) & (w.ppl.uid[jnp.clip(lib.maker[d], 0)] == lib.maker_uid[d]), lib.maker[d], -1),
                  w.ppl.fame.shape[0], 1e-3)

    # longing: the best design that would help but lacks materials
    dream = jnp.argmax(sc, 1)
    ds = sc[jnp.arange(S), dream]
    lack = (mass_t[dream] > 0) & (si.stock < 1.3 * mass_t[dream])
    pull = jnp.clip(ds * 30, 0, 200)[:, None] / jnp.maximum(t[dream], .05)[:, None]
    value = jnp.where((ds > 0)[:, None] & lack, jnp.maximum(si.value, jnp.minimum(pull, 1500)), si.value)
    si = si.replace(machine=jnp.where(at, d[:, None], si.machine), count=count, wear=we, stock=stock, value=value)
    return w.replace(sites=si, ev=ev, ppl=w.ppl.replace(fame=w.ppl.fame + fame))


def shaking(w, cells, km, live):
    try:                                    # FALLBACK until `nature` is there
        from ..nature.hazard import shaking as f
        return f(w, cells)
    except ImportError:
        return jnp.where(live & (w.ev.kind == EV["quake"]), w.ev.mag * jnp.exp(-km / 25), 0.).max(1)


def disasters(w, g, ev0, key):
    """Quakes, floods and eruptions of this week (written by nature) break houses and machines. Brittle
    machines and brittle walls suffer most."""
    si, S = w.sites, w.sites.pop.shape[0]
    cell = jnp.clip(si.cell, 0)
    f, v = (ev0.kind == EV[k] for k in ("flood", "eruption"))
    live = (jnp.arange(ev0.kind.shape[0]) < ev0.n) & (ev0.a < 0) & (ev0.cell >= 0)
    km = jnp.arccos(jnp.clip(g.xyz[cell] @ g.xyz[jnp.clip(ev0.cell, 0)].T, -1, 1)) * K.RADIUS_KM
    shook = shaking(w.replace(ev=ev0), cell, km, live)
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
