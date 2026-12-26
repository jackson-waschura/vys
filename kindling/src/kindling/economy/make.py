"""What people get out of the ground, the woods and the fire in a week, and what they use up."""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core.det import segsum
from ..core.names import E, EV, J, P, T
from . import roles
from .needs import (COOK_GJ, HEARTH, HEAT_GJ, IRR_LIFT, LIFT_MAN, MILL_WW, MINE_T, REAP_KM2, WOOD_T, recipes, tillable)
from .util import emit_top

STAND_T = 15000.         # t of wood per km2 of closed forest, as in nature
SPOILED = 11.            # t of ore made unreachable by cave-ins and thin faces for every tonne won
PLOT = .0012             # smallest share of a cell kept open as fields; the area worked is set by hands
DRY_KT_KM2 = .04         # a deposit thinner than this is given up
OPEN_FIRE = 700.         # C, a pit fire anyone can make
TRIES = 3                # new charges tried in the whole world per week


def _cellsum(x, w, n, q):
    return segsum(x, jnp.where(w.sites.alive, n.cell, -1), w.road.shape[0], q)


def fields(w, n, out, g):
    """Till, water, reap. Returns (world, grain and straw in t added to stock)."""
    si, C = w.sites, w.road.shape[0]
    farm = si.labour[:, J["farm"]] * si.alive
    area = g.area[n.cell]
    # nature waters fields from `output` lift; what is added here is only buckets and ditches dug by hand
    asked = IRR_LIFT * n.field * n.dry
    wet = jnp.minimum(LIFT_MAN * .3 * farm * n.dry, jnp.minimum(asked, n.source))
    extra = .05 * n.dry * jnp.clip(wet / jnp.maximum(asked, 1e-6), 0, 1) * jnp.clip((n.temp - 6) / 12, 0, 1)
    crop = jnp.clip(w.life.crop + _cellsum(extra * n.share, w, n, 1e-6) * (w.life.crop < 1), 0, 1)

    reach = farm * REAP_KM2 * n.mult + jnp.maximum(out[:, E["cut"]], 0) * .5 / jnp.maximum(n.crop_t, 5)
    took = jnp.where(n.ripe, jnp.clip(reach / jnp.maximum(n.field, 1e-6), 0, 1), 0.)
    filled = jnp.clip((w.life.crop[n.cell] - .1) / .6, 0, 1)            # reaped green, the ears are half empty
    grain = took * n.field * n.crop_t * filled
    crop = crop * (1 - jnp.clip(_cellsum(took * n.share, w, n, 1e-6), 0, 1))

    # fields follow the hands that can keep them; new land is won slowly, neglected land goes faster to weed
    keep = jnp.minimum(tillable(farm, n.mult), .6 * area * n.share) * (w.land.height[n.cell] > 0)
    goal = _cellsum(keep, w, n, 1e-4) / g.area
    grow = jnp.clip(goal - w.life.farm, -.03 * w.life.farm, .08 * goal + 1e-6)
    # nature drops cells under 0.1% farmland, which on a coarse grid is every small village: hold the plot open
    farmed = jnp.clip(jnp.where(goal > 0, jnp.maximum(w.life.farm + grow, PLOT), w.life.farm + grow), 0, 1)
    w = w.replace(life=w.life.replace(crop=crop, farm=farmed))
    return w, grain, .25 * grain


def wild(w, n, cfg, g):
    """Gathering, hunting, fishing: rich at first, thinning as mouths approach what the country grows."""
    si = w.sites
    hands = si.labour[:, J["forage"]] * si.alive
    around = jnp.concatenate([n.cell[:, None], g.nbr[n.cell]], 1)
    land = w.land.height[around] > 0
    game = w.life.game[around]
    shore = (~land & (w.land.height[around] > -400)) * (1 - w.sky.ice[around]) * .5
    river = (jnp.clip(jnp.log1p(w.water.flow[around]) / 6, 0, 1) * .3) * (1 - w.sky.ice[around]) * land
    bearing = game * land + shore + river                                # share of the best country's plenty
    limit = (bearing * g.area[around] * jnp.array([1., .5, .5, .5, .5])).sum(1) * .16 * n.share   # person-weeks/week
    ask = hands * 3.5 * (.8 + .2 * n.mult) * jnp.clip(bearing.mean(1) * 2.5, .1, 1)
    got = limit * (1 - jnp.exp(-ask / jnp.maximum(limit, 1e-3)))
    meat = got / jnp.maximum(1000 * w.mats.props[K.MEAT, P["food"]], 20)
    fibre = hands * .006 * (.2 + w.water.moist[n.cell]) * jnp.clip(n.temp / 10, 0, 1)
    return meat * si.alive, fibre * si.alive


def timber(w, n, out, g):
    si = w.sites
    cover = w.life.forest[n.cell]
    hands = si.labour[:, J["wood"]] * si.alive
    axe = hands * WOOD_T * n.mult
    # nature fells the trees from the same labour and `output`; machines there count up to 25 t a hand
    saw = jnp.minimum(out[:, E["cut"]] * (1 - .5 * n.ripe), 25 * hands)
    ease = cover / (cover + .15)
    # deadwood, dung and brush give a little even where no tree stands
    return jnp.minimum((axe + saw) * ease, .1 * cover * g.area[n.cell] * STAND_T * n.share) + axe * .06


def mine(w, n, out, g):
    """[S,12] t of each mineral raised. Hard rock turns soft tools; deep pits fill with water unless drained."""
    si = w.sites
    cell, hands = n.cell, si.labour[:, J["mine"]] * si.alive
    ore = w.land.ore[cell]
    area = g.area[cell][:, None]
    rocks = slice(K.N_LIVING, K.N_RAW)
    hard = w.mats.props[rocks, P["hardness"]]
    bite = .06 + .94 * jax.nn.sigmoid(1.6 * (n.hard[:, None] - hard + .8))
    drained = jnp.clip((out[:, E["lift"]] + .1 * LIFT_MAN * hands) / jnp.maximum(n.seep, 1e-3), 0, 1)
    sunk = n.depth * jnp.clip(w.water.moist[cell] + w.sky.rain[cell] / 60, 0, 1)[:, None] * (1 - drained[:, None])
    ease = bite * (1 - .55 * n.depth) * (1 - .9 * sunk) * jnp.clip(ore / area / .15, 0, 1)
    ease = jnp.where(ore > DRY_KT_KM2 * area, ease, 0.)
    # dig what pays: worth per week of work, plus a little of everything out of curiosity
    pull = ease * (si.value[:, rocks] + .3)
    split = pull ** 2 / jnp.maximum((pull ** 2).sum(1, keepdims=True), 1e-9)
    broken = jnp.minimum(out[:, E["crush"]] * .5, 6 * MINE_T * hands)       # a crusher needs miners to feed it
    hoist = 1 + jnp.clip(out[:, E["haul"]] * 6 / (hands + 1), 0, 2)[:, None] * n.depth
    rate = (hands * MINE_T * n.mult + broken)[:, None] * hoist
    t = rate * split * ease
    # rubble and stone for walls comes up with whatever is dug
    want_kt = t * (1 + SPOILED) / 1000
    total = segsum((want_kt * 1.0).reshape(-1),
                   jnp.where(si.alive[:, None], cell[:, None] * K.N_MINERAL + jnp.arange(K.N_MINERAL), -1).reshape(-1),
                   w.land.ore.size, 1e-5).reshape(w.land.ore.shape)
    fit = jnp.minimum(1, w.land.ore / jnp.maximum(total, 1e-6))
    left = jnp.maximum(w.land.ore - total * fit, 0)
    t = t * fit[cell]
    line = DRY_KT_KM2 * area
    dried = (ore > line) & (left[cell] <= line) & (t > 0)
    big = (t * dried).sum(1) / jnp.maximum(t.sum(1), 1e-6)
    ev = emit_top(w.ev, EV["mine_dry"], cell, si.uid, -1, .15 + .85 * big, dried.any(1), 2)
    return w.replace(land=w.land.replace(ore=left), ev=ev), t


def kitchen(w, n, out, spare):
    """Eat. Whole grain passes half used; milled finely by machine it feeds a third more than by hand.
    `spare`: idle hands that can turn a hand stone. Returns (stock, fed, hands used milling, grain milled by machine)."""
    si, pr = w.sites, w.mats.props
    pw = roles.person_weeks(pr)
    rot = roles.spoil(pr, w.mats.src)
    st = si.stock
    grain_t = n.need / jnp.maximum(pw[K.GRAIN], 1)
    mech = jnp.minimum(out[:, E["crush"]], grain_t)
    hand = jnp.minimum(spare / MILL_WW, grain_t - mech)
    fine = mech / jnp.maximum(grain_t, 1e-6)
    coarse = hand / jnp.maximum(grain_t, 1e-6)
    use = .65 + .35 * fine + .18 * coarse                                 # share of the grain's food the body gets
    good = pw * jnp.where(jnp.arange(K.N_MATS) == K.GRAIN, use[:, None], 1.)
    have = st * good
    total = have.sum(1)
    weeks = total / jnp.maximum(n.need, 1)
    ration = jnp.clip(.72 + .28 * weeks / 5, 0, 1)                        # a short store is made to last
    # what rots soonest is eaten first
    first = have * (.05 + rot)
    eat = jnp.minimum(have, (n.need * ration)[:, None] * first / jnp.maximum(first.sum(1, keepdims=True), 1e-9))
    rest = jnp.maximum(n.need * ration - eat.sum(1), 0)[:, None]
    left = have - eat
    eat = eat + jnp.minimum(left, rest * left / jnp.maximum(left.sum(1, keepdims=True), 1e-9))
    fed = jnp.where(n.need > 0, jnp.clip(eat.sum(1) / jnp.maximum(n.need, 1e-3), 0, 1), 1.)
    stock = st - eat / jnp.maximum(good, 1e-6) * (good > 0)
    return jnp.maximum(stock, 0), fed, hand * MILL_WW, mech


def hearths(w, n, out, stock, machine_gj):
    """Burn for warmth, cooking and engines. Returns (stock, warm, t burnt)."""
    gj, pr = roles.fuel_gj(w.mats.props), w.mats.props
    need = jnp.maximum(n.heat_kw - out[:, E["warm"]], 0) * HEAT_GJ / HEARTH
    cook = n.pop * COOK_GJ
    want = need + cook + machine_gj
    # burn what is plentiful and worth little else first
    cheap = stock * gj / (1 + w.sites.value * 16 / jnp.maximum(gj, 1)) ** 1.5
    fibre = 1 - .95 * (pr[:, P["fibrous"]] > .7)
    cheap = cheap * fibre
    have = stock * gj * (1 - .5 * (pr[:, P["fibrous"]] > .7))
    burn = jnp.minimum(have, want[:, None] * cheap / jnp.maximum(cheap.sum(1, keepdims=True), 1e-9))
    more = jnp.maximum(want - burn.sum(1), 0)[:, None]
    left = have - burn
    burn = burn + jnp.minimum(left, more * left / jnp.maximum(left.sum(1, keepdims=True), 1e-9))
    room = jnp.clip((burn.sum(1) - machine_gj - .5 * cook) / jnp.maximum(need + .5 * cook, 1e-6), 0, 1) * need * HEARTH / HEAT_GJ
    warm = jnp.where(n.heat_kw > 1e-3, jnp.clip((room + jnp.minimum(out[:, E["warm"]], n.heat_kw)) / jnp.maximum(n.heat_kw, 1e-3), 0, 1), 1.)
    t = burn / jnp.maximum(gj, 1e-6) * (gj > 0)
    return jnp.maximum(stock - t, 0), warm, t


def houses(w, n, out, stock, hands):
    """Roofs from the cheapest sound material. Returns (stock, house)."""
    si = w.sites
    b = roles.building(w.mats.props)
    lifted = 1 + jnp.minimum(out[:, E["haul"]] * 8 / (hands + 1), 2) + .5 * jnp.clip(out[:, E["press"]] / (.01 * n.pop + .01), 0, 1)
    fuel = roles.fuel_gj(w.mats.props) > 0
    free = stock * b * jnp.where(fuel, .5, .8)
    lack = jnp.maximum(n.pop * 1.15 + 2 - si.house, 0)
    more = jnp.minimum(jnp.minimum(lack, hands * n.mult * lifted / 3), free.sum(1) / .8)
    cheap = free / (1 + si.value)
    take = jnp.minimum(free, (.8 * more)[:, None] * cheap / jnp.maximum(cheap.sum(1, keepdims=True), 1e-9))
    more = take.sum(1) / .8
    storm = jnp.clip((w.sky.wind[n.cell] - 14) / 20, 0, 1) * .03
    house = jnp.maximum(si.house * (1 - .0018 - storm) + more, 0)
    return stock - take / jnp.maximum(b, 1e-3) * (b > 0), jnp.where(si.alive, house, si.house * .995)


def _materials():
    try:                                     # FALLBACK until `materials` is there: nobody discovers anything
        from .. import materials
        return materials.discover
    except (ImportError, AttributeError):
        return lambda w, a, b, process, temp: (w, jnp.int32(-1))


def workshops(w, n, out, hot, cap, stock, hands, key):
    """Turn charges into other materials: known recipes when they pay, and now and then a try at something new.

    Returns (world with new materials, stock, t of waste)."""
    si, S, M = w.sites, w.sites.pop.shape[0], K.N_MATS
    m, pr = w.mats, w.mats.props
    kc, ke, kp = jax.random.split(key, 3)
    fire = jnp.maximum(hot, OPEN_FIRE)
    cap_hot = jnp.where(hot > OPEN_FIRE, cap, 0) + .03 * hands
    # --- known recipes
    r = jnp.arange(K.N_RAW, M)
    a, b, proc = m.src[r, 0], m.src[r, 1], m.src[r, 2]
    a0, b0 = jnp.clip(a, 0), jnp.clip(b, 0)
    fa = jnp.where(b >= 0, .5, 1.)
    fb = 1 - fa
    y = roles.recipe_yield(m.src)[r]
    known, edge, _ = recipes(w, stock)
    is_hot = (proc == roles.PR["heat"]) | (proc == roles.PR["burn"])
    enough = fire[:, None] >= roles.fire_needed(pr, m.src)[r]
    caps = jnp.stack([cap_hot, out[:, E["crush"]] * .3 + .1 * hands, .1 * hands, .3 * hands, out[:, E["spin"]] + .003 * hands,
                      out[:, E["press"]] + .05 * hands, .08 * hands], 1)                  # by process
    room = caps[:, jnp.clip(proc, 0, 6)]
    spare = stock * jnp.where(roles.person_weeks(pr) > 20, .1, .5)
    room = jnp.minimum(room, spare[:, a0] / fa)
    room = jnp.where(b >= 0, jnp.minimum(room, spare[:, b0] / .5), room)
    pay = jnp.where(known & enough, room * edge, 0.)
    def do(stock, group):
        p = jnp.where(group, pay, 0.)
        k = jnp.argmax(p, 1)
        q = jnp.where((p[jnp.arange(S), k] > 0) & si.alive, room[jnp.arange(S), k], 0.)
        q = jnp.minimum(q, jnp.minimum(stock[jnp.arange(S), a0[k]] / fa[k],
                                       jnp.where(b[k] >= 0, stock[jnp.arange(S), b0[k]] / .5, 1e9)))
        one = lambda i: jax.nn.one_hot(i, M)
        gone = q[:, None] * (fa[k][:, None] * one(a0[k]) + fb[k][:, None] * one(b0[k]))
        return jnp.maximum(stock - gone + (q * y[k])[:, None] * one(r[k]), 0), q * (1 - y[k]) * ~(proc[k] >= 4)
    stock, w1 = do(stock, is_hot)
    stock, w2 = do(stock, ~is_hot)

    # --- something new: curious heads and people set to invent throw odd things in the fire
    u = m.alive[K.N_RAW:].mean()
    head = si.head
    cur = jnp.where(head >= 0, w.ppl.temper[jnp.clip(head, 0), T["curious"]], 0.)
    zeal = (.015 * si.labour[:, J["invent"]] + .004 * si.labour[:, J["work"]] + .0002 * n.pop) * (1 + .8 * cur)
    # a furnace hotter than anyone had begs to be tried
    zeal = zeal * jnp.where(hot > OPEN_FIRE, 1 + (hot - OPEN_FIRE) / 400, 1.) * (1 - u) ** 1.5
    prio = jax.random.uniform(kp, (S,)) - (1 - jnp.exp(-zeal))
    order = jnp.argsort(jnp.where(si.alive, prio, 9.), stable=True)[:min(TRIES, S)]
    discover = _materials()

    def attempt(carry, j):
        m, stock, ev = carry
        pr, s = m.props, order[j]
        kj = jax.random.split(jax.random.fold_in(ke, j), 4)
        go = (prio[s] < 0) & si.alive[s]
        warmth = jax.random.choice(kj[3], jnp.array([.5, .75, 1.])) * fire[s]
        # mostly fire, or whatever the machines here are good at
        lp = jnp.log(jnp.array([4., .4, .5, 1.5, .4, .6, .4]) + 3 * jnp.array([0, 1, 0, 0, 1, 1, 0]) *
                     (jnp.array([0, out[s, E["crush"]], 0, 0, out[s, E["spin"]], out[s, E["press"]], 0]) > .01))
        p = jax.random.categorical(kj[0], lp).astype(jnp.int32)
        hotp = (p == 0) | (p == 3)
        temp = jnp.where(hotp, warmth, jnp.where((p == 5) | (p == 2), jnp.where(warmth < .6 * fire[s], 20., warmth), 20.))
        have = stock[s] > .002
        kind = jnp.where(jnp.arange(M) < K.N_LIVING, -.7, 0.).at[K.WOOD].set(.4) + .3 * jnp.log1p(stock[s])
        la = jnp.where(have, kind, -1e9)
        x = jax.random.categorical(kj[1], la).astype(jnp.int32)
        lb = jnp.where(have & (jnp.arange(M) != x), kind + jnp.where(roles.fuel_gj(pr) > 0, .8, 0.), -1e9)
        lb = jnp.concatenate([lb, jnp.where(have.any(), jnp.float32(1.2), 0.)[None]])
        z = jax.random.categorical(kj[2], lb).astype(jnp.int32)
        z = jnp.where(z == M, -1, z)
        go = go & have[x]
        nothing = lambda: (m, jnp.int32(-1))
        def work_it():
            w2_, slot = discover(w.replace(mats=m), x, z, p, temp)
            return w2_.mats, slot.astype(jnp.int32)
        found, slot = jax.lax.cond(go, work_it, nothing)          # most weeks nobody tries anything
        fine = go & (slot >= 0)
        was = m.alive
        m = jax.tree.map(lambda new, old: jnp.where(fine, new, old), found, m)
        f = jnp.where(z >= 0, .5, 1.)
        q = jnp.where(fine, jnp.minimum(jnp.minimum(.3, .5 * stock[s, x] / f),
                                        jnp.where(z >= 0, .5 * stock[s, jnp.clip(z, 0)] / .5, 1e9)), 0.)
        d = (-q * f * jax.nn.one_hot(x, M) - q * (1 - f) * jax.nn.one_hot(jnp.clip(z, 0), M)
             + .5 * q * jax.nn.one_hot(jnp.clip(slot, 0), M))
        stock = stock.at[s].set(jnp.maximum(stock[s] + d, 0))
        new = fine & ~was[jnp.clip(slot, 0)]
        mag = jnp.clip(.35 + .5 * roles.tool_quality(m.props[jnp.clip(slot, 0)]) + .2 * (temp > 1000), 0, 1)
        return (m, stock, emit_top(ev, EV["new_material"], si.cell[s][None], slot, si.uid[s], mag, new[None], 1)), None

    (m, stock, ev), _ = jax.lax.scan(attempt, (m, stock, w.ev), jnp.arange(order.shape[0]))
    return w.replace(mats=m, ev=ev), stock, w1 + w2


def rot(w, n, stock):
    """Weekly losses in store, and the slow wear of tools and clothes in use."""
    pr = w.mats.props
    r = roles.spoil(pr, w.mats.src)
    warm = jnp.clip(2. ** ((n.temp - 10) / 10), .03, 4)[:, None]
    dry = jnp.clip(.5 + w.water.moist[n.cell], .5, 1.5)[:, None]
    lose = 1 - (1 - jnp.clip(r, 0, .9)) ** (warm * jnp.where(pr[:, P["food"]] > .02, dry, 1.))
    pop = n.pop[:, None]
    q = roles.tool_quality(pr)
    worn = jnp.where(q > .1, .004 * .003 * pop / (.2 + pr[:, P["toughness"]]), 0.)
    cloth = jnp.where((pr[:, P["fibrous"]] > .5) & (pr[:, P["food"]] < .02), 5e-5 * pop, 0.)
    big = stock / (.005 * pop + stock + 1e-6)
    return jnp.maximum(stock * (1 - lose) - jnp.minimum(worn + cloth, .02 * stock) * big, 0)


def foul(w, n, g, burnt_t, waste_t, poison_t):
    """Smoke goes up, slag and filth stay down. Shares are per km2, so a crowded valley chokes first."""
    a = g.area
    sky = w.sky.replace(ash=jnp.clip(w.sky.ash + jnp.minimum(_cellsum(burnt_t, w, n, 1e-3) / (a * 60), .2), 0, 1))
    mess = _cellsum(waste_t * .5 + poison_t * 5 + n.pop * .002 + burnt_t * .02, w, n, 1e-3)
    return w.replace(sky=sky, life=w.life.replace(dirt=jnp.clip(w.life.dirt + jnp.minimum(mess / (a * 60), .1), 0, 1)))
