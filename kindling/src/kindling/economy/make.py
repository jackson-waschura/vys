"""What people get out of the ground, the woods and the fire in a week, and what they use up."""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core.det import segsum
from ..core.names import E, EV, J, P, T
from . import recipes, roles
from .needs import (BLOWN, COOK_GJ, HEARTH, HEAT_GJ, IRR_LIFT, LIFT_MAN, MASH_WW, MILL_WW, MINE_T, OPEN_FIRE, REAP_KM2, WOOD_T, diggings, tillable,
                    wild_food)
from .util import emit_top

STAND_T = 15000.         # t of wood per km2 of closed forest, as in nature
SPOILED = 11.            # t of ore made unreachable by cave-ins and thin faces for every tonne won
HIDE = .06               # t of skins and furs with a tonne of meat
DRY_KT_KM2 = .04         # a deposit thinner than this is given up
TRIES = 3                # new charges tried in the whole world per week


def _cellsum(x, w, n, q):
    return segsum(x, jnp.where(w.sites.alive, n.cell, -1), w.road.shape[0], q)


def fields(w, n, out, g):
    """Till, water, reap. Returns (world, grain and straw in t added to stock)."""
    si = w.sites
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
    farmed = jnp.clip(w.life.farm + grow, 0, 1)
    w = w.replace(life=w.life.replace(crop=crop, farm=farmed))
    return w, grain, .25 * grain


def wild(w, n, cfg, g):
    """Gathering, hunting, fishing: rich at first, thinning as mouths approach what the country grows."""
    si = w.sites
    hands = si.labour[:, J["forage"]] * si.alive
    around = jnp.concatenate([n.cell[:, None], g.nbr[n.cell]], 1)
    game, shore, river = wild_food(w, around)
    # good nets bring in a quarter more fish than poor ones
    bearing = game + (shore + river) * (.85 + .25 * n.nets[:, None])     # share of the best country's plenty
    limit = (bearing * g.area[around] * jnp.array([1., .5, .5, .5, .5])).sum(1) * .22 * n.share   # person-weeks/week: one mouth to 5 km2
    ask = hands * 4.5 * (.8 + .2 * n.mult) * jnp.clip(bearing.mean(1) * 2.5, .1, 1)
    got = limit * (1 - jnp.exp(-ask / jnp.maximum(limit, 1e-3)))
    meat = got / jnp.maximum(1000 * w.mats.props[K.MEAT, P["food"]], 20)
    fibre = hands * .006 * (.2 + w.water.moist[n.cell]) * jnp.clip(n.temp / 10, 0, 1)
    # beasts give hides, winter and summer: a hunter's household dresses in what it eats. Fish do not
    beasts = (game * g.area[around]).sum(1) / jnp.maximum((bearing * g.area[around]).sum(1), 1e-3)
    fibre = fibre + HIDE * meat * jnp.clip(beasts, 0, 1)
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


def whole_steps(take, heap, key):
    """`take` rounded up or down, by chance in proportion, to a step the number `heap` can hold. A big deposit is kept to the
    nearest half tonne or so, and a few kilos taken from it every week would otherwise never be missed."""
    C, M = heap.shape
    bits = jax.lax.bitcast_convert_type(jnp.maximum(heap, 1e-3).astype(jnp.float32), jnp.uint32) & 0x7f800000    # the power of two below it
    step = jax.lax.bitcast_convert_type(bits, jnp.float32) * 2. ** -23
    u = jax.random.uniform(key, (M,)) + jnp.arange(C)[:, None] * .618034
    return jnp.floor(take / step + (u - jnp.floor(u))) * step


def mine(w, n, out, g, key):
    """[S,12] t of each mineral raised. Hard rock turns soft tools; deep pits fill with water unless drained."""
    si = w.sites
    cell, hands = n.cell, si.labour[:, J["mine"]] * si.alive
    around, walk = diggings(g, cell)
    C, A = g.area.shape[0], around.shape[1]
    ore, area = w.land.ore[around], g.area[around][..., None]                      # [S,5,12], [S,5,1]
    rocks = slice(K.N_LIVING, K.N_RAW)
    hard = w.mats.props[rocks, P["hardness"]]
    bite = .06 + .94 * jax.nn.sigmoid(1.6 * (n.hard[:, None] - hard + .8))
    drained = jnp.clip((out[:, E["lift"]] + .1 * LIFT_MAN * hands) / jnp.maximum(n.seep, 1e-3), 0, 1)
    # pumps stand at home; a pit two days out is only ever bailed by hand
    drained = drained[:, None, None] * jnp.where(jnp.arange(A) == 0, 1., .3)[:, None]
    sunk = n.depth * jnp.clip(w.water.moist[around] + w.sky.rain[around] / 60, 0, 1)[..., None] * (1 - drained)
    ease = bite[:, None] * walk[..., None] * (1 - .55 * n.depth) * (1 - .9 * sunk) * jnp.clip(ore / area / .15, 0, 1)
    ease = jnp.where(ore > DRY_KT_KM2 * area, ease, 0.)
    # dig what pays: worth per week of work, plus a little of everything out of curiosity
    pull = ease * (n.sells[:, None, rocks] + .3)
    split = pull ** 2 / jnp.maximum((pull ** 2).sum((1, 2), keepdims=True), 1e-9)
    broken = jnp.minimum(out[:, E["crush"]] * .5, 6 * MINE_T * hands)       # a crusher needs miners to feed it
    hoist = 1 + jnp.clip(out[:, E["haul"]] * 6 / (hands + 1), 0, 2)[:, None, None] * n.depth
    rate = (hands * MINE_T * n.mult + broken)[:, None, None] * hoist
    t = rate * split * ease * (w.land.height[around] > 0)[..., None]
    # rubble and stone for walls comes up with whatever is dug
    want_kt = t * (1 + SPOILED) / 1000
    seg = around[..., None] * K.N_MINERAL + jnp.arange(K.N_MINERAL)
    total = segsum(want_kt.reshape(-1), jnp.where(si.alive[:, None, None], seg, -1).reshape(-1), C * K.N_MINERAL, 1e-6).reshape(w.land.ore.shape)
    fit = jnp.minimum(1, w.land.ore / jnp.maximum(total, 1e-6))
    left = jnp.maximum(w.land.ore - whole_steps(total * fit, w.land.ore, key), 0)
    t = t * fit[around]
    line = DRY_KT_KM2 * area
    dried = (ore > line) & (left[around] <= line) & (t > 0)
    big = (t * dried).sum((1, 2)) / jnp.maximum(t.sum((1, 2)), 1e-6)
    ev = emit_top(w.ev, EV["mine_dry"], cell, si.uid, -1, .15 + .85 * big, dried.any((1, 2)), 2)
    return w.replace(land=w.land.replace(ore=left), ev=ev), t.sum(1)


def kitchen(w, n, out, spare, got=0.):
    """Eat. Whole grain passes half used; milled finely by machine it feeds a third more than by hand. Roots want grating and
    squeezing, which is less work and matters less; fruit and flesh are eaten as they are.
    `spare`: idle hands that can turn a hand stone. `got` [S,M]: t brought in this week, already in store.
    Returns (stock, fed, hands used milling, grain milled by machine)."""
    si, pr = w.sites, w.mats.props
    pw = roles.person_weeks(pr)
    rot = roles.spoil(pr, w.mats.src)
    st = si.stock
    t = n.staple[:, None] * jnp.stack([n.seed, n.root], 1)               # [S,2] t to be ground, and to be grated and squeezed
    mech = jnp.minimum(out[:, jnp.array([E["crush"], E["press"]])], t)
    toil = (t - mech) * jnp.array([MILL_WW, MASH_WW])
    share = jnp.clip(spare / jnp.maximum(toil.sum(1), 1e-6), 0, 1)[:, None]
    fine = mech / jnp.maximum(t, 1e-6)
    coarse = share * (1 - fine)
    lost = jnp.array([.35, .2]) - jnp.array([.35, .2]) * fine - jnp.array([.18, .12]) * coarse
    use = 1 - n.seed * lost[:, 0] - n.root * lost[:, 1]                  # share of the crop's food the body gets
    good = pw * jnp.where(jnp.arange(K.N_MATS) == K.GRAIN, use[:, None], 1.)
    have = st * good
    total = have.sum(1)
    # a store that runs down and would be empty in five weeks is made to last; who brings in enough every week need not save
    short = jnp.maximum(n.need - (got * good).sum(1), .01 * n.need)
    ration = jnp.clip(.72 + .28 * total / jnp.maximum(short, .01) / 5, 0, 1)
    # what rots soonest is eaten first
    first = have * (.05 + rot)
    eat = jnp.minimum(have, (n.need * ration)[:, None] * first / jnp.maximum(first.sum(1, keepdims=True), 1e-9))
    rest = jnp.maximum(n.need * ration - eat.sum(1), 0)[:, None]
    left = have - eat
    eat = eat + jnp.minimum(left, rest * left / jnp.maximum(left.sum(1, keepdims=True), 1e-9))
    fed = jnp.where(n.need > 0, jnp.clip(eat.sum(1) / jnp.maximum(n.need, 1e-3), 0, 1), 1.)
    stock = st - eat / jnp.maximum(good, 1e-6) * (good > 0)
    return jnp.maximum(stock, 0), fed, (toil * share).sum(1), mech[:, 0]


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


def workshops(w, n, out, hot, cap, stock, hands, key):
    """Turn charges into other materials: known recipes when they pay, and now and then a try at something new.

    Returns (world with new materials, stock, t of waste, [S,7] t of charge worked cold by each process; under `heat`, what the
    furnaces took)."""
    si, S, M = w.sites, w.sites.pop.shape[0], K.N_MATS
    m, pr = w.mats, w.mats.props
    _, ke, kp = jax.random.split(key, 3)
    # the hottest they can get: a furnace, or a small pot of embers and strong lungs
    fire = jnp.maximum(hot, n.blown)
    # --- known recipes
    bk, row = n.book, jnp.arange(S)
    a0, b0, proc = jnp.clip(bk.a, 0), jnp.clip(bk.b, 0), bk.proc
    edge, y, fa = recipes.edge(w, bk, fire, n.sells)
    fb = 1 - fa
    is_hot = roles.by_fire(proc)
    caps = jnp.stack([0 * hands, out[:, E["crush"]] * .3 + .1 * hands, .1 * hands, .3 * hands, out[:, E["spin"]] + .003 * hands,
                      out[:, E["press"]] + .05 * hands, .08 * hands], 1)                  # by process
    room = caps[:, jnp.clip(proc, 0, 6)]
    can = lambda heat: bk.out[:, recipes.heat_index(heat)].T > 0
    # what an open fire does goes quicker than what takes blowing, and the blown pot eats its fuel
    easy, forced = can(jnp.full(S, OPEN_FIRE)), can(n.blown)
    lasts = (stock * (n.fuel > 0)).sum(1) / jnp.maximum(n.fuel.sum(1), 1)
    pots = jnp.where(easy, .03 * hands[:, None], jnp.where(forced, jnp.minimum(BLOWN * hands, .5 * lasts)[:, None], 0.))
    furnace = jnp.where(hot > OPEN_FIRE, cap, 0)[:, None] * can(hot)
    room = jnp.where(is_hot, pots + furnace, room)
    spare = stock * jnp.where(roles.person_weeks(pr) > 20, .1, .5)
    # t of charge that a store allows, by its scarcer half
    charge = lambda have: jnp.minimum(have[:, a0] / jnp.maximum(fa, 1e-3),
                                      jnp.where(fb > 1e-3, have[:, b0] / jnp.maximum(fb, 1e-3), 1e9))
    room = jnp.minimum(room, charge(spare))
    pay = jnp.where(n.known, room * edge, 0.)
    def do(stock, group):
        p = jnp.where(group, pay, 0.)
        k = jnp.argmax(p, 1)
        q = jnp.where((p[row, k] > 0) & si.alive, jnp.minimum(room, charge(stock))[row, k], 0.)
        one = lambda i: jax.nn.one_hot(i, M)
        gone = q[:, None] * (fa[row, k][:, None] * one(a0[k]) + fb[row, k][:, None] * one(b0[k]))
        got = q * y[row, k]
        # the furnace has paid for its own fuel
        by_mouth = jnp.maximum(q - furnace[row, k], 0) * ~easy[row, k] * is_hot[k]
        stock = stock - by_mouth[:, None] * n.fuel
        ran = q[:, None] * jax.nn.one_hot(jnp.clip(proc[k], 0, 6), 7)
        return jnp.maximum(stock - gone + got[:, None] * one(K.N_RAW + k), 0), (q - got) * ~(proc[k] >= 4), ran
    stock, w1, fired = do(stock, is_hot)
    stock, w2, ran = do(stock, ~is_hot)
    ran = ran.at[:, 0].set(jnp.minimum(fired.sum(1), jnp.where(hot > OPEN_FIRE, cap, 0.)))

    # --- something new: curious heads and people set to invent throw odd things in the fire
    head = si.head
    cur = jnp.where(head >= 0, w.ppl.temper[jnp.clip(head, 0), T["curious"]], 0.)
    zeal = (.015 * si.labour[:, J["invent"]] + .004 * si.labour[:, J["work"]] + .0002 * n.pop) * (1 + .8 * cur)
    # a fire hotter than anyone had begs to be tried
    zeal = zeal * jnp.where(fire > OPEN_FIRE, 1 + (fire - OPEN_FIRE) / 400, 1.)
    prio = jax.random.uniform(kp, (S,)) - (1 - jnp.exp(-zeal))
    order = jax.lax.top_k(jnp.where(si.alive, -prio, -9.), min(TRIES, S))[1]

    def attempt(carry, j):
        m, stock, ev = carry
        pr, s = m.props, order[j]
        kj = jax.random.split(jax.random.fold_in(ke, j), 4)
        go = (prio[s] < 0) & si.alive[s]
        # mostly the hottest fire they have, or one a few colours cooler
        top = recipes.heat_index(fire[s])
        cooler = jax.random.categorical(kj[3], jnp.log(jnp.array([.4, .3, .2, .1])))
        warmth = jnp.asarray(recipes.HEATS)[jnp.clip(top - cooler, 1, None)]
        # mostly fire, or whatever the machines here are good at
        lp = jnp.log(jnp.array([4., .4, .5, 1.5, .4, .6, .4]) + 3 * jnp.array([0, 1, 0, 0, 1, 1, 0]) *
                     (jnp.array([0, out[s, E["crush"]], 0, 0, out[s, E["spin"]], out[s, E["press"]], 0]) > .01))
        p = jax.random.categorical(kj[0], lp).astype(jnp.int32)
        hotp = (p == 0) | (p == 3)
        warm = hotp | (((p == 5) | (p == 2)) & (warmth >= .6 * fire[s]))      # pressing and stirring may be done hot
        temp = jnp.where(warm, warmth, recipes.HEATS[0])
        have = stock[s] > .002
        kind = jnp.where(jnp.arange(M) < K.N_LIVING, -.7, 0.).at[K.WOOD].set(.4) + .3 * jnp.log1p(stock[s])
        # whoever stands at a real furnace wants to see what stones do in it, with something that burns
        forge = hotp & (temp > OPEN_FIRE)
        kind = kind + 1.2 * forge * (jnp.arange(M) >= K.N_LIVING)
        la = jnp.where(have, kind, -1e9)
        x = jax.random.categorical(kj[1], la).astype(jnp.int32)
        lb = jnp.where(have & (jnp.arange(M) != x), kind + jnp.where(roles.fuel_gj(pr) > 0, .8 + 1.2 * forge, 0.), -1e9)
        lb = jnp.concatenate([lb, jnp.where(have.any(), jnp.float32(1.2), 0.)[None]])
        z = jax.random.categorical(kj[2], lb).astype(jnp.int32)
        z = jnp.where(z == M, -1, z)
        go = go & have[x]
        nothing = lambda: (m, jnp.int32(-1), jnp.float32(1), jnp.float32(0))
        def work_it():
            tried, slot, share, out = recipes.try_out(w.replace(mats=m), x, z, p, temp)
            return tried.mats, slot, share, out
        found, slot, f, out_t = jax.lax.cond(go, work_it, nothing)          # most weeks nobody tries anything
        fine = go & (slot >= 0) & (out_t > .01)                  # nothing but smoke teaches nobody anything
        was = m.alive
        m = jax.tree.map(lambda new, old: jnp.where(fine, new, old), found, m)
        half = lambda i, f: jnp.where(f > 1e-3, .5 * stock[s, jnp.clip(i, 0)] / jnp.maximum(f, 1e-3), 1e9)
        q = jnp.where(fine, jnp.minimum(.3, jnp.minimum(half(x, f), half(z, 1 - f))), 0.)
        d = (-q * f * jax.nn.one_hot(x, M) - q * (1 - f) * jax.nn.one_hot(jnp.clip(z, 0), M)
             + out_t * q * jax.nn.one_hot(jnp.clip(slot, 0), M))
        stock = stock.at[s].set(jnp.maximum(stock[s] + d, 0))
        new = fine & ~was[jnp.clip(slot, 0)]
        mag = jnp.clip(.35 + .5 * roles.tool_quality(m.props[jnp.clip(slot, 0)]) + .2 * (temp > 1000), 0, 1)
        return (m, stock, emit_top(ev, EV["new_material"], si.cell[s][None], slot, si.uid[s], mag, new[None], 1)), None

    (m, stock, ev), _ = jax.lax.scan(attempt, (m, stock, w.ev), jnp.arange(order.shape[0]))
    return w.replace(mats=m, ev=ev), stock, w1 + w2, ran


def rot(w, n, stock):
    """Weekly losses in store, and the slow wear of tools and clothes in use."""
    pr = w.mats.props
    r = roles.spoil(pr, w.mats.src)
    warm = jnp.clip(2. ** ((n.temp - 10) / 10), .03, 4)[:, None]
    dry = jnp.clip(.5 + w.water.moist[n.cell], .5, 1.5)[:, None]
    lose = 1 - (1 - jnp.clip(r, 0, .9)) ** (warm * jnp.where(pr[:, P["food"]] > .02, dry, 1.))
    # mice, damp and mould do not get into a jar
    food = pr[:, P["food"]] > .02
    covered = jnp.clip((stock * roles.jar(pr)).sum(1) / (roles.JAR_T * (stock * food).sum(1) + 1e-3), 0, 1)
    lose = lose * jnp.where(food, 1 - .6 * covered[:, None], 1.)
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
