"""What each site faces this week, what a unit of every machine effect would save it, and what a tonne of
each material is worth there. Common currency: worker-weeks (ww), one person's work for a week."""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core.det import segsum
from ..core.names import E, J, P, T
from ..core.struct import struct
from ..people import food_need, seasons
from .. import materials
from . import recipes, roles
from .blend import weights
from .util import sat

# physical constants of unaided human work
MILL_WW = 20.            # ww to grind a tonne of grain with a hand stone
WOOD_T = .6              # t of wood a feller brings in per week in thick forest
REAP_KM2 = .007          # km2 a farmhand reaps per week
TILL_KM2 = .02           # km2 a farmhand keeps under crops
MASH_WW = 8.             # ww to grate, squeeze and dry a tonne of roots by hand
NET_T = 2.5e-4           # t of twine a week that keeps one fisher in nets and lines
SHAPED = .002            # t of pressed goods a person a week that keeps every edge in good order
YIELD_T = 40.            # t of grain per km2 on the best soil, full growth; warm wet places reap several times a year
MINE_T = .5              # t of ore a miner brings up per week from soft shallow rock
LIFT_MAN = .8            # thousand m3-metres of water one person raises per week
IRR_LIFT = 80.           # thousand m3-metres per km2 per week: 20 mm raised 4 m, as nature counts it
HEAT_GJ = .6048          # GJ in a kW sustained for a week
LOAD_T = .05             # t one walker carries
HEARTH = .35             # share of a fire's heat that stays in the room
COOK_GJ = .08            # GJ per person per week
ODD = 40.                # ww a tonne for the first few kg of an unfamiliar stone: a day's work for a pocketful
CLOTH_T = .006           # t of clothes and bedding that cover one person well
THREAD_T = 1e-4          # t of thread a person a week that keeps all clothes in good order
BODY_KW = .1             # warmth a person gives off
OPEN_FIRE = 700.         # C, a pit fire anyone can make
BLOWN = .01              # t of charge a worker-week puts through a pot of embers blown on through reeds
EMBERS = 4.              # t of fuel such a fire eats per tonne of charge
UNIT = jnp.array([MILL_WW, 1.6, 2.0, .16, 2.0, 10., 10., 300.])   # ww saved per unit of effect, EFFECTS order


@struct
class Now:
    """This week's conditions at each site, fixed before anyone acts."""
    cell: jnp.ndarray
    pop: jnp.ndarray
    need: jnp.ndarray        # person-weeks of food wanted this week
    temp: jnp.ndarray
    share: jnp.ndarray       # of the cell's land and wild food, when several sites share a cell
    field: jnp.ndarray       # km2 tilled by this site
    dry: jnp.ndarray         # 0..1 how short of water crops are
    source: jnp.ndarray      # thousand m3 of water per week within reach to lift
    ripe: jnp.ndarray        # bool, worth reaping now
    crop_t: jnp.ndarray      # t of grain standing per km2
    depth: jnp.ndarray       # [S,5,12] 0..1 how deep each ore now lies, here and in the cells beside
    seep: jnp.ndarray        # thousand m3-metres per week that must be raised to keep the mine dry
    tool: jnp.ndarray        # 0..1 quality of the tools in hand
    hard: jnp.ndarray        # 0..10 hardest edge in the site's hands
    mult: jnp.ndarray        # labour multiplier from tools
    heat_kw: jnp.ndarray     # heat the homes lose at the temperature people want
    clothes: jnp.ndarray     # ww a week that being fully clothed saves one person here: firewood, and health lost to the sun
    book: recipes.Book
    known: jnp.ndarray       # [S,R] bool, ways of making things remembered here
    sure: jnp.ndarray        # bool, something known here would pay in a fire hotter than an open one
    melts: jnp.ndarray       # [S, heats from an open fire up] t of charge a week worth melting in a furnace that hot
    metal: jnp.ndarray       # [S, the same heats] ww a tonne of that charge gains by it, before the fuel
    blown: jnp.ndarray       # [S] C of the hottest pot of embers they can blow up
    fuel: jnp.ndarray        # [S,M] t of each fuel it eats per tonne of charge
    sells: jnp.ndarray       # [S,M] what a tonne is worth here or carried to the neighbour who longs for it most
    staple: jnp.ndarray      # t of what the fields gave that will be eaten this week
    seed: jnp.ndarray        # 0..1 share of that which is hard seed, to be ground
    root: jnp.ndarray        # 0..1 share of it which is roots, to be grated and squeezed; the rest is fruit, eaten as it is
    nets: jnp.ndarray        # 0..1 how well fishers are kept in nets
    load: jnp.ndarray        # [S,E] units of each effect that could be used this week


def tools(w):
    """Quality counts only as far as the metal goes round: 5 kg a worker."""
    si, pr = w.sites, w.mats.props
    q = roles.tool_quality(pr) * w.mats.alive
    need = .005 * si.pop[:, None] * .5 + 1e-3
    cover = jnp.clip(si.stock / need, 0, 1)
    # best material first, the next one arms whoever is left
    o = jnp.argsort(-q, stable=True)
    c = cover[:, o]
    left = jnp.clip(1 - (jnp.cumsum(c, 1) - c), 0, 1)
    tool = (jnp.minimum(c, left) * q[o]).sum(1)
    hard = jnp.where((si.stock > .003) & (q > .08), pr[:, P["hardness"]], 1.).max(1)
    return jnp.clip(tool, 0, 1), hard


def worth_reaping(w, cell):
    """[S] bool. Ripe, or about to be lost to frost, or half grown beside people who go hungry."""
    c = w.life.crop[cell]
    return (w.life.farm[cell] > 0) & ((c > .75) | ((c > .25) & (w.sky.temp[cell] < 4)) | ((c > .4) & (w.sites.fed < .9)))


def sells(w):
    """[S,M] ww. What a tonne is worth at home, or to a linked neighbour less a fifth and the walk there and back."""
    si = w.sites
    t = jnp.clip(si.link, 0)
    walk = (2 * si.cost + .03) / LOAD_T
    there = jnp.where(((si.link >= 0) & si.alive[t])[..., None], .8 * si.value[t] - walk[..., None], 0.).max(1)
    return jnp.maximum(si.value, there)


def diggings(g, cell):
    """([S,5] the home cell and those beside it, [S,5] share of a week's digging left after the walk there and the carrying
    back: a camp two days out still pays, one a week out does not)."""
    around = jnp.concatenate([cell[:, None], g.nbr[cell]], 1)
    return around, jnp.concatenate([jnp.ones((cell.shape[0], 1)), jnp.exp(-g.dist[cell] / 20)], 1)


def melting(eff, temp):
    """[..., E] effects of machines whose charge gets `temp` [...] hot: a fire no hotter than an open one melts nothing that a pit in
    the ground would not. Whoever weighs machines must ask this, or a hundred lukewarm hearths pass for a foundry."""
    return eff * jnp.where(jnp.arange(K.N_EFFECTS) == E["smelt"], (temp > OPEN_FIRE)[..., None], True)


def at_food_machines(w, cell):
    """[S] people it takes to work the machines here that water fields and grind meal, as far as there is such work to do."""
    si, lib = w.sites, w.lib
    d = jnp.clip(si.machine, 0)
    cnt = jnp.where((si.machine >= 0) & lib.alive[d], si.count, 0.)
    wt = weights(w.water.speed[cell], w.sky.wind[cell], w.sky.temp[cell])
    can = melting(jnp.einsum("sp,skpe->ske", wt, lib.prof.effect[d]), jnp.einsum("sp,skp->sk", wt, lib.prof.temp[d]))
    can = can * cnt[..., None] * UNIT                                                                    # ww a week
    todo = gap(si.want, si.pop * si.alive) + si.output * UNIT
    used = jnp.clip(todo / jnp.maximum(can.sum(1), 1e-6), 0, 1)
    main = jnp.argmax(can, -1)
    food = (main == E["crush"]) | (main == E["lift"])
    return (lib.prof.crew[d] * cnt * food * jnp.take_along_axis(used, main, 1)).sum(1)


def sensible(w, g):
    """[S, jobs] Labour as it is really spent, whatever was ordered. Fellers beside a mountain of logs and miners digging
    what nobody wants drift to the workshops: nearly all of them once a week's work is worth under a tenth of a week.
    And people who went hungry or cold last week do not wait to be told: up to three quarters of those at other work go out
    for food or firewood, more of them the worse it was. Of the rest, up to half of those without a roof put one up, if there is
    anything to build it from."""
    si, lab, price = w.sites, w.sites.labour, sells(w)
    cell = jnp.clip(si.cell, 0)
    pay_wood = WOOD_T * price[:, K.WOOD]
    around, walk = diggings(g, cell)
    pay_ore = .5 * MINE_T * (price[:, K.N_LIVING:K.N_RAW] * ((w.land.ore[around] > 0) * walk[..., None]).max(1)).max(1)
    off = lambda pay: .97 * jnp.clip((.35 - pay) / .28, 0, 1)
    a, b = lab[:, J["wood"]] * off(pay_wood), lab[:, J["mine"]] * off(pay_ore)
    lab = lab.at[:, J["wood"]].add(-a).at[:, J["mine"]].add(-b).at[:, J["work"]].add(a + b)

    hungry, cold = jnp.clip(6 * (.97 - si.fed), 0, 1), jnp.clip(4 * (.93 - si.warm), 0, 1)
    other = jnp.array([J[j] for j in ("mine", "haul", "build", "work", "invent")])
    go = jnp.where(si.alive, .75 * jnp.maximum(hungry, cold), 0.)
    gone = (lab[:, other] * go[:, None]).sum(1)
    food = gone * hungry / jnp.maximum(hungry + cold, 1e-6)
    reap = .7 * worth_reaping(w, cell)
    # but whoever minds a pump on dry fields or a mill is bringing in food already
    stay = jnp.minimum(at_food_machines(w, cell), lab[:, J["work"]]) * go * hungry / jnp.maximum(hungry + cold, 1e-6)
    gone, food = gone - stay, food - stay
    lab = lab.at[:, other].multiply(1 - go[:, None]).at[:, J["work"]].add(stay)
    crafts = jnp.array([J[j] for j in ("mine", "haul", "work", "invent")])
    pop = jnp.maximum(si.pop, 1).astype(jnp.float32)
    walls = (si.stock * roles.building(w.mats.props) * w.mats.alive).sum(1)
    bare = jnp.where(si.alive, .5 * jnp.clip(1 - si.house / pop, 0, 1) * jnp.clip(walls / (.05 * pop), 0, 1), 0.)
    raising = (lab[:, crafts] * bare[:, None]).sum(1)
    lab = lab.at[:, crafts].multiply(1 - bare[:, None]).at[:, J["build"]].add(raising)
    return lab.at[:, J["farm"]].add(food * reap).at[:, J["forage"]].add(food * (1 - reap)).at[:, J["wood"]].add(gone - food)


def heat_loss(temp, cloth, housed):
    """[S] kW each person needs from a hearth. The colder it is the closer they sit, and every body gives off a tenth of a kilowatt."""
    chill = jnp.maximum(14 - 10 * cloth - temp, 0)
    return jnp.maximum(chill / (1 + chill / 35) * (.045 * housed + .13 * (1 - housed)) - BODY_KW, 0)


def clothes_save(w, cell, housed):
    """[S] ww a week that a full set of clothes saves one person. Nights and the weeks ahead are colder than this week's
    mean, so people judge the cold some way below it. Sunburn costs health, and a body mends 7% a week (as in `people`)."""
    night = w.sky.temp[cell] - 8
    wood = (heat_loss(night, 0., housed) - heat_loss(night, 1., housed)) * HEAT_GJ / HEARTH / 16 / WOOD_T
    burnt = .042 * w.sky.uv[cell] * (1 - .55 * w.life.forest[cell]) * .6 * .65
    return wood + burnt / .07 * .6


def ember_heat(energy, wind):
    """C in a small pot of glowing fuel that people blow on. Wood burns wet and smoky and gets no hotter than an open fire;
    what is left when the smoke is gone burns far hotter. A windy place helps."""
    return OPEN_FIRE * jnp.maximum(energy / 16, 1) ** .7 * (.97 + .15 * jnp.clip(wind / 15, 0, 1))


def embers(w, cell):
    """([S] hottest pot of embers people can blow up from what is in store, [S,M] t of each fuel it eats per tonne of charge).
    Nobody need know how to burn charcoal: every log fire leaves glowing embers of whatever this planet's wood chars to."""
    pr = w.mats.props
    char = materials.preview(w.mats, w.key, jnp.int32(K.WOOD), jnp.int32(-1), jnp.int32(0), jnp.float32(525.))
    gj = roles.fuel_gj(pr) * w.mats.alive * (pr[:, P["melt"]] > 100)
    glow = jnp.where(char.out > .05, roles.fuel_gj(char.props), 0.)
    gj, eats = gj.at[K.WOOD].max(glow), jnp.where(jnp.arange(K.N_MATS) == K.WOOD, 1 / jnp.clip(char.out, .05, 1), 1.) * EMBERS
    e = jnp.where(w.sites.stock > .02, gj, 0.)
    best = jnp.argmax(e, 1)
    return ember_heat(e.max(1), w.sky.wind[cell]), jax.nn.one_hot(best, K.N_MATS) * eats * (e.max(1) > 0)[:, None]


def melts(w, bk, known, price):
    """([S, heats from an open fire up] t of charge a week worth putting through a furnace that hot, the same: ww a tonne gains):
    of what people here know how to make by fire, the one most is to be had from, as far as it pays for the work. Nothing pays
    without end: as the product piles up its price falls, and the furnace goes cold."""
    pr = w.mats.props
    a, b = jnp.clip(bk.a, 0), jnp.clip(bk.b, 0)
    spare = w.sites.stock * jnp.where(roles.person_weeks(pr) > 20, .1, .5)
    def at(heat):
        gain, _, fa = recipes.edge(w, bk, jnp.full(known.shape[0], heat), price)
        fb = 1 - fa
        t = jnp.minimum(spare[:, a] / jnp.maximum(fa, 1e-3), jnp.where(fb > 1e-3, spare[:, b] / jnp.maximum(fb, 1e-3), 1e9))
        t = jnp.where(known & roles.by_fire(bk.proc) & (gain > 0), t * jnp.clip(gain / UNIT[E["smelt"]], 0, 1), 0.)
        k = jnp.argmax(t * gain, 1)[:, None]
        return jnp.take_along_axis(t, k, 1)[:, 0], jnp.maximum(jnp.take_along_axis(gain, k, 1)[:, 0], 0)
    return jax.vmap(at, out_axes=1)(jnp.asarray(recipes.HEATS[recipes.HEATS >= OPEN_FIRE]))


def crops(w, cell):
    """([S] share of the fields under grain, [S] under roots; the rest is fruit). Where the soil dries out for part of the year
    plants live on as hard seed; where it never does, roots and stems bear more, and fruit where it is warm as well. Told
    from how damp the soil has been over the last year or so, which `invent` remembers, and from the warmth of the seasons."""
    mem, damp = w.learn.invent, w.water.moist[cell]
    if "damp" in mem:
        damp = jnp.where(mem["uid"] == w.sites.uid, mem["damp"], damp)
    cal, temp = seasons.memory(w), w.sky.temp[cell]
    if cal is not None:
        on = seasons.known(cal)
        temp = jnp.where(on.any(1), jnp.where(on, cal, 0.).sum(1) / jnp.maximum(on.sum(1), 1), temp)
    soft = jnp.clip((damp - .45) / .3, 0, 1)
    fruit = .6 * jnp.clip((temp - 14) / 10, 0, 1)
    return 1 - soft, soft * (1 - fruit)


def diet(w, need):
    """[S] t of the fields' crop that will be eaten this week: what rots soonest goes first, and the staple makes up the rest."""
    pr = w.mats.props
    pw = roles.person_weeks(pr)
    have = w.sites.stock * pw
    first = have * (.05 + roles.spoil(pr, w.mats.src))
    eat = jnp.minimum(have, need[:, None] * first / jnp.maximum(first.sum(1, keepdims=True), 1e-9)).at[:, K.GRAIN].set(0.)
    return jnp.minimum(jnp.maximum(need - eat.sum(1), 0), have[:, K.GRAIN]) / jnp.maximum(pw[K.GRAIN], 1)


def fishing(w, g, cell):
    """[S] 0..1 share of the wild food within reach that swims."""
    around = jnp.concatenate([cell[:, None], g.nbr[cell]], 1)
    beasts, shore, river = wild_food(w, around)
    return (shore + river).sum(1) / jnp.maximum((beasts + shore + river).sum(1), 1e-3)


def wild_food(w, around):
    """[S,5] game, sea fish and river fish of the cells around, each as a share of the best country's plenty."""
    land = w.land.height[around] > 0
    shore = (~land & (w.land.height[around] > -400)) * (1 - .5 * w.sky.ice[around]) * .5      # there are fish under the ice
    river = (jnp.clip(jnp.log1p(w.water.flow[around]) / 6, 0, 1) * .3) * (1 - .6 * w.sky.ice[around]) * land
    return w.life.game[around] * land, shore, river


def look(w, cfg, g):
    si, S = w.sites, cfg.max_sites
    cell = jnp.where(si.alive, jnp.clip(si.cell, 0), 0)
    pop = jnp.where(si.alive, si.pop, 0).astype(jnp.float32)
    lab = si.labour * si.alive[:, None]
    here = segsum(pop, jnp.where(si.alive, cell, -1), cfg.n_cells, 1.)
    share = pop / jnp.maximum(here[cell], 1)
    temp = w.sky.temp[cell]
    dry = jnp.clip((.38 - w.water.moist[cell]) / .3, 0, 1)
    source = jnp.minimum(604.8 * w.water.flow[cell] * .3 * (1 - w.sky.ice[cell]) + 200 * w.water.lake[cell]
                         + 30 * w.water.moist[cell], 1e5)
    crop = w.life.crop[cell]
    ripe = worth_reaping(w, cell)
    crop_t = YIELD_T * (.2 + .8 * w.land.soil[cell]) * (1 - .6 * w.life.dirt[cell]) * crop
    around, _ = diggings(g, cell)
    rho = w.land.ore[around] / g.area[around][..., None]
    # ore near the surface goes first, so a worked-out or thin deposit is a deep one
    depth = jnp.exp(-rho / 1.5) * (rho > 0)
    miners = lab[:, J["mine"]]
    at = (rho * depth)[:, 0].sum(1) / jnp.maximum(rho[:, 0].sum(1), 1e-6)
    seep = miners * 1.5 * at * jnp.clip(w.water.moist[cell] + w.sky.rain[cell] / 60, 0, 1.5)
    tool, hard = tools(w)
    need = food_need(w)
    staple, (seed, root) = diet(w, need) * si.alive, crops(w, cell)
    # pressed and forged goods put a better edge on the same metal; the same press is busy with roots first
    shaped = jnp.clip((si.output[:, E["press"]] - staple * root) / (SHAPED * pop + 1e-3), 0, 1)
    tool = tool * (.75 + .25 * shaped)
    mult = .7 + 1.1 * tool
    field = jnp.minimum(w.life.farm[cell] * g.area[cell] * share, 1.4 * tillable(lab[:, J["farm"]], mult))

    fib = (si.stock * w.mats.props[:, P["fibrous"]] * (w.mats.props[:, P["food"]] < .02)
           * (w.mats.props[:, P["fibrous"]] > .5)).sum(1)
    twine = NET_T * lab[:, J["forage"]] * fishing(w, g, cell)                      # t a week that nets and lines take
    spun = jnp.clip((si.output[:, E["spin"]] + .1 * lab[:, J["work"]] / 300) / (THREAD_T * pop + twine + 1e-5), 0, 1)
    cloth = jnp.clip(fib / (CLOTH_T * pop + 1e-3), 0, 1) * (.5 + .5 * spun)
    housed = jnp.clip(si.house / jnp.maximum(pop, 1), 0, 1)
    heat_kw = pop * heat_loss(temp, cloth, housed)
    clothes = clothes_save(w, cell, housed)

    fuel_t = (heat_kw * HEAT_GJ / HEARTH + pop * COOK_GJ) / 16
    ahead = (si.stock * roles.fuel_gj(w.mats.props)).sum(1) / jnp.maximum(16 * fuel_t, 1e-6)      # weeks of firing in store
    logs = (fuel_t + .003 * pop) * jnp.clip(2 - ahead / 40, 0, 1)                  # no point sawing past a year and a half's worth
    mineral = jnp.arange(K.N_MATS) >= K.N_LIVING
    charge = (si.stock * mineral * (w.mats.props[:, P["melt"]] < 2600)).sum(1)
    load = jnp.stack([
        staple * seed + .04 * miners,
        logs + ripe * field * crop_t / 3,
        jnp.minimum(IRR_LIFT * field * dry * (temp > 6), source * 3) + seep,
        heat_kw * (1 + 4 * (1 - si.warm)),
        jnp.minimum(charge * .25, .06 * pop) * (1.6 - tool),
        .1 * (lab[:, J["haul"]] + .4 * lab[:, J["build"]] + .2 * lab[:, J["mine"]] + 10 * sat(si.traded.sum(1), 5)),
        SHAPED * pop * (1.5 - tool) + staple * root,
        # thread for what wears out, as far as clothes do any good here and there is fibre to spin; more than THREAD_T dresses
        # nobody better, however cold it is. Fishers want twine whatever the weather
        jnp.minimum(THREAD_T * pop * jnp.clip(clothes / .03, 0, 1) + twine, .02 * fib)], 1)
    bk, k = recipes.book(w), recipes.known(w)
    # a furnace is a sure thing where something people know how to make needs more than an open fire, else a gamble
    price = sells(w)
    more = recipes.edge(w, bk, jnp.full(S, 1e4), price)[0] - jnp.maximum(recipes.edge(w, bk, jnp.full(S, OPEN_FIRE), price)[0], 0)
    sure = (k & (more > 0) & roles.by_fire(bk.proc)).any(1)
    keen = jnp.where(si.head >= 0, w.ppl.temper[jnp.clip(si.head, 0), T["curious"]], 0.)
    t, metal = melts(w, bk, k, price)
    pays = jnp.minimum(t, .06 * pop[:, None]) * si.alive[:, None]
    load = load.at[:, E["smelt"]].set(jnp.where(sure, pays[:, -1], load[:, E["smelt"]] * (.35 + .35 * jnp.clip(keen, -1, 1))))
    return Now(cell, pop, need, temp, share, field, dry, source, ripe, crop_t, depth, seep, tool, hard, mult, heat_kw, clothes,
               bk, k, sure, pays, metal, *embers(w, cell), price, staple, seed, root, spun, load * si.alive[:, None])


def tillable(farmhands, mult):
    return farmhands * TILL_KM2 * (.6 + .4 * mult)


def hunger(si):
    return 1 + 2 * (1 - si.fed)


def gap(want, pop):
    """[S,E] ww per week still to be saved, read back from `want`."""
    return -jnp.log(1 - jnp.clip(want, 0, .98)) * pop[:, None] / 3


def new_want(w, n, out):
    """want = share of the community's working time that more of an effect would free (saturating), slowly
    averaged so that a summer's irrigation need is remembered in winter."""
    si = w.sites
    urgent = jnp.ones((si.pop.shape[0], K.N_EFFECTS))
    for e in ("crush", "lift", "cut"):
        urgent = urgent.at[:, E[e]].set(hunger(si))
    food = jnp.clip(n.staple * n.root / jnp.maximum(n.load[:, E["press"]], 1e-9), 0, 1)
    urgent = urgent.at[:, E["press"]].set(1 + (hunger(si) - 1) * food)
    save = jnp.maximum(n.load - out, 0) * UNIT * urgent
    target = 1 - jnp.exp(-3 * save / jnp.maximum(n.pop, 1)[:, None])
    want = si.want + (jnp.minimum(target, .98) - si.want) * jnp.where(target > si.want, .08, .14)
    return jnp.where(si.alive[:, None], jnp.clip(want, 0, 1), 0.)


def new_value(w, n, hot):
    """Worth of a tonne from need and scarcity. A charge inherits worth from what the site can make of it, so
    demand for tools walks back up the chain to the ore, one step per week."""
    si, m = w.sites, w.mats
    pr, pop, st = m.props, n.pop[:, None], si.stock
    pw, gj, q, fibre = roles.person_weeks(pr), roles.fuel_gj(pr), roles.tool_quality(pr), pr[:, P["fibrous"]]
    rot = roles.spoil(pr, m.src)
    weeks = (st * pw).sum(1, keepdims=True) / (pop + 1)
    v_food = .2 * pw / (1 + 6 * rot) * jnp.clip(22 / (weeks + 2), .05, 10)
    burn = (n.heat_kw * HEAT_GJ / HEARTH + n.pop * COOK_GJ)[:, None] + .02 * pop
    cold = jnp.clip((12 - n.temp) / 15, 0, 2)[:, None]
    v_fuel = gj / 16 * 1.6 * jnp.clip((14 + 10 * cold) / ((st * gj).sum(1, keepdims=True) / (burn + .01) + 2), .05, 8)
    need = .005 * pop + .005
    v_tool = 700 * jnp.maximum(q - .85 * n.tool[:, None], 0) * need / (need + st)
    # Cloth, walls and jars of whatever stuff serve the same need, so what is wanted is judged against all there is of the
    # kind. Twice what is needed is worth a fifth.
    enough = lambda serves, need: need ** 2 / (need ** 2 + (st * serves).sum(1, keepdims=True) ** 2 + 1e-9)
    woven, solid, jar = (fibre > .5) * fibre * (pw < 20), roles.building(pr), roles.jar(pr)
    # worth half a year of what it saves, more to those who were cold
    v_cloth = woven * (26 / CLOTH_T) * n.clothes[:, None] * (3 - 2 * si.warm[:, None]) * enough(woven, CLOTH_T * pop + .005)
    roomless = jnp.clip(1.15 - si.house[:, None] / (pop + 1), .05, 1)
    v_wall = 3 * solid * roomless * enough(solid, .15 * pop + .1)
    # jars are worth half a year of the food they keep from rot and vermin
    food_t = (st * (pr[:, P["food"]] > .02)).sum(1, keepdims=True)
    kept = .6 * (st * pw * jnp.minimum(rot, .02)).sum(1, keepdims=True) * .2 / (roles.JAR_T * food_t + .01)
    v_jar = jar * 26 * kept * enough(jar, roles.JAR_T * food_t + .01)
    # a lump of any stone or metal one has little of is worth having, to look at, to wear and to try things with
    trinket = .0005 * pop + .002
    v_odd = ODD * (jnp.arange(K.N_MATS) >= K.N_LIVING) * (pr[:, P["melt"]] > 100) * (gj <= 0) * trinket / (trinket + st)
    v = jnp.maximum(v_food, v_fuel) + v_tool + v_cloth + v_wall + v_jar + v_odd
    # derived demand through every recipe the site is hot enough to run
    _, out, part = recipes.edge(w, n.book, hot, n.sells)
    a, b = n.book.a, n.book.b
    gives = jnp.where(n.known & (out > 0), .6 * out * n.sells[:, K.N_RAW:], 0.)
    # a pinch of the right thing is worth much by the tonne, but not without end: its share is counted as a sixth at least
    worth = lambda other, share: jnp.maximum(gives - (1 - share) * jnp.where(other >= 0, si.value[:, jnp.clip(other, 0)], 0.),
                                                   0) / jnp.maximum(share, .16)
    via = jnp.zeros_like(v)
    via = via.at[:, jnp.where(a >= 0, a, K.N_MATS)].max(worth(b, part), mode="drop")
    via = via.at[:, jnp.where(b >= 0, b, K.N_MATS)].max(worth(a, 1 - part), mode="drop")
    half_year = 2 + .3 * pop                                  # t of charge a site could get through
    v = jnp.maximum(v, via * half_year / (half_year + st))
    v = jnp.where(m.alive & si.alive[:, None], jnp.clip(v, 0, 2000), 0.)
    return si.value + (v - si.value) * .15
