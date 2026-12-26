"""What each site faces this week, what a unit of every machine effect would save it, and what a tonne of
each material is worth there. Common currency: worker-weeks (ww), one person's work for a week."""
import jax.numpy as jnp

from ..core import config as K
from ..core.det import segsum
from ..core.names import E, J, P, T
from ..core.struct import struct
from ..people import food_need
from . import recipes, roles
from .util import sat

# physical constants of unaided human work
MILL_WW = 20.            # ww to grind a tonne of grain with a hand stone
WOOD_T = .6              # t of wood a feller brings in per week in thick forest
REAP_KM2 = .007          # km2 a farmhand reaps per week
TILL_KM2 = .02           # km2 a farmhand keeps under crops
YIELD_T = 40.            # t of grain per km2 on the best soil, full growth; warm wet places reap several times a year
MINE_T = .5              # t of ore a miner brings up per week from soft shallow rock
LIFT_MAN = .8            # thousand m3-metres of water one person raises per week
IRR_LIFT = 80.           # thousand m3-metres per km2 per week: 20 mm raised 4 m, as nature counts it
HEAT_GJ = .6048          # GJ in a kW sustained for a week
HEARTH = .35             # share of a fire's heat that stays in the room
COOK_GJ = .08            # GJ per person per week
BODY_KW = .1             # warmth a person gives off
OPEN_FIRE = 700.         # C, a pit fire anyone can make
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
    depth: jnp.ndarray       # [S,12] 0..1 how deep each ore now lies
    seep: jnp.ndarray        # thousand m3-metres per week that must be raised to keep the mine dry
    tool: jnp.ndarray        # 0..1 quality of the tools in hand
    hard: jnp.ndarray        # 0..10 hardest edge in the site's hands
    mult: jnp.ndarray        # labour multiplier from tools
    heat_kw: jnp.ndarray     # heat the homes lose at the temperature people want
    book: recipes.Book
    known: jnp.ndarray       # [S,R] bool, ways of making things remembered here
    sure: jnp.ndarray        # bool, something known here would pay in a fire hotter than an open one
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


def sensible(w):
    """[S, jobs] Labour as it is really spent, whatever was ordered. Fellers beside a mountain of logs and miners digging
    what nobody wants drift to the workshops: nearly all of them once a week's work is worth under a tenth of a week.
    And people who went hungry or cold last week do not wait to be told: up to three quarters of those at other work go out
    for food or firewood, more of them the worse it was."""
    si, lab = w.sites, w.sites.labour
    cell = jnp.clip(si.cell, 0)
    pay_wood = WOOD_T * si.value[:, K.WOOD]
    pay_ore = .5 * MINE_T * (si.value[:, K.N_LIVING:K.N_RAW] * (w.land.ore[cell] > 0)).max(1)
    off = lambda pay: .97 * jnp.clip((.35 - pay) / .28, 0, 1)
    a, b = lab[:, J["wood"]] * off(pay_wood), lab[:, J["mine"]] * off(pay_ore)
    lab = lab.at[:, J["wood"]].add(-a).at[:, J["mine"]].add(-b).at[:, J["work"]].add(a + b)

    hungry, cold = jnp.clip(6 * (.97 - si.fed), 0, 1), jnp.clip(4 * (.93 - si.warm), 0, 1)
    other = jnp.array([J[j] for j in ("mine", "haul", "build", "work", "invent")])
    go = jnp.where(si.alive, .75 * jnp.maximum(hungry, cold), 0.)
    gone = (lab[:, other] * go[:, None]).sum(1)
    food = gone * hungry / jnp.maximum(hungry + cold, 1e-6)
    reap = .7 * worth_reaping(w, cell)
    lab = lab.at[:, other].multiply(1 - go[:, None])
    return lab.at[:, J["farm"]].add(food * reap).at[:, J["forage"]].add(food * (1 - reap)).at[:, J["wood"]].add(gone - food)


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
    rho = w.land.ore[cell] / g.area[cell][:, None]
    # ore near the surface goes first, so a worked-out or thin deposit is a deep one
    depth = jnp.exp(-rho / 1.5) * (rho > 0)
    miners = lab[:, J["mine"]]
    at = (rho * depth).sum(1) / jnp.maximum(rho.sum(1), 1e-6)
    seep = miners * 1.5 * at * jnp.clip(w.water.moist[cell] + w.sky.rain[cell] / 60, 0, 1.5)
    tool, hard = tools(w)
    # pressed and forged goods put a better edge on the same metal
    shaped = jnp.clip(si.output[:, E["press"]] / (.002 * pop + 1e-3), 0, 1)
    tool = tool * (.75 + .25 * shaped)
    mult = .7 + 1.1 * tool
    field = jnp.minimum(w.life.farm[cell] * g.area[cell] * share, 1.4 * tillable(lab[:, J["farm"]], mult))

    fib = (si.stock * w.mats.props[:, P["fibrous"]] * (w.mats.props[:, P["food"]] < .02)
           * (w.mats.props[:, P["fibrous"]] > .5)).sum(1)
    spun = jnp.clip((si.output[:, E["spin"]] + .1 * lab[:, J["work"]] / 300) / (1e-4 * pop + 1e-5), 0, 1)
    cloth = jnp.clip(fib / (.006 * pop + 1e-3), 0, 1) * (.5 + .5 * spun)
    comfort = 14 - 10 * cloth
    housed = jnp.clip(si.house / jnp.maximum(pop, 1), 0, 1)
    # the colder it is the closer they sit, and every body gives off a tenth of a kilowatt
    chill = jnp.maximum(comfort - temp, 0)
    heat_kw = pop * jnp.maximum(chill / (1 + chill / 35) * (.045 * housed + .13 * (1 - housed)) - BODY_KW, 0)

    grain = pop / jnp.maximum(1000 * w.mats.props[K.GRAIN, P["food"]], 1)
    fuel_t = (heat_kw * HEAT_GJ / HEARTH + pop * COOK_GJ) / 16
    ahead = (si.stock * roles.fuel_gj(w.mats.props)).sum(1) / jnp.maximum(16 * fuel_t, 1e-6)      # weeks of firing in store
    logs = (fuel_t + .003 * pop) * jnp.clip(2 - ahead / 40, 0, 1)                  # no point sawing past a year and a half's worth
    mineral = jnp.arange(K.N_MATS) >= K.N_LIVING
    charge = (si.stock * mineral * (w.mats.props[:, P["melt"]] < 2600)).sum(1)
    load = jnp.stack([
        grain * (si.stock[:, K.GRAIN] > .01) + .04 * miners,
        logs + ripe * field * crop_t / 3,
        jnp.minimum(IRR_LIFT * field * dry * (temp > 6), source * 3) + seep,
        heat_kw * (1 + 4 * (1 - si.warm)),
        jnp.minimum(charge * .25, .06 * pop) * (1.6 - tool),
        .1 * (lab[:, J["haul"]] + .4 * lab[:, J["build"]] + .2 * lab[:, J["mine"]] + 10 * sat(si.traded.sum(1), 5)),
        .002 * pop * (1.5 - tool),
        1e-4 * pop * (1 + 2 * jnp.clip((10 - temp) / 20, 0, 1))], 1)
    bk, k = recipes.book(w), recipes.known(w)
    # a furnace is a sure thing where something people know how to make needs more than an open fire, else a gamble
    more = recipes.edge(w, bk, jnp.full(S, 1e4))[0] - jnp.maximum(recipes.edge(w, bk, jnp.full(S, OPEN_FIRE))[0], 0)
    sure = (k & (more > 0) & roles.by_fire(bk.proc)).any(1)
    keen = jnp.where(si.head >= 0, w.ppl.temper[jnp.clip(si.head, 0), T["curious"]], 0.)
    load = load.at[:, E["smelt"]].multiply(jnp.where(sure, 1., .35 + .35 * jnp.clip(keen, -1, 1)))
    return Now(cell, pop, food_need(w), temp, share, field, dry, source, ripe, crop_t, depth, seep, tool, hard, mult, heat_kw,
               bk, k, sure, load * si.alive[:, None])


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
    v_cloth = 150 * (fibre > .5) * fibre * need / (need + st) * (1 + cold) * (pw < 20)
    roomless = jnp.clip(1.15 - si.house[:, None] / (pop + 1), .05, 1)
    v_wall = 3 * roles.building(pr) * roomless * .1 * pop / (.1 * pop + st + .1)
    v_tight = 8 * jnp.clip(pr[:, P["tight"]], 0, 1) * q * need / (need + st)
    v = jnp.maximum(v_food, v_fuel) + v_tool + v_cloth + v_wall + v_tight
    # derived demand through every recipe the site is hot enough to run
    _, out, part = recipes.edge(w, n.book, hot)
    a, b = n.book.a, n.book.b
    gives = jnp.where(n.known & (out > 0), .6 * out * si.value[:, K.N_RAW:], 0.)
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
