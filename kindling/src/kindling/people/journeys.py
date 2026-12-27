"""Moving: single households along links, and bands that follow a pathfinder to new ground."""
import jax
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.det import segcount, segsum
from ..core.names import P, T
from . import graves as G
from .bodies import age_years, kill
from .seasons import AHEAD, fade, outlook
from .tools import hue_dist, hue_mean, locate, seg_best, seg_mean

SCOUTED = 72          # spots a band hears about or sees before choosing
CARRY_T = .06         # tonnes one walker brings along, animals and sledges included
MAX_DEPARTURES = 256  # bands on the move in one week, planet-wide; the rest set out the week after
# Worker-weeks a unit of each machine effect saves: economy.needs.UNIT, written out because economy imports people.
SAVES = np.array([20, 1.6, 2, .16, 2, 10, 10, 300], np.float32)
FIELD_KM2 = .006      # km2 of tilled land that feeds one person on fair soil
BARREN = .25           # livability under which a land hardly feeds the people on it: they live from hand to mouth or from their stores
LAST_IN_LINE = .6     # what a newcomer gets of a place's roofs, fields and stores, against those who made them
RUIN_WEEKS = 40 * K.STEPS_PER_YEAR


def is_land(w):
    """Dry cells; everything if the planet has not been made yet."""
    dry = (w.land.height > 0) & (w.water.lake < .5)
    return dry | ~dry.any()


def ground(w, g):
    """[C] each: what a walker judges a place by, as it is this week, apart from the warmth."""
    moist = jnp.clip(w.water.moist, 0, 1) * jnp.clip(1.3 - w.water.moist, 0, 1) * 2
    land = is_land(w)
    sea = (w.land.height <= 0) & land.any()
    shore = sea[g.nbr].any(1)
    river = jnp.clip(jnp.log10(1 + jnp.maximum(w.water.flow, 0)) / 2, 0, 1)
    wet = jnp.clip(river + .6 * shore + w.water.lake.clip(0, 1) + .25 * moist, 0, 1)
    wild = .55 * w.life.game + .15 * shore + .15 * river
    cover = .7 * w.life.forest + .3 * jnp.clip((w.land.height - w.land.height[g.nbr].min(1)) / 400, 0, 1)
    harm = .5 * w.sky.ash + .5 * w.life.dirt + .45 * w.sky.uv * (1 - .55 * w.life.forest) \
        + .5 * jnp.clip((w.land.height - 2200) / 1800, 0, 1) + .2 * w.sky.snow.clip(0, 200) / 200
    logs = .5 * w.life.forest / (w.life.forest + .15)              # half the cold can be burned away where wood is at hand
    return dict(wild=wild, till=.6 * w.land.soil * moist, wet=wet, cover=cover, harm=harm, land=land, logs=logs, temp=w.sky.temp)


def at_warmth(q, temp):
    """0..1 what ground `q` is worth to live on at a temperature."""
    growing = jnp.exp(-((temp - 19) / 13)**2)
    ease = jnp.exp(-(jnp.maximum(jnp.abs(temp - 17) - 6, 0) / 17)**2)
    ease = jnp.where(temp < 17, ease + (1 - ease) * q["logs"], ease)
    food = q["wild"] + q["till"] * (.2 + .8 * growing)
    return jnp.clip((.15 + food) * (.3 + .7 * q["wet"]) * (.25 + .75 * ease) + .15 * q["cover"] * ease - .5 * q["harm"], 0, 1) * q["land"]


def livability(w, g):
    """[C] 0..1, this week. Mostly the cell itself, partly the land around it."""
    q = ground(w, g)
    v = at_warmth(q, q["temp"])
    return jnp.where(q["land"], .6 * v + .4 * v[g.nbr].mean(1), 0.)


def prospect(q, g, cell, shift):
    """[..., 6] livability of cells [...] in the times to come (AHEAD), if it gets `shift` [..., 6] C warmer."""
    c = jnp.concatenate([cell[..., None], jnp.asarray(g.nbr)[cell]], -1)
    near = {k: x[c][..., None] for k, x in q.items()}
    v = at_warmth(near, near["temp"] + shift[..., None, :])
    return jnp.where(q["land"][cell][..., None], .6 * v[..., 0, :] + .4 * v[..., 1:, :].mean(-2), 0.)


def ore_lure(w, cell=...):
    """How strongly the stones at these cells (all by default) catch the eye, 0..1."""
    return jnp.clip(jnp.log1p(jnp.maximum(w.land.ore[cell], 0).sum(-1)) / 8, 0, 1)


def crowding(w, g):
    """[C] people living in and around each cell, in camps of sixty."""
    C = g.lat.shape[0]
    n = segsum(w.sites.pop, jnp.where(w.sites.alive, w.sites.cell, -1), C)
    return (n + .5 * n[g.nbr].sum(1)) / 60


def comfort(w):
    """People who can live side by side before it grates. More when somebody organises them."""
    st, p = w.sites, w.ppl
    h = jnp.clip(st.head, 0)
    return 40 + jnp.where((st.head >= 0) & p.alive[h], .45 * p.rank[h].clip(0), 0.) + .15 * st.house.clip(0, 600)


def store_weeks(w):
    """[S] weeks of food in store."""
    return (w.sites.stock * w.mats.props[:, P["food"]]).sum(1) * 1000 / jnp.maximum(w.sites.pop, 1)


def dread(w):
    """[S] 0..1: people already eating less than they need, with nothing left in store, know what comes next."""
    return jnp.clip(1.5 * (1 - w.sites.fed), 0, 1) * jnp.clip(1 - store_weeks(w) / 3, 0, 1)


def holdings(w, g, book):
    """[S] what a household has here and could not carry away, 0..1.6: a roof, cleared fields, machines that do part of
    its work, and stores beyond what fits on its back. Newcomers elsewhere start without it. Worth little where people starve."""
    st, c = w.sites, jnp.clip(w.sites.cell, 0)
    n = jnp.maximum(st.pop, 1).astype(jnp.float32)
    roof = jnp.clip(st.house / n, 0, 1)
    fields = jnp.clip(w.life.farm[c] * jnp.asarray(g.area)[c] / (FIELD_KM2 * n), 0, 1) * w.land.soil[c]
    eased = 1 - jnp.exp(-3 * (st.output * jnp.asarray(SAVES)).sum(1).clip(0) / n)
    weeks = store_weeks(w)
    return jnp.where(st.alive, (.4 * roof + .5 * fields + .5 * eased + .2 * weeks / (weeks + 20)) * plenty(st, book)**2, 0.)


def own_share(w):
    """[Q] how much of the household's roof, field and tools is one's own: the young have little to leave behind."""
    return .25 + .75 * jnp.clip((age_years(w) - 16) / 19, 0, 1)


def bleak(w, g):
    """[S] 0..1: how much worse than this week the times look for which no food is laid in, to those who know the seasons here,
    and how far they fall short of a land that feeds its people. Hunger and cold are felt when they come: this is what is seen
    coming while there is still something to eat on the road."""
    q, c = ground(w, g), jnp.clip(w.sites.cell, 0)
    shift = outlook(w)
    soon = prospect(q, g, c, shift)
    lean = (prospect(q, g, c, shift * 0) - soon).clip(0) + (BARREN - soon).clip(0)
    uncovered = jnp.clip(.5 + (jnp.array(AHEAD) - store_weeks(w)[:, None]) / 26, 0, 1)
    return jnp.where(w.sites.alive, (lean * uncovered).mean(-1), 0.)


def table(fed):
    """What a place's food is worth to those who eat there. Going a fifth short is misery; half rations kill within months."""
    return 1.7 - 4.5 * (1 - fed)


def plenty(st, book):
    """[S] 0..1 how well a place has fed its people, lately and just now."""
    return jnp.clip(.5 * book[:, G.FED] + .5 * st.fed, 0, 1)


def hunger_push(w, book):
    """[S] how hard hunger, felt and foreseen, drives people out."""
    return 2.5 * jnp.clip(1.1 - .45 * book[:, G.FED] - .65 * w.sites.fed + .6 * dread(w), 0, 1.2)


def restlessness(w, book, held, gloom=0.):
    """[Q] how badly each person wants to be somewhere else; [S] crowding. `held` from `holdings`, `gloom` from `bleak`."""
    p, st = w.ppl, w.sites
    s = jnp.clip(p.site, 0)
    cold = jnp.clip(1 - book[:, G.WARM], 0, 1)
    crowd = jnp.clip(jnp.log2(jnp.maximum(st.pop, 1) / comfort(w)), -1, 2)
    ld = jnp.clip(p.leader, 0)
    bossed = (p.leader >= 0) & p.alive[ld]
    yoke = jnp.where(bossed, (1 - p.trust) * (.7 + .5 * p.temper[ld, T["harsh"]] + .3 * p.temper[ld, T["greedy"]]), 0.)
    sick = w.life.plague
    # The bold who count for little in a big place would rather count for something in a small one.
    big = jnp.clip(jnp.log2(jnp.maximum(st.pop, 1) / 40), 0, 3)[s]
    ambition = .3 * p.temper[:, T["bold"]].clip(0) * big / (1 + .1 * p.rank.clip(0))
    # A place becomes home over a good part of a life, and nobody has lived here longer than they or it have been.
    years = jnp.minimum(age_years(w), ((w.step - st.founded) / K.STEPS_PER_YEAR)[s])
    pull = .35 * (1 - jnp.exp(-years / 15)) + .35 * held[s] * own_share(w) + .35 * jnp.where(bossed, p.trust, .5) * (1 + p.temper[:, T["loyal"]]) \
        + .12 * jnp.log1p(p.rank.clip(0).astype(jnp.float32)) + .3 * jnp.clip((age_years(w) - 45) / 25, 0, 1)
    push = (hunger_push(w, book) + GLOOM * gloom + .7 * cold + .6 * crowd.clip(0) + .5 * sick)[s] + .6 * yoke + ambition \
        + .3 * p.temper[:, T["wander"]] + .15 * p.temper[:, T["curious"]]
    return push - pull, crowd


GLOOM = 3.2           # what a livable year ahead is worth beside the other reasons to stay or go, as in `_depart`
THINK = .045          # chance per week that somebody seriously weighs up moving to a neighbouring site
INERTIA = .55         # how much better elsewhere must look before the bother of moving is worth it


# ---------------------------------------------------------------- households along links

def along_links(w, key, mum_row, book, want, held, gloom=0.):
    """A few grown people a week weigh each linked site against home; children go where their mother goes. They take what
    they can carry; roof, field and place in the queue for the machines stay behind."""
    p, st, S = w.ppl, w.sites, w.sites.alive.shape[0]
    Q = p.alive.shape[0]
    k1, k2, k3 = jax.random.split(key, 3)
    grown = p.alive & (age_years(w) >= 15)
    n = jnp.maximum(st.pop, 1)
    seg = jnp.where(p.alive, p.site, -1)
    hue = hue_mean(p.folk, seg, S, p.alive)
    adults = segcount(p.site, S, grown)
    crowd = jnp.clip(jnp.log2(n / comfort(w)), 0, 2)
    wealth = jnp.log1p((st.stock * jnp.clip(st.value, 0, 100)).sum(1) / n)
    lonely = jnp.clip(1 - st.pop / 16, 0, 1)
    know = jnp.log1p(seg_mean(jax.lax.population_count(p.know).sum(1).astype(jnp.float32), seg, S, st.pop))
    good = table(book[:, G.FED]) + .6 * book[:, G.WARM] - .5 * crowd - w.life.plague - lonely - GLOOM * gloom

    r = jnp.nonzero(grown & (jax.random.uniform(k1, (Q,)) < THINK), size=max(64, Q // 12), fill_value=Q)[0]
    some, r = r < Q, jnp.minimum(r, Q - 1)
    s = jnp.clip(p.site[r], 0)
    t = st.link[s]                                               # [R, LINKS]
    ok = some[:, None] & (t >= 0) & st.alive[jnp.clip(t, 0)]
    t0 = jnp.clip(t, 0)
    trait = lambda name: p.temper[r, T[name], None]
    kin = hue_dist(p.folk[r][:, None], hue[t0]) - hue_dist(p.folk[r], hue[s])[:, None]
    boss_there = (p.leader[r] >= 0)[:, None] & (p.site[jnp.clip(p.leader[r], 0)][:, None] == t0)
    gain = good[t0] - good[s][:, None] + LAST_IN_LINE * held[t0] - (held[s] * own_share(w)[r])[:, None] + .4 * boss_there * p.trust[r][:, None] \
        + .25 * (1 + trait("greedy")) * (LAST_IN_LINE * wealth[t0] - wealth[s][:, None]) \
        + .25 * (1 + trait("curious")) * (know[t0] - know[s][:, None]) - (.8 + .4 * trait("loyal")) * kin \
        - .22 * jnp.clip(st.cost[s], 0, 20) * (1 - .4 * trait("wander"))
    # Travellers' tales decide which place is thought of, not whether it is better: were the luckiest of six tales counted
    # as gain, people would wander for ever between equal places.
    tale = .3 * jax.random.gumbel(k2, t.shape)
    pick = jnp.argmax(jnp.where(ok, gain + tale, -jnp.inf), 1)[:, None]
    drive = jnp.take_along_axis(jnp.where(ok, gain, -jnp.inf), pick, 1)[:, 0] + .6 * want[r] + .6 * lonely[s]
    go = jax.random.uniform(k3, r.shape) < jnp.clip(drive - INERTIA, 0, 1.5) / 1.5
    to = jnp.full(Q + 1, -1, jnp.int32).at[jnp.where(some & go, r, Q)].set(
        jnp.take_along_axis(t, pick, 1)[:, 0], mode="drop")[:Q]
    m = jnp.clip(mum_row, 0)
    child = p.alive & ~grown & (mum_row >= 0) & (p.site[m] == p.site)
    to = jnp.where(child, to[m], to)
    # Children left with no adult at all are taken in by the nearest neighbours who have some.
    near = jnp.where((st.link >= 0) & (adults[jnp.clip(st.link, 0)] > 0), st.cost, jnp.inf)
    kind = jnp.where((adults == 0) & jnp.isfinite(near.min(1)), st.link[jnp.arange(S), jnp.argmin(near, 1)], -1)
    to = jnp.where(p.alive & (adults[jnp.clip(p.site, 0)] == 0), kind[jnp.clip(p.site, 0)], to)
    goes = p.alive & (to >= 0) & (to != p.site)
    # Bundles: a fair share of the stores as far as a back will bear it. Counted by road, so that all of it arrives.
    fair = st.stock / n[:, None]
    fair = fair * jnp.minimum(1, CARRY_T / jnp.maximum(fair.sum(1), 1e-6))[:, None]
    road = jnp.argmax((st.link[jnp.clip(p.site, 0)] == to[:, None]) & goes[:, None], 1)
    out = segcount(jnp.where(goes, p.site * K.LINKS + road, -1), S * K.LINKS).reshape(S, K.LINKS)

    def carry(stock):
        packs = jnp.floor(fair[:, None] * out[..., None] / 1e-4) * 1e-4
        return (stock - packs.sum(1)).clip(0) + sum(segsum_rows(packs[:, k], jnp.where(out[:, k] > 0, st.link[:, k], -1), S) for k in range(K.LINKS))
    stock = jax.lax.cond(goes.any(), carry, lambda x: x, st.stock)
    return w.replace(ppl=p.replace(site=jnp.where(goes, to, p.site).astype(jnp.int32)), sites=st.replace(stock=stock))


# ---------------------------------------------------------------- bands

def fresh_rows(w, S, rows, cells, n, stock, step, ruin=None):
    """Clean site rows for newcomers. rows == S are ignored. `ruin` [B] marks rows that keep their old machines."""
    st, B = w.sites, rows.shape[0]
    put = lambda old, new: old.at[rows].set(jnp.broadcast_to(new, (B, *old.shape[1:])).astype(old.dtype), mode="drop")
    r0 = jnp.clip(rows, 0, S - 1)
    ruin = jnp.zeros(B, bool) if ruin is None else ruin
    keep = lambda old, new: jnp.where(ruin.reshape((B,) + (1,) * (old.ndim - 1)), old[r0], new)
    ok = rows < S
    uids = w.next_site_uid + jnp.cumsum(ok) - 1
    nf = n.astype(jnp.float32)
    # Roads to whoever held these rows before lead nowhere now.
    stale = (st.link >= 0) & jnp.zeros(S + 1, bool).at[rows].set(True).at[S].set(False)[st.link]
    st = st.replace(link=jnp.where(stale, -1, st.link), path=jnp.where(stale[..., None], -1, st.path),
                    traded=jnp.where(stale, 0., st.traded))
    st = st.replace(
        alive=put(st.alive, True), cell=put(st.cell, cells), uid=put(st.uid, uids), founded=put(st.founded, step),
        pop=put(st.pop, n), head=put(st.head, -1), stock=put(st.stock, stock), house=put(st.house, .4 * nf),
        warm=put(st.warm, .75), fed=put(st.fed, .9), labour=put(st.labour, 0.), machine=put(st.machine, keep(st.machine, -1)),
        count=put(st.count, keep(st.count, 0.)), wear=put(st.wear, keep(st.wear, 0.)), output=put(st.output, 0.),
        want=put(st.want, 0.), value=put(st.value, 0.), link=put(st.link, -1), cost=put(st.cost, 0.),
        path=put(st.path, -1), traded=put(st.traded, 0.))
    return w.replace(sites=st, next_site_uid=(w.next_site_uid + ok.sum()).astype(jnp.int32),
                     life=w.life.replace(plague=put(w.life.plague, 0.)))


def _walk(xyz, start, bearing, km):
    """Points `km` along great circles from `start` [B,3]."""
    p = xyz[start][:, None]
    pole = jnp.where(jnp.abs(p[..., 2:]) > .9, jnp.array([1., 0, 0]), jnp.array([0., 0, 1]))
    e = jnp.cross(jnp.broadcast_to(pole, p.shape), p)
    e = e / jnp.linalg.norm(e, axis=-1, keepdims=True)
    d = jnp.cos(bearing)[..., None] * e + jnp.sin(bearing)[..., None] * jnp.cross(p, e)
    ang = km / K.RADIUS_KM
    return lambda f: jnp.cos(ang * f)[..., None] * p + jnp.sin(ang * f)[..., None] * d


_LEGS = (.12, .25, .38, .5, .62, .75, .88)


def _unit(x):
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def _depart(w, cfg, g, key, book, lead_row, mum_row, want, held, gloom):
    """Move the bands of the pathfinders in lead_row [B] (-1 none). Returns (w, book, founded info)."""
    p, st = w.ppl, w.sites
    S, Q, B = cfg.max_sites, cfg.max_people, lead_row.shape[0]
    kj, kw, kd, kv, ks = jax.random.split(key, 5)
    on = lead_row >= 0
    L = jnp.clip(lead_row, 0)
    base = jnp.where(on, p.site[L], S)
    h0 = jnp.clip(base, 0, S - 1)
    of_site = jnp.full(S + 1, -1, jnp.int32).at[base].set(jnp.arange(B, dtype=jnp.int32), mode="drop").at[S].set(-1)
    b = jnp.where(p.alive, of_site[jnp.clip(p.site, 0)], -1)      # band each person might join
    b0 = jnp.clip(b, 0)
    boss = L[b0]
    a = age_years(w)

    # Who comes along: the discontented, followers and family of the pathfinder, people like them.
    tie = 1.2 * (p.leader == boss) + .5 * ((p.leader == p.leader[boss]) & (p.leader >= 0)) \
        + 1.5 * ((p.mum == p.uid[boss]) | (p.uid == p.mum[boss]) | ((p.mum == p.mum[boss]) & (p.mum >= 0))) \
        - 1.2 * hue_dist(p.folk, p.folk[boss]) + .25 * p.temper[boss, T["bold"]] + .1 * jnp.log1p(p.fame[boss].clip(0))
    me = jnp.arange(Q) == boss
    mood = tie + .45 * jax.random.gumbel(kj, (Q,))
    young = a < 15
    m = jnp.clip(mum_row, 0)
    with_mum = (mum_row >= 0) & (p.site[m] == p.site)

    def gather(keen):
        """Children go where their mother goes, and nobody walks off and leaves only children behind."""
        keen = (b >= 0) & (me | keen)
        join = jnp.where(young & with_mum, keen[m] & (b >= 0), keen)
        return join, segcount(b, B, join), segcount(b, B, (a >= 15) & ~join) == 0
    pop = st.pop[h0]
    join, n, all_ = gather(want + mood > .55)
    # A camp whose people mostly want to go, or that is starving together, goes as one.
    whole = on & ((n > .7 * pop) | all_ | (book[h0, G.FED] < .5) & (n > .35 * pop))
    join = join | ((b >= 0) & whole[b0])
    # Where that would help nobody, those who would follow the pathfinder anywhere may still go, and leave more for the rest.
    party, _, all_ = gather(mood > .55)
    party = party | ((b >= 0) & all_[b0])

    # What they scouted.
    bold, cur, wan = (p.temper[L, T[x]] for x in ("bold", "curious", "wander"))
    reach = jnp.clip(42 * (1 + .4 * wan + .3 * bold) * jnp.exp(.55 * jax.random.normal(kw, (B,))), 22, 260)
    k1, k2, k3 = jax.random.split(kd, 3)
    # Who sees hard times coming has also asked further afield, and is ready to walk for weeks.
    afar = jnp.clip(reach * (1 + 8 * gloom[h0].clip(0, .25)), 22, 260)
    km = jnp.where(jnp.arange(SCOUTED) % 3 > 0, reach[:, None], afar[:, None]) * jnp.sqrt(jax.random.uniform(k1, (B, SCOUTED), minval=.02))
    at = _walk(jnp.asarray(g.xyz), jnp.clip(st.cell[h0], 0), 2 * jnp.pi * jax.random.uniform(k2, (B, SCOUTED)), km)
    cell = locate(at(1.0), cfg.n_face)
    land = is_land(w)
    open_sea = ~land & (w.sky.ice < .7)
    sea_km = km * jnp.mean(jnp.stack([open_sea[locate(at(f), cfg.n_face)] for f in _LEGS]).astype(jnp.float32), 0)
    sail = 14 + 40 * jnp.clip(.3 + bold + .5 * cur, 0, 2)
    dens, look = crowding(w, g), ground(w, g)
    # Everyone reckons with the seasons they know: if winter is coming here it is coming to the next valley too, milder towards the sun.
    lat, c0 = jnp.asarray(g.lat), jnp.clip(st.cell[h0], 0)
    shift = outlook(w)[h0]
    live = prospect(look, g, cell, shift[:, None] * fade(lat[cell], lat[c0][:, None])[..., None]).mean(-1)
    lived = segcount(jnp.where(st.alive, st.cell, -1), cfg.n_cells) > 0
    toil = km / 90 + sea_km / 45
    # Land that looks the same will leave the same mouths as hungry as they are now, and as crowded. It is a few leaving
    # many who are better off.
    fed_here = plenty(st, book)[h0]**2
    tales, live_ = .2 * jax.random.gumbel(k3, live.shape), 3.2 * live
    lure = .5 * (1 + cur).clip(0)
    open_ = land[cell] & ~lived[cell] & (sea_km <= sail[:, None]) & (live > .06)
    empty_packs = jnp.clip(1.5 - store_weeks(w)[h0] / 2, 0, 1)

    # Joining people who already live somewhere near.
    xyz = jnp.asarray(g.xyz)
    gap = jnp.arccos(jnp.clip(xyz[c0] @ xyz[jnp.clip(st.cell, 0)].T, -1, 1)) * K.RADIUS_KM
    hue = hue_mean(p.folk, p.site, S, p.alive)
    crowd = jnp.log2(jnp.maximum(st.pop, 1) / comfort(w)).clip(-1, 3)
    at_hand = st.alive[None] & (jnp.arange(S)[None] != base[:, None]) & (gap < 1.2 * afar[:, None])
    welcome = LAST_IN_LINE * held[None] - 1.3 * hue_dist(p.folk[L][:, None], hue[None]) - gap / 70 - w.life.plague[None] - .35 - GLOOM * gloom[None]

    # As rows run out, only bigger bands strike out on their own (the only effect of the size limit).
    used = st.alive.mean()
    least = 12 + 36 * jnp.clip((used - .6) / .4, 0, 1)**2
    stake = held[h0] * own_share(w)[L]
    here = 3.2 * prospect(look, g, c0, shift).mean(-1) * fed_here - .45 * dens[c0] + lure * ore_lure(w, c0) + stake
    eats = plenty(st, book)
    home = table(eats[h0]) - .55 * crowd[h0] - w.life.plague[h0] - GLOOM * gloom[h0] + stake

    def weigh(join, whole):
        """What these people would gain by the best new spot and by the best hosts, and whether either is worth going for."""
        n = segcount(b, B, join)
        grown = segcount(b, B, join & (a >= 14))
        hope = 1 - (1 - fed_here) * n / jnp.maximum(pop, 1)
        new = live_ * hope[:, None] - .45 * (dens[cell] + n[:, None] / 60) + lure[:, None] * ore_lure(w, cell) - toil
        new = jnp.where(open_, new, -jnp.inf)
        # What each spot is really like shows on arrival; the tales only decide which one they set out for.
        far = jnp.argmax(new + tales, 1)
        pick = lambda x: jnp.take_along_axis(x, far[:, None], 1)[:, 0]
        # A band of the starving with empty packs does not live through its first weeks in an empty valley; it goes begging.
        fit = segsum(jnp.where(join, p.health, 0.), b, B) / jnp.maximum(n, 1)
        v_new = pick(new) - 5 * jnp.clip(.7 - fit, 0, 1) * empty_packs

        # The hosts' table is what it will be with this many more at it, who found no more at home. Else a hungry crowd falls on
        # one small village after another.
        mouths = n[:, None] / jnp.maximum(n[:, None] + st.pop[None], 1)
        full = jnp.log2(jnp.maximum(st.pop[None] + n[:, None], 1) / comfort(w)[None]).clip(-1, 3)
        shared = eats[None] * (1 - mouths) + jnp.minimum(eats[None], eats[h0][:, None]) * mouths
        other = jnp.where(at_hand, table(shared) - .55 * full + welcome, -jnp.inf)
        # Of the four most inviting, what lies between? Water is as hard to cross to a friend as to a wilderness.
        v4, h4 = jax.lax.top_k(other, min(4, S))
        here_ = xyz[c0][:, None]
        there = xyz[jnp.clip(st.cell[h4], 0)]
        way = jnp.stack([open_sea[locate(_unit(here_ * (1 - f) + there * f), cfg.n_face)] for f in _LEGS])
        gap4 = jnp.take_along_axis(gap, h4, 1)
        sea4 = gap4 * jnp.mean(way.astype(jnp.float32), 0)
        v4 = jnp.where(sea4 <= sail[:, None], v4 - sea4 / 45, -jnp.inf)
        best4 = jnp.argmax(v4, 1)
        pick4 = lambda x: jnp.take_along_axis(x, best4[:, None], 1)[:, 0]
        v_old = pick4(v4)

        # What a band takes along with it is no reason to prefer the unknown: its hunger, weighed above in what both places
        # would put on the table, and its own crowd. Else it moves on every few weeks from one valley to the next just like it.
        comes_too = hunger_push(w, book)[h0] + GLOOM * gloom[h0] + .6 * jnp.minimum(crowd[h0], jnp.log2(jnp.maximum(n, 1) / 40)).clip(0, 2)
        found = on & jnp.isfinite(v_new) & (grown >= 4) & ((n >= least) | whole) & (v_new >= v_old) & (v_new > here - 1.5 * (want[L] - comes_too).clip(0))
        merge = on & jnp.isfinite(v_old) & (v_old > home - (want[L] - comes_too).clip(0)) & (whole | (n >= 3))
        return dict(whole=whole, n=n, target=pick(cell), found=found, merge=merge, host=pick4(h4).astype(jnp.int32), km=pick(km), sea=pick(sea_km),
                    old_km=pick4(gap4), old_sea=pick4(sea4))
    one, two = weigh(join, whole), weigh(party, whole & all_)
    split = whole & ~(one["found"] | one["merge"])
    join = jnp.where(split[b0], party, join)
    o = {k: jnp.where(split, two[k], one[k]) for k in one}
    n, target, host, v_km, v_sea = o["n"], o["target"], o["host"], o["km"], o["sea"]
    first = jnp.argmax((target[:, None] == target[None]) & o["found"][None], 1) == jnp.arange(B)
    found = o["found"] & first

    # Rows: an abandoned site on that very cell is refound with what still stands there.
    ruined = ~st.alive[None] & (st.cell[None] == target[:, None]) & (st.uid[None] >= 0) \
        & (w.step - book[:, G.LEFT][None] < RUIN_WEEKS)
    ruin = found & ruined.any(1)
    row_r = jnp.argmax(jnp.where(ruined, book[:, G.LEFT][None], -jnp.inf), 1)      # the latest, if several fell there
    kept = jnp.zeros(S + 1, bool).at[jnp.where(ruin, row_r, S)].set(True)[:S]
    # Never-used rows first, then the oldest ruins, so recent ones keep their walls and machines to be found.
    empty = ~st.alive & ~kept
    _, free = jax.lax.top_k(jnp.where(empty, w.step - book[:, G.LEFT], -1.), B)
    free = jnp.where(empty[free], free, S)
    row_n = free[jnp.clip(jnp.cumsum(found & ~ruin) - 1, 0, B - 1)]
    row = jnp.where(ruin, row_r, row_n)
    found = found & (row < S)
    ruin = ruin & found
    merge = o["merge"] & ~found
    go = found | merge
    dest = jnp.where(found, row, host).astype(jnp.int32)
    v_km, v_sea = jnp.where(found, v_km, o["old_km"]), jnp.where(found, v_sea, o["old_sea"])

    sick = .7 * w.life.plague[h0]
    # Baggage: a fair share, as much as they can carry; food first.
    share = n / jnp.maximum(pop, 1)
    fair = st.stock[h0] * share[:, None]
    eat = fair * (w.mats.props[:, P["food"]] > 0)
    room = CARRY_T * n
    eat = eat * jnp.minimum(1, room / jnp.maximum(eat.sum(1), 1e-6))[:, None]
    rest = fair * (w.mats.props[:, P["food"]] <= 0)
    rest = rest * jnp.minimum(1, (room - eat.sum(1)).clip(0) / jnp.maximum(rest.sum(1), 1e-6))[:, None]
    bag = jnp.where(go[:, None], eat + rest, 0.)
    stock = (st.stock - segsum_rows(bag, h0, S)).clip(0)

    # Old machines still standing, unless the design has since been forgotten and its slot reused.
    r0 = jnp.clip(row, 0, S - 1)
    idle = (w.step - book[r0, G.LEFT]).clip(0) / RUIN_WEEKS
    d = st.machine[r0]
    good = (d >= 0) & w.lib.alive[jnp.clip(d, 0)] & (w.lib.step[jnp.clip(d, 0)] <= book[r0, G.LEFT][:, None])
    fix = lambda old, new: old.at[jnp.where(ruin, row, S)].set(new, mode="drop")
    sites = st.replace(stock=stock, machine=fix(st.machine, jnp.where(good, d, -1)),
                       count=fix(st.count, jnp.where(good, st.count[r0], 0.)),
                       wear=fix(st.wear, jnp.where(good, (st.wear[r0] + .6 * idle[:, None]).clip(0, .98), 0.)))
    left = st.stock[r0] * (.6 * (1 - idle))[:, None] * (w.mats.props[:, P["food"]] <= 0)
    w = fresh_rows(w.replace(sites=sites), S, jnp.where(found, row, S), target, n, bag + jnp.where(ruin[:, None], left, 0.),
                   w.step, ruin)
    mrow = jnp.where(merge, host, -1)
    w = w.replace(sites=w.sites.replace(stock=w.sites.stock + segsum_rows(bag, mrow, S)))

    moved = join & (b >= 0) & go[b0]
    fame = p.fame + segsum(jnp.where(found, .5 + n / 50, 0.), jnp.where(found, L, -1), Q)
    p = p.replace(site=jnp.where(moved, dest[b0], p.site),
                  health=jnp.where(moved, (p.health - .05 * (v_km / 80)[b0]).clip(.05), p.health), fame=fame)
    w = w.replace(ppl=p)
    # Water crossings drown some.
    risk = jnp.where(go, .12 * (v_sea / 60).clip(0, 2)**1.5, 0.)[b0]
    drowned = moved & (jax.random.uniform(kv, (Q,)) < risk)
    head = jnp.where(found & ~drowned[L], L, -1).astype(jnp.int32)
    # Sickness travels with them.
    pl = w.life.plague.at[jnp.where(found, row, S)].set(sick, mode="drop")
    w = w.replace(sites=w.sites.replace(head=w.sites.head.at[jnp.where(found, row, S)].set(head, mode="drop")),
                  life=w.life.replace(plague=pl))
    w = kill(w, drowned, "journey")
    book = book.at[jnp.where(go, base, S), G.LEFT].set(w.step, mode="drop")
    book = book.at[jnp.where(found, row, S)].set(G.FRESH.at[G.LEFT].set(w.step), mode="drop")
    # Give up on a poor idea for a season rather than arguing every week.
    book = book.at[jnp.where(on & ~go, base, S), G.LEFT].set(w.step - 26, mode="drop")
    return w, book, (found, jnp.where(found, row, 0), n)


def segsum_rows(x, seg, n):
    """segsum for [B, M] rows."""
    return jax.vmap(lambda c: segsum(c, seg, n, 1e-4), 1, 1)(x)


def bands(w, cfg, g, key, book, mum_row, want, held, gloom=None):
    """At each site the most restless capable adult may call people to leave. Returns (w, book, founded info)."""
    p, st, S = w.ppl, w.sites, cfg.max_sites
    gloom = jnp.zeros(S) if gloom is None else gloom
    B = min(max(4, S // 32), MAX_DEPARTURES)
    k1, k2, k3 = jax.random.split(key, 3)
    a = age_years(w)
    able = p.alive & (a >= 17) & (a < 60) & (p.health > .25)
    call = want + .45 * p.temper[:, T["bold"]] + .3 * p.temper[:, T["wander"]] + .15 * p.temper[:, T["curious"]] \
        + .12 * jnp.log1p(p.rank.clip(0).astype(jnp.float32)) + .25 * jax.random.gumbel(k1, p.health.shape)
    who = seg_best(call, p.site, S, able)
    eager = jnp.where(who >= 0, call[jnp.clip(who, 0)], -9.)
    since = w.step - book[:, G.LEFT]
    # Few set off again within a year, sooner if short of food; one lean week between two good ones sends nobody packing.
    rested = (since >= 52) | ((since >= 13) | (since >= 6) & (dread(w) > .3)) & (.4 * book[:, G.FED] + .6 * st.fed < .84)
    # The well fed talk of leaving for years. People on short rations are on the road within weeks, while they can still walk.
    haste = 1 + 8 * (1 - st.fed) + 20 * dread(w)
    goes = st.alive & rested & (jax.random.uniform(k2, (S,)) < .05 * haste * jnp.clip(eager - .8, 0, 1.6)**1.5)
    turn = (jnp.arange(S) + w.step * 97) % S          # when too many want to go at once, no row is always first
    s = jnp.append(turn, S)[jnp.nonzero(goes[turn], size=B, fill_value=S)[0]]
    lead_row = jnp.where(s < S, jnp.append(who, -1)[s], -1)
    none = (jnp.zeros(B, bool), jnp.zeros(B, jnp.int32), jnp.zeros(B, jnp.int32))

    def leave(_):
        w2, bk, (f, r, n) = _depart(w, cfg, g, k3, book, lead_row, mum_row, want, held, gloom)
        return w2, bk, (f, r.astype(jnp.int32), n.astype(jnp.int32))
    return jax.lax.cond(goes.any(), leave, lambda _: (w, book, none), None)
