"""init and step: the weekly round of births, deaths, learning and moving."""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core.det import segcount
from ..core.names import EV, J, P, T
from . import graves as G
from .bodies import CA, YEAR, age_years, disaster, kill, labour, live_and_die, rations, women
from .journeys import along_links, bands, bleak, comfort, fresh_rows, holdings, is_land, livability, ore_lure, restlessness
from .learning import practise
from .tools import four_draws, hash01, hue_dist, seg_best, tell

MAX_BANDS = 6
SPACING = 78          # weeks between a mother's chances to bear a child


def init(w, cfg, g):
    """3-6 founding bands of 20-32 people, each with its own hue, manners and crafts, far from one another."""
    S, Q = cfg.max_sites, cfg.max_people
    ks = jax.random.split(jax.random.fold_in(w.key, 7001), 12)
    nb = jax.random.randint(ks[0], (), 3, MAX_BANDS + 1)
    size = jnp.where(jnp.arange(MAX_BANDS) < nb, jax.random.randint(ks[1], (MAX_BANDS,), 20, 33), 0)
    room = min(G.cap(cfg) // 3, MAX_BANDS * 32)
    size = size * room // jnp.maximum(size.sum(), room)

    # Places: good land, noise so planets differ, and as far apart as goodness allows.
    land = is_land(w)
    base = livability(w, g) + .15 * ore_lure(w) + .05 * jax.random.gumbel(ks[2], (cfg.n_cells,))
    score = jnp.where(land, base / jnp.maximum(jnp.max(jnp.where(land, base, -jnp.inf)), .05), -jnp.inf)
    xyz = jnp.asarray(g.xyz)

    def place(taken, k):
        c = jnp.argmax(taken).astype(jnp.int32)
        near = jnp.arccos(jnp.clip(xyz @ xyz[c], -1, 1)) * K.RADIUS_KM
        return taken - 1.2 * jnp.exp(-(near / 170)**2) - jnp.where(near < 1, 1e6, 0.), c
    _, cells = jax.lax.scan(place, score, jnp.arange(MAX_BANDS))

    band = jnp.sum(jnp.arange(Q)[:, None] >= jnp.cumsum(size)[None], 1).astype(jnp.int32)
    alive = band < MAX_BANDS
    b = jnp.clip(band, 0, MAX_BANDS - 1)
    u = jax.random.uniform(ks[3], (Q,))
    age = jnp.where(u < .4, u / .4 * 15, jnp.where(u < .92, 15 + (u - .4) / .52 * 33, 48 + (u - .92) / .08 * 20))
    # Everyone's first row is a capable adult, so no band starts without one.
    lead_row = jnp.cumsum(size) - size
    first = alive & (jnp.arange(Q) == lead_row[b])
    age = jnp.where(first, 30., age)
    hue = jnp.mod(jax.random.uniform(ks[4]) + (jnp.arange(MAX_BANDS) + .25 * jax.random.uniform(ks[5], (MAX_BANDS,)))
                  / nb, 1.)
    manners = .4 * jax.random.normal(ks[6], (MAX_BANDS, K.N_TEMPER))
    craft = jnp.clip(.25 + .2 * jax.random.normal(ks[7], (MAX_BANDS, K.N_JOBS)), .05, .7).at[:, J["forage"]].set(.6)
    grown = jnp.clip((age - 6) / 20, 0, 1)
    skill = (craft[b] * grown[:, None] * (.6 + .8 * jax.random.uniform(ks[8], (Q, K.N_JOBS)))).clip(0, .85)
    skill = jnp.where(alive[:, None], skill, 0.).at[:, 0].set(0.)
    temper = jnp.clip(manners[b] + .35 * jax.random.normal(ks[9], (Q, K.N_TEMPER)), -1, 1)
    uid = jnp.arange(Q, dtype=jnp.int32)
    N = size.sum()
    p = w.ppl
    # A founding child's mother is a woman of the band, so families hold together from the first journey.
    mothers = alive & women(uid) & (age > 17)
    mk = jax.random.gumbel(ks[10], (4, Q))
    mum = jax.vmap(lambda z: seg_best(z, b, MAX_BANDS, mothers))(mk)[jnp.arange(Q) % 4, b]
    mum = jnp.where(alive & (age < 15) & (mum >= 0) & (age[jnp.clip(mum, 0)] - age > 16), mum, -1)
    p = p.replace(
        alive=alive, uid=jnp.where(alive, uid, -1), site=jnp.where(alive, b, -1),
        born=jnp.where(alive, w.step - (age * YEAR).astype(jnp.int32), 0),
        job=jnp.where(alive & (age >= 10), J["forage"], 0).astype(jnp.int32),
        health=jnp.where(alive, .9 - .1 * jax.random.uniform(ks[11], (Q,)), 0.),
        temper=jnp.where(alive[:, None], temper, 0.), skill=skill, know=jnp.zeros_like(p.know),
        folk=jnp.where(alive, jnp.mod(hue[b] + .02 * (u - .5), 1.), 0.), mum=mum.astype(jnp.int32),
        leader=jnp.full(Q, -1, jnp.int32), trust=jnp.where(alive, .6, 0.).astype(jnp.float32), rank=jnp.zeros(Q, jnp.int32),
        root=uid, fame=jnp.zeros(Q))
    book = jnp.tile(G.FRESH, (S, 1))
    w = w.replace(ppl=G.write(p, S, book, 0., False), next_uid=N.astype(jnp.int32))
    # Ten weeks of food and some wood; `economy.init` may set its own.
    food = w.mats.props[:, P["food"]]
    stock = jnp.zeros(K.N_MATS).at[K.GRAIN].set(.05).at[K.MEAT].set(.04).at[K.WOOD].set(.3).at[K.FIBRE].set(.02)
    rows = jnp.where(size > 0, jnp.arange(MAX_BANDS), S)
    w = fresh_rows(w, S, rows, cells, size, stock[None] * size[:, None], w.step)
    w = w.replace(sites=w.sites.replace(head=w.sites.head.at[rows].set(lead_row.astype(jnp.int32), mode="drop"),
                                        warm=w.sites.warm.at[rows].set(1., mode="drop"),
                                        fed=w.sites.fed.at[rows].set(1., mode="drop"),
                                        house=w.sites.house.at[rows].set(size.astype(jnp.float32), mode="drop")))
    return w.replace(sites=w.sites.replace(labour=labour(w)))


def find_mothers(ppl):
    """[Q] row of each person's living mother, -1 if dead or unknown. A hash table keyed by uid; when two living
    people collide the older one is missed, which only makes that child count as grown out of the household."""
    Q = ppl.alive.shape[0]
    n = 4 * Q
    row = jnp.arange(Q, dtype=jnp.int32)
    tab = jnp.full(n + 1, -1, jnp.int32).at[jnp.where(ppl.alive, ppl.uid % n, n)].max(row)
    tab = tab.at[n].set(-1)
    m = tab[jnp.where(ppl.mum >= 0, ppl.mum % n, n)]
    return jnp.where((m >= 0) & (ppl.uid[jnp.clip(m, 0)] == ppl.mum), m, -1)


def births(w, cfg, key, free, book):
    """Children for women whose turn it is, if they are fed, warm, well and not too crowded. Returns (w, n_born)."""
    p, st, S, Q = w.ppl, w.sites, cfg.max_sites, cfg.max_people
    B = max(16, Q // 128)
    k = jax.random.split(key, 9)
    a, s = age_years(w), jnp.clip(p.site, 0)
    turn = (w.step + (hash01(p.uid, 13) * SPACING).astype(jnp.int32)) % SPACING == 0
    fertile = jnp.clip((a - 15) / 4, 0, 1) * jnp.clip((45 - a) / 12, 0, 1)
    fedness = jnp.clip((.5 * rations(w) + .5 * book[s, G.FED] - .5) / .42, 0, 1)**1.4
    crowd = jnp.clip(jnp.log2(jnp.maximum(st.pop, 1) / comfort(w)), 0, 3)[s]
    roof = jnp.clip(st.house / jnp.maximum(st.pop, 1), 0, 1)[s]
    n = p.alive.sum()
    # The array is finite; fertility eases off over the last tenth so the limit is never struck.
    room = jnp.clip((G.cap(cfg) - n) / (.1 * G.cap(cfg)), 0, 1)
    pr = .50 * fertile * fedness * jnp.clip((p.health - .3) / .45, 0, 1) * (.5 + .5 * st.warm[s]) \
        * (.75 + .25 * roof) / (1 + .35 * crowd) * room
    can_wed = p.alive & ~women(p.uid) & (a >= 17) & (a < 62) & (p.health > .3)
    # Standing and craft make a man more likely to be chosen; each woman picks among four, preferring her own people.
    suit = .15 * jnp.log1p(p.rank.clip(0).astype(jnp.float32)) + .6 * p.skill.max(1) + .1 * jnp.log1p(p.fame.clip(0))
    men = jax.vmap(lambda z: seg_best(suit + z, p.site, S, can_wed))(four_draws(k[0], Q))   # [4, S]
    bears = p.alive & women(p.uid) & turn & (jax.random.uniform(k[1], (Q,)) < pr) & (men[0][s] >= 0)
    # Take empty rows in rotation, so the dead stay on record as long as there is room.
    here = (jnp.arange(Q) + w.next_uid) % Q
    slot = jnp.append(here, Q)[jnp.nonzero(free[here] & (here < Q - S - 1), size=B, fill_value=Q)[0]]
    m = jnp.nonzero(bears, size=B, fill_value=Q)[0]
    ok = (m < Q) & (slot < Q)
    m = jnp.where(ok, m, 0)
    opts = men[:, s[m]].T                                                             # [B, 4]
    him = jnp.clip(opts, 0)
    kin = (p.mum[him] == p.uid[m][:, None]) | ((p.mum[him] == p.mum[m][:, None]) & (p.mum[him] >= 0))
    like = jax.random.gumbel(k[2], opts.shape) * .3 - 2 * hue_dist(p.folk[m][:, None], p.folk[him]) - 9. * kin
    f = jnp.take_along_axis(opts, jnp.argmax(like, 1)[:, None], 1)[:, 0].clip(0)
    # Each temper comes from one parent or the other, drifting a little towards the middle, with rare big jumps.
    temper = jnp.where(jax.random.bernoulli(k[3], .5, (B, K.N_TEMPER)), p.temper[m], p.temper[f])
    jump = jnp.where(jax.random.bernoulli(k[4], .04, temper.shape), .5, .13)
    temper = jnp.clip(.97 * temper + jump * jax.random.normal(k[5], temper.shape), -1, 1)
    # Hue: between the parents, with a drift shared by everyone born at a site, so peoples kept apart grow apart.
    d = jnp.mod(p.folk[f] - p.folk[m] + .5, 1.) - .5
    drift = .012 * (2 * hash01(st.uid[s[m]], 99) - 1) + .006 * jax.random.normal(k[6], (B,))
    folk = jnp.mod(p.folk[m] + d * jax.random.uniform(k[7], (B,), minval=.25, maxval=.75) + drift, 1.)
    row = jnp.where(ok, slot, Q)
    put = lambda old, new: old.at[row].set(jnp.broadcast_to(new, (B, *old.shape[1:])).astype(old.dtype), mode="drop")
    root = jnp.where(p.root[m] >= 0, p.root[m], m)
    q = p.replace(
        alive=put(p.alive, True), uid=put(p.uid, w.next_uid + jnp.cumsum(ok) - 1), born=put(p.born, w.step),
        site=put(p.site, p.site[m]), job=put(p.job, 0), health=put(p.health, .55 + .4 * p.health[m]),
        temper=put(p.temper, temper), skill=put(p.skill, 0.), know=put(p.know, 0), folk=put(p.folk, folk),
        mum=put(p.mum, p.uid[m]), leader=put(p.leader, m), trust=put(p.trust, .7), plan=put(p.plan, p.plan[m]),
        rank=put(p.rank, 0), root=put(p.root, root), fame=put(p.fame, 0.))
    hurt = jnp.zeros(Q + 1, bool).at[jnp.where(ok, m, Q)].set(True)[:Q]
    fatal = hurt & (jax.random.uniform(k[8], (Q,)) < .008 + .04 * (1 - p.health)**2)
    q = q.replace(health=jnp.where(hurt, (q.health - .08).clip(.05), q.health))
    return w.replace(ppl=q, next_uid=(w.next_uid + ok.sum()).astype(jnp.int32)), fatal


def tell_deaths(w, cfg, book, died, cause, was_at, pop0):
    """Events for famine, cold and epidemic. One telling per crisis: again only after a year, unless far worse.

    `nature` tells of a sickness arriving; its deaths are then told only if they run to a fifth of the place."""
    st, S = w.sites, cfg.max_sites
    ev = w.ev
    heard = ((ev.kind == EV["epidemic"]) & (jnp.arange(ev.kind.shape[0]) < ev.n))[None] & (ev.a[None] == st.uid[:, None])
    book = book.at[:, G.WAIT_I].set(jnp.where(heard.any(1), jnp.maximum(book[:, G.WAIT_I], 30.), book[:, G.WAIT_I]))
    for col, wait, why, kind in ((G.HUNGER, G.WAIT_H, "hunger", "famine"), (G.COLD, G.WAIT_C, "cold", "cold_deaths"),
                                 (G.ILL, G.WAIT_I, "illness", "epidemic")):
        now = segcount(was_at, S, died & (cause == CA[why]))
        recent = book[:, col] * (1 - 1 / 26) + now
        quiet = book[:, wait]
        bad = st.alive & (now > 0) & (recent >= jnp.maximum(3., jnp.where(quiet > 0, .2, .06) * pop0)) & (quiet <= 30)
        ev = tell(ev, EV[kind], st.cell, st.uid, -1, (recent / jnp.maximum(pop0 + recent, 1)).clip(0, 1), bad)
        book = book.at[:, col].set(recent)
        book = book.at[:, wait].set(jnp.where(bad, 82., jnp.maximum(quiet - 1, 0)))
    return w.replace(ev=ev), book


def step(w, cfg, g, key):
    S, Q = cfg.max_sites, cfg.max_people
    kd, kb, kq, kl, km = jax.random.split(jax.random.fold_in(key, 7002), 5)
    # Someone else ended a life without `kill`: record it as violence so nothing dangles.
    odd = ~w.ppl.alive & (w.ppl.uid >= 0) & (w.ppl.skill[:, 0] == 0)
    free = ~w.ppl.alive & ~odd             # rows of people who die this week stay readable until next week
    w = w.replace(ppl=w.ppl.replace(alive=w.ppl.alive | odd))
    w = kill(w, odd, "violence")
    book, best = G.read(w.ppl, S), G.best_ever(w.ppl, S)
    st = w.sites
    now = jnp.nan_to_num(jnp.stack([st.fed, st.warm], 1)).clip(0, 1)
    book = book.at[:, jnp.array([G.FED, G.WARM])].add((now - book[:, jnp.array([G.FED, G.WARM])]) / 26)
    risk, how = disaster(w, g)
    was_at, pop0, was = w.ppl.site, st.pop, st.alive

    mum_row = find_mothers(w.ppl)
    health, died, cause = live_and_die(w, kd, mum_row, book)
    w = w.replace(ppl=w.ppl.replace(health=health))
    w, fatal = births(w, cfg, kb, free, book)
    struck = ~free & (jax.random.uniform(kq, (Q,)) < risk[jnp.clip(was_at, 0)])
    cause = jnp.where(struck, how[jnp.clip(was_at, 0)], jnp.where(fatal & ~died, CA["childbirth"], cause))
    died = died | fatal | struck
    w = kill(w, died, cause)
    w, book = tell_deaths(w, cfg, book, died, cause, was_at, pop0)
    w = w.replace(ppl=w.ppl.replace(skill=practise(w)))

    mum_row = find_mothers(w.ppl)
    held = holdings(w, g, book)
    gloom = bleak(w, g)
    want, _ = restlessness(w, book, held, gloom)
    w = along_links(w, kl, mum_row, book, want, held, gloom)
    w = w.replace(sites=w.sites.replace(pop=segcount(w.ppl.site, S, w.ppl.alive)))
    w, book, (found, row, n) = bands(w, cfg, g, km, book, mum_row, want, held, gloom)

    st = w.sites
    pop = segcount(w.ppl.site, S, w.ppl.alive)
    alive = st.alive & (pop > 0)
    ended = st.alive & ~alive
    gone = (st.link >= 0) & ~alive[jnp.clip(st.link, 0)]
    head = jnp.where(alive & (st.head >= 0) & w.ppl.alive[jnp.clip(st.head, 0)], st.head, -1)
    st = st.replace(pop=pop, alive=alive, head=head, link=jnp.where(gone, -1, st.link),
                    path=jnp.where(gone[..., None], -1, st.path), traded=jnp.where(gone, 0., st.traded))
    book = book.at[:, G.LEFT].set(jnp.where(ended, w.step, book[:, G.LEFT]))
    book = book.at[:, G.PEAK].max(pop)
    w = w.replace(sites=st, life=w.life.replace(plague=jnp.where(alive, w.life.plague, 0.)))

    ev = w.ev
    total = jnp.maximum(pop.sum(), 1)
    ev = tell(ev, EV["first_people"], st.cell, st.uid, -1, pop / total, alive & was & ~G.told(w.ppl, S))
    ev = tell(ev, EV["site_founded"], st.cell[row], st.uid[row], -1, (n / 60).clip(0, 1), found & alive[row])
    peak = book[:, G.PEAK]
    # A band that drowned to the last founded nothing, so there is nothing to abandon.
    ev = tell(ev, EV["site_abandoned"], st.cell, st.uid, -1, peak / (peak + 60), ended & was)
    # The largest settlement there has ever been: told at 60 and then at every half as much again.
    top = jnp.argmax(pop)
    mark = 60 * 1.5**jnp.floor(jnp.log(jnp.maximum(pop[top], 60) / 60) / jnp.log(1.5) + 1e-4)
    new = (pop[top] >= 60) & (mark > best + .5)
    ev = tell(ev, EV["pop_record"], st.cell[top][None], st.uid[top][None], -1, (pop[top] / (pop[top] + 300))[None], new[None])
    best = jnp.where(new, mark, best)
    w = w.replace(ev=ev, ppl=G.write(w.ppl, S, book, best))
    return w.replace(sites=w.sites.replace(labour=labour(w)))
