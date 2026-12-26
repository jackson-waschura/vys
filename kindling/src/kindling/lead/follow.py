"""Who follows whom: succession, trust, and the weekly choice of a leader."""
import jax
import jax.numpy as jnp
from ..core import config as K
from ..core.det import segcount, segsum
from ..core.names import E, J, T
from . import tree
from .tree import unit

GROWN = 14 * K.STEPS_PER_YEAR      # younger people follow a parent
MONTH = 4                          # weeks between rounds of the slower social business
HEIR, MOST_FOLLOWED, STRONGEST = 0, 1, 2
CUSTOMS = ["heir", "most followed", "strongest"]


def pos(x):
    return jnp.maximum(x, 0.)


def kin(a, b):
    """1 same lineage colour .. 0 opposite side of the ring."""
    d = jnp.abs(a - b)
    return 1 - 2 * jnp.minimum(d, 1 - d)


def chem(ua, ub, seed):
    """Two people simply do or do not get on: fixed for life, symmetric, -1..1."""
    return 2 * unit(jnp.minimum(ua, ub), jnp.maximum(ua, ub), seed + 7) - 1


def span(craft, temper):
    """Direct followers a person can hold together: 5..12."""
    t = lambda n: temper[:, T[n]]
    return jnp.clip(jnp.round(4.6 + 5 * craft + 1.2 * t("patient") + .9 * t("teach") + .7 * t("harsh") - .8 * t("wander")),
                    5, 12).astype(jnp.int32)


def age(p, step):
    return step - p.born


def rows_of(uids, p):
    """Row of each living person with the given uid, -1 if dead or unknown."""
    key = jnp.where(p.alive, p.uid, tree.BIG)
    order = tree.sorted_rows(key.astype(jnp.uint32))
    at = jnp.clip(jnp.searchsorted(key[order], uids), 0, key.shape[0] - 1)
    r = order[at]
    return jnp.where((uids >= 0) & (key[r] == uids), r, -1)


def succeed(w, mem, seed):
    """Fill the places of everyone who died since last week, following each group's own custom.

    A dead person's followers pass to the heir; the heir takes the dead person's place under *their* leader. With no
    grown heir the followers pass one level up. Works from last week's own copy of the links, because rows are reused.
    """
    p = w.ppl
    Q = p.alive.shape[0]
    me = jnp.arange(Q, dtype=jnp.int32)
    boss, uid0 = mem["boss"], mem["uid"]
    dead = (uid0 >= 0) & (~p.alive | (p.uid != uid0))
    stay = (uid0 >= 0) & ~dead
    b = jnp.clip(boss, 0)
    lost = stay & (boss >= 0) & dead[b]
    grown = age(p, w.step) >= GROWN

    p = p.replace(trust=jnp.where(lost, mem["trust"], p.trust))     # last week's: `people` may have docked it already
    t = lambda n: p.temper[:, T[n]]
    affinity = kin(p.folk, mem["folk"][b]) + .3 * chem(p.uid, uid0[b], seed)
    blood = 4. * (p.mum == uid0[b]) + 2 * affinity + .3 * p.trust + jnp.minimum(age(p, w.step) / 3000., 1.)
    loved = jnp.log2(1. + mem["rank"]) + p.trust + mem["craft"] + .3 * t("teach")
    strong = 2 * p.skill[:, J["fight"]] + p.health + .6 * t("bold") + .4 * t("harsh") + .15 * jnp.log2(1. + mem["rank"])
    how = mem["custom"][b]
    claim = jnp.where(how == HEIR, blood, jnp.where(how == MOST_FOLLOWED, loved, strong))
    heir = tree.seg_argmax(claim, jnp.where(lost, boss, -1), Q, lost & grown)

    # Where a pointer at a dead person should now lead: heir, else the dead person's own leader, and so on up.
    to = jnp.where(dead, jnp.where(heir >= 0, heir, boss), me)
    for _ in range(5):
        to = jnp.where(to >= 0, to[jnp.clip(to, 0)], -1)
    to = jnp.where((to >= 0) & dead[jnp.clip(to, 0)], -1, to)
    chosen = lost & (heir[b] == me)
    up = boss[b]
    new = jnp.where(chosen, jnp.where(up >= 0, to[jnp.clip(up, 0)], -1), to[b])
    leader = jnp.where(lost, new, jnp.where(stay, boss, -1))
    leader = jnp.where(leader == me, -1, leader)

    # The new leader is not the one people swore to. Bold losers with a claim of their own take it badly.
    n = jnp.clip(leader, 0)
    top = jax.ops.segment_max(jnp.where(lost & grown, claim, -1e9), jnp.where(lost, boss, Q), num_segments=Q + 1)[b]
    rival = jnp.clip(1 - (top - claim) / 2, 0, 1) * pos(t("bold")) * grown
    welcome = jnp.clip(.1 + .55 * p.trust + .25 * mem["bond"] + .2 * kin(p.folk, p.folk[n]) + .15 * chem(p.uid, p.uid[n], seed)
                       + .15 * mem["craft"][n] - .5 * rival, .02, .95)
    trust = jnp.where(lost & (leader >= 0), jnp.where(chosen, .5 * p.trust + .3, welcome), jnp.where(stay, p.trust, .5))
    taught = jnp.where(chosen[:, None], .6 * mem["creed"][b] + .4 * mem["creed"], mem["creed"])
    hope = jnp.where(lost, .5 * mem["hope"] + .35, mem["hope"])
    return leader, trust, {**mem, "creed": taught, "hope": hope}, dead, chosen, lost


def welcome_new(w, mem, leader, trust, seed, always=False):
    """Set up newborns and strangers in their rows. Once a month new children are taken in by a parent who has room, and
    take over the parent's habits; finding parents needs a sort, so it is not done every week."""
    p = w.ppl
    Q = p.alive.shape[0]
    new = p.alive & (p.uid != mem["uid"])
    craft0 = jnp.clip(.25 + .5 * unit(p.uid, 0, seed + 11) ** 2 + .1 * p.temper[:, T["patient"]], .05, .8)
    init = lambda old, val: jnp.where(new.reshape(-1, *[1] * (old.ndim - 1)), val, old)
    mem = {**mem, "craft": init(mem["craft"], craft0), "hope": init(mem["hope"], .7), "creed": init(mem["creed"], 0.),
           "custom": init(mem["custom"], (unit(p.uid, 1, seed + 12) * 3).astype(jnp.int32)), "peak": init(mem["peak"], 0), "bond": init(mem["bond"], 0.),
           "raw": p.alive & (mem["raw"] | new), "folk": jnp.where(p.alive, p.folk, mem["folk"])}
    trust = jnp.where(new, .5, trust)

    def adopt(leader, trust, mem):
        mum = rows_of(p.mum, p)
        m = jnp.clip(mum, 0)
        years = age(p, w.step)
        raised = mem["raw"] & (mum >= 0)
        room = span(mem["craft"], p.temper) - segcount(leader, Q)
        # A child has no followers, so hanging it under a grown person can never close a circle.
        want = jnp.where(raised & (years < GROWN) & (years[m] >= GROWN) & (p.site == p.site[m]), mum, -1)
        ok = tree.admit(want, -years / GROWN, room, want >= 0)
        ways = {"bond": jnp.where(raised, .6 * mem["bond"][m], mem["bond"]), "creed": jnp.where(raised[:, None], .8 * mem["creed"][m], mem["creed"]),
                "custom": jnp.where(raised, mem["custom"][m], mem["custom"]), "raw": jnp.zeros(Q, bool)}
        return jnp.where(ok, want, leader), jnp.where(ok, .85, trust), {**mem, **ways}

    return jax.lax.cond(always | (w.step % MONTH == 0), adopt, lambda *a: a, leader, trust, mem)


def fare_now(w):
    """How life is at each settlement this week, 0..1."""
    s = w.sites
    return jnp.clip(.65 * s.fed + .3 * s.warm + .05 * jnp.clip(s.house / jnp.maximum(s.pop, 1), 0, 1), 0, 1)


def trust_step(w, mem, leader, trust):
    """Trust follows outcomes against promises, and settles toward what the two characters would bear."""
    p = w.ppl
    n = jnp.clip(leader, 0)
    t = lambda x: p.temper[:, T[x]]
    b = lambda x: p.temper[n, T[x]]
    got = fare_now(w)[jnp.clip(p.site, 0)] - .06 * (1 + b("greedy"))      # the leader keeps a cut
    gap = jnp.clip(got - mem["hope"], -.8, .4)
    rest = jnp.clip(.5 + .18 * (kin(p.folk, p.folk[n]) - .5) + .12 * t("loyal") - .15 * pos(b("harsh")) * (1 - .5 * t("harsh"))
                    - .08 * pos(b("greedy")) + .2 * (mem["craft"][n] - .4) - .1 * (p.site != p.site[n]) + .12 * mem["bond"], .1, .95)
    pull = jnp.where(gap < 0, .09 * (1 - .4 * t("patient")), .035) * gap
    new = jnp.clip(trust + pull + .015 * (rest - trust), 0, 1)
    has = leader >= 0
    hope = jnp.where(has, mem["hope"] + .02 * (got - mem["hope"]), .7)
    grow = segcount(leader, p.alive.shape[0]) > 0
    craft = jnp.where(grow, mem["craft"] + .0015 * (1 - mem["craft"]) * (1 + .5 * t("patient") + .5 * t("curious")), mem["craft"])
    # Loyalty to a people is years of trust that was not betrayed. It outlives the leader who earned it, and is lost faster
    # than it is won.
    due = jnp.where(has, jnp.clip((new - .3) / .6, 0, 1), jnp.where(grow, 1., 0.))
    bond = mem["bond"] + jnp.where(due > mem["bond"], .004, .010) * (due - mem["bond"])
    return jnp.where(has, new, trust), {**mem, "bond": jnp.where(p.alive, bond, 0.), "hope": jnp.clip(hope, 0, 1.2), "craft": jnp.clip(craft, 0, 1)}


def need_of_many_hands(w):
    """0..1: how much a settlement's own wants and machines call for organised crews."""
    s = w.sites
    crew = w.lib.prof.crew[jnp.clip(s.machine, 0)] * s.count * (s.machine >= 0)
    adults = jnp.maximum(s.pop * .6, 1)
    build = .5 * jnp.clip(1 - s.house / jnp.maximum(s.pop, 1), 0, 1)
    return jnp.clip(.35 * s.want.max(1) + .2 * s.want[:, E["haul"]] + crew.sum(1) / adults + build, 0, 1)


def choose(w, cfg, g, mem, leader, trust, head, seed, awe=0.):
    """One week of people weighing up leaders. `awe` [S]: how surely the lord next door could put down a settlement whose
    head turns on him. Returns leader, trust, memory."""
    p, s, step = w.ppl, w.sites, w.step
    Q, S = cfg.max_people, cfg.max_sites
    me = jnp.arange(Q, dtype=jnp.int32)
    root, depth, rank = tree.stats(leader)
    kids = segcount(leader, Q)
    grown = p.alive & (age(p, step) >= GROWN)
    room = span(mem["craft"], p.temper) - kids
    t = lambda x: p.temper[:, T[x]]
    site = jnp.clip(p.site, 0)
    c_trust = (segsum(trust, leader, Q) + 1.) / (kids + 2.)              # reputation: how their followers feel
    threat, fare = mem["threat"][site], mem["fare"]
    crews = need_of_many_hands(w)[site]

    # Everyone hears of the few people with most standing at home, and of someone at random.
    standing = .2 * jnp.log2(1. + rank) + mem["craft"] + .4 * p.skill.max(1) + .3 * c_trust + .2 * t("bold")
    # Reputations travel slowly: the list is a month old at worst, which also saves a sort in most weeks.
    roster, start, count = jax.lax.cond((step % MONTH == 0) | (mem["known"].sum() == 0),
                                        lambda: tree.order_in(p.site, standing, S, grown)[1:],
                                        lambda: (mem["roster"], mem["first"], mem["known"]))
    mem = {**mem, "roster": roster, "first": start, "known": count}
    n = count[site]
    u = lambda k: unit(p.uid, step, seed + 31 + k)
    nth = lambda x, m: roster[jnp.clip(start[site] + jnp.minimum((x * jnp.minimum(n, m)).astype(jnp.int32), n - 1), 0, Q - 1)]
    is_head = head[site] == me
    k = (u(3) * K.LINKS).astype(jnp.int32)
    nb = s.link[site, k]
    abroad = jnp.where(is_head & (nb >= 0), head[jnp.clip(nb, 0)], -1)
    local = lambda c: jnp.where(n > 0, c, -1)
    c1 = nth(u(1) ** 2, 24)
    up = lambda c: jnp.where(c >= 0, leader[jnp.clip(c, 0)], -1)
    cand = jnp.stack([local(nth(u(0), 4)), local(c1), local(nth(u(2), 1 << 20)), up(leader), local(root[c1]),
                      abroad, jnp.where(abroad >= 0, root[jnp.clip(abroad, 0)], -1)], 1)

    xyz = jnp.asarray(g.xyz)[jnp.clip(s.cell, 0)]
    size = lambda r: jnp.log2(1. + r) / 8
    worth = .45 * threat + .5 * crews                                     # what belonging to a big group is worth here

    def appeal(c):
        q = jnp.clip(c, 0)
        cs = site[q]
        km = jnp.sqrt(((xyz[site] - xyz[cs]) ** 2).sum(-1) + 1e-12) * K.RADIUS_KM * (site != cs)
        other = root[q] != root
        r = rank[root[q]] + jnp.where(other, rank + 1, 0)
        proud = pos(jnp.log2((1. + rank) / (1. + rank[root[q]]))) * other
        return (1.6 * (fare[cs] - fare[site]) + .6 * (mem["craft"][q] - .4) + .8 * (c_trust[q] - .5)
                + .7 * (kin(p.folk, p.folk[q]) - .5) + .3 * chem(p.uid, p.uid[q], seed)
                - .5 * pos(p.temper[q, T["harsh"]]) * (1 - .5 * t("harsh")) - .35 * pos(p.temper[q, T["greedy"]])
                + worth * size(r) - .09 * depth[q] - jnp.minimum(km / 250, 2.) * (1 - .4 * t("wander"))
                - .35 * proud - .2 * pos(t("bold")) * (rank > 0) * other)

    bond = mem["bond"]
    alone = -.1 + bond * size(rank) + .4 * t("bold") + .2 * t("greedy") + .35 * (mem["craft"] - .4) + worth * size(rank)
    has = leader >= 0
    fear = jnp.where(is_head & has, jnp.broadcast_to(awe, S)[site], 0.) * (1 - .4 * t("bold"))
    stay = jnp.where(has, appeal(leader) + .8 * bond + 1.3 * (trust - .35) * (1 + .5 * t("loyal")) + fear
                     + .3 * pos(p.temper[jnp.clip(leader, 0), T["harsh"]]) + .15, alone)
    tree_key = tree.mix(p.uid, step, seed + 41)
    own_key = tree.mix(p.uid, 0, seed + 42)
    ok = tree.legal(me[:, None], cand, root, depth, tree_key, own_key)
    q = jnp.clip(cand, 0)
    ok = ok & grown[q] & (room[q] > 0) & (cand != leader[:, None])
    # Another place in the same people costs no loyalty.
    val = jnp.where(ok, jax.vmap(appeal, 1, 1)(cand) + .8 * bond[:, None] * has[:, None] * (root[q] == root[:, None]), -jnp.inf)
    best = jnp.argmax(val, 1)
    top = jnp.take_along_axis(val, best[:, None], 1)[:, 0]
    pick = jnp.take_along_axis(cand, best[:, None], 1)[:, 0]

    # Whom to follow is settled for years, not every week: people think again now and then, and often once trust is gone.
    # Whoever others follow answers for them as well and is slower to bend the knee.
    chance = jnp.where(has, .03 + .47 * jnp.clip((.35 - trust) / .15, 0, 1), jnp.where(rank > 2, .03, .5))
    think = p.alive & (u(4) < chance) & (grown | ~(has | mem["raw"]))
    mood = .25 * (u(5) - .5)
    bar = jnp.where(has, stay, alone) + .12 + mood
    want = jnp.where(think & (top > jnp.where(grown, bar, -5.)) & (top >= jnp.where(grown, alone, -5.)), pick, -1)
    # Leaders prefer able, loyal kin, and people who bring followers of their own.
    w_ = jnp.clip(want, 0)
    pref = (.5 * p.skill.max(1) + .3 * t("loyal") + .4 * kin(p.folk, p.folk[w_]) + .1 * jnp.log2(1. + rank)
            + .2 * chem(p.uid, p.uid[w_], seed))
    joins = tree.admit(want, pref, room, want >= 0)
    quits = has & ~joins & grown & think & ((alone > stay + .1 + mood) | ((trust < .06) & (fear < .5)))
    new = jnp.where(joins, want, jnp.where(quits, -1, leader))
    # Newcomers see how the followers live, the leader's cut included; only the boasting of the bold and greedy misleads.
    boast = (fare[site[w_]] - .06 * (1 + p.temper[w_, T["greedy"]])) * (1 + .12 * pos(p.temper[w_, T["bold"]]) + .1 * pos(p.temper[w_, T["greedy"]]))
    hope = jnp.where(joins, jnp.clip(boast, .2, 1.2), mem["hope"])
    first = jnp.clip(.5 + .25 * (kin(p.folk, p.folk[w_]) - .5) + .12 * chem(p.uid, p.uid[w_], seed) + .1 * t("loyal")
                     + .15 * (c_trust[w_] - .5), .1, .9)
    bond = jnp.where(joins & (root[w_] != root), .3 * bond, bond)
    return new, jnp.where(joins, first, trust), {**mem, "hope": hope, "bond": bond}


def shed(w, mem, leader, trust):
    """Nobody keeps more direct followers than they can hold: the least trusting go."""
    room = span(mem["craft"], w.ppl.temper)
    cut = lambda: jnp.where(tree.admit(leader, trust, room, leader >= 0), leader, -1)
    return jax.lax.cond((segcount(leader, leader.shape[0]) > room).any(), cut, lambda: leader)


def heads(w, mem, leader, rank, cfg):
    """The resident with the most say at each settlement."""
    p = w.ppl
    grown = p.alive & (age(p, w.step) >= GROWN)
    say = jnp.log2(1. + rank) + .5 * mem["craft"] + .1 * p.temper[:, T["bold"]]
    return jnp.where(w.sites.alive, tree.seg_argmax(say, p.site, cfg.max_sites, grown), -1)
