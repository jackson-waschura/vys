"""Force and tribute between settlements. These move goods, people and lives, so this file is the only part of `lead`
that writes health, alive, site, stock and pop. Goods are conserved except what carriers eat or fire spoils."""
import jax
import jax.numpy as jnp
from ..core import config as K
from ..core.det import segcount, segsum
from ..core.names import J, P, T
from . import tree
from .follow import GROWN, age, kin, pos, span
from .policy import food_weeks
from .tree import unit

CARRY = .06              # tonnes one raider can bring home
LEVY = .33               # share of the adults a leader can hope to call up
CAUGHT = .5              # share of a place's strength that gathers before raiders are off again with their loot
PATIENCE = 17.           # weeks a called-up host waits for its chance
Q_T = 1e-4               # goods move in steps of 0.1 kg so that nothing is created


def arms(w, adults):
    """1..2: hard, strong stuff in store, enough to go round, makes better weapons."""
    pr = w.mats.props
    grade = pr[:, P["hardness"]] / 10 * pr[:, P["strength"]] / (pr[:, P["strength"]] + 150) * (.4 + .6 * pr[:, P["toughness"]])
    have = jnp.clip(w.sites.stock / (.004 * jnp.maximum(adults, 1.)[:, None]), 0, 1)
    return 1 + (have * grade * w.mats.alive).max(1)


def tribute(w, cfg, leader, head):
    """Along a link between two settlement heads: the lord skims, and sends food when his people starve."""
    s, p = w.sites, w.ppl
    S = cfg.max_sites
    h = jnp.clip(head, 0)
    b = jnp.clip(leader[h], 0)
    lord = p.site[b]
    near = (s.link == lord[:, None])
    k = jnp.argmax(near, 1)
    ok = s.alive & (head >= 0) & (leader[h] >= 0) & (lord >= 0) & (lord != jnp.arange(S)) & near.any(1) & s.alive[jnp.clip(lord, 0)]
    lord = jnp.where(ok, lord, -1)
    L = jnp.clip(lord, 0)
    cost = jnp.take_along_axis(s.cost, k[:, None], 1)[:, 0]
    fw, edible = food_weeks(w), w.mats.props[:, P["food"]] > 0
    greed = p.temper[b, T["greedy"]]
    # up: a small share of plenty; down: relief when the vassal is short and the lord is not
    rate = jnp.where(edible[None], (fw > 6)[:, None], True) * (.004 * (1 + greed))[:, None]
    give = jnp.round(jnp.where(ok[:, None], s.stock * rate, 0.) / Q_T) * Q_T
    short = jnp.clip((4 - fw) / 4, 0, 1) * (fw[L] > 5) * jnp.clip(.7 - .5 * greed, .1, 1.)
    vassals = jnp.maximum(segcount(lord, S), 1)[L]
    aid = jnp.where(ok[:, None], s.stock[L] * edible * (.12 * short / vassals)[:, None], 0.)
    aid = jnp.round(aid / Q_T) * Q_T
    kept = jnp.where(edible, jnp.exp(-.05 * jnp.clip(cost, 0, 20))[:, None], 1.)      # carriers eat on the way
    stock = s.stock - give - segsum(aid, lord, S, Q_T) + segsum(give * kept, lord, S, Q_T) + aid * kept
    return w.replace(sites=s.replace(stock=jnp.maximum(stock, 0)))


def _bury():
    """people.kill when that package is there. FALLBACK: just clear `alive`, which the rest of `lead` copes with."""
    try:
        from ..people import kill
        return kill
    except ImportError:
        return None


def raids(w, cfg, mem, leader, trust, head, seed):
    """At most one raid per attacker and per victim each week. Returns world, leader, trust, mem and an outcome dict [S]."""
    bury = _bury()
    p, s, step = w.ppl, w.sites, w.step
    Q, S = cfg.max_people, cfg.max_sites
    me = jnp.arange(S, dtype=jnp.int32)
    root, depth, rank = tree.stats(leader)
    site = jnp.clip(p.site, 0)
    grown = p.alive & (age(p, step) >= GROWN)
    h = jnp.clip(head, 0)
    top = root[h]                                                 # whose word counts here
    mine = grown & (root == top[site]) & (head[site] >= 0)
    fighter = mine & (p.job == J["fight"])
    punch = (.5 + p.skill[:, J["fight"]]) * p.health
    adults = segcount(p.site, S, grown)
    kit = arms(w, adults)
    t = lambda n: p.temper[h, T[n]][:, None]
    v = jnp.clip(s.link, 0)
    # One chief's settlements fight together. Half a village's men of arms march with the greatest of its neighbours under
    # the same chief, the season through; so force gathers at a chief's seat, and the more villages the more of it.
    pal = (s.link >= 0) & s.alive[:, None] & s.alive[v] & (head[v] >= 0) & (head[:, None] >= 0) & (top[v] == top[:, None])
    weight = jnp.where(pal & (rank[h][v] > rank[h][:, None]), rank[h][v], -1)
    seat = jnp.where(weight.max(1) >= 0, s.link[me, jnp.argmax(weight, 1)], -1)
    duty = jnp.where(mine & (seat[site] >= 0) & (unit(p.uid, step // K.STEPS_PER_SEASON, 79) < .5), seat[site], p.site)
    lent = fighter & (duty != p.site)
    heart = .4 + .6 * trust
    att = segsum(jnp.where(fighter, punch * heart, 0.), duty, S) * kit
    nf = segcount(duty, S, fighter)
    dfn = segsum(jnp.where(grown, punch * jnp.where(p.job == J["fight"], 1.3, .35), 0.), p.site, S) * kit + 1.
    # Help comes from the seat to its villages and from them to the seat: too late to save the stores, in time to save the place.
    relief = jnp.where(seat >= 0, .5 * att[jnp.clip(seat, 0)], 0.) + segsum(jnp.where(lent, punch * heart, 0.), duty, S)

    key = tree.mix(p.uid[top], step, seed + 71)
    ready = step >= mem["raid_after"]
    foes = (s.alive[:, None] & (s.link >= 0) & (v != me[:, None]) & s.alive[v] & (head[v] >= 0) & (head[:, None] >= 0)
            & (top[v] != top[:, None]) & ready[:, None] & (s.pop[v] > 0))
    # What the leader thinks: boldness flatters the odds, and nobody knows the other side's strength exactly.
    guess = CAUGHT * dfn[v] * jnp.exp(.5 * (unit(me[:, None] * K.LINKS + jnp.arange(K.LINKS), step // K.STEPS_PER_SEASON, seed + 72) - .5) - .3 * t("bold"))
    pop = jnp.maximum(s.pop, 1).astype(jnp.float32)
    # Take what is worth most at home; fall back on food if no prices exist yet.
    food = w.mats.props[:, P["food"]] > .02
    price = jnp.where(s.value.max(1, keepdims=True) > 0, s.value, food * 1.)
    like = price / (price + .5 * jnp.max(price * food, 1, keepdims=True) + 1e-6)
    heap = s.stock[v] * like[:, None, :]                           # [S, 6, M]
    heavy = jnp.maximum(heap.sum(-1), 1e-6)
    meals = (heap * w.mats.props[:, P["food"]] * 1000).sum(-1) / heavy     # person-weeks in a tonne of loot
    # Worth of a meal: more when life has been bad here, most when the stores will not see out the month.
    need = .4 + jnp.maximum(4 * (1 - mem["fare"]), 1.8 * jnp.clip(1 - food_weeks(w) / 4, 0, 1))
    blood = .35 * (1 + .7 * t("loyal")) * pos(2 * kin(p.folk[h][:, None], p.folk[h[v]]) - 1)      # the disloyal rob their cousins
    lure = .35 * (1 + t("greedy")) * pop[v] / (pop[v] + pop[:, None])
    # An old score to settle, and a trading partner to lose.
    score = .6 * mem["sore"][:, None] * (s.uid[v] == mem["foe"][:, None]) * (1 + .5 * t("harsh") - .5 * t("patient"))
    custom = .4 * s.traded / (s.traded + .002 * pop[:, None])

    def weigh(att, nf):
        """How well a raid by nf people of strength att on each neighbour looks to the leader; also the share of loot."""
        odds = att[:, None] ** 2 / (att[:, None] ** 2 + guess ** 2)
        carry = CARRY * nf[:, None]
        part = jnp.minimum(.7, carry / heavy)
        gain = (meals * part * heavy / pop[:, None] / 6 * need[:, None]
                + .5 * jnp.minimum(heavy / carry.clip(.01), 1) * (.5 + .5 * t("greedy")) + lure)
        pain = (1 - odds) * (.45 + 3 * nf[:, None] / pop[:, None] * (1 - .5 * t("harsh"))) + .04 * s.cost + .15
        return odds * gain - pain - blood - custom + score + .1 * t("bold") - .1 * t("patient"), part

    look, part = weigh(att, nf)
    judge = jnp.where(foes & (key[v] < key[:, None]) & (nf >= 3)[:, None], look, -jnp.inf)

    # Would it be worth it with every third adult under arms? Then call them up (`policy.plans` reads `muster`).
    able = segsum(jnp.where(mine, punch * heart, 0.), duty, S) * kit
    levy = LEVY * segcount(duty, S, mine)
    eager = jnp.where(foes, weigh(jnp.maximum(LEVY * able, att), jnp.maximum(levy, nf))[0], -jnp.inf).max(1) > 0
    eager = eager & (levy >= 3)
    k = jnp.argmax(judge, 1)
    go = jnp.take_along_axis(judge, k[:, None], 1)[:, 0] > 0
    at = lambda x: jnp.take_along_axis(x, k[:, None], 1)[:, 0]
    foe = jnp.where(go, at(v), -1)
    first = tree.seg_argmax(att, foe, S, go)                       # the strongest band gets there
    go = go & (first[jnp.clip(foe, 0)] == me)
    foe = jnp.where(go, foe, -1)
    f = jnp.clip(foe, 0)
    by = tree.seg_argmax(jnp.ones(S), foe, S, go)                  # victim -> attacker
    hit, a = by >= 0, jnp.clip(by, 0)

    # To rob a place is one thing, to hold it another: that takes beating everyone in it.
    met = CAUGHT * dfn[f]
    chance, siege = att ** 2 / (att ** 2 + met ** 2), att ** 2 / (att ** 2 + (dfn + relief)[f] ** 2)
    # A head who sees no hope opens the gates and swears an oath instead; the bold need worse odds, the loyal think of kin.
    humble = .75 + .2 * p.temper[h, T["bold"]] - .1 * kin(p.folk[h], p.folk[h[a]])
    yields = hit & (siege[a] > humble)
    bloodless = go & yields[f]
    won = go & (bloodless | (unit(p.uid[h], step, seed + 73) < chance))
    lost_to = hit & won[a]
    share = att / (att + met)
    greedy, harsh = p.temper[h, T["greedy"]], p.temper[h, T["harsh"]]
    takes = won & (att > 1.2 * (dfn + relief)[f]) & (bloodless | (unit(p.uid[h], step, seed + 74) < .5 + .3 * greedy))

    # deaths
    risk_a = jnp.where(go & ~bloodless, (.03 + .25 * (1 - share)) * jnp.where(won, .6, 1.2), 0.)
    risk_d = jnp.where(hit & ~yields, (.04 + .25 * share[a]) * jnp.where(lost_to, 1.2, .6), 0.)
    civil = jnp.where(hit & ~yields, risk_d * .15 + jnp.where(lost_to, .06 * pos(harsh[a]), 0.), 0.)
    risk = jnp.where(p.alive & (p.site >= 0), jnp.where(fighter, risk_a[duty], 0.)
                     + jnp.where(p.job == J["fight"], risk_d[site], civil[site]), 0.)
    dies = p.alive & (unit(p.uid, step, seed + 75) < risk)
    alive = p.alive & ~dies
    hurt = jnp.where(alive & (risk > .02), .15 * unit(p.uid, step, seed + 76), 0.)

    # goods
    part = part * jnp.where(bloodless, .4, 1.)[:, None]              # a gift, not a sack
    loot = jnp.where(won[:, None], jnp.take_along_axis(heap * part[..., None], k[:, None, None], 1)[:, 0], 0.)
    loot = jnp.floor(loot / Q_T) * Q_T
    stock = jnp.maximum(s.stock + loot - jnp.where(hit[:, None], loot[a], 0.), 0.)

    # captives go home with the raiders; a harsh victor drives others out to the nearest other neighbour
    u = unit(p.uid, step, seed + 77)
    sacked = lost_to & ~yields
    cap = alive & sacked[site] & (u < .06 * (1 + greedy[a][site])) & (head[site] != jnp.arange(Q))
    open_ = (s.link >= 0) & s.alive[v] & (v != a[:, None]) & (v != me[:, None])
    away = jnp.argmin(jnp.where(open_, s.cost, jnp.inf), 1)
    refuge = jnp.where(open_.any(1), v[me, away], -1)
    flee = (alive & ~cap & sacked[site] & ~takes[a][site] & (refuge[site] >= 0)
            & (unit(p.uid, step, seed + 78) < .05 + .35 * pos(harsh[a][site])))
    new_site = jnp.where(cap, a[site], jnp.where(flee, refuge[site], p.site))
    leader = jnp.where(cap, -1, leader)

    # conquest: the beaten head must follow the victor, or someone under the victor with room (weekly tree keys keep
    # this free of cycles: the victor's tree always has the higher key)
    room = span(mem["craft"], p.temper) - segcount(leader, Q)
    host = tree.seg_argmax(-depth.astype(jnp.float32) + .1 * mem["craft"], p.site, S, mine & alive & (room > 0) & ~cap)
    host = jnp.where(alive[top] & (room[top] > 0), top, host)
    taken = lost_to & takes[a] & alive[h] & (host[a] >= 0)
    row = jnp.where(taken, h, Q)
    lord = jnp.full(Q + 1, -1, jnp.int32).at[row].set(jnp.where(taken, host[a], -1))[:Q]
    leader = jnp.where(lord >= 0, lord, leader)
    trust = jnp.where(lord >= 0, jnp.where(yields[site], .45, .3), trust)
    trust = jnp.clip(trust + jnp.where(p.alive & (leader >= 0), .06 * won[site] - .1 * (go & ~won)[site] - .12 * lost_to[site], 0.), 0, 1)
    hope = jnp.where(lord >= 0, .45, mem["hope"])

    pop = segcount(jnp.where(alive, new_site, -1), S)
    # What keeps a sworn village sworn when its heart is not in it: a lord next door who could come with every third of his
    # people, and of his other villages' men, and beat it. It ends when his strength does, or when the village outgrows him.
    force = jnp.where(mine & alive, punch * heart, 0.)
    host_at = segsum(force, duty, S) * kit * LEVY
    lent_by = segsum(jnp.where(duty != p.site, force, 0.), p.site, S) * LEVY
    lord_at = jnp.where((leader[h] >= 0) & alive[jnp.clip(leader[h], 0)], new_site[jnp.clip(leader[h], 0)], -1)
    reach = (lord_at >= 0) & (lord_at != me) & (s.link == lord_at[:, None]).any(1)
    L = jnp.clip(lord_at, 0)
    grip = jnp.where(reach, pos(host_at[L] - jnp.where(seat == lord_at, lent_by * kit[L], 0.)), 0.)
    awe = grip ** 2 / (grip ** 2 + dfn ** 2)
    threat = jnp.where(hit, 1., jnp.where(go, jnp.maximum(mem["threat"], .4), mem["threat"]))
    # A host that finds no chance in a third of a year goes home, and is not called up again for half a year.
    muster = jnp.where(eager & ~go, mem["muster"] + 1, jnp.where(go, 0., jnp.maximum(mem["muster"] - 2, 0)))
    tired = muster > PATIENCE
    after = jnp.where(go | tired, step + 26, mem["raid_after"]).astype(jnp.int32)
    muster = jnp.where(tired | ~s.alive, 0., muster)
    call = jnp.maximum(muster, jnp.where(pal, muster[v], 0.).max(1))      # the chief's other villages arm too
    sore = jnp.where(sacked, 1., mem["sore"] * jnp.where(won & (s.uid[f] == mem["foe"]), .3, .997))     # avenged, or slowly forgotten
    grudge = jnp.where(sacked, s.uid[a], mem["foe"]).astype(jnp.int32)
    fallen = segcount(jnp.where(fighter & go[duty], duty, p.site), S, dies)
    out = {"go": go, "won": won, "bloodless": bloodless, "foe": foe, "taken_by_me": won & taken[f], "awe": awe, "root": top, "foe_root": top[f],
           "deaths": fallen + fallen[f], "loot": loot.sum(1),
           "conquered": lord >= 0, "captive": cap, "mag": jnp.clip((fallen + fallen[f]) / (.1 * (s.pop + s.pop[f]) + 1) * .5 + .3 * won, 0, 1),
           "size": s.pop[f] / jnp.maximum(s.pop + s.pop[f], 1)}
    fame = p.fame.at[jnp.where(go, h, Q)].add(jnp.where(won, 1.5, .5), mode="drop")   # one head per site: no repeats
    w = w.replace(ppl=p.replace(health=jnp.clip(jnp.where(dies, 0., p.health - hurt), 0, 1),
                                site=new_site.astype(jnp.int32), fame=fame), sites=s.replace(stock=stock))
    if bury:                                                       # lets `people` record the cause of death
        w = bury(w, dies, "violence")
    w = w.replace(ppl=w.ppl.replace(alive=alive), sites=w.sites.replace(pop=pop.astype(jnp.int32)))
    return w, leader, trust, {**mem, "threat": threat, "raid_after": after, "hope": hope, "muster": muster, "call": call,
                              "sore": sore, "foe": grudge}, out
