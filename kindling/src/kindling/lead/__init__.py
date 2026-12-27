"""Hierarchy that forms by itself. A link means "I work on your plan and you give me a share".

Weekly order: fill dead leaders' places by custom -> children join a parent -> raids -> trust -> people choose leaders
-> leaders plan -> orders bend on their way down -> jobs. See follow.py, policy.py, jobs.py, raid.py, tree.py.
"""
import jax
import jax.numpy as jnp
from ..core import config as K
from ..core.events import emit
from ..core.names import EV, PLAN, TEMPERS
from ..people import seasons
from . import follow, jobs, policy, raid, tree
from .follow import CUSTOMS, GROWN, span
from .policy import FIXED
from .tree import stats

__all__ = ["init", "step", "set_fixed_plan", "stats", "span", "describe_leader", "CUSTOMS", "FIXED", "GROWN"]

RISE = 12.                # followers (all levels) at which someone counts as a leader worth an event; then x3.3 each time
_SITE_ZERO = ("threat", "sum_r", "pop0", "wealth0", "weeks", "tall", "muster", "call", "sore")


def _seed(key):
    return jax.random.bits(key, (), jnp.uint32)


def init(w, cfg, g):
    Q, S = cfg.max_people, cfg.max_sites
    p = w.ppl
    f = lambda *s: jnp.zeros(s, jnp.float32)
    n = lambda *s: jnp.full(s, -1, jnp.int32)
    net = policy.load_net(jax.random.fold_in(w.key, 77))
    zero = jax.tree.map(jnp.zeros_like, net)
    temp = jnp.nan_to_num(w.sky.temp[jnp.clip(w.sites.cell, 0)])
    seen = w.learn.lead.get("seasons") if isinstance(w.learn.lead, dict) else None        # left by `nature`, which watched before anyone came
    calendar = jnp.full((S, seasons.BINS), seasons.UNLIVED, jnp.float32).at[:, seasons.part(w, -1)].set(temp) if seen is None else \
        jnp.where(w.sites.alive[:, None], seasons.lore(w, *seen), seasons.UNLIVED)
    mem = {
        "net": net, "m": zero, "v": zero, "gen": f(), "var": jnp.float32(.05), "rate": jnp.float32(.0005), "hunch": jnp.float32(policy.HUNCH),
        "learning": jnp.float32(1), "fixed": jnp.float32(0),
        # per person
        "boss": n(Q), "uid": n(Q), "home": n(Q), "folk": p.folk, "rank": jnp.zeros(Q, jnp.int32),
        "root": jnp.arange(Q, dtype=jnp.int32), "peak": jnp.zeros(Q, jnp.int32), "custom": jnp.zeros(Q, jnp.int32),
        "hope": f(Q), "bond": jnp.where(p.alive, .3, 0.).astype(jnp.float32), "trust": jnp.full(Q, .5, jnp.float32), "craft": f(Q), "creed": f(Q, K.N_PLAN),
        "raw": jnp.zeros(Q, bool), "roster": jnp.zeros(Q, jnp.int32),
        # per settlement
        "suid": w.sites.uid, "fare": jnp.full(S, .7, jnp.float32), "threat": f(S), "raid_after": jnp.zeros(S, jnp.int32),
        "calendar": calendar, "sum_x": f(S, policy.F), "x0": f(S, policy.F),
        "sum_r": f(S),
        "weeks": f(S), "pop0": f(S), "wealth0": f(S), "tall": f(S), "muster": f(S), "call": f(S), "sore": f(S), "foe": n(S), "first": jnp.zeros(S, jnp.int32), "known": jnp.zeros(S, jnp.int32),
    }
    seed = _seed(w.key)
    leader = n(Q)
    leader, trust, mem = follow.welcome_new(w, mem, leader, jnp.full(Q, .5, jnp.float32), seed, always=True)
    leader = follow.shed(w, mem, leader, trust)
    root, _, rank = stats(leader)
    head = follow.heads(w, mem, leader, rank, cfg)
    mem = {**mem, "boss": leader, "uid": jnp.where(p.alive, p.uid, -1), "home": p.site, "rank": rank, "root": root}
    w = w.replace(ppl=p.replace(leader=leader, trust=trust, rank=rank, root=root), sites=w.sites.replace(head=head))
    x = policy.features(w, cfg, mem)
    plan, z = policy.plans(w, mem, x, seed)
    order, _ = jobs.orders(w, leader, trust, plan, z)
    job = jobs.assign(w, leader, trust, order, seed)
    return w.replace(ppl=w.ppl.replace(plan=plan, job=job), learn=w.learn.replace(lead=mem))


def set_fixed_plan(w, on=True):
    """Baseline for comparisons: every leader uses the same constant split, no judgement, no temperament."""
    return w.replace(learn=w.learn.replace(lead={**w.learn.lead, "fixed": jnp.float32(on)}))


def _fresh_sites(w, g, mem):
    """Forget everything about settlement rows that now hold a different settlement."""
    s = w.sites
    new = s.uid != mem["suid"]
    h = jnp.clip(s.head, 0)
    came = jnp.where((s.head >= 0) & (mem["uid"][h] == w.ppl.uid[h]), mem["home"][h], -1)       # where its founder lived last week
    mem = {**mem, "suid": s.uid, "fare": jnp.where(new, .7, mem["fare"]),
           "calendar": seasons.carry(w, g, mem["calendar"], new, came, s.cell[jnp.clip(came, 0)]),
           "sum_x": jnp.where(new[:, None], 0., mem["sum_x"]), "raid_after": jnp.where(new, 0, mem["raid_after"])}
    return {**mem, **{k: jnp.where(new, 0., mem[k]) for k in _SITE_ZERO}}


def _tell(ev, *rows):
    """rows: (kind, where, cell, a, b, mag, urgency). One top-k over everything instead of a sort per kind; with too few
    places left this week the more urgent and then the bigger news is kept."""
    n = min(K.EVENTS_PER_STEP, sum(r[1].shape[0] for r in rows))
    cat = lambda i, t: jnp.concatenate([jnp.broadcast_to(jnp.asarray(r[i], t), r[1].shape) for r in rows])
    where, mag = cat(1, bool), jnp.clip(cat(5, jnp.float32), 0, 1)
    _, i = jax.lax.top_k(jnp.where(where, mag + cat(6, jnp.float32), -1.), n)
    fits = jnp.arange(n) < K.EVENTS_PER_STEP - ev.n
    return emit(ev, *[cat(k, jnp.int32)[i] for k in (0, 2, 3, 4)], mag[i], where[i] & fits)


def _season(w, mem, x, leader, root, z, seed, week, head):
    """Every thirteenth week: settle accounts, learn, imitate, start over."""
    p, s = w.ppl, w.sites
    S = s.alive.shape[0]
    grown = p.alive & (follow.age(p, w.step) >= GROWN)
    zbar = policy.site_mean(z, p.site, grown, S)
    h = jnp.clip(head, 0)
    xbar = mem["sum_x"] / jnp.maximum(mem["weeks"], 1.)[:, None]
    mem, adv = policy.learn(w, mem, x, xbar[jnp.clip(p.site[root[h]], 0)], zbar, p.temper[root[h]])

    # Leaders keep the hunches that paid; the poorer copy the creed and the succession custom of a better-off neighbour.
    live = mem["learning"] * (1 - mem["fixed"])
    creed = mem["creed"] + live * .12 * adv[jnp.clip(p.site, 0)][:, None] * mem["hunch"] * policy.hunch(p.uid, w.step - 1, seed) * grown[:, None]
    fare = mem["fare"]
    v = jnp.clip(s.link, 0)
    ok = (s.link >= 0) & s.alive[v] & (head[v] >= 0)
    k = jnp.argmax(jnp.where(ok, fare[v], -1.), 1)
    best = s.link[jnp.arange(S), k]
    better = jnp.where(ok.any(1), jnp.clip(fare[jnp.clip(best, 0)] - fare, 0, 1), 0.)
    model = head[jnp.clip(best, 0)]
    Q = p.alive.shape[0]
    who = jnp.where((head >= 0) & (better > .02) & (model >= 0), head, Q)
    copy = jnp.zeros(Q + 1).at[who].set(jnp.clip(2 * better, 0, .5), mode="drop")[:Q] * live
    from_ = jnp.zeros(Q + 1, jnp.int32).at[who].set(jnp.clip(model, 0), mode="drop")[:Q]
    creed = jnp.clip(.995 * (creed + copy[:, None] * (creed[from_] - creed)), -2, 2)
    u = lambda n: tree.unit(p.uid, w.step, week + n)
    custom = jnp.where((copy > 0) & (u(91) < copy), mem["custom"][from_], mem["custom"])
    custom = jnp.where((leader >= 0) & (u(92) < .12), custom[jnp.clip(leader, 0)], custom)
    custom = jnp.where(u(93) < .001, (u(94) * 3).astype(jnp.int32), custom)
    pop = s.pop.astype(jnp.float32)
    zero = jnp.zeros(S)
    return {**mem, "creed": creed, "custom": custom, "sum_x": mem["sum_x"] * 0, "x0": x, "sum_r": zero, "weeks": zero,
            "pop0": pop, "wealth0": policy.wealth(w)}


def step(w, cfg, g, key):
    mem, p0 = w.learn.lead, w.ppl
    Q, S = cfg.max_people, cfg.max_sites
    seed, week = _seed(w.key), _seed(key)
    was = {k: mem[k] for k in ("boss", "uid", "home", "rank", "root")}
    mem = _fresh_sites(w, g, mem)
    mem = {**mem, "calendar": seasons.remember(w, mem["calendar"])}

    # 1. the dead are replaced, children join a parent
    leader, trust, mem, dead1, heir1, _ = follow.succeed(w, mem, seed)
    leader, trust, mem = follow.welcome_new(w, mem, leader, trust, seed)
    root, _, rank = stats(leader)
    w = w.replace(ppl=p0.replace(trust=trust))
    head = follow.heads(w, mem, leader, rank, cfg)

    # 2. raids, then the raids' dead are replaced too
    w, leader, trust, mem, war = raid.raids(w, cfg, mem, leader, trust, head, week)
    p = w.ppl
    uid1 = jnp.where(p0.alive, p0.uid, -1)
    mem = {**mem, "boss": leader, "uid": uid1, "rank": rank, "trust": trust}
    w = w.replace(ppl=p.replace(trust=trust))
    leader, trust, mem, dead2, heir2, _ = follow.succeed(w, mem, seed)
    leader = jnp.where(p.alive, leader, -1)

    # 3. trust, then choice
    now = follow.fare_now(w)
    mem = {**mem, "fare": jnp.where(w.sites.alive, mem["fare"] + .08 * (now - mem["fare"]), mem["fare"])}
    news = jnp.where((w.sites.link >= 0), mem["threat"][jnp.clip(w.sites.link, 0)], 0.).max(1)
    mem = {**mem, "threat": jnp.clip(jnp.maximum(.97 * mem["threat"], .4 * news - .05), 0, 1)}
    trust, mem = follow.trust_step(w, mem, leader, trust)
    root, _, rank = stats(leader)
    head = follow.heads(w, mem, leader, rank, cfg)
    w = w.replace(ppl=p.replace(trust=trust))
    leader, trust, mem = follow.choose(w, cfg, g, mem, leader, trust, head, week, war["awe"])
    leader = follow.shed(w, mem, leader, trust)
    root, _, rank = stats(leader)
    head = follow.heads(w, mem, leader, rank, cfg)
    w = raid.tribute(w, cfg, leader, head)

    # 4. plans, orders, jobs
    x = policy.features(w, cfg, mem)
    plan, z = policy.plans(w, mem, x, seed)
    order, zz = jobs.orders(w, leader, trust, plan, z)
    job = jobs.assign(w, leader, trust, order, seed)
    living = w.sites.alive
    mem = {**mem, "sum_x": mem["sum_x"] + x, "sum_r": mem["sum_r"] + jnp.where(living, now, 0.), "weeks": mem["weeks"] + living}
    mem = jax.lax.cond((w.step + 1) % K.STEPS_PER_SEASON == 0,
                       lambda m: _season(w, m, x, leader, root, zz, seed, week, head), lambda m: m, mem)

    # 5. what the chronicle should know
    s = w.sites
    size = jnp.maximum(s.pop[jnp.clip(p.site, 0)], 1)
    level = jnp.where(rank >= RISE, jnp.floor(jnp.log(jnp.maximum(rank, 1) / RISE) / jnp.log(3.3) + 1e-4) + 1, 0).astype(jnp.int32)
    home0 = jnp.clip(was["home"], 0)
    died = (dead1 | (p0.alive & ~p.alive)) & (was["uid"] >= 0) & (was["rank"] >= 8)
    f = jnp.clip(war["foe"], 0)
    au, bu, fc = p0.uid[war["root"]], p0.uid[war["foe_root"]], jnp.clip(s.cell[f], 0)
    tall = jnp.maximum(mem["tall"] * .998, 0)
    hr = jnp.where(head >= 0, rank[jnp.clip(head, 0)], 0).astype(jnp.float32)
    fell = s.alive & (tall >= 24) & (hr < .45 * tall)
    same = p.alive & (was["uid"] == p.uid)
    old = was["root"]
    old_here = p.alive[old] & (p.uid[old] == was["uid"][old])
    forced = war["conquered"] | war["captive"]
    left = (same & (was["boss"] >= 0) & ~heir1 & ~heir2 & (rank >= 4) & ~forced
            & ((leader < 0) | (old_here & (root != root[old]) & (leader != was["boss"]))))
    joined = same & (was["boss"] < 0) & (leader >= 0) & (rank >= 4) & ~forced
    # A person makes one piece of news a week; a rise that coincides with a split is told the week after.
    risen = p.alive & (leader < 0) & (level > mem["peak"]) & ~left & ~died
    pick = lambda d, l, j, r: jnp.where(died, d, jnp.where(left, l, jnp.where(joined, j, r)))
    here = jnp.clip(s.cell[jnp.clip(p.site, 0)], 0)
    ev = _tell(
        w.ev,
        (pick(EV["leader_dies"], EV["split"], EV["merge"], EV["leader_rises"]), died | left | joined | risen,
         jnp.where(died, jnp.clip(s.cell[home0], 0), here), pick(was["uid"], was["uid"][old], p.uid[root], p.uid),
         pick(s.uid[home0], p.uid, p.uid, s.uid[jnp.clip(p.site, 0)]),
         pick(was["rank"] / (was["rank"] + jnp.maximum(s.pop[home0], 1.)) * 1.5,
              (rank + 1) / jnp.maximum(was["rank"][old] + 1, rank + 1), (rank + 1) / jnp.maximum(rank[root], 1),
              jnp.log2(1. + rank) / 12), 0.),
        (EV["conquest"], war["taken_by_me"], fc, au, bu, war["size"], 2.),
        (EV["raid"], war["go"] & ~war["bloodless"], fc, au, bu, war["mag"], 1.),
        (EV["collapse"], fell, jnp.clip(s.cell, 0), s.uid, -1, (1 - hr / jnp.maximum(tall, 1)) * tall / (tall + 40), 1.))
    mem = {**mem, "tall": jnp.where(fell | ~s.alive, hr, jnp.maximum(tall, hr)),
           "peak": jnp.maximum(mem["peak"], jnp.where((leader < 0) & ~left, level, 0))}

    fame = p.fame + .002 * jnp.where(rank >= 4, jnp.log2(1. + rank) * rank / (rank + size), 0.)
    mem = {**mem, "boss": leader, "uid": jnp.where(p.alive, p.uid, -1), "home": p.site, "rank": rank, "root": root, "trust": trust}
    return w.replace(ppl=p.replace(leader=leader, trust=trust, plan=plan, rank=rank, root=root, job=job, fame=fame),
                     sites=s.replace(head=head), learn=w.learn.replace(lead=mem), ev=ev)


def describe_leader(w, row):
    """Plain text on one person as a leader, from the numbers that drive them (host side, not for jit)."""
    import numpy as np
    p, mem = w.ppl, w.learn.lead
    row = int(row)
    if not bool(p.alive[row]):
        return "Dead."
    te, plan, rank = np.asarray(p.temper[row]), np.asarray(p.plan[row]), int(p.rank[row])
    words = {"curious": ("incurious", "curious"), "bold": ("timid", "bold"), "greedy": ("generous", "greedy"),
             "loyal": ("fickle", "loyal"), "patient": ("impatient", "patient"), "harsh": ("gentle", "harsh"),
             "wander": ("home-loving", "restless"), "teach": ("secretive", "fond of teaching")}
    big = [i for i in np.argsort(-np.abs(te), kind="stable")[:2] if abs(te[i]) > .15]
    who = " and ".join(words[TEMPERS[i]][int(te[i] > 0)] for i in big) or "even-tempered"
    direct = int((np.asarray(p.leader) == row).sum())
    top = np.argsort(-plan, kind="stable")[:3]
    lead = f"Leads {rank} people, {direct} of them directly" if rank else "Leads nobody"
    under = "" if int(p.leader[row]) < 0 else f" Follows another leader with {round(100 * float(p.trust[row]))}% trust."
    custom = CUSTOMS[int(mem["custom"][row])]
    push = te @ policy.NATURE
    lean = int(np.argmax(push))
    why = f" Temperament pushes labour toward {PLAN[lean]}." if push[lean] > .25 else ""
    site = int(p.site[row])
    war = " Is calling people to arms." if int(w.sites.head[site]) == row and float(mem["muster"][site]) > 0 else ""
    return (f"{who.capitalize()}. {lead}.{under}{war} Would put " + ", ".join(f"{round(100 * plan[i])}% on {PLAN[i]}" for i in top)
            + f".{why} The group's custom is that the {custom} takes over.")
