"""One body at a time: age, food, warmth, sickness, work, death."""
import jax
import jax.numpy as jnp

from ..core import config as K
from ..core.det import segcount, segsum
from ..core.names import EV, J, P, T
from .graves import FED, WARM
from .tools import hash01, seg_best, seg_mean

CAUSES = ["unknown", "old age", "infancy", "hunger", "cold", "illness", "sun", "accident", "childbirth",
          "journey", "violence", "heat", "foul air and water", "falling walls", "flood", "fire and ash"]
CA = {n: i for i, n in enumerate(CAUSES)}
YEAR = K.STEPS_PER_YEAR

# Yearly chance of a fatal accident, and share of the week spent under the open sky, by job.
_RISK = {"rest": .0005, "farm": .001, "forage": .003, "wood": .005, "mine": .010, "haul": .003, "build": .004,
         "work": .002, "invent": .002, "fight": .008}
_OUT = {"rest": .25, "farm": 1., "forage": .8, "wood": .5, "mine": .3, "haul": 1., "build": .8, "work": .2,
        "invent": .2, "fight": .7}
RISK = jnp.array([_RISK[j] for j in J])
OUTDOORS = jnp.array([_OUT[j] for j in J])


def women(uid):
    """Sex is not stored: it is a fixed property of the uid."""
    return hash01(uid, 77) < .5


def age_years(w):
    return jnp.maximum(w.step - w.ppl.born, 0) / YEAR


def vigour(w):
    """0..1 capacity to work: children help from six, bodies fade after fifty, the weak do little."""
    a = age_years(w)
    grow, fade = jnp.clip((a - 6) / 10, 0, 1), 1 - .65 * jnp.clip((a - 48) / 27, 0, 1)
    return jnp.where(w.ppl.alive, grow * fade * jnp.clip((w.ppl.health - .1) / .6, 0, 1), 0.)


def appetite(w):
    a = age_years(w)
    return jnp.where(w.ppl.alive, .35 + .65 * jnp.clip(a / 14, 0, 1), 0.)


def food_need(w):
    return segsum(appetite(w), jnp.where(w.ppl.alive, w.ppl.site, -1), w.sites.alive.shape[0])


def labour(w):
    """[S, N_JOBS] effective worker-weeks: a healthy untrained adult gives 0.6, a master 1.6."""
    p, S = w.ppl, w.sites.alive.shape[0]
    job = jnp.clip(p.job, 0, K.N_JOBS - 1)
    s = jnp.where(job == 0, 0., jnp.take_along_axis(p.skill, job[:, None], 1)[:, 0])
    seg = jnp.where(p.alive & (p.site >= 0), p.site * K.N_JOBS + job, -1)
    return segsum(vigour(w) * (.6 + s), seg, S * K.N_JOBS).reshape(S, K.N_JOBS)


def rations(w):
    """Each person's share of enough food. The site average is `sites.fed`; who gets less is up to its head.

    A greedy head feeds rank first, a harsh one lets children go short, a loyal one shares.
    """
    p, st, S = w.ppl, w.sites, w.sites.alive.shape[0]
    head = st.head
    has = (head >= 0) & p.alive[jnp.clip(head, 0)]
    ht = jnp.where(has[:, None], p.temper[jnp.clip(head, 0)], 0.)
    s = jnp.clip(p.site, 0)
    greed = jnp.clip(.25 + .5 * ht[:, T["greedy"]] - .25 * ht[:, T["loyal"]], 0, 1)[s]
    child = jnp.clip(1 - age_years(w) / 14, 0, 1)
    claim = 1 + greed * jnp.tanh(p.rank / 4) - .35 * jnp.clip(ht[:, T["harsh"]], -.4, 1)[s] * child
    need = appetite(w)
    seg = jnp.where(p.alive, p.site, -1)
    mean = segsum(claim * need, seg, S) / jnp.maximum(segsum(need, seg, S), .1)
    return jnp.clip(st.fed[s] * claim / jnp.maximum(mean[s], .2), 0, 1)


def clothed(w):
    """[S] 0..1 how well the people of each site can cover themselves: 6 kg of something woven each is plenty."""
    pr = w.mats.props
    woven = (pr[:, P["fibrous"]] > .5) & (pr[:, P["food"]] < .02) & w.mats.alive
    return jnp.clip((w.sites.stock * woven).sum(1) / (.006 * jnp.maximum(w.sites.pop, 1)), 0, 1)


def weather_wear(w):
    """Weekly health lost to each stress, [Q] arrays keyed by cause."""
    p, st, s = w.ppl, w.sites, jnp.clip(w.ppl.site, 0)
    c = jnp.clip(st.cell[s], 0)
    a = age_years(w)
    frail = 1 + .8 * jnp.exp(-a / 3) + jnp.clip((a - 55) / 25, 0, 1.2)
    roof = jnp.clip(st.house / jnp.maximum(st.pop, 1), 0, 1)[s]
    out = OUTDOORS[jnp.clip(p.job, 0, K.N_JOBS - 1)]
    temp = w.sky.temp[c]
    chill = jnp.clip((12 - temp) / 35, 0, 1.6)
    bitter = jnp.clip((-20 - temp) / 35, 0, 8)      # no hearth helps those who work outside in this
    cold = .16 * chill * (1 - st.warm[s]) * (1 - .4 * roof) + .012 * bitter * (1 + bitter) * out
    heat = .05 * jnp.clip((temp - 33) / 12, 0, 20) * (1 - .5 * roof)
    shade = 1 - .55 * w.life.forest[c]
    sun = .042 * w.sky.uv[c] * shade * (out * .8 + .7 * (1 - roof)) * (1 - .65 * clothed(w)[s])
    foul = .02 * w.life.dirt[c] + .03 * w.sky.ash[c]
    hungry = 1 - rations(w)
    return {"hunger": .13 * hungry**1.6 * (1 + .25 * (frail - 1)) * (.55 + .9 * hash01(p.uid, 6)), "cold": cold * frail, "heat": heat * frail,
            "sun": sun, "foul air and water": foul * frail}, frail


def frailty_from(w, book):
    """[Q] cause named when somebody already broken dies in a week that was not itself hard: what this place went
    through over the last half year, else age, else some ailment."""
    s = jnp.clip(w.ppl.site, 0)
    short, chilled = 1 - book[s, FED], 1 - book[s, WARM]
    worn = jnp.where(age_years(w) >= 50, CA["old age"], CA["illness"])
    return jnp.where(jnp.maximum(short, chilled) < .15, worn, jnp.where(short >= chilled, CA["hunger"], CA["cold"]))


def live_and_die(w, key, mum_row, book):
    """Health for one week, then who dies of what. Returns (health, died, cause)."""
    p = w.ppl
    Q = p.alive.shape[0]
    u = jax.random.uniform(key, (3, Q))
    a = age_years(w)
    s = jnp.clip(p.site, 0)
    loss, frail = weather_wear(w)
    sick = u[0] < .6 * w.life.plague[s]
    # Some constitutions shrug off what kills others.
    loss["illness"] = jnp.where(sick, (.05 + .42 * u[1]**2) * frail * (.4 + 1.2 * hash01(p.uid, 5)), 0.)
    total = jnp.nan_to_num(sum(loss.values()))
    best = 1 - .45 * jnp.clip((a - 40) / 45, 0, 1)
    h = jnp.nan_to_num(jnp.clip(p.health + .07 * (best - p.health) - total, 0, 1), nan=.5)

    orphan = (a < 4) & (p.mum >= 0) & (mum_row < 0)
    base = {"old age": (.003 + .011 * jnp.exp(jnp.clip((a - 58) / 9, -8, 6))) / YEAR,
            "infancy": (.13 * jnp.exp(-a / .9) + .012 * jnp.exp(-a / 5)) / YEAR * (2 - h) * jnp.where(orphan, 3., 1.),
            "accident": RISK[jnp.clip(p.job, 0, K.N_JOBS - 1)] / YEAR * (1 + .8 * p.temper[:, T["bold"]])
            * jnp.where(a > 8, 1., .3)}
    # A worn body gives out sooner or later; sooner while it goes unfed.
    collapse = .45 * jnp.clip(1 - h / .28, 0, 1)**2 + .012 * (1 - h)**4 + jnp.nan_to_num(.02 * ((1 - rations(w)) * (1 - h))**2)
    names = list(loss)
    worst = jnp.argmax(jnp.stack([loss[n] for n in names]), 0)
    why = jnp.where(total > .004, jnp.array([CA[n] for n in names])[worst], frailty_from(w, book))
    pr = [base["old age"], base["infancy"], base["accident"], collapse]
    cum = jnp.cumsum(jnp.stack(pr), 0)
    cum = cum / jnp.maximum(1, cum[-1])
    died = p.alive & (u[2] < cum[-1])
    k = jnp.sum(u[2] >= cum, 0)
    cause = jnp.select([k == 0, k == 1, k == 2], [jnp.where(a >= 50, CA["old age"], CA["illness"]), CA["infancy"], CA["accident"]], why)
    return jnp.where(p.alive, h, p.health), died, cause


def disaster(w, g):
    """This week's quakes, floods, eruptions and fires, as `nature` told them, where people live.
    Returns ([S] chance that one person there dies of it, [S] cause)."""
    st, ev = w.sites, w.ev
    x = jnp.asarray(g.xyz)
    km = K.RADIUS_KM * jnp.sqrt(jnp.maximum(2 - 2 * x[jnp.clip(st.cell, 0)] @ x[jnp.clip(ev.cell, 0)].T, 0))
    live = (jnp.arange(ev.kind.shape[0]) < ev.n) & (ev.a < 0) & (ev.cell >= 0)
    near = lambda kind, reach: jnp.where(live & (ev.kind == EV[kind]), ev.mag.clip(0, 1) * jnp.exp(-(km / reach)**2), 0.)
    # `nature` scales a quake's mag as (M - 5) / 4; the ruptured patch has 10^(M - 4) km2, and shaking fades from its rim.
    M = 5 + 4 * ev.mag
    rim = jnp.sqrt(10**(M - 4) / jnp.pi)
    shook = jnp.where(live & (ev.kind == EV["quake"]),
                      jnp.clip((M - 5) / 2.6, .15, 1) * jnp.exp(-jnp.maximum(km - rim, 0) / 11), 0.).max(1)
    roof = jnp.clip(st.house / jnp.maximum(st.pop, 1), 0, 1)
    # It is not the shaking that kills but the roof: people in the open hardly suffer.
    p = jnp.stack([.20 * jnp.clip(shook - .3, 0, 1)**2 * (.1 + .9 * roof), .10 * near("flood", 8.).max(1),
                   jnp.maximum(.5 * near("eruption", 22.).max(1), .015 * near("fire", 9.).max(1))])
    return p.max(0), jnp.array([CA["falling walls"], CA["flood"], CA["fire and ash"]])[jnp.argmax(p, 0)]


def on_death(w, died):
    """Repair everything that pointed at people who just died; call after `ppl.alive` is cleared for `died`.

    Followers pass to the nearest living person above. When the top of a tree dies, the direct follower with most
    people below them inherits and the others follow the heir with shaken trust, so no tree ever dangles. The dead
    row keeps its own rank, leader and root, so a caller can still see who was lost (see `died_now`).
    """
    p, st = w.ppl, w.sites
    Q, S = p.alive.shape[0], st.alive.shape[0]
    me = jnp.arange(Q, dtype=jnp.int32)
    gone = ~p.alive
    up = jnp.where(gone & (p.leader >= 0), p.leader, me)
    for _ in range(8):
        up = up[up]
    lost = p.alive & (p.leader >= 0) & gone[jnp.clip(p.leader, 0)]
    top = up[jnp.clip(p.leader, 0)]
    orphan = lost & gone[top]
    heir = seg_best(p.rank + p.trust + .01 * jnp.clip(p.fame, 0, 50), top, Q, orphan)
    mine = heir[top]
    leader = jnp.where(lost, jnp.where(orphan, jnp.where(mine == me, -1, mine), top), p.leader)
    trust = jnp.where(lost, p.trust * jnp.where(orphan, .6, .85), p.trust)
    r = jnp.clip(p.root, 0)
    root = jnp.where(p.alive & gone[r], jnp.where(heir[r] >= 0, heir[r], me), p.root)
    root = jnp.where(p.alive & (leader < 0), me, root)
    here = seg_best(p.rank + p.trust + .01 * jnp.clip(p.fame, 0, 50), p.site, S,
                    p.alive & (age_years(w) >= 14))
    bad = (st.head >= 0) & gone[jnp.clip(st.head, 0)]
    return w.replace(ppl=p.replace(leader=leader.astype(jnp.int32), trust=trust, root=root.astype(jnp.int32)),
                     sites=st.replace(head=jnp.where(bad, here, st.head)))


def kill(w, died, cause="violence"):
    """End the lives in `died` [Q] bool. `cause` is a name from CAUSES or an int array of indices into it."""
    p, S = w.ppl, w.sites.alive.shape[0]
    died = died & p.alive
    cause = jnp.broadcast_to(jnp.asarray(CA[cause] if isinstance(cause, str) else cause), died.shape)
    note = jnp.zeros_like(p.skill).at[:, 0].set(w.step + 1).at[:, 1].set(cause)
    p = p.replace(alive=p.alive & ~died, health=jnp.where(died, 0., p.health),
                  skill=jnp.where(died[:, None], note, p.skill))
    w = jax.lax.cond(died.any(), lambda w: on_death(w, died), lambda w: w, w.replace(ppl=p))
    return w.replace(sites=w.sites.replace(pop=segcount(w.ppl.site, S, w.ppl.alive)))
