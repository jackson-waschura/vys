"""Invention: people change machines they understand, or odd things standing in the yard, and see what happens.

    init(w, cfg, g), step(w, cfg, g, key)
    mutate(key, design, open_parts, stuff, net=None), join          changes to a design, blind or guided
    kind_of(profile, design) / kind_text(k)                         a kind of machine is what it does and what drives it
    name_design(design, profile, person, place)                     host-side names from what was measured
    report(w) -> dict                                               running tallies, for tools and the curious

One week: `cfg.protos / cfg.invent_every` prototypes are shared out over all sites by the hours people spend inventing,
their curiosity and how much is wanted there. Each starts from a machine someone there understands, from something
standing in the yard or seen in the yard of a neighbour, or from two or three blocks; gets one to four changes; and is put to the test (workshop.evaluate).
What beats the yard's best of its niche takes its place. A contraption that has stopped improving (the better it is, the
less anybody waits for that) and would serve the place, with the hands it has to spare, clearly better than anything known there has its useless blocks taken off and is shown to everybody: it enters the library, and its maker understands it.
Every cfg.invent_every weeks know-how goes round, fades, and lost blueprints are struck out.

All memory lives in w.learn.invent, a dict of arrays with one row per site, plus the network of `hunch`.
"""
import jax
import jax.numpy as jnp

from ..core import config as K, know as kn
from ..core.det import segsum
from ..core.events import emit
from ..core.names import E, EV, J, N_PARTS, T
from ..core.state import Design
from ..economy.blend import weights
from ..economy.needs import UNIT, gap as gap_of
from ..workshop import evaluate, join
from . import edits, hunch, library, means, spread, yard
from .edits import flat, unflat
from .naming import kind_of, kind_text, name_design

__all__ = ["init", "step", "mutate", "join", "kind_of", "kind_text", "name_design", "report", "kinds_now"]

CANDIDATES = 12           # changes a person turns over in mind before making one
PER_HAND = 2.             # prototypes a worker-week of inventing is good for
VISIT = .15               # share of ideas that come from a contraption seen at a neighbour's, where people come and go
PATIENCE = 10             # fruitless tries before a contraption counts as finished
CHORE = .3                # weight of work that machines do already, against work still missed: nobody builds a second mill beside a good one
TIDY = 16                 # then this many tries at leaving things off, before it is shown
BETTER = 1.5              # a new machine must serve this much better than what is known, or
LEAST = (.15, .008)       # at least by this many worker-weeks a week, and all there is work for by this share of everybody's time
N_KINDS = 64              # source of power, main work, and whether it does a second job


def per_week(cfg):
    p = -(-cfg.protos // cfg.invent_every)
    return p, max(1, p // 8)


def init(w, cfg, g=None):
    S = cfg.max_sites
    mem = dict(uid=jnp.full(S, -1, jnp.int32), weeks=jnp.zeros(S, jnp.int32), air=jnp.zeros((S, K.N_PROBES)).at[:, 0].set(1.),
               usual=jnp.zeros((S, K.N_MATS)), damp=jnp.zeros(S), need=jnp.zeros((S, K.N_EFFECTS)), hot=jnp.zeros(S), price=jnp.full(S, 2.), hands=jnp.zeros(S),
               stands=jnp.full((S, K.MACHINE_SLOTS), -1, jnp.int32), stood=jnp.zeros((S, K.MACHINE_SLOTS), jnp.int32),
               earns=jnp.zeros((S, K.MACHINE_SLOTS)),                     # what each kind in the yard has done; written by `economy`
               yard=yard.fresh(S), have=jnp.zeros((S, yard.N_NICHE)),
               known=jnp.zeros((S, K.KNOW_WORDS), jnp.uint32), top=jnp.zeros((S, K.KNOW_WORDS), jnp.uint32),
               met=jnp.zeros((S, N_PARTS), bool), live=jnp.zeros(cfg.max_designs, jnp.int32), last=jnp.full(cfg.max_designs, -1, jnp.int32),
               built=jnp.zeros(cfg.max_designs, bool), kinds=jnp.zeros(N_KINDS, bool), hunch=hunch.fresh(jax.random.fold_in(w.key, 0x1D)),
               trust=jnp.float32(2.), tries=jnp.zeros(2, jnp.int32), wins=jnp.zeros(2, jnp.int32),
               learned=jnp.zeros(3, jnp.int32), ideas=jnp.int32(0))
    return w.replace(learn=w.learn.replace(invent=mem))


def _places(w, mem):
    """Moves each site's year of weather and stores on by a week and clears the yard of places that are new."""
    si, S = w.sites, w.sites.alive.shape[0]
    cell = jnp.clip(si.cell, 0)
    gone = si.uid != mem["uid"]
    weeks = jnp.where(gone, 0, mem["weeks"])
    r = jnp.maximum(1 / 40, 1 / (weeks + 1.))[:, None]
    now = weights(w.water.speed[cell], w.sky.wind[cell], w.sky.temp[cell])
    air = jnp.where(gone[:, None], now, mem["air"])
    usual = jnp.where(gone[:, None], 0., mem["usual"])
    # work there is to save by each kind of machine: what is still missed, and what the present ones take off people's hands
    calls = gap_of(si.want, jnp.where(si.alive, si.pop, 0)) + CHORE * si.output * UNIT
    need = jnp.where(gone[:, None], calls, mem["need"])
    moist = w.water.moist[cell]                               # how wet the soil is over the year; `economy` asks what grows here
    damp = jnp.where(gone, moist, mem.get("damp", moist))
    wood = jnp.minimum(si.value[:, K.WOOD], 20)               # what a tonne of fuel is worth here
    price = jnp.where(gone, wood, mem["price"])
    idle = si.labour[:, J["work"]]                            # people free to mind machines
    hands = jnp.where(gone, idle, mem["hands"])
    zero = lambda x: jnp.where(gone.reshape(-1, *[1] * (x.ndim - 1)), jnp.zeros((), x.dtype), x)
    return {**mem, "uid": si.uid, "weeks": weeks + 1, "air": air + (now - air) * r, "usual": usual + ((si.stock > means.TRIFLE) - usual) * r,
            **({"damp": damp + (moist - damp) * r[:, 0]} if "damp" in mem else {}),      # a world saved before this was kept has none
            "need": need + (calls - need) * r, "price": price + (wood - price) * r[:, 0], "hands": hands + (idle - hands) * r[:, 0],
            "yard": yard.clear(mem["yard"], gone), **{k: zero(mem[k]) for k in ("have", "hot", "known", "top", "met")}}


def _mood(w, mem):
    """[S, 8] 0..1 how much people think about each kind of work: what is missed most, then what eats their days though it is met."""
    chore = 1 - jnp.exp(-3 * mem["need"] / jnp.maximum(w.sites.pop, 1)[:, None])
    return jnp.maximum(w.sites.want, .6 * chore)


def _share_out(w, mem, key, n):
    """Which site each of n prototypes is made at (-1: nobody had the time)."""
    si = w.sites
    L = si.labour
    # whoever does a job all day now and then thinks of an easier way, whatever the job is
    hours = L[:, J["invent"]] + .02 * (L.sum(1) - L[:, J["invent"]]) + .004 * si.pop
    head = jnp.where(si.head >= 0, w.ppl.temper[jnp.clip(si.head, 0), T["curious"]], 0.)
    load = hours * jnp.exp(.5 * head) * (.35 + _mood(w, mem).max(1)) * si.alive * PER_HAND
    c = jnp.cumsum(load)
    u = (jnp.arange(n) + jax.random.uniform(key)) / n * jnp.maximum(c[-1], n)
    s = jnp.searchsorted(c, u, side="right")
    return jnp.where(u < c[-1], jnp.minimum(s, si.alive.shape[0] - 1), -1).astype(jnp.int32)


def _prototype(key, w, mem, mood, s, who, tidy, lib_flat, lib_moves, lib_parts, fits, trust, go):
    """One prototype at site s by person `who`. -> dict(blocks, parent, looks, valid, guided)"""
    si, S, D = w.sites, w.sites.alive.shape[0], w.lib.alive.shape[0]
    k = jax.random.split(key, 9)
    s, q = jnp.clip(s, 0), jnp.clip(who, 0)
    air, want = mem["air"][s], mood[s]
    curious = w.ppl.temper[q, T["curious"]]
    # what it is for: mostly what is missed most, sometimes just to see something turn
    aim = jax.random.categorical(k[0], jnp.concatenate([1.6 * jnp.log(want + .06), jnp.array([-1.6]) + .6 * curious]))

    # now and then it is something seen standing at a neighbour's
    kv = jax.random.split(jax.random.fold_in(key, 77))
    l = jax.random.categorical(kv[0], jnp.where(si.link[s] >= 0, jnp.log(jnp.maximum(go[s], 1e-9)), -jnp.inf))
    away = (si.link[s, l] >= 0) & (tidy < 0) & (jax.random.uniform(kv[1]) < VISIT * (1 - jnp.exp(-4 * go[s].sum())))
    own = jax.tree.map(lambda x: x[s], mem["yard"])
    y = jax.tree.map(lambda x: x[jnp.where(away, jnp.clip(si.link[s, l], 0), s)], mem["yard"])
    ch = jnp.arange(yard.N_NICHE) // 4
    z_yard = jnp.where(y["q"] > 0, 2.2 * (ch == aim) + .8 * (ch == yard.TURN) - .7 * jnp.log1p(y["tries"] / 25), -jnp.inf)
    here, mine = kn.unpack(mem["known"][s], D), kn.unpack(w.ppl.know[q], D)
    fine = kn.unpack(mem["top"][s], D)
    # what would do the job if only its stuff were to be had is worth trying in other stuff
    short = ((w.lib.prof.mass > .5) & ~(mem["usual"][s] > .15)).any(-1)
    does = jnp.concatenate([jnp.einsum("p,dpe->de", air, w.lib.prof.effect) > 0, (w.lib.prof.power @ air > 0)[:, None]], 1)[:, aim]
    z_lib = jnp.where((here | mine) & w.lib.alive, 1.6 * does + .8 * mine + .8 * (fine | (does & short)) - 1.2, -jnp.inf)
    # where nothing at hand does anything of the sort, a spindle is no better a beginning than bare sticks
    none = ~((z_yard > -jnp.inf) & (ch == aim)).any() & ~((z_lib > -jnp.inf) & does).any()
    z_new = jnp.array([-.4 + .5 * curious + 2.2 * none])
    z = jnp.concatenate([z_yard, z_lib, z_new])
    i, i2 = jax.random.categorical(k[1], z, shape=(2,))

    avail = means.in_stock(si.stock[s], w.mats) | (means.in_stock(mem["usual"][s] - .5, w.mats))
    met = mem["met"][s] | (lib_parts & mine[:, None]).any(0)
    open_ = means.parts_open(avail, fits, met)
    stuff = avail * (.12 + fits)                              # a gear is made of something tough, if there is any
    any_ = avail.any()
    seed = edits.grow_seed(k[2], open_, stuff)

    def take(i):
        a = jnp.where(i < yard.N_NICHE, yard.unpack(y["blocks"][jnp.clip(i, 0, yard.N_NICHE - 1)]),
                      jnp.where(i < yard.N_NICHE + D, lib_flat[jnp.clip(i - yard.N_NICHE, 0, D - 1)], seed))
        m = jnp.where(i < yard.N_NICHE, yard.moving(y["blocks"][jnp.clip(i, 0, yard.N_NICHE - 1)]),
                      jnp.where(i < yard.N_NICHE + D, lib_moves[jnp.clip(i - yard.N_NICHE, 0, D - 1)], False))
        p = jnp.where(i < yard.N_NICHE, y["parent"][jnp.clip(i, 0, yard.N_NICHE - 1)],
                      jnp.where(i < yard.N_NICHE + D, jnp.stack([i - yard.N_NICHE, jnp.full((), -1, i.dtype)]), -1))
        return a, p.astype(jnp.int32), m
    (a, p, moves), (b, p2, _) = take(i), take(i2)
    two = (jax.random.uniform(k[3]) < .12) & (i != i2) & (i < yard.N_NICHE + D)
    a = jnp.where(two, flat(join(k[4], unflat(a), unflat(b))), a)
    p = jnp.where(two, jnp.stack([p[0], jnp.where(p2[0] == p[0], p[1], p2[0])]), p)
    a, swapped = edits.in_local_stuff(k[5], a, avail, stuff)
    base = jnp.where((i < yard.N_NICHE) & ~away, i, -1)

    # one to four changes, fewer more often; none at all is enough where the stuff or the pairing is new already
    n = jnp.searchsorted(1 - .5 ** jnp.arange(1, edits.MOST), jax.random.uniform(k[6])) + 1 - ((two | swapped) & (jax.random.uniform(k[7]) < .4))
    guided = jax.random.uniform(k[8]) < .75

    def change(a, x):
        j, k = x
        ks = jax.random.split(k)
        c = edits.ideas(ks[1], CANDIDATES, a, open_, stuff)
        look = jax.vmap(lambda c: edits.look(c, a, fits, aim, moves))(c)
        liking = trust * guided * hunch.odds(mem["hunch"]["net"], look)
        pick = jnp.where(guided & (trust > 0), jax.random.categorical(ks[0], liking), 0)
        new = edits.carry_out(jax.tree.map(lambda v: v[pick], c), a)
        new = jnp.where(j < n, new, a)
        return new, (look[pick], (j < n) & (new != a).any())
    a, (looks, did) = jax.lax.scan(change, a, (jnp.arange(edits.MOST), jax.random.split(k[4], edits.MOST)))
    # somebody else's turn: is all of it needed? Idle blocks come off, a few or all of them, and now and then one that moves
    full = yard.unpack(own["blocks"][jnp.clip(tidy, 0)])
    u = jax.random.uniform(jax.random.fold_in(k[8], 1), (K.N_BLOCKS + 1,))
    off = u[:-1] < jnp.where(yard.moving(own["blocks"][jnp.clip(tidy, 0)]), .06, jnp.array([.08, .2, .5, 1.])[(u[-1] * 4).astype(jnp.int32)])
    tidying = tidy >= 0
    a = edits.fallen(jnp.where(tidying, jnp.where(off, 0, full), a))
    p, base = jnp.where(tidying, own["parent"][jnp.clip(tidy, 0)], p), jnp.where(tidying, tidy, base)
    did, guided = did & ~tidying, guided & ~tidying
    return dict(blocks=a, parent=p, looks=looks, did=did, guided=guided, base=base, ok=(any_ | tidying) & (a[0] > 0).any(), tidying=tidying)


def _ripe(w, mem, n):
    """Contraptions that have stopped improving and would clearly serve their place better than what is known there.
    -> ((site, niche, yes) of the n most worth tidying up, (site, niche, yes, least worth) of the n tidy ones most worth showing)"""
    y = mem["yard"]
    u, add = yard.saving(y["g"], y["heat"], y["run"], y["make"], mem["need"][:, None], mem["hot"][:, None], mem["price"][:, None], mem["hands"][:, None])
    main = jnp.argmax(add, -1) == jnp.arange(yard.N_NICHE) // 4
    # a tool for one pair of hands is no small thing in a big town: there is work for many like it
    what = jnp.minimum(jnp.arange(yard.N_NICHE) // 4, K.N_EFFECTS - 1)
    copies = jnp.clip(mem["need"][:, what] / jnp.maximum(y["g"][:, jnp.arange(yard.N_NICHE), what], 1e-6), 1, 50)
    bar = jnp.maximum(BETTER * mem["have"], mem["have"] + LEAST[0] + LEAST[1] * w.sites.pop[:, None] / copies)
    good = (y["q"] > 0) & main & w.sites.alive[:, None] & (u > bar)
    # the better it is than what is known, the sooner it is called finished
    rested = y["tries"] - (jnp.where(mem["have"] > 0, PATIENCE, PATIENCE // 2) * jnp.clip(bar / jnp.maximum(u, 1e-6), 0, 1)).astype(jnp.int32)
    z = u / (.5 + mem["have"])

    def best(ok):
        v, i = jax.lax.top_k(jnp.where(ok, z, 0.).reshape(-1), n)
        return i // yard.N_NICHE, i % yard.N_NICHE, v > 0
    s, m, yes = best(good & (rested >= TIDY))
    return best(good & (rested >= 0) & (rested < TIDY)), (s, m, yes, bar[s, m])


def _admit(w, mem, prof, blocks, s, niche, go, bar, people):
    """Contraptions [A] that pass the show enter the library."""
    lib, D, A = w.lib, w.lib.alive.shape[0], s.shape[0]
    y = jax.tree.map(lambda x: x[s, niche], mem["yard"])
    g, heat, _, run, make = jax.vmap(yard.at_place)(prof, mem["air"][s])
    u, _ = yard.saving(g, heat, run, make, mem["need"][s], mem["hot"][s], mem["price"][s], mem["hands"][s])
    who = jnp.where((y["who"] >= 0) & w.ppl.alive[jnp.clip(y["who"], 0)] & (w.ppl.uid[jnp.clip(y["who"], 0)] == y["who_uid"])
                    & (w.ppl.site[jnp.clip(y["who"], 0)] == s), y["who"], people[0, s])
    # the same blueprint thought of twice is one blueprint
    same = (lib.alive & (flat_lib(lib) == blocks[:, None]).all((-1, -2)))                 # [A, D]
    old = same.any(1)
    twice = (jnp.arange(A)[:, None] > jnp.arange(A)) & (blocks[:, None] == blocks[None]).all((-1, -2)) & go[None]
    good = go & prof.ok & (u > .97 * bar) & (who >= 0) & ~twice.any(1)
    free = jnp.argsort(lib.alive, stable=True)[:A]
    fresh = good & ~old
    at = jnp.cumsum(fresh) - 1
    slot = jnp.where(fresh, free[jnp.clip(at, 0, A - 1)], jnp.argmax(same, 1))
    room = ~lib.alive[slot] | old
    good, fresh = good & room, fresh & room
    put = jnp.where(fresh, slot, D)
    w_ = lambda x, v: x.at[put].set(v.astype(x.dtype), mode="drop")
    p = jnp.clip(who, 0)
    design = jax.vmap(unflat)(blocks)
    par = jnp.where((y["parent"] >= 0) & lib.alive[jnp.clip(y["parent"], 0)], y["parent"], -1)
    lib = lib.replace(alive=w_(lib.alive, fresh), design=jax.tree.map(w_, lib.design, design), prof=jax.tree.map(w_, lib.prof, prof),
                      parent=w_(lib.parent, par), maker=w_(lib.maker, who), maker_uid=w_(lib.maker_uid, w.ppl.uid[p]), site=w_(lib.site, s),
                      step=w_(lib.step, jnp.broadcast_to(w.step, s.shape)), knowers=w_(lib.knowers, jnp.ones(A)))
    know = w.ppl.know
    for a in range(A):                                       # A is 1 or 2 on small tiers; two may belong to one person
        r = jnp.where(good[a], who[a], know.shape[0])
        know = know.at[r].set(know[p[a]] | kn.bit(slot[a], know.shape[1]), mode="drop")
    kind = kind_of(prof, jax.vmap(yard.has_handle)(design))
    first = fresh & ~mem["kinds"][kind] & ~((jnp.arange(A)[:, None] > jnp.arange(A)) & (kind[:, None] == kind) & fresh[None]).any(1)
    # importance: how much of the place's work it would take over, against what was known before
    mag = jnp.clip(1.2 * (u - mem["have"][s, niche]) / (.06 * w.sites.pop[s] + .6), .05, 1)
    ev = emit(w.ev, jnp.where(first, EV["first_of_kind"], EV["invention"]), w.sites.cell[s], slot, w.ppl.uid[p], jnp.where(first, .4 + .6 * mag, mag), fresh)
    fame = segsum(jnp.where(fresh, .3 + mag + 2. * first, 0.), jnp.where(fresh, who, -1), w.ppl.fame.shape[0])
    w = w.replace(lib=lib, ev=ev, ppl=w.ppl.replace(know=know, fame=w.ppl.fame + fame))

    # what stays in the yard are now copies of a known machine; a failed show is taken apart
    S = w.sites.alive.shape[0]
    yd, cellof = mem["yard"], s * yard.N_NICHE + niche
    yes, no = jnp.where(good, cellof, S * yard.N_NICHE), jnp.where(go & ~good & ~twice.any(1) & (room | ~prof.ok), cellof, S * yard.N_NICHE)
    shape = lambda k: (S * yard.N_NICHE, *yd[k].shape[2:])
    yd = {**yd, "parent": yd["parent"].reshape(shape("parent")).at[yes].set(jnp.stack([slot, jnp.full(A, -1)], 1).astype(jnp.int32), mode="drop").reshape(yd["parent"].shape),
          "q": yd["q"].reshape(-1).at[no].set(0., mode="drop").reshape(yd["q"].shape)}
    have = mem["have"].reshape(-1).at[yes].set(u, mode="drop").reshape(mem["have"].shape)
    kinds = mem["kinds"].at[jnp.where(fresh, kind, N_KINDS)].set(True, mode="drop")
    known = mem["known"]
    for a in range(A):
        b = kn.bit(jnp.where(good[a], slot[a], -1), known.shape[1])
        known, top = known.at[s[a]].set(known[s[a]] | b), mem["top"].at[s[a]].set(mem["top"][s[a]] | b)
        mem = {**mem, "top": top}
    last = mem["last"].at[put].set(w.ppl.uid[p], mode="drop")
    return w, {**mem, "yard": yd, "have": have, "kinds": kinds, "known": known, "last": last, "ideas": mem["ideas"] + fresh.sum()}


def flat_lib(lib):
    D = lib.alive.shape[0]
    return jnp.stack([x.reshape(D, K.N_BLOCKS) for x in (lib.design.part, lib.design.orient, lib.design.mat)], 1)


def _round(w, mem, cfg, key):
    """Know-how goes round, fades and dies; then everybody takes stock of what they can make."""
    S, D = cfg.max_sites, cfg.max_designs
    live, ruin = library.standing(w, D)
    know, by_trade, by_study = spread.go_round(w, cfg, key, mem["known"], mem["top"], live, mem["air"], mem["need"])
    w = w.replace(ppl=w.ppl.replace(know=know))
    known, knowers, uid = library.tally(w.ppl, S, D)
    lib = w.lib
    # the last who understood it is gone. Told only of machines that were built, and still ran or had no better
    best = library.count_bits(mem["top"], D) > 0
    gone = lib.alive & (lib.knowers > 0) & (knowers == 0) & (mem["last"] >= 0)
    lost = gone & mem["built"] & (best | (live > 0))
    cell = jnp.clip(w.sites.cell, 0)[jnp.clip(lib.site, 0)]
    m, i = jax.lax.top_k(jnp.where(lost, .25 + .5 * jnp.clip(live / 4, 0, 1) + .25 * best, -1.), min(4, D))
    ev = emit(w.ev, EV["knowhow_lost"], cell[i], i, mem["last"][i], m, m > 0)
    w = w.replace(ev=ev, lib=lib.replace(knowers=knowers))

    d = jnp.clip(w.sites.machine, 0)
    on = (w.sites.machine >= 0) & (w.sites.count > 0) & lib.alive[d] & (jnp.einsum("sp,skp->sk", mem["air"], lib.prof.effect[d][..., E["smelt"]]) > .005)
    hot = jnp.where(on, jnp.einsum("sp,skp->sk", mem["air"], lib.prof.temp[d]), 0.).max(1)
    have, top = library.survey(w, known, mem["air"], mem["need"], hot, mem["usual"] > .15, mem["price"], mem["hands"])
    tops = library.count_bits(top, D)
    gone, _ = library.give_up(w, knowers, live, ruin, tops, max(2, D // 12))
    w = library.strike(w, gone)
    keep = ~library.bits(gone, known.shape[1])
    yd = mem["yard"]
    p = yd["parent"]
    yd = {**yd, "q": yd["q"] * .998, "parent": jnp.where((p >= 0) & gone[jnp.clip(p, 0)], -1, p)}
    parts = means.parts_met(w.lib.design) & w.lib.alive[:, None]
    met = (jax.vmap(lambda h: kn.unpack(h, D))(known & keep).astype(jnp.float32) @ parts.astype(jnp.float32)) > 0
    return w, {**mem, "known": known & keep, "top": top & keep, "have": have, "hot": hot, "live": live, "yard": yd, "met": met,
               "last": jnp.where(gone, -1, jnp.where(knowers > 0, uid, mem["last"])), "built": (mem["built"] | (live > 0)) & ~gone,
               "learned": mem["learned"] + jnp.stack([by_trade.sum(), by_study.sum(), lost.sum()])}


def step(w, cfg, g, key):
    P, A = per_week(cfg)
    k = jax.random.split(jax.random.fold_in(key, 0x1BEA), 8)
    mem = _places(w, w.learn.invent)
    si, lib, D = w.sites, w.lib, cfg.max_designs
    fits = means.fit(w.mats.props)
    s = _share_out(w, mem, k[0], P)
    # up to half the week's tries go to tidying what is nearly ready
    (ts, tn, tidy), (rs, rn, show, bar) = _ripe(w, mem, A)
    i = jnp.arange(P)
    tidy = tidy[i % A] & (i < P // 2) & (s >= 0)
    s, tn = jnp.where(tidy, ts[i % A], s), jnp.where(tidy, tn[i % A], -1)
    people = spread.four_people(w, k[1])
    who = jnp.where(s >= 0, people[jnp.arange(P) % 4, jnp.clip(s, 0)], -1)
    s = jnp.where(who >= 0, s, -1)
    lf, lib_parts = flat_lib(lib), means.parts_met(lib.design)
    lib_moves = jnp.abs(lib.prof.omega.reshape(D, K.N_BLOCKS)) > .05
    mood, go = _mood(w, mem), spread.visits(si)
    made = jax.vmap(lambda k, s, q, t: _prototype(k, w, mem, mood, s, q, t, lf, lib_moves, lib_parts, fits, mem["trust"], go))(jax.random.split(k[2], P), s, who, tn)
    s = jnp.where(made["ok"], s, -1)

    # the bench: this week's prototypes, what is shown to everyone, and one old blueprint measured again in case the world changed
    old = w.step % D
    blocks = jnp.concatenate([made["blocks"], yard.unpack(mem["yard"]["blocks"][rs, rn]), lf[old][None]])
    prof = jax.vmap(lambda b: evaluate(unflat(b), w.mats, w.causes))(blocks)
    mine, shown, again = (jax.tree.map(lambda x: x[i], prof) for i in (slice(0, P), slice(P, P + A), P + A))

    c = jnp.clip(s, 0)
    g_, heat, watts, run, make = jax.vmap(yard.at_place)(mine, mem["air"][c])
    q = jax.vmap(yard.quality)(g_, heat, watts, run, make, si.pop[c].astype(jnp.float32),
                                (made["blocks"][:, 0] > 0).sum(-1), mem["price"][c], mem["hands"][c])
    n = yard.niches(yard.source_of(mine, yard.has_handle(jax.vmap(unflat)(made["blocks"]))), heat)
    # a try that came to nothing counts against the thing it started from
    base = jnp.where((s >= 0) & (made["base"] >= 0), c * yard.N_NICHE + made["base"], -1)
    yd = mem["yard"]
    tried = jax.ops.segment_sum(jnp.ones(P, jnp.int32), jnp.where(base >= 0, base, yd["q"].size), num_segments=yd["q"].size + 1)[:-1]
    yd = {**yd, "tries": yd["tries"] + tried.reshape(yd["tries"].shape)}
    row = dict(blocks=yard.pack(made["blocks"], jnp.abs(mine.omega.reshape(P, K.N_BLOCKS)) > .05), g=g_, heat=heat, run=run, make=make,
               parent=made["parent"], who=who, who_uid=w.ppl.uid[jnp.clip(who, 0)])
    yd, _, gain = yard.bring(yd, s, q, n, row, made["tidying"])
    won = (gain > .05).any(1)                                 # better by a twentieth, or new: a copy of what stands there is no win
    arm = jnp.where(made["guided"], 1, 0)
    count = lambda x: jnp.stack([(x & (arm == j) & (s >= 0) & ~made["tidying"]).sum() for j in (0, 1)]).astype(jnp.int32)
    h = hunch.remember(mem["hunch"], made["looks"].reshape(-1, made["looks"].shape[-1]), jnp.repeat(1 - (1 - gain).prod(1), edits.MOST),
                       (made["did"] & (s >= 0)[:, None]).reshape(-1))
    h = hunch.study(h, k[3])

    # a design's numbers belong to the air and gravity it stands in
    moved = lib.alive[old] & (jnp.abs(again.effect - lib.prof.effect[old]).max() > 1e-3 * (1 + jnp.abs(again.effect).max()))
    lib = lib.replace(prof=jax.tree.map(lambda x, v: x.at[old].set(jnp.where(moved, v, x[old])), lib.prof, again))
    w = w.replace(lib=lib)
    # the show works on the yard as it stood when it was called
    was = mem["yard"]
    w, mem = _admit(w, mem, shown, blocks[P:P + A], rs, rn, show, bar, people)
    adm = mem["yard"]
    changed = (yd["q"] != was["q"])                                         # niches retaken this very week keep the newcomer
    yd = {**yd, "q": jnp.where(changed, yd["q"], adm["q"]), "parent": jnp.where(changed[..., None], yd["parent"], adm["parent"])}
    mem = {**mem, "yard": yd, "hunch": h, "tries": mem["tries"] + count(s >= 0), "wins": mem["wins"] + count(won)}

    w, mem = jax.lax.cond(w.step % cfg.invent_every == cfg.invent_every - 1, lambda: _round(w, mem, cfg, k[5]), lambda: (w, mem))
    return w.replace(learn=w.learn.replace(invent=mem))


def mutate(key, design: Design, open_parts, stuff, net=None, fits=None, aim=yard.TURN, steps=edits.MOST) -> Design:
    """One to `steps` changes to one design. open_parts [N_PARTS] bool, stuff [N_PARTS, N_MATS] weights. With `net`
    (w.learn.invent["hunch"]["net"]) each change is the best liked of a dozen, otherwise the first that comes to mind."""
    kn_, ks = jax.random.split(key)
    n = jnp.searchsorted(1 - .5 ** jnp.arange(1, steps), jax.random.uniform(kn_)) + 1
    fits = stuff > .5 if fits is None else fits

    def one(a, x):
        j, k = x
        k = jax.random.split(k)
        c = edits.ideas(k[1], CANDIDATES if net is not None else 1, a, open_parts, stuff)
        pick = 0
        if net is not None:
            look = jax.vmap(lambda c: edits.look(c, a, fits, jnp.int32(aim), jnp.ones(K.N_BLOCKS, bool)))(c)
            pick = jax.random.categorical(k[0], hunch.odds(net, look))
        return jnp.where(j < n, edits.carry_out(jax.tree.map(lambda v: v[pick], c), a), a), None
    a, _ = jax.lax.scan(one, flat(design), (jnp.arange(steps), jax.random.split(ks, steps)))
    return unflat(edits.fallen(a))


def kinds_now(w):
    """[N_KINDS] bool, kinds of machine anybody has ever made here."""
    return w.learn.invent["kinds"]


def report(w):
    """Plain numbers so far: prototypes and how often blind and guided ones improved on something, and know-how that moved."""
    m = jax.device_get({k: w.learn.invent[k] for k in ("tries", "wins", "learned", "ideas", "kinds")})
    t, n = m["tries"], m["wins"]
    return dict(prototypes=int(t.sum()), blind=dict(tries=int(t[0]), wins=int(n[0])), guided=dict(tries=int(t[1]), wins=int(n[1])),
                inventions=int(m["ideas"]), by_trade=int(m["learned"][0]), by_study=int(m["learned"][1]), lost=int(m["learned"][2]),
                kinds=[kind_text(i) for i in range(N_KINDS) if m["kinds"][i]])
