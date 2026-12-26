"""Who understands what: tallies, what each place already has, forgetting, and which blueprints are given up."""
import jax
import jax.numpy as jnp

from ..core import config as K, know as kn
from ..core.det import segcount
from . import yard as Y

AT_ONCE = 512
GIFT_YEARS = 40           # a machine left by a god stands in its field this long before it is lost


def tally(pp, S, D):
    """(designs understood at each site [S, W] uint32, living knowers [D], uid of one of them [D] or -1).
    One bit of every word at a time, so it stays small with a million people."""
    W = pp.know.shape[1]
    seg = jnp.where(pp.alive & (pp.site >= 0), pp.site, S)
    words = pp.know[:, :-(-D // 32)]

    def one(b):
        on = ((words >> b) & 1).astype(bool) & pp.alive[:, None]
        here = jax.ops.segment_max(on.astype(jnp.int32), seg, num_segments=S + 1)[:S] > 0
        return jnp.where(here, jnp.uint32(1) << b, jnp.uint32(0)), on.sum(0).astype(jnp.int32), jnp.where(on, pp.uid[:, None], -1).max(0)
    h, n, u = jax.lax.map(one, jnp.arange(32, dtype=jnp.uint32))
    h = h.sum(0).astype(jnp.uint32)
    h = jnp.concatenate([h, jnp.zeros((S, W - h.shape[1]), jnp.uint32)], 1)
    return h, n.T.reshape(-1)[:D], u.T.reshape(-1)[:D]


def bits(flags, words):
    """[..., D] bool -> [..., W] uint32."""
    D = flags.shape[-1]
    x = jnp.concatenate([flags, jnp.zeros((*flags.shape[:-1], words * 32 - D), bool)], -1).reshape(*flags.shape[:-1], words, 32)
    return jnp.where(x, jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32), jnp.uint32(0)).sum(-1).astype(jnp.uint32)


def count_bits(sets, D):
    """[n, W] uint32 -> [D] how many of the n sets hold each design."""
    return jax.lax.map(lambda b: ((sets[:, :-(-D // 32)] >> b) & 1).sum(0).astype(jnp.int32), jnp.arange(32, dtype=jnp.uint32)).T.reshape(-1)[:D]


def survey(w, known, air, gap, hot, usual, price, hands):
    """What each place can already make: (best worth in each niche [S, 36], designs that are the best at something [S, W])."""
    lib, D, W = w.lib, w.lib.alive.shape[0], w.ppl.know.shape[1]
    src = Y.source_of(lib.prof, Y.has_handle(lib.design))[:, :K.N_EFFECTS]
    uses = lib.prof.mass > .5
    drop = jnp.arange(D)

    def one(x):
        known, air, gap, hot, usual, price, hands = x
        g, heat, _, run, make = jax.vmap(lambda p: Y.at_place(p, air))(lib.prof)
        u, add = Y.saving(g, heat, run, make, gap, hot, price, hands)
        can = kn.unpack(known, D) & lib.alive & lib.prof.ok & ~(uses & ~usual).any(-1)
        n = Y.niches(jnp.concatenate([src, src[:, :1]], 1), heat)[:, :K.N_EFFECTS]                     # [D, 8]
        on = can[:, None] & (add > .3 * jnp.maximum(add.sum(-1, keepdims=True), 1e-6)) & (add > 0)
        v = jnp.where(on, u[:, None], -1e9).reshape(-1)
        best = jax.ops.segment_max(v, n.reshape(-1), num_segments=Y.N_NICHE)
        best = jnp.where(best > -1e8, best, 0.)
        row = jnp.repeat(drop, K.N_EFFECTS)
        first = jax.ops.segment_min(jnp.where((v > 0) & (v == best[n.reshape(-1)]), row, D), n.reshape(-1), num_segments=Y.N_NICHE)
        top = jnp.zeros(D + 1, bool).at[jnp.clip(first, 0, D)].set(True)[:D]
        return jnp.maximum(best, 0), bits(top, W)
    x = (known, air, gap, hot, usual, price, hands)
    if known.shape[0] <= AT_ONCE:
        return jax.vmap(one)(x)
    return jax.lax.map(one, x, batch_size=AT_ONCE)


def standing(w, D):
    """[D] copies of each design standing at living places, and in ruins."""
    si = w.sites
    d = jnp.where((si.machine >= 0) & (si.count > 0), si.machine, -1)
    return (segcount(d.reshape(-1), D, jnp.repeat(si.alive, d.shape[1])), segcount(d.reshape(-1), D, jnp.repeat(~si.alive, d.shape[1])))


def give_up(w, knowers, live, ruin, tops, need):
    """Which blueprints go. Dead: nobody understands it and none is left standing to learn from. When fewer than `need`
    slots are free, up to two that serve nowhere and are nowhere the best at anything are given up as well, fewest
    knowers first. -> (gone [D], slots free afterwards)"""
    lib, D = w.lib, w.lib.alive.shape[0]
    gift = (lib.maker == -1) & (lib.maker_uid == -1) & (w.step - lib.step < GIFT_YEARS * K.STEPS_PER_YEAR)
    dead = lib.alive & (knowers == 0) & (live + ruin == 0) & ~gift
    free = (~lib.alive | dead).sum()
    # ruins hold on to theirs only while there is room: an empty valley's scrap must not stop the living from thinking
    old = lib.alive & ~dead & (live == 0) & ~gift & (w.step - lib.step > K.STEPS_PER_YEAR)
    rank = tops * 4096 + knowers + jnp.where(knowers == 0, -1, 0)
    _, i = jax.lax.top_k(jnp.where(old, -rank, -(1 << 30)), 2)
    spare = old[i] & ((tops[i] == 0) | (free == 0)) & (free + jnp.arange(2) < need)
    return dead | jnp.zeros(D, bool).at[i].set(spare), free + spare.sum()


def strike(w, gone):
    """Take blueprints out of the library and out of every head, and cut the line to their descendants
    (the record keeps the family tree), so that the numbers may be used again."""
    lib = w.lib
    keep = ~bits(gone, w.ppl.know.shape[1])
    p = lib.parent
    return w.replace(ppl=w.ppl.replace(know=w.ppl.know & keep),
                     lib=lib.replace(alive=lib.alive & ~gone, parent=jnp.where((p >= 0) & gone[jnp.clip(p, 0)], -1, p)))
