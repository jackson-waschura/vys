"""How know-how travels between heads: taught at home, brought back along trade routes, worked out from a machine that
stands there with nobody left who understands it, and forgotten once it is no use to anyone nearby.
Moving house needs no rule: people carry what they know."""
import jax
import jax.numpy as jnp

from ..core import config as K, know as kn
from ..core.names import J, PART, T
from ..people import share_knowhow
from ..people.learning import _nth_bit
from ..people.tools import four_draws, seg_best


def keen(w, inventing=1.5):
    """[Q] log odds of being the one who fiddles with things."""
    p = w.ppl
    grown = (w.step - p.born) >= 11 * K.STEPS_PER_YEAR
    s = 1.2 * p.temper[:, T["curious"]] + inventing * (p.job == J["invent"]) + p.skill[:, J["invent"]]
    return s, p.alive & grown & (p.health > .25) & (p.site >= 0)


def four_people(w, key, inventing=1.5):
    """[4, S] rows of people drawn at each site, the curious and the inventors more often. -1 if there are none."""
    s, ok = keen(w, inventing)
    S = w.sites.alive.shape[0]
    return jax.vmap(lambda z: seg_best(s + z, w.ppl.site, S, ok))(four_draws(key, w.ppl.alive.shape[0]))


def _learn(know, who, d, yes):
    """Set bit d [n] for person `who` [n] (each person at most once in the list)."""
    r = jnp.where(yes & (who >= 0), who, know.shape[0])
    return know.at[r].set(know[jnp.clip(who, 0)] | kn.bit(jnp.where(yes, d, -1), know.shape[1]), mode="drop")


def go_round(w, cfg, key, known, top, live):
    """One round (cfg.invent_every weeks) of learning and forgetting. known, top [S, W]: understood, and best at something, at
    each site after the last round. live [D]: copies standing. -> (know, learned by trade [S] bool, by study [S] bool)"""
    S, D, pace = cfg.max_sites, cfg.max_designs, float(cfg.invent_every)
    k = jax.random.split(key, 9)
    si, lib = w.sites, w.lib
    know, *_ = share_knowhow(w, cfg, k[0], pace)
    row = jnp.arange(S)
    who = four_people(w, k[1])
    nosy = jnp.exp(.8 * w.ppl.temper[jnp.clip(who, 0), T["curious"]])                       # [4, S]

    # by trade: whoever came along with the goods tells of what serves them well at home
    z = jnp.log(jnp.maximum(si.traded, 1e-9)) + jax.random.gumbel(k[2], si.traded.shape)
    l = jnp.argmax(jnp.where(si.link >= 0, z, -jnp.inf), 1)
    t, load = si.link[row, l], si.traded[row, l]
    news = jnp.where((t >= 0)[:, None], top[jnp.clip(t, 0)] & known[jnp.clip(t, 0)] & ~known, 0).astype(jnp.uint32)
    d = _nth_bit(news, jax.random.uniform(k[3], (S,)))
    yes = si.alive & (t >= 0) & (d >= 0) & (jax.random.uniform(k[4], (S,)) < 1 - jnp.exp(-.03 * pace * nosy[0] * load / (load + 1)))
    by_trade = yes & (who[0] >= 0)
    know = _learn(know, who[0], jnp.clip(d, 0), by_trade)

    # by taking it apart: a machine here that nobody here understands, or one a god left in the fields
    u = jax.random.uniform(k[5], si.machine.shape)
    m = jnp.clip(si.machine, 0)
    odd = (si.machine >= 0) & (si.count > 0) & lib.alive[m] & ~jax.vmap(lambda h, x: kn.unpack(h, D)[x])(known, m)
    d = jnp.where(odd.any(1), si.machine[row, jnp.argmax(jnp.where(odd, u, -1.), 1)], -1)
    gift = lib.alive & (lib.maker == -1) & (lib.maker_uid == -1) & (lib.site >= 0)
    gs = jnp.where(gift & (si.founded[jnp.clip(lib.site, 0)] <= lib.step), lib.site, S)
    g = jax.ops.segment_max(jnp.where(gift, jnp.arange(D), -1), gs, num_segments=S + 1)[:S]
    g = jnp.where((g >= 0) & ~kn.has(known, g), g, -1)
    d = jnp.where((g >= 0) & ((d < 0) | (u[:, 0] < .5)), g, d)
    blocks = (lib.design.part[jnp.clip(d, 0)] > 0).sum((1, 2, 3))
    yes = si.alive & (d >= 0) & (jax.random.uniform(k[6], (S,)) < 1 - jnp.exp(-.008 * pace * nosy[1] / (1 + blocks / 15)))
    by_study = yes & (who[1] >= 0)
    know = _learn(know, who[1], jnp.clip(d, 0), by_study)

    # forgetting: what serves no purpose at home and stands nowhere fades from one head at a time, sooner from a full one
    p = w.ppl
    r = _nth_bit(know, jax.random.uniform(k[7], (know.shape[0],)))
    s = jnp.clip(p.site, 0)
    useful = kn.has(top[s], r) | (live[jnp.clip(r, 0)] > 0)
    full = jax.lax.population_count(know).sum(1).astype(jnp.float32)
    lose = p.alive & (r >= 0) & ~useful & (jax.random.uniform(k[8], r.shape) < .004 * pace * (1 + full / 6))
    know = know & ~kn.bit(jnp.where(lose, r, -1), know.shape[1])
    return know, by_trade, by_study
