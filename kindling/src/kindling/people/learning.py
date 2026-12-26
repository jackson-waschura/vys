"""Skill by doing, skill by watching a master, and know-how passed from person to person."""
import jax
import jax.numpy as jnp

from ..core import config as K, know as kn
from ..core.names import T
from .bodies import age_years, vigour
from .tools import four_draws, seg_best


def practise(w):
    """One week of practice and apprenticeship. Returns new `skill` (living rows only).

    Alone, a person levels off well short of mastery (the patient and curious get further). Beside someone better, all
    learn faster and towards that person's level, most of all the young. So a craft climbs over generations while
    it is handed on, and falls back when the last master dies untaught.
    """
    p, S = w.ppl, w.sites.alive.shape[0]
    a, s = age_years(w), jnp.clip(p.site, 0)
    grown = p.alive & (a >= 12)
    gives = .35 + .65 * jnp.clip(.5 + .5 * p.temper[:, T["teach"]], 0, 1)
    idx = jnp.where(grown, p.site, S)
    # What can be picked up from the best person here, given how well they explain.
    master = jnp.maximum(jax.ops.segment_max(jnp.where(grown[:, None], p.skill * gives[:, None]**.5, 0.), idx,
                                             num_segments=S + 1)[:S], 0.)[s]
    job = jnp.clip(p.job, 0, K.N_JOBS - 1)
    doing = jax.nn.one_hot(job, K.N_JOBS) * jnp.clip(vigour(w) * 1.2, 0, 1)[:, None]
    lab = w.sites.labour
    seen = (lab / jnp.maximum(lab[:, 1:].sum(1, keepdims=True), 1.))[s]       # crafts going on around them
    keen = 1 + .35 * p.temper[:, T["curious"]] + .35 * p.temper[:, T["patient"]]
    young = jnp.clip(1.6 - a / 40, .4, 1.4) * jnp.clip((a - 4) / 6, 0, 1)
    rate = (keen * young)[:, None]
    alone = (.35 + .22 * keen)[:, None]
    sk = p.skill
    up = .010 * rate * doing * jnp.clip(alone - sk, 0) + .00035 * rate * doing * (1 - sk)
    up += .012 * rate * (doing + .25 * seen) * jnp.clip(master - sk, 0)
    rust = .0006 * (1 - doing) * sk
    sk = jnp.clip(sk + up - rust, 0, 1).at[:, 0].set(0.)
    return jnp.where(p.alive[:, None], sk, p.skill)


def _nth_bit(words, r):
    """Index of a uniformly chosen set bit per row (r in [0,1)), -1 if empty."""
    n = jax.lax.population_count(words).astype(jnp.int32)
    c = jnp.cumsum(n, 1)
    k = jnp.minimum((r * c[:, -1]).astype(jnp.int32), c[:, -1] - 1)
    i = jnp.clip(jnp.sum(c <= k[:, None], 1), 0, words.shape[1] - 1)
    word = jnp.take_along_axis(words, i[:, None], 1)
    before = jnp.take_along_axis(c - n, i[:, None], 1)[:, 0]
    on = ((word >> jnp.arange(32, dtype=jnp.uint32)) & 1).astype(jnp.int32)
    j = jnp.sum(jnp.cumsum(on, 1) <= (k - before)[:, None], 1)
    return jnp.where(c[:, -1] > 0, i * 32 + j, -1).astype(jnp.int32)


def share_knowhow(w, cfg, key, pace=1.0):
    """One week of teaching. Call from `invent`, which owns `ppl.know`; multiply `pace` if called less than weekly.

    Each site has up to four people explaining things this week, drawn towards those with a `teach` temper who
    know much. Every other person of six or older may pick one machine up from one of them; the chance rises with
    youth, curiosity and the teacher's gift and falls with how much the pupil already carries (time is finite).
    Nothing is learned that nobody at the site understands.
    Returns (new know, pupil [Q] bool, design [Q] int, teacher row [Q] int).
    """
    p, S, Q = w.ppl, cfg.max_sites, cfg.max_people
    kg, kp, kb, kl = jax.random.split(key, 4)
    a, s = age_years(w), jnp.clip(p.site, 0)
    carried = jax.lax.population_count(p.know).sum(1).astype(jnp.float32)
    tt = p.temper[:, T["teach"]]
    can = p.alive & (carried > 0) & (a >= 12) & (p.health > .25)
    lure = 1.5 * tt + .5 * jnp.log1p(carried)
    who = jax.vmap(lambda z: seg_best(lure + z, p.site, S, can))(four_draws(kg, Q))
    t = who[jax.random.randint(kp, (Q,), 0, 4), s]
    has = p.alive & (t >= 0) & (t != jnp.arange(Q)) & (a >= 6)
    t0 = jnp.clip(t, 0)
    d = _nth_bit(p.know[t0] & ~p.know, jax.random.uniform(kb, (Q,)))
    keen = jnp.exp(.7 * p.temper[:, T["curious"]] + .7 * tt[t0]) * jnp.clip(1.7 - a / 35, .25, 1.4)
    pr = pace * .012 * keen * p.health / (1 + (carried / 12)**2)
    pupil = has & (d >= 0) & (jax.random.uniform(kl, (Q,)) < pr)
    new = p.know | kn.bit(jnp.where(pupil, d, -1), p.know.shape[1])
    return new, pupil, jnp.where(pupil, d, -1), jnp.where(pupil, t, -1)
