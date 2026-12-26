"""Memory kept in dead rows of `ppl`.

World has no field for "when and how did this person die" or "how has this site fared lately", and core is frozen.
`skill` means nothing for the dead, so it holds both:
  * a dead person's row keeps skill[0] = 1 + step of death, skill[1] = cause (index into CAUSES), until it is reused
    (the living always have skill[0] == 0, so a 0 there marks a death nobody recorded);
  * the last max_sites + 1 rows of `ppl` never live. Row Q-S+s is the notebook of site row s (columns below) and
    row Q-S-1 holds world records. So at most max_people - max_sites - 1 people can be alive.
"""
import jax.numpy as jnp

# notebook columns
PEAK, HUNGER, COLD, ILL, WAIT_H, WAIT_C, WAIT_I, FED, LEFT, WARM = range(10)
# HUNGER/COLD/ILL: recent deaths, fading over half a year. WAIT_*: weeks before the event may be told again.
# FED/WARM: half-year running means. LEFT: step of the last departure of a band (living site) or of its end (ruin).
FRESH = jnp.array([0, 0, 0, 0, 0, 0, 0, .95, -1e6, .95], jnp.float32)


def cap(cfg):
    return cfg.max_people - cfg.max_sites - 1


def read(ppl, S):
    return ppl.skill[-S:]


def write(ppl, S, book, best=None, started=True):
    sk = ppl.skill.at[-S:].set(book)
    if best is not None:
        sk = sk.at[-S - 1, :2].set(jnp.stack([jnp.asarray(best, jnp.float32), jnp.float32(started)]))
    return ppl.replace(skill=sk)


def best_ever(ppl, S):
    return ppl.skill[-S - 1, 0]


def told(ppl, S):
    """True once the first week has been told."""
    return ppl.skill[-S - 1, 1] > 0


def death_of(ppl):
    """(step, cause) for dead rows that once lived, (-1, 0) otherwise."""
    dead = ~ppl.alive & (ppl.uid >= 0)
    get = lambda k, none: jnp.where(dead, ppl.skill[:, k], none).astype(jnp.int32)
    return get(0, 0) - 1, get(1, 0)


def died_now(w):
    return death_of(w.ppl)[0] == w.step
