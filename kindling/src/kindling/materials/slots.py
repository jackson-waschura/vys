"""Keeping track of what a planet's people have made: 32 slots for everything new, so slots must be earned."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from ..core.config import N_MATS, N_RAW
from .law import (CON, D, ENR, FIB, FOO, HRD, MLT, STR, TGH, TIT, TOX, classes, react_full, scale, sg)

# Mass shares of A that people try when two stuffs are worked together; symmetric, so order does not matter.
SHARES = np.array([.55, .45, .7, .3, .85, .15, .95, .05], np.float32)
_WEIGHT = np.array([1., .8, .8, .9, 1.1, .8, 1., 1., .7, .7, 1.2, .5], np.float32)
USES = ["strong", "strong for its weight", "takes heat", "burns hot", "cuts", "holds pressure", "rope", "food",
        "casts easily", "carries heat"]


def uses(p):
    """How good stuff is for each of USES, 0..1. The only place where usefulness is judged."""
    org, met, ore, stone = classes(p)
    s = jnp.log(jnp.maximum(p[..., STR], 1.)) / np.log(3000.)
    safe = 1 - .5 * p[..., TOX]
    sound = s * (.55 + .45 * jnp.minimum(1., p[..., TGH] / .5))
    solid = sg(p[..., MLT], 150., 20.)
    return jnp.stack([
        sound, sound * jnp.clip(1.35 - .15 * jnp.log(p[..., D] / 500.) / .7, .3, 1.3) * .8,
        (1 - org) * p[..., MLT] / 3500 * sg(p[..., STR], 14., 3.),
        org * p[..., ENR] / 48 * (1 - .4 * p[..., TOX]),
        p[..., HRD] / 10 * (.55 + .45 * jnp.minimum(1., p[..., TGH] / .4)) * sg(p[..., STR], 12., 3.),
        p[..., TIT] * s * solid * (1 - .5 * org) * (.6 + .4 * p[..., MLT] / 2000) * safe,
        p[..., FIB] ** 2 * s * sg(p[..., TGH], .3, .05), p[..., FOO] / .4 * (1 - p[..., TOX]) * safe,
        met * (1 - p[..., MLT] / 2000) * s, met * p[..., CON] * .8], -1).clip(0, 1)


def distance(p, q):
    """How different two stuffs are to someone handling them. About 0.1 is hard to tell apart."""
    return jnp.sqrt(jnp.sum(((scale(p) - scale(q)) * _WEIGHT) ** 2, -1))


def _gain(props, known):
    """Largest improvement over everything in `known` (best score per use) for any one use."""
    return jnp.max(uses(props) - known, -1)


class Batch(NamedTuple):
    props: jnp.ndarray      # [N_PROPS]
    share: jnp.ndarray      # mass share of `a` (of the caller's a) in the charge
    out: jnp.ndarray        # share of the mass put in that comes out as product
    gain: jnp.ndarray       # how much it beats everything known at some use, may be negative; more for metal out of stone
    a: jnp.ndarray          # what the product truly came from: a <= b, or b = -1 if one partner did nothing
    b: jnp.ndarray


def preview(mats, key, a, b, process, temp) -> Batch:
    """What working a (with b, -1 = alone) would give, without recording it.

    When two stuffs are worked together people try several proportions and keep the batch that is best for something
    compared with all that is known. If the same comes out without one of them, that one is not credited.
    """
    a, b = jnp.asarray(a, jnp.int32), jnp.asarray(b, jnp.int32)
    lone = (b < 0) | (b == a)
    # Fixed order makes the answer identical whichever way round the caller names the two.
    lo, hi = jnp.where(lone, a, jnp.minimum(a, b)), jnp.where(lone, a, jnp.maximum(a, b))
    n = len(SHARES)
    share = jnp.where(lone, 1., jnp.asarray(np.append(SHARES, [1., 0.]), jnp.float32))
    made, out = jax.vmap(lambda f: react_full(mats.props[lo], mats.props[hi], f, process, temp, key))(share)
    known = jnp.max(jnp.where(mats.alive[:, None], uses(mats.props), 0.), 0)
    # Metal out of what was no metal catches every eye, and a new way to it is worth knowing though the metal is no better
    met = lambda p: classes(p)[1]
    gain = _gain(made, known) + .08 * met(made) * (1 - met(mats.props[lo])) * (1 - met(mats.props[hi]))
    i = jnp.argmax(gain[:n] - 1e-4 * jnp.arange(n))
    alike = distance(made[n:], made[i]) < .09
    i = jnp.where(alike[0], n, jnp.where(alike[1], n + 1, i))
    src_a = jnp.where(i == n + 1, hi, lo)
    src_b = jnp.where(lone | (i >= n), -1, hi)
    return Batch(made[i], jnp.where(lone | (a == lo), share[i], 1 - share[i]), out[i], gain[i], src_a, src_b)


def _misfiled(known, props, d):
    """[M] how wrong it would be to call this stuff by a known name, beyond looking different.

    Filing changes what the stuff can do next, so a bad match is worse than a gap: it must not be better at any use,
    turn metal into ore, make food of what is not, or give back a raw mineral that has been used up."""
    flatter = jnp.max(jnp.maximum(uses(known) - uses(props), 0.), -1)
    kin = jnp.max(jnp.abs(jnp.stack(classes(known), -1) - jnp.stack(classes(props))), -1)
    fed = jnp.maximum(sg(known[:, FOO], .02, .004) - sg(props[FOO], .02, .004), 0.)
    raw = (jnp.arange(N_MATS) < N_RAW) * jnp.maximum(d - .1, 0.)
    seen_off = sg(d, .1, .02)                         # stuff this alike is the same, whatever a class border says
    return 1.5 * flatter + seen_off * (.6 * kin + fed) + 1.5 * raw


def settle(mats, props, gain):
    """Which slot a new stuff belongs in. -> (slot, True if the slot is empty and should be filled)

    Anything hard to tell from a known stuff is that stuff. As slots run out, only things that are better than
    all known stuff at something still earn one. The rest go to the nearest known stuff that would not mislead.
    """
    made = mats.alive & (jnp.arange(N_MATS) >= N_RAW)
    full = made.sum() / (N_MATS - N_RAW)
    d = distance(mats.props, props)
    d = jnp.where(mats.alive, d + _misfiled(mats.props, props, d), jnp.inf)
    dull = jnp.exp(-jnp.maximum(gain, 0.) / .03)
    blur = .05 + dull * (.19 + 1.3 * full ** 1.5)
    has_room = ~jnp.all(mats.alive)
    fresh = has_room & (jnp.min(d) > blur)
    return jnp.where(fresh, jnp.argmin(mats.alive), jnp.argmin(d)).astype(jnp.int32), fresh


def discover(w, a, b, process, temp, ok=True):
    """Work material a (with b, or -1) and return (world, slot of what comes out).

    Compare `w.mats.alive[slot]` before and after to learn whether it was new (the caller, who knows the site,
    emits `new_material`). With ok False nothing happens and the slot is a. Order of a and b does not matter.
    """
    m = w.mats
    a, b, process = (jnp.asarray(x, jnp.int32) for x in (a, b, process))
    ok = jnp.asarray(ok) & (a >= 0) & (a < N_MATS) & (b < N_MATS) & m.alive[a] & ((b < 0) | m.alive[b])
    got = preview(m, w.key, a, b, process, temp)
    slot, fresh = settle(m, got.props, got.gain)
    fresh = fresh & ok
    slot = jnp.where(ok, slot, a)
    src = jnp.stack([got.a, got.b, process])
    pick = lambda new, old: jnp.where(fresh, new, old)
    return w.replace(mats=m.replace(
        alive=m.alive.at[slot].set(pick(True, m.alive[slot])),
        props=m.props.at[slot].set(pick(got.props, m.props[slot])),
        src=m.src.at[slot].set(pick(src, m.src[slot])),
        found=m.found.at[slot].set(pick(w.step, m.found[slot])))), slot
