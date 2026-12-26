"""What a machine is worth at a place, and the yard where half-finished ones stand.

Worth is in worker-weeks saved per week by one copy, the economy's own currency, under the water, wind and cold the place
has seen over the last year. The yard keeps the best contraption so far for each kind of output from each source of power,
including ones that only turn and do nothing yet: that is what people tinker on.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.names import E, PART
from ..core.state import Profile
from ..economy.needs import OPEN_FIRE, UNIT              # the common currency; plain numbers, no other tie

SOURCES = ["hands", "water", "wind", "fire"]
HANDS, WATER, WIND, FIRE = range(4)
TURN = K.N_EFFECTS                      # ninth channel: something goes round, for no purpose
N_CH = K.N_EFFECTS + 1
N_NICHE = N_CH * 4                      # niche = channel * 4 + source; for smelting the four are heat bands instead
SMELT = E["smelt"]
BANDS = np.array([800., 1000., 1200.])  # C
BASE, SHARE, PLAIN = .25, 0., .965     # see quality


def source_of(prof: Profile, handled):
    """[..., 9] which power each output comes from, read off the bench: what stops in still air was driven by the flow."""
    x = jnp.concatenate([jnp.swapaxes(prof.effect, -1, -2), prof.power[..., None, :]], -2)      # [..., 9, probe]
    still, water, wind = x[..., 0], jnp.maximum(x[..., 1], x[..., 2]), jnp.maximum(jnp.maximum(x[..., 3], x[..., 4]), x[..., 7])       # 7: frost and wind
    flow = jnp.maximum(water, wind) > 1.5 * still + 1e-6
    own = jnp.where((prof.fuel[..., 0] > 1) & ~handled, FIRE, HANDS)[..., None]
    return jnp.where(flow, jnp.where(water >= wind, WATER, WIND), own)


def has_handle(design):
    return (design.part == PART["handle"]).any((-1, -2, -3))


def at_place(prof: Profile, air):
    """One design under one place's year. air [8] weights of the bench's probes -> (g [8] ww/week before need, heat C, watts,
    [people's ww, t of fuel] a week, ww a week to build and replace it)."""
    g = (air @ prof.effect) * UNIT
    t = prof.mass.sum() / 1000
    make = (4 * t + .5) / jnp.clip(prof.life, 10, 500) + 8 * prof.burst
    run = jnp.stack([.6 * prof.crew, (air @ prof.fuel) / 1000])
    ok = prof.ok.astype(jnp.float32)
    return g * ok, air @ prof.temp, (air @ prof.power) * ok, run, make


def minded(run, hands):
    """Share of its work a machine gets done where `hands` are free to mind machines, as economy judges it."""
    crew = run[..., 0] / .6
    return jnp.where(crew > 0, .1 + .9 * jnp.clip(hands / (crew + .01), 0, 1), 1.)


def saving(g, heat, run, make, gap, hot, price, hands):
    """(net worth of one copy, what each output adds [..., 8]) where only `gap` [..., 8] ww of each output are called for,
    a tonne of fuel costs `price` ww and `hands` people are free to mind machines."""
    # a hotter furnace than the place has opens new metals, not just more of the same (as economy judges it)
    boost = (heat > OPEN_FIRE) * jnp.clip((heat - 300) / 900, 0, 1.3) * (1 + jnp.clip((heat - jnp.maximum(hot, OPEN_FIRE)) / 300, 0, 2))
    add = jnp.minimum(g, gap)
    used = jnp.clip(add.sum(-1) / jnp.maximum(g.sum(-1), 1e-6), 0, 1)
    add = add.at[..., SMELT].multiply(boost) * minded(run, hands)[..., None]
    return add.sum(-1) - used * (run[..., 0] + price * run[..., 1]) - make, add


def quality(g, heat, watts, run, make, pop, blocks, price, hands):
    """[9] how good a contraption is at each output, wanted or not, for its cost. Only used to compare within a niche.
    SHARE of all the work there is to do counts as cost whatever stands there, so that a trinket that costs next to nothing
    does not hold the place against a mill that would feed everybody."""
    most = 2 + .25 * pop                                                                 # more than a place can use counts little
    v = jnp.concatenate([g, .01 * watts[None]])
    v = v * most / (v + most)
    v = v.at[SMELT].set(jnp.where(heat > OPEN_FIRE, v[SMELT] / (v[SMELT] + .3) * (heat - 600) / 200, 0.))
    v = v * minded(run, hands)
    # of two that do the same, the plainer one
    q = v / (run[0] + price * run[1] + make + BASE + SHARE * most) * PLAIN ** blocks.astype(jnp.float32)
    return jnp.where(v > .004, q, 0.)


def niches(src, heat):
    """[..., 9] niche of each output."""
    src = src.at[..., SMELT].set(jnp.searchsorted(jnp.asarray(BANDS), heat))
    return jnp.arange(N_CH) * 4 + src


def pack(a, moves):
    """[..., 3, 120] int32 and [..., 120] bool (this block goes round) -> [..., 2, 120] uint8."""
    return jnp.stack([a[..., 0, :] * 6 + a[..., 1, :], a[..., 2, :] + 128 * moves], -2).astype(jnp.uint8)


def unpack(b):
    b = b.astype(jnp.int32)
    return jnp.stack([b[..., 0, :] // 6, b[..., 0, :] % 6, b[..., 1, :] % 128], -2)


def moving(b):
    return b[..., 1, :] >= 128


def fresh(S):
    f, i = lambda *s: jnp.zeros((S, N_NICHE, *s), jnp.float32), lambda *s: jnp.full((S, N_NICHE, *s), -1, jnp.int32)
    return dict(blocks=jnp.zeros((S, N_NICHE, 2, K.N_BLOCKS), jnp.uint8), q=f(), g=f(K.N_EFFECTS), heat=f(), run=f(2), make=f(),
                tries=i() + 1, parent=i(2), who=i(), who_uid=i())


def clear(yard, gone):
    """New ground where `gone` [S]: whatever stood there belonged to another place."""
    z = fresh(1)
    return {k: jnp.where(gone.reshape(-1, *[1] * (v.ndim - 1)), z[k], v) for k, v in yard.items() if k != "blocks"} | {"blocks": yard["blocks"]}


def bring(yard, site, q, niche, row, tidying):
    """Let new contraptions [P] compete for their places. q, niche [P, 9]; row: dict of [P, ...] to store. The count of
    fruitless tries is handed on, less the more was gained: a hair's breadth better is no new beginning, and one that only
    had something left off (`tidying` [P]) is as finished as before.
    -> (yard, won [P, 9], gain [P, 9] 0..1: a better mill by a tenth is .1, a kind of thing never seen here .86)."""
    S, P = yard["q"].shape[0], q.shape[0]
    seg = jnp.where((site[:, None] >= 0) & (q > 0), site[:, None] * N_NICHE + niche, S * N_NICHE).reshape(-1)
    x, i = q.reshape(-1), jnp.arange(P * N_CH)
    old = jnp.concatenate([yard["q"].reshape(-1), jnp.full(1, jnp.inf)])
    top = jax.ops.segment_max(x, seg, num_segments=S * N_NICHE + 1)
    first = jax.ops.segment_min(jnp.where(x == top[seg], i, P * N_CH), seg, num_segments=S * N_NICHE + 1)
    won = (first[seg] == i) & (x > 1.01 * old[seg])
    to = jnp.where(won, seg, S * N_NICHE)
    keep = jnp.where(jnp.repeat(tidying, N_CH), 1., jnp.clip(old[seg] / jnp.maximum(x, 1e-9), 0, 1) ** 8)
    tries = (jnp.concatenate([yard["tries"].reshape(-1), jnp.zeros(1, jnp.int32)])[seg] * keep).astype(jnp.int32)
    new = {}
    for k, v in yard.items():
        src = x if k == "q" else tries if k == "tries" else jnp.repeat(row[k], N_CH, 0)
        new[k] = v.reshape(S * N_NICHE, *v.shape[2:]).at[to].set(src.astype(v.dtype), mode="drop").reshape(v.shape)
    gain = 1 - jnp.exp(-jnp.clip(jnp.log(jnp.maximum(x, 1e-6) / jnp.maximum(old[seg], 1e-6)), 0, 2))
    return new, won.reshape(P, N_CH), jnp.where(won, gain, 0.).reshape(P, N_CH)
