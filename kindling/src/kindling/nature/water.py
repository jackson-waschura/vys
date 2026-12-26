"""Water on the ground: snow, soil, rivers, lakes. Nothing is created or lost on land except as stated here:
rain = evaporation + change in snow and soil + runoff, and every drop of runoff reaches the end of its river."""
import math
import jax
import jax.numpy as jnp
from ..core.det import segsum
from ..core.names import E

WEEK_S = 604800.0
FLOW_Q = 1e-4          # m3/s per integer unit when adding up rivers


def smooth01(x, lo, hi):
    u = jnp.clip((x - lo) / (hi - lo), 0, 1)
    return u * u * (3 - 2 * u)


def capacity(soil):
    """mm of water the root zone holds."""
    return 90.0 + 160.0 * soil


def ground(T, rain, snow, moist, soil, forest, wind, land):
    """One week of the soil bucket. Returns dict of new snow, moist, plus et, runoff, melt, all mm/week."""
    cap = capacity(soil)
    frozen = smooth01(-T, 0, 5)
    falls = rain * smooth01(-T, -2.5, 1.5)
    # days above freezing melt snow even when the week's mean is a little below
    melt = jnp.minimum(snow + falls, 24.0 * jax.nn.softplus((T - .5) / 1.2) * 1.2)
    lying = snow + falls - melt
    creep = .03 * jnp.maximum(lying - 1800, 0)          # deep ice flows downhill and joins the rivers
    lying = lying - creep
    liquid = rain - falls + melt
    store = moist * cap
    fast = liquid * jnp.clip(.75 * moist ** 2 + .6 * frozen, 0, .95)
    pet = 6.2 * jnp.exp(.062 * jnp.clip(T, -40, 50)) * (.7 + .05 * wind) * (1 - .8 * frozen) * (1 - .8 * smooth01(lying, 2, 20))
    wetted = store + liquid - fast
    et = jnp.minimum(wetted, pet * jnp.clip(moist / .5, 0, 1) * (.6 + .4 * forest))
    drain = .035 * wetted * jnp.clip(moist, 0, 1) ** 2 * (1 - .9 * frozen)
    left = wetted - et - drain
    over = jnp.maximum(left - cap, 0)
    left = left - over
    z = lambda x: jnp.where(land, x, 0.0)
    return dict(snow=z(lying), moist=jnp.where(land, left / cap, 1.0), et=z(et), runoff=z(fast + drain + over + creep), melt=z(melt), pet=pet)


def sweeps(n_face):
    return math.ceil(math.log2(8 * n_face))


def gather_rivers(local, down, land, n_face):
    """Total flow through every cell: its own runoff plus everything upstream, by pointer doubling. Whole numbers, so
    exact and order-free. local: m3/s, below 0 where water is taken out. River mouths (first sea cell) and inland sinks receive the full flow."""
    C = down.shape[0]
    me = jnp.arange(C, dtype=jnp.int32)
    to = jnp.where(land & (down != me), down, C).astype(jnp.int32)
    acc = jnp.round(local / FLOW_Q).astype(jnp.int32)

    def double(_, s):
        acc, to = s
        return (acc + jax.ops.segment_sum(acc, to, num_segments=C + 1)[:C],
                jnp.concatenate([to, jnp.array([C], jnp.int32)])[to])
    acc, _ = jax.lax.fori_loop(0, sweeps(n_face), double, (acc, to))
    return jnp.maximum(acc, 0).astype(jnp.float32) * FLOW_Q


def river_speed(flow, height, down, dist_down, ice, gravity):
    """m/s a paddle can use. Steeper and fuller rivers run faster, frozen or dry ones not at all."""
    slope = jnp.clip((height - jnp.maximum(height[down], 0)) / dist_down / 1000, 2e-4, .08)
    v = 1.0 * (jnp.maximum(flow, 1e-3) / 20) ** .14 * (slope / .006) ** .3 * jnp.sqrt(gravity / 9.8)
    return jnp.clip(v * smooth01(flow, .15, 2.0) * jnp.clip(1.15 - 1.3 * ice, 0, 1), 0, 6)


def lifted(w, g, C):
    """Water that machines raise onto fields this week, m3 per cell: (from rivers, from lakes).
    Fields lie 4 m above the water, take at most 45 mm a week, and half a river is out of reach."""
    s, wat = w.sites, w.water
    asked = segsum(jnp.where(s.alive, jnp.minimum(s.output[:, E["lift"]] * 1000 / 4.0, 2e8), 0), jnp.where(s.alive, s.cell, -1), C, q=1.0)
    asked = jnp.minimum(asked, 45.0 * 1e3 * g.area * w.life.farm)
    river = jnp.minimum(asked, .5 * wat.flow * WEEK_S * (1 - w.sky.ice))
    return river, jnp.minimum(asked - river, .1 * wat.lake * g.area * 1e6)


def downstream(x, down, land, C):
    """Move an amount one cell down its river; returns what arrives in each cell."""
    me = jnp.arange(C, dtype=jnp.int32)
    return segsum(jnp.where(land & (down != me), x, 0.0), down, C, q=1e-5)
