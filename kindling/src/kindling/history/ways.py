"""How each settlement makes its living, once a season, so that stories can be found in a recording afterwards. Nothing
here feeds back into the world: it asks the economy's own formulas what they would do with the world as it stands.

    led, deep, direct    people below the leader of all this place's people; levels between them and the lowest; how many
                         follow that leader with nobody in between
    farmers              share of the working hours that go into getting food
    craft, craft_share   the job (JOBS) that takes most of the other hours, and its share of all hours
    sells, sold, sole    the good that brings most when sent out, t a week of it, its share of the worth of all that is sent
    buys, bought         the good that comes in to the greatest worth, t a week
    food_in              food that comes in, as a share of what the place eats
    u0..u5               what each machine slot is mostly good for here this week: an index into EFFECTS, -1 when it stands idle
"""
import jax
import jax.numpy as jnp
from ..core import config as K
from ..core.names import J

WAYS = ["led", "deep", "direct", "farmers", "craft", "craft_share", "sells", "sold", "sole", "buys", "bought", "food_in",
        *[f"u{i}" for i in range(K.MACHINE_SLOTS)]]
_FOOD = jnp.array([J["farm"], J["forage"]])


def ways(w, cfg, g):
    """[S, len(WAYS)] float32."""
    from ..economy import market, needs, roles
    from ..economy.blend import weights
    from ..lead.tree import isum, stats
    s, p, S, Q = w.sites, w.ppl, w.sites.alive.shape[0], w.ppl.alive.shape[0]
    f = lambda x: jnp.nan_to_num(x.astype(jnp.float32))

    # who stands how far below whom
    leader = jnp.where(p.alive & (p.leader >= 0), p.leader, -1)
    root, hop, rank = stats(leader)
    deep = jax.ops.segment_max(jnp.where(p.alive, hop, 0), root, Q)
    direct = isum(jnp.where(leader >= 0, 1, 0), leader, Q)
    top = root[jnp.clip(s.head, 0)]
    has = s.alive & (s.head >= 0)
    tree = [jnp.where(has, x[top], 0) for x in (rank, deep, direct)]

    lab = s.labour.at[:, J["rest"]].set(0.)
    hours = jnp.maximum(lab.sum(1), 1e-3)
    other = lab.at[:, _FOOD].set(0.)
    craft = jnp.argmax(other, 1)

    # one more market day, looked at and thrown away
    got = market.trade(w, cfg, g).sites.stock - s.stock
    paid = got * s.value
    out, inn = jnp.argmin(paid, 1), jnp.argmax(paid, 1)
    pick = lambda x, i: jnp.take_along_axis(x, i[:, None], 1)[:, 0]
    sent, came = -pick(got, out), pick(got, inn)
    food = (jnp.maximum(got, 0) * roles.person_weeks(w.mats.props)).sum(1)
    n = needs.look(w, cfg, g)

    # the use that saves the most work is what a machine is kept for
    d = jnp.clip(s.machine, 0)
    wt = weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp)
    made = needs.melting(jnp.einsum("sp,skpe->ske", wt, w.lib.prof.effect[d]), jnp.einsum("sp,skp->sk", wt, w.lib.prof.temp[d])) * (jnp.where(s.machine >= 0, s.count, 0.) * w.lib.alive[d])[..., None]
    used = made * jnp.minimum(1, n.load / jnp.maximum(made.sum(1), 1e-9))[:, None] * needs.UNIT
    use = jnp.where(used.max(-1) > 1e-3, jnp.argmax(used, -1), -1)

    cols = [*tree, lab[:, _FOOD].sum(1) / hours, craft, pick(other, craft) / hours,
            jnp.where(sent > 1e-3, out, -1), jnp.maximum(sent, 0), -pick(paid, out) / jnp.maximum(-jnp.minimum(paid, 0).sum(1), 1e-6),
            jnp.where(came > 1e-3, inn, -1), jnp.maximum(came, 0), jnp.clip(food / jnp.maximum(n.need, 1), 0, 9)]
    return jnp.concatenate([jnp.stack([f(c) for c in cols], 1), f(use)], 1)
