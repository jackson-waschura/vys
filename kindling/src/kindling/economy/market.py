"""Goods run downhill in value. Strangers barter at a price between what the giver and the taker think a thing is worth, and
neither side gives much more than it gets. Within one leader's tree goods are simply sent where they are worth most."""
import jax.numpy as jnp

from ..core.det import segsum
from ..core.names import E, EV, J
from . import roles
from .needs import LOAD_T
from .util import emit_top

Q = 1e-4                 # flows are whole multiples of 100 g, so what leaves is exactly what arrives
OPEN_T = .02             # t/week that counts as a trade route opening


def carry(w, haul_kw, workers):
    """[S] tonnes one carrier moves, with whatever pulls for them."""
    return LOAD_T * (1 + jnp.minimum(haul_kw * 13 / (workers + 1), 12))


def reserve(w):
    """[S,M] tonnes a site will not part with."""
    si, pr = w.sites, w.mats.props
    pop = si.pop.astype(jnp.float32)
    pw, gj = roles.person_weeks(pr), roles.fuel_gj(pr)
    food, fuel = (si.stock * pw).sum(1), (si.stock * gj).sum(1)
    keep_f = jnp.clip(pop * 10 / (food + 1e-3), 0, 1)[:, None] * (pw > 20)
    cold = jnp.clip(1.2 - w.sky.temp[jnp.clip(si.cell, 0)] / 15, .1, 3)
    keep_e = jnp.clip(pop * cold * 4 / (fuel + 1e-3), 0, 1)[:, None] * (gj > 1)
    tool = pop[:, None] * .003 * (roles.tool_quality(pr) > .15)
    return jnp.maximum(si.stock * jnp.maximum(keep_f, keep_e), jnp.minimum(tool, si.stock))


def trade(w, cfg, g):
    si, S = w.sites, cfg.max_sites
    s = jnp.arange(S)[:, None]
    t = jnp.clip(si.link, 0)
    live = (si.link >= 0) & si.alive[:, None] & si.alive[t]
    back = si.link[t] == s[..., None]                                   # [S,L,L] does t link back to s
    mutual = back.any(-1) & live
    rk = jnp.argmax(back, -1)
    own = live & (~mutual | (s < t))                                    # each pair is settled on one row

    pop = si.pop.astype(jnp.float32)
    porters = si.labour[:, J["haul"]] + .02 * pop
    load = carry(w, si.output[:, E["haul"]], porters)
    trip = 2 * si.cost + .03
    per_t = trip / load[:, None]                                        # worker-weeks to deliver a tonne
    per_t_b = trip / load[t]
    v, vt = si.value[:, None, :], si.value[t]
    spare = jnp.maximum(si.stock - reserve(w), 0)
    gain_out = jnp.where(own[..., None], vt - v - per_t[..., None], 0.)
    gain_in = jnp.where(own[..., None], v - vt - per_t_b[..., None], 0.)
    # the keener the difference, the larger the share of spare goods that moves
    keen = lambda gain, base: .15 * jnp.maximum(gain, 0) / (jnp.maximum(gain, 0) + base + 1.)
    out = keen(gain_out, v) * spare[:, None, :]
    inn = keen(gain_in, vt) * spare[t]

    flat = lambda x: x.reshape(-1, x.shape[-1])
    seg_t = jnp.where(own, si.link, -1).reshape(-1)

    def by_site(own_side, far_side):
        """[S,M]: sum of own_side over this row's links plus far_side landing on the linked site."""
        near = jnp.round(own_side / Q).sum(1) * Q
        return near + segsum(flat(far_side), seg_t, S, Q)

    # each porter leaves with what pays best; total weight limited by hands and backs
    def limit(x, gain, cap_from, trips):
        pay = x * jnp.maximum(gain, 0)
        weight = x.sum(-1)
        cap = cap_from / jnp.maximum(trips, 1e-6)
        fit = jnp.minimum(1, cap / jnp.maximum(weight, 1e-6))[..., None]
        best = pay / jnp.maximum(pay.sum(-1, keepdims=True), 1e-9) * jnp.minimum(cap, weight)[..., None]
        return jnp.minimum(x, jnp.where(fit < 1, best, x))
    n_l = jnp.maximum(live.sum(1), 1).astype(jnp.float32)
    out = limit(out, gain_out, (porters / n_l)[:, None], per_t)
    inn = limit(inn, gain_in, (porters / n_l)[t], per_t_b)

    leaving = by_site(out, inn)
    fit = jnp.minimum(1, spare * .9 / jnp.maximum(leaving, 1e-6))
    out, inn = out * fit[:, None, :], inn * fit[t]

    root = jnp.where(si.head >= 0, w.ppl.root[jnp.clip(si.head, 0)], -1 - jnp.arange(S))
    kin = root[:, None] == root[t]
    # Haggling ends in the middle: a lump of metal that is dirt at home and a treasure next door goes for neither. If the giver
    # asked for all it is worth to the taker, those who need it most could never pay, and it would lie in heaps
    price = jnp.sqrt(jnp.maximum(v, .01) * jnp.maximum(vt, .01))
    worth_out, worth_in = (out * price).sum(-1), (inn * price).sum(-1)
    gift = .01 * jnp.minimum(pop[:, None], pop[t])                      # guest-gifts keep a one-sided route alive
    pay_out = jnp.where(kin, 1, jnp.minimum(1, (1.25 * worth_in + gift) / jnp.maximum(worth_out, 1e-6)))
    pay_in = jnp.where(kin, 1, jnp.minimum(1, (1.25 * worth_out + gift) / jnp.maximum(worth_in, 1e-6)))
    whole = lambda x: jnp.floor(x / Q) * Q
    out, inn = whole(out * pay_out[..., None]), whole(inn * pay_in[..., None])

    stock = jnp.maximum(si.stock - by_site(out, inn) + by_site(inn, out), 0)

    sent, got = out.sum(-1), inn.sum(-1)
    mirror = mutual & ~own
    now = jnp.where(mirror, got[t, rk], sent)
    total = sent + got
    before = si.traded + jnp.where(mutual, si.traded[t, rk], 0.)
    opened = own & (before <= 0) & (total > OPEN_T)
    traded = si.traded * .9 + now * .1
    traded = jnp.where(live & (traded > OPEN_T / 40), traded, 0.)
    traded = jnp.where(opened, jnp.maximum(traded, OPEN_T / 20), traded)
    ev = emit_top(w.ev, EV["trade_opened"], si.cell[:, None], si.uid[:, None], si.uid[t],
                  jnp.clip(.2 + .3 * si.cost + .3 * ~kin, 0, 1) * total / (total + .1), opened, 2)
    return w.replace(sites=si.replace(stock=stock, traded=traded), ev=ev)
