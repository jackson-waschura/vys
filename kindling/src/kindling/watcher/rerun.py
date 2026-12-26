"""Rerun the world with other dice and at most one thing changed.

The dice are the key that `world.step` hands to each system. Weather, plague strains and the crust read the planet's own
key instead, so every rerun has the same weather: what varies is what people and lightning happen to do.
"""
import functools
import time
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K, events, know
from ..core.grid import make_grid
from ..core.names import EV
from ..core.struct import struct

CHUNK = K.STEPS_PER_SEASON
_USEFUL = jnp.array([5, 5, 1, 5, 1, 1, 1, .1])
_DESIGN = jnp.array([EV[k] for k in ("invention", "first_of_kind", "machine_built", "machine_burst", "machine_worn_out")])


@struct
class Change:
    """The one thing that differs; -1 leaves a field out. All of it is data, so every change runs the same compiled code."""
    kill: jnp.ndarray         # person uid who dies in the first week
    forget: jnp.ndarray       # design slot that nobody understands any more and whose machines are gone
    calm_step: jnp.ndarray    # week in which ...
    calm_cell: jnp.ndarray    # ... the strain around this cell slips away without a quake,
    calm_km: jnp.ndarray      # within this distance,
    no_vent: jnp.ndarray      # 1: and no volcano opens
    heal: jnp.ndarray         # site uid kept free of sickness ...
    heal_until: jnp.ndarray   # ... up to this step


def change(**kw):
    d = dict(kill=-1, forget=-1, calm_step=-1, calm_cell=-1, calm_km=0., no_vent=0, heal=-1, heal_until=-1)
    assert set(kw) <= set(d), kw
    return Change(**{k: jnp.float32(v) if k == "calm_km" else jnp.int32(v) for k, v in {**d, **kw}.items()})


def _begin(w, ch):
    from ..people import kill
    p = w.ppl
    w = kill(w, p.alive & (p.uid == ch.kill) & (ch.kill >= 0), "unknown")
    on, D = ch.forget >= 0, w.lib.alive.shape[0]
    p, s = w.ppl, w.sites
    gone = on & (s.machine == ch.forget)
    return w.replace(ppl=p.replace(know=p.know & ~know.bit(ch.forget, p.know.shape[1])),
                     lib=w.lib.replace(alive=w.lib.alive & ~(on & (jnp.arange(D) == ch.forget))),
                     sites=s.replace(machine=jnp.where(gone, -1, s.machine), count=jnp.where(gone, 0., s.count),
                                     wear=jnp.where(gone, 0., s.wear)))


def _calm(w, ch, g):
    now = w.step == ch.calm_step
    km = K.RADIUS_KM * jnp.sqrt(jnp.maximum(2 - 2 * g.xyz @ g.xyz[jnp.clip(ch.calm_cell, 0)], 0))
    stress = jnp.where(now & (ch.calm_cell >= 0) & (km <= ch.calm_km), jnp.minimum(w.land.stress, .2), w.land.stress)
    rate = jnp.where(now & (ch.no_vent > 0), 0., w.causes.tectonics)
    return w.replace(land=w.land.replace(stress=stress), causes=w.causes.replace(tectonics=rate))


def _heal(w, ch):
    ill = (w.sites.uid == ch.heal) & (ch.heal >= 0) & (w.step <= ch.heal_until)
    return w.replace(life=w.life.replace(plague=jnp.where(ill, 0., w.life.plague)))


def systems_of(systems=None):
    """The systems that make up a week, in order: `world.STEPS`, or others for a small test world."""
    from .. import world
    return world.STEPS if systems is None else systems


@functools.lru_cache(maxsize=4)
def _runner(cfg, systems):
    g = jax.tree.map(jnp.asarray, make_grid(cfg.n_face))

    def week(w, salt, dice_from, ch):
        """`world.step`, with the change applied around `nature` and a different key from week `dice_from` on."""
        key = jax.random.fold_in(w.key, w.step)
        key = jax.lax.cond((salt > 0) & (w.step >= dice_from), lambda k: jax.random.fold_in(k, 0x3A17 + salt), lambda k: k, key)
        w = w.replace(ev=events.clear(w.ev))
        for i, m in enumerate(systems):
            f = getattr(m, "step", None)
            if not f:
                continue
            if m.__name__ == "kindling.nature":
                rate = w.causes.tectonics
                w = f(_calm(_heal(w, ch), ch, g), cfg, g, jax.random.fold_in(key, i))
                w = _heal(w, ch)
                w = w.replace(causes=w.causes.replace(tectonics=rate))
            else:
                w = f(w, cfg, g, jax.random.fold_in(key, i))
        return w.replace(step=w.step + 1)

    def look(w):
        """This week's events with what is needed to compare machines and materials later."""
        e, d = w.ev, jnp.clip(w.ev.a, 0, cfg.max_designs - 1)
        best = jnp.argmax(w.lib.prof.effect[d].max(1) / _USEFUL, 1).astype(jnp.int32)
        on = jnp.arange(K.EVENTS_PER_STEP) < e.n
        return {"step": jnp.broadcast_to(w.step, e.kind.shape), "kind": jnp.where(on, e.kind, 0), "cell": e.cell, "a": e.a, "b": e.b,
                "mag": e.mag, "does": jnp.where((e.kind[:, None] == _DESIGN).any(1), best, -1),
                "props": w.mats.props[jnp.clip(e.a, 0, K.N_MATS - 1)]}

    def run(w, salt, dice_from, ch, n):
        blank = jax.tree.map(lambda x: jnp.zeros((CHUNK, *x.shape), x.dtype), jax.eval_shape(look, w))

        def body(c):
            i, w, out = c
            w2 = jax.tree.map(lambda a, b: a if jnp.issubdtype(b.dtype, jax.dtypes.prng_key) else jnp.asarray(a, b.dtype), week(w, salt, dice_from, ch), w)
            return i + 1, w2, jax.tree.map(lambda b, x: b.at[i].set(x), out, look(w2))
        _, w, out = jax.lax.while_loop(lambda c: c[0] < n, body, (jnp.int32(0), w, blank))
        return w, out
    return jax.jit(run), jax.jit(_begin)


def rerun(w, cfg, salt, until, ch, *, dice_from=None, actions=(), happened=None, apply_fn=None, systems=None):
    """Run from w to step `until`. salt 0 keeps the recorded dice. Returns (events as a list of dicts, step reached).
    Ends early at the first event for which happened(event) holds. actions: logged god actions still to come."""
    run, begin = _runner(cfg, systems_of(systems))
    s = int(w.step)
    dice_from = s if dice_from is None else dice_from
    w = begin(w, ch)
    seen, todo = [], sorted((a for a in actions if a["step"] > s), key=lambda a: a["step"])
    while s < until:
        stop = min([until, s + CHUNK, *(a["step"] for a in todo[:1])])
        w, out = run(w, jnp.int32(salt), jnp.int32(dice_from), ch, jnp.int32(stop - s))
        out, s = jax.device_get(out), stop
        for t, r in zip(*np.nonzero(out["kind"]), strict=True):
            e = {k: v[t, r] for k, v in out.items()}
            seen.append(e)
            if happened and happened(e):
                return seen, s
        while todo and todo[0]["step"] == s:
            try:
                w = apply_fn(w, todo[0]["action"])
            except ValueError:                       # its subject may never have existed in this history
                pass
            todo.pop(0)
    return seen, s


def ensemble(arms, cfg, until, happened, *, trials=12, budget_s=60., progress=None, actions=(), apply_fn=None, dice_from=None, systems=None):
    """Rerun each arm (world, Change) with the same `trials` sets of dice. happened(event) -> bool.
    Arms take turns, so when the time runs out all have had the same number of tries. Returns ([times it happened per arm],
    tries per arm, seconds). The first round is always finished and does not count towards the budget: it may compile."""
    count, n, t0, start = [0] * len(arms), 0, time.monotonic(), None
    for salt in range(1, trials + 1):
        t = time.monotonic()
        if n > 1 and start is not None and t - start + (t - start) / (n - 1) > budget_s:
            break
        for i, (w, ch) in enumerate(arms):
            hit = [False]

            def test(e, hit=hit):
                hit[0] = hit[0] or bool(happened(e))
                return hit[0]
            rerun(w, cfg, salt, until, ch, dice_from=dice_from, actions=actions, happened=test, apply_fn=apply_fn, systems=systems)
            count[i] += hit[0]
        n += 1
        start = start or time.monotonic()
        if progress:
            progress(n, trials, list(count))
    return count, n, time.monotonic() - t0
