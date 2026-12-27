"""Rerun the world with other dice and at most one thing changed.

The dice are the key that `world.step` hands to each system. Weather, plague strains and the crust read the planet's own
key instead, so every rerun has the same weather: what varies is what people and lightning happen to do.

One compiled season serves every rerun. A season keeps about one core busy, so reruns go side by side in threads, each
with its own world; batching them inside one call would turn every "only in some weeks" of the simulation into "always".
"""
import dataclasses
import functools
import os
import time
from concurrent.futures import ThreadPoolExecutor
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K, events, know
from ..core.grid import make_grid
from ..core.names import EV
from ..core.struct import struct
from ..economy.needs import melting
from . import words

CHUNK = K.STEPS_PER_SEASON
_WORTH = jnp.array(words.WORTH)
_DESIGN = jnp.array([EV[k] for k in ("invention", "first_of_kind", "machine_built", "machine_burst", "machine_worn_out")])


@struct
class Change:
    """The one thing that differs; -1 leaves a field out. All of it is data, so every change runs the same compiled code."""
    kill: jnp.ndarray         # person uid who dies ...
    kill_step: jnp.ndarray    # ... when the rerun reaches this week; -1: at once
    forget: jnp.ndarray       # design slot that nobody understands any more and whose machines are gone
    calm_step: jnp.ndarray    # week in which ...
    calm_cell: jnp.ndarray    # ... the strain around this cell slips away without a quake,
    calm_km: jnp.ndarray      # within this distance,
    no_vent: jnp.ndarray      # 1: and no volcano opens
    heal: jnp.ndarray         # site uid kept free of sickness ...
    heal_until: jnp.ndarray   # ... up to this step


def change(**kw):
    d = dict(kill=-1, kill_step=-1, forget=-1, calm_step=-1, calm_cell=-1, calm_km=0., no_vent=0, heal=-1, heal_until=-1)
    assert set(kw) <= set(d), kw
    return Change(**{k: jnp.float32(v) if k == "calm_km" else jnp.int32(v) for k, v in {**d, **kw}.items()})


def _end_life(w, ch, now):
    from ..people import kill
    return kill(w, w.ppl.alive & (w.ppl.uid == ch.kill) & (ch.kill >= 0) & now, "unknown")


def _begin(w, ch):
    w = _end_life(w, ch, ch.kill_step < 0)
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
        w = _end_life(w, ch, ch.kill_step == w.step)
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

    def good_at(prof, d):
        """What a machine is good at, one bit per effect: its best and anything at least half as useful. Two uses often
        come so close that a hair decides which is called the best."""
        use = melting(prof.effect[d], prof.temp[d]).max(-2) * _WORTH
        top = use.max(-1, keepdims=True)
        return (((use >= .5 * top) & (top > 0)) << jnp.arange(K.N_EFFECTS)).sum(-1).astype(jnp.int32)

    def look(w):
        """This week's events with what is needed to compare machines and materials later."""
        e, d = w.ev, jnp.clip(w.ev.a, 0, cfg.max_designs - 1)
        on = jnp.arange(K.EVENTS_PER_STEP) < e.n
        return {"step": jnp.broadcast_to(w.step, e.kind.shape), "kind": jnp.where(on, e.kind, 0), "cell": e.cell, "a": e.a, "b": e.b,
                "mag": e.mag, "does": jnp.where((e.kind[:, None] == _DESIGN).any(1), good_at(w.lib.prof, d), 0),
                "props": w.mats.props[jnp.clip(e.a, 0, K.N_MATS - 1)]}

    def places(w):
        """Who lives where, and what the machines standing there are good at."""
        s = w.sites
        use = good_at(w.lib.prof, jnp.clip(s.machine, 0, cfg.max_designs - 1))                    # [S, 6]
        use = jnp.where((s.machine >= 0) & (s.count > 0) & s.alive[:, None], use, 0)
        does = (((use[..., None] >> jnp.arange(K.N_EFFECTS)) & 1).max(1) << jnp.arange(K.N_EFFECTS)).sum(1)
        return {"cell": jnp.where(s.alive, s.cell, -1), "founded": s.founded, "pop": jnp.where(s.alive, s.pop, 0), "does": does}

    def run(w, salt, dice_from, ch, n):
        blank = jax.tree.map(lambda x: jnp.zeros((CHUNK, *x.shape), x.dtype), jax.eval_shape(look, w))

        def body(c):
            i, w, out = c
            w2 = jax.tree.map(lambda a, b: a if jnp.issubdtype(b.dtype, jax.dtypes.prng_key) else jnp.asarray(a, b.dtype), week(w, salt, dice_from, ch), w)
            return i + 1, w2, jax.tree.map(lambda b, x: b.at[i].set(x), out, look(w2))
        _, w, out = jax.lax.while_loop(lambda c: c[0] < n, body, (jnp.int32(0), w, blank))
        return w, out, places(w)
    return jax.jit(run), jax.jit(_begin)


@dataclasses.dataclass
class Lane:
    """One rerun on its way: a world, its change and its dice, and what has been seen of it."""
    w: object
    ch: Change
    salt: int                 # 0 keeps the recorded dice throughout
    dice_from: int            # week from which the dice are new
    todo: list                # logged god actions still to come
    step: int = -1
    seen: list = dataclasses.field(default_factory=list)       # events, each a dict
    steps: list = dataclasses.field(default_factory=list)      # weeks at which `where` was taken
    where: list = dataclasses.field(default_factory=list)      # `places` at those weeks


def lane(w, ch, salt, dice_from=None, actions=()):
    s = int(w.step)
    return Lane(w, ch, salt, s if dice_from is None else dice_from, sorted((a for a in actions if a["step"] > s), key=lambda a: a["step"]))


def carry_on(x, cfg, until, apply_fn=None, systems=None):
    """Move a lane forward to week `until`."""
    run, begin = _runner(cfg, systems_of(systems))
    if x.step < 0:
        x.w, x.step = begin(x.w, x.ch), int(x.w.step)
    while x.step < until:
        stop = min([until, x.step + CHUNK, *(a["step"] for a in x.todo[:1])])
        x.w, out, where = run(x.w, jnp.int32(x.salt), jnp.int32(x.dice_from), x.ch, jnp.int32(stop - x.step))
        (out, where), x.step = jax.device_get((out, where)), stop
        for t, r in zip(*np.nonzero(out["kind"]), strict=True):
            x.seen.append({k: v[t, r] for k, v in out.items()})
        x.steps.append(stop)
        x.where.append(where)
        while x.todo and x.todo[0]["step"] == x.step:
            try:
                x.w = apply_fn(x.w, x.todo[0]["action"])
            except ValueError:                       # its subject may never have existed in this history
                pass
            x.todo.pop(0)
    return x


def workers():
    """Reruns side by side: all cores but one, or KINDLING_RERUNS."""
    return max(int(os.environ.get("KINDLING_RERUNS", 0)) or (os.cpu_count() or 2) - 1, 1)


def together(lanes, cfg, until, *, least=None, deadline=None, progress=None, apply_fn=None, systems=None, stride=2 * CHUNK):
    """Carry all lanes on to `until`, half a year at a time so that they always stand at the same week. Once `least` is
    reached they stop when `deadline` (time.monotonic) will have passed. Returns the week they all reached."""
    s = min(x.step if x.step >= 0 else int(x.w.step) for x in lanes)
    first, least = s, until if least is None else least
    move = lambda x, to: carry_on(x, cfg, to, apply_fn, systems)
    with ThreadPoolExecutor(workers()) as pool:
        if not _warm(cfg, systems):
            move(lanes[0], min(s + stride, until))       # compile once, not once per thread
        while s < until:
            t, s = time.monotonic(), min(s + stride, until)
            list(pool.map(lambda x: move(x, s), lanes))
            if progress:
                progress((s - first) / max(until - first, 1))
            now = time.monotonic()
            if deadline is not None and s >= least and now + (now - t) > deadline:
                break
    return s


_ran = set()


def _warm(cfg, systems):
    key = cfg, systems_of(systems)
    known = key in _ran
    _ran.add(key)
    return known
