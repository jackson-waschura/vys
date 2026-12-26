"""Blind variation plus selection, starting from two- and three-block scraps.

Usage: python -m workshop_c.search [seconds=60] [seed=0] [picture.png]

An archive keeps the best design found so far for every (what it does, where, on what footing) niche:
  what   the 8 effects, plus "turning": mechanical power inside
  where  the 8 test conditions
  footing whether it needs people pushing and whether it burns fuel (both measured)
  size    few blocks, some, or many, so that simple things are not crowded out by sprawling ones
Nothing in here knows what a mill or an engine is. The score is the measured effect, with a small charge per block.
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from kindling.core.names import EFFECTS, PROBES
from . import testbed as tb
from .physics import NP, evaluate
from .variation import join, mutate, random_design
from .words import describe, draw, picture

CHANNEL = list(EFFECTS) + ["turning"]
N_CH = len(CHANNEL)
N_FOOT = 4            # bit 0: people push, bit 1: burns fuel
N_SIZE = 3           # up to 6 blocks, up to 14, more
CELLS = N_CH * NP * N_FOOT * N_SIZE
FLOOR = np.array([.01, .01, .01, .1, .05, .002, .01, .0005, .3], np.float32)
FOOT = ["nature alone", "people", "fire", "people and fire"]


def scores(p, n_blocks):
    """[channel, probe] log-score; smelting is judged by the heat reached, once some charge is really heated."""
    v = jnp.concatenate([p.effect.T, p.power[None]], 0)
    q = jnp.log(jnp.maximum(v, 1e-9))
    q = q.at[4].set(p.temp / 100.)
    q = q + .25 * jnp.log(jnp.clip(p.life, 1., 100.) / 100.) - .01 * n_blocks
    good = p.ok & (p.life > 3) & (v > FLOOR[:, None])
    return jnp.where(good, q, -jnp.inf)


def begin(key, avail, batch):
    ds = jax.vmap(lambda k: random_design(k, avail, 3))(jax.random.split(key, CELLS))
    return dict(q=jnp.full(CELLS, -jnp.inf, jnp.float32), design=ds, fresh=jnp.zeros(CELLS, jnp.float32))


def make_round(ms, cs, avail, batch):
    ev = jax.vmap(evaluate, (0, None, None))

    def one(arch, key):
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        full = arch["q"] > -jnp.inf
        u = jax.random.uniform(k1, (2, batch, CELLS))
        # Niches that have lately been opened or much improved get more tries.
        # Pick a channel-and-footing first, then a niche, so crowded trades do not take every turn.
        load = jnp.broadcast_to(full.reshape(N_CH, NP, N_FOOT, N_SIZE).sum(1, keepdims=True), (N_CH, NP, N_FOOT, N_SIZE)).ravel()
        g = -jnp.log(-jnp.log(jnp.clip(u, 1e-7, 1 - 1e-7))) - jnp.log(jnp.maximum(load, 1.)) + jnp.log(.1 + arch["fresh"])
        pick = jnp.argmax(jnp.where(full | ~full.any(), g, -jnp.inf), -1)
        a, b = (jax.tree.map(lambda x: x[pick[i]], arch["design"]) for i in (0, 1))
        mixed = jax.vmap(join)(jax.random.split(k2, batch), a, b)
        use_mix = jax.random.uniform(k3, (batch,)) < .15
        a = jax.tree.map(lambda m, s: jnp.where(use_mix[:, None, None, None], m, s), mixed, a)
        kids = jax.vmap(mutate, (0, 0, None))(jax.random.split(k4, batch), a, avail)
        fresh = jax.vmap(random_design, (0, None))(jax.random.split(k5, batch), avail)
        new = jnp.arange(batch) < jnp.where(full.any(), batch // 16, batch)
        kids = jax.tree.map(lambda f, s: jnp.where(new[:, None, None, None], f, s), fresh, kids)
        p = ev(kids, ms, cs)
        nb = (kids.part > 0).sum((1, 2, 3))
        q = jax.vmap(scores)(p, nb)                                                       # [B, ch, probe]
        foot = (p.crew > .5).astype(jnp.int32) + 2 * (p.fuel.max(-1) > 0)
        kind = foot * N_SIZE + (nb > 6) + (nb > 14)
        q = jnp.where(kind[:, None, None, None] == jnp.arange(N_FOOT * N_SIZE), q[..., None], -jnp.inf).reshape(batch, CELLS)
        i, top = jnp.argmax(q, 0), q.max(0)
        win = (top >= arch["q"]) & (top > -jnp.inf)                                        # ties replace: neutral drift
        better = top > arch["q"]
        sel = lambda n, o: jnp.where(win.reshape((-1,) + (1,) * (o.ndim - 1)), n[i], o)
        arch = dict(q=jnp.where(win, top, arch["q"]), design=jax.tree.map(sel, kids, arch["design"]),
                    fresh=jnp.maximum(arch["fresh"] * .98, (top > arch["q"] + .05).astype(jnp.float32)))
        return arch, (better.sum(), full.sum())

    return jax.jit(lambda arch, keys: jax.lax.scan(one, arch, keys))


def run(seconds=60., seed=0, batch=256, chunk=4, ms=None, cs=None, log=print, rounds=None):
    ms, cs = tb.mats() if ms is None else ms, tb.causes() if cs is None else cs
    key = jax.random.key(seed)
    go = make_round(ms, cs, ms.alive, batch)
    arch = begin(jax.random.fold_in(key, 999), ms.alive, batch)
    t0 = time.time()
    arch_, _ = go(arch, jax.random.split(key, chunk))
    jax.block_until_ready(arch_["q"])
    log(f"compiled in {time.time() - t0:.0f}s")
    t0, n, mark = time.time(), 0, 0
    trace = []
    while (time.time() - t0 < seconds) if rounds is None else (n < rounds):
        arch, _ = go(arch, jax.random.split(jax.random.fold_in(key, n), chunk))
        q = np.asarray(arch["q"])
        n += chunk
        trace.append((n * batch, q))
        if time.time() - t0 > mark:
            mark += max(seconds / 6, 5)
            log(f"{time.time() - t0:5.0f}s {n * batch:8d} tried  niches filled {int((q > -np.inf).sum()):4d}/{CELLS}")
    log(f"{n * batch} designs in {time.time() - t0:.0f}s = {n * batch / (time.time() - t0):.0f}/s")
    return arch, ms, cs, trace


def report(arch, ms, cs, log=print, names=None, path=None):
    """Tables of the best value in every niche, then the most telling machines drawn."""
    q4 = np.asarray(arch["q"]).reshape(N_CH, NP, N_FOOT, N_SIZE)
    q, size = q4.max(-1), q4.argmax(-1)
    ev = jax.jit(evaluate)
    got = {}
    for c, b, f in np.argwhere(np.isfinite(q)):
        i = np.ravel_multi_index((c, b, f, size[c, b, f]), q4.shape)
        d = jax.tree.map(lambda x: np.asarray(x[i]), arch["design"])
        p = jax.device_get(ev(d, ms, cs))
        got[c, b, f] = (p.power[b] if c == N_CH - 1 else p.temp[b] if c == 4 else p.effect[b, c]), d, p
    for f in range(N_FOOT):
        log(f"\n{FOOT[f]:16s}" + "".join(f"{str(tuple(int(v) for v in t)):>12s}" for t in PROBES))
        for c in range(N_CH):
            if any((c, b, f) in got for b in range(NP)):
                log(f"{CHANNEL[c]:>16s}" + "".join(f"{got[c, b, f][0]:12.3g}" if (c, b, f) in got else "           -" for b in range(NP)))
    shown, titles = [], []
    want = [(8, 0, 2), (8, 0, 0)] + [(c, b, f) for f, b in ((1, 0), (0, 1), (0, 2), (0, 4), (0, 3), (2, 0), (3, 0)) for c in (0, 1, 2, 4, 5, 6, 7)]
    for c, b, f in want:
        if (c, b, f) not in got or (f >= 2 and c not in (4, 8)):
            continue
        v, d, p = got[c, b, f]
        log(f"\n### {CHANNEL[c]} by {FOOT[f]}: {v:.3g} at (water, wind, air) = {PROBES[b]}\n{describe(d, p, ms)}\n{draw(d, names)}")
        shown.append(d)
        titles.append(f"{CHANNEL[c]} by {FOOT[f]}: {v:.3g}\n water,wind,air {PROBES[b]}")
    if path:
        picture(shown[:24], path, titles)
    return got


if __name__ == "__main__":
    a = sys.argv[1:]
    arch, ms, cs, _ = run(float(a[0]) if a else 60., int(a[1]) if len(a) > 1 else 0)
    report(arch, ms, cs, names=tb.NAMES, path=a[2] if len(a) > 2 else None)
    np.savez(a[2] + ".npz", q=arch["q"], part=arch["design"].part, orient=arch["design"].orient, mat=arch["design"].mat) if len(a) > 2 else None
