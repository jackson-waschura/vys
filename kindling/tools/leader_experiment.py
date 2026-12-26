"""Experiments on leaders.

  python tools/leader_experiment.py                  does losing a leader matter more than losing anyone else?
  python tools/leader_experiment.py --compare        learned plans against one fixed split
  python tools/leader_experiment.py --train 300      train the founders' instincts for N seconds (writes instincts.npz)

The main experiment: take a world at some year, copy it, strike down one person in each copy, and run all copies on
with the same dice. The gap between a copy and the untouched run is what that one person was worth to the settlement.
Leaders are compared with random grown people of the same settlement in the same world at the same moment. It runs in
the toy economy by default; --world real uses kindling.world once that package exists.
"""
import argparse
import functools
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from kindling import lead
from kindling.core import grid
from kindling.core.config import Cfg, STEPS_PER_YEAR as YEAR, TIERS
from kindling.lead import policy, toy

NET = pathlib.Path(policy.__file__).with_name("instincts.npz")
CFG = Cfg(16, 1024, 12, 32, 32, 4)
SITES, POP = 12, 36


def start(cfg, g, key):
    return lead.init(toy.make(cfg, g, key, SITES, POP), cfg, g)


def tune(w, **kw):
    return w.replace(learn=w.learn.replace(lead={**w.learn.lead, **{k: jnp.float32(v) for k, v in kw.items()}}))


def train(seconds, batch=16, years=14, rate=.004, resume=True):
    cfg, g = CFG, grid.make_grid(CFG.n_face)
    shared = ("net", "m", "v", "var", "gen")
    make = jax.jit(jax.vmap(lambda k: tune(start(cfg, g, k), rate=0.)))

    @jax.jit
    def season(w, on):
        w = tune(w, rate=0.)
        w = w.replace(learn=w.learn.replace(lead={**w.learn.lead, "rate": jnp.broadcast_to(on, (batch,))}))
        w, pop = jax.vmap(lambda w: toy.run(w, cfg, g, 13, lambda w: ((w.sites.pop * w.sites.fed).sum(), w.sites.pop.sum())))(w)
        m = w.learn.lead
        same = {k: jax.tree.map(lambda a: jnp.broadcast_to(a.mean(0), a.shape), m[k]) for k in shared}
        return w.replace(learn=w.learn.replace(lead={**m, **same})), jax.tree.map(jnp.sum, pop)

    t0, epoch, keep = time.time(), 0, None
    if not resume and NET.exists():
        NET.unlink()
    while time.time() - t0 < seconds:
        w = make(jax.vmap(jax.random.key)(jnp.arange(batch) + 10_000 + 97 * int(t0 % 1e5) + epoch * batch))
        if keep:
            w = w.replace(learn=w.learn.replace(lead={**w.learn.lead, **keep}))
        fed = n = 0.
        for q in range(years * 4):
            w, (f, p) = season(w, jnp.float32(rate * min(1, (seconds - time.time() + t0) / seconds + .15)))
            fed, n = fed + float(f), n + float(p)
            if time.time() - t0 > seconds:
                break
        m = w.learn.lead
        keep = {k: m[k] for k in shared}
        np.savez_compressed(NET, **{k: np.asarray(v[0], np.float32) for k, v in m["net"].items()})
        print(f"epoch {epoch} {time.time() - t0:.0f}s fed {fed / n:.3f} people {n / batch / 13 / (q + 1):.0f}", flush=True)
        epoch += 1


def compare(n=8, years=16, seed0=500):
    """Same planets, same dice; only the plans differ."""
    cfg, g = CFG, grid.make_grid(CFG.n_face)

    @jax.jit
    @jax.vmap
    def go(key, fixed, learning):
        w = tune(start(cfg, g, key), fixed=fixed, learning=learning)
        return toy.run(w, cfg, g, years * YEAR, lambda w: jnp.stack([
            w.sites.pop.sum(), (w.sites.pop * w.sites.fed).sum(), (w.sites.pop * w.sites.warm).sum()]))[1]

    keys = jax.vmap(jax.random.key)(jnp.arange(n) + seed0)
    out = {}
    for name, fx, ln in [("fixed split", 1., 1.), ("instincts, no learning", 0., 0.), ("instincts, learning on", 0., 1.)]:
        r = np.asarray(go(keys, jnp.full(n, fx), jnp.full(n, ln)))
        out[name] = r[:, -4 * YEAR:, 0].mean(1)
        print(f"{name:24s} people in last 4 years {out[name].mean():6.0f}   fed {r[..., 1].sum() / r[..., 0].sum():.3f}"
              f"   warm {r[..., 2].sum() / r[..., 0].sum():.3f}", flush=True)
    base = out["fixed split"]
    for k, v in out.items():
        print(f"{k:24s} people relative to fixed, per planet: {np.round(v / base, 2)}")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--train", type=float, default=0)
    a.add_argument("--fresh", action="store_true")
    a.add_argument("--rate", type=float, default=.004)
    a.add_argument("--compare", action="store_true")
    a = a.parse_args()
    if a.train:
        train(a.train, resume=not a.fresh, rate=a.rate)
    elif a.compare:
        compare()
