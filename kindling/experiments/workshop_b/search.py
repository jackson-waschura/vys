"""Blind variation and selection. Knows only: change something, measure it, keep it if it is the best so far
at one kind of output, in one kind of place, among designs of about its size that draw on the same sort of power
(streams, people, or fire: read off the meters, not off the parts).

  PYTHONPATH=experiments:src .venv/bin/python -m workshop_b.search [seconds] [seed] [out_dir]
"""
import sys
import time
import jax
import jax.numpy as jnp
import numpy as np
from kindling.core import config as K
from kindling.core.names import EFFECTS
from kindling.core.config import N_EFFECTS, N_PROBES
from kindling.core.state import Design, empty_design
from kindling.core.struct import struct
from .gen import join, mutate, random_design
from .physics import evaluate_full

CH = N_EFFECTS + 1                       # the 8 effects, and how hot
CREW, SIZE = 3, 4                        # what moves it: wind and water, people, fire; 1-5, 6-10, 11-18, more blocks
CELLS = CH * N_PROBES * CREW * SIZE
BATCH = 256


@struct
class Archive:
    score: jnp.ndarray                   # [CELLS]
    design: Design                       # [CELLS, ...]
    steam: jnp.ndarray                   # [CELLS, NP] W from hot fluid
    tried: jnp.ndarray


def empty():
    return Archive(jnp.zeros(CELLS, jnp.float32), empty_design(CELLS), jnp.zeros((CELLS, N_PROBES)), jnp.int32(0))


def scores(prof, led, design):
    """[CELLS] worth of one design in every cell; 0 where it does not belong."""
    blocks = (design.part > 0).sum()
    per = jnp.concatenate([prof.effect, jnp.maximum(prof.temp - 200., 0.)[:, None] / 1000.], -1).T      # [CH, NP]
    keep = prof.ok * jnp.minimum(1., prof.life / 52.) * (1 - prof.burst) * .995 ** blocks
    drive = jnp.where(prof.crew > .5, 1, jnp.where(led.steam > led.water_wind, 2, 0))                 # [NP]
    drive = jnp.where((jnp.arange(CH) == CH - 1)[:, None] | (jnp.arange(CH)[:, None] == 3) | (jnp.arange(CH)[:, None] == 4),
                      jnp.where(prof.crew > .5, 1, 0), drive)                                          # heat itself: people or not
    size = jnp.searchsorted(jnp.asarray([5, 10, 18]), blocks)
    here = (jnp.arange(CREW) == drive[..., None])[..., None] & (jnp.arange(SIZE) == size)
    cost = 1 + .5 * prof.crew + prof.fuel / 400. + prof.mass.sum() / 3000.     # hands, fuel to fetch, stuff to carry
    cost = jnp.broadcast_to(cost, (CH, N_PROBES)).at[CH - 1].set(1.)
    v = (per * keep / cost)[..., None, None]                             # [CH, NP, 1, 1]
    return jnp.where(here, v, 0.).reshape(-1)


def insert(ar, D, S, steam):
    best = jnp.argmax(S, 0)
    s = S[best, jnp.arange(CELLS)]
    win = s > ar.score * 1.0005 + 1e-7
    w = lambda a, b: jnp.where(win.reshape((-1,) + (1,) * (a.ndim - 1)), b[best], a)
    return Archive(jnp.where(win, s, ar.score), jax.tree.map(w, ar.design, D), w(ar.steam, steam), ar.tried + S.shape[0])


def round_(ar, key, mats, causes):
    k = jax.random.split(key, 6)
    full = ar.score > 0
    # every kind of output, then every place, then every size gets an equal turn, however crowded its shelf is
    g = full.reshape(CH, N_PROBES, -1)
    fair = g / jnp.maximum(g.sum(-1, keepdims=True), 1) / jnp.maximum(g.any(-1).sum(-1), 1)[:, None, None]
    pa, pb = jnp.searchsorted(jnp.cumsum(fair.reshape(-1)), jax.random.uniform(k[0], (2, BATCH)) * fair.sum() * .999999, side="right").clip(0, CELLS - 1)
    A, B = [jax.tree.map(lambda x: x[p], ar.design) for p in (pa, pb)]
    ks = jax.random.split(k[1], (3, BATCH))
    kid = jax.vmap(lambda k, d: mutate(k, d, mats.alive))(ks[0], A)
    both = jax.vmap(join)(ks[1], A, B)
    fresh = jax.vmap(lambda k: random_design(k, mats.alive))(ks[2])
    r = jax.random.uniform(k[2], (BATCH,))
    new = jnp.where(full.any(), .03, 1.)
    pick = lambda a, b, c: jnp.where((r < new).reshape(-1, 1, 1, 1), c, jnp.where((r < new + .15).reshape(-1, 1, 1, 1), b, a))
    D = jax.tree.map(pick, kid, both, fresh)
    P, L = jax.vmap(lambda d: evaluate_full(d, mats, causes))(D)
    return insert(ar, D, jax.vmap(scores)(P, L, D), L.steam)


def run(mats, causes, seconds=60., seed=0, block=5, log=print, ar=None):
    """Runs whole blocks of rounds until the time is up. -> (archive, history of best scores)."""
    ar = empty() if ar is None else ar
    many = jax.jit(lambda ar, key: jax.lax.scan(lambda a, k: (round_(a, k, mats, causes), None), ar, jax.random.split(key, block))[0])
    key = jax.random.key(seed)
    t = time.time()
    jax.block_until_ready(many(ar, key))
    if log:
        log(f"compiled in {time.time() - t:.0f} s")
    t, hist, shown = time.time(), [], 0.
    while time.time() - t < seconds:
        key, k = jax.random.split(key)
        ar = jax.block_until_ready(many(ar, k))
        g = np.asarray(ar.score).reshape(CH, N_PROBES, CREW, SIZE)
        hist.append((int(ar.tried), g.max((2, 3)).copy(), g[..., 2, :].max(-1).copy()))
        if log and time.time() - t > shown + 10:
            shown = time.time() - t
            alone = g[:, 0, 2].max(-1)[[0, 1, 2, 5, 6, 7]]
            log(f"{time.time() - t:5.0f} s {int(ar.tried):7d} tried, {int((g > 0).sum())} of {CELLS} cells; river "
                f"crush {g[0, 2].max():.2f} lift {g[2, 2].max():.1f}; wind crush {g[0, 4].max():.2f}; heat {g[8].max() * 1000 + 200:.0f} C; "
                f"fire-driven {np.round(alone, 4)}")
    return ar, hist


def best_of(ar, channel, probe, crew=None):
    g = np.asarray(ar.score).reshape(CH, N_PROBES, CREW, SIZE)[channel, probe]
    if crew is not None:
        g = np.where(np.arange(CREW)[:, None] == crew, g, -1)
    c, s = np.unravel_index(np.argmax(g), g.shape)
    i = np.ravel_multi_index((channel, probe, c, s), (CH, N_PROBES, CREW, SIZE))
    return jax.tree.map(lambda x: np.asarray(x[i]), ar.design), float(g[c, s])


def main():
    from . import testmats
    from .describe import describe, explain
    from .draw import ascii_, picture
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60.
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = sys.argv[3] if len(sys.argv) > 3 else None
    m, c = testmats.mats(early=True), testmats.causes()
    ar, hist = run(m, c, secs, seed)
    print(f"{int(ar.tried)} designs tried in all. First seen, by number of designs tried:")
    marks = [("river mill breaking .2 t/week", 0, 2, False, .2), ("wind mill breaking .2 t/week", 0, 4, False, .2), ("fire at 1200 C", 8, 0, False, 1.),
             ("fire at 1500 C", 8, 0, False, 1.3), ("fire-driven tool (.005 t/week broken or cut)", (0, 1), 0, True, .005),
             ("fire-driven tool doing more than a person (.2 t/week cut or .1 broken)", (0, 1), 0, True, .15), ("fire-driven .1 kW pull", 5, 0, True, .08),
             ("fire-driven pump, 1 thousand t m/week", 2, 0, True, .7)]
    for name, ch, pr, fire, at in marks:
        seen = [n for n, best, burning in hist if np.max((burning if fire else best)[np.atleast_1d(ch), pr]) >= at]
        print(f"  {name}: {seen[0] if seen else 'never'}")
    show = [("river crush", 0, 2, 0), ("wind crush", 0, 4, 0), ("river cut", 1, 2, 0), ("river lift", 2, 2, 0), ("wind lift", 2, 4, 0),
            ("crew lift", 2, 0, 1), ("frost warmth", 3, 6, None), ("hottest, still air", 8, 0, None), ("river haul", 5, 2, 0),
            ("wind haul", 5, 4, 0), ("wind press", 6, 4, 0), ("river press", 6, 2, 0), ("wind spin", 7, 4, 0), ("crew crush", 0, 0, 1), ("crew haul", 5, 0, 1),
            ("fire-only crush", 0, 0, 2), ("fire-only cut", 1, 0, 2), ("fire-only haul", 5, 0, 2), ("fire-only lift", 2, 0, 2), ("fire-only press", 6, 0, 2)]
    f = jax.jit(lambda d: evaluate_full(d, m, c))
    items = []
    for name, ch, pr, cr in show:
        d, s = best_of(ar, ch, pr, cr)
        if s <= 0:
            print(f"\n== {name}: nothing found")
            continue
        P, L = jax.tree.map(np.asarray, f(d))
        value = P.temp[pr] if ch == 8 else P.effect[pr, ch]
        print(f"\n== {name}: {value:.3g} {'C' if ch == 8 else EFFECTS[ch]}\n{describe(d, P, m)}\n   {explain(d, L, pr)}")
        print(ascii_(d, testmats.NAMES))
        items.append((f"{name}: {value:.3g}", d, P))
    if out:
        import os
        import pickle
        os.makedirs(out, exist_ok=True)
        picture(items, os.path.join(out, f"found_seed{seed}.png"), np.asarray(m.props))
        pickle.dump(jax.tree.map(np.asarray, (ar.score, (ar.design.part, ar.design.orient, ar.design.mat), ar.steam)),
                    open(os.path.join(out, f"archive_seed{seed}.pkl"), "wb"))


if __name__ == "__main__":
    main()
